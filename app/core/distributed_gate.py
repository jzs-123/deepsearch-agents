"""Redis 原子配额与熔断，所有 API/Worker 共享供应商额度。"""

import hashlib
import time

from app.api.broker import redis_client
from app.core.config import settings


def prefix(provider):
    return "deepsearch:model:{"+hashlib.sha256(provider.encode()).hexdigest()[:16]+"}"


class RedisGate:
    def acquire(self,provider,user,tokens,lease):
        base=prefix(provider)
        owner=hashlib.sha256(repr(user).encode()).hexdigest()
        tenant=hashlib.sha256(user[0].encode()).hexdigest()
        return bool(redis_client().eval("""
            local now=tonumber(ARGV[1])
            redis.call('ZREMRANGEBYSCORE',KEYS[1],'-inf',now)
            redis.call('ZREMRANGEBYSCORE',KEYS[2],'-inf',now)
            redis.call('ZREMRANGEBYSCORE',KEYS[3],'-inf',now-60)
            redis.call('ZREMRANGEBYSCORE',KEYS[4],'-inf',now)
            local events=redis.call('ZRANGE',KEYS[3],0,-1)
            local used=0
            for _,event in ipairs(events) do used=used+tonumber(string.match(event,':(%d+)$')) end
            if redis.call('ZCARD',KEYS[1])>=tonumber(ARGV[4]) or redis.call('ZCARD',KEYS[2])>=tonumber(ARGV[5])
                or redis.call('ZCARD',KEYS[4])>=tonumber(ARGV[9])
                or #events>=tonumber(ARGV[6]) or used+tonumber(ARGV[3])>tonumber(ARGV[7]) then return 0 end
            redis.call('ZADD',KEYS[1],now+tonumber(ARGV[8]),ARGV[2])
            redis.call('ZADD',KEYS[2],now+tonumber(ARGV[8]),ARGV[2])
            redis.call('ZADD',KEYS[3],now,ARGV[2]..':'..ARGV[3])
            redis.call('ZADD',KEYS[4],now+tonumber(ARGV[8]),ARGV[2])
            for _,key in ipairs(KEYS) do redis.call('EXPIRE',key,tonumber(ARGV[8])+60) end
            return 1
        """,4,base+':active',base+':user:'+owner,base+':minute',base+':tenant:'+tenant,time.time(),lease,tokens,
            settings.llm_max_concurrent,settings.llm_max_concurrent_per_user,
            settings.llm_requests_per_minute,settings.llm_tokens_per_minute,min(settings.agent_timeout_seconds,settings.llm_request_timeout_seconds)+5,
            settings.llm_max_concurrent_per_tenant))

    def release(self,provider,user,lease):
        base=prefix(provider)
        owner=hashlib.sha256(repr(user).encode()).hexdigest()
        tenant=hashlib.sha256(user[0].encode()).hexdigest()
        redis_client().eval("for _,key in ipairs(KEYS) do redis.call('ZREM',key,ARGV[1]) end;return 1",3,base+':active',base+':user:'+owner,base+':tenant:'+tenant,lease)


def circuit_enter(provider):
    return bool(redis_client().eval("""
        local until_time=tonumber(redis.call('HGET',KEYS[1],'until') or '0')
        if until_time>0 then
            if tonumber(ARGV[1])<until_time or redis.call('HGET',KEYS[1],'probe')=='1' then return 0 end
            redis.call('HSET',KEYS[1],'probe','1')
        end
        return 1
    """,1,prefix(provider)+':circuit',time.time()))


def circuit_finish(provider,failed):
    redis_client().eval("""
        redis.call('HSET',KEYS[1],'probe','0')
        if ARGV[1]=='unknown' then return 1 end
        if ARGV[1]=='0' then redis.call('DEL',KEYS[1]);return 1 end
        local count=redis.call('HINCRBY',KEYS[1],'failures',1)
        if count>=tonumber(ARGV[2]) then redis.call('HSET',KEYS[1],'until',tonumber(ARGV[3])+tonumber(ARGV[4])) end
        redis.call('EXPIRE',KEYS[1],tonumber(ARGV[4])+300)
        return 1
    """,1,prefix(provider)+':circuit','unknown' if failed is None else ('1' if failed else '0'),
        settings.circuit_failure_threshold,time.time(),settings.circuit_cooldown_seconds)
