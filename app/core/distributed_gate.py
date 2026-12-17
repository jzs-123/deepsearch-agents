"""Redis 原子配额与熔断（同步 + 异步双实现），所有 API/Worker 共享供应商额度。"""

import asyncio
import hashlib
import time
import weakref

from app.api.broker import redis_client
from app.core.config import settings

_ACQUIRE_LUA = """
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
"""

_RELEASE_LUA = "for _,key in ipairs(KEYS) do redis.call('ZREM',key,ARGV[1]) end;return 1"

# 使用带独立短 TTL 的 probe Key（KEYS[2]），防止探测 Worker 异常崩溃后熔断卡死。
_CIRCUIT_ENTER_LUA = """
    local until_time=tonumber(redis.call('HGET',KEYS[1],'until') or '0')
    if until_time>0 then
        if tonumber(ARGV[1])<until_time then return 0 end
        local ok=redis.call('SET',KEYS[2],'1','NX','EX',tonumber(ARGV[2]))
        if not ok then return 0 end
    end
    return 1
"""

_CIRCUIT_FINISH_LUA = """
    redis.call('DEL',KEYS[2])
    if ARGV[1]=='unknown' then return 1 end
    if ARGV[1]=='0' then redis.call('DEL',KEYS[1]);return 1 end
    local count=redis.call('HINCRBY',KEYS[1],'failures',1)
    if count>=tonumber(ARGV[2]) then redis.call('HSET',KEYS[1],'until',tonumber(ARGV[3])+tonumber(ARGV[4])) end
    redis.call('EXPIRE',KEYS[1],tonumber(ARGV[4])+300)
    return 1
"""

_async_clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[str, object]]" = (
    weakref.WeakKeyDictionary()
)


def async_redis_client():
    """按当前事件循环复用 redis.asyncio 客户端，避免阻塞事件循环或跨循环复用失效。"""
    import redis.asyncio as aioredis

    loop = asyncio.get_running_loop()
    entry = _async_clients.get(loop)
    if entry is not None and entry[0] == settings.redis_url:
        return entry[1]
    client = aioredis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,
        socket_connect_timeout=3,
        socket_timeout=3,
    )
    _async_clients[loop] = (settings.redis_url, client)
    return client


def prefix(provider):
    return "deepsearch:model:{" + hashlib.sha256(provider.encode()).hexdigest()[:16] + "}"


def _probe_ttl() -> int:
    return max(5, int(min(settings.llm_request_timeout_seconds, 60)) + 5)


def _acquire_args(provider, user, tokens, lease):
    base = prefix(provider)
    owner = hashlib.sha256(repr(user).encode()).hexdigest()
    tenant = hashlib.sha256(user[0].encode()).hexdigest()
    lease_ttl = min(settings.agent_timeout_seconds, settings.llm_request_timeout_seconds) + 5
    return (
        _ACQUIRE_LUA,
        4,
        base + ":active",
        base + ":user:" + owner,
        base + ":minute",
        base + ":tenant:" + tenant,
        time.time(),
        lease,
        tokens,
        settings.llm_max_concurrent,
        settings.llm_max_concurrent_per_user,
        settings.llm_requests_per_minute,
        settings.llm_tokens_per_minute,
        lease_ttl,
        settings.llm_max_concurrent_per_tenant,
    )


def _release_args(provider, user, lease):
    base = prefix(provider)
    owner = hashlib.sha256(repr(user).encode()).hexdigest()
    tenant = hashlib.sha256(user[0].encode()).hexdigest()
    return (
        _RELEASE_LUA,
        3,
        base + ":active",
        base + ":user:" + owner,
        base + ":tenant:" + tenant,
        lease,
    )


class RedisGate:
    def acquire(self, provider, user, tokens, lease):
        return bool(redis_client().eval(*_acquire_args(provider, user, tokens, lease)))

    def release(self, provider, user, lease):
        redis_client().eval(*_release_args(provider, user, lease))


class AsyncRedisGate:
    async def acquire(self, provider, user, tokens, lease):
        return bool(await async_redis_client().eval(*_acquire_args(provider, user, tokens, lease)))

    async def release(self, provider, user, lease):
        await async_redis_client().eval(*_release_args(provider, user, lease))


def circuit_enter(provider):
    base = prefix(provider)
    return bool(
        redis_client().eval(
            _CIRCUIT_ENTER_LUA,
            2,
            base + ":circuit",
            base + ":circuit:probe",
            time.time(),
            _probe_ttl(),
        )
    )


def circuit_finish(provider, failed):
    base = prefix(provider)
    redis_client().eval(
        _CIRCUIT_FINISH_LUA,
        2,
        base + ":circuit",
        base + ":circuit:probe",
        "unknown" if failed is None else ("1" if failed else "0"),
        settings.circuit_failure_threshold,
        time.time(),
        settings.circuit_cooldown_seconds,
    )


async def async_circuit_enter(provider):
    base = prefix(provider)
    return bool(
        await async_redis_client().eval(
            _CIRCUIT_ENTER_LUA,
            2,
            base + ":circuit",
            base + ":circuit:probe",
            time.time(),
            _probe_ttl(),
        )
    )


async def async_circuit_finish(provider, failed):
    base = prefix(provider)
    await async_redis_client().eval(
        _CIRCUIT_FINISH_LUA,
        2,
        base + ":circuit",
        base + ":circuit:probe",
        "unknown" if failed is None else ("1" if failed else "0"),
        settings.circuit_failure_threshold,
        time.time(),
        settings.circuit_cooldown_seconds,
    )
