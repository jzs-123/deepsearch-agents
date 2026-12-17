"""Redis Streams 有界队列。任务正文留在受 owner 校验的 PostgreSQL 中。"""

import json
import hashlib
from datetime import datetime, timezone
from functools import lru_cache

from app.core.config import settings

STREAM = "deepsearch:tasks"
GROUP = "workers"


def worker_metrics_key(consumer='*'):
    prefix=hashlib.sha256(STREAM.encode()).hexdigest()[:16]
    suffix=hashlib.sha256(consumer.encode()).hexdigest()[:16] if consumer!='*' else '*'
    return f'deepsearch:worker-metrics:{prefix}:{suffix}'


def worker_metrics():
    client=redis_client()
    snapshots={}
    for key in client.scan_iter(match=worker_metrics_key(),count=100):
        value=client.get(key)
        if value: snapshots[key.rsplit(':',1)[-1]]=json.loads(value)
    return snapshots


@lru_cache(maxsize=1)
def redis_client():
    import redis
    if not settings.redis_url:
        raise RuntimeError("Redis 队列未配置 REDIS_URL")
    return redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=3, socket_connect_timeout=3)


def enqueue(task_id, identity, resume=False, *, enqueued_at=None):
    client = redis_client()
    payload = json.dumps({"task_id":task_id,"user_id":identity.user_id,"tenant_id":identity.tenant_id,"resume":resume,
                          "enqueued_at":enqueued_at or datetime.now(timezone.utc).isoformat()})
    result = client.eval("""
        if redis.call('EXISTS', KEYS[2]) == 1 then return 1 end
        if redis.call('XLEN', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
        redis.call('XADD', KEYS[1], '*', 'task', ARGV[2])
        redis.call('SET', KEYS[2], '1', 'EX', ARGV[3])
        return 1
    """,2,STREAM,f"deepsearch:enqueued:{task_id}",settings.task_queue_capacity,payload,settings.task_queue_ttl_seconds*2)
    if not result:
        raise OverflowError("任务队列已满，请稍后重试")


def publish_event(thread_id, payload):
    redis_client().publish(f"deepsearch:events:{thread_id}",json.dumps(payload,ensure_ascii=False,default=str))


def session_lock(thread_id):
    return redis_client().lock(f"deepsearch:submit:{thread_id}",timeout=10,blocking_timeout=2)


def reconcile_waiting():
    from app.api.task_store import waiting_tasks
    from app.security.auth import Identity
    for task in waiting_tasks(min(100,settings.task_queue_capacity)):
        try:
            enqueue(task['task_id'],Identity(task['user_id'],task['tenant_id'],authenticated=True),
                    resume=bool(task['resume_requested']),enqueued_at=task['queued_at'] or task['created_at'])
        except OverflowError:
            break
