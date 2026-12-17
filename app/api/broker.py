"""Redis Streams 有界队列。任务正文留在受 owner 校验的 PostgreSQL 中。"""

import json
import hashlib
from datetime import datetime, timezone
from functools import lru_cache

from app.core.config import settings

STREAM = "deepsearch:tasks"
GROUP = "workers"
DEAD_LETTER_STREAM = "deepsearch:dead-letter"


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


def list_dead_letters(identity, limit: int = 50) -> list[dict]:
    """按当前身份查询归属本人的死信任务记录（倒序），禁止跨租户/跨用户查看。"""
    client = redis_client()
    entries = client.xrevrange(DEAD_LETTER_STREAM, count=max(1, min(int(limit) * 4, 400)))
    items: list[dict] = []
    for entry_id, fields in entries:
        if fields.get("user_id") != identity.user_id or fields.get("tenant_id") != identity.tenant_id:
            continue
        item = {
            "entry_id": entry_id,
            "task_id": fields.get("task_id", ""),
            "thread_id": fields.get("thread_id", ""),
            "error_code": fields.get("error_code", ""),
            "reason": fields.get("reason", ""),
            "deliveries": int(fields.get("deliveries", "0") or 0),
            "failed_at": fields.get("failed_at", ""),
        }
        items.append(item)
        if len(items) >= limit:
            break
    return items


def replay_dead_letter(entry_id: str, identity) -> dict:
    """校验归属后重放指定死信任务：重置投递计数、恢复 queued 状态并重新入队。"""
    from app.api import task_store

    client = redis_client()
    entries = client.xrange(DEAD_LETTER_STREAM, min=entry_id, max=entry_id, count=1)
    if not entries:
        raise LookupError("死信记录不存在")
    _, fields = entries[0]
    if fields.get("user_id") != identity.user_id or fields.get("tenant_id") != identity.tenant_id:
        raise PermissionError("无权操作该死信记录")
    task_id = fields.get("task_id", "")
    if not task_id:
        raise ValueError("死信记录缺少 task_id")
    task_store.prepare_resume(task_id, identity)
    client.delete(f"deepsearch:delivery:{task_id}", f"deepsearch:enqueued:{task_id}")
    enqueue(task_id, identity, resume=True)
    client.xdel(DEAD_LETTER_STREAM, entry_id)
    return {"status": "replayed", "entry_id": entry_id, "task_id": task_id, "thread_id": fields.get("thread_id", "")}
