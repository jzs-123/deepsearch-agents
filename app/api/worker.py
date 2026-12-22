"""运行方式：python -m app.api.worker；各进程独立事件循环与模型客户端。"""

import asyncio
import json
import logging
import os
import signal
import socket
import time
import uuid
from datetime import datetime, timezone

from app.agent.checkpoints import ensure_checkpoint_schema
from app.api import broker, task_store
from app.core.config import settings
from app.security.auth import Identity

logger = logging.getLogger(__name__)


async def serve():
    import redis.asyncio as redis
    from app.api.server import _run_task_safely

    await ensure_checkpoint_schema()
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    consumer = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        await client.xgroup_create(broker.STREAM, broker.GROUP, id='0', mkstream=True)
    except redis.ResponseError as exc:
        if 'BUSYGROUP' not in str(exc):
            raise
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    if os.name != 'nt':
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
    running = set()
    reconciled_at = 0.0
    measured_at = 0.0
    redis_backoff = 0.5

    async def process(message_id, fields):
        payload = json.loads(fields['task'])
        task_id = payload['task_id']
        identity = Identity(payload['user_id'], payload['tenant_id'], authenticated=True)
        snapshot = await asyncio.to_thread(task_store.get_task, task_id, identity)
        if not snapshot or snapshot['status'] in task_store.TERMINAL:
            await client.xack(broker.STREAM, broker.GROUP, message_id)
            await client.xdel(broker.STREAM, message_id)
            return
        worker_id = consumer + ':' + uuid.uuid4().hex
        pending = await client.xpending_range(broker.STREAM, broker.GROUP, message_id, message_id, 1)
        recovery = bool(pending and pending[0]['times_delivered'] > 1)
        if not await asyncio.to_thread(task_store.claim_worker, task_id, worker_id, recovery):
            await client.xack(broker.STREAM, broker.GROUP, message_id)
            await client.xdel(broker.STREAM, message_id)
            return
        interruption = asyncio.Event()

        async def heartbeat():
            while True:
                await asyncio.sleep(settings.worker_lease_seconds / 3)
                pending = await client.xpending_range(broker.STREAM, broker.GROUP, message_id, message_id, 1)
                if not pending or pending[0]['consumer'] != consumer:
                    raise RuntimeError('执行租约已转移')
                await client.xclaim(broker.STREAM, broker.GROUP, consumer, 0, [message_id], justid=True)

        pulse = asyncio.create_task(heartbeat())

        async def execute():
            token = task_store.current_task_id.set(task_id)
            worker_token = task_store.current_worker_id.set(worker_id)
            interruption_token = task_store.worker_interruption.set(interruption)
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(payload.get('enqueued_at', snapshot['created_at']))).total_seconds()
                from app.observability.metrics import metrics
                metrics.observe('task_queue_wait', max(0, age))
                if age > settings.task_queue_ttl_seconds and snapshot['status'] == 'queued':
                    task_store.transition(task_id, 'failed', error_code='QUEUE_EXPIRED', error_message='排队期限已到，请重新提交')
                    return
                deliveries = await client.incr(f"deepsearch:delivery:{task_id}")
                await client.expire(f"deepsearch:delivery:{task_id}", 86400)
                if deliveries > settings.task_max_deliveries:
                    reason = '任务恢复次数达到上限'
                    task_store.transition(task_id, 'failed', error_code='DELIVERY_LIMIT', error_message=reason)
                    await client.xadd(
                        broker.DEAD_LETTER_STREAM,
                        {
                            'task_id': task_id,
                            'thread_id': snapshot['thread_id'],
                            'user_id': identity.user_id,
                            'tenant_id': identity.tenant_id,
                            'error_code': 'DELIVERY_LIMIT',
                            'reason': reason,
                            'deliveries': str(deliveries),
                            'failed_at': datetime.now(timezone.utc).isoformat(),
                            'payload': fields['task'],
                        },
                        maxlen=1000,
                        approximate=True,
                    )
                    return
                if snapshot['status'] == 'cancelling':
                    task_store.transition(task_id, 'cancelled')
                    return
                resume = payload.get('resume', False)
                if snapshot['status'] == 'running':
                    task_store.transition(task_id, 'interrupted', error_code='WORKER_LOST', error_message='执行进程失联，尝试恢复')
                    task_store.prepare_resume(task_id, identity, worker_id=worker_id)
                    resume = True
                await _run_task_safely(
                    snapshot['query'],
                    snapshot['thread_id'],
                    identity,
                    task_id,
                    resume=resume,
                    preferred_assistants=snapshot.get('preferred_assistants'),
                    preferred_capabilities=snapshot.get('preferred_capabilities'),
                )
            finally:
                task_store.current_worker_id.reset(worker_token)
                task_store.worker_interruption.reset(interruption_token)
                task_store.current_task_id.reset(token)

        task = asyncio.create_task(execute())
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.5)
                latest = await asyncio.to_thread(task_store.get_task, task_id, identity)
                if latest and latest['status'] == 'cancelling':
                    task.cancel()
                if pulse.done():
                    # 丢失租约时不能继续产生新的副作用。
                    interruption.set()
                    task.cancel()
            # 未完成持久状态写入时保留 pending 消息，交给有限重投递处理。
            await task
            latest = await asyncio.to_thread(task_store.get_task, task_id, identity)
            if latest and latest['status'] not in task_store.TERMINAL:
                raise RuntimeError('任务未写入终态，保留待恢复消息')
            pending = await client.xpending_range(broker.STREAM, broker.GROUP, message_id, message_id, 1)
            if pending and pending[0]['consumer'] == consumer:
                await client.xack(broker.STREAM, broker.GROUP, message_id)
                await client.xdel(broker.STREAM, message_id)
        finally:
            if not task.done():
                interruption.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            pulse.cancel()
            await asyncio.gather(pulse, return_exceptions=True)

    try:
        while not stop.is_set():
            if time.monotonic() - measured_at >= 5:
                from app.observability.metrics import metrics
                from app.observability.process import resources
                try:
                    for key, value in resources().items():
                        metrics.gauge(key, value)
                    metrics.gauge('worker_tasks_active', sum(not task.done() for task in running))
                    async with asyncio.timeout(2):
                        await client.set(broker.worker_metrics_key(consumer), json.dumps(metrics.snapshot()), ex=15)
                except Exception:
                    # 指标故障不改变任务终态；过期快照会自动消失。
                    pass
                measured_at = time.monotonic()
            if time.monotonic() - reconciled_at >= 5:
                try:
                    await asyncio.to_thread(broker.reconcile_waiting)
                except Exception as exc:
                    logger.warning("Outbox 队列补偿暂时失败，将在下周期重试: %s", exc)
                reconciled_at = time.monotonic()
            for completed in [task for task in running if task.done()]:
                if not completed.cancelled():
                    error = completed.exception()
                    if error:
                        logger.error('Worker 消息执行失败，等待重投递', exc_info=(type(error), error, error.__traceback__))
                running.remove(completed)
            if len(running) >= settings.worker_concurrency:
                await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED, timeout=1)
                continue
            try:
                claimed = await client.xautoclaim(
                    broker.STREAM, broker.GROUP, consumer, settings.worker_lease_seconds * 1000, '0-0', count=1
                )
                messages = claimed[1]
                if not messages:
                    entries = await client.xreadgroup(broker.GROUP, consumer, {broker.STREAM: '>'}, count=1, block=1000)
                    messages = entries[0][1] if entries else []
                redis_backoff = 0.5
            except (redis.RedisError, OSError, asyncio.TimeoutError) as exc:
                logger.warning("Worker 连接 Redis 异常，%.1fs 后重试（在途任务保持运行）: %s", redis_backoff, exc)
                await asyncio.sleep(redis_backoff)
                redis_backoff = min(5.0, redis_backoff * 2)
                continue
            for message_id, fields in messages:
                running.add(asyncio.create_task(process(message_id, fields)))
    finally:
        import app.api.server as server
        server._shutting_down = True
        # 优雅排空（Graceful Drain）：停止拉新任务后等待在途任务在宽限期内自然收尾，超时再取消。
        active = [task for task in running if not task.done()]
        grace = max(0.0, float(settings.worker_shutdown_grace_seconds))
        if active and grace > 0:
            done, pending_tasks = await asyncio.wait(active, timeout=grace)
            active = list(pending_tasks)
        for task in active:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
        try:
            await client.xgroup_delconsumer(broker.STREAM, broker.GROUP, consumer)
        except Exception:
            pass
        await client.aclose()


if __name__ == '__main__':
    if settings.task_backend != 'redis' or not settings.sessions_database_url or not settings.checkpoint_database_url:
        raise SystemExit('Worker 需要 TASK_BACKEND=redis、PostgreSQL 历史与 checkpoint 配置')
    if os.name == 'nt':
        # psycopg 的异步连接不支持 Windows 默认的 ProactorEventLoop。
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(serve())
