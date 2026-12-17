"""每次执行独立连接，执行标识稳定，存储连接不跨事件循环复用；PG 表结构仅在启动或首次见到 URL 时初始化一次。"""

import asyncio
import hashlib
import threading
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from app.core.config import settings

_initialized_pg_urls: set[str] = set()
_init_lock = threading.Lock()


def execution_id(task_id, identity):
    value = f"{identity.tenant_id}\0{identity.user_id}\0{task_id}"
    return hashlib.sha256(value.encode()).hexdigest()


def reset_checkpoint_init_state() -> None:
    """仅供测试重置进程级初始化缓存。"""
    with _init_lock:
        _initialized_pg_urls.clear()


async def _setup_pg_once(saver, url: str) -> None:
    """进程内对同一 PG URL 仅抢锁执行一次 saver.setup()，消除正常任务的全局串行锁热点。"""
    with _init_lock:
        if url in _initialized_pg_urls:
            return
    # 阻塞 SELECT 会持有快照，与 setup 的并发建索引互等；短查询间让出连接。
    while True:
        cursor = await saver.conn.execute("SELECT pg_try_advisory_lock(315572) AS locked")
        acquired = (await cursor.fetchone())["locked"]
        await cursor.close()
        if acquired:
            break
        await asyncio.sleep(0.05)
    try:
        await saver.setup()
    finally:
        await saver.conn.execute("SELECT pg_advisory_unlock(315572)")
    with _init_lock:
        _initialized_pg_urls.add(url)


async def ensure_checkpoint_schema() -> None:
    """在 API/Worker 启动生命周期主动完成 PostgreSQL checkpoint 建表。"""
    url = settings.checkpoint_database_url
    if not url:
        return
    with _init_lock:
        if url in _initialized_pg_urls:
            return
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncExitStack() as stack:
        async with asyncio.timeout(min(30, settings.agent_timeout_seconds)):
            saver = await stack.enter_async_context(AsyncPostgresSaver.from_conn_string(url))
            await _setup_pg_once(saver, url)


@asynccontextmanager
async def checkpoint_saver():
    if settings.checkpoint_database_url:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        url = settings.checkpoint_database_url
        async with AsyncExitStack() as stack:
            async with asyncio.timeout(min(30, settings.agent_timeout_seconds)):
                saver = await stack.enter_async_context(AsyncPostgresSaver.from_conn_string(url))
                await _setup_pg_once(saver, url)
            yield saver
    else:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        path = Path(settings.checkpoint_sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
            await saver.conn.execute("PRAGMA journal_mode=WAL")
            await saver.conn.execute("PRAGMA busy_timeout=10000")
            yield saver
