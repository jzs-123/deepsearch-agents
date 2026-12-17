"""每次执行独立连接，执行标识稳定，存储连接不跨事件循环复用。"""

import hashlib
import asyncio
from contextlib import asynccontextmanager, AsyncExitStack
from pathlib import Path

from app.core.config import settings


def execution_id(task_id, identity):
    value = f"{identity.tenant_id}\0{identity.user_id}\0{task_id}"
    return hashlib.sha256(value.encode()).hexdigest()


@asynccontextmanager
async def checkpoint_saver():
    if settings.checkpoint_database_url:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        async with AsyncExitStack() as stack:
            async with asyncio.timeout(min(30,settings.agent_timeout_seconds)):
                saver = await stack.enter_async_context(AsyncPostgresSaver.from_conn_string(settings.checkpoint_database_url))
                # 阻塞 SELECT 会持有快照，与 setup 的并发建索引互等；短查询间让出连接。
                while True:
                    cursor=await saver.conn.execute("SELECT pg_try_advisory_lock(315572) AS locked")
                    acquired=(await cursor.fetchone())['locked']
                    await cursor.close()
                    if acquired: break
                    await asyncio.sleep(0.05)
                try:
                    await saver.setup()
                finally:
                    await saver.conn.execute("SELECT pg_advisory_unlock(315572)")
            yield saver
    else:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        path = Path(settings.checkpoint_sqlite_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
            await saver.conn.execute("PRAGMA journal_mode=WAL")
            await saver.conn.execute("PRAGMA busy_timeout=10000")
            yield saver
