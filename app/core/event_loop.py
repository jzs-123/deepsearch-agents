"""Windows 异步 PostgreSQL 使用 Selector；供 Uvicorn --loop 指定。"""

import asyncio


def event_loop_factory(use_subprocess=False):
    return asyncio.SelectorEventLoop
