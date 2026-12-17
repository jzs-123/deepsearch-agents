"""API 入库与索引装载串行化；生产锁由 PostgreSQL 跨进程共享。"""

import hashlib
import threading
from contextlib import contextmanager
from contextvars import ContextVar

from app.core.config import settings

_locks = {}
_guard = threading.Lock()
_held = ContextVar('knowledge_locks',default=frozenset())


@contextmanager
def knowledge_lock(path):
    key = int.from_bytes(hashlib.sha256(str(path).encode()).digest()[:8],'big',signed=True)
    if key in _held.get():
        yield
        return
    with _guard:
        lock = _locks.setdefault(key,threading.RLock())
    with lock:
        token = _held.set(_held.get() | {key})
        try:
            if settings.task_backend == 'redis':
                import psycopg
                with psycopg.connect(settings.sessions_database_url,autocommit=True,connect_timeout=8) as conn:
                    conn.execute("SET lock_timeout='10s'")
                    conn.execute('SELECT pg_advisory_lock(%s)',(key,))
                    try:
                        yield
                    finally:
                        conn.execute('SELECT pg_advisory_unlock(%s)',(key,))
            else:
                yield
        finally:
            _held.reset(token)
