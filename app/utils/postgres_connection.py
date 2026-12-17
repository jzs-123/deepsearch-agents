"""历史层的 PostgreSQL 连接池适配，保留原 SQLite 调用方及 owner 校验接口。"""

import re
import threading

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def translate_placeholders(statement: str) -> str:
    """词法级将 SQL 参数占位符 `?` 替换为 `%s`，跳过单/双引号字面量与 SQL 注释。"""
    out: list[str] = []
    i = 0
    n = len(statement)
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = statement[i]
        nxt = statement[i + 1] if i + 1 < n else ""

        if in_line_comment:
            out.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                out.append("*/")
                in_block_comment = False
                i += 2
            else:
                out.append(ch)
                i += 1
            continue

        if in_single:
            if ch == "'" and nxt == "'":
                out.append("''")
                i += 2
            else:
                out.append(ch)
                if ch == "'":
                    in_single = False
                i += 1
            continue

        if in_double:
            if ch == '"' and nxt == '"':
                out.append('""')
                i += 2
            else:
                out.append(ch)
                if ch == '"':
                    in_double = False
                i += 1
            continue

        if ch == "-" and nxt == "-":
            out.append("--")
            in_line_comment = True
            i += 2
            continue

        if ch == "/" and nxt == "*":
            out.append("/*")
            in_block_comment = True
            i += 2
            continue

        if ch == "'":
            in_single = True
            out.append(ch)
            i += 1
            continue

        if ch == '"':
            in_double = True
            out.append(ch)
            i += 1
            continue

        if ch == "?":
            out.append("%s")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


class Row(dict):
    def __getitem__(self, key):
        return list(self.values())[key] if isinstance(key, int) else super().__getitem__(key)


class Cursor:
    def __init__(self, cursor=None, rows=None):
        self.cursor = cursor
        self.rows = rows
        self.rowcount = cursor.rowcount if cursor else len(rows or [])

    def fetchall(self):
        return [Row(row) for row in (self.rows if self.rows is not None else self.cursor.fetchall())]

    def fetchone(self):
        if self.rows is not None:
            return Row(self.rows[0]) if self.rows else None
        row = self.cursor.fetchone()
        return Row(row) if row is not None else None


class PostgresConnection:
    """基于 psycopg_pool.ConnectionPool 的线程安全连接池包装，支持断线自检与事务绑定。"""

    def __init__(self, url: str, *, min_size: int = 1, max_size: int = 10):
        self.url = url
        self._pool = ConnectionPool(
            conninfo=url,
            min_size=min_size,
            max_size=max_size,
            kwargs={"row_factory": dict_row, "connect_timeout": 8},
            check=ConnectionPool.check_connection,
            open=True,
        )
        self._local = threading.local()
        # 进程同时启动时串行化历史表建表/迁移，防止 PostgreSQL catalog 竞争。
        self._local.holding_schema_lock = True
        conn = self._acquire()
        conn.execute("SELECT pg_advisory_lock(315570)")

    @property
    def connection(self):
        """保持与历史调用方 `hasattr(_conn, 'connection')` 的兼容性。"""
        return getattr(self._local, "conn", None) or self._pool

    def _acquire(self):
        conn = getattr(self._local, "conn", None)
        if conn is not None and not conn.closed:
            return conn
        conn = self._pool.getconn()
        self._local.conn = conn
        return conn

    def _release(self, *, broken: bool = False) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            return
        if getattr(self._local, "holding_schema_lock", False) and not broken:
            return
        self._local.conn = None
        if broken:
            try:
                conn.close()
            except Exception:
                pass
        try:
            self._pool.putconn(conn)
        except Exception:
            pass

    def _run_statement(self, conn, statement, parameters=()):
        pragma = re.fullmatch(r"PRAGMA table_info\((\w+)\)", statement)
        if pragma:
            cursor = conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema=current_schema() AND table_name=%s ORDER BY ordinal_position",
                (pragma[1],),
            )
            rows = [{"cid": i, "name": row["column_name"]} for i, row in enumerate(cursor.fetchall())]
            return Cursor(rows=rows)
        translated = statement.replace(
            "INTEGER PRIMARY KEY AUTOINCREMENT",
            "INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY",
        )
        translated = translated.replace("ADD COLUMN ", "ADD COLUMN IF NOT EXISTS ")
        translated = translate_placeholders(translated)
        return Cursor(conn.execute(translated, parameters))

    def execute(self, statement, parameters=()):
        fresh = getattr(self._local, "conn", None) is None
        conn = self._acquire()
        try:
            return self._run_statement(conn, statement, parameters)
        except (psycopg.OperationalError, psycopg.InterfaceError):
            self._release(broken=True)
            if not fresh:
                raise
            # 刚借出的空闲连接若被服务端踢断，重借一条健康连接重试一次。
            conn = self._acquire()
            return self._run_statement(conn, statement, parameters)

    def executescript(self, script):
        for statement in script.split(";"):
            if statement.strip():
                self.execute(statement)

    def commit(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            return
        try:
            conn.commit()
        except (psycopg.OperationalError, psycopg.InterfaceError):
            self._release(broken=True)
            raise
        else:
            self._release()

    def rollback(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            return
        try:
            conn.rollback()
        except Exception:
            self._release(broken=True)
        else:
            self._release()

    def release_schema_lock(self):
        conn = getattr(self._local, "conn", None)
        self._local.holding_schema_lock = False
        if conn is not None and not conn.closed:
            try:
                conn.execute("SELECT pg_advisory_unlock(315570)")
                conn.commit()
            finally:
                self._release()

    def close(self):
        self._local.holding_schema_lock = False
        self._release()
        self._pool.close()

