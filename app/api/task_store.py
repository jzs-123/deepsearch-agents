"""持久任务快照与可补发事件，复用会话 SQLite/PostgreSQL 数据库。"""

import json
import uuid
from contextvars import ContextVar
from contextlib import contextmanager
from app.utils import history_manager as history

current_task_id: ContextVar[str | None] = ContextVar("current_task_id", default=None)
current_worker_id: ContextVar[str | None] = ContextVar("current_worker_id", default=None)
worker_interruption: ContextVar[object | None] = ContextVar("worker_interruption", default=None)
_writing: ContextVar[bool] = ContextVar('worker_writing',default=False)


class WorkerOwnershipLost(RuntimeError):
    pass


@contextmanager
def worker_write_guard():
    """认领和运行记录写入共用行锁，避免检查归属后、替换文件前的接管竞态。"""
    task_id,worker=current_task_id.get(),current_worker_id.get()
    if not task_id or not worker or _writing.get():
        yield
        return
    with history.db_lock():
        suffix=' FOR UPDATE' if hasattr(history._conn,'connection') else ''
        row=history._conn.execute('SELECT worker_id FROM tasks WHERE task_id=?'+suffix,(task_id,)).fetchone()
        try:
            if not row or row['worker_id']!=worker:
                raise WorkerOwnershipLost('任务执行权已经转移')
            token=_writing.set(True)
            try:
                yield
            finally:
                _writing.reset(token)
        except BaseException:
            history._conn.rollback()
            raise
        else:
            history._conn.commit()


def assert_worker_owner():
    task_id, worker = current_task_id.get(), current_worker_id.get()
    if task_id and worker:
        with history.db_lock():
            row=history._conn.execute("SELECT worker_id FROM tasks WHERE task_id=?",(task_id,)).fetchone()
            history._conn.commit()
            if not row or row["worker_id"] != worker:
                raise WorkerOwnershipLost("任务执行权已经转移")


def claim_worker(task_id, worker, recovery=False):
    with history.db_lock():
        condition="status IN ('queued','running','cancelling')" if recovery else "status IN ('queued','cancelling') AND worker_id=''"
        cursor=history._conn.execute("UPDATE tasks SET worker_id=? WHERE task_id=? AND "+condition,(worker,task_id))
        history._conn.commit()
        return cursor.rowcount == 1
TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}
TRANSITIONS = {
    "queued": {"running", "failed", "cancelling", "cancelled", "interrupted"},
    "running": {"succeeded", "failed", "cancelling", "cancelled", "interrupted"},
    "cancelling": {"cancelled", "failed", "interrupted"},
}


def create_task(thread_id, identity, query, preferred_assistants=None, preferred_capabilities=None):
    task_id = uuid.uuid4().hex
    now=history._now_iso()
    assistants_json = json.dumps(list(preferred_assistants or []), ensure_ascii=False)
    capabilities_json = json.dumps(list(preferred_capabilities or []), ensure_ascii=False)
    with history.db_lock():
        history._conn.execute(
            "INSERT INTO tasks(task_id,thread_id,user_id,tenant_id,status,query,created_at,queued_at,preferred_assistants_json,preferred_capabilities_json) "
            "VALUES(?,?,?,?, 'queued', ?,?,?,?,?)",
            (task_id, thread_id, identity.user_id, identity.tenant_id, query, now, now, assistants_json, capabilities_json),
        )
        history._conn.commit()
    return task_id


def get_task(task_id, identity):
    with history.db_lock():
        row = history._conn.execute(
            "SELECT t.* FROM tasks t JOIN sessions s ON s.thread_id=t.thread_id "
            "WHERE t.task_id=? AND t.user_id=? AND t.tenant_id=? AND s.deleted=0",
            (task_id, identity.user_id, identity.tenant_id),
        ).fetchone()
        history._conn.commit()
    return _snapshot(row)


def latest_task(thread_id, identity):
    with history.db_lock():
        row = history._conn.execute(
            "SELECT t.* FROM tasks t JOIN sessions s ON s.thread_id=t.thread_id "
            "WHERE t.thread_id=? AND t.user_id=? AND t.tenant_id=? AND s.deleted=0 "
            "ORDER BY t.created_at DESC LIMIT 1",
            (thread_id, identity.user_id, identity.tenant_id),
        ).fetchone()
        history._conn.commit()
    return _snapshot(row)


def waiting_tasks(limit=100):
    """queued 行兼作入队记录；覆盖创建后 API 在 Redis 确认前退出的窗口。"""
    with history.db_lock():
        rows=history._conn.execute(
            "SELECT t.task_id,t.user_id,t.tenant_id,t.resume_requested,t.queued_at,t.created_at FROM tasks t JOIN sessions s ON s.thread_id=t.thread_id "
            "WHERE t.status='queued' AND t.worker_id='' AND s.deleted=0 ORDER BY t.created_at LIMIT ?",(limit,)).fetchall()
        history._conn.commit()
    return [dict(row) for row in rows]


def _snapshot(row):
    if not row:
        return None
    snapshot = dict(row)
    snapshot.pop("worker_id",None)
    snapshot["output"] = json.loads(snapshot.pop("output_json")) or None
    raw_assistants = snapshot.pop("preferred_assistants_json", "[]") or "[]"
    snapshot["preferred_assistants"] = json.loads(raw_assistants)
    raw_capabilities = snapshot.pop("preferred_capabilities_json", "[]") or "[]"
    snapshot["preferred_capabilities"] = json.loads(raw_capabilities)
    return snapshot


def transition(task_id, status, *, result="", error_code="", error_message="", output=None):
    """终态不可覆盖；非法流转直接失败，避免取消与成功互相覆盖。"""
    with history.db_lock():
        query = "SELECT status,worker_id FROM tasks WHERE task_id=?" + (" FOR UPDATE" if hasattr(history._conn, "connection") else "")
        row = history._conn.execute(query, (task_id,)).fetchone()
        if not row:
            history._conn.rollback()
            raise ValueError("任务不存在")
        if current_worker_id.get() and row["worker_id"] != current_worker_id.get():
            history._conn.rollback()
            raise WorkerOwnershipLost("任务执行权已经转移")
        if status not in TRANSITIONS.get(row["status"], set()):
            history._conn.rollback()
            raise ValueError(f"非法任务状态转换: {row['status']} -> {status}")
        now = history._now_iso()
        history._conn.execute(
            "UPDATE tasks SET status=?, result=?, error_code=?, error_message=?, output_json=?, "
            "started_at=CASE WHEN ?='running' THEN ? ELSE started_at END, "
            "finished_at=CASE WHEN ? THEN ? ELSE finished_at END WHERE task_id=?",
            (status, result, error_code, error_message, json.dumps(output or {}, ensure_ascii=False),
             status, now, status in TERMINAL, now, task_id),
        )
        history._conn.commit()


def append_event(task_id, payload):
    with history.db_lock():
        suffix=' FOR UPDATE' if hasattr(history._conn,'connection') else ''
        owner=history._conn.execute('SELECT worker_id FROM tasks WHERE task_id=?'+suffix,(task_id,)).fetchone()
        if current_worker_id.get() and (not owner or owner['worker_id']!=current_worker_id.get()):
            history._conn.rollback()
            raise WorkerOwnershipLost('任务执行权已经转移')
        seq = history._conn.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM task_events WHERE task_id=?", (task_id,)
        ).fetchone()[0]
        event = {**payload, "task_id": task_id, "seq": seq}
        history._conn.execute(
            "INSERT INTO task_events VALUES(?,?,?)",
            (task_id, seq, json.dumps(event, ensure_ascii=False, default=str)),
        )
        history._conn.commit()
    return event


def prepare_resume(task_id, identity, *, worker_id=""):
    with history.db_lock():
        cursor = history._conn.execute(
            "UPDATE tasks SET status='queued',worker_id=?,resume_requested=1,queued_at=?,error_code='',error_message='',finished_at=NULL "
            "WHERE task_id=? AND user_id=? AND tenant_id=? AND status IN ('failed','interrupted')",
            (worker_id, history._now_iso(), task_id, identity.user_id, identity.tenant_id))
        history._conn.commit()
        if cursor.rowcount != 1:
            raise ValueError("任务不能恢复")


def get_events(task_id, after=0, limit=500):
    with history.db_lock():
        rows = history._conn.execute(
            "SELECT payload_json FROM task_events WHERE task_id=? AND seq>? ORDER BY seq LIMIT ?",
            (task_id, after, limit),
        ).fetchall()
        history._conn.commit()
    return [json.loads(row[0]) for row in rows]


def interrupt_unfinished():
    """仅单进程启动时调用；保留失败原因，不尝试重新执行有副作用的工具。"""
    with history.db_lock():
        history._conn.execute(
            "UPDATE tasks SET status='interrupted', finished_at=?, error_code='SERVICE_RESTART', "
            "error_message='服务已重启，任务中断，请重新提交' "
            "WHERE status IN ('queued','running','cancelling')",
            (history._now_iso(),),
        )
        history._conn.commit()
