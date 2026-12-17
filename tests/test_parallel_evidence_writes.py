"""SQL 写文件与网络登记证据的锁顺序回归，使用真实线程和文件。"""

import threading
from contextlib import contextmanager

from app.agent.runtime import Execution,execution
from app.agent.sql_query import DatabaseRun,_result_files
from app.agent.evidence import register_source
from app.api.context import set_session_context,reset_session_context


def test_sql_file_and_network_evidence_do_not_invert_locks(tmp_path,monkeypatch):
    from app.api import task_store
    scope=Execution(state_path=tmp_path/'state.json')
    row_lock=threading.RLock()
    sql_started=threading.Event();network_locked=threading.Event()
    failures=[]
    @contextmanager
    def guard():
        with row_lock:
            if threading.current_thread().name=='sql-file':
                sql_started.set()
                assert network_locked.wait(2)
            yield
    monkeypatch.setattr(task_store,'worker_write_guard',guard)
    def run(sql):
        token=execution.set(scope)
        session_token=set_session_context(str(tmp_path))
        try:
            if sql:
                _result_files(DatabaseRun('test'),'SELECT stock FROM inventory',['stock'],[(500,)],False)
            else:
                assert sql_started.wait(2)
                with scope.lock:
                    network_locked.set()
                    register_source('web','https://example.test','test','药品库存500')
        except BaseException as exc:
            failures.append(exc)
        finally:
            reset_session_context(session_token);execution.reset(token)
    threads=[threading.Thread(target=run,args=(True,),name='sql-file',daemon=True),
             threading.Thread(target=run,args=(False,),name='network-evidence',daemon=True)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(5)
    assert not any(thread.is_alive() for thread in threads),'数据库与来源登记出现锁顺序冲突'
    assert not failures
    assert len(scope.evidence)==2 and len(list(tmp_path.glob('database-*.csv')))==1
