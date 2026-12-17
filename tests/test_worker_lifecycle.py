"""真实 Worker 协程 + SQLite 状态；Redis 协议替身，不冒充容器验收。"""

import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace

import pytest

from app.api import task_store, worker
from app.security.auth import Identity
from app.utils import history_manager as history


@pytest.mark.parametrize('mode',['normal','recovery','expired','duplicate','cancel'])
def test_worker_lifecycle_and_redelivery_keep_persistent_state(tmp_path,monkeypatch,mode):
    conn=sqlite3.connect(tmp_path/'worker.db',check_same_thread=False)
    conn.row_factory=sqlite3.Row
    history._init_db(conn)
    monkeypatch.setattr(history,'_conn',conn)
    identity=Identity('alice','team')
    history.upsert_session('worker-test',user_id=identity.user_id,tenant_id=identity.tenant_id)
    task_id=task_store.create_task('worker-test',identity,'test')
    if mode=='recovery':
        task_store.claim_worker(task_id,'lost-worker')
        task_store.transition(task_id,'running')
    queued_at=datetime.now(timezone.utc)-timedelta(seconds=700 if mode=='expired' else 0)
    payload=json.dumps({'task_id':task_id,'user_id':'alice','tenant_id':'team','enqueued_at':queued_at.isoformat()})
    messages=[('1-0',{'task':payload})]
    if mode=='duplicate': messages.append(('2-0',{'task':payload}))
    config=worker.settings.model_copy(update={'worker_concurrency':1,'worker_lease_seconds':3})
    monkeypatch.setattr(worker,'settings',config)
    monkeypatch.setattr(worker.broker,'reconcile_waiting',lambda:None)
    calls=[]

    class Redis:
        def __init__(self): self.pending={};self.acks=[];self.deliveries=0
        async def xgroup_create(self,*args,**kwargs): pass
        async def xautoclaim(self,*args,**kwargs): return ('0-0',[])
        async def xreadgroup(self,group,consumer,*args,**kwargs):
            if not messages:
                await asyncio.sleep(0.01)
                return []
            item=messages.pop(0)
            self.pending[item[0]]={'consumer':consumer,'times_delivered':2 if mode=='recovery' else 1}
            return [('stream',[item])]
        async def xpending_range(self,stream,group,start,*args): return [self.pending[start]] if start in self.pending else []
        async def xclaim(self,*args,**kwargs): pass
        async def xack(self,stream,group,key): self.acks.append(key);self.pending.pop(key,None)
        async def xdel(self,*args): pass
        async def incr(self,*args): self.deliveries+=1;return self.deliveries
        async def expire(self,*args): pass
        async def aclose(self): pass

    redis=Redis()
    import redis.asyncio as redis_module
    monkeypatch.setattr(redis_module,'Redis',SimpleNamespace(from_url=lambda *args,**kwargs:redis))
    async def run_task(query,thread,owner,key,*,resume=False):
        calls.append(resume)
        task_store.transition(key,'running')
        try:
            if mode=='cancel': await asyncio.sleep(30)
            task_store.transition(key,'succeeded',result='verified')
        except asyncio.CancelledError:
            task_store.transition(key,'cancelled')
            raise
    monkeypatch.setitem(sys.modules,'app.api.server',SimpleNamespace(_run_task_safely=run_task,_shutting_down=False))

    async def run():
        service=asyncio.create_task(worker.serve())
        try:
            async with asyncio.timeout(5):
                while True:
                    snapshot=task_store.get_task(task_id,identity)
                    if mode=='cancel' and snapshot['status']=='running': task_store.transition(task_id,'cancelling')
                    if snapshot['status'] in task_store.TERMINAL and (mode=='cancel' or len(redis.acks)==(2 if mode=='duplicate' else 1)): break
                    await asyncio.sleep(0.01)
        finally:
            service.cancel()
            await asyncio.gather(service,return_exceptions=True)
    try:
        asyncio.run(run())
        snapshot=task_store.get_task(task_id,identity)
        expected='failed' if mode=='expired' else 'cancelled' if mode=='cancel' else 'succeeded'
        assert snapshot['status']==expected
        assert calls==([] if mode=='expired' else [mode=='recovery'])
        if mode=='expired': assert snapshot['error_code']=='QUEUE_EXPIRED'
    finally:
        conn.close()
