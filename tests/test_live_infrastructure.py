"""仅对专用测试容器运行；绝不能指向现有业务库。"""

import asyncio
import json
import os
import uuid

import pytest

pytestmark=pytest.mark.skipif(os.getenv('RELIABILITY_INFRA_TEST')!='1',reason='requires isolated Redis/PostgreSQL test containers')


def test_postgres_history_and_event_owner_isolation(monkeypatch):
    from app.utils import history_manager as history
    from app.utils.postgres_connection import PostgresConnection
    from app.api import task_store
    from app.security.auth import Identity
    conn=PostgresConnection(os.environ['TEST_POSTGRES_URL'])
    history._init_db(conn);conn.release_schema_lock()
    monkeypatch.setattr(history,'_conn',conn)
    a=Identity('alice','team-a');b=Identity('bob','team-b')
    thread='infra-'+uuid.uuid4().hex
    try:
        history.upsert_session(thread,'test',a.user_id,a.tenant_id)
        task=task_store.create_task(thread,a,'local test')
        task_store.transition(task,'running')
        event=task_store.append_event(task,{'event':'test'})
        assert event['seq']==1
        assert task_store.get_task(task,b) is None
        task_store.transition(task,'failed',error_code='TEST')
        task_store.prepare_resume(task,a)
        assert task_store.get_task(task,a)['status']=='queued'
    finally: conn.close()


def test_redis_bounded_idempotent_queue_and_distributed_quota(monkeypatch):
    from app.api import broker
    from app.core import distributed_gate as limits
    from app.security.auth import Identity
    config=broker.settings.model_copy(update={'redis_url':os.environ['TEST_REDIS_URL'],'task_queue_capacity':2,
        'llm_max_concurrent':2,'llm_max_concurrent_per_user':1})
    monkeypatch.setattr(broker,'settings',config);monkeypatch.setattr(limits,'settings',config)
    broker.redis_client.cache_clear()
    client=broker.redis_client()
    # 测试 stream 名隔离，避免清空任何生产键。
    stream='deepsearch:test:'+uuid.uuid4().hex
    monkeypatch.setattr(broker,'STREAM',stream)
    identity=Identity('a','t')
    task_ids=[uuid.uuid4().hex for _ in range(3)]
    try:
        broker.enqueue(task_ids[0],identity);broker.enqueue(task_ids[0],identity)
        broker.enqueue(task_ids[1],identity)
        with pytest.raises(OverflowError): broker.enqueue(task_ids[2],identity)
        assert client.xlen(stream)==2
        provider='test-'+uuid.uuid4().hex
        one=limits.RedisGate();two=limits.RedisGate()
        assert one.acquire(provider,('t','a'),100,'one')
        assert not two.acquire(provider,('t','a'),100,'two')
        assert two.acquire(provider,('t','b'),100,'two')
        assert not one.acquire(provider,('t','c'),100,'three')
        one.release(provider,('t','a'),'one');two.release(provider,('t','b'),'two')
        assert one.acquire(provider,('t','c'),100,'three')
        one.release(provider,('t','c'),'three')
        tenant_config=config.model_copy(update={'llm_max_concurrent':3,'llm_max_concurrent_per_tenant':1})
        monkeypatch.setattr(limits,'settings',tenant_config)
        assert one.acquire(provider,('team-one','a'),10,'t1')
        assert not two.acquire(provider,('team-one','b'),10,'t2')
        assert two.acquire(provider,('team-two','a'),10,'t2')
        one.release(provider,('team-one','a'),'t1');two.release(provider,('team-two','a'),'t2')
    finally:
        client.delete(stream,*[f'deepsearch:enqueued:{task}' for task in task_ids])
        broker.redis_client.cache_clear()


def test_postgres_queued_record_repairs_missing_redis_message_without_resetting_age(monkeypatch):
    from app.api import broker,task_store
    from app.utils import history_manager as history
    from app.utils.postgres_connection import PostgresConnection
    from app.security.auth import Identity
    conn=PostgresConnection(os.environ['TEST_POSTGRES_URL']);history._init_db(conn);conn.release_schema_lock()
    monkeypatch.setattr(history,'_conn',conn)
    monkeypatch.setattr(broker,'settings',broker.settings.model_copy(update={'redis_url':os.environ['TEST_REDIS_URL']}))
    broker.redis_client.cache_clear()
    stream='deepsearch:test-outbox:'+uuid.uuid4().hex
    monkeypatch.setattr(broker,'STREAM',stream)
    identity=Identity('outbox-user','outbox-team')
    thread='outbox-'+uuid.uuid4().hex
    history.upsert_session(thread,'outbox',identity.user_id,identity.tenant_id)
    task=task_store.create_task(thread,identity,'synthetic only')
    client=broker.redis_client()
    queued=next(row for row in task_store.waiting_tasks(1000) if row['task_id']==task)
    monkeypatch.setattr(task_store,'waiting_tasks',lambda *args:[queued])
    try:
        broker.reconcile_waiting();broker.reconcile_waiting()
        assert client.xlen(stream)==1
        payload=json.loads(client.xrange(stream)[0][1]['task'])
        assert payload['task_id']==task and payload['enqueued_at']==queued['queued_at']
        task_store.transition(task,'failed',error_code='TEST')
        task_store.prepare_resume(task,identity)
        queued.update(resume_requested=1)
        client.delete(f'deepsearch:enqueued:{task}',stream)
        broker.reconcile_waiting()
        assert json.loads(client.xrange(stream)[0][1]['task'])['resume'] is True
    finally:
        client.delete(stream,f'deepsearch:enqueued:{task}')
        conn.execute('DELETE FROM tasks WHERE task_id=?',(task,));conn.commit();conn.close()
        broker.redis_client.cache_clear()
