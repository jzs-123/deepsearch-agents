"""两个独立 Worker + 真实 Redis/PostgreSQL + 本地假模型，测试数据不出本机。"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import asyncio
from collections import Counter
from datetime import datetime
from math import ceil
from urllib.parse import urlsplit,urlunsplit,parse_qsl,urlencode
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer

import pytest

pytestmark=pytest.mark.skipif(os.getenv('RELIABILITY_INFRA_TEST')!='1',reason='requires isolated Redis/PostgreSQL containers')


@pytest.fixture
def isolated_database():
    import psycopg
    from psycopg import sql
    admin=psycopg.connect(os.environ['TEST_POSTGRES_URL'],autocommit=True)
    schema='reliability_'+uuid.uuid4().hex
    admin.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
    parts=urlsplit(os.environ['TEST_POSTGRES_URL'])
    query=dict(parse_qsl(parts.query));query.update(options='-csearch_path='+schema,application_name=schema)
    try:
        yield urlunsplit(parts._replace(query=urlencode(query)))
    finally:
        admin.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
        admin.close()


@pytest.mark.parametrize('mode',['normal','crash','cancel','burst'])
def test_two_process_workers_complete_owned_tasks(tmp_path,monkeypatch,mode,isolated_database):
    from app.api import broker,task_store
    from app.utils import history_manager as history
    from app.utils.postgres_connection import PostgresConnection
    from app.security.auth import Identity
    probe_started=threading.Event();probe_release=threading.Event()
    probe_seen=[]
    request_lock=threading.Lock()
    requests={'active':0,'peak':0,'total':0}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with request_lock:
                requests['active']+=1;requests['total']+=1
                requests['peak']=max(requests['peak'],requests['active'])
            if '故障恢复探测' in json.dumps(payload,ensure_ascii=False) and not probe_seen:
                probe_seen.append(True);probe_started.set();probe_release.wait(30)
            time.sleep(0.1)
            body=json.dumps({'id':'local-test','object':'chat.completion','created':1,'model':'test-model',
                'choices':[{'index':0,'finish_reason':'tool_calls','message':{'role':'assistant','content':'',
                'tool_calls':[{'id':uuid.uuid4().hex,'type':'function','function':{'name':'AgentResult',
                    'arguments':json.dumps({'status':'success','answer':'worker verified'})}}]}}],
                'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20}}).encode()
            try:
                self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            finally:
                with request_lock: requests['active']-=1
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.daemon_threads=True
    threading.Thread(target=server.serve_forever,daemon=True).start()
    conn=PostgresConnection(isolated_database);history._init_db(conn);conn.release_schema_lock()
    monkeypatch.setattr(history,'_conn',conn)
    capacity=64 if mode=='burst' else 200
    monkeypatch.setattr(broker,'settings',broker.settings.model_copy(update={'redis_url':os.environ['TEST_REDIS_URL'],'task_queue_capacity':capacity}))
    broker.redis_client.cache_clear()
    client=broker.redis_client()
    suffix=uuid.uuid4().hex
    monkeypatch.setattr(broker,'STREAM','deepsearch:test-workers:'+suffix)
    env={**os.environ,'TASK_BACKEND':'redis','REDIS_URL':os.environ['TEST_REDIS_URL'],
        'SESSIONS_DATABASE_URL':isolated_database,'CHECKPOINT_DATABASE_URL':isolated_database,
        'MEMORY_DATABASE_URL':isolated_database.replace('postgresql://','postgresql+psycopg://'),
        'OPENAI_BASE_URL':f'http://127.0.0.1:{server.server_port}/v1','OPENAI_API_KEY':'local-test-key',
        'TAVILY_API_KEY':'unused-test-key','LLM_DEEPSEEK':'test-model','WORKER_CONCURRENCY':'1',
        'RUNTIME_STATE_DIR':str(tmp_path/'runs'),'LLM_MAX_CONCURRENT_PER_USER':'2','WORKER_LEASE_SECONDS':'3',
        'LLM_TOKENS_PER_MINUTE':'2000000','LLM_REQUESTS_PER_MINUTE':'1000'}
    env.update(AUTH_ENABLED='true',AUTH_USERS=json.dumps({'local-test-key':{'user_id':'test','tenant_id':'test'}}))
    env.update(PYTHONUNBUFFERED='1',TEST_TASK_STREAM=broker.STREAM)
    if mode=='burst':
        env.update(WORKER_CONCURRENCY='2',TASK_QUEUE_CAPACITY=str(capacity),LLM_MAX_CONCURRENT='3',
                   LLM_MAX_CONCURRENT_PER_USER='1',LLM_MAX_CONCURRENT_PER_TENANT='2',LLM_TOKENS_PER_MINUTE='20000000')
    workspace=tmp_path/'workspace'
    shutil.copytree(Path(__file__).resolve().parents[1]/'app'/'skills',workspace/'skills')
    env['TEST_AGENT_ROOT']=str(workspace)
    startup="import os,runpy;from pathlib import Path;from app.api import broker;broker.STREAM=os.environ['TEST_TASK_STREAM'];import app.agent.main_agent as agent;agent.project_root_path=Path(os.environ['TEST_AGENT_ROOT']);runpy.run_module('app.api.worker',run_name='__main__')"
    files=[];processes=[]
    tasks=[]
    report=None
    def logs():
        return '\n'.join(path.read_text(encoding='utf-8',errors='replace')[-6000:] for path in tmp_path.glob('worker-*.log'))
    try:
        for index in range(2):
            output=(tmp_path/f'worker-{index}.log').open('w',encoding='utf-8');files.append(output)
            processes.append(subprocess.Popen([sys.executable,'-c',startup],env=env,stdout=output,stderr=subprocess.STDOUT))
        end=time.monotonic()+80
        while time.monotonic()<end:
            assert all(process.poll() is None for process in processes),'worker startup failed: '+logs()
            try:
                if len(client.xinfo_consumers(broker.STREAM,broker.GROUP))>=2: break
            except Exception: pass
            time.sleep(0.2)
        else: pytest.fail('workers not ready: '+logs())
        submitted_at=time.monotonic()
        resource_curve=[];max_queue=0
        if mode=='burst':
            import httpx
            from fastapi import FastAPI
            from app.api import server as api
            from app.security import auth
            owners={f'burst-key-{i}':{'user_id':f'user-{i}','tenant_id':f'team-{suffix}-{i%2}'} for i in range(8)}
            config=api.settings.model_copy(update={'task_backend':'redis','auth_enabled':True,'auth_users':owners})
            monkeypatch.setattr(api,'settings',config);monkeypatch.setattr(auth,'settings',config)
            load_app=FastAPI();load_app.add_api_route('/api/task',api.run_task,methods=['POST'])
            async def submit():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=load_app),base_url='http://local-test') as http:
                    async def one(index):
                        owner=Identity(**owners[f'burst-key-{index%8}'])
                        thread=f'worker-{suffix}-{index}'
                        response=await http.post('/api/task',json={'thread_id':thread,'query':'计算2+2，只提交最终结果'},
                            headers={'Authorization':f'Bearer burst-key-{index%8}'})
                        snapshot=task_store.latest_task(thread,owner)
                        assert response.status_code in (200,202,429)
                        assert snapshot is not None
                        return snapshot['task_id'],owner,response.status_code
                    return await asyncio.gather(*(one(index) for index in range(200)))
            responses=asyncio.run(submit())
            tasks.extend((task,owner) for task,owner,status in responses)
            admitted=[task for task,owner,status in responses if status in (200,202)]
            assert admitted and any(status==429 for task,owner,status in responses)
            assert {owner.user_id for task,owner,status in responses if status in (200,202)}=={f'user-{i}' for i in range(8)}
        else:
            for index in range(8):
                identity=Identity(f'user-{index%4}',f'team-{suffix}')
                thread=f'worker-{suffix}-{index}'
                history.upsert_session(thread,'local test',identity.user_id,identity.tenant_id)
                task=task_store.create_task(thread,identity,'计算2+2，只提交最终结果')
                broker.enqueue(task,identity);tasks.append((task,identity))
        end=time.monotonic()+80
        while time.monotonic()<end:
            snapshots=[task_store.get_task(task,identity) for task,identity in tasks]
            if mode=='burst':
                queued=client.xlen(broker.STREAM);max_queue=max(max_queue,queued)
                assert queued<=capacity
                connections=conn.execute('SELECT count(*) AS n FROM pg_stat_activity WHERE datname=current_database()').fetchone()['n'];conn.commit()
                resource_curve.append({'elapsed_seconds':time.monotonic()-submitted_at,'queue':queued,
                    'postgres_connections':connections,'redis_connections':client.info('clients')['connected_clients'],
                    'workers':broker.worker_metrics()})
            if all(item['status'] in task_store.TERMINAL for item in snapshots): break
            time.sleep(0.2)
        successful=[item for item in snapshots if item['status']=='succeeded']
        assert all(item['status']=='succeeded' and item['result']=='worker verified' for item in snapshots if mode!='burst' or item['task_id'] in admitted), str([(item['status'],item['error_code']) for item in snapshots])+logs()
        owners={conn.execute('SELECT worker_id FROM tasks WHERE task_id=?',(item['task_id'],)).fetchone()['worker_id'].rsplit(':',1)[0] for item in successful}
        assert len(owners)==2
        assert task_store.get_task(tasks[0][0],Identity('outsider','other')) is None
        if mode=='burst':
            assert len(successful)==len(admitted)
            assert all(item['error_code']=='QUEUE_FULL' for item in snapshots if item['status']!='succeeded')
            duration=time.monotonic()-submitted_at
            latencies=sorted((datetime.fromisoformat(item['finished_at'])-datetime.fromisoformat(item['created_at'])).total_seconds() for item in successful)
            assert requests['peak']<=3 and requests['active']==0
            # 等两轮指标心跳，确认排空后活跃任务归零，并留下资源采样。
            for _ in range(12):
                time.sleep(0.5)
                resource_curve.append({'elapsed_seconds':time.monotonic()-submitted_at,'queue':client.xlen(broker.STREAM),'workers':broker.worker_metrics()})
            latest=broker.worker_metrics()
            assert len(latest)==2 and all(item['gauges']['worker_tasks_active']==0 for item in latest.values())
            assert all(item['gauges']['process_rss_bytes']>0 for item in latest.values())
            report={'mode':'local_fake_provider_real_two_workers','submitted':200,'accepted':len(admitted),
                'rejected':200-len(admitted),'failed_accepted':0,'peak_model_concurrent':requests['peak'],
                'queue_capacity':capacity,'max_sampled_queue':max_queue,'p95_task_seconds':latencies[max(0,ceil(len(latencies)*0.95)-1)],
                'tasks_per_second':len(admitted)/duration,'duration_seconds':duration,'provider_cost_usd':0,
                'completed_by_user':dict(Counter(item['user_id'] for item in successful)),'resource_curve':resource_curve,
                'limits':'本地模拟模型；短期资源采样不代表长期无泄漏或真实供应商容量；HTTP 使用 ASGI 内存传输。'}
        elif mode != 'normal':
            thread=f'probe-{suffix}'
            history.upsert_session(thread,'probe',identity.user_id,identity.tenant_id)
            task=task_store.create_task(thread,identity,'故障恢复探测，只返回最终结果')
            tasks.append((task,identity));broker.enqueue(task,identity)
            assert probe_started.wait(30),'probe did not reach model: '+logs()
            previous=conn.execute('SELECT worker_id FROM tasks WHERE task_id=?',(task,)).fetchone()['worker_id']
            conn.commit()
            if mode=='crash':
                for process in processes:
                    if os.name=='nt': subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                    else: process.kill()
                    process.wait(timeout=10)
                probe_release.set()
                output=(tmp_path/'worker-replacement.log').open('w',encoding='utf-8');files.append(output)
                processes.append(subprocess.Popen([sys.executable,'-c',startup],env=env,stdout=output,stderr=subprocess.STDOUT))
            else:
                task_store.transition(task,'cancelling')
            end=time.monotonic()+45
            while time.monotonic()<end:
                snapshot=task_store.get_task(task,identity)
                if snapshot['status'] in task_store.TERMINAL: break
                time.sleep(0.1)
            assert snapshot['status']==('succeeded' if mode=='crash' else 'cancelled'),snapshot['status']+logs()
            if mode=='crash':
                assert conn.execute('SELECT worker_id FROM tasks WHERE task_id=?',(task,)).fetchone()['worker_id']!=previous
                assert len([message for message in history.get_session_messages(thread,identity.user_id,identity.tenant_id) if message['role']=='user'])==1
            else:
                assert not snapshot['result']
    finally:
        probe_release.set()
        for process in processes:
            if process.poll() is not None: continue
            process.terminate()
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill();process.wait()
        for output in files: output.close()
        if report is not None:
            name=dict(parse_qsl(urlsplit(isolated_database).query))['application_name']
            end=time.monotonic()+5
            while True:
                count=conn.execute('SELECT count(*) AS n FROM pg_stat_activity WHERE application_name=?',(name,)).fetchone()['n'];conn.commit()
                if count<=1 or time.monotonic()>=end: break
                time.sleep(0.1)
            report['postgres_connections_after_workers_stopped']=count
            report['redis_connections_after_workers_stopped']=client.info('clients')['connected_clients']
            target=Path(os.getenv('RELIABILITY_TASK_LOAD_REPORT',str(tmp_path/'task-load-report.json')))
            target.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            assert count<=1,'Worker 退出后仍有属于本轮测试的数据库连接'
        metric_keys=list(client.scan_iter(match=broker.worker_metrics_key()))
        client.delete(broker.STREAM,*metric_keys,*[f'deepsearch:enqueued:{task}' for task,_ in tasks])
        for task,owner in tasks:
            conn.execute('DELETE FROM task_events WHERE task_id=?',(task,))
            conn.execute('DELETE FROM tasks WHERE task_id=?',(task,))
        conn.commit()
        server.shutdown();server.server_close();conn.close();broker.redis_client.cache_clear()
