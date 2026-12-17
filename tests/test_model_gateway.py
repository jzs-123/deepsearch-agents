import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.agent.runtime import Execution, BudgetExceeded, execution
from app.core import model_gateway as gateway


@pytest.fixture
def isolated_gateway(monkeypatch):
    config = gateway.settings.model_copy(update={"llm_max_concurrent":4,"llm_max_concurrent_per_user":4,
        "llm_requests_per_minute":1000,"llm_tokens_per_minute":1000000,
        "llm_queue_timeout_seconds":2,"llm_retry_attempts":1,"circuit_failure_threshold":3})
    monkeypatch.setattr(gateway,"settings",config)
    monkeypatch.setattr(gateway,"gate",gateway.LocalGate())
    monkeypatch.setattr(gateway,"_breakers",{})
    return config


def test_two_hundred_requests_obey_inflight_limit(isolated_gateway):
    async def run():
        active=peak=0
        durations=[]
        started=time.monotonic()
        async def upstream(request):
            nonlocal active,peak
            active+=1; peak=max(peak,active)
            await asyncio.sleep(0.001)
            active-=1
            assert request.extensions['timeout']['connect']<=10
            return httpx.Response(200,json={"ok":True})
        async with httpx.AsyncClient(transport=gateway.GovernedAsyncTransport(httpx.MockTransport(upstream))) as client:
            async def request():
                begin=time.monotonic()
                response=await client.post('https://example.test/chat/completions',json={'messages':[{'content':'test'}]})
                durations.append(time.monotonic()-begin)
                return response
            responses=await asyncio.gather(*[request() for _ in range(200)])
        assert all(response.status_code==200 for response in responses)
        assert peak<=4 and not any(gateway.gate.active.values())
        report_path=os.getenv('RELIABILITY_LOAD_REPORT')
        if report_path:
            elapsed=time.monotonic()-started
            Path(report_path).write_text(json.dumps({'mode':'local_fake_provider','requests':200,'peak_inflight':peak,
                'duration_seconds':elapsed,'throughput_per_second':200/elapsed,'p95_seconds':sorted(durations)[189],
                'error_rate':sum(response.status_code!=200 for response in responses)/200,
                'external_model_cost_usd':0,'actual_provider_capacity_verified':False},indent=2),encoding='utf-8')
    asyncio.run(run())


def test_retry_is_bounded_and_auth_errors_not_retried(isolated_gateway,monkeypatch):
    statuses=[]
    def upstream(request):
        statuses.append(1)
        return httpx.Response(503)
    monkeypatch.setattr(gateway,'retry_delay',lambda *args:0)
    with httpx.Client(transport=gateway.GovernedTransport(httpx.MockTransport(upstream))) as client:
        assert client.post('https://example.test/chat/completions',json={}).status_code==503
    assert len(statuses)==2
    statuses.clear()
    with httpx.Client(transport=gateway.GovernedTransport(httpx.MockTransport(lambda request: (statuses.append(1),httpx.Response(401))[1]))) as client:
        assert client.post('https://auth.test/chat/completions',json={}).status_code==401
    assert len(statuses)==1


def test_model_attempts_share_execution_budget(isolated_gateway,monkeypatch):
    import app.agent.runtime as runtime
    monkeypatch.setattr(runtime,'settings',runtime.settings.model_copy(update={'agent_max_model_calls':1}))
    scope=Execution()
    token=execution.set(scope)
    try:
        scope.charge(100)
        with pytest.raises(BudgetExceeded): scope.charge(100)
        assert scope.model_calls==1
    finally: execution.reset(token)


def test_circuit_cools_down_and_single_probe(isolated_gateway,monkeypatch):
    now=[100.0]
    monkeypatch.setattr(gateway.time,'monotonic',lambda:now[0])
    for _ in range(3): gateway.circuit_finish('p',True)
    with pytest.raises(gateway.CircuitOpen): gateway.circuit_enter('p')
    now[0]+=31
    gateway.circuit_enter('p')
    with pytest.raises(gateway.CircuitOpen): gateway.circuit_enter('p')
    gateway.circuit_finish('p',False)
    gateway.circuit_enter('p')


def test_cancelled_inflight_and_queued_requests_release_permits(isolated_gateway,monkeypatch):
    monkeypatch.setattr(gateway,'settings',isolated_gateway.model_copy(update={'llm_max_concurrent':1}))
    async def run():
        ready=asyncio.Event()
        async def upstream(request):
            ready.set()
            await asyncio.sleep(30)
        async with httpx.AsyncClient(transport=gateway.GovernedAsyncTransport(httpx.MockTransport(upstream))) as client:
            first=asyncio.create_task(client.post('https://cancel.test/chat/completions',json={}))
            await ready.wait()
            waiting=asyncio.create_task(client.post('https://cancel.test/chat/completions',json={}))
            await asyncio.sleep(0.01)
            first.cancel();waiting.cancel()
            await asyncio.gather(first,waiting,return_exceptions=True)
        assert not any(gateway.gate.active.values()) and not any(gateway.gate.users.values())
    asyncio.run(run())


def test_user_and_tenant_limits_preserve_other_users_capacity(isolated_gateway,monkeypatch):
    monkeypatch.setattr(gateway,'settings',isolated_gateway.model_copy(update={'llm_max_concurrent_per_user':1,'llm_max_concurrent_per_tenant':2}))
    limiter=gateway.LocalGate()
    assert limiter.acquire('p',('a','one'),10,'1')
    assert not limiter.acquire('p',('a','one'),10,'2')
    assert limiter.acquire('p',('a','two'),10,'2')
    assert not limiter.acquire('p',('a','three'),10,'3')
    assert limiter.acquire('p',('b','one'),10,'3')
