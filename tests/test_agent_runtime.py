import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from app.agent.runtime import Execution, SubtaskMiddleware, execution, error_code


def test_parallel_fast_result_survives_slow_timeout(monkeypatch):
    import app.agent.runtime as runtime
    monkeypatch.setattr(runtime, "settings", SimpleNamespace(agent_timeout_seconds=1, agent_max_parallel_subagents=2,
        subagent_timeout_seconds=0.08, agent_max_subagent_calls=5))
    async def run():
        scope = Execution()
        token = execution.set(scope)
        fast_done = asyncio.Event()
        slow_started = asyncio.Event()
        async def fast(request):
            await slow_started.wait()
            fast_done.set()
            return ToolMessage(content="库存 500", tool_call_id="fast")
        async def slow(request):
            slow_started.set()
            await fast_done.wait()
            await asyncio.sleep(1)
        middleware = SubtaskMiddleware()
        def request(name): return SimpleNamespace(tool_call={"name":"task", "id":name, "args":{"subagent_type":name}})
        try:
            results = await asyncio.gather(middleware.awrap_tool_call(request("fast"), fast), middleware.awrap_tool_call(request("slow"), slow))
            assert "EXECUTION_TIMEOUT" in results[1].content
            output = scope.partial("网络超时")
            assert output.status == "partial" and "库存 500" in output.answer
            scope.required.add("slow")
            assert scope.partial("必要来源缺失").status == "failed"
        finally:
            execution.reset(token)
    asyncio.run(run())


@pytest.mark.parametrize("error,code", [(TimeoutError(),"EXECUTION_TIMEOUT"),
    (type("APITimeoutError",(Exception,),{})(),"EXECUTION_TIMEOUT"),
    (type("RateLimitError",(Exception,),{})(),"UPSTREAM_RATE_LIMIT")])
def test_sdk_errors_are_classified(error, code):
    assert error_code(error) == code


def test_parallel_branches_write_same_filename_without_overwriting_and_resume_replaces_outcome(tmp_path):
    from app.api.context import set_session_context,get_session_context,reset_session_context
    from pathlib import Path
    async def run():
        scope=Execution()
        scope_token=execution.set(scope)
        session_token=set_session_context(str(tmp_path))
        async def handler(request):
            path=Path(get_session_context())/'result.md'
            await asyncio.sleep(0.01)
            path.write_text(request.tool_call['id'],encoding='utf-8')
            return ToolMessage(content=str(path),tool_call_id=request.tool_call['id'])
        middleware=SubtaskMiddleware()
        def request(key): return SimpleNamespace(tool_call={'name':'task','id':key,'args':{'subagent_type':'web'}})
        try:
            await asyncio.gather(*(middleware.awrap_tool_call(request(key),handler) for key in ('one','two')))
            assert {path.read_text() for path in tmp_path.glob('branches/*/result.md')}=={'one','two'}
            assert get_session_context()==str(tmp_path)
            scope.outcomes[0]['status']='failed'
            await middleware.awrap_tool_call(request(scope.outcomes[0]['subtask_id']),handler)
            assert len(scope.outcomes)==2 and all(item['status']=='success' for item in scope.outcomes)
        finally:
            reset_session_context(session_token);execution.reset(scope_token)
    asyncio.run(run())


def test_resume_keeps_original_wall_clock_deadline(tmp_path):
    scope=Execution(state_path=tmp_path/'state.json')
    scope.persist()
    recovered=Execution(state_path=scope.state_path)
    recovered.restore()
    assert recovered.deadline_utc==scope.deadline_utc
    assert recovered.remaining()<=scope.remaining()+0.02


def test_child_tool_failure_cannot_be_reported_as_successful_source():
    async def run():
        scope=Execution()
        token=execution.set(scope)
        middleware=SubtaskMiddleware()
        async def failed_tool(request):
            return ToolMessage(content='network failed',status='error',tool_call_id='search')
        async def child(request):
            await middleware.awrap_tool_call(SimpleNamespace(tool_call={'name':'internet_search','id':'search'}),failed_tool)
            return ToolMessage(content='未获得网络结果',tool_call_id='web')
        try:
            await middleware.awrap_tool_call(SimpleNamespace(tool_call={'name':'task','id':'web','args':{'subagent_type':'web'}}),child)
            assert scope.partial('全部失败').status=='failed'
        finally: execution.reset(token)
    asyncio.run(run())
