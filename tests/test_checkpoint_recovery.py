import asyncio

from langgraph.graph import StateGraph,START,END
from typing import TypedDict

from app.agent import checkpoints
from app.security.auth import Identity


def test_persistent_parallel_pending_writes_resume_after_reopening(tmp_path,monkeypatch):
    monkeypatch.setattr(checkpoints,'settings',checkpoints.settings.model_copy(update={'checkpoint_database_url':'','checkpoint_sqlite_path':str(tmp_path/'checkpoints.db')}))
    class State(TypedDict):
        db:str
        web:str
    executions=[]
    fail=[True]
    async def db(state):
        executions.append('db')
        return {'db':'500'}
    async def web(state):
        await asyncio.sleep(0.02)
        if fail[0]: raise RuntimeError('network unavailable')
        return {'web':'done'}
    builder=StateGraph(State)
    builder.add_node('database',db);builder.add_node('network',web)
    builder.add_edge(START,'database');builder.add_edge(START,'network')
    builder.add_edge('database',END);builder.add_edge('network',END)
    config={'configurable':{'thread_id':checkpoints.execution_id('task',Identity('a','tenant'))}}
    async def run():
        async with checkpoints.checkpoint_saver() as saver:
            graph=builder.compile(checkpointer=saver)
            try: await graph.ainvoke({},config)
            except RuntimeError: pass
        fail[0]=False
        async with checkpoints.checkpoint_saver() as saver:
            graph=builder.compile(checkpointer=saver)
            result=await graph.ainvoke(None,config)
            assert result=={'db':'500','web':'done'}
    asyncio.run(run())
    assert executions==['db']
    assert checkpoints.execution_id('task',Identity('a','tenant')) != checkpoints.execution_id('task',Identity('b','tenant'))
