"""P0 企业级止血与底座加固专项单元测试。"""

import asyncio
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.agent import checkpoints
from app.agent.runtime import Execution, execution
from app.core import model_gateway as gateway
from app.core.config import settings
from app.memory.manager import MemoryManager
from app.memory.store import PersistentMemoryStore
from app.memory.tools import forget_memory, recall_memory, save_memory
from app.rag.config import RagConfig
from app.rag.embedding import HashEmbedder
from app.rag.pipeline import RagPipeline
from app.rag.qdrant_store import EmbeddingMismatchError as QdrantEmbeddingMismatchError
from app.rag.vectorstore import EmbeddingMismatchError as VectorEmbeddingMismatchError
from app.security.auth import Identity, reset_identity_context, set_identity_context
from app.utils.postgres_connection import translate_placeholders
from app.utils.sql_guard import assert_readonly_sql


def test_rag_source_id_exposed_to_agent_and_registered_in_evidence(tmp_path, monkeypatch):
    from app.tools import rag_tools

    doc = tmp_path / "policy.md"
    doc.write_text("# 退换货规则\n\n七天无理由退货需保持商品完好，退款在3个工作日内原路退回。", encoding="utf-8")
    cfg = RagConfig(
        data_dir=tmp_path / "rag_data",
        default_kb="p0_kb",
        embedding_provider="hash",
        embedding_dim=64,
        min_score=0.0,
        audit_enabled=False,
        cache_enabled=False,
        time_policy_enabled=False,
    )
    pipeline = RagPipeline(kb="p0_kb", config=cfg, embedder=HashEmbedder(dim=64), create=True)
    pipeline.ingest(doc)
    monkeypatch.setattr(rag_tools, "_open_pipeline_for_query", lambda kb_name: pipeline)

    scope = Execution()
    token = execution.set(scope)
    try:
        output = rag_tools.search_knowledge_base.invoke({"question": "退货几个工作日退款", "kb_name": "p0_kb", "top_n": 2})
        assert "source_id:" in output
        assert len(scope.evidence) >= 1
        registered_id = next(iter(scope.evidence.keys()))
        assert f"source_id:{registered_id}" in output
    finally:
        execution.reset(token)


def test_memory_tools_return_key_and_forget_is_accurate(tmp_path, monkeypatch):
    from app.memory import manager as mgr_module

    store = PersistentMemoryStore(db_path=str(tmp_path / "mem.db"))
    manager = MemoryManager(store=store)
    monkeypatch.setattr(mgr_module, "_manager", manager)
    identity = Identity(user_id="u1", tenant_id="t1", authenticated=True)
    token = set_identity_context(identity)
    try:
        saved = save_memory.invoke({"content": "用户偏好导出中文 PDF 报告", "kind": "preference"})
        assert "key=" in saved
        key = saved.split("key=", 1)[1].split(")", 1)[0]
        recalled = recall_memory.invoke({"query": "PDF 报告"})
        assert f"(key={key})" in recalled
        assert manager.forget(identity, key) is True
        assert manager.forget(identity, key) is False
        not_found = forget_memory.invoke({"key": "nonexistent_key"})
        assert "未找到" in not_found
    finally:
        reset_identity_context(token)


def test_execution_resume_preserves_assistants_flag_and_recomputes_expired_wall_clock(tmp_path):
    state_path = tmp_path / "run.json"
    scope = Execution(state_path=state_path)
    scope.used_assistants.append("网络搜索助手")
    scope.assistant_saved = True
    scope.deadline_utc = time.time() - 60  # 模拟宕机排队 60s 导致旧墙钟过期
    scope.deadline = time.monotonic() + 120  # 中断前实际还剩 120s 预算
    scope.persist()

    # 普通 restore 保持旧墙钟语义
    plain = Execution(state_path=state_path)
    plain.restore(resume=False)
    assert plain.remaining() == 0
    assert "网络搜索助手" in plain.used_assistants
    assert plain.assistant_saved is True

    # 明确 resume=True 时，按中断前剩余预算恢复执行窗口，避免立即秒超时
    resumed = Execution(state_path=state_path)
    resumed.restore(resume=True)
    assert resumed.remaining() > 100


def test_qdrant_and_vectorstore_share_single_embedding_mismatch_error():
    assert QdrantEmbeddingMismatchError is VectorEmbeddingMismatchError


def test_rag_pipeline_concurrent_search_isolates_debug_and_policy(tmp_path):
    doc1 = tmp_path / "a.md"
    doc1.write_text("---\n部门: 风控\n---\n风控规则要求双人复核大额放款。", encoding="utf-8")
    doc2 = tmp_path / "b.md"
    doc2.write_text("---\n部门: 财务\n---\n财务报销需在每月25日前提交发票。", encoding="utf-8")
    cfg = RagConfig(
        data_dir=tmp_path / "rag_data",
        default_kb="iso_kb",
        embedding_provider="hash",
        embedding_dim=64,
        min_score=0.0,
        audit_enabled=False,
        cache_enabled=True,
        time_policy_enabled=False,
    )
    pipeline = RagPipeline(kb="iso_kb", config=cfg, embedder=HashEmbedder(dim=64), create=True)
    pipeline.ingest(tmp_path)

    async def worker(query: str, dept: str):
        pipeline.search(query, filter={"部门": dept}, top_n=2)
        await asyncio.sleep(0.02)
        return pipeline.last_search_debug

    async def run():
        d1, d2 = await asyncio.gather(
            worker("大额放款复核", "风控"),
            worker("报销发票日期", "财务"),
        )
        assert d1["filter"] == {"部门": "风控"}
        assert d2["filter"] == {"部门": "财务"}
        # 共享 cache.result_policy 不再被 search 原地污染
        assert pipeline.cache.result_policy == ""

    asyncio.run(run())


def test_sql_guard_ast_allows_safe_queries_and_blocks_injections():
    # 不再误杀 REPLACE() 函数和字符串字面量里的关键词
    safe_sql = "SELECT REPLACE(name, 'a', 'b') AS clean_name FROM drugs WHERE status = 'DELETE'"
    assert assert_readonly_sql(safe_sql) == safe_sql
    assert assert_readonly_sql("WITH top_d AS (SELECT id FROM drugs) SELECT * FROM top_d")
    assert assert_readonly_sql("SHOW TABLES") == "SHOW TABLES"
    assert assert_readonly_sql("EXPLAIN SELECT * FROM drugs")

    # 严格拦截多语句、写操作、加锁、文件导出与高危函数
    for bad in (
        "SELECT 1; DROP TABLE drugs",
        "DELETE FROM drugs WHERE id = 1",
        "UPDATE drugs SET price = 0",
        "SELECT * FROM drugs INTO OUTFILE '/tmp/dump.csv'",
        "SELECT LOAD_FILE('/etc/passwd')",
        "SELECT * FROM drugs FOR UPDATE",
        "EXPLAIN DELETE FROM drugs",
        "SELECT SLEEP(10)",
    ):
        with pytest.raises(ValueError):
            assert_readonly_sql(bad)


def test_translate_placeholders_skips_literals_and_comments():
    sql = "SELECT '?' AS q, \"col?\" FROM t -- comment ?\n/* block ? */ WHERE a = ? AND b = 'it''s ok?'"
    translated = translate_placeholders(sql)
    assert translated == "SELECT '?' AS q, \"col?\" FROM t -- comment ?\n/* block ? */ WHERE a = %s AND b = 'it''s ok?'"


def test_model_gateway_preserves_streaming_and_task_deadline_does_not_trip_circuit(monkeypatch):
    config = gateway.settings.model_copy(
        update={"llm_retry_attempts": 1, "circuit_failure_threshold": 1, "llm_max_concurrent": 4}
    )
    monkeypatch.setattr(gateway, "settings", config)
    monkeypatch.setattr(gateway, "gate", gateway.LocalGate())
    monkeypatch.setattr(gateway, "_breakers", {})

    class _StreamBody(httpx.AsyncByteStream):
        def __init__(self):
            self.chunks_read = 0

        async def __aiter__(self):
            for chunk in (b"data: hello\n\n", b"data: world\n\n"):
                self.chunks_read += 1
                yield chunk

    stream_body = _StreamBody()

    async def upstream(request):
        return httpx.Response(200, stream=stream_body)

    async def run_stream():
        async with httpx.AsyncClient(transport=gateway.GovernedAsyncTransport(httpx.MockTransport(upstream))) as client:
            async with client.stream(
                "POST", "https://stream.test/chat/completions", json={"stream": True, "messages": [{"content": "hi"}]}
            ) as resp:
                # 响应进入上下文时尚未被 gateway 强制读完
                assert stream_body.chunks_read == 0
                collected = [chunk async for chunk in resp.aiter_text()]
                assert "".join(collected) == "data: hello\n\ndata: world\n\n"
                assert stream_body.chunks_read == 2

    asyncio.run(run_stream())

    # 任务期限已到不应累加供应商熔断失败计数
    expired_scope = Execution(deadline=time.monotonic() - 1)
    token = execution.set(expired_scope)
    try:
        async def run_expired():
            async with httpx.AsyncClient(
                transport=gateway.GovernedAsyncTransport(httpx.MockTransport(lambda req: httpx.Response(200)))
            ) as client:
                with pytest.raises(TimeoutError):
                    await client.post("https://deadline.test/chat/completions", json={"messages": [{"content": "hi"}]})

        asyncio.run(run_expired())
        assert gateway._breakers.get("deadline.test", {}).get("failures", 0) == 0
    finally:
        execution.reset(token)


def test_checkpoint_pg_setup_runs_only_once_per_url():
    checkpoints.reset_checkpoint_init_state()
    calls = {"setup": 0, "locks": 0}

    class _FakeCursor:
        async def fetchone(self):
            return {"locked": True}

        async def close(self):
            pass

    class _FakeConn:
        async def execute(self, sql):
            if "pg_try_advisory_lock" in sql:
                calls["locks"] += 1
            return _FakeCursor()

    class _FakeSaver:
        def __init__(self):
            self.conn = _FakeConn()

        async def setup(self):
            calls["setup"] += 1

    async def run():
        saver = _FakeSaver()
        await checkpoints._setup_pg_once(saver, "postgresql://unit-test/db")
        await checkpoints._setup_pg_once(saver, "postgresql://unit-test/db")

    asyncio.run(run())
    assert calls["setup"] == 1
    assert calls["locks"] == 1
    checkpoints.reset_checkpoint_init_state()


def test_server_paths_and_bounded_lock_pool_and_deprecated_cleanup(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder-key")
    monkeypatch.setenv("TAVILY_API_KEY", "test-placeholder-key")
    monkeypatch.setattr(settings, "openai_api_key", "test-placeholder-key")
    monkeypatch.setattr(settings, "tavily_api_key", "test-placeholder-key")
    from app.api import server
    from app.tools import db_tools

    assert Path(server.output_dir) == Path(settings.output_dir)
    assert Path(server.updated_dir) == Path(settings.updated_dir)
    assert not (Path(__file__).resolve().parents[1] / "app" / "tools" / "ragflow_tools.py").exists()

    pool = server._BoundedLockPool(max_entries=4)
    for idx in range(10):
        _ = pool[f"k{idx}"]
    assert len(pool) <= 4

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # 缺少 MySQL 真实连接但应先触发 DeprecationWarning
        try:
            db_tools.execute_sql_query.invoke({"query": "DELETE FROM t"})
        except Exception:
            pass
    assert any(issubclass(item.category, DeprecationWarning) for item in caught)


def test_model_gateway_resolves_system_proxy_and_bypasses_loopback(monkeypatch):
    monkeypatch.setattr(gateway, "getproxies", lambda: {"https": "http://127.0.0.1:7890", "http": "http://127.0.0.1:7890"})
    monkeypatch.setattr(gateway, "proxy_bypass", lambda host: False)
    assert gateway._resolve_proxy_for_url("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions") == "http://127.0.0.1:7890"
    assert gateway._resolve_proxy_for_url("http://127.0.0.1:8000/v1/chat/completions") is None
    assert gateway._resolve_proxy_for_url("http://localhost:11434/v1/chat/completions") is None


def test_model_gateway_relays_gemini_thought_signature_across_tool_turns(monkeypatch):
    import json

    monkeypatch.setattr(gateway, "gate", gateway.LocalGate())
    monkeypatch.setattr(gateway, "_breakers", {})
    gateway._gemini_tool_extras.clear()
    seen_bodies = []

    async def upstream(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        if len(seen_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": "call_sig_1",
                                        "type": "function",
                                        "function": {"name": "search", "arguments": "{}"},
                                        "extra_content": {"google": {"thought_signature": "sig-abc-123"}},
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}}]})

    async def run():
        url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        async with httpx.AsyncClient(transport=gateway.GovernedAsyncTransport(httpx.MockTransport(upstream))) as client:
            r1 = await client.post(url, json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]})
            assert r1.status_code == 200
            # 第二轮模拟 langchain-openai 剥离 extra_content 后发请求
            r2 = await client.post(
                url,
                json={
                    "model": "gemini-3.5-flash-lite",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "call_sig_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}],
                        },
                        {"role": "tool", "tool_call_id": "call_sig_1", "content": "result"},
                    ],
                },
            )
            assert r2.status_code == 200

    asyncio.run(run())
    replayed_tc = seen_bodies[1]["messages"][1]["tool_calls"][0]
    assert replayed_tc["extra_content"] == {"google": {"thought_signature": "sig-abc-123"}}
