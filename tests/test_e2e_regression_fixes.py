"""回归测试：验证 RAG 源文档误填 artifacts 降级过滤、伪造文件仍拦截、单源 SQL 表格直出不被 unverified 覆写。"""

import asyncio
import uuid
from contextlib import asynccontextmanager

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import main_agent as main_module
from app.agent.evidence import register_source
from app.agent.result import AgentResult, ArtifactRef, FactClaim, StructuredResultError
from app.agent.sql_query import database_run
from app.security.auth import Identity


def test_rag_source_in_artifacts_is_stripped_without_failing(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "project_root_path", tmp_path)
    (tmp_path / "skills").mkdir(exist_ok=True)

    @asynccontextmanager
    async def fake_saver():
        yield InMemorySaver()

    monkeypatch.setattr(main_module, "checkpoint_saver", fake_saver)

    class FakeAgent:
        async def astream(self, payload, config):
            src = register_source(
                "rag",
                "rag://default/贝莱德2026报告.pdf",
                "贝莱德2026报告.pdf",
                "人工智能正在推动创纪录的投资热潮。",
                document_key="贝莱德2026报告.pdf",
            )
            yield {
                "model": {
                    "structured_response": AgentResult(
                        status="success",
                        answer="贝莱德报告指出人工智能正推动创纪录的投资热潮。",
                        sources=[src],
                        artifacts=[ArtifactRef(path="贝莱德2026报告.pdf", title="源文档")],
                    ).model_dump()
                }
            }

    monkeypatch.setattr(main_module, "main_agent", FakeAgent())
    identity = Identity(user_id="reg_u1", tenant_id="reg_t1", authenticated=True)
    result = asyncio.run(main_module.run_deep_agent("概括贝莱德报告", f"reg_rag_{uuid.uuid4().hex}", identity))
    assert result.status == "success"
    assert "创纪录的投资热潮" in result.answer
    assert result.artifacts == []
    assert any(s.type == "rag" for s in result.sources)


def test_fabricated_artifact_still_raises_structured_result_error(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "project_root_path", tmp_path)
    (tmp_path / "skills").mkdir(exist_ok=True)

    @asynccontextmanager
    async def fake_saver():
        yield InMemorySaver()

    monkeypatch.setattr(main_module, "checkpoint_saver", fake_saver)

    class FakeAgent:
        async def astream(self, payload, config):
            yield {
                "model": {
                    "structured_response": AgentResult(
                        status="success",
                        answer="已生成报告",
                        artifacts=[ArtifactRef(path="fabricated_report.pdf", title="伪造报告")],
                    ).model_dump()
                }
            }

    monkeypatch.setattr(main_module, "main_agent", FakeAgent())
    identity = Identity(user_id="reg_u2", tenant_id="reg_t2", authenticated=True)
    with pytest.raises(StructuredResultError, match="生成文件不存在"):
        asyncio.run(main_module.run_deep_agent("生成报告", f"reg_fab_{uuid.uuid4().hex}", identity))


def test_direct_sql_table_not_overwritten_by_unverified_model_claims(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "project_root_path", tmp_path)
    (tmp_path / "skills").mkdir(exist_ok=True)

    @asynccontextmanager
    async def fake_saver():
        yield InMemorySaver()

    monkeypatch.setattr(main_module, "checkpoint_saver", fake_saver)

    class FakeAgent:
        async def astream(self, payload, config):
            db_scope = database_run.get()
            assert db_scope is not None
            csv_name = "database-test1234.csv"
            session_dirs = list((tmp_path / "output").glob("session_*"))
            assert session_dirs
            (session_dirs[0] / csv_name).write_text("therapeutic_area,total\n中成药/感冒,1200000.00\n", encoding="utf-8")
            db_scope.result = '{"status": "success"}'
            db_scope.response_mode = "table"
            db_scope.status = "success"
            db_scope.artifact = csv_name
            db_scope.answer = "查询返回 1 条记录。\n\n| therapeutic_area | total |\n| --- | --- |\n| 中成药/感冒 | 1200000.00 |"
            src = register_source("database", csv_name, "数据库查询原始结果", db_scope.answer)
            yield {
                "model": {
                    "structured_response": AgentResult(
                        status="success",
                        answer="模型摘要",
                        sources=[src],
                        artifacts=[ArtifactRef(path=csv_name, title="数据库查询原始结果")],
                        claims=[
                            FactClaim(
                                claim_id="c1",
                                subject="中成药/感冒",
                                attribute="total_amount",
                                value="1200000.00",
                                quote="| 中成药/感冒 | 1200000.00 |",
                                evidence_ids=[src.source_id],
                            )
                        ],
                    ).model_dump()
                }
            }

    monkeypatch.setattr(main_module, "main_agent", FakeAgent())
    identity = Identity(user_id="reg_u3", tenant_id="reg_t3", authenticated=True)
    result = asyncio.run(main_module.run_deep_agent("统计治疗领域销售额", f"reg_sql_{uuid.uuid4().hex}", identity))
    assert result.status == "success"
    assert "| 中成药/感冒 | 1200000.00 |" in result.answer
    assert "跨来源核验结果" not in result.answer
    assert not result.warnings
    assert len(result.artifacts) == 1
    assert any(s.type == "database" for s in result.sources)


def test_single_source_sql_analysis_mode_not_overwritten_by_unverified_claims(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "project_root_path", tmp_path)
    (tmp_path / "skills").mkdir(exist_ok=True)

    @asynccontextmanager
    async def fake_saver():
        yield InMemorySaver()

    monkeypatch.setattr(main_module, "checkpoint_saver", fake_saver)

    class FakeAgent:
        async def astream(self, payload, config):
            db_scope = database_run.get()
            assert db_scope is not None
            csv_name = "database-agg5678.csv"
            session_dirs = list((tmp_path / "output").glob("session_*"))
            assert session_dirs
            (session_dirs[0] / csv_name).write_text("therapeutic_area,_col_1,_col_2\n中成药/感冒,1200000.00,60000\n", encoding="utf-8")
            db_scope.result = '{"status": "success"}'
            db_scope.response_mode = "analysis"
            db_scope.status = "success"
            db_scope.artifact = csv_name
            db_scope.answer = "查询返回 1 条记录。"
            src = register_source("database", csv_name, "数据库查询原始结果", "| therapeutic_area | _col_1 | _col_2 |\n| 中成药/感冒 | 1200000.00 | 60000 |")
            yield {
                "model": {
                    "structured_response": AgentResult(
                        status="success",
                        answer="中成药/感冒治疗领域销售额最高，为 1,200,000.00 元，销量 60,000 件。",
                        sources=[src],
                        artifacts=[ArtifactRef(path=csv_name, title="数据库查询原始结果")],
                        claims=[
                            FactClaim(
                                claim_id="c1",
                                subject="中成药/感冒",
                                attribute="销售总额(_col_1)",
                                value="1200000.00",
                                unit="元",
                                quote="| 中成药/感冒 | 1200000.00 | 60000 |",
                                evidence_ids=[src.source_id],
                            )
                        ],
                    ).model_dump()
                }
            }

    monkeypatch.setattr(main_module, "main_agent", FakeAgent())
    identity = Identity(user_id="reg_u4", tenant_id="reg_t4", authenticated=True)
    result = asyncio.run(main_module.run_deep_agent("统计治疗领域销售额排名前5", f"reg_sql_ana_{uuid.uuid4().hex}", identity))
    assert result.status == "success"
    assert "1,200,000.00" in result.answer
    assert "跨来源核验结果" not in result.answer
    assert not result.warnings
    assert len(result.artifacts) == 1
    assert any(s.type == "database" for s in result.sources)


def test_single_source_sql_rereading_own_csv_not_flagged_unverified(monkeypatch, tmp_path):
    monkeypatch.setattr(main_module, "project_root_path", tmp_path)
    (tmp_path / "skills").mkdir(exist_ok=True)

    @asynccontextmanager
    async def fake_saver():
        yield InMemorySaver()

    monkeypatch.setattr(main_module, "checkpoint_saver", fake_saver)

    class FakeAgent:
        async def astream(self, payload, config):
            db_scope = database_run.get()
            assert db_scope is not None
            csv_name = "database-own9999.csv"
            session_dirs = list((tmp_path / "output").glob("session_*"))
            assert session_dirs
            (session_dirs[0] / csv_name).write_text("therapeutic_area,total\n中成药/感冒,1200000.00\n", encoding="utf-8")
            db_scope.result = '{"status": "success"}'
            db_scope.response_mode = "analysis"
            db_scope.status = "success"
            db_scope.artifact = csv_name
            db_scope.answer = "查询返回 1 条记录。"
            src_db = register_source("database", csv_name, "数据库查询原始结果", "| 中成药/感冒 | 1200000.00 |")
            # 模拟主 Agent 又调 read_file_content 回读同一个 database CSV 文件
            src_own_upload = register_source("upload", f"/{csv_name}", csv_name, "therapeutic_area,total\n中成药/感冒,1200000.00\n")
            yield {
                "model": {
                    "structured_response": AgentResult(
                        status="success",
                        answer="统计结果：中成药/感冒 1,200,000.00 元。",
                        sources=[src_db, src_own_upload],
                        artifacts=[ArtifactRef(path=csv_name, title="数据库查询原始结果")],
                        claims=[
                            FactClaim(
                                claim_id="c1",
                                subject="中成药/感冒",
                                attribute="总销售额",
                                value="1200000.00",
                                unit="元",
                                quote="中成药/感冒,1200000.00",
                                evidence_ids=[src_own_upload.source_id],
                            )
                        ],
                    ).model_dump()
                }
            }

    monkeypatch.setattr(main_module, "main_agent", FakeAgent())
    identity = Identity(user_id="reg_u5", tenant_id="reg_t5", authenticated=True)
    result = asyncio.run(main_module.run_deep_agent("统计治疗领域销售额", f"reg_sql_own_{uuid.uuid4().hex}", identity))
    assert result.status == "success"
    assert "1,200,000.00" in result.answer
    assert "跨来源核验结果" not in result.answer
    assert not result.warnings
