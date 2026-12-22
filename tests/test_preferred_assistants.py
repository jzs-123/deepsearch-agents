"""验证前端指定子智能体偏好（preferred_assistants）的校验、持久化与指令注入。"""

import uuid

import pytest
from fastapi.testclient import TestClient

from app.agent.main_agent import (
    ALLOWED_ASSISTANTS,
    ALLOWED_CAPABILITIES,
    build_preferred_assistants_instruction,
    build_preferred_capabilities_instruction,
    normalize_preferred_assistants,
    normalize_preferred_capabilities,
)
from app.api import server, task_store
from app.security.auth import Identity
from app.utils import history_manager


def test_normalize_preferred_assistants_deduplicates_and_validates():
    assert normalize_preferred_assistants(None) == []
    assert normalize_preferred_assistants([]) == []
    assert normalize_preferred_assistants(["网络搜索助手", " ", "知识库助手", "网络搜索助手"]) == [
        "网络搜索助手",
        "知识库助手",
    ]
    assert set(ALLOWED_ASSISTANTS) == {"网络搜索助手", "数据库查询助手", "知识库助手"}

    with pytest.raises(ValueError, match="不支持的子智能体名称"):
        normalize_preferred_assistants(["未知助手"])


def test_build_preferred_assistants_instruction_formats_prompt_suffix():
    assert build_preferred_assistants_instruction([]) == ""
    instruction = build_preferred_assistants_instruction(["网络搜索助手", "数据库查询助手"])
    assert "【用户指定优先使用的助手】" in instruction
    assert "网络搜索助手、数据库查询助手" in instruction


def test_normalize_and_build_preferred_capabilities():
    assert normalize_preferred_capabilities(None) == []
    assert normalize_preferred_capabilities(["attachment_analysis", " ", "report_delivery", "attachment_analysis"]) == [
        "attachment_analysis",
        "report_delivery",
    ]
    assert set(ALLOWED_CAPABILITIES) == {"attachment_analysis", "report_delivery"}

    with pytest.raises(ValueError, match="不支持的能力标识"):
        normalize_preferred_capabilities(["unknown_cap"])

    assert build_preferred_capabilities_instruction([]) == ""
    instruction = build_preferred_capabilities_instruction(["attachment_analysis", "report_delivery"])
    assert "【用户指定开启的工作流能力】" in instruction
    assert "read_file_content" in instruction
    assert "convert_md_to_pdf" in instruction


def test_task_store_persists_preferred_assistants():
    identity = Identity(user_id="test_pref_user", tenant_id="test_pref_tenant", authenticated=True)
    thread_id = f"pref_{uuid.uuid4().hex}"
    history_manager.upsert_session(thread_id, "测试会话", identity.user_id, identity.tenant_id)

    task_id = task_store.create_task(
        thread_id,
        identity,
        "查询药品库存",
        preferred_assistants=["数据库查询助手", "知识库助手"],
        preferred_capabilities=["report_delivery"],
    )
    snapshot = task_store.get_task(task_id, identity)
    assert snapshot is not None
    assert snapshot["preferred_assistants"] == ["数据库查询助手", "知识库助手"]
    assert snapshot["preferred_capabilities"] == ["report_delivery"]

    default_task_id = task_store.create_task(thread_id, identity, "默认路由查询")
    default_snapshot = task_store.get_task(default_task_id, identity)
    assert default_snapshot is not None
    assert default_snapshot["preferred_assistants"] == []
    assert default_snapshot["preferred_capabilities"] == []


def test_api_task_validates_and_forwards_preferred_assistants(monkeypatch):
    captured: dict[str, object] = {}

    async def fake_run_deep_agent(
        query,
        session_id,
        identity=None,
        *,
        preferred_assistants=None,
        preferred_capabilities=None,
    ):
        captured["query"] = query
        captured["session_id"] = session_id
        captured["preferred_assistants"] = preferred_assistants
        captured["preferred_capabilities"] = preferred_capabilities
        return "ok"

    monkeypatch.setattr(server, "run_deep_agent", fake_run_deep_agent)
    monkeypatch.setattr(server.settings, "auth_enabled", False)
    monkeypatch.setattr(server.settings, "task_backend", "local")

    with TestClient(server.app) as client:
        bad = client.post(
            "/api/task",
            json={"query": "测试非法助手", "preferred_assistants": ["不存在的助手"]},
        )
        assert bad.status_code == 400
        assert "不支持的子智能体名称" in bad.json()["detail"]

        bad_cap = client.post(
            "/api/task",
            json={"query": "测试非法能力", "preferred_capabilities": ["bad_cap"]},
        )
        assert bad_cap.status_code == 400
        assert "不支持的能力标识" in bad_cap.json()["detail"]

        ok = client.post(
            "/api/task",
            json={
                "query": "检索跨境电商趋势",
                "preferred_assistants": ["网络搜索助手", "网络搜索助手"],
                "preferred_capabilities": ["attachment_analysis", "report_delivery"],
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["status"] == "started"

        snap = client.get(f"/api/tasks/{body['task_id']}")
        assert snap.status_code == 200
        assert snap.json()["preferred_assistants"] == ["网络搜索助手"]
        assert snap.json()["preferred_capabilities"] == ["attachment_analysis", "report_delivery"]

    assert captured.get("query") == "检索跨境电商趋势"
    assert captured.get("preferred_assistants") == ["网络搜索助手"]
    assert captured.get("preferred_capabilities") == ["attachment_analysis", "report_delivery"]
