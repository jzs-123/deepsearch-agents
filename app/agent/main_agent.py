"""
主智能体组装与异步执行模块(企业级重构版)

负责把模型、主提示词、文件类工具、记忆工具和三个专家子智能体组装成 DeepAgent,
并提供 run_deep_agent 作为 API 层调用的统一入口。相比教学版,本模块接入:

1. 持久化长期记忆(PersistentMemoryStore 注入 create_deep_agent 的 store)
2. 上下文装配(ContextManager:长期记忆召回 + 历史重放 + Token 预算裁剪)
3. 结构化日志与指标埋点
4. 身份/租户上下文(供记忆工具隔离用户数据)
"""

import asyncio
import json
import shutil
import uuid
from pathlib import Path
from urllib.parse import urlparse

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.structured_output import ToolStrategy
from app.agent.result import AgentResult, ArtifactRef, StructuredResultError, retry_structure, structure_retry_budget
from app.agent.sql_query import DatabaseRun, database_run
from app.agent.runtime import Execution, SubtaskMiddleware, execution, error_code
from app.agent.checkpoints import checkpoint_saver, execution_id
from app.api.task_store import current_task_id
from app.core.config import settings
from app.utils.path_utils import resolve_path

from app.agent.llm import model
from app.agent.prompts import main_agent_content
from app.agent.subagents.database_query_agent import database_query_agent
from app.agent.subagents.knowledge_base_agent import knowledge_base_agent
from app.agent.subagents.network_search_agent import network_search_agent
from app.api.context import (
    get_session_context,
    reset_session_context,
    set_session_context,
    set_thread_context,
)
from app.api.monitor import monitor
from app.context.manager import get_context_manager
from app.core.logging import bind_thread_id, get_logger, reset_thread_id
from app.memory.store import get_memory_store
from app.memory.tools import forget_memory, recall_memory, save_memory
from app.observability.metrics import mark_task_cancelled, mark_task_failed, task_timer
from app.security.auth import (
    Identity,
    reset_identity_context,
    set_identity_context,
)

# 文件类工具由主智能体直接掌握,负责读取上传附件和生成最终交付文档
from app.tools.markdown_tools import generate_markdown
from app.tools.pdf_tools import convert_md_to_pdf
from app.tools.upload_file_read_tool import read_file_content
from app.utils.history_manager import save_message, upsert_session

logger = get_logger("agent.main")

# 当前文件位于 app/agent/main_agent.py,parents[1] 即 app 目录(工作根目录,
# output/updated/data/skills 等都落在其下)
_DEFAULT_PROJECT_ROOT = Path(__file__).parents[1].resolve()
project_root_path = _DEFAULT_PROJECT_ROOT

# Skill 通过 FilesystemBackend 从 app/skills 目录按需加载(渐进式披露):
# 先注入各技能的 name/description,模型判断触发后再读取完整 SKILL.md。
# virtual_mode=True 把内置文件工具约束在当前会话目录内,避免越界读写。
def file_backend(_runtime):
    session_dir = get_session_context()
    if not session_dir:
        raise RuntimeError("Agent 文件访问缺少会话上下文")
    return FilesystemBackend(root_dir=session_dir, virtual_mode=True)

# 主智能体是调度中心:
# 1. tools 放文件交付工具 + 长期记忆工具(模型可主动记忆/回忆/遗忘)
# 2. subagents 放网络、数据库、自研 RAG 知识库三类信息获取助手
# 3. store 注入持久化长期记忆,checkpointer 仅用于单次运行的运行态
# 4. backend+skills 让主智能体按需加载 app/skills 下的领域方法论
main_model = model
if urlparse(settings.openai_base_url).hostname == "api.deepseek.com":
    # DeepSeek 思考模式拒绝 ToolStrategy 的 required 工具选择。
    main_model = model.model_copy(update={
        "extra_body": {**(getattr(model, "extra_body", None) or {}), "thinking": {"type": "disabled"}},
    })
main_agent = create_deep_agent(
    model=main_model,
    system_prompt=main_agent_content["system_prompt"],
    tools=[generate_markdown, convert_md_to_pdf, read_file_content, save_memory, recall_memory, forget_memory],
    checkpointer=InMemorySaver(),
    store=get_memory_store(),
    backend=file_backend,
    skills=["skills"],
    subagents=[database_query_agent, network_search_agent, knowledge_base_agent],
    middleware=[SubtaskMiddleware()],
    response_format=ToolStrategy(AgentResult, handle_errors=retry_structure),
)

ALLOWED_ASSISTANTS: tuple[str, ...] = (
    network_search_agent["name"],
    database_query_agent["name"],
    knowledge_base_agent["name"],
)

ALLOWED_CAPABILITIES: tuple[str, ...] = (
    "attachment_analysis",
    "report_delivery",
)


def normalize_preferred_assistants(assistants: list[str] | None) -> list[str]:
    """校验并去重前端传入的子智能体偏好列表。"""
    if not assistants:
        return []
    allowed = set(ALLOWED_ASSISTANTS)
    normalized: list[str] = []
    for item in assistants:
        name = (item or "").strip()
        if not name:
            continue
        if name not in allowed:
            raise ValueError(f"不支持的子智能体名称: {name}")
        if name not in normalized:
            normalized.append(name)
    return normalized


def normalize_preferred_capabilities(capabilities: list[str] | None) -> list[str]:
    """校验并去重前端传入的扩展能力偏好列表。"""
    if not capabilities:
        return []
    allowed = set(ALLOWED_CAPABILITIES)
    normalized: list[str] = []
    for item in capabilities:
        cap = (item or "").strip()
        if not cap:
            continue
        if cap not in allowed:
            raise ValueError(f"不支持的能力标识: {cap}")
        if cap not in normalized:
            normalized.append(cap)
    return normalized


def build_preferred_assistants_instruction(assistants: list[str] | None) -> str:
    """将用户勾选的子智能体偏好格式化为运行时路由提示，不污染原始用户问题。"""
    normalized = normalize_preferred_assistants(assistants)
    if not normalized:
        return ""
    joined = "、".join(normalized)
    return (
        "\n    【用户指定优先使用的助手】\n"
        f"    用户本次已显式选择：{joined}。\n"
        "    请优先通过上述指定助手完成信息获取与核验；除非所选助手明确无法覆盖问题所需信息，否则不要随意忽略或改用其他信息获取助手。\n"
    )


def build_preferred_capabilities_instruction(capabilities: list[str] | None) -> str:
    """将用户勾选的附件分析/报告交付能力格式化为运行时执行指令。"""
    normalized = normalize_preferred_capabilities(capabilities)
    if not normalized:
        return ""
    lines: list[str] = ["\n    【用户指定开启的工作流能力】"]
    if "attachment_analysis" in normalized:
        lines.append(
            "    - 附件分析：请优先使用文件读取工具（read_file_content）全面读取当前会话已上传的附件，提炼核心观点、关键数据、风险点与待补充信息；若当前工作目录尚未上传附件，请明确提示用户上传文件。"
        )
    if "report_delivery" in normalized:
        lines.append(
            "    - 报告交付：完成信息搜集与分析后，请遵循 report-authoring 规范，依次调用 Markdown 文档生成工具（generate_markdown）和 Markdown 转 PDF 工具（convert_md_to_pdf），在当前工作目录生成结构化 Markdown 与 PDF 报告，并将生成的交付文件路径加入最终 artifacts。"
        )
    return "\n".join(lines) + "\n"


async def run_deep_agent(
    task_query: str,
    session_id: str,
    identity: Identity | None = None,
    *,
    preferred_assistants: list[str] | None = None,
    preferred_capabilities: list[str] | None = None,
):
    async with checkpoint_saver() as saver:
        return await _run_agent(
            task_query,
            session_id,
            identity,
            saver=saver,
            preferred_assistants=preferred_assistants,
            preferred_capabilities=preferred_capabilities,
        )


async def resume_deep_agent(
    task_query: str,
    session_id: str,
    identity: Identity,
    *,
    preferred_assistants: list[str] | None = None,
    preferred_capabilities: list[str] | None = None,
):
    async with checkpoint_saver() as saver:
        return await _run_agent(
            task_query,
            session_id,
            identity,
            saver=saver,
            resume=True,
            preferred_assistants=preferred_assistants,
            preferred_capabilities=preferred_capabilities,
        )


async def _run_agent(
    task_query: str,
    session_id: str,
    identity: Identity | None = None,
    *,
    saver,
    resume=False,
    preferred_assistants: list[str] | None = None,
    preferred_capabilities: list[str] | None = None,
):
    """
    异步流式执行主智能体

    API 层为每次任务传入用户问题和 session_id。本函数负责准备会话目录、复制上传
    文件、装配上下文(长期记忆 + 历史重放 + 预算裁剪),并在流式执行过程中把关键
    事件上报给前端。

    :param task_query: 前端提交的原始任务问题
    :param session_id: 当前任务 ID,用于输出目录和 WebSocket 定向推送
    :param identity: 当前用户身份,用于长期记忆隔离;None 时退化为匿名
    """
    identity = identity or Identity(user_id="anonymous", tenant_id="default")
    logger.info("开始执行会话 session_id=%s user=%s", session_id, identity.user_id)

    # 每个会话独立使用 output/session_{session_id},避免不同用户的产物互相覆盖
    # 若测试覆写了 project_root_path，则优先落在该根目录下；正常运行时统一读取 settings 配置。
    base_output_dir = (
        project_root_path / "output"
        if project_root_path != _DEFAULT_PROJECT_ROOT
        else Path(settings.output_dir)
    )
    base_updated_dir = (
        project_root_path / "updated"
        if project_root_path != _DEFAULT_PROJECT_ROOT
        else Path(settings.updated_dir)
    )
    session_dir = base_output_dir / f"session_{session_id}"
    session_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(project_root_path / "skills", session_dir / "skills", dirs_exist_ok=True)

    session_dir_str = str(session_dir).replace("\\", "/")
    relative_session_dir_str = "/"

    # 上传文件先落在 updated/session_{session_id},执行前复制到本次 output 工作目录
    updated_dir_path = base_updated_dir / f"session_{session_id}"
    updated_info_prompt = ""
    if updated_dir_path.exists():
        files = [f.name for f in updated_dir_path.iterdir() if f.is_file()]
        if files:
            for filename in files:
                shutil.copy2(updated_dir_path / filename, session_dir / filename)
            updated_info_prompt = (
                "\n    [已上传文件] 已加载到工作目录:\n"
                + "\n".join([f"    - {f}" for f in files])
                + "\n    请优先使用工具(read_file_content)读取并参考这些文件。"
            )

    preferred_instruction = (
        build_preferred_assistants_instruction(preferred_assistants)
        + build_preferred_capabilities_instruction(preferred_capabilities)
    )

    # 工作环境指令是运行时动态补充的,约束模型只在当前会话目录读写文件
    path_instruction = f"""
    【工作环境指令】
    工作目录: {relative_session_dir_str}
    {updated_info_prompt}
    {preferred_instruction}

    规则：
    1. 新生成文件必须保存到工作目录：'{relative_session_dir_str}/filename'
    2. 读取已上传的文件时，请直接将文件名（例如：'开篇.txt'）作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    4. 若存在上传文件，请先分析内容
    """

    # ★ 上下文装配:长期记忆召回 + 会话历史重放 + 预算裁剪(在保存本次用户消息之前,
    #   历史里不含当前问题,避免重复)
    context_manager = get_context_manager()
    input_messages, context_report = context_manager.assemble(
        session_id, task_query, identity, suffix=path_instruction
    )

    # 持久化:创建/更新会话记录,保存用户问题(供下次运行重放)
    upsert_session(session_id, task_query[:80], identity.user_id, identity.tenant_id)
    if not resume:
        save_message(session_id, "user", task_query, "[]", identity.user_id, identity.tenant_id)

    # 每次运行使用独立的运行态 thread_id,历史由上方显式注入,避免与 checkpointer 累积重复
    run_id = current_task_id.get() or uuid.uuid4().hex
    run_thread_id = execution_id(run_id, identity)
    config = {"configurable": {"thread_id": run_thread_id, "__pregel_checkpointer": saver}, "recursion_limit": settings.agent_recursion_limit}
    recovered = await validate_resume(config,allow_completed=True) if resume else None

    collected_events: list[dict] = []
    final_result = (AgentResult.model_validate(recovered.values['structured_response'])
                    if recovered and not recovered.next else None)
    # 在准备成功后绑定上下文，确保所有绑定都由 finally 清理。
    session_dir_token = set_session_context(session_dir_str)
    session_id_token = set_thread_context(session_id)
    identity_token = set_identity_context(identity)
    log_token = bind_thread_id(session_id)
    event_collector_token = monitor.bind_event_collector(collected_events)
    retry_token = structure_retry_budget.set([2])
    db_scope = DatabaseRun(task_query)
    state_dir = Path(settings.runtime_state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    db_scope.restore_path = state_dir / f"{run_thread_id}.sql.json"
    db_scope.restore()
    db_token = database_run.set(db_scope)
    scope = Execution(required=set(settings.agent_required_sources))
    scope.state_path = state_dir / f"{run_thread_id}.json"
    scope.restore(resume=resume)
    execution_token = execution.set(scope)

    try:
        monitor.report_session_dir(session_dir_str)
        monitor._emit("context_report", f"上下文装配: 记忆{context_report['memories']}条 历史{context_report['history_turns']}条 裁剪{context_report['trimmed']}条 tokens={context_report['tokens_after']}/{context_report['tokens_before']}")
        with task_timer():
            try:
                async with asyncio.timeout(scope.remaining()):
                    async for chunk in main_agent.astream(None if resume else {"messages": input_messages}, config=config):
                        for node_name, state in chunk.items():
                            if not state:
                                continue
                            if state.get("structured_response") is not None:
                                final_result = AgentResult.model_validate(state["structured_response"])
                            if "messages" not in state:
                                continue
                            messages = state["messages"]
                            if messages and isinstance(messages, list):
                                last_msg = messages[-1]
                                if node_name == "model" and getattr(last_msg, "tool_calls", None):
                                    for tool_call in last_msg.tool_calls:
                                        if tool_call["name"] == "task":
                                            subagent_type = tool_call["args"]["subagent_type"]
                                            subagent_desc = tool_call["args"]["description"]
                                            with scope.lock:
                                                if subagent_type not in scope.used_assistants:
                                                    scope.used_assistants.append(subagent_type)
                                            monitor.report_assistant(subagent_type, {"description": subagent_desc})
            except Exception as exc:
                if not any(outcome["status"] == "success" for outcome in scope.outcomes):
                    raise
                final_result = scope.partial(f"任务未完整执行：{error_code(exc)}")
            if not final_result:
                raise StructuredResultError("Agent 未提交符合 Schema 的最终结果")
            unsuccessful = [outcome for outcome in scope.outcomes if outcome["status"] != "success"]
            if unsuccessful:
                final_result.warnings.extend(f"{outcome['name']}：{outcome['error_code']}" for outcome in unsuccessful)
                successful_names = {outcome["name"] for outcome in scope.outcomes if outcome["status"] == "success"}
                if scope.required - successful_names:
                    final_result.status = "failed"
                    final_result.warnings.append("必要来源缺失，不能视为完整回答")
                elif final_result.status == "success":
                    final_result.status = "partial" if successful_names else "failed"
            if db_scope.result:
                db_name = database_query_agent["name"]
                other_assistants = (
                    any(
                        event["event"] == "assistant_call" and event["data"].get("assistant_name") != db_name
                        for event in collected_events
                    )
                    or any(name != db_name for name in scope.used_assistants)
                    or any(outcome.get("name") != db_name for outcome in scope.outcomes)
                )
                # 直接取数由程序呈现完整原始数据，防止主模型再漏行、改数或声称字段不存在。
                if not other_assistants and db_scope.response_mode == "table" and all(Path(artifact.path).name == db_scope.artifact for artifact in final_result.artifacts):
                    final_result.answer = db_scope.answer
                    if not unsuccessful:
                        final_result.status = db_scope.status
                # 单一业务数据库来源（无论明细表还是统计分析，含主模型回读本次导出的同名 CSV）不存在跨源冲突，
                # 剔除与本次导出 CSV 同名的重复 upload 登记并清空模型自由填写的 claims，
                # 避免 reconcile() 误判为多源并覆写正文与表格。
                db_artifact_name = Path(db_scope.artifact).name if db_scope.artifact else ""
                if db_artifact_name:
                    with scope.lock:
                        for sid, src in list(scope.evidence.items()):
                            if src.type == "upload" and Path(src.uri).name == db_artifact_name:
                                scope.evidence.pop(sid, None)
                non_db_sources = [s for s in scope.evidence.values() if s.type != "database"]
                if not other_assistants and not non_db_sources:
                    final_result.claims = []
                if db_scope.artifact and not any(Path(artifact.path).name == db_scope.artifact for artifact in final_result.artifacts):
                    final_result.artifacts.append(ArtifactRef(path=db_scope.artifact, title="数据库查询原始结果"))
            rag_source_names: set[str] = set()
            for source in scope.evidence.values():
                if source.type == "rag":
                    for candidate in (source.uri, Path(source.uri).name, source.title, source.document_key):
                        cleaned = (candidate or "").strip()
                        if cleaned:
                            rag_source_names.add(cleaned)
            validated_artifacts: list[ArtifactRef] = []
            for artifact in final_result.artifacts:
                raw_path = (artifact.path or "").strip()
                is_rag_source = raw_path in rag_source_names or Path(raw_path).name in rag_source_names
                try:
                    path = Path(resolve_path(raw_path, session_dir_str))
                except ValueError:
                    if is_rag_source:
                        logger.warning("模型误将知识库源文档 %s 填入 artifacts，已自动移除并保留在 sources 中", raw_path)
                        continue
                    raise StructuredResultError("Agent 引用的生成文件路径非法")
                if not path.is_file():
                    if is_rag_source:
                        logger.warning("模型误将知识库源文档 %s 填入 artifacts，已自动移除并保留在 sources 中", raw_path)
                        continue
                    raise StructuredResultError("Agent 引用的生成文件不存在")
                artifact.path = str(path)
                validated_artifacts.append(artifact)
            final_result.artifacts = validated_artifacts
            from app.agent.evidence import reconcile
            if scope.remaining() > 0:
                try:
                    async with asyncio.timeout(scope.remaining()):
                        final_result = await reconcile(final_result)
                except TimeoutError:
                    final_result.warnings.append("证据核验达到任务期限，结论尚未核实")
                    if final_result.status == "success":
                        final_result.status = "partial"

    except asyncio.CancelledError:
        scope.cancelled = True
        mark_task_cancelled()
        save_message(
            session_id,
            "system",
            "任务执行已停止",
            json.dumps(collected_events, ensure_ascii=False, default=str),
            identity.user_id,
            identity.tenant_id,
        )
        logger.info("会话 %s 已被取消", session_id)
        raise
    except Exception:
        mark_task_failed()
        error_msg = "任务执行失败，请稍后重试"
        save_message(
            session_id,
            "system",
            error_msg,
            json.dumps(collected_events, ensure_ascii=False, default=str),
            identity.user_id,
            identity.tenant_id,
        )
        monitor._emit("error", error_msg)
        logger.exception("会话 %s 执行异常", session_id)
        raise
    else:
        # 正常完成:保存助手最终响应(带真实内容,供历史重放使用)；续跑已落库时防重复保存
        from app.api.task_store import assert_worker_owner
        assert_worker_owner()
        if not scope.assistant_saved:
            save_message(
                session_id,
                "assistant",
                final_result.answer,
                json.dumps(collected_events, ensure_ascii=False, default=str),
                identity.user_id,
                identity.tenant_id,
            )
            scope.assistant_saved = True
            scope.persist()
        monitor.report_task_result(final_result)
        return final_result
    finally:
        scope.persist()
        monitor._emit("execution_usage", "执行预算统计", {"model_attempts":scope.model_calls,
            "reserved_tokens":scope.tokens,"subagent_calls":scope.subagent_calls,
            "tool_calls":scope.tool_calls,
            "reserved_cost_usd":scope.cost_reserved_usd if settings.agent_max_cost_usd else None})
        execution.reset(execution_token)
        database_run.reset(db_token)
        monitor.reset_event_collector(event_collector_token)
        structure_retry_budget.reset(retry_token)
        reset_session_context(session_dir_token, session_id_token)
        reset_identity_context(identity_token)
        reset_thread_id(log_token)


async def validate_resume(config, *, allow_completed=False):
    snapshot = await main_agent.aget_state(config)
    if not snapshot.next and not (allow_completed and snapshot.values.get('structured_response')):
        raise StructuredResultError("没有未完成的图节点，请重新提交任务")
    return snapshot


if __name__ == "__main__":
    import asyncio

    asyncio.run(
        run_deep_agent("从网络查询机器人信息，并生成Markdown文件", "test_session_001")
    )
