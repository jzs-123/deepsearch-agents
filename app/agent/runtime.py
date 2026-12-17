"""一次任务的共享预算与独立子任务结果；不把协程或锁存入图状态。"""

import asyncio
import json
import hashlib
import threading
import time
import uuid
from pathlib import Path
from contextvars import ContextVar
from dataclasses import dataclass, field

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from app.core.config import settings
from app.agent.result import AgentResult


class BudgetExceeded(RuntimeError):
    pass


def error_code(error):
    if error.__cause__ is not None and error.__cause__ is not error:
        nested = error_code(error.__cause__)
        if nested != "DEPENDENCY_FAILED":
            return nested
    name = type(error).__name__
    status = getattr(error, "status_code", None) or getattr(getattr(error,'response',None),'status_code',None)
    if isinstance(error, BudgetExceeded):
        return "EXECUTION_BUDGET"
    if "CircuitOpen" in name:
        return "DEPENDENCY_UNAVAILABLE"
    if isinstance(error, TimeoutError) or "Timeout" in name:
        return "EXECUTION_TIMEOUT"
    if status == 429 or "RateLimit" in name or "UsageLimit" in name:
        return "UPSTREAM_RATE_LIMIT"
    if status in (401, 403) or "APIKey" in name or "Authentication" in name or 'Forbidden' in name:
        return "UPSTREAM_AUTH"
    if 'Connection' in name or getattr(error,'errno',None) in (2002,2003,2005,2006,2013):
        return 'DEPENDENCY_CONNECTION'
    if status == 400 or 'BadRequest' in name:
        return 'INVALID_REQUEST'
    return "DEPENDENCY_FAILED"


@dataclass
class Execution:
    required: set[str] = field(default_factory=set)
    deadline: float = field(default_factory=lambda: time.monotonic() + settings.agent_timeout_seconds)
    deadline_utc: float = field(default_factory=lambda: time.time() + settings.agent_timeout_seconds)
    model_calls: int = 0
    tokens: int = 0
    cost_reserved_usd: float = 0
    cancelled: bool = False
    subagent_calls: int = 0
    tool_calls: int = 0
    evidence_rechecks: int = 0
    outcomes: list[dict] = field(default_factory=list)
    used_assistants: list[str] = field(default_factory=list)
    assistant_saved: bool = False
    remaining_seconds: float | None = None
    evidence: dict = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    state_path: Path | None = None
    parallel: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(settings.agent_max_parallel_subagents))

    def remaining(self):
        return max(0, self.deadline - time.monotonic())

    def charge(self, tokens, output_tokens=0):
        with self.lock:
            from app.api.task_store import assert_worker_owner
            assert_worker_owner()
            if self.cancelled:
                raise BudgetExceeded("任务已经取消，停止后续外部请求")
            if (self.model_calls >= settings.agent_max_model_calls or self.tokens + tokens > settings.agent_max_tokens
                    or self.tool_calls > settings.agent_max_tool_calls):
                raise BudgetExceeded("任务模型调用或 Token 预算已用尽")
            if settings.agent_max_cost_usd:
                if settings.llm_input_usd_per_million is None or settings.llm_output_usd_per_million is None:
                    raise BudgetExceeded("配置费用上限前必须提供模型单价")
                cost = (max(0,tokens-output_tokens)*settings.llm_input_usd_per_million + output_tokens*settings.llm_output_usd_per_million)/1000000
                if self.cost_reserved_usd+cost > settings.agent_max_cost_usd:
                    raise BudgetExceeded("任务费用预算已用尽")
                self.cost_reserved_usd += cost
            self.model_calls += 1
            # 保守预留输入和最大输出，SDK 重试也须重新计入。
            self.tokens += tokens
            self.persist()

    def persist(self):
        if self.state_path:
            with self.lock:
                from app.api.task_store import worker_write_guard, WorkerOwnershipLost
                try:
                    with worker_write_guard():
                        data = {
                            key: getattr(self, key)
                            for key in (
                                "model_calls",
                                "tokens",
                                "subagent_calls",
                                "tool_calls",
                                "evidence_rechecks",
                                "outcomes",
                                "used_assistants",
                                "assistant_saved",
                                "cost_reserved_usd",
                                "deadline_utc",
                            )
                        }
                        data["remaining_seconds"] = round(self.remaining(), 3)
                        data["evidence"] = {key: value.model_dump() for key, value in self.evidence.items()}
                        temporary = self.state_path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                        temporary.replace(self.state_path)
                except WorkerOwnershipLost:
                    return

    def restore(self, *, resume: bool = False):
        if self.state_path and self.state_path.is_file():
            from app.agent.result import SourceRef
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            for key in ("model_calls", "tokens", "subagent_calls", "outcomes"):
                setattr(self, key, data[key])
            self.used_assistants = list(data.get("used_assistants", []))
            self.assistant_saved = bool(data.get("assistant_saved", False))
            self.cost_reserved_usd = data.get("cost_reserved_usd", 0)
            self.tool_calls = data.get("tool_calls", 0)
            self.evidence_rechecks = data.get("evidence_rechecks", 0)
            saved_remaining = data.get("remaining_seconds")
            self.remaining_seconds = float(saved_remaining) if saved_remaining is not None else None
            self.deadline_utc = data.get("deadline_utc", self.deadline_utc)
            wall_remaining = self.deadline_utc - time.time()
            # 仅在明确 resume 且旧墙钟期限已因宕机/排队过期、但原任务尚有未用完预算时，按原剩余预算重算执行窗口。
            if resume and wall_remaining <= 0 and self.remaining_seconds and self.remaining_seconds > 0:
                restored_budget = min(float(settings.agent_timeout_seconds), self.remaining_seconds)
                self.deadline_utc = time.time() + restored_budget
                self.deadline = time.monotonic() + restored_budget
            else:
                self.deadline = time.monotonic() + max(0, wall_remaining)
            self.evidence = {key: SourceRef.model_validate(value) for key, value in data["evidence"].items()}

    def partial(self, reason):
        successful = [x for x in self.outcomes if x["status"] == "success"]
        missing = self.required - {x["name"] for x in successful}
        answer = "\n\n".join(f"**{x['name']}**\n{x['result']}" for x in successful)
        warnings = [reason] + [f"{x['name']}：{x['error_code']}" for x in self.outcomes if x["status"] != "success"]
        if missing:
            warnings.append("必要来源尚未完成：" + "、".join(sorted(missing)))
        return AgentResult(status="partial" if successful and not missing else "failed",
                           answer=answer or "未取得可交付的结果，请稍后重试。", warnings=warnings)


execution: ContextVar[Execution | None] = ContextVar("execution", default=None)
_branch_errors: ContextVar[dict | None] = ContextVar('branch_errors',default=None)
branch_state: ContextVar[dict | None] = ContextVar('branch_state',default=None)


class SubtaskMiddleware(AgentMiddleware):
    async def awrap_tool_call(self, request, handler):
        scope = execution.get()
        if scope is not None:
            with scope.lock:
                scope.tool_calls += 1
                if scope.tool_calls > getattr(settings,'agent_max_tool_calls',80):
                    return ToolMessage(content='工具调用预算已用尽，请根据已取得的依据收尾并说明缺失。',tool_call_id=request.tool_call['id'])
        if request.tool_call["name"] != "task":
            failures=_branch_errors.get()
            try:
                result=await handler(request)
            except Exception as exc:
                if failures is not None:
                    failures[request.tool_call['name']]=error_code(exc)
                raise
            if failures is not None:
                content=str(getattr(result,'content',''))
                if getattr(result,'status',None)=='error' or content.startswith(('知识库检索失败','知识库问答失败','错误：')):
                    failures[request.tool_call['name']]='DEPENDENCY_FAILED'
                else:
                    failures.pop(request.tool_call['name'],None)
            return result
        if scope is None:
            return await handler(request)
        from app.api.monitor import monitor
        name = request.tool_call["args"]["subagent_type"]
        call_id = request.tool_call.get("id") or uuid.uuid4().hex
        started = time.monotonic()
        outcome = {"subtask_id": call_id, "name": name, "status": "running"}
        branch_errors={}
        errors_token=_branch_errors.set(branch_errors)
        branch={'deadline':time.monotonic()+min(settings.subagent_timeout_seconds,scope.remaining()),'closed':False}
        branch_token=branch_state.set(branch)
        session_token = None
        from app.api.context import get_session_context, set_session_context, reset_session_context
        parent_dir = get_session_context()
        # SQL Runnable 自己生成唯一文件并共享只读查询结果；其余分支的内置文件工具分目录。
        if parent_dir and name != '数据库查询助手':
            relative_dir = 'branches/' + hashlib.sha256(call_id.encode()).hexdigest()[:20]
            branch_dir = Path(parent_dir) / relative_dir
            branch_dir.mkdir(parents=True,exist_ok=True)
            session_token = set_session_context(str(branch_dir))
            outcome['workspace'] = relative_dir
        monitor._emit("subtask_status", f"{name}：等待执行", outcome.copy())
        try:
            scope.subagent_calls += 1
            if scope.subagent_calls > settings.agent_max_subagent_calls:
                raise BudgetExceeded("子任务调用预算已用尽")
            async with asyncio.timeout(min(settings.subagent_timeout_seconds, scope.remaining())):
                async with scope.parallel:
                    monitor._emit("subtask_status", f"{name}：执行中", outcome.copy())
                    result = await handler(request)
            messages = result.update.get("messages", []) if hasattr(result, "update") else [result]
            content = "\n".join(str(message.content) for message in messages if hasattr(message, "content"))
            outcome.update(status="success", result=content)
            if branch_errors:
                outcome.update(status='failed',error_code=next(iter(branch_errors.values())))
            # SQL 子助手返回失败 JSON 时不能记为成功证据。
            try:
                parsed = json.loads(content)
                if parsed.get("status") in ("failed", "refused"):
                    outcome.update(status=parsed["status"], error_code="DEPENDENCY_FAILED")
            except (ValueError, AttributeError):
                pass
            if outcome.get('workspace'):
                for message in messages:
                    if isinstance(message,ToolMessage) and isinstance(message.content,str):
                        message.content += f"\n[子任务文件目录：{outcome['workspace']}；向主助手引用文件时须加此前缀。]"
            return result
        except asyncio.CancelledError:
            outcome.update(status="cancelled", error_code="CANCELLED")
            raise
        except Exception as exc:
            outcome.update(status="timeout" if error_code(exc) == "EXECUTION_TIMEOUT" else "failed", error_code=error_code(exc))
            return ToolMessage(content=json.dumps({**outcome, "instruction": "本次来源不可用，保留其他已完成结果，说明缺失，不得编造或反复委派。"}, ensure_ascii=False), tool_call_id=call_id)
        finally:
            branch['closed']=True
            branch_state.reset(branch_token)
            _branch_errors.reset(errors_token)
            if session_token is not None:
                reset_session_context(session_token)
            outcome["duration_seconds"] = round(time.monotonic() - started, 3)
            with scope.lock:
                if name not in scope.used_assistants:
                    scope.used_assistants.append(name)
                scope.outcomes = [previous for previous in scope.outcomes if previous['subtask_id'] != call_id]
                scope.outcomes.append(outcome)
            scope.persist()
            monitor._emit("subtask_status", f"{name}：{outcome['status']}", {k: v for k, v in outcome.items() if k != "result"})
