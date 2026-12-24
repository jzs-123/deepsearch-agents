"""
FastAPI 接口层与项目闭环入口(企业级重构版)

负责承接前端的任务提交、任务取消、文件上传/下载、输出文件列表查询、历史会话
管理与 WebSocket 长连接。相比教学版,本模块新增:

1. 请求 ID 中间件(全链路关联)
2. 进程内限流(RATE_LIMIT_PER_MINUTE)
3. 任务并发信号量(MAX_CONCURRENT_TASKS)
4. 身份解析与多租户隔离(默认关闭,兼容旧前端)
5. 健康检查 /api/health 与指标 /api/metrics
"""

import asyncio
import json
import shutil
import time
from math import ceil
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.agent.main_agent import (
    normalize_preferred_assistants,
    normalize_preferred_capabilities,
    run_deep_agent,
)
from app.agent.result import AgentResult, StructuredResultError
from app.agent.runtime import error_code as dependency_error_code
from langgraph.errors import GraphRecursionError
from app.api.access import claim_session, require_session, resolve_owned_output_path, task_key
from app.api.knowledge_bases import (
    normalize_kb_name,
    public_kb_summary,
    safe_upload_name,
)
from app.api.monitor import manager, monitor
from app.api.uploads import save_session_uploads
from app.api import task_store
from app.security.knowledge_bases import knowledge_config, visible_knowledge_bases
from app.core.config import settings
from app.core.logging import (
    configure_logging,
    get_logger,
    reset_request_context,
    set_request_context,
)
from app.observability.metrics import metrics
from app.security.auth import AuthError, Identity, resolve_identity
from app.utils.history_manager import (
    delete_session,
    get_session_messages,
    list_sessions,
)

logger = get_logger("api.server")

_started_at = time.time()
_shutting_down = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """服务生命周期入口:绑定事件循环、初始化日志、Checkpoint 表与并发信号量。"""
    configure_logging()
    global _shutting_down
    _shutting_down = False
    loop = asyncio.get_running_loop()
    manager.set_loop(loop)
    if settings.task_backend == "local":
        task_store.interrupt_unfinished()
    if settings.checkpoint_database_url:
        from app.agent.checkpoints import ensure_checkpoint_schema
        try:
            await ensure_checkpoint_schema()
        except Exception as exc:
            logger.warning("启动期初始化 Checkpoint 表失败（将在首次执行重试）: %s", exc)
    logger.info("服务启动,绑定事件循环: %s", id(loop))
    try:
        yield
    finally:
        _shutting_down = True
        await _redis_event_hub.close()
        running = list(active_tasks.values())
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        if settings.task_backend == "local":
            task_store.interrupt_unfinished()
        manager.loop = None
        logger.info("服务关闭")


# 运行时目录统一由 settings 配置管理，默认仍落在 app/output 与 app/updated
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent

app = FastAPI(title="DeepAgents API", lifespan=lifespan)

# output 保存每个会话最终工作区,前端只允许从这里浏览和下载生成文件
output_dir = Path(settings.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

# updated 暂存用户上传文件,run_deep_agent 启动时会复制到对应 output/session_xxx
updated_dir = Path(settings.updated_dir)
updated_dir.mkdir(parents=True, exist_ok=True)

kb_upload_dir = updated_dir / "knowledge_bases"
kb_upload_dir.mkdir(parents=True, exist_ok=True)

MAX_KB_FILE_BYTES = 50 * 1024 * 1024


class _BoundedLockPool(dict[str, asyncio.Lock]):
    """带空闲回收的有界协程锁池，避免长期运行下按会话/知识库键无限增长。"""

    def __init__(self, max_entries: int = 512) -> None:
        super().__init__()
        self._max_entries = max_entries

    def __getitem__(self, key: str) -> asyncio.Lock:
        lock = super().get(key)
        if lock is not None:
            return lock
        if len(self) >= self._max_entries:
            idle_keys = [k for k, v in list(self.items()) if not v.locked()]
            for k in idle_keys[: max(1, len(self) - self._max_entries // 2)]:
                self.pop(k, None)
        lock = asyncio.Lock()
        self[key] = lock
        return lock


_kb_ingest_locks = _BoundedLockPool()
_session_upload_locks = _BoundedLockPool()
_task_submit_locks = _BoundedLockPool()


class RedisEventHub:
    """进程内共享单条 Redis Pub/Sub 连接，按 thread_id 多路复用分发至本地全部 WebSocket。"""

    def __init__(self) -> None:
        self._channels: dict[str, set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()
        self._client = None
        self._pubsub = None
        self._runner: asyncio.Task | None = None
        self._closed = False

    def _channel_name(self, thread_id: str) -> str:
        return f"deepsearch:events:{thread_id}"

    async def subscribe(self, thread_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            self._closed = False
            channel = self._channel_name(thread_id)
            first_for_channel = len(self._channels[channel]) == 0
            self._channels[channel].add(websocket)
            if self._runner is None or self._runner.done():
                self._runner = asyncio.create_task(self._listen_loop())
            elif first_for_channel and self._pubsub is not None:
                try:
                    await self._pubsub.subscribe(channel)
                except Exception as exc:
                    logger.warning("Redis Pub/Sub 增量订阅失败，等待重连同步: %s", exc)

    async def unsubscribe(self, thread_id: str, websocket: WebSocket) -> None:
        async with self._lock:
            channel = self._channel_name(thread_id)
            sockets = self._channels.get(channel)
            if not sockets:
                return
            sockets.discard(websocket)
            if not sockets:
                self._channels.pop(channel, None)
                if self._pubsub is not None:
                    try:
                        await self._pubsub.unsubscribe(channel)
                    except Exception:
                        pass

    async def _dispatch(self, channel: str, data: str) -> None:
        sockets = list(self._channels.get(channel, ()))
        if not sockets:
            return
        dead: list[WebSocket] = []
        for ws in sockets:
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                group = self._channels.get(channel)
                if group:
                    for ws in dead:
                        group.discard(ws)
                    if not group:
                        self._channels.pop(channel, None)

    async def _listen_loop(self) -> None:
        import redis.asyncio as redis

        backoff = 0.5
        while not self._closed:
            if not self._channels:
                await asyncio.sleep(0.1)
                continue
            client = None
            pubsub = None
            try:
                client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
                pubsub = client.pubsub()
                async with self._lock:
                    self._client = client
                    self._pubsub = pubsub
                    active_channels = list(self._channels.keys())
                if active_channels:
                    await pubsub.subscribe(*active_channels)
                backoff = 0.5
                while not self._closed:
                    message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if message and message.get("type") == "message":
                        await self._dispatch(str(message["channel"]), str(message["data"]))
                    if not self._channels:
                        break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Redis Pub/Sub 多路复用连接中断，%.1fs 后重连: %s", backoff, exc)
                await asyncio.sleep(backoff)
                backoff = min(5.0, backoff * 2)
            finally:
                async with self._lock:
                    if self._pubsub is pubsub:
                        self._pubsub = None
                    if self._client is client:
                        self._client = None
                if pubsub is not None:
                    try:
                        await pubsub.aclose()
                    except Exception:
                        pass
                if client is not None:
                    try:
                        await client.aclose()
                    except Exception:
                        pass

    async def close(self) -> None:
        self._closed = True
        runner = self._runner
        self._runner = None
        if runner is not None and not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
        self._channels.clear()


_redis_event_hub = RedisEventHub()


# ─── 中间件 ──────────────────────────────────────────────────


class RequestIDMiddleware:
    """为每个 HTTP 请求生成 X-Request-ID,并绑定到日志上下文。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        rid = str(uuid.uuid4())

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", rid.encode("utf-8")))
                message["headers"] = headers
            await send(message)

        tokens = set_request_context(request_id=rid)
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            reset_request_context(*tokens)


class RateLimitMiddleware:
    """进程内令牌桶限流(按客户端 IP 的滑动窗口)。"""

    def __init__(self, app, per_minute: int):
        self.app = app
        self.per_minute = per_minute
        self._hits: dict[str, deque] = defaultdict(deque)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope.get("path", "").startswith("/api"):
            await self.app(scope, receive, send)
            return

        client = scope.get("client") or ("unknown", 0)
        ip = client[0]
        now = time.monotonic()
        if len(self._hits) > 1024:
            expired = [k for k, dq in list(self._hits.items()) if not dq or now - dq[-1] > 60]
            for k in expired:
                self._hits.pop(k, None)
        window = self._hits[ip]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.per_minute:
            await JSONResponse(
                status_code=429,
                content={"detail": "请求过于频繁,请稍后重试"},
                headers={"Retry-After": str(max(1, ceil(60 - (now - window[0]))))},
            )(scope, receive, send)
            return
        window.append(now)
        await self.app(scope, receive, send)


# CORS 包住限流响应并先处理预检，Request-ID 同时覆盖被限流的请求。
app.add_middleware(RateLimitMiddleware, per_minute=settings.rate_limit_per_minute)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Retry-After", "X-Request-ID"],
)


# ─── 任务并发治理 ────────────────────────────────────────────

# 保存 thread_id -> 后台 Agent 任务,用于同一会话任务替换和主动取消
active_tasks: dict[tuple[str, str, str], asyncio.Task] = {}
_task_semaphore = asyncio.Semaphore(settings.max_concurrent_tasks)


class TaskRequest(BaseModel):
    """前端启动任务时提交的请求体。"""

    query: str
    thread_id: str = None
    preferred_assistants: list[str] = Field(default_factory=list)
    preferred_capabilities: list[str] = Field(default_factory=list)


@app.get("/api/auth/status")
async def auth_status(http_request: Request):
    try:
        identity = resolve_identity(http_request.headers)
    except AuthError:
        return {"enabled": settings.auth_enabled, "authenticated": False}
    return {"enabled": settings.auth_enabled, "authenticated": True, "user_id": identity.user_id}


class LoginRequest(BaseModel):
    api_key: str


@app.post("/api/auth/login")
async def login(request: LoginRequest):
    identity = _resolve_identity({"authorization": f"Bearer {request.api_key}"})
    response = JSONResponse({"user_id": identity.user_id, "tenant_id": identity.tenant_id})
    response.set_cookie(
        "deepsearch_auth", request.api_key, httponly=True,
        secure=settings.app_env == "prod", samesite="strict", max_age=28800,
    )
    return response


@app.post("/api/auth/logout")
async def logout():
    response = JSONResponse({"status": "logged_out"})
    response.delete_cookie("deepsearch_auth")
    return response


def _forget_task(key: tuple[str, str, str], task: asyncio.Task) -> None:
    """清理已结束任务的登记关系,避免误删同 thread_id 下刚启动的新任务。"""
    if active_tasks.get(key) is task:
        active_tasks.pop(key, None)


def _resolve_identity(headers) -> Identity:
    """解析身份,鉴权失败统一转 401。"""
    try:
        return resolve_identity(headers)
    except AuthError as e:
        raise HTTPException(status_code=401, detail=str(e))


def _report_status(task_id, thread_id, status, **fields):
    task_store.transition(task_id, status, **fields)
    monitor._emit("task_status", fields.get("error_message") or f"任务状态: {status}",
                  {"status": status, **fields}, thread_id=thread_id)


async def _run_task_safely(
    query: str,
    thread_id: str,
    identity: Identity,
    task_id: str,
    *,
    resume=False,
    preferred_assistants: list[str] | None = None,
    preferred_capabilities: list[str] | None = None,
) -> None:
    """落盘后才报告终态；信号量由完成回调释放，覆盖启动前取消。"""
    token = task_store.current_task_id.set(task_id)
    try:
        _report_status(task_id, thread_id, "running")
        extra_kwargs: dict[str, object] = {}
        if preferred_assistants:
            extra_kwargs["preferred_assistants"] = preferred_assistants
        if preferred_capabilities:
            extra_kwargs["preferred_capabilities"] = preferred_capabilities
        if resume:
            from app.agent.main_agent import resume_deep_agent
            result = await resume_deep_agent(query, thread_id, identity=identity, **extra_kwargs)
        else:
            result = await run_deep_agent(query, thread_id, identity=identity, **extra_kwargs)
        snapshot = task_store.get_task(task_id, identity)
        if snapshot and snapshot["status"] == "cancelling":
            _report_status(task_id, thread_id, "cancelled")
            monitor.report_task_cancelled(thread_id)
        else:
            output = result if isinstance(result, AgentResult) else AgentResult(status="success", answer=result)
            if output.status == "failed":
                _report_status(task_id, thread_id, "failed", result=output.answer,
                               output=output.model_dump(), error_code="AGENT_REPORTED_FAILURE",
                               error_message=output.answer)
            else:
                _report_status(task_id, thread_id, "succeeded", result=output.answer, output=output.model_dump())
    except asyncio.CancelledError:
        interrupted = task_store.worker_interruption.get()
        if _shutting_down or (interrupted and interrupted.is_set()):
            _report_status(task_id, thread_id, "interrupted", error_code="SERVICE_SHUTDOWN",
                           error_message="服务停止，任务已中断，请重新提交")
        else:
            _report_status(task_id, thread_id, "cancelled")
            monitor.report_task_cancelled(thread_id)
        raise
    except Exception as exc:
        logger.exception("任务执行失败 task_id=%s", task_id)
        timed_out = dependency_error_code(exc) == "EXECUTION_TIMEOUT"
        code = "EXECUTION_TIMEOUT" if timed_out else "AGENT_EXECUTION_FAILED"
        message = "任务执行超时，请稍后重试" if timed_out else "任务执行失败，请稍后重试"
        if isinstance(exc, StructuredResultError):
            code, message = "INVALID_AGENT_RESULT", "回答格式校验失败，请重新提交任务"
        elif isinstance(exc, GraphRecursionError):
            code, message = "AGENT_STEP_LIMIT", "任务达到执行步数上限，请缩小问题范围"
        elif dependency_error_code(exc) in ("EXECUTION_BUDGET", "UPSTREAM_RATE_LIMIT", "UPSTREAM_AUTH", "DEPENDENCY_UNAVAILABLE", "DEPENDENCY_CONNECTION", "INVALID_REQUEST"):
            code = dependency_error_code(exc)
            message = "执行预算已用尽" if code == "EXECUTION_BUDGET" else "外部服务暂不可用，请检查服务配置或稍后重试"
        _report_status(task_id, thread_id, "failed",
                       error_code=code, error_message=message)
    finally:
        task_store.current_task_id.reset(token)


def _task_done(key: tuple[str, str, str], task: asyncio.Task, task_id: str, identity: Identity) -> None:
    _task_semaphore.release()
    _forget_task(key, task)
    if not task.cancelled():
        task.exception()
    snapshot = task_store.get_task(task_id, identity)
    if snapshot and snapshot["status"] not in task_store.TERMINAL:
        # 协程启动前被取消时，包装层的 finally 不会执行。
        token = task_store.current_task_id.set(task_id)
        try:
            _report_status(task_id, key[2], "interrupted" if _shutting_down else "cancelled")
        finally:
            task_store.current_task_id.reset(token)


@app.post("/api/task")
async def run_task(request: TaskRequest, http_request: Request):
    """
    启动一次 DeepAgents 后台任务。

    HTTP 请求只负责创建后台协程并立即返回,后续执行轨迹、子智能体调用和最终
    答案都会由 monitor 通过 `/ws/{thread_id}` 推送给同一会话的前端。
    """
    identity = _resolve_identity(http_request.headers)
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="请输入研搜任务")
    try:
        preferred_assistants = normalize_preferred_assistants(request.preferred_assistants)
        preferred_capabilities = normalize_preferred_capabilities(request.preferred_capabilities)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    thread_id = claim_session(request.thread_id or str(uuid.uuid4()), identity)
    key = task_key(thread_id, identity)

    if settings.task_backend == "redis":
        from app.api.broker import enqueue, session_lock
        try:
            with session_lock(thread_id):
                previous = task_store.latest_task(thread_id, identity)
                if previous and previous["status"] not in task_store.TERMINAL:
                    raise HTTPException(status_code=409, detail="当前会话已有任务，请先等待或取消")
                task_id = task_store.create_task(
                    thread_id,
                    identity,
                    request.query,
                    preferred_assistants=preferred_assistants,
                    preferred_capabilities=preferred_capabilities,
                )
                try:
                    enqueue(task_id, identity)
                except OverflowError:
                    task_store.transition(task_id, "failed", error_code="QUEUE_FULL", error_message="任务队列已满")
                    raise
                except Exception:
                    # 网络错误可能发生在 Redis 已写入之后，不能把正在消费的任务误标失败。
                    # Worker 根据持久 queued 行补入队，调用方仍可用原 task_id 追踪。
                    return JSONResponse(status_code=202,content={"status":"queued","thread_id":thread_id,
                        "task_id":task_id,"queue_confirmed":False})
        except OverflowError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After":"5"}) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail="任务队列暂不可用，请稍后重试") from exc
        return {"status":"queued", "thread_id":thread_id, "task_id":task_id}

    async with _task_submit_locks[thread_id]:
        old_task = active_tasks.get(key)
        if old_task and not old_task.done():
            old_task.cancel()
            await asyncio.gather(old_task, return_exceptions=True)
        if _task_semaphore.locked():
            raise HTTPException(status_code=429, detail="并发任务数已达上限,请稍后重试")
        await _task_semaphore.acquire()
        try:
            task_id = task_store.create_task(
                thread_id,
                identity,
                request.query,
                preferred_assistants=preferred_assistants,
                preferred_capabilities=preferred_capabilities,
            )
            task = asyncio.create_task(
                _run_task_safely(
                    request.query,
                    thread_id,
                    identity,
                    task_id,
                    preferred_assistants=preferred_assistants,
                    preferred_capabilities=preferred_capabilities,
                )
            )
            active_tasks[key] = task
            task.add_done_callback(lambda finished_task: _task_done(key, finished_task, task_id, identity))
        except BaseException:
            _task_semaphore.release()
            raise
    logger.info("任务已启动 thread_id=%s user=%s", thread_id, identity.user_id)

    return {"status": "started", "thread_id": thread_id, "task_id": task_id}


@app.post("/api/task/{thread_id}/cancel")
async def cancel_task(thread_id: str, http_request: Request):
    """请求取消；协程真正退出后由包装层报告 cancelled。"""
    identity = _resolve_identity(http_request.headers)
    require_session(thread_id, identity)
    key = task_key(thread_id, identity)
    if settings.task_backend == "redis":
        snapshot = task_store.latest_task(thread_id, identity)
        if not snapshot or snapshot["status"] in task_store.TERMINAL:
            raise HTTPException(status_code=404, detail="任务不存在或已结束")
        if snapshot["status"] != "cancelling":
            task_store.transition(snapshot["task_id"], "cancelling")
        return {"status":"cancelling", "thread_id":thread_id, "task_id":snapshot["task_id"]}
    task = active_tasks.get(key)
    if not task or task.done():
        active_tasks.pop(key, None)
        raise HTTPException(status_code=404, detail="任务不存在或已结束")

    snapshot = task_store.latest_task(thread_id, identity)
    if not snapshot or snapshot["status"] in task_store.TERMINAL:
        raise HTTPException(status_code=404, detail="任务不存在或已结束")
    token = task_store.current_task_id.set(snapshot["task_id"])
    try:
        if snapshot["status"] != "cancelling":
            _report_status(snapshot["task_id"], thread_id, "cancelling")
    finally:
        task_store.current_task_id.reset(token)
    task.cancel()

    return {"status": "cancelling", "thread_id": thread_id, "task_id": snapshot["task_id"]}


@app.get("/api/tasks/dead-letters")
async def list_dead_letter_tasks(http_request: Request, limit: int = 50):
    """查询当前用户归属的死信任务记录（仅 Redis 多 Worker 模式启用）。"""
    identity = _resolve_identity(http_request.headers)
    if settings.task_backend != "redis":
        return {"items": []}
    from app.api.broker import list_dead_letters

    items = await asyncio.to_thread(list_dead_letters, identity, max(1, min(limit, 100)))
    return {"items": items}


@app.post("/api/tasks/dead-letters/{entry_id}/replay")
async def replay_dead_letter_task(entry_id: str, http_request: Request):
    """重放归属当前用户的指定死信任务。"""
    identity = _resolve_identity(http_request.headers)
    if settings.task_backend != "redis":
        raise HTTPException(status_code=400, detail="当前为本地任务模式，无死信队列")
    from app.api.broker import replay_dead_letter

    try:
        return await asyncio.to_thread(replay_dead_letter, entry_id, identity)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except OverflowError as exc:
        raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "5"}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/tasks/{task_id}")
async def task_snapshot(task_id: str, http_request: Request):
    identity = _resolve_identity(http_request.headers)
    snapshot = task_store.get_task(task_id, identity)
    if not snapshot:
        raise HTTPException(status_code=404, detail="任务不存在或无权访问")
    return snapshot


@app.post("/api/tasks/{task_id}/resume")
async def resume_task(task_id: str, http_request: Request):
    identity = _resolve_identity(http_request.headers)
    snapshot = task_store.get_task(task_id, identity)
    if not snapshot:
        raise HTTPException(status_code=404, detail="任务不存在或无权访问")
    if snapshot["status"] not in {"failed", "interrupted"}:
        raise HTTPException(status_code=409, detail="只有失败或中断任务可以恢复")
    latest = task_store.latest_task(snapshot["thread_id"],identity)
    if not latest or latest["task_id"] != task_id:
        raise HTTPException(status_code=409, detail="会话已有后续任务，不能恢复旧执行")
    from app.agent.checkpoints import checkpoint_saver, execution_id
    async with checkpoint_saver() as saver:
        config = {"configurable":{"thread_id":execution_id(task_id,identity),"__pregel_checkpointer":saver}}
        checkpoint = await saver.aget_tuple(config)
        if not checkpoint:
            raise HTTPException(status_code=409, detail="没有执行快照，请重新提交任务")
        from app.agent.main_agent import validate_resume
        try:
            await validate_resume(config)
        except StructuredResultError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    if settings.task_backend == "redis":
        from app.api.broker import enqueue, session_lock, redis_client
        try:
            with session_lock(snapshot["thread_id"]):
                latest = task_store.latest_task(snapshot["thread_id"],identity)
                if not latest or latest['task_id'] != task_id:
                    raise HTTPException(status_code=409,detail='会话已有后续任务')
                task_store.prepare_resume(task_id, identity)
                try:
                    redis_client().delete(f"deepsearch:enqueued:{task_id}")
                    enqueue(task_id, identity, resume=True)
                except OverflowError:
                    task_store.transition(task_id,'failed',error_code='QUEUE_UNAVAILABLE',error_message='恢复任务未入队，请稍后重试')
                    raise
                except Exception:
                    return JSONResponse(status_code=202,content={"status":"queued","thread_id":snapshot['thread_id'],
                        "task_id":task_id,"queue_confirmed":False})
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503,detail='恢复队列暂不可用') from exc
        return {"status":"queued", "task_id":task_id, "thread_id":snapshot["thread_id"]}
    if _task_semaphore.locked():
        raise HTTPException(status_code=429, detail="并发任务数已达上限", headers={"Retry-After":"5"})
    task_store.prepare_resume(task_id, identity)
    await _task_semaphore.acquire()
    key = task_key(snapshot["thread_id"],identity)
    task = asyncio.create_task(
        _run_task_safely(
            snapshot["query"],
            snapshot["thread_id"],
            identity,
            task_id,
            resume=True,
            preferred_assistants=snapshot.get("preferred_assistants"),
            preferred_capabilities=snapshot.get("preferred_capabilities"),
        )
    )
    active_tasks[key] = task
    task.add_done_callback(lambda finished: _task_done(key,finished,task_id,identity))
    return {"status":"started", "task_id":task_id, "thread_id":snapshot["thread_id"]}


@app.get("/api/tasks/{task_id}/events")
async def task_events(task_id: str, http_request: Request, after: int = 0):
    identity = _resolve_identity(http_request.headers)
    if not task_store.get_task(task_id, identity):
        raise HTTPException(status_code=404, detail="任务不存在或无权访问")
    return {"events": task_store.get_events(task_id, max(0, after))}


@app.get("/api/sessions/{thread_id}/task")
async def session_task(thread_id: str, http_request: Request):
    identity = _resolve_identity(http_request.headers)
    require_session(thread_id, identity)
    return {"task": task_store.latest_task(thread_id, identity)}


@app.post("/api/upload")
async def upload_files(
    http_request: Request,
    files: List[UploadFile] = File(...),
    thread_id: str = Form(...),
):
    """文件上传接口:校验后按会话隔离、限量保存到 updated 目录。"""
    identity = _resolve_identity(http_request.headers)
    thread_id = claim_session(thread_id, identity)
    try:
        async with _session_upload_locks[thread_id]:
            saved_files = await save_session_uploads(files, thread_id, updated_dir)
        return {"status": "uploaded", "files": saved_files}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("会话附件上传失败 thread_id=%s", thread_id)
        raise HTTPException(status_code=500, detail="文件上传失败") from exc


@app.get("/api/knowledge-bases")
async def get_knowledge_bases(http_request: Request):
    """列出前端可选择的知识库及规模信息。"""
    identity = _resolve_identity(http_request.headers)
    config = knowledge_config(identity)
    bases = visible_knowledge_bases(identity)
    return {
        "default_kb": config.default_kb,
        "knowledge_bases": [public_kb_summary(item, config.vectorstore) for item in bases],
    }


@app.get("/api/knowledge-bases/{kb_name}/detail")
async def get_knowledge_base_detail(kb_name: str, http_request: Request):
    """返回单个知识库的版本信息、变更记录、文档清单及首段内容预览。"""
    identity = _resolve_identity(http_request.headers)
    try:
        safe_kb = normalize_kb_name(kb_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    from app.security.knowledge_bases import query_knowledge_config
    config = query_knowledge_config(safe_kb, identity)

    def read_detail():
        from app.rag.metadata import filter_fields_of
        from app.rag.pipeline import list_store_documents
        from app.rag.vectorstore import open_vectorstore
        store = open_vectorstore(
            config.vectorstore,
            config.kb_dir(safe_kb),
            create=False,
            qdrant_url=config.qdrant_url,
        )
        docs = list_store_documents(store, preview_chunks=3, preview_chars=260)
        meta = store.meta or {}
        total_chunks = len(store)
        kb_version = int(meta.get("kb_version") or (1 if total_chunks > 0 else 0))
        revision_count = int(meta.get("revision_count") or 0)
        history = list(reversed(meta.get("version_history") or []))
        cached_fields = meta.get("filter_fields")
        fields = (
            sorted({str(x) for x in cached_fields})
            if isinstance(cached_fields, list) and cached_fields
            else filter_fields_of(list(store.all_chunks()))
        )
        return {
            "name": safe_kb,
            "chunk_count": total_chunks,
            "doc_count": len(docs),
            "kb_version": kb_version,
            "revision_count": revision_count,
            "updated_at": str(meta.get("updated_at") or ""),
            "embedding": str(meta.get("embedding_fingerprint") or ""),
            "backend": config.vectorstore,
            "filter_fields": fields,
            "version_history": history,
            "documents": docs,
        }

    try:
        return await asyncio.to_thread(read_detail)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"知识库 {safe_kb} 不存在") from exc
    except Exception as exc:
        logger.exception("读取知识库详情失败 kb=%s", safe_kb)
        raise HTTPException(status_code=500, detail=f"读取知识库详情失败：{exc}") from exc


@app.delete("/api/knowledge-bases/{kb_name}/documents")
async def delete_knowledge_base_document(
    kb_name: str,
    http_request: Request,
    document_key: str = Query(..., min_length=1),
):
    """删除知识库中指定的逻辑文档（同步清理旧向量与 BM25 并升级版本号）。"""
    identity = _resolve_identity(http_request.headers)
    config = knowledge_config(identity)
    try:
        safe_kb = normalize_kb_name(kb_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async with _kb_ingest_locks[str(config.kb_dir(safe_kb))]:
        def run_delete():
            from app.rag.locking import knowledge_lock
            from app.rag.pipeline import clear_pipeline_cache, delete_store_document_by_key
            from app.rag.vectorstore import open_vectorstore
            with knowledge_lock(config.kb_dir(safe_kb)):
                clear_pipeline_cache()
                store = open_vectorstore(
                    config.vectorstore,
                    config.kb_dir(safe_kb),
                    create=False,
                    qdrant_url=config.qdrant_url,
                )
                result = delete_store_document_by_key(store, safe_kb, document_key)
                clear_pipeline_cache()
                return result

        try:
            result = await asyncio.to_thread(run_delete)
            return {"status": "deleted", "result": result}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("删除知识库文档失败 kb=%s key=%s", safe_kb, document_key)
            raise HTTPException(status_code=500, detail=f"删除文档失败：{exc}") from exc


@app.post("/api/knowledge-bases/ingest")
async def ingest_knowledge_base(
    http_request: Request,
    files: List[UploadFile] = File(...),
    kb_name: str = Form(...),
    document_key: str = Form(""),
    revision_id: str = Form(""),
    effective_from: str = Form(""),
    document_manifest: str = Form(""),
):
    """上传文档并直接入库；支持多文件逐文件自定义文档名称/逻辑标识，同 document_key 自动替换旧版本。"""
    identity = _resolve_identity(http_request.headers)
    config = knowledge_config(identity)
    file_metadata: dict[str, dict[str, str]] = {}
    try:
        safe_kb = normalize_kb_name(kb_name)
        if not files:
            raise ValueError("请至少选择一个文件")
        if len(files) > 1 and any((document_key, revision_id, effective_from)):
            raise ValueError("单文件版本字段仅适用于单文件上传，多文件请使用 document_manifest")
        safe_names = [safe_upload_name(file.filename or "") for file in files]
        if len(set(safe_names)) != len(safe_names):
            raise ValueError("一次上传中不能包含同名文件")
        if document_manifest.strip():
            raw_manifest = json.loads(document_manifest)
            if not isinstance(raw_manifest, list):
                raise ValueError("document_manifest 必须是 JSON 数组")
            for idx, entry in enumerate(raw_manifest):
                if not isinstance(entry, dict):
                    continue
                target_name = str(entry.get("filename") or "").strip()
                if not target_name and idx < len(safe_names):
                    target_name = safe_names[idx]
                if target_name in safe_names:
                    file_metadata[target_name] = {
                        k: str(entry.get(k) or "").strip()
                        for k in ("document_key", "display_name", "revision_id", "effective_from")
                        if str(entry.get(k) or "").strip()
                    }
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    batch_dir = kb_upload_dir / f"{safe_kb}_{uuid.uuid4().hex}"
    batch_dir.mkdir(parents=True, exist_ok=False)
    try:
        for upload, safe_name in zip(files, safe_names):
            target = batch_dir / safe_name
            written = 0
            with target.open("wb") as buffer:
                while chunk := await upload.read(1024 * 1024):
                    written += len(chunk)
                    if written > MAX_KB_FILE_BYTES:
                        raise HTTPException(status_code=413, detail=f"{safe_name} 超过 50MB 限制")
                    buffer.write(chunk)

        async with _kb_ingest_locks[str(config.kb_dir(safe_kb))]:
            def run_ingest():
                from app.rag.pipeline import clear_pipeline_cache, get_pipeline
                from app.rag.locking import knowledge_lock
                with knowledge_lock(config.kb_dir(safe_kb)):
                    clear_pipeline_cache()
                    pipeline = get_pipeline(kb=safe_kb, config=config, create=True)
                    source = batch_dir / safe_names[0] if len(safe_names) == 1 else batch_dir
                    report = pipeline.ingest(
                        source,
                        document_key=document_key.strip() or None,
                        revision_id=revision_id.strip() or None,
                        effective_from=effective_from.strip() or None,
                        file_metadata=file_metadata or None,
                    )
                    clear_pipeline_cache()
                    return report.to_dict()

            report = await asyncio.to_thread(run_ingest)
        return {"status": "indexed", "report": report}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("知识库入库失败 kb=%s", safe_kb)
        raise HTTPException(status_code=500, detail=f"知识库入库失败：{exc}") from exc
    finally:
        for upload in files:
            await upload.close()
        shutil.rmtree(batch_dir, ignore_errors=True)


@app.get("/api/download")
async def download_file(path: str, http_request: Request):
    """文件下载接口:严格限制在 output 目录内,防路径穿越。"""
    identity = _resolve_identity(http_request.headers)
    abs_path = resolve_owned_output_path(path, output_dir, identity)

    if not abs_path.exists():
        return {"error": "文件不存在"}

    return FileResponse(abs_path, filename=abs_path.name)


@app.get("/api/files")
async def list_files(path: str, http_request: Request):
    """文件列表查询接口:返回 output 目录下的文件元数据。"""
    identity = _resolve_identity(http_request.headers)
    abs_path = resolve_owned_output_path(path, output_dir, identity)

    if not abs_path.exists():
        return {"error": "目录不存在"}

    files = []
    try:
        for file_path in abs_path.rglob("*"):
            if file_path.relative_to(output_dir).parts[1:2] == ("skills",):
                continue
            if file_path.is_file():
                stat = file_path.stat()
                files.append(
                    {
                        "name": file_path.name,
                        "type": "file",
                        "path": str(file_path),
                        "size": stat.st_size,
                        "mtime": stat.st_mtime,
                    }
                )
    except Exception as e:
        return {"error": str(e)}

    files.sort(key=lambda x: x.get("mtime", 0), reverse=True)
    return {"files": files}


# ─── 历史会话 API ──────────────────────────────────────────────


@app.get("/api/sessions")
async def get_sessions(http_request: Request):
    """历史会话列表接口。"""
    identity = _resolve_identity(http_request.headers)
    try:
        sessions = list_sessions(50, identity.user_id, identity.tenant_id)
        return {"sessions": sessions}
    except Exception as e:
        logger.error("获取会话列表失败: %s", e)
        return {"sessions": [], "error": str(e)}


@app.get("/api/sessions/{thread_id}")
async def get_session_detail(thread_id: str, http_request: Request):
    """会话详情接口:返回元数据与所有历史消息。"""
    identity = _resolve_identity(http_request.headers)
    try:
        session = require_session(thread_id, identity)
        messages = get_session_messages(thread_id, identity.user_id, identity.tenant_id)
        session_dir = output_dir / f"session_{thread_id}"
        return {
            "session": session,
            "messages": messages,
            "session_path": str(session_dir) if session_dir.exists() else "",
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("获取会话详情失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/sessions/{thread_id}")
async def remove_session(thread_id: str, http_request: Request):
    """删除会话接口:若在运行则先取消,再删除会话及其消息。"""
    identity = _resolve_identity(http_request.headers)
    require_session(thread_id, identity)
    key = task_key(thread_id, identity)
    if settings.task_backend == 'redis':
        snapshot = task_store.latest_task(thread_id,identity)
        if snapshot and snapshot['status'] not in task_store.TERMINAL:
            raise HTTPException(status_code=409,detail='请先取消正在执行的任务，结束后再删除会话')
    try:
        task = active_tasks.get(key)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            _forget_task(key, task)

        deleted = delete_session(thread_id, identity.user_id, identity.tenant_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在或已删除")
        return {"status": "deleted", "thread_id": thread_id}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("删除会话失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ─── 健康检查与指标 ──────────────────────────────────────────


@app.get("/api/health")
async def health():
    """健康检查:返回服务状态、运行时长与指标快照。"""
    return {
        "status": "ok",
        "app": settings.app_name,
        "env": settings.app_env,
        "uptime_seconds": round(time.time() - _started_at, 2),
        "metrics": metrics.snapshot(),
    }


@app.get("/api/metrics")
async def get_metrics():
    """Prometheus 文本格式指标。"""
    from fastapi.responses import Response

    from app.observability.metrics import render_snapshot
    content=metrics.render_prometheus()
    if settings.task_backend=='redis':
        from app.api import broker
        try:
            snapshots=await asyncio.to_thread(broker.worker_metrics)
        except Exception:
            content+='worker_metrics_available 0\n'
        else:
            content+='worker_metrics_available 1\n'
            content+=f'workers_live {len(snapshots)}\n'
            for key,snapshot in snapshots.items():
                content+=render_snapshot(snapshot,key,include_types=False)
    return Response(content=content, media_type="text/plain; charset=utf-8")


# ─── WebSocket ────────────────────────────────────────────────


@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    """WebSocket 实时通讯核心接口,按 thread_id 定向推送 monitor 事件。"""
    try:
        identity = resolve_identity(websocket.headers)
        thread_id = claim_session(thread_id, identity)
    except (AuthError, HTTPException):
        await websocket.close(code=4401)
        return
    logger.info("建立 WebSocket 连接: %s", thread_id)
    await manager.connect(websocket, thread_id)

    subscribed_hub = False
    if settings.task_backend == "redis":
        await _redis_event_hub.subscribe(thread_id, websocket)
        subscribed_hub = True

    try:
        while True:
            data = await websocket.receive_text()
            await websocket.send_json({"type": "pong", "message": f"服务端已收到: {data}"})
    except WebSocketDisconnect:
        manager.disconnect(websocket, thread_id)
        logger.info("WebSocket 已断开: %s", thread_id)
    except Exception as e:
        logger.warning("WebSocket 连接异常: %s", e)
        manager.disconnect(websocket, thread_id)
    finally:
        if subscribed_hub:
            await _redis_event_hub.unsubscribe(thread_id, websocket)


if __name__ == "__main__":
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=True)
