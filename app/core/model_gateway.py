"""所有 OpenAI 兼容客户端共用的请求边界：配额、预算、有限重试和熔断。"""

import asyncio
import json
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from urllib.request import getproxies, proxy_bypass

import httpx

from app.agent.runtime import BudgetExceeded, execution, branch_state
from app.core.config import settings
from app.observability.metrics import metrics
from app.security.auth import get_identity_context


class RateLimitExceeded(RuntimeError):
    pass


class CircuitOpen(RuntimeError):
    pass


class _TaskDeadlineExceeded(TimeoutError):
    """任务自身墙钟期限到期，不应计入上游供应商熔断失败。"""


class LocalGate:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = defaultdict(int)
        self.users = defaultdict(int)
        self.tenants = defaultdict(int)
        self.windows = defaultdict(deque)

    def acquire(self, provider, user, tokens, lease):
        with self.lock:
            now = time.monotonic()
            window = self.windows[provider]
            while window and now - window[0][0] >= 60:
                window.popleft()
            if (self.active[provider] >= settings.llm_max_concurrent
                    or self.users[provider, user] >= settings.llm_max_concurrent_per_user
                    or self.tenants[provider, user[0]] >= settings.llm_max_concurrent_per_tenant
                    or len(window) >= settings.llm_requests_per_minute
                    or sum(entry[1] for entry in window) + tokens > settings.llm_tokens_per_minute):
                return False
            self.active[provider] += 1
            self.users[provider, user] += 1
            self.tenants[provider, user[0]] += 1
            window.append((now, tokens))
            return True

    def release(self, provider, user, lease):
        with self.lock:
            self.active[provider] -= 1
            self.users[provider, user] -= 1
            self.tenants[provider, user[0]] -= 1


gate = LocalGate()
_breakers = {}
_breaker_lock = threading.Lock()

# Gemini 3.x/4.x OpenAI 兼容层在多轮 tool_calls 时要求原样回传 extra_content.google.thought_signature，
# 但 langchain-openai 会剥离该扩展字段；在统一传输层按 tool_call.id 有界缓存并透明回填。
_GEMINI_HOST = "generativelanguage.googleapis.com"
_GEMINI_THOUGHT_SIG_FALLBACK = {"google": {"thought_signature": "skip_thought_signature_validator"}}
_gemini_tool_extras: "OrderedDict[str, dict]" = OrderedDict()
_gemini_extras_lock = threading.Lock()
_GEMINI_EXTRAS_MAX = 2048


def _is_gemini_openai_url(url: str) -> bool:
    return (urlparse(url).hostname or "").lower() == _GEMINI_HOST


def _remember_gemini_tool_extras(url: str, response: httpx.Response) -> None:
    if not _is_gemini_openai_url(url) or response.status_code >= 400:
        return
    try:
        payload = response.json()
    except Exception:
        return
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list):
        return
    captured: list[tuple[str, dict]] = []
    for choice in choices:
        msg = choice.get("message") if isinstance(choice, dict) else None
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not isinstance(tool_calls, list):
            continue
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id")
            extra = tc.get("extra_content")
            if isinstance(tc_id, str) and tc_id and isinstance(extra, dict) and extra:
                captured.append((tc_id, extra))
    if not captured:
        return
    with _gemini_extras_lock:
        for tc_id, extra in captured:
            _gemini_tool_extras[tc_id] = extra
            _gemini_tool_extras.move_to_end(tc_id)
        while len(_gemini_tool_extras) > _GEMINI_EXTRAS_MAX:
            _gemini_tool_extras.popitem(last=False)


def _inject_gemini_tool_extras(url: str, data: dict) -> bool:
    """对发往 Gemini 的历史 assistant tool_calls 透明回填缺失的 extra_content；返回是否修改了请求体。"""
    if not _is_gemini_openai_url(url):
        return False
    messages = data.get("messages")
    if not isinstance(messages, list):
        return False
    modified = False
    with _gemini_extras_lock:
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            tool_calls = msg.get("tool_calls")
            if not isinstance(tool_calls, list) or not tool_calls:
                continue
            has_any_sig = any(
                isinstance(tc, dict)
                and isinstance(tc.get("extra_content"), dict)
                and isinstance(tc["extra_content"].get("google"), dict)
                and bool(tc["extra_content"]["google"].get("thought_signature"))
                for tc in tool_calls
            )
            for idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict) or tc.get("extra_content"):
                    continue
                tc_id = tc.get("id")
                cached = _gemini_tool_extras.get(tc_id) if isinstance(tc_id, str) else None
                if cached is not None:
                    tc["extra_content"] = cached
                    has_any_sig = True
                    modified = True
                elif idx == 0 and not has_any_sig:
                    # 跨重启或缓存淘汰时，使用官方占位签名避免历史消息触发 400 校验失败。
                    tc["extra_content"] = _GEMINI_THOUGHT_SIG_FALLBACK
                    has_any_sig = True
                    modified = True
    return modified


def circuit_enter(provider):
    if settings.task_backend == "redis":
        from app.core.distributed_gate import circuit_enter as enter
        if not enter(provider):
            metrics.incr("dependency_circuit_rejected")
            raise CircuitOpen("外部服务熔断中，请稍后重试")
        return
    with _breaker_lock:
        state = _breakers.setdefault(provider, {"failures": 0, "until": 0, "probe": False})
        if state["until"]:
            if time.monotonic() < state["until"] or state["probe"]:
                metrics.incr("dependency_circuit_rejected")
                raise CircuitOpen("外部服务熔断中，请稍后重试")
            state["probe"] = True


def circuit_finish(provider, failed):
    if settings.task_backend == "redis":
        from app.core.distributed_gate import circuit_finish as finish
        finish(provider, failed)
        return
    with _breaker_lock:
        state = _breakers.setdefault(provider, {"failures": 0, "until": 0, "probe": False})
        state["probe"] = False
        if failed is None:
            return
        state["failures"] = state["failures"] + 1 if failed else 0
        if state["failures"] >= settings.circuit_failure_threshold:
            state["until"] = time.monotonic() + settings.circuit_cooldown_seconds
            metrics.incr("dependency_circuit_opened")
        elif not failed:
            state["until"] = 0


async def async_circuit_enter(provider):
    if settings.task_backend == "redis":
        from app.core.distributed_gate import async_circuit_enter as enter
        if not await enter(provider):
            metrics.incr("dependency_circuit_rejected")
            raise CircuitOpen("外部服务熔断中，请稍后重试")
        return
    circuit_enter(provider)


async def async_circuit_finish(provider, failed):
    if settings.task_backend == "redis":
        from app.core.distributed_gate import async_circuit_finish as finish
        await finish(provider, failed)
        return
    circuit_finish(provider, failed)


def remaining():
    scope = execution.get()
    duration = scope.remaining() if scope else settings.agent_timeout_seconds
    branch = branch_state.get()
    if branch:
        return 0 if branch['closed'] else max(0, min(duration, branch['deadline'] - time.monotonic()))
    return duration


def _parse_json_body(request) -> dict:
    if not request.content:
        return {}
    try:
        parsed = json.loads(request.content)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        return {}


def prepare(request):
    # 只改模型调用的预算字段，不读取/打印 Authorization 或业务正文。
    data = _parse_json_body(request)
    output_key = "max_completion_tokens" if "max_completion_tokens" in data else "max_tokens"
    mutated = _inject_gemini_tool_extras(str(request.url), data)
    if "messages" in data:
        data[output_key] = min(data.get(output_key) or settings.llm_max_output_tokens, settings.llm_max_output_tokens)
        mutated = True
    if mutated:
        request = httpx.Request(
            request.method,
            request.url,
            headers={k: v for k, v in request.headers.items() if k.lower() != "content-length"},
            json=data,
            extensions=request.extensions,
        )
    # 保守按 UTF-8 字节预留；不是把字符数冒充真实 tokenizer 用量。
    tokens = len(request.content) + int(data.get(output_key) or 0) + 32
    if tokens > settings.llm_tokens_per_minute:
        raise RateLimitExceeded("单次请求超过 Token 配额，请缩小上下文")
    identity = get_identity_context()
    user = (identity.tenant_id, identity.user_id) if identity else ("default", "anonymous")
    return request, urlparse(str(request.url)).netloc, user, tokens


def charge(request, output_tokens=0):
    scope = execution.get()
    if scope:
        scope.charge(request, output_tokens)
    if remaining() <= 0:
        raise _TaskDeadlineExceeded("任务期限已到")
    metrics.incr("model_request_attempts")


def request_gate():
    if settings.task_backend == "redis":
        from app.core.distributed_gate import RedisGate
        return RedisGate()
    return gate


def async_request_gate():
    if settings.task_backend == "redis":
        from app.core.distributed_gate import AsyncRedisGate
        return AsyncRedisGate()
    return gate


def fallback_request(request):
    if not settings.llm_fallback_model:
        return request
    data = _parse_json_body(request)
    if "messages" not in data:
        return request
    data["model"] = settings.llm_fallback_model
    return httpx.Request(
        request.method,
        request.url,
        headers={key: value for key, value in request.headers.items() if key.lower() != 'content-length'},
        json=data,
        extensions=request.extensions,
    )


def set_timeout(request):
    duration = min(settings.llm_request_timeout_seconds, remaining())
    if duration <= 0:
        raise _TaskDeadlineExceeded("任务期限已到")
    request.extensions["timeout"] = {
        "connect": min(settings.llm_connect_timeout_seconds, duration),
        "read": duration,
        "write": duration,
        "pool": min(settings.llm_queue_timeout_seconds, duration),
    }


def retry_delay(response, attempt):
    header = response.headers.get("Retry-After", "") if response is not None else ""
    try:
        delay = float(header)
    except ValueError:
        try:
            delay = (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError):
            delay = min(4, 0.5 * 2 ** attempt) * (0.75 + 0.25 * (uuid.uuid4().int % 1000) / 1000)
    return max(0, min(delay, remaining()))


_TRANSIENT = {408, 409, 429}
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _resolve_proxy_for_url(url: str) -> str | None:
    """读取环境变量或系统代理；本机回环地址与命中 NO_PROXY/系统例外列表的地址保持直连。"""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host or host in _LOOPBACK_HOSTS:
        return None
    try:
        if proxy_bypass(host):
            return None
    except Exception:
        pass
    proxies = getproxies()
    scheme = (parsed.scheme or "https").lower()
    proxy_url = proxies.get(scheme) or proxies.get("https") or proxies.get("http") or proxies.get("all")
    if proxy_url and "://" not in proxy_url:
        proxy_url = f"http://{proxy_url}"
    return proxy_url or None


class GovernedTransport(httpx.BaseTransport):
    def __init__(self, transport=None):
        self._custom_transport = transport is not None
        self.transport = transport or httpx.HTTPTransport(retries=0)
        self._proxy_transports: dict[str, httpx.HTTPTransport] = {}

    def _select_transport(self, request: httpx.Request) -> httpx.BaseTransport:
        if self._custom_transport:
            return self.transport
        proxy_url = _resolve_proxy_for_url(str(request.url))
        if not proxy_url:
            return self.transport
        cached = self._proxy_transports.get(proxy_url)
        if cached is None:
            cached = httpx.HTTPTransport(retries=0, proxy=proxy_url)
            self._proxy_transports[proxy_url] = cached
        return cached

    def handle_request(self, request):
        request, provider, user, tokens = prepare(request)
        for attempt in range(settings.llm_retry_attempts + 1):
            limiter = request_gate()
            lease = uuid.uuid4().hex
            queue_started = time.monotonic()
            end = time.monotonic() + min(settings.llm_queue_timeout_seconds, remaining())
            is_remote_limiter = settings.task_backend == "redis"
            backoff = 0.02 if is_remote_limiter else 0.01
            max_backoff = 0.08 if is_remote_limiter else 0.02
            while not limiter.acquire(provider, user, tokens, lease):
                if time.monotonic() >= end:
                    raise RateLimitExceeded("模型请求等待已超时")
                time.sleep(min(backoff, max(0.005, end - time.monotonic())))
                backoff = min(max_backoff, backoff * 1.5)
            metrics.observe('model_queue_wait', time.monotonic() - queue_started)
            request_started = time.monotonic()
            response = None
            failed = None
            entered = False
            try:
                circuit_enter(provider)
                entered = True
                data = _parse_json_body(request)
                is_stream = bool(data.get("stream"))
                charge(tokens, data.get("max_completion_tokens", data.get("max_tokens", 0)))
                set_timeout(request)
                response = self._select_transport(request).handle_request(request)
                if not (is_stream and response.status_code < 400):
                    response.read()
                    _remember_gemini_tool_extras(str(request.url), response)
                failed = True if response.status_code in _TRANSIENT or response.status_code >= 500 else (False if response.status_code < 400 else None)
            except _TaskDeadlineExceeded:
                failed = None
                raise
            except (TimeoutError, httpx.TransportError):
                failed = True
                if attempt >= settings.llm_retry_attempts:
                    raise
            finally:
                metrics.observe('model_request', time.monotonic() - request_started)
                limiter.release(provider, user, lease)
                if entered:
                    circuit_finish(provider, failed)
            if not failed or attempt >= settings.llm_retry_attempts:
                return response
            metrics.incr("model_retries")
            delay = retry_delay(response, attempt)
            if response is not None:
                response.close()
            time.sleep(delay)
            request = fallback_request(request)

    def close(self):
        self.transport.close()
        for proxy_transport in self._proxy_transports.values():
            proxy_transport.close()
        self._proxy_transports.clear()


class GovernedAsyncTransport(httpx.AsyncBaseTransport):
    def __init__(self, transport=None):
        self._custom_transport = transport is not None
        self.transport = transport or httpx.AsyncHTTPTransport(retries=0)
        self._proxy_transports: dict[str, httpx.AsyncHTTPTransport] = {}

    def _select_transport(self, request: httpx.Request) -> httpx.AsyncBaseTransport:
        if self._custom_transport:
            return self.transport
        proxy_url = _resolve_proxy_for_url(str(request.url))
        if not proxy_url:
            return self.transport
        cached = self._proxy_transports.get(proxy_url)
        if cached is None:
            cached = httpx.AsyncHTTPTransport(retries=0, proxy=proxy_url)
            self._proxy_transports[proxy_url] = cached
        return cached

    async def handle_async_request(self, request):
        request, provider, user, tokens = prepare(request)
        for attempt in range(settings.llm_retry_attempts + 1):
            limiter = async_request_gate()
            is_async_limiter = asyncio.iscoroutinefunction(limiter.acquire)
            lease = uuid.uuid4().hex
            queue_started = time.monotonic()
            end = time.monotonic() + min(settings.llm_queue_timeout_seconds, remaining())
            backoff = 0.02 if is_async_limiter else 0.01
            max_backoff = 0.08 if is_async_limiter else 0.02
            while True:
                acquired = (
                    await limiter.acquire(provider, user, tokens, lease)
                    if is_async_limiter
                    else limiter.acquire(provider, user, tokens, lease)
                )
                if acquired:
                    break
                if time.monotonic() >= end:
                    raise RateLimitExceeded("模型请求等待已超时")
                await asyncio.sleep(min(backoff, max(0.005, end - time.monotonic())))
                backoff = min(max_backoff, backoff * 1.5)
            metrics.observe('model_queue_wait', time.monotonic() - queue_started)
            request_started = time.monotonic()
            response = None
            failed = None
            entered = False
            try:
                await async_circuit_enter(provider)
                entered = True
                data = _parse_json_body(request)
                is_stream = bool(data.get("stream"))
                charge(tokens, data.get("max_completion_tokens", data.get("max_tokens", 0)))
                set_timeout(request)
                async with asyncio.timeout(min(settings.llm_request_timeout_seconds, remaining())):
                    response = await self._select_transport(request).handle_async_request(request)
                    if not (is_stream and response.status_code < 400):
                        await response.aread()
                        _remember_gemini_tool_extras(str(request.url), response)
                failed = True if response.status_code in _TRANSIENT or response.status_code >= 500 else (False if response.status_code < 400 else None)
            except _TaskDeadlineExceeded:
                failed = None
                raise
            except (TimeoutError, httpx.TransportError):
                failed = True
                if attempt >= settings.llm_retry_attempts:
                    raise
            finally:
                metrics.observe('model_request', time.monotonic() - request_started)
                if is_async_limiter:
                    await limiter.release(provider, user, lease)
                else:
                    limiter.release(provider, user, lease)
                if entered:
                    await async_circuit_finish(provider, failed)
            if not failed or attempt >= settings.llm_retry_attempts:
                return response
            metrics.incr("model_retries")
            delay = retry_delay(response, attempt)
            if response is not None:
                await response.aclose()
            await asyncio.sleep(delay)
            request = fallback_request(request)

    async def aclose(self):
        await self.transport.aclose()
        for proxy_transport in self._proxy_transports.values():
            await proxy_transport.aclose()
        self._proxy_transports.clear()


def sync_client():
    return httpx.Client(transport=GovernedTransport(), timeout=settings.llm_request_timeout_seconds)


def async_client():
    return httpx.AsyncClient(transport=GovernedAsyncTransport(), timeout=settings.llm_request_timeout_seconds)
