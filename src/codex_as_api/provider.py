from __future__ import annotations

import errno
import hashlib
import http.client
import io
import json
import math
import os
import pathlib
import platform
import re
import socket
import ssl
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, NoReturn, cast

import httpx

from . import __version__, cache_diagnostics
from .auth import (
    ChatGPTOAuthCatalogUnavailableError,
    ChatGPTOAuthError,
    ChatGPTOAuthInvalidRequestError,
    ChatGPTOAuthMissingError,
    ChatGPTOAuthProtocolError,
    ChatGPTOAuthRefreshError,
    ChatGPTOAuthUpstreamError,
    redact_text,
    refresh_after_unauthorized,
    token_for_request,
    validate_auth_environment,
)
from .codex_version import (
    CODEX_CLI_ORIGINATOR as CODEX_CLI_ORIGINATOR,
)
from .codex_version import (
    CODEX_NPM_PACKAGE_NAME,
    ChatGPTOAuthCodexVersionInvalidError,
    CodexVersionProvider,
    CodexVersionResolver,
    default_codex_version_resolver,
    validate_codex_version,
)
from .codex_version import (
    codex_cli_headers_for_version as _codex_version_headers_for_version,
)
from .diagnostics import emit as diagnostic_emit
from .messages import AssistantResponse, Message, MessageRole, ToolCall, ToolSchema, Usage
from .model_capabilities import (
    DEFAULT_MODEL_CATALOG_TIMEOUT_SECONDS,
    DEFAULT_MODEL_CATALOG_TTL_SECONDS,
    LITE_HEADER_NAME,
    LITE_HEADER_VALUE,
    RESPONSES_LITE_ENV,
    SESSION_ID_KEY,
    THREAD_ID_KEY,
    CatalogKey,
    CatalogLoadResult,
    ModelCapability,
    ModelCatalogCache,
    ModelCatalogSnapshot,
    apply_model_capability_fields,
    build_codex_client_metadata,
    resolve_codex_metadata_enabled,
    resolve_model,
    resolve_responses_lite_mode,
    use_responses_lite,
    validate_model_capability_environment,
)
from .protocol import (
    reasoning_from_response_items,
    reasoning_parts_from_response_items,
    response_failure_message,
)
from .reasoning_signature import (
    extract_reasoning_item_for_model,
    is_reasoning_model_compatible,
    validate_replayable_reasoning_item,
)
from .strict_json import strict_json_loads

CHATGPT_OAUTH_DEFAULT_BASE_URL = "https://chatgpt.com/backend-api/codex"
SIWC_BASE_URL = "https://api.openai.com/v1"
BACKEND_ENV = "CODEX_AS_API_BACKEND"
SIWC_TOOL_NAMESPACE = "codex_as_api"
_SIWC_PAYLOAD_FIELDS = frozenset({
    "model", "instructions", "input", "tools", "tool_choice", "parallel_tool_calls",
    "stream", "store", "include", "reasoning", "text", "service_tier", "prompt_cache_key",
})
CHATGPT_OAUTH_DEFAULT_TIMEOUT = 300.0
REMOTE_COMPACTION_MARKER = "[Remote Responses compacted history]"
CODEX_CLI_VERSION_ENV = "CODEX_AS_API_CODEX_CLI_VERSION"
KNOWN_REASONING_MODES = frozenset({"standard", "pro"})
KNOWN_REASONING_CONTEXTS = frozenset({"auto", "current_turn", "all_turns"})
KNOWN_IMAGE_DETAILS = frozenset({"auto", "low", "high", "original"})
KNOWN_VERBOSITY_VALUES = frozenset({"low", "medium", "high"})
_RESPONSE_EVENT_TYPES = frozenset(
    {
        "response.created",
        "response.metadata",
        "codex.response.metadata",
        "responsesapi.websocket_timing",
        "response.in_progress",
        "response.queued",
        "response.output_item.added",
        "response.output_item.done",
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.delta",
        "response.output_text.done",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.web_search_call.in_progress",
        "response.web_search_call.searching",
        "response.web_search_call.completed",
        "response.image_generation_call.in_progress",
        "response.image_generation_call.generating",
        "response.image_generation_call.partial_image",
        "response.image_generation_call.completed",
        "response.failed",
        "response.incomplete",
        "response.completed",
    }
)
_UNSUPPORTED_RESPONSE_EVENT_TYPES = frozenset(
    {
        "response.file_search_call.in_progress",
        "response.file_search_call.searching",
        "response.file_search_call.completed",
        "response.code_interpreter_call.in_progress",
        "response.code_interpreter_call.interpreting",
        "response.code_interpreter_call_code.delta",
        "response.code_interpreter_call_code.done",
        "response.code_interpreter_call.completed",
        "response.mcp_call.in_progress",
        "response.mcp_call_arguments.delta",
        "response.mcp_call_arguments.done",
        "response.mcp_call.completed",
        "response.mcp_call.failed",
        "response.mcp_list_tools.in_progress",
        "response.mcp_list_tools.completed",
        "response.mcp_list_tools.failed",
        "response.shell_call_command.added",
        "response.shell_call_command.delta",
        "response.shell_call_command.done",
        "response.shell_call_output_content.delta",
        "response.shell_call_output_content.done",
        "response.audio.delta",
        "response.audio.done",
        "response.audio.transcript.delta",
        "response.audio.transcript.done",
        "response.refusal.delta",
        "response.refusal.done",
        "response.custom_tool_call_input.delta",
        "response.custom_tool_call_input.done",
    }
)
RESPONSE_CHAIN_CAPACITY = 256
_CODEX_CLI_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}(?:[-+][0-9A-Za-z.-]+)?$")
_PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
_UPSTREAM_CONTRACT_PATH = _PROJECT_ROOT / "config" / "codex-upstream-contract.json"
_PACKAGE_UPSTREAM_CONTRACT_PATH = pathlib.Path(__file__).resolve().with_name("codex-upstream-contract.json")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _urlopen_no_redirect(request: urllib.request.Request, *, timeout: float) -> Any:
    return _NO_REDIRECT_OPENER.open(request, timeout=timeout)


def _load_codex_compatibility_version() -> str:
    path = _PACKAGE_UPSTREAM_CONTRACT_PATH if _PACKAGE_UPSTREAM_CONTRACT_PATH.exists() else _UPSTREAM_CONTRACT_PATH
    try:
        document = strict_json_loads(path.read_text(encoding="utf-8"))
        version = document["upstream"]["version"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"invalid bundled Codex upstream contract: {exc}") from exc
    if not isinstance(version, str) or _CODEX_CLI_VERSION_RE.fullmatch(version) is None:
        raise RuntimeError("bundled Codex upstream contract has an invalid version")
    return version


CODEX_COMPATIBILITY_VERSION = _load_codex_compatibility_version()


class _ResponseChainStore:
    """Thread-safe, process-local replay history for public response IDs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._chains: OrderedDict[
            tuple[str, str],
            tuple[list[dict[str, Any]], list[dict[str, Any]], str | None],
        ] = OrderedDict()

    def resolve(
        self,
        response_id: str,
        *,
        account_id: str,
        current_comp_hash: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            key = (account_id, response_id)
            chain = self._chains.get(key)
            if chain is None:
                raise ChatGPTOAuthInvalidRequestError("previous_response_id is unknown or has been evicted")
            request_input, response_output, source_comp_hash = chain
            if (
                source_comp_hash is not None
                and current_comp_hash is not None
                and source_comp_hash != current_comp_hash
            ):
                raise ChatGPTOAuthInvalidRequestError(
                    "previous_response_id requires compaction because the model compatibility hash changed"
                )
            self._chains.move_to_end(key)
            return deepcopy([*request_input, *response_output])

    def commit(
        self,
        response_id: str,
        request_input: Sequence[dict[str, Any]],
        response_output: Sequence[dict[str, Any]],
        *,
        account_id: str,
        comp_hash: str | None = None,
    ) -> None:
        with self._lock:
            key = (account_id, response_id)
            self._chains[key] = (
                deepcopy(list(request_input)),
                deepcopy(list(response_output)),
                comp_hash,
            )
            self._chains.move_to_end(key)
            while len(self._chains) > RESPONSE_CHAIN_CAPACITY:
                self._chains.popitem(last=False)


class _RequestCancellation:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._callback: Callable[[], None] | None = None

    def check(self) -> None:
        with self._lock:
            if self._cancelled:
                raise OSError("Upstream request was cancelled by the client")

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @contextmanager
    def bind(self, callback: Callable[[], None]) -> Iterator[None]:
        # One active binding: pool-wait wakeup ends before the socket-close binding.
        with self._lock:
            if self._cancelled:
                raise OSError("Upstream request was cancelled by the client")
            self._callback = callback
        try:
            yield
        finally:
            with self._lock:
                self._callback = None

    def cancel(self) -> None:
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            callback, self._callback = self._callback, None
        if callback is not None:
            callback()


@dataclass(frozen=True, slots=True)
class PreparedChatRequest:
    payload: dict[str, Any]
    replay_input: tuple[dict[str, Any], ...]
    snapshot: ModelCatalogSnapshot
    capability: ModelCapability
    tool_names: dict[str, str] = field(default_factory=dict)
    cancel: _RequestCancellation = field(default_factory=_RequestCancellation, compare=False, repr=False)
    extra_headers: dict[str, str] = field(default_factory=dict)


class _TransportHeaders(dict[str, str]):
    def __init__(self, *args: Any, catalog_key: CatalogKey | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.catalog_key = catalog_key
        self.cancel: _RequestCancellation | None = None


def validate_codex_cli_version_environment() -> None:
    raw = os.getenv(CODEX_CLI_VERSION_ENV)
    if raw is not None:
        raise ValueError(
            f"{CODEX_CLI_VERSION_ENV} is not supported; Codex CLI wire version is resolved dynamically "
            f"from npm {CODEX_NPM_PACKAGE_NAME}"
        )


def resolve_codex_cli_version(
    resolver: CodexVersionResolver | CodexVersionProvider | None = None,
) -> str:
    validate_codex_cli_version_environment()
    target = default_codex_version_resolver if resolver is None else resolver
    if isinstance(target, CodexVersionResolver):
        return target.resolve()
    if callable(target):
        return validate_codex_version(target(), source="Codex version resolver")
    raise ChatGPTOAuthCodexVersionInvalidError(
        "version_resolver must be a CodexVersionResolver or callable returning a version string"
    )


def codex_cli_headers_for_version(
    version: str | None,
    *,
    codex_as_api_version: str | None = None,
) -> dict[str, str]:
    effective_package_version = __version__ if codex_as_api_version is None else codex_as_api_version
    return _codex_version_headers_for_version(
        cast(str, version),
        codex_as_api_version=effective_package_version,
    )


def _codex_cli_headers(client_version: str | None = None) -> dict[str, str]:
    resolved = resolve_codex_cli_version() if client_version is None else client_version
    return codex_cli_headers_for_version(resolved)


def _codex_os_info() -> str:
    return f"{_codex_os_name()} {platform.release() or 'unknown'}; {platform.machine() or 'unknown'}"


def _codex_os_name() -> str:
    system = platform.system()
    if system == "Darwin":
        return "Mac OS"
    return system or "unknown"


def _sanitize_header_value(value: str) -> str:
    return "".join(ch if " " <= ch <= "~" else "_" for ch in value)


PINNED_CODEX_CLI_VERSION = CODEX_COMPATIBILITY_VERSION


def _normalize_base_url(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("base_url must be a non-empty HTTP(S) URL")
    if value != value.strip():
        raise ValueError("base_url must not contain surrounding whitespace")
    if any(character.isspace() or unicodedata.category(character) == "Cc" for character in value):
        raise ValueError("base_url must not contain whitespace or control characters")
    if re.search(r"%(?![0-9A-Fa-f]{2})", value):
        raise ValueError("base_url contains an invalid percent escape")
    try:
        parsed = urllib.parse.urlsplit(value)
        _ = parsed.port
    except (TypeError, ValueError) as exc:
        raise ValueError("base_url must be a valid HTTP(S) URL") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
    ):
        raise ValueError("base_url must be an HTTP(S) URL without credentials, query, or fragment")
    return value.rstrip("/")


def _validate_header_token(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or not all("!" <= char <= "~" for char in value):
        raise ChatGPTOAuthInvalidRequestError(f"{field} must contain only visible ASCII characters without spaces")
    return value


def _response_socket(response: Any) -> Any | None:
    stream = response
    for _ in range(2):
        direct = getattr(stream, "_socket", None)
        if direct is not None:
            return direct
        buffered = getattr(stream, "fp", None)
        raw = getattr(buffered, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            return sock
        if buffered is None:
            break
        stream = buffered
    return None


def _stop_response(response: Any) -> None:
    sock = _response_socket(response)
    if sock is not None:
        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
    else:
        response.close()
    diagnostic_emit("transport_cancelled", socket_shutdown=sock is not None)


class _SSEIdleTimeoutError(TimeoutError):
    pass


class _LegacySSEReader:
    """Bound time between SSE events, even when comments or partial lines arrive."""

    def __init__(self, response: Any, timeout: float, *, started: float | None = None) -> None:
        self.response = response
        self.socket = _response_socket(response)
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.buffer = b""
        self.expired = False
        self._closed = False
        self._condition = threading.Condition()
        self._watcher = None
        self.started = time.monotonic() if started is None else started
        self._last_exit = time.monotonic()
        self.max_read_wait_ms = self.max_consumer_gap_ms = 0
        self.last_keepalive_ms: int | None = None
        if self.socket is not None:
            # One request-scoped waiter; recv timeouts alone are extended by
            # heartbeat bytes and may be reset internally by HTTP transports.
            self._watcher = threading.Thread(target=self._watch, name="legacy-sse-deadline", daemon=True)
            self._watcher.start()

    def _watch(self) -> None:
        with self._condition:
            while not self._closed:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    self.expired = True
                    break
                self._condition.wait(remaining)
            if self._closed:
                return
        if self.socket is not None:
            with suppress(OSError):
                self.socket.shutdown(socket.SHUT_RDWR)

    def event_received(self) -> None:
        with self._condition:
            self.deadline = time.monotonic() + self.timeout
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify()
        if self._watcher is not None:
            self._watcher.join()

    def readline(self) -> bytes:
        self.max_consumer_gap_ms = max(self.max_consumer_gap_ms,
                                      round(1000 * (time.monotonic() - self._last_exit)))
        try:
            line = self._readline()
            if line.startswith(b":"):
                self.last_keepalive_ms = round(1000 * (time.monotonic() - self.started))
            return line
        finally:
            self._last_exit = time.monotonic()

    def timings(self) -> dict[str, int | None]:
        return {"max_read_wait_ms": self.max_read_wait_ms, "max_consumer_gap_ms": self.max_consumer_gap_ms,
                "last_keepalive_ms": self.last_keepalive_ms}

    def _readline(self) -> bytes:
        while b"\n" not in self.buffer:
            remaining = self.deadline - time.monotonic()
            if self.expired or remaining <= 0:
                raise _SSEIdleTimeoutError("Upstream idle timeout waiting for SSE")
            read1 = getattr(self.response, "read1", None)
            started = time.monotonic()
            try:
                if self.socket is None or not callable(read1):
                    return cast(bytes, self.response.readline())
                self.socket.settimeout(remaining)
                chunk = read1(64 * 1024)
            except (OSError, httpx.HTTPError) as exc:
                if self.expired or time.monotonic() >= self.deadline:
                    raise _SSEIdleTimeoutError("Upstream idle timeout waiting for SSE") from exc
                raise
            finally:
                self.max_read_wait_ms = max(self.max_read_wait_ms, round(1000 * (time.monotonic() - started)))
            if self.expired:
                raise _SSEIdleTimeoutError("Upstream idle timeout waiting for SSE")
            if not chunk:
                line, self.buffer = self.buffer, b""
                return line
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line + b"\n"


def _read_response_before_deadline(response: Any, deadline: float) -> bytes:
    sock = _response_socket(response)
    read1 = getattr(response, "read1", None)
    if sock is None or not callable(read1):
        body = response.read()
        if time.monotonic() >= deadline:
            raise TimeoutError("upstream response body exceeded its total deadline")
        return cast(bytes, body)

    chunks: list[bytes] = []
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("upstream response body exceeded its total deadline")
        sock.settimeout(remaining)
        chunk = read1(64 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        if callable(getattr(response, "isclosed", None)) and response.isclosed():
            return b"".join(chunks)


def _http_error_body(
    exc: urllib.error.HTTPError,
    token_values: tuple[str | None, ...],
    *,
    deadline: float | None = None,
) -> str:
    try:
        raw = exc.read() if deadline is None else _read_response_before_deadline(exc, deadline)
        body = raw.decode("utf-8", "replace")
    except (OSError, ValueError, TimeoutError, http.client.HTTPException):
        return "could not read upstream error body"
    redacted = redact_text(body, *token_values)
    cache_diagnostics.upstream_error(redacted, status=exc.code)
    return redacted


# Отказы плана SIWC и их HTTP-статусы по Errors and recovery; `response.failed`
# посреди потока приходит без `status`, поэтому статус берётся из этой карты.
_SUBSCRIPTION_SHARING_STATUS = {
    "subscription_sharing_usage_limit_exceeded": 429,
    "subscription_sharing_user_not_eligible": 403,
    "subscription_sharing_usage_unavailable": 503,
}


def _upstream_error_code(value: object) -> str | None:
    """`error.code` из события потока или JSON-тела HTTP-ошибки; иначе None."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, dict):
        return None
    response = value.get("response")
    error = response.get("error") if isinstance(response, dict) else None
    if not isinstance(error, dict):
        error = value.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) and code else None


def _upstream_event_error(event: dict[str, Any], status_label: str) -> ChatGPTOAuthUpstreamError:
    """Отказ из события потока с кодом OpenAI: отказ плана сохраняет свой статус, а не 502."""
    code = _upstream_error_code(event)
    status = _SUBSCRIPTION_SHARING_STATUS.get(code or "", 502)
    return ChatGPTOAuthUpstreamError(status, response_failure_message(event, status_label), code=code)


def _redact_failure_event(
    value: Any,
    token_values: tuple[str | None, ...],
) -> Any:
    if isinstance(value, str):
        return redact_text(value, *token_values)
    if isinstance(value, list):
        return [_redact_failure_event(item, token_values) for item in value]
    if isinstance(value, dict):
        return {key: _redact_failure_event(item, token_values) for key, item in value.items()}
    return value


def codex_session_headers(payload: dict[str, Any]) -> dict[str, str]:
    """Session headers the official Codex CLI sends on every Responses request.

    The ChatGPT Codex backend does not reuse its prompt cache from
    ``prompt_cache_key`` alone: measured 2026-10-27, an identical 7k-token prefix
    read 0 cached tokens on every request without these headers and 7,296 with them.
    """
    metadata = payload.get("client_metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    def non_empty(value: Any) -> str | None:
        return value if isinstance(value, str) and value.strip() else None

    session_id = non_empty(metadata.get("session_id")) or non_empty(payload.get("prompt_cache_key"))
    if session_id is None:
        return {}
    thread_id = non_empty(metadata.get("thread_id")) or session_id
    if any(ch in value for value in (session_id, thread_id) for ch in ("\r", "\n")):
        return {}
    return {"session-id": session_id, "thread-id": thread_id, "x-client-request-id": thread_id}


def resolve_backend(value: str | None = None) -> str:
    backend = os.getenv(BACKEND_ENV, "codex") if value is None else value
    if backend not in {"codex", "siwc"}:
        raise ValueError(f"{BACKEND_ENV}: допускаются только codex и siwc")
    return backend


class _HTTPXResponse:
    """Cancellable HTTP stream connected to the existing SSE decoder."""

    def __init__(self, response: httpx.Response, network_stream: Any = None) -> None:
        self.headers = response.headers
        self.status = response.status_code
        self._socket = network_stream.get_extra_info("socket") if network_stream is not None else None
        self._response = response
        self._chunks = response.iter_bytes()
        self._buffer = b""

    def read1(self, _size: int) -> bytes:
        return cast(bytes, next(self._chunks, b""))

    def readline(self) -> bytes:
        while b"\n" not in self._buffer:
            chunk = next(self._chunks, b"")
            if not chunk:
                line, self._buffer = self._buffer, b""
                return line
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        return line + b"\n"

    def read(self) -> bytes:
        body, self._buffer = self._buffer + b"".join(self._chunks), b""
        return body

    def close(self) -> None:
        self._response.close()


def _transport_eof_kind(exc: BaseException) -> str:
    causes: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and len(causes) < 16 and all(current is not item for item in causes):
        causes.append(current)
        current = current.__cause__ or current.__context__
    if any(isinstance(item, _SSEIdleTimeoutError) for item in causes):
        return "event_timeout"
    if any(isinstance(item, ssl.SSLEOFError) for item in causes):
        return "ssl_eof"
    if any(isinstance(item, http.client.IncompleteRead) for item in causes):
        return "incomplete_read"
    if any(isinstance(item, (TimeoutError, httpx.TimeoutException)) for item in causes):
        return "socket_timeout"
    if any(isinstance(item, httpx.RemoteProtocolError) for item in causes):
        return "http_protocol_error"
    return "transport_error"


class ChatGPTOAuthProvider:
    name: str = "chatgpt_oauth"
    provider_namespace: str = "agent.provider.chatgpt_oauth"
    supports_prompt_cache_key: bool = True

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        backend: str | None = None,
        http_client: httpx.Client | None = None,
        auth_json_path: str | None = None,
        timeout: float | None = None,
        catalog_timeout: float | None = None,
        catalog_ttl: float | None = None,
        version_resolver: CodexVersionResolver | CodexVersionProvider | None = None,
        siwc_transport: str | None = None,
        legacy_routing: str | None = None,
        subagent_identity: str | None = None,
    ) -> None:
        self.backend = resolve_backend(backend)
        self.legacy_routing = legacy_routing or os.getenv("CODEX_AS_API_LEGACY_ROUTING", "observe")
        if self.legacy_routing not in {"observe", "shadow", "turn-state", "native"}:
            raise ValueError("Legacy routing must be observe, shadow, turn-state or native")
        self.subagent_identity = subagent_identity or os.getenv("CODEX_AS_API_SUBAGENT_IDENTITY", "off")
        if self.subagent_identity not in {"off", "thread"}:
            raise ValueError("Subagent identity must be off or thread")
        self._legacy_routing: Any = None
        if self.backend == "codex" and self.legacy_routing != "observe":
            from .legacy_routing import LegacyRouting
            self._legacy_routing = LegacyRouting()
        self.siwc_transport = siwc_transport or os.getenv("CODEX_AS_API_SIWC_TRANSPORT", "websocket")
        if self.backend == "siwc" and self.siwc_transport not in {"http", "websocket"}:
            raise ValueError("SIWC transport must be http or websocket")
        self._siwc_websockets: Any = None
        if self.backend == "siwc" and self.siwc_transport == "websocket":
            from .siwc_transport import SIWCWebSocketPool
            self._siwc_websockets = SIWCWebSocketPool()
        if self.backend == "codex":
            validate_codex_cli_version_environment()
            validate_auth_environment()
            validate_model_capability_environment()
        if version_resolver is not None and not (
            isinstance(version_resolver, CodexVersionResolver) or callable(version_resolver)
        ):
            raise ChatGPTOAuthCodexVersionInvalidError(
                "version_resolver must be a CodexVersionResolver or callable returning a version string"
            )
        if model is not None and (not isinstance(model, str) or not model.strip() or model != model.strip()):
            raise ValueError("model must be a non-empty string when provided")
        if auth_json_path is not None and not auth_json_path.strip():
            raise ValueError("auth_json_path must be a non-empty string")
        self.model = model
        if self.backend == "siwc":
            if base_url is not None and base_url != SIWC_BASE_URL:
                raise ValueError("SIWC допускает только https://api.openai.com/v1")
            self.base_url = SIWC_BASE_URL
        else:
            self.base_url = _normalize_base_url(CHATGPT_OAUTH_DEFAULT_BASE_URL if base_url is None else base_url)
        self._http_client = http_client
        self.auth_json_path: str | None
        if self.backend == "siwc":
            from .siwc_auth import resolve_auth_path as resolve_siwc_auth_path
            self.auth_json_path = os.fspath(resolve_siwc_auth_path(auth_json_path))
        else:
            self.auth_json_path = auth_json_path
        self.timeout = (
            CHATGPT_OAUTH_DEFAULT_TIMEOUT if timeout is None else _validate_positive_finite(timeout, "timeout")
        )
        self.catalog_timeout = (
            DEFAULT_MODEL_CATALOG_TIMEOUT_SECONDS
            if catalog_timeout is None
            else _validate_positive_finite(catalog_timeout, "catalog_timeout")
        )
        self.catalog_ttl = (
            DEFAULT_MODEL_CATALOG_TTL_SECONDS
            if catalog_ttl is None
            else _validate_positive_finite(catalog_ttl, "catalog_ttl")
        )
        self.api_key = None
        self._version_resolver: CodexVersionResolver | CodexVersionProvider = (
            default_codex_version_resolver if version_resolver is None else version_resolver
        )
        self._active_response_lock = threading.Lock()
        self._active_responses: set[Any] = set()
        self._model_catalog_cache = ModelCatalogCache()
        self._response_chains = _ResponseChainStore()

    def _resolve_client_version(self) -> str:
        if self.backend == "siwc":
            return "siwc"
        return resolve_codex_cli_version(self._version_resolver)

    def _require_token_profile(self, token: Any) -> None:
        if getattr(token, "oauth_profile", "codex") != self.backend:
            raise ChatGPTOAuthMissingError("Профиль OAuth не соответствует выбранному backend")

    def _token_for_request(self) -> Any:
        token = (
            token_for_request(self.auth_json_path, expected_profile="siwc")
            if self.backend == "siwc"
            else token_for_request(self.auth_json_path)
        )
        self._require_token_profile(token)
        return token

    def _refresh_after_unauthorized(self, token: Any) -> Any:
        self._require_token_profile(token)
        refreshed = (
            refresh_after_unauthorized(token, expected_profile="siwc")
            if self.backend == "siwc"
            else refresh_after_unauthorized(token)
        )
        self._require_token_profile(refreshed)
        return refreshed

    @contextmanager
    def _open_request(
        self, request: urllib.request.Request, *, timeout: float, cancel: _RequestCancellation | None = None,
        skip_unauthorized_body: bool = False,
    ) -> Iterator[Any]:
        if self.backend != "siwc" and cancel is None:
            with _urlopen_no_redirect(request, timeout=timeout) as response:
                yield response
            return
        if self.backend == "siwc" and (self.base_url != SIWC_BASE_URL or request.full_url not in {
            f"{SIWC_BASE_URL}/models", f"{SIWC_BASE_URL}/responses",
        }):
            raise ChatGPTOAuthInvalidRequestError("Адрес запроса не входит в публичный контракт SIWC")
        content = request.data
        if content is not None and not isinstance(content, bytes):
            raise ChatGPTOAuthInvalidRequestError("Тело публичного запроса должно содержать байты JSON")
        # The same cancellable transport serves SIWC HTTP and Legacy inference.
        # Catalog/compact retain their bounded urllib path; all honor HTTPS_PROXY.
        client = self._http_client or httpx.Client(trust_env=True)
        response = None
        network_stream: Any = None

        def stop() -> None:
            started = time.monotonic()
            socket_shutdown = False
            if network_stream is not None:
                raw_socket = network_stream.get_extra_info("socket")
                if raw_socket is not None:
                    # close() не прерывает recv другого потока без shutdown().
                    # Linux EBADF означает, что дескриптор уже закрыт — требуемое состояние достигнуто.
                    try:
                        raw_socket.shutdown(socket.SHUT_RDWR)
                    except OSError as exc:
                        socket_shutdown = exc.errno == errno.EBADF
                    else:
                        socket_shutdown = True
                network_stream.close()
            if response is not None:
                response.close()
            diagnostic_emit("transport_cancelled", socket_shutdown=socket_shutdown,
                            cancel_ms=round(1000 * (time.monotonic() - started)))

        def trace(name: str, info: dict[str, Any]) -> None:
            nonlocal network_stream
            if name.endswith(("connect_tcp.complete", "start_tls.complete")):
                network_stream = info["return_value"]
            if cancel is not None:
                try:
                    cancel.check()
                except OSError:
                    stop()
                    raise

        try:
            public_request = httpx.Request(
                request.get_method(), request.full_url,
                headers=dict(request.header_items()), content=content,
                extensions={"timeout": dict.fromkeys(("connect", "read", "write", "pool"), timeout),
                            **({"trace": trace} if cancel is not None else {})},
            )
            with cancel.bind(stop) if cancel is not None else nullcontext():
                response = client.send(public_request, stream=True, auth=None, follow_redirects=False)
                if cancel is not None:
                    cancel.check()
                if response.status_code >= 300:
                    error_headers = http.client.HTTPMessage()
                    for key, value in response.headers.items():
                        error_headers[key] = value
                    raise urllib.error.HTTPError(
                        request.full_url, response.status_code, "Ошибка публичного API",
                        error_headers, io.BytesIO(b"" if response.status_code == 401 and skip_unauthorized_body else
                            _read_response_before_deadline(_HTTPXResponse(response, network_stream),
                                                           time.monotonic() + timeout)),
                    )
                yield _HTTPXResponse(response, network_stream)
        except httpx.HTTPError as exc:
            raise OSError(str(exc)) from exc
        finally:
            if response is not None:
                response.close()
            if self._http_client is None:
                client.close()

    def _legacy_routing_call(self, operation: str, callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return callback(*args, **kwargs)
        except Exception:
            if self.legacy_routing == "native":
                raise
            diagnostic_emit("legacy_routing_error", routing_mode=self.legacy_routing, routing_error_kind=operation)
            return None

    def cancel_current_requests(self) -> None:
        with self._active_response_lock:
            responses = list(self._active_responses)
        failures: list[Exception] = []
        for response in responses:
            try:
                if _response_socket(response) is not None:
                    _stop_response(response)
                response.close()
            except Exception as exc:  # noqa: BLE001 - close every active response before reporting
                failures.append(exc)
        if failures:
            raise RuntimeError(
                f"failed to close {len(failures)} active response(s); first failure: {failures[0]}"
            ) from failures[0]

    def close(self) -> None:
        if self._siwc_websockets is not None:
            self._siwc_websockets.close()
        self.cancel_current_requests()

    def get_model_catalog(self) -> ModelCatalogSnapshot:
        token = self._token_for_request()
        version = self._resolve_client_version()
        key = (token.account_id, self.base_url, version)
        return self._model_catalog_cache.get(
            key,
            lambda: self._fetch_model_catalog(token, version),
            ttl_seconds=self.catalog_ttl,
            backend=self.backend,
        )

    def resolve_model(
        self,
        requested: str | None = None,
        *,
        anthropic_facade: bool = False,
        snapshot: ModelCatalogSnapshot | None = None,
    ) -> tuple[ModelCatalogSnapshot, ModelCapability]:
        if requested is not None and (
            not isinstance(requested, str) or not requested or requested != requested.strip()
        ):
            raise ChatGPTOAuthInvalidRequestError("model must be a non-empty string without surrounding whitespace")
        catalog = snapshot or self.get_model_catalog()
        capability = resolve_model(
            catalog,
            requested,
            self.model,
            anthropic_facade=anthropic_facade,
        )
        return catalog, capability

    def _fetch_model_catalog(self, initial_token: Any, version: str) -> CatalogLoadResult:
        token = initial_token
        initial_account_id = initial_token.account_id
        token_values: tuple[str | None, ...] = (None,)
        query = urllib.parse.urlencode({"client_version": version})
        url = f"{self.base_url}/models" + (f"?{query}" if self.backend == "codex" else "")
        for attempt in range(2):
            headers = self._headers(token, client_version=version)
            if self.backend == "codex":
                headers["Accept"] = "application/json"
            token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
            request = urllib.request.Request(url, headers=headers, method="GET")
            deadline = time.monotonic() + self.catalog_timeout
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("model catalog request exceeded its total deadline")
                with self._open_request(request, timeout=remaining) as response:
                    try:
                        document = strict_json_loads(_read_response_before_deadline(response, deadline))
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise ChatGPTOAuthCatalogUnavailableError(
                            f"model catalog returned invalid JSON: {exc}"
                        ) from exc
                    return CatalogLoadResult(
                        document=document,
                        etag=response.headers.get("ETag"),
                    )
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    token = self._refresh_after_unauthorized(token)
                    if token.account_id != initial_account_id:
                        raise ChatGPTOAuthRefreshError(
                            "authenticated account changed during model catalog refresh"
                        ) from exc
                    continue
                redacted = _http_error_body(exc, token_values, deadline=deadline)
                if exc.code == 401:
                    raise ChatGPTOAuthUpstreamError(
                        exc.code,
                        f"ChatGPT OAuth model catalog authentication failed after credential refresh: {redacted}",
                    ) from exc
                raise ChatGPTOAuthUpstreamError(
                    exc.code, f"ChatGPT OAuth model catalog request failed: HTTP {exc.code}: {redacted}"
                ) from exc
            except ChatGPTOAuthError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                raise ChatGPTOAuthCatalogUnavailableError(
                    f"ChatGPT OAuth model catalog request failed: {redact_text(str(exc), *token_values)}"
                ) from exc
        raise AssertionError("unreachable model catalog retry state")

    def preflight_chat(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> PreparedChatRequest:
        """Prepare and validate one request without opening an upstream stream."""
        return self._prepare_responses_request(
            messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            max_tokens=max_tokens,
            stop=stop,
            prompt_cache_key=prompt_cache_key,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            parallel_tool_calls=parallel_tool_calls,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
            _resolved_model=_resolved_model,
        )

    def chat(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        agent_thread_id: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _prepared_request: PreparedChatRequest | None = None,
    ) -> AssistantResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_items: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None
        saw_finish = False
        raw_events: list[dict[str, Any]] = []
        usage: Usage | None = None
        response_id: str | None = None
        tool_call_ids: set[str] = set()
        for event in self.chat_stream(
            messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            max_tokens=max_tokens,
            stop=stop,
            prompt_cache_key=prompt_cache_key,
            subagent=subagent,
            agent_thread_id=agent_thread_id,
            memgen_request=memgen_request,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            parallel_tool_calls=parallel_tool_calls,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
            _prepared_request=_prepared_request,
        ):
            raw_events.append(dict(event))
            if event.get("type") == "content":
                content_parts.append(_required_event_text(event, "content"))
            elif event.get("type") in {"reasoning_delta", "reasoning_raw_delta"}:
                reasoning_parts.append(_required_event_text(event, str(event["type"])))
            elif event.get("type") == "reasoning_item":
                raw_item = event.get("item")
                if not isinstance(raw_item, dict) or raw_item.get("type") != "reasoning":
                    raise ChatGPTOAuthProtocolError("reasoning_item event requires a reasoning item object")
                _validate_response_output_item(raw_item)
                item_entry = deepcopy(raw_item)
                event_model = event.get("model")
                if event_model is not None:
                    if not isinstance(event_model, str) or not event_model:
                        raise ChatGPTOAuthProtocolError("reasoning_item event model must be a non-empty string")
                    reasoning_items.append({"model": event_model, "item": item_entry})
                else:
                    reasoning_items.append({"item": item_entry})
            elif event.get("type") == "tool_call":
                event_id = event.get("id")
                event_name = event.get("name")
                event_arguments = event.get("arguments")
                if not isinstance(event_id, str):
                    raise ChatGPTOAuthProtocolError("tool_call event requires a string id")
                if not isinstance(event_name, str):
                    raise ChatGPTOAuthProtocolError("tool_call event requires a string name")
                if not isinstance(event_arguments, str):
                    raise ChatGPTOAuthProtocolError("tool_call event arguments must be a string")
                if event_id in tool_call_ids:
                    raise ChatGPTOAuthProtocolError(f"provider response contains duplicate call_id {event_id!r}")
                tool_call_ids.add(event_id)
                tool_calls.append(ToolCall(id=event_id, name=event_name, arguments=event_arguments))
            elif event.get("type") == "finish":
                saw_finish = True
                event_finish_reason = event.get("finish_reason")
                if event_finish_reason is not None and (
                    not isinstance(event_finish_reason, str) or not event_finish_reason
                ):
                    raise ChatGPTOAuthProtocolError("finish event finish_reason must be non-empty or null")
                finish_reason = event_finish_reason
                if isinstance(event.get("reasoning_content"), str):
                    reasoning_parts = [str(event["reasoning_content"])]
                usage = _usage_from_response(event.get("usage"))
                event_response_id = event.get("response_id")
                if not isinstance(event_response_id, str) or not event_response_id:
                    raise ChatGPTOAuthProtocolError("finish event requires a non-empty response_id")
                response_id = event_response_id
        if not saw_finish or response_id is None:
            raise ChatGPTOAuthProtocolError("provider stream ended without a complete finish event")
        return AssistantResponse(
            content="".join(content_parts),
            tool_calls=tuple(tool_calls),
            finish_reason=finish_reason,
            usage=usage,
            reasoning_content="".join(reasoning_parts) or None,
            response_id=response_id,
            raw={"events": _compact_raw_events(raw_events)},
            reasoning_items=tuple(reasoning_items),
        )

    def chat_stream(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        agent_thread_id: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _prepared_request: PreparedChatRequest | None = None,
    ) -> Iterator[dict[str, Any]]:
        if _prepared_request is None:
            prepared = self._prepare_responses_request(
                messages,
                model=model,
                tools=tools,
                tool_choice=tool_choice,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                reasoning_mode=reasoning_mode,
                reasoning_context=reasoning_context,
                reasoning_summary=reasoning_summary,
                allow_disabled_fallback=allow_disabled_fallback,
                stop=stop,
                prompt_cache_key=prompt_cache_key,
                max_tokens=max_tokens,
                previous_response_id=previous_response_id,
                service_tier=service_tier,
                text=text,
                client_metadata=client_metadata,
                codex_metadata=codex_metadata,
                responses_lite=responses_lite,
                parallel_tool_calls=parallel_tool_calls,
                safety_identifier=safety_identifier,
                prompt_cache_options=prompt_cache_options,
                verbosity=verbosity,
            )
        else:
            prepared = _prepared_request
        payload = deepcopy(prepared.payload)
        replay_input = list(prepared.replay_input)
        extra_headers = _responses_transport_headers(
            payload,
            catalog_key=prepared.snapshot.key,
        )
        extra_headers.cancel = prepared.cancel
        if subagent is not None:
            extra_headers["x-openai-subagent"] = _validate_header_token(subagent, "subagent")
        if agent_thread_id is not None and self.backend == "codex" and self.subagent_identity == "thread":
            # Like Codex spawned threads: session-id and prompt_cache_key stay shared, the thread is own.
            thread = _validate_header_token(agent_thread_id, "agent_thread_id")
            extra_headers["thread-id"] = extra_headers["x-client-request-id"] = thread
        if memgen_request is not None:
            extra_headers["x-openai-memgen-request"] = "true" if memgen_request else "false"
        stream = self._post_sse(
            "/responses",
            payload,
            extra_headers=extra_headers,
        )
        if self.backend == "siwc":
            stream = _siwc_response_events(stream)
        final_output: list[dict[str, Any]] = []
        reasoning_summary_parts: list[str] = []
        reasoning_raw_parts: list[str] = []
        current_item_summary_parts: list[str] = []
        current_item_raw_parts: list[str] = []
        active_reasoning_item_id: str | None = None
        saw_current_item_summary_delta = False
        saw_current_item_raw_delta = False
        streamed_text_parts: list[str] = []
        yielded_web_search_ids: set[str] = set()
        yielded_tool_call_ids: set[str] = set()
        saw_text_delta = False
        saw_reasoning_summary_delta = False
        saw_reasoning_raw_delta = False
        saw_function_tool_call = False
        for event in stream:
            _validate_response_event(event)
            typ = event.get("type")
            if typ == "response.output_item.added":
                item = event.get("item")
                if isinstance(item, dict) and item.get("type") == "reasoning":
                    if (
                        saw_current_item_summary_delta
                        or saw_current_item_raw_delta
                        or active_reasoning_item_id is not None
                    ):
                        raise ChatGPTOAuthProtocolError(
                            "response.output_item.added reasoning item started before prior reasoning item completed"
                        )
                    added_id = item.get("id")
                    if added_id == "":
                        raise ChatGPTOAuthProtocolError("reasoning id must be a non-empty string or null")
                    if isinstance(added_id, str) and added_id:
                        active_reasoning_item_id = added_id
            elif typ == "response.output_text.delta":
                delta = event.get("delta")
                if not isinstance(delta, str):
                    raise ChatGPTOAuthProtocolError("response.output_text.delta requires a string delta")
                if delta:
                    saw_text_delta = True
                    streamed_text_parts.append(delta)
                    yield {"type": "content", "text": delta}
            elif typ == "response.output_item.done":
                item = event.get("item")
                if not isinstance(item, dict):
                    raise ChatGPTOAuthProtocolError("response.output_item.done must contain an object item")
                if item.get("type") == "image_generation_call":
                    raise ChatGPTOAuthProtocolError("image_generation_call cannot be represented by normal chat")
                final_output.append(item)
                if item.get("type") == "reasoning":
                    raw_item_id = item.get("id")
                    if raw_item_id == "":
                        raise ChatGPTOAuthProtocolError("reasoning id must be a non-empty string or null")
                    item_id = raw_item_id if isinstance(raw_item_id, str) and raw_item_id else None
                    if active_reasoning_item_id is not None and item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "response.output_item.done reasoning id does not match streamed reasoning deltas"
                        )
                    item_summary, item_raw = reasoning_parts_from_response_items([item])
                    if saw_current_item_summary_delta:
                        if "".join(current_item_summary_parts) != item_summary:
                            raise ChatGPTOAuthProtocolError(
                                "response.completed reasoning summary does not match streamed reasoning summary"
                            )
                    elif item_summary:
                        saw_reasoning_summary_delta = True
                        reasoning_summary_parts.append(item_summary)
                        fallback_summary_event: dict[str, Any] = {
                            "type": "reasoning_delta",
                            "text": item_summary,
                        }
                        if item_id is not None:
                            fallback_summary_event["item_id"] = item_id
                        yield fallback_summary_event
                    if saw_current_item_raw_delta:
                        if "".join(current_item_raw_parts) != item_raw:
                            raise ChatGPTOAuthProtocolError(
                                "response.completed reasoning content does not match streamed reasoning content"
                            )
                    elif item_raw:
                        saw_reasoning_raw_delta = True
                        reasoning_raw_parts.append(item_raw)
                        fallback_raw_event: dict[str, Any] = {
                            "type": "reasoning_raw_delta",
                            "text": item_raw,
                        }
                        if item_id is not None:
                            fallback_raw_event["item_id"] = item_id
                        yield fallback_raw_event
                    yield {
                        "type": "reasoning_item",
                        "item": _normalize_completed_reasoning_item(item),
                        "model": prepared.capability.slug,
                    }
                    active_reasoning_item_id = None
                    current_item_summary_parts = []
                    current_item_raw_parts = []
                    saw_current_item_summary_delta = False
                    saw_current_item_raw_delta = False
                tool = _tool_call_for_prepared_request(item, prepared, backend=self.backend)
                if tool is not None and self.backend != "siwc":
                    if tool.id in yielded_tool_call_ids:
                        raise ChatGPTOAuthProtocolError(
                            f"provider response contains duplicate call_id {tool.id!r}"
                        )
                    saw_function_tool_call = True
                    yielded_tool_call_ids.add(tool.id)
                    yield {"type": "tool_call", "id": tool.id, "name": tool.name, "arguments": tool.arguments}
                web_search = _web_search_event_from_response_item(item)
                if web_search is not None:
                    yielded_web_search_ids.add(str(web_search["id"]))
                    yield web_search
            elif typ == "response.reasoning_summary_part.added":
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning summary part item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
                section_event: dict[str, Any] = {
                    "type": "reasoning_section_break",
                    "summary_index": event.get("summary_index"),
                }
                if active_reasoning_item_id is not None:
                    section_event["item_id"] = active_reasoning_item_id
                yield section_event
            elif typ == "response.reasoning_summary_text.delta":
                delta = event.get("delta")
                if not isinstance(delta, str):
                    raise ChatGPTOAuthProtocolError("response.reasoning_summary_text.delta requires a string delta")
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning summary delta item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
                saw_reasoning_summary_delta = True
                saw_current_item_summary_delta = True
                reasoning_summary_parts.append(delta)
                current_item_summary_parts.append(delta)
                if delta:
                    delta_event: dict[str, Any] = {
                        "type": "reasoning_delta",
                        "text": delta,
                        "summary_index": event.get("summary_index"),
                    }
                    if active_reasoning_item_id is not None:
                        delta_event["item_id"] = active_reasoning_item_id
                    yield delta_event
            elif typ == "response.reasoning_summary_text.done":
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning summary done item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
            elif typ == "response.reasoning_text.delta":
                delta = event.get("delta")
                if not isinstance(delta, str):
                    raise ChatGPTOAuthProtocolError("response.reasoning_text.delta requires a string delta")
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    if active_reasoning_item_id is not None and event_item_id != active_reasoning_item_id:
                        raise ChatGPTOAuthProtocolError(
                            "reasoning text delta item_id does not match active reasoning item"
                        )
                    active_reasoning_item_id = event_item_id
                saw_reasoning_raw_delta = True
                saw_current_item_raw_delta = True
                reasoning_raw_parts.append(delta)
                current_item_raw_parts.append(delta)
                if delta:
                    raw_delta_event: dict[str, Any] = {
                        "type": "reasoning_raw_delta",
                        "text": delta,
                        "content_index": event.get("content_index"),
                    }
                    if active_reasoning_item_id is not None:
                        raw_delta_event["item_id"] = active_reasoning_item_id
                    yield raw_delta_event
            elif typ == "response.failed":
                raise _upstream_event_error(event, "failed")
            elif typ == "response.incomplete":
                raise _upstream_event_error(event, "incomplete")
            elif typ == "response.completed":
                response = _validated_completed_response(event)
                usage = response.get("usage")
                _usage_from_response(usage)
                if self.backend == "siwc":
                    completed_output = response.get("output")
                    if not isinstance(completed_output, list):
                        raise ChatGPTOAuthProtocolError("response.completed: отсутствует массив output")
                    for item in completed_output:
                        if not isinstance(item, dict):
                            raise ChatGPTOAuthProtocolError("response.completed.output: ожидаются объекты")
                        _validate_response_output_item(item)
                    # Живой public Responses при stream:true отдаёт в completed пустой output:
                    # элементы уже пришли в output_item.done, сверять тогда нечего.
                    if completed_output:
                        if final_output and final_output != completed_output:
                            raise ChatGPTOAuthProtocolError("Завершённый output не совпадает с элементами потока")
                        final_output = deepcopy(completed_output)
                display_output = deepcopy(final_output)
                final_text = _text_from_response_items(display_output)
                if saw_text_delta and "".join(streamed_text_parts) != final_text:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed output text does not match streamed output text"
                    )
                if not saw_text_delta and final_text:
                    saw_text_delta = True
                    yield {"type": "content", "text": final_text}
                if saw_current_item_raw_delta and not saw_current_item_summary_delta:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning content does not match streamed reasoning content"
                    )
                if saw_current_item_summary_delta or active_reasoning_item_id is not None:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning summary does not match streamed reasoning summary"
                    )
                completed_summary, completed_raw = reasoning_parts_from_response_items(display_output)
                if saw_reasoning_summary_delta and "".join(reasoning_summary_parts) != completed_summary:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning summary does not match streamed reasoning summary"
                    )
                if saw_reasoning_raw_delta and "".join(reasoning_raw_parts) != completed_raw:
                    raise ChatGPTOAuthProtocolError(
                        "response.completed reasoning content does not match streamed reasoning content"
                    )
                for item in display_output:
                    tool = _tool_call_for_prepared_request(item, prepared, backend=self.backend)
                    if tool is not None and tool.id not in yielded_tool_call_ids:
                        yielded_tool_call_ids.add(tool.id)
                        saw_function_tool_call = True
                        yield {
                            "type": "tool_call",
                            "id": tool.id,
                            "name": tool.name,
                            "arguments": tool.arguments,
                        }
                    web_search = _web_search_event_from_response_item(item)
                    if web_search is not None and str(web_search["id"]) not in yielded_web_search_ids:
                        yielded_web_search_ids.add(str(web_search["id"]))
                        yield web_search
                self._response_chains.commit(
                    response["id"],
                    replay_input,
                    final_output,
                    account_id=prepared.snapshot.account_id,
                    comp_hash=prepared.capability.comp_hash,
                )
                end_turn = response.get("end_turn")
                finish_event: dict[str, Any] = {
                    "type": "finish",
                    "finish_reason": (
                        "tool_calls"
                        if saw_function_tool_call
                        else None
                        if end_turn is False
                        else "stop"
                    ),
                    "reasoning_content": (
                        "".join(reasoning_summary_parts) + "".join(reasoning_raw_parts)
                    ) or None,
                    "response_id": response["id"],
                }
                if usage is not None:
                    finish_event["usage"] = usage
                yield finish_event
                return
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")

    def generate_image(
        self,
        prompt: str,
        *,
        model: str | None = None,
        reference_images: Sequence[dict[str, Any]] = (),
        size: str | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> list[dict[str, Any]]:
        if self.backend == "siwc":
            raise ChatGPTOAuthInvalidRequestError("Генерация изображений не поддерживается SIWC preview")
        if not isinstance(prompt, str) or prompt.strip() == "":
            raise ChatGPTOAuthInvalidRequestError("image generation prompt is required")
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        content.extend(_validate_image_content_items(reference_images))
        if size is not None and size != "auto":
            raise ChatGPTOAuthInvalidRequestError("image size is not supported by the ChatGPT Codex OAuth transport")
        snapshot, capability = _resolved_model or self.resolve_model(model)
        if "image" not in capability.input_modalities:
            raise ChatGPTOAuthInvalidRequestError(
                "image generation is not supported by the requested model"
            )
        request_model = capability.slug
        payload = {
            "model": request_model,
            "instructions": (
                "Use the image_generation tool to create the requested image. "
                "Return the generated image through an image_generation_call result."
            ),
            "input": [{"type": "message", "role": "user", "content": content}],
            "tools": [{"type": "image_generation", "output_format": "png"}],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "stream": True,
            "store": False,
            "include": [],
        }
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
        )
        output_items = self._collect_response_output_items(payload, catalog_key=snapshot.key)
        generated = _image_generations_from_response_items(output_items)
        if not generated:
            raise ChatGPTOAuthProtocolError("image generation response returned no image_generation_call")
        return generated

    def inspect_images(
        self,
        prompt: str,
        *,
        model: str | None = None,
        images: Sequence[dict[str, Any]],
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> str:
        if self.backend == "siwc":
            if responses_lite is not None and resolve_responses_lite_mode(responses_lite) == "on":
                raise ChatGPTOAuthInvalidRequestError("Responses Lite не поддерживается публичным SIWC")
            responses_lite = False
        if not isinstance(prompt, str) or prompt.strip() == "":
            raise ChatGPTOAuthInvalidRequestError("image inspection prompt is required")
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        content.extend(_validate_image_content_items(images))
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        payload = {
            "model": request_model,
            "instructions": "Inspect the attached image(s) and answer the user's review prompt directly.",
            "input": [{"type": "message", "role": "user", "content": content}],
            "tools": [],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "stream": True,
            "store": False,
            "include": [],
        }
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
        )
        output_items = self._collect_response_output_items(payload, catalog_key=snapshot.key)
        text = _inspection_text_from_response_items(output_items)
        if text == "":
            raise ChatGPTOAuthProtocolError("image inspection response returned empty content")
        return text

    def _collect_response_output_items(
        self,
        payload: dict[str, Any],
        *,
        catalog_key: CatalogKey | None = None,
    ) -> list[dict[str, Any]]:
        output_items: list[dict[str, Any]] = []

        if self.backend == "siwc":
            _prepare_siwc_tools(payload)
        stream = self._post_sse(
            "/responses",
            payload,
            extra_headers=_responses_transport_headers(
                payload,
                catalog_key=catalog_key,
            ),
        )
        if self.backend == "siwc":
            stream = _siwc_response_events(stream)
        for event in stream:
            _validate_response_event(event)
            typ = event.get("type")
            if typ == "response.output_item.done":
                item = event.get("item")
                if not isinstance(item, dict):
                    raise ChatGPTOAuthProtocolError("response.output_item.done must contain an object item")
                output_items.append(item)
            elif typ == "response.failed":
                raise _upstream_event_error(event, "failed")
            elif typ == "response.incomplete":
                raise _upstream_event_error(event, "incomplete")
            elif typ == "response.completed":
                _validated_completed_response(event)
                return output_items
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")

    def compact_messages(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        reasoning_effort: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        responses_lite: bool | str | None = None,
        previous_response_id: str | None = None,
        prompt_cache_key: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> str:
        if self.backend == "siwc":
            raise ChatGPTOAuthInvalidRequestError("/responses/compact не подтверждён для SIWC OAuth и отключён")
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        base_instructions, input_items = _split_instructions_and_input(
            messages,
            backend_model=request_model,
        )
        if previous_response_id is not None:
            validated_previous_response_id = _validate_previous_response_id(previous_response_id)
            input_items = (
                self._response_chains.resolve(
                    validated_previous_response_id,
                    account_id=snapshot.account_id,
                    current_comp_hash=capability.comp_hash,
                )
                + input_items
            )
        tools_payload = [] if tools is None else [_tool_schema_to_response_dict(tool) for tool in tools]
        payload = {
            "model": request_model,
            "input": input_items,
            "tools": tools_payload,
            "parallel_tool_calls": False,
        }
        if base_instructions:
            payload["instructions"] = base_instructions
        if prompt_cache_key is not None:
            payload["prompt_cache_key"] = _validate_non_empty_string(
                prompt_cache_key,
                "prompt_cache_key",
            )
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            service_tier=service_tier,
            text=text,
            verbosity=verbosity,
            responses_lite=responses_lite,
            include_encrypted_content=False,
            prompt_cache_options=prompt_cache_options,
        )
        data = self._post_json(
            "/responses/compact",
            payload,
            extra_headers=_responses_transport_headers(
                payload,
                catalog_key=snapshot.key,
            ),
        )
        output = data.get("output")
        if not isinstance(output, list):
            raise ChatGPTOAuthProtocolError("remote compact response missing output array")
        compacted_history = _filter_compacted_history_items(output)
        # Preserve the installed replacement-history items for the ChatGPT OAuth provider. The marker
        # is deliberately not a fallback summary; it is expanded back into Response items later.
        return (
            REMOTE_COMPACTION_MARKER
            + "\n"
            + json.dumps(
                compacted_history,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )

    def create_responses_stream(
        self,
        *,
        model: str | None = None,
        input: object = None,
        instructions: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        include: Sequence[str] | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> Iterator[dict[str, Any]]:
        prepared = self._native_responses_payload(
            model=model,
            input=input,
            instructions=instructions,
            tools=tools,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel_tool_calls,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            prompt_cache_key=prompt_cache_key,
            subagent=subagent,
            memgen_request=memgen_request,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
            include=include,
            _resolved_model=_resolved_model,
        )
        yield from self._stream_responses_payload(prepared)

    def create_response(
        self,
        *,
        _prepared_request: PreparedChatRequest | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prepared = _prepared_request or self._native_responses_payload(**kwargs)
        completed_response: dict[str, Any] | None = None
        for event in self._stream_responses_payload(prepared):
            if event.get("type") == "response.completed" and isinstance(event.get("response"), dict):
                completed_response = dict(event["response"])
        if completed_response is None:
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")
        if not isinstance(completed_response.get("output_text"), str):
            completed_response["output_text"] = _text_from_response_items(
                completed_response["output"]
            )
        return completed_response

    def compact_responses(
        self,
        *,
        model: str | None = None,
        input: object = None,
        instructions: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        responses_lite: bool | str | None = None,
        previous_response_id: str | None = None,
        prompt_cache_key: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> dict[str, Any]:
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        input_items = normalize_native_responses_input(
            input,
            target_model=request_model,
            allow_empty=previous_response_id is not None,
        )
        if previous_response_id is not None:
            validated_previous_response_id = _validate_previous_response_id(previous_response_id)
            input_items = (
                self._response_chains.resolve(
                    validated_previous_response_id,
                    account_id=snapshot.account_id,
                    current_comp_hash=capability.comp_hash,
                )
                + input_items
            )
        tools_payload = normalize_native_responses_tools(tools)
        if parallel_tool_calls is not None and not isinstance(parallel_tool_calls, bool):
            raise ChatGPTOAuthInvalidRequestError("parallel_tool_calls must be a boolean")
        payload: dict[str, Any] = {
            "model": request_model,
            "input": input_items,
            "tools": tools_payload,
            "parallel_tool_calls": parallel_tool_calls is True,
        }
        if instructions is not None:
            if not isinstance(instructions, str):
                raise ChatGPTOAuthInvalidRequestError("instructions must be a string when provided")
            if instructions:
                payload["instructions"] = instructions
        if prompt_cache_key is not None:
            payload["prompt_cache_key"] = _validate_non_empty_string(
                prompt_cache_key,
                "prompt_cache_key",
            )
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            service_tier=service_tier,
            text=text,
            verbosity=verbosity,
            responses_lite=responses_lite,
            include_encrypted_content=False,
            prompt_cache_options=prompt_cache_options,
        )
        data = self._post_json(
            "/responses/compact",
            payload,
            extra_headers=_responses_transport_headers(
                payload,
                catalog_key=snapshot.key,
            ),
            catalog_key=snapshot.key,
        )
        output = data.get("output")
        if not isinstance(output, list):
            raise ChatGPTOAuthProtocolError("remote compact response missing output array")
        compacted_output: list[dict[str, Any]] = []
        for index, item in enumerate(output):
            if not isinstance(item, dict):
                raise ChatGPTOAuthProtocolError(f"remote compact output item {index} must be an object")
            _validate_compacted_history_item(item, index=index, source="output")
            compacted_output.append(item)
        return {
            "object": "response.compaction",
            **data,
            "output": compacted_output,
        }

    def _stream_responses_payload(
        self,
        prepared: PreparedChatRequest,
    ) -> Iterator[dict[str, Any]]:
        payload = prepared.payload
        replay_input = prepared.replay_input
        extra_headers = _responses_transport_headers(
            payload,
            catalog_key=prepared.snapshot.key,
            extra_headers=prepared.extra_headers,
        )
        extra_headers.cancel = prepared.cancel
        final_output: list[dict[str, Any]] = []
        for event in self._post_sse(
            "/responses",
            payload,
            extra_headers=extra_headers,
            catalog_key=prepared.snapshot.key,
        ):
            _validate_response_event(event)
            typ = event.get("type")
            if typ not in _RESPONSE_EVENT_TYPES:
                continue
            if typ == "response.output_item.done":
                item = event.get("item")
                if not isinstance(item, dict):
                    raise ChatGPTOAuthProtocolError("response.output_item.done must contain an object item")
                final_output.append(deepcopy(item))
            elif typ == "response.failed":
                raise _upstream_event_error(event, "failed")
            elif typ == "response.incomplete":
                raise _upstream_event_error(event, "incomplete")
            elif typ == "response.completed":
                response = _validated_completed_response(event)
                raw_output = response.get("output")
                completed_output = (
                    deepcopy(raw_output)
                    if isinstance(raw_output, list) and len(raw_output) > 0
                    else deepcopy(final_output)
                )
                chain_output = final_output if final_output else completed_output
                self._response_chains.commit(
                    response["id"],
                    replay_input,
                    chain_output,
                    account_id=prepared.snapshot.account_id,
                    comp_hash=prepared.capability.comp_hash,
                )
                completed_response = dict(response)
                if not isinstance(completed_response.get("object"), str):
                    completed_response["object"] = "response"
                if not isinstance(completed_response.get("status"), str):
                    completed_response["status"] = "completed"
                if not isinstance(completed_response.get("model"), str):
                    completed_response["model"] = prepared.capability.slug
                completed_response["output"] = completed_output
                yield {
                    **event,
                    "response": completed_response,
                }
                return
            yield event
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth response stream ended before response.completed")

    def _native_responses_payload(
        self,
        *,
        model: str | None = None,
        input: object = None,
        instructions: str | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        parallel_tool_calls: bool | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        prompt_cache_key: str | None = None,
        subagent: str | None = None,
        memgen_request: bool | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict[str, Any] | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        include: Sequence[str] | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> PreparedChatRequest:
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        input_items = normalize_native_responses_input(
            input,
            target_model=request_model,
            allow_empty=previous_response_id is not None,
        )
        if previous_response_id is not None:
            validated_previous_response_id = _validate_previous_response_id(previous_response_id)
            input_items = (
                self._response_chains.resolve(
                    validated_previous_response_id,
                    account_id=snapshot.account_id,
                    current_comp_hash=capability.comp_hash,
                )
                + input_items
            )
        tools_payload = normalize_native_responses_tools(tools)
        if parallel_tool_calls is not None and not isinstance(parallel_tool_calls, bool):
            raise ChatGPTOAuthInvalidRequestError("parallel_tool_calls must be a boolean")
        include_list: list[str] = []
        if include is not None:
            for item in include:
                if not isinstance(item, str) or not item.strip():
                    raise ChatGPTOAuthInvalidRequestError("include must contain only non-empty strings")
                if item not in include_list:
                    include_list.append(item)
        if (
            any(tool.get("type") == "web_search" for tool in tools_payload)
            and "web_search_call.action.sources" not in include_list
        ):
            include_list.append("web_search_call.action.sources")
        payload: dict[str, Any] = {
            "model": request_model,
            "input": input_items,
            "tools": tools_payload,
            "tool_choice": "auto" if tool_choice is None else tool_choice,
            "parallel_tool_calls": parallel_tool_calls is True,
            "stream": True,
            "store": False,
            "include": include_list,
        }
        if instructions is not None:
            if not isinstance(instructions, str):
                raise ChatGPTOAuthInvalidRequestError("instructions must be a string when provided")
            if instructions:
                payload["instructions"] = instructions
        if client_metadata is not None:
            if not isinstance(client_metadata, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in client_metadata.items()
            ):
                raise ChatGPTOAuthInvalidRequestError(
                    "client_metadata must be an object mapping strings to strings"
                )
            validated_metadata = dict(client_metadata)
            for key in (SESSION_ID_KEY, THREAD_ID_KEY):
                if key in validated_metadata and not validated_metadata[key].strip():
                    raise ChatGPTOAuthInvalidRequestError(
                        f"client_metadata.{key} must be a non-empty string when provided"
                    )
            metadata: dict[str, str] | None = validated_metadata
        else:
            metadata = None
        if resolve_codex_metadata_enabled(codex_metadata):
            try:
                metadata = build_codex_client_metadata(
                    auth_json_path=self.auth_json_path,
                    existing=metadata,
                )
            except ValueError as exc:
                raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
        effective_prompt_cache_key = prompt_cache_key
        if effective_prompt_cache_key is None and metadata is not None:
            session_id = metadata.get(SESSION_ID_KEY)
            if isinstance(session_id, str) and session_id.strip():
                effective_prompt_cache_key = session_id
        if effective_prompt_cache_key is not None:
            payload["prompt_cache_key"] = _validate_non_empty_string(
                effective_prompt_cache_key,
                "prompt_cache_key",
            )
        if metadata is not None:
            payload["client_metadata"] = metadata
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            text=text,
            verbosity=verbosity,
            service_tier=service_tier,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
        )
        extra_headers: dict[str, str] = {}
        if subagent is not None:
            if (
                not isinstance(subagent, str)
                or not subagent
                or not all("!" <= character <= "~" for character in subagent)
            ):
                raise ChatGPTOAuthInvalidRequestError(
                    "subagent must contain only visible ASCII characters without spaces"
                )
            extra_headers["x-openai-subagent"] = subagent
        if memgen_request is not None:
            if not isinstance(memgen_request, bool):
                raise ChatGPTOAuthInvalidRequestError("memgen_request must be a boolean when provided")
            extra_headers["x-openai-memgen-request"] = "true" if memgen_request else "false"
        return PreparedChatRequest(
            payload=payload,
            replay_input=tuple(deepcopy(input_items)),
            snapshot=snapshot,
            capability=capability,
            extra_headers=extra_headers,
        )

    def _responses_payload(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        max_tokens: int | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
    ) -> dict[str, Any]:
        return self._prepare_responses_request(
            messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            stop=stop,
            prompt_cache_key=prompt_cache_key,
            max_tokens=max_tokens,
            previous_response_id=previous_response_id,
            service_tier=service_tier,
            text=text,
            client_metadata=client_metadata,
            codex_metadata=codex_metadata,
            responses_lite=responses_lite,
            parallel_tool_calls=parallel_tool_calls,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
            verbosity=verbosity,
        ).payload

    def _prepare_responses_request(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        tools: Sequence[ToolSchema] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        reasoning_mode: str | None = None,
        reasoning_context: str | None = None,
        reasoning_summary: str | None = None,
        allow_disabled_fallback: bool = False,
        stop: Sequence[str] | None = None,
        prompt_cache_key: str | None = None,
        max_tokens: int | None = None,
        previous_response_id: str | None = None,
        service_tier: str | None = None,
        text: dict | None = None,
        client_metadata: dict[str, str] | None = None,
        codex_metadata: bool | None = None,
        responses_lite: bool | str | None = None,
        parallel_tool_calls: bool | None = None,
        safety_identifier: str | None = None,
        prompt_cache_options: dict[str, Any] | None = None,
        verbosity: str | None = None,
        _resolved_model: tuple[ModelCatalogSnapshot, ModelCapability] | None = None,
    ) -> PreparedChatRequest:
        if self.backend == "siwc":
            if codex_metadata is True:
                raise ChatGPTOAuthInvalidRequestError("Codex metadata не поддерживается публичным SIWC")
            if responses_lite is not None and resolve_responses_lite_mode(responses_lite) == "on":
                raise ChatGPTOAuthInvalidRequestError("Responses Lite не поддерживается публичным SIWC")
            responses_lite = False
            codex_metadata = False
            client_metadata = None
        if temperature is not None:
            raise ChatGPTOAuthInvalidRequestError("temperature is not supported by the ChatGPT Codex OAuth transport")
        if max_tokens is not None:
            raise ChatGPTOAuthInvalidRequestError("max_tokens is not supported by the ChatGPT Codex OAuth transport")
        _reject_unsupported_stop(stop)
        instructions, input_items = _split_instructions_and_input(messages, preserve_system_positions=True)
        snapshot, capability = _resolved_model or self.resolve_model(model)
        request_model = capability.slug
        if any(msg.reasoning_items for msg in messages):
            instructions, input_items = _split_instructions_and_input(
                messages,
                backend_model=request_model,
                preserve_system_positions=True,
            )
        if previous_response_id is not None:
            validated_previous_response_id = _validate_previous_response_id(previous_response_id)
            input_items = (
                self._response_chains.resolve(
                    validated_previous_response_id,
                    account_id=snapshot.account_id,
                    current_comp_hash=capability.comp_hash,
                )
                + input_items
            )
        tools_payload = [] if tools is None else [_tool_schema_to_response_dict(tool) for tool in tools]
        payload: dict[str, Any] = {
            "model": request_model,
            "input": input_items,
            "tools": tools_payload,
            "tool_choice": "auto" if tool_choice is None else tool_choice,
            "parallel_tool_calls": parallel_tool_calls is True,
            "stream": True,
            "store": False,
            "include": [],
        }
        if instructions:
            payload["instructions"] = instructions
        if any(tool.get("type") == "web_search" for tool in payload["tools"]):
            payload["include"] = ["web_search_call.action.sources"]
        metadata = dict(client_metadata) if client_metadata is not None else None
        if metadata is not None:
            for key in (SESSION_ID_KEY, THREAD_ID_KEY):
                if key in metadata and not metadata[key].strip():
                    raise ChatGPTOAuthInvalidRequestError(
                        f"client_metadata.{key} must be a non-empty string when provided"
                    )
        if resolve_codex_metadata_enabled(codex_metadata):
            try:
                metadata = build_codex_client_metadata(
                    auth_json_path=self.auth_json_path,
                    existing=metadata,
                )
            except ValueError as exc:
                raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
        effective_prompt_cache_key = prompt_cache_key
        if effective_prompt_cache_key is None and metadata is not None:
            session_id = metadata.get(SESSION_ID_KEY)
            if isinstance(session_id, str) and session_id.strip():
                effective_prompt_cache_key = session_id
        if effective_prompt_cache_key is not None:
            payload["prompt_cache_key"] = _validate_non_empty_string(
                effective_prompt_cache_key,
                "prompt_cache_key",
            )
        if metadata is not None:
            payload["client_metadata"] = metadata
        _finalize_responses_payload(
            payload,
            capability=capability,
            reasoning_effort=reasoning_effort,
            reasoning_mode=reasoning_mode,
            reasoning_context=reasoning_context,
            reasoning_summary=reasoning_summary,
            allow_disabled_fallback=allow_disabled_fallback,
            text=text,
            verbosity=verbosity,
            service_tier=service_tier,
            responses_lite=responses_lite,
            safety_identifier=safety_identifier,
            prompt_cache_options=prompt_cache_options,
        )
        tool_names = _prepare_siwc_tools(payload) if self.backend == "siwc" else {}
        if self.backend == "siwc":
            _validate_siwc_wire_payload(payload)
        return PreparedChatRequest(
            payload=payload,
            replay_input=tuple(deepcopy(payload["input"] if self.backend == "siwc" else input_items)),
            snapshot=snapshot,
            capability=capability,
            tool_names=tool_names,
        )

    def _headers(
        self,
        token: Any | None = None,
        *,
        client_version: str | None = None,
    ) -> dict[str, str]:
        token = token or self._token_for_request()
        self._require_token_profile(token)
        if self.backend == "siwc":
            return {"Authorization": f"Bearer {token.access_token}", "Content-Type": "application/json"}
        resolved_version = self._resolve_client_version() if client_version is None else client_version
        headers = {
            **codex_cli_headers_for_version(resolved_version),
            "Authorization": f"Bearer {token.access_token}",
            "ChatGPT-Account-Id": token.account_id,
            "Content-Type": "application/json",
        }
        if token.fedramp:
            headers["X-OpenAI-Fedramp"] = "true"
        return headers

    def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        catalog_key: CatalogKey | None = None,
    ) -> dict[str, Any]:
        if catalog_key is None:
            catalog_key = getattr(extra_headers, "catalog_key", None)
        raw = self._request_json(
            path,
            payload,
            extra_headers=extra_headers,
            catalog_key=catalog_key,
        )
        try:
            data = strict_json_loads(raw)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ChatGPTOAuthProtocolError(f"ChatGPT OAuth response returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ChatGPTOAuthProtocolError("ChatGPT OAuth response must be a JSON object")
        return data

    def _post_sse(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        catalog_key: CatalogKey | None = None,
    ) -> Iterator[dict[str, Any]]:
        if catalog_key is None:
            catalog_key = getattr(extra_headers, "catalog_key", None)
        yield from cache_diagnostics.observe_events(
            self._request_sse(path, payload, extra_headers=extra_headers, catalog_key=catalog_key),
            payload, backend=self.backend,
            transport="websocket" if self.backend == "siwc" and self.siwc_transport == "websocket" else "http",
        )

    def _request_sse(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        catalog_key: CatalogKey | None = None,
    ) -> Iterator[dict[str, Any]]:
        cancel = getattr(extra_headers, "cancel", None)
        if cancel is not None:
            cancel.check()
        if self.backend == "siwc" and self.siwc_transport == "websocket":
            if path != "/responses":
                raise ChatGPTOAuthInvalidRequestError("SIWC WebSocket supports only /responses")
            _validate_siwc_wire_payload(payload)
            from .siwc_transport import StaleSocketError

            for attempt in range(2):
                token = self._token_for_request()
                _require_catalog_account(token.account_id, catalog_key)
                ws_token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
                try:
                    for event in self._siwc_websockets.events(
                        payload, account_id=token.account_id, access_token=token.access_token, timeout=self.timeout,
                        cancel=cancel,
                    ):
                        if event.get("type") in {"error", "response.failed", "response.incomplete"}:
                            event = _redact_failure_event(event, ws_token_values)
                        yield event
                    return
                except StaleSocketError as exc:
                    # Nothing was yielded: one replay on a socket opened with the current token.
                    if attempt == 0:
                        continue
                    raise ChatGPTOAuthUpstreamError(502, "SIWC WebSocket rejected a refreshed channel") from exc
                except urllib.error.HTTPError as exc:
                    if exc.code == 401 and attempt == 0:
                        exc.close()
                        self._refresh_after_unauthorized(token)
                        continue
                    redacted = _http_error_body(exc, ws_token_values, deadline=time.monotonic() + self.timeout)
                    raise ChatGPTOAuthUpstreamError(
                        exc.code, f"SIWC WebSocket handshake failed: {redacted}", code=_upstream_error_code(redacted),
                    ) from exc
                except OSError as exc:
                    raise ChatGPTOAuthUpstreamError(
                        502, f"SIWC WebSocket transport failed: {redact_text(str(exc), *ws_token_values)}",
                    ) from exc
            return
        token_values: tuple[str | None, ...] = (None,)
        resolved_client_version = (
            catalog_key[2] if catalog_key is not None else self._resolve_client_version()
        )
        for attempt in range(2):
            token = self._token_for_request()
            _require_catalog_account(token.account_id, catalog_key)
            headers = self._headers(token, client_version=resolved_client_version)
            lease = None
            token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
            error_deadline = time.monotonic() + self.timeout
            observed_hash = None
            wire_started = time.monotonic()
            close_started = None
            wire_counts = {"upstream_bytes": 0, "upstream_lines": 0, "keepalive_lines": 0}
            eof_kind = "transport_error"
            reader = None
            try:
                if self.backend == "codex":
                    headers["Accept"] = "text/event-stream"
                    headers.update(codex_session_headers(payload))
                    if extra_headers:
                        headers.update(extra_headers)
                    if self._legacy_routing is not None:
                        # Login ownership changes invalidate state; ordinary refresh does not.
                        user = getattr(token, "user_id", None)
                        generation = getattr(token, "login_generation", None)
                        owner = json.dumps([user, generation, token.access_token if not (user or generation) else None])
                        lease = self._legacy_routing_call("reserve", self._legacy_routing.reserve,
                                                          payload, token.account_id, owner)
                        if self.legacy_routing == "native":
                            model = _validate_header_token(payload.get("model", ""), "model")
                            tier = payload.get("service_tier")
                            headers["x-codex-routing-hint"] = (
                                f"model={model};tier={_validate_header_token(tier, 'tier')}"
                                if tier is not None else f"model={model}")
                        if lease is not None and self.legacy_routing in {"native", "turn-state"}:
                            headers.update(lease.headers(threads=self.legacy_routing == "native"))
                else:
                    _validate_siwc_wire_payload(payload)
                req = urllib.request.Request(
                    self.base_url + path,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                observed_hash = cache_diagnostics.http_request(
                    payload, dict(req.header_items()), cast(bytes, req.data), attempt,
                    lease_decision=lease.decision if lease is not None else None,
                    new_turn=lease.new_turn if lease is not None else None,
                    routing_mode=self.legacy_routing if self.backend == "codex" else None,
                    would_echo=lease.turn_state is not None if lease is not None else None,
                    history_id=lease.entry.thread_id if lease is not None else None,
                    active_histories=lease.active_histories if lease is not None else None,
                    mixed_user_tool=lease.mixed_user_tool if lease is not None else None,
                    new_turn_v2=lease.new_turn_v2 if lease is not None else None,
                    rule_disagreement=lease.new_turn != lease.new_turn_v2 if lease is not None else None,
                    would_echo_token=lease.turn_state if lease is not None else None,
                    token_origin=lease.token_origin if lease is not None else None,
                    token_age_ms=(round(1000 * (time.monotonic() - lease.token_issued_at))
                                  if lease is not None and lease.token_issued_at is not None else None),
                    replay_mismatch_kind=lease.replay_mismatch_kind if lease is not None else None,
                )
                with self._open_request(req, timeout=self.timeout, cancel=cancel,
                                        skip_unauthorized_body=attempt == 0) as response:
                    cache_diagnostics.http_response(payload, getattr(response, "status", None),
                                                    getattr(response, "headers", None), attempt)
                    if lease is not None:
                        self._legacy_routing_call("response_headers", lease.response_headers, response.headers)
                    if catalog_key is not None:
                        self._model_catalog_cache.invalidate_on_etag_mismatch(
                            catalog_key,
                            response.headers.get("X-Models-Etag"),
                        )
                    with self._active_response_lock:
                        self._active_responses.add(response)
                    block: list[str] = []
                    reader = (_LegacySSEReader(response, self.timeout, started=wire_started)
                              if self.backend == "codex" else response)
                    try:
                        while True:
                            raw_line = reader.readline()
                            if cancel is not None:
                                cancel.check()
                            wire_counts["upstream_bytes"] += len(raw_line)
                            wire_counts["upstream_lines"] += bool(raw_line)
                            wire_counts["keepalive_lines"] += raw_line.startswith(b":")
                            if raw_line == b"":
                                if eof_kind != "completed":
                                    eof_kind = "clean_eof"
                                if block:
                                    event = _decode_sse_block(block, reject_error_lines=self.backend == "siwc")
                                    if event is not None:
                                        if lease is not None:
                                            self._legacy_routing_call("observe", lease.observe, event,
                                                                     echoed="x-codex-turn-state" in headers)
                                        if event.get("type") == "response.completed":
                                            eof_kind = "completed"
                                        if event.get("type") in {
                                            "error",
                                            "response.failed",
                                            "response.incomplete",
                                        }:
                                            event = _redact_failure_event(event, token_values)
                                        yield event
                                return
                            try:
                                line = raw_line.decode("utf-8").rstrip("\r\n")
                            except UnicodeDecodeError as exc:
                                raise ChatGPTOAuthProtocolError(
                                    "ChatGPT OAuth SSE response was not valid UTF-8"
                                ) from exc
                            if line == "":
                                event = _decode_sse_block(block, reject_error_lines=self.backend == "siwc")
                                block = []
                                if event is not None:
                                    if lease is not None:
                                        self._legacy_routing_call("observe", lease.observe, event,
                                                                     echoed="x-codex-turn-state" in headers)
                                    if self.backend == "codex":
                                        reader.event_received()
                                    if event.get("type") == "response.completed":
                                        eof_kind = "completed"
                                    if event.get("type") in {
                                        "error",
                                        "response.failed",
                                        "response.incomplete",
                                    }:
                                        event = _redact_failure_event(event, token_values)
                                    yield event
                                continue
                            block.append(line)
                    finally:
                        if self.backend == "codex":
                            reader.close()
                        close_started = time.monotonic()
                        with self._active_response_lock:
                            self._active_responses.discard(response)
            except urllib.error.HTTPError as exc:
                eof_kind = "http_error"
                cache_diagnostics.http_response(payload, exc.code, exc.headers, attempt)
                if (lease is not None and "x-codex-turn-state" in headers
                        and 400 <= exc.code < 500 and exc.code not in {401, 429}):
                    lease.reject_turn_state()
                    diagnostic_emit("turn_state_rejected", status=exc.code, rejection_source="http_status")
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    self._refresh_after_unauthorized(token)
                    continue
                redacted = _http_error_body(exc, token_values, deadline=error_deadline)
                raise ChatGPTOAuthUpstreamError(
                    exc.code,
                    f"ChatGPT OAuth request failed: HTTP {exc.code}: {redacted}",
                    code=_upstream_error_code(redacted),
                ) from exc
            except GeneratorExit:
                if eof_kind != "completed":
                    eof_kind = "consumer_closed"
                raise
            except ChatGPTOAuthError:
                eof_kind = "protocol_error"
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                eof_kind = "cancelled" if cancel is not None and cancel.cancelled else _transport_eof_kind(exc)
                raise ChatGPTOAuthUpstreamError(
                    502,
                    f"ChatGPT OAuth transport failed: {redact_text(str(exc), *token_values)}",
                ) from exc
            finally:
                if lease is not None:
                    self._legacy_routing_call("release", self._legacy_routing.release, lease)
                if cache_diagnostics.diagnostics.enabled():
                    diagnostic_emit(
                        "cache_http_closed", payload_hash=observed_hash, network_attempt=attempt,
                        eof_kind=eof_kind, **wire_counts,
                        **(reader.timings() if isinstance(reader, _LegacySSEReader) else {}),
                        elapsed_ms=round(1000 * (time.monotonic() - wire_started)),
                        close_ms=(round(1000 * (time.monotonic() - close_started))
                                  if close_started is not None else None),
                    )
            return

    def _request_json(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        catalog_key: CatalogKey | None = None,
    ) -> bytes:
        if self.backend == "siwc":
            raise ChatGPTOAuthInvalidRequestError("Нестримовый upstream и /responses/compact не поддерживаются SIWC")
        token_values: tuple[str | None, ...] = (None,)
        resolved_client_version = (
            catalog_key[2] if catalog_key is not None else self._resolve_client_version()
        )
        for attempt in range(2):
            token = self._token_for_request()
            _require_catalog_account(token.account_id, catalog_key)
            headers = self._headers(token, client_version=resolved_client_version)
            headers.update(codex_session_headers(payload))
            if extra_headers:
                headers.update(extra_headers)
            token_values = (token.access_token, token.refresh_token, token.id_token, token.account_id)
            req = urllib.request.Request(
                self.base_url + path,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            deadline = time.monotonic() + self.timeout
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("ChatGPT OAuth request exceeded its total deadline")
                with _urlopen_no_redirect(req, timeout=remaining) as response:
                    if catalog_key is not None:
                        self._model_catalog_cache.invalidate_on_etag_mismatch(
                            catalog_key,
                            response.headers.get("X-Models-Etag"),
                        )
                    return _read_response_before_deadline(response, deadline)
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    exc.close()
                    self._refresh_after_unauthorized(token)
                    continue
                redacted = _http_error_body(exc, token_values, deadline=deadline)
                raise ChatGPTOAuthUpstreamError(
                    exc.code,
                    f"ChatGPT OAuth request failed: HTTP {exc.code}: {redacted}",
                    code=_upstream_error_code(redacted),
                ) from exc
            except ChatGPTOAuthError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                raise ChatGPTOAuthUpstreamError(
                    502,
                    f"ChatGPT OAuth transport failed: {redact_text(str(exc), *token_values)}",
                ) from exc
        raise AssertionError("unreachable ChatGPT OAuth request retry state")


def _siwc_wire_name(name: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
        return name
    return "fn_" + hashlib.sha256(name.encode("utf-8")).hexdigest()


def _prepare_siwc_tools(payload: dict[str, Any]) -> dict[str, str]:
    names: dict[str, str] = {}

    def wire_name(original: Any) -> str:
        if not isinstance(original, str) or not original:
            raise ChatGPTOAuthInvalidRequestError("Имя функции должно быть непустой строкой")
        wire = _siwc_wire_name(original)
        if wire in names and names[wire] != original:
            raise ChatGPTOAuthInvalidRequestError("Обнаружено совпадение публичных имён функций")
        names[wire] = original
        return wire

    functions: list[dict[str, Any]] = []
    hosted: list[dict[str, Any]] = []
    for tool in payload.get("tools", []):
        if tool.get("type") == "function":
            functions.append({**tool, "name": wire_name(tool.get("name"))})
        elif tool.get("type") == "web_search":
            hosted.append(tool)
        else:
            raise ChatGPTOAuthInvalidRequestError("Тип инструмента не поддерживается SIWC preview")
    choice = payload.get("tool_choice", "auto")
    if isinstance(choice, dict):
        if choice.get("type") != "function" or set(choice) != {"type", "name"}:
            raise ChatGPTOAuthInvalidRequestError("Выбор инструмента не поддерживается SIWC preview")
        selected = wire_name(choice.get("name"))
        functions = [tool for tool in functions if tool["name"] == selected]
        if not functions:
            raise ChatGPTOAuthInvalidRequestError("Выбранная функция отсутствует в tools")
        # Единственная доступная функция и required сохраняют принудительный выбор.
        hosted = []
        payload["tool_choice"] = "required"
    elif choice not in {"auto", "none", "required"}:
        raise ChatGPTOAuthInvalidRequestError("Недопустимый выбор инструмента SIWC")
    payload["tools"] = hosted + ([{
        "type": "namespace", "name": SIWC_TOOL_NAMESPACE,
        "description": "Инструменты локального клиента.", "tools": functions,
    }] if functions else [])
    for item in payload["input"]:
        if item.get("type") == "function_call" and item.get("namespace") != SIWC_TOOL_NAMESPACE:
            item["name"] = wire_name(item.get("name"))
            item["namespace"] = SIWC_TOOL_NAMESPACE
    reasoning = payload.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("summary") == "none":
        reasoning.pop("summary")
        if not reasoning:
            payload.pop("reasoning")
    return names


def _validate_siwc_wire_payload(payload: dict[str, Any]) -> None:
    unknown = set(payload) - _SIWC_PAYLOAD_FIELDS
    if unknown:
        raise ChatGPTOAuthInvalidRequestError("Поля не поддерживаются SIWC: " + ", ".join(sorted(unknown)))
    if payload.get("stream") is not True or payload.get("store") is not False:
        raise ChatGPTOAuthInvalidRequestError("SIWC требует stream=true и store=false")
    if not isinstance(payload.get("input"), list):
        raise ChatGPTOAuthInvalidRequestError("SIWC требует полную историю в массиве input")
    for item in payload["input"]:
        if not isinstance(item, dict):
            raise ChatGPTOAuthInvalidRequestError("Элементы input должны быть объектами")
        if item.get("role") == "system":
            raise ChatGPTOAuthInvalidRequestError("Системные инструкции SIWC передаются в instructions или developer")
        if item.get("type") not in {"message", "reasoning", "function_call", "function_call_output", "web_search_call"}:
            raise ChatGPTOAuthInvalidRequestError("Тип элемента истории не поддерживается SIWC")
        if item.get("type") == "function_call" and item.get("namespace") != SIWC_TOOL_NAMESPACE:
            raise ChatGPTOAuthInvalidRequestError("Вызов функции SIWC требует namespace")
    for tool in payload.get("tools", []):
        if tool.get("type") == "namespace" and tool.get("name") == SIWC_TOOL_NAMESPACE:
            if not tool.get("tools") or any(child.get("type") != "function" for child in tool["tools"]):
                raise ChatGPTOAuthInvalidRequestError("Namespace SIWC должен содержать функции")
        elif tool.get("type") != "web_search":
            raise ChatGPTOAuthInvalidRequestError("Тип инструмента не поддерживается SIWC preview")


def _tool_call_for_prepared_request(
    item: dict[str, Any], prepared: PreparedChatRequest, *, backend: str,
) -> ToolCall | None:
    tool = _tool_call_from_response_item(item)
    if tool is None or backend != "siwc":
        return tool
    name = tool.name
    prefix = SIWC_TOOL_NAMESPACE + "."
    if name.startswith(prefix):
        name = name[len(prefix):]
    if item.get("namespace") not in {None, SIWC_TOOL_NAMESPACE}:
        raise ChatGPTOAuthProtocolError("Получен неизвестный namespace функции")
    original = prepared.tool_names.get(name)
    if original is None:
        raise ChatGPTOAuthProtocolError("Получен вызов неизвестной функции")
    if not tool.id or item.get("status") not in {None, "completed"}:
        raise ChatGPTOAuthProtocolError("Получен незавершённый вызов функции")
    try:
        arguments = strict_json_loads(tool.arguments)
    except ValueError as exc:
        raise ChatGPTOAuthProtocolError("Аргументы функции не содержат полного JSON") from exc
    if not isinstance(arguments, dict):
        raise ChatGPTOAuthProtocolError("Аргументы функции должны быть JSON-объектом")
    return replace(tool, name=original)


def _siwc_response_events(stream: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Успех подтверждается завершённым событием и отсутствием ошибок в хвосте."""
    completed: dict[str, Any] | None = None
    output: list[dict[str, Any]] = []
    try:
        for event in stream:
            _validate_response_event(event)
            typ = event.get("type")
            if typ in {"response.failed", "response.incomplete"}:
                raise _upstream_event_error(event, str(typ))
            if completed is not None:
                raise ChatGPTOAuthProtocolError("После response.completed получено лишнее событие")
            if typ == "response.completed":
                response = _validated_completed_response(event)
                if response.get("status") not in {None, "completed"}:
                    raise ChatGPTOAuthProtocolError("Статус ответа не подтверждает успешное завершение")
                completed = event
            else:
                if typ == "response.output_item.done":
                    output.append(event["item"])
                yield event
        if completed is None:
            raise ChatGPTOAuthProtocolError("Поток SIWC оборван до response.completed")
        final_output = completed["response"].get("output")
        if not isinstance(final_output, list):
            raise ChatGPTOAuthProtocolError("response.completed: отсутствует массив output")
        call_ids: set[str] = set()
        # В SIWC completed.output часто пуст: проверяются уже полученные элементы.
        for item in final_output or output:
            if not isinstance(item, dict):
                raise ChatGPTOAuthProtocolError("Элемент output должен быть объектом")
            _validate_response_output_item(item)
            if item.get("status") not in {None, "completed"}:
                raise ChatGPTOAuthProtocolError("Завершённый ответ содержит незавершённый элемент")
            if item.get("type") == "function_call":
                call_id = item.get("call_id")
                if not isinstance(call_id, str) or not call_id or call_id in call_ids:
                    raise ChatGPTOAuthProtocolError("Некорректный или повторный call_id функции")
                call_ids.add(call_id)
            if not output:
                yield {"type": "response.output_item.done", "item": item}
        yield completed
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()


def _validate_non_empty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChatGPTOAuthInvalidRequestError(f"{field} must be a non-empty string")
    return value


def _required_event_text(event: dict[str, Any], event_type: str) -> str:
    value = event.get("text")
    if not isinstance(value, str):
        raise ChatGPTOAuthProtocolError(f"{event_type} event requires string text")
    return value


def _require_catalog_account(
    account_id: str,
    catalog_key: CatalogKey | None,
) -> None:
    if catalog_key is not None and account_id != catalog_key[0]:
        raise ChatGPTOAuthRefreshError("ChatGPT OAuth account changed after model catalog preflight")


def _validate_previous_response_id(value: object) -> str:
    response_id = _validate_non_empty_string(value, "previous_response_id")
    if response_id.strip() == "":
        raise ChatGPTOAuthInvalidRequestError("previous_response_id must be a non-empty string")
    return response_id


def _reject_safety_identifier(_value: object) -> None:
    raise ChatGPTOAuthInvalidRequestError("safety_identifier is not supported by the ChatGPT Codex OAuth transport")


def _reject_prompt_cache_options(_value: object) -> None:
    raise ChatGPTOAuthInvalidRequestError("prompt_cache_options is not supported by the ChatGPT Codex OAuth transport")


def _merge_text_and_verbosity(
    text: dict[str, Any] | None,
    verbosity: str | None,
) -> dict[str, Any] | None:
    if text is not None and not isinstance(text, dict):
        raise ChatGPTOAuthInvalidRequestError("text must be an object")
    merged = dict(text) if text is not None else None
    if merged is not None:
        unknown = sorted(set(merged) - {"format", "verbosity"})
        if unknown:
            raise ChatGPTOAuthInvalidRequestError("text contains unsupported fields: " + ", ".join(unknown))
        if "format" in merged:
            _validate_text_format(merged["format"])
    nested_verbosity = None
    if merged is not None and "verbosity" in merged:
        nested_verbosity = merged["verbosity"]
        if nested_verbosity is None:
            merged.pop("verbosity")
        elif not isinstance(nested_verbosity, str) or nested_verbosity not in KNOWN_VERBOSITY_VALUES:
            raise ChatGPTOAuthInvalidRequestError("text.verbosity must be one of: low, medium, high")
    if verbosity is None:
        return merged
    if not isinstance(verbosity, str) or verbosity not in KNOWN_VERBOSITY_VALUES:
        raise ChatGPTOAuthInvalidRequestError("verbosity must be one of: low, medium, high")
    if nested_verbosity is not None and nested_verbosity != verbosity:
        raise ChatGPTOAuthInvalidRequestError("verbosity conflicts with text.verbosity")
    if merged is None:
        merged = {}
    merged["verbosity"] = verbosity
    return merged


def _validate_text_format(value: object) -> None:
    if not isinstance(value, dict):
        raise ChatGPTOAuthInvalidRequestError("text.format must be an object")
    typ = value.get("type")
    if typ in {"text", "json_object"}:
        unknown = sorted(set(value) - {"type"})
    elif typ == "json_schema":
        unknown = sorted(set(value) - {"type", "name", "description", "schema", "strict"})
        if not isinstance(value.get("schema"), dict):
            raise ChatGPTOAuthInvalidRequestError("text.format.schema must be an object")
        name = value.get("name")
        if name is not None and (not isinstance(name, str) or not name):
            raise ChatGPTOAuthInvalidRequestError("text.format.name must be a non-empty string when provided")
        description = value.get("description")
        if description is not None and not isinstance(description, str):
            raise ChatGPTOAuthInvalidRequestError("text.format.description must be a string when provided")
        strict = value.get("strict")
        if strict is not None and not isinstance(strict, bool):
            raise ChatGPTOAuthInvalidRequestError("text.format.strict must be a boolean when provided")
    else:
        raise ChatGPTOAuthInvalidRequestError("text.format.type must be one of: text, json_object, json_schema")
    if unknown:
        raise ChatGPTOAuthInvalidRequestError("text.format contains unsupported fields: " + ", ".join(unknown))


def _reject_prompt_cache_breakpoint(_value: object) -> None:
    raise ChatGPTOAuthInvalidRequestError(
        "prompt_cache_breakpoint is not supported by the ChatGPT Codex OAuth transport"
    )


def _validate_image_content_items(images: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise ChatGPTOAuthInvalidRequestError(f"image reference {index} must be an object")
        image_url = image.get("image_url")
        if not isinstance(image_url, str) or image_url.strip() == "":
            raise ChatGPTOAuthInvalidRequestError(f"image reference {index} requires image_url")
        if not image_url.startswith("data:image/"):
            raise ChatGPTOAuthInvalidRequestError(f"image reference {index} must be a data:image URL")
        unknown = sorted(set(image) - {"image_url", "detail", "prompt_cache_breakpoint"})
        if unknown:
            raise ChatGPTOAuthInvalidRequestError(
                f"image reference {index} contains unsupported fields: " + ", ".join(unknown)
            )
        item: dict[str, Any] = {"type": "input_image", "image_url": image_url}
        if image.get("detail") is not None:
            detail = image["detail"]
            if not isinstance(detail, str) or detail not in KNOWN_IMAGE_DETAILS:
                raise ChatGPTOAuthInvalidRequestError("image detail must be one of: auto, low, high, original")
            item["detail"] = detail
        if image.get("prompt_cache_breakpoint") is not None:
            _reject_prompt_cache_breakpoint(image["prompt_cache_breakpoint"])
        items.append(item)
    return items


def _image_generation_from_item(item: dict[str, Any]) -> dict[str, Any] | None:
    if item.get("type") != "image_generation_call":
        return None
    result = item.get("result")
    if not isinstance(result, str):
        raise ChatGPTOAuthProtocolError("image_generation_call requires a string result")
    item_id = item.get("id")
    if item_id is not None and not isinstance(item_id, str):
        raise ChatGPTOAuthProtocolError("image_generation_call id must be a string or null")
    status = item.get("status")
    if not isinstance(status, str):
        raise ChatGPTOAuthProtocolError("image_generation_call requires a string status")
    revised_prompt = item.get("revised_prompt")
    if revised_prompt is not None and not isinstance(revised_prompt, str):
        raise ChatGPTOAuthProtocolError("image_generation_call revised_prompt must be a string or null")
    image = {
        "status": status,
        "result": result,
    }
    if item_id is not None:
        image["id"] = item_id
    if revised_prompt is not None:
        image["revised_prompt"] = revised_prompt
    return image


def _image_generations_from_response_items(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    generated: list[dict[str, Any]] = []
    for item in items:
        item_type = item.get("type")
        if item_type == "reasoning":
            _validate_response_output_item(item)
            continue
        if item_type == "message" and item.get("role") == "assistant":
            parts = item.get("content")
            if isinstance(parts, list) and all(
                isinstance(part, dict) and part.get("type") == "output_text" and part.get("text") == ""
                for part in parts
            ):
                # Empty assistant placeholders are harmless; other messages may contain refusals.
                continue
        if item_type != "image_generation_call":
            raise ChatGPTOAuthProtocolError("image generation response contains an unsupported output item")
        image = _image_generation_from_item(item)
        if image is not None:  # pragma: no branch - item type checked above
            generated.append(image)
    return generated


def _inspection_text_from_response_items(items: Sequence[dict[str, Any]]) -> str:
    for item in items:
        if item.get("type") not in {"reasoning", "message"}:
            raise ChatGPTOAuthProtocolError("image inspection response contains an unsupported output item")
        _validate_response_output_item(item)
    return _text_from_response_items(items).strip()


def _decode_sse_block(lines: list[str], *, reject_error_lines: bool = False) -> dict[str, Any] | None:
    if reject_error_lines and any(line.startswith("error:") for line in lines):
        raise ChatGPTOAuthUpstreamError(502, "Получена строка ошибки в потоке SIWC")
    data_lines = [line[5:].strip() for line in lines if line.startswith("data:")]
    if not data_lines:
        return None
    joined = "\n".join(data_lines)
    if joined == "[DONE]":
        return None
    try:
        event = strict_json_loads(joined)
    except ValueError as exc:
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event must contain valid JSON") from exc
    if not isinstance(event, dict):
        raise ChatGPTOAuthProtocolError("SSE event JSON must be an object")
    return event


def _validate_response_event(event: object) -> dict[str, Any]:
    if not isinstance(event, dict):
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event must be a JSON object")
    event_type = event.get("type")
    if not isinstance(event_type, str):
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event requires a string type")
    if event_type == "error":
        raise _upstream_event_error(event, "error")
    if event_type in _UNSUPPORTED_RESPONSE_EVENT_TYPES:
        raise ChatGPTOAuthProtocolError("ChatGPT OAuth SSE event has an unsupported semantic type")
    if event_type not in _RESPONSE_EVENT_TYPES:
        return event
    if event_type == "response.created":
        if not isinstance(event.get("response"), dict):
            raise ChatGPTOAuthProtocolError("response.created must contain an object response")
    elif event_type == "response.output_item.added":
        item = event.get("item")
        if not isinstance(item, dict):
            raise ChatGPTOAuthProtocolError("response.output_item.added must contain an object item")
        _validate_added_response_output_item(item)
    elif event_type == "response.output_item.done":
        item = event.get("item")
        if not isinstance(item, dict):
            raise ChatGPTOAuthProtocolError(f"{event_type} must contain an object item")
        _validate_response_output_item(item)
    elif event_type in {"response.content_part.added", "response.content_part.done"}:
        part = event.get("part")
        if not isinstance(part, dict):
            raise ChatGPTOAuthProtocolError(f"{event_type} must contain an object part")
        part_type = part.get("type")
        if part_type != "output_text":
            raise ChatGPTOAuthProtocolError(f"{event_type} has an unsupported semantic part type")
        if not isinstance(part.get("text"), str):
            raise ChatGPTOAuthProtocolError(f"{event_type} output_text part requires a text string")
        if "annotations" in part and not isinstance(part["annotations"], list):
            raise ChatGPTOAuthProtocolError(f"{event_type} output_text annotations must be an array")
        if "logprobs" in part and not isinstance(part["logprobs"], list):
            raise ChatGPTOAuthProtocolError(f"{event_type} output_text logprobs must be an array")
    elif event_type == "response.output_text.delta":
        delta = event.get("delta")
        if not isinstance(delta, str):
            raise ChatGPTOAuthProtocolError(f"{event_type} requires a delta string")
    elif event_type == "response.reasoning_summary_text.delta":
        delta = event.get("delta")
        summary_index = event.get("summary_index")
        item_id = event.get("item_id")
        if (
            not isinstance(delta, str)
            or not isinstance(summary_index, int)
            or isinstance(summary_index, bool)
            or (item_id is not None and not isinstance(item_id, str))
        ):
            raise ChatGPTOAuthProtocolError(
                "response.reasoning_summary_text.delta requires a string delta and integer summary_index"
            )
    elif event_type == "response.reasoning_summary_text.done":
        item_id = event.get("item_id")
        text = event.get("text")
        summary_index = event.get("summary_index")
        if (
            not isinstance(item_id, str)
            or not isinstance(text, str)
            or not isinstance(summary_index, int)
            or isinstance(summary_index, bool)
        ):
            raise ChatGPTOAuthProtocolError(
                "response.reasoning_summary_text.done requires string item_id/text and integer summary_index"
            )
    elif event_type == "response.reasoning_text.delta":
        delta = event.get("delta")
        content_index = event.get("content_index")
        item_id = event.get("item_id")
        if (
            not isinstance(delta, str)
            or not isinstance(content_index, int)
            or isinstance(content_index, bool)
            or (item_id is not None and not isinstance(item_id, str))
        ):
            raise ChatGPTOAuthProtocolError(
                "response.reasoning_text.delta requires a string delta and integer content_index"
            )
    elif event_type == "response.reasoning_summary_part.added":
        value = event.get("summary_index")
        item_id = event.get("item_id")
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or (item_id is not None and not isinstance(item_id, str))
        ):
            raise ChatGPTOAuthProtocolError("response.reasoning_summary_part.added requires integer summary_index")
    elif event_type == "response.completed":
        _validated_completed_response(event)
    return event


def _validate_added_response_output_item(item: dict[str, Any]) -> None:
    item_type = item.get("type")
    if not isinstance(item_type, str) or not item_type:
        raise ChatGPTOAuthProtocolError("response.output_item.added item requires a non-empty string type")
    if item_type == "custom_tool_call":
        raise ChatGPTOAuthProtocolError("custom_tool_call is not supported by the public tool contract")
    _validate_response_item_optional_fields(item, item_type)
    if item_type == "function_call":
        for field in ("name", "arguments", "call_id"):
            if not isinstance(item.get(field), str):
                raise ChatGPTOAuthProtocolError(f"response.output_item.added {item_type} requires string {field}")
        return
    if item_type == "message":
        if not isinstance(item.get("role"), str) or not isinstance(item.get("content"), list):
            raise ChatGPTOAuthProtocolError("response.output_item.added message requires string role and content array")
        for index, part in enumerate(item["content"]):
            if not isinstance(part, dict):
                raise ChatGPTOAuthProtocolError(
                    f"response.output_item.added message content[{index}] must be an object"
                )
            part_type = part.get("type")
            if not isinstance(part_type, str):
                raise ChatGPTOAuthProtocolError(f"response.output_item.added message content[{index}] is invalid")
            value_field = {
                "input_text": "text",
                "output_text": "text",
                "input_image": "image_url",
                "input_audio": "audio_url",
            }.get(part_type)
            if value_field is None or not isinstance(part.get(value_field), str):
                raise ChatGPTOAuthProtocolError(f"response.output_item.added message content[{index}] is invalid")
        return
    if item_type == "reasoning":
        reasoning_from_response_items([item])
        encrypted = item.get("encrypted_content")
        if encrypted is not None and not isinstance(encrypted, str):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.added reasoning encrypted_content must be a string or null"
            )
        return
    if item_type == "web_search_call":
        status = item.get("status")
        action = item.get("action")
        if status is not None and not isinstance(status, str):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.added web_search_call status must be a string or null"
            )
        if action is not None and not isinstance(action, dict):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.added web_search_call action must be an object or null"
            )
        return
    if item_type == "image_generation_call":
        if item.get("status") == "completed":
            _image_generation_from_item(item)
        else:
            if not isinstance(item.get("status"), str):
                raise ChatGPTOAuthProtocolError("image_generation_call requires a string status")
            if item.get("result") is not None and not isinstance(item["result"], str):
                raise ChatGPTOAuthProtocolError("image_generation_call result must be a string or null when added")
            if item.get("revised_prompt") is not None and not isinstance(item["revised_prompt"], str):
                raise ChatGPTOAuthProtocolError("image_generation_call revised_prompt must be a string when provided")
        return
    raise ChatGPTOAuthProtocolError("response.output_item.added item has an unsupported type")


def _validate_response_output_item(item: dict[str, Any]) -> None:
    item_type = item.get("type")
    if not isinstance(item_type, str) or not item_type:
        raise ChatGPTOAuthProtocolError("response output item requires a non-empty string type")
    if item_type == "custom_tool_call":
        raise ChatGPTOAuthProtocolError("custom_tool_call is not supported by the public tool contract")
    _validate_response_item_optional_fields(item, item_type)
    if item_type == "function_call":
        _tool_call_from_response_item(item)
        return
    if item_type == "image_generation_call":
        _image_generation_from_item(item)
        return
    if item_type == "web_search_call":
        _web_search_event_from_response_item(item)
        return
    if item_type == "reasoning":
        reasoning_from_response_items([item])
        encrypted = item.get("encrypted_content")
        if encrypted is not None and not isinstance(encrypted, str):
            raise ChatGPTOAuthProtocolError(
                "response.output_item.done reasoning encrypted_content must be a string or null"
            )
        return
    if item_type != "message":
        raise ChatGPTOAuthProtocolError("response output item has an unsupported type")
    if item.get("role") != "assistant":
        raise ChatGPTOAuthProtocolError("response message item role must be 'assistant'")
    content = item.get("content")
    if not isinstance(content, list):
        raise ChatGPTOAuthProtocolError("response message item requires a content array")
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            raise ChatGPTOAuthProtocolError(f"response message content[{index}] must be an object")
        part_type = part.get("type")
        if part_type != "output_text":
            raise ChatGPTOAuthProtocolError("response message content has an unsupported type")
        if not isinstance(part.get("text"), str):
            raise ChatGPTOAuthProtocolError(f"response message content[{index}] requires string text")


def _validate_response_item_optional_fields(item: dict[str, Any], item_type: str) -> None:
    item_id = item.get("id")
    if item_id is not None and not isinstance(item_id, str):
        raise ChatGPTOAuthProtocolError(f"{item_type} id must be a string or null")

    metadata = item.get("internal_chat_message_metadata_passthrough")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ChatGPTOAuthProtocolError(
                f"{item_type} internal_chat_message_metadata_passthrough must be an object or null"
            )
        turn_id = metadata.get("turn_id")
        if turn_id is not None and not isinstance(turn_id, str):
            raise ChatGPTOAuthProtocolError(
                f"{item_type} internal_chat_message_metadata_passthrough.turn_id must be a string or null"
            )
        create_time = metadata.get("create_time")
        if create_time is not None and (
            not isinstance(create_time, (int, float))
            or isinstance(create_time, bool)
            or not math.isfinite(create_time)
        ):
            raise ChatGPTOAuthProtocolError(
                f"{item_type} internal_chat_message_metadata_passthrough.create_time must be a JSON number or null"
            )

    def nullable_string(field: str) -> None:
        value = item.get(field)
        if value is not None and not isinstance(value, str):
            raise ChatGPTOAuthProtocolError(f"{item_type} {field} must be a string or null")

    if item_type == "message":
        phase = item.get("phase")
        if phase is not None and phase not in {"commentary", "final_answer"}:
            raise ChatGPTOAuthProtocolError(
                "message phase must be commentary, final_answer, or null"
            )
    elif item_type == "reasoning":
        nullable_string("encrypted_content")
    elif item_type == "function_call":
        nullable_string("namespace")
        encrypted_args = item.get("encrypted_function_args")
        if encrypted_args is not None and (
            not isinstance(encrypted_args, list)
            or any(not isinstance(value, str) for value in encrypted_args)
        ):
            raise ChatGPTOAuthProtocolError(
                "function_call encrypted_function_args must be a string array or null"
            )
    elif item_type == "web_search_call":
        nullable_string("status")
    elif item_type == "image_generation_call":
        nullable_string("revised_prompt")


def _validated_completed_response(event: dict[str, Any]) -> dict[str, Any]:
    response = event.get("response")
    if not isinstance(response, dict):
        raise ChatGPTOAuthProtocolError("response.completed must contain a response with a non-empty id")
    response_id = response.get("id")
    if not isinstance(response_id, str) or response_id == "":
        raise ChatGPTOAuthProtocolError("response.completed must contain a response with a non-empty id")
    if response.get("end_turn") is not None and not isinstance(response["end_turn"], bool):
        raise ChatGPTOAuthProtocolError("response.completed response.end_turn must be a boolean or null")
    _usage_from_response(response.get("usage"))
    return response


def _normalize_completed_reasoning_item(item: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {"type": "reasoning"}
    item_id = item.get("id")
    if isinstance(item_id, str) and item_id:
        normalized["id"] = item_id
    encrypted_content = item.get("encrypted_content")
    if isinstance(encrypted_content, str) and encrypted_content:
        normalized["encrypted_content"] = encrypted_content
    raw_summary = item.get("summary")
    summary_parts: list[dict[str, str]] = []
    if isinstance(raw_summary, list):
        for part in raw_summary:
            if isinstance(part, dict) and part.get("type") == "summary_text" and isinstance(part.get("text"), str):
                summary_parts.append({"type": "summary_text", "text": part["text"]})
    normalized["summary"] = summary_parts
    raw_content = item.get("content")
    if isinstance(raw_content, list) and raw_content:
        content_parts: list[dict[str, str]] = []
        for part in raw_content:
            if (
                isinstance(part, dict)
                and part.get("type") in {"text", "reasoning_text"}
                and isinstance(part.get("text"), str)
            ):
                content_parts.append({"type": str(part["type"]), "text": part["text"]})
        if content_parts:
            normalized["content"] = content_parts
    return normalized


def _reasoning_items_for_message(
    message: Message,
    *,
    backend_model: str | None = None,
) -> list[dict[str, Any]]:
    if not message.reasoning_items:
        return []
    out: list[dict[str, Any]] = []
    for entry in message.reasoning_items:
        try:
            extracted = extract_reasoning_item_for_model(entry, backend_model=backend_model)
        except ValueError as exc:
            raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
        if extracted is not None:
            out.append(extracted)
    return out


def _split_instructions_and_input(
    messages: Sequence[Message],
    *,
    backend_model: str | None = None,
    preserve_system_positions: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    instructions: list[str] = []
    input_messages: list[Message] = []
    for msg in messages:
        if msg.role is MessageRole.SYSTEM and not msg.content.startswith(REMOTE_COMPACTION_MARKER):
            if msg.content_parts is not None and any(
                part.get("prompt_cache_breakpoint") is not None for part in msg.content_parts
            ):
                _reject_prompt_cache_breakpoint(None)
            if preserve_system_positions and input_messages:
                # Hoisting late system notes changes the entire cached history prefix.
                input_messages.append(replace(msg, role=MessageRole.DEVELOPER))
            else:
                instructions.append(msg.content)
        else:
            input_messages.append(msg)
    return "\n\n".join(instructions), _messages_to_response_items(
        input_messages,
        backend_model=backend_model,
    )


def _messages_to_response_items(
    messages: Sequence[Message],
    *,
    backend_model: str | None = None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for message in messages:
        if message.role is MessageRole.SYSTEM and message.content.startswith(REMOTE_COMPACTION_MARKER):
            raw = message.content[len(REMOTE_COMPACTION_MARKER) :].strip()
            try:
                parsed = strict_json_loads(raw)
            except ValueError as exc:
                raise ChatGPTOAuthInvalidRequestError("remote compaction marker contains invalid JSON") from exc
            if not isinstance(parsed, list):
                raise ChatGPTOAuthInvalidRequestError("remote compaction marker must contain a response item array")
            items.extend(_filter_compacted_history_items(parsed, source="marker"))
            continue
        if message.role is MessageRole.TOOL:
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": (_message_item("user", message.content, content_parts=message.content_parts)["content"]
                               if message.content_parts is not None else message.content),
                }
            )
            continue
        if message.role is MessageRole.ASSISTANT:
            matched_reasoning_items = _reasoning_items_for_message(
                message,
                backend_model=backend_model,
            )
            items.extend(matched_reasoning_items)
            if message.tool_calls:
                if message.content or message.content_parts is not None:
                    items.append(
                        _message_item(
                            "assistant",
                            message.content,
                            content_parts=message.content_parts,
                        )
                    )
                for tool_call in message.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call.id,
                            "name": tool_call.name,
                            "arguments": tool_call.arguments,
                        }
                    )
                continue
            if message.content or message.content_parts is not None or message.images or not matched_reasoning_items:
                items.append(
                    _message_item(
                        "assistant",
                        message.content,
                        message.images,
                        message.content_parts,
                    )
                )
            continue
        if message.role is MessageRole.DEVELOPER:
            role = "developer"
        elif message.role is MessageRole.USER:
            role = "user"
        else:
            raise ChatGPTOAuthInvalidRequestError(f"unsupported internal message role {message.role.value!r}")
        items.append(
            _message_item(
                role,
                message.content,
                message.images,
                message.content_parts,
            )
        )
    return items


def _message_item(
    role: str,
    content: str,
    images: tuple[str, ...] = (),
    content_parts: tuple[dict[str, object], ...] | None = None,
) -> dict[str, Any]:
    if content_parts is not None:
        if any(part.get("prompt_cache_breakpoint") is not None for part in content_parts):
            _reject_prompt_cache_breakpoint(None)
        normalized_parts: list[dict[str, object]] = []
        for part in content_parts:
            normalized = dict(part)
            if normalized.get("prompt_cache_breakpoint") is None:
                normalized.pop("prompt_cache_breakpoint", None)
            if normalized.get("type") == "input_image" and normalized.get("detail") is None:
                normalized.pop("detail", None)
            normalized_parts.append(normalized)
        return {
            "type": "message",
            "role": role,
            "content": normalized_parts,
        }
    typ = "output_text" if role == "assistant" else "input_text"
    content_items: list[dict[str, Any]] = [{"type": typ, "text": content}]
    for image_url in images:
        content_items.append({"type": "input_image", "image_url": image_url})
    return {"type": "message", "role": role, "content": content_items}


def _tool_schema_to_response_dict(tool: ToolSchema) -> dict[str, Any]:
    if tool.parameters.get("__codex_as_api_tool_type") == "web_search":
        openai_tool = tool.parameters.get("openai_tool")
        if not isinstance(openai_tool, dict):
            raise ChatGPTOAuthInvalidRequestError("web_search tool requires an openai_tool object")
        return dict(openai_tool)
    result: dict[str, Any] = {
        "type": "function",
        "name": tool.name,
        "parameters": tool.parameters,
        "strict": tool.strict,
    }
    if tool.description is not None:
        result["description"] = tool.description
    return result


def _finalize_responses_payload(
    payload: dict[str, Any],
    *,
    capability: ModelCapability,
    reasoning_effort: str | None,
    reasoning_mode: str | None = None,
    reasoning_context: str | None = None,
    reasoning_summary: str | None = None,
    allow_disabled_fallback: bool = False,
    text: dict[str, Any] | None = None,
    verbosity: str | None = None,
    service_tier: str | None = None,
    responses_lite: bool | str | None = None,
    include_encrypted_content: bool = True,
    safety_identifier: str | None = None,
    prompt_cache_options: dict[str, Any] | None = None,
) -> None:
    _require_input_modalities(capability, payload)
    if not capability.supports_image_detail_original and _has_original_image_detail(payload):
        raise ChatGPTOAuthInvalidRequestError("image detail 'original' is not supported for the requested model")
    if safety_identifier is not None:
        _reject_safety_identifier(safety_identifier)
    if prompt_cache_options is not None:
        _reject_prompt_cache_options(prompt_cache_options)
    merged_text = _merge_text_and_verbosity(text, verbosity)
    try:
        apply_model_capability_fields(
            payload,
            capability=capability,
            text=merged_text,
            service_tier=service_tier,
        )
    except ValueError as exc:
        raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
    effective_effort = resolve_model_reasoning_effort(
        capability,
        reasoning_effort if reasoning_effort is not None else capability.default_reasoning_level,
        allow_disabled_fallback=allow_disabled_fallback and reasoning_effort is not None,
    )
    _set_reasoning_payload(
        payload,
        effective_effort,
        reasoning_mode=reasoning_mode,
        reasoning_context=reasoning_context,
        include_encrypted_content=include_encrypted_content,
    )
    reasoning = payload.get("reasoning")
    if reasoning_summary in {"summarized", "auto"}:
        effective_summary: str | None = (
            capability.default_reasoning_summary
            if capability.default_reasoning_summary not in {None, "none"}
            else "auto"
        )
    elif reasoning_summary in {"concise", "detailed"}:
        effective_summary = reasoning_summary
    elif reasoning_summary in {"omitted", "none"}:
        effective_summary = "none"
    elif reasoning_summary is None:
        effective_summary = capability.default_reasoning_summary
    else:
        raise ChatGPTOAuthInvalidRequestError(
            "reasoning_summary must be 'auto', 'concise', 'detailed', 'none', 'summarized', or 'omitted'"
        )
    # `none` — локальное отключение сводки, не допустимое значение Responses API.
    if capability.supports_reasoning_summary_parameter and effective_summary not in {None, "none"}:
        if reasoning is None:
            reasoning = {}
            payload["reasoning"] = reasoning
        if not isinstance(reasoning, dict):
            raise ChatGPTOAuthInvalidRequestError("reasoning must be an object")
        reasoning["summary"] = effective_summary
        if include_encrypted_content:
            _ensure_reasoning_encrypted_content(payload)
    elif isinstance(reasoning, dict):
        reasoning.pop("summary", None)
    if include_encrypted_content:
        _ensure_reasoning_encrypted_content(payload)
    try:
        lite = use_responses_lite(capability, responses_lite)
    except ValueError as exc:
        raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
    if not lite:
        return
    if payload.get("parallel_tool_calls") is True:
        raise ChatGPTOAuthInvalidRequestError("Responses Lite cannot preserve parallel_tool_calls=true")
    if _has_any_image_detail(payload):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite cannot preserve image detail")

    if reasoning_context is not None and reasoning_context != "all_turns":
        raise ChatGPTOAuthInvalidRequestError(
            "Responses Lite requires reasoning.context to be all_turns when explicitly provided"
        )

    raw_tools = payload.get("tools")
    if not isinstance(raw_tools, list) or any(not isinstance(tool, dict) for tool in raw_tools):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite tools must be an object array")
    tools_payload = [dict(tool) for tool in raw_tools]
    _apply_responses_lite_payload(payload, tools_payload)


def _has_original_image_detail(value: object) -> bool:
    return any(part.get("detail") == "original" for part in _input_image_parts(value))


def _has_any_image_detail(value: object) -> bool:
    return any(part.get("detail") is not None for part in _input_image_parts(value))


def _has_input_images(value: object) -> bool:
    return next(iter(_input_image_parts(value)), None) is not None


def _input_image_parts(value: object) -> Iterator[dict[str, Any]]:
    input_items = value.get("input") if isinstance(value, dict) else value
    if not isinstance(input_items, list):
        return
    for item in input_items:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_image":
                yield part


def _require_input_modalities(capability: ModelCapability, payload: dict[str, Any]) -> None:
    required: set[str] = set()

    def collect_parts(parts: object) -> None:
        if not isinstance(parts, list):
            return
        for part in parts:
            if not isinstance(part, dict):
                continue
            part_type = part.get("type")
            if part_type in {"input_text", "output_text"}:
                required.add("text")
            elif part_type == "input_image":
                required.add("image")
            elif part_type == "input_audio":
                required.add("audio")

    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions:
        required.add("text")
    input_items = payload.get("input")
    if isinstance(input_items, list):
        for item in input_items:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "message":
                collect_parts(item.get("content"))
            elif item_type in {"function_call_output", "custom_tool_call_output"}:
                output = item.get("output")
                if isinstance(output, str):
                    required.add("text")
                else:
                    collect_parts(output)
    unsupported = required.difference(capability.input_modalities)
    if unsupported:
        modality = sorted(unsupported)[0]
        raise ChatGPTOAuthInvalidRequestError(
            f"the requested model does not accept {modality} input"
        )


def resolve_model_reasoning_effort(
    capability: ModelCapability,
    requested: str | None,
    *,
    allow_disabled_fallback: bool = False,
) -> str | None:
    if requested is None:
        return None
    if not isinstance(requested, str) or not requested or requested != requested.strip():
        raise ChatGPTOAuthInvalidRequestError("reasoning_effort must be a non-empty string when provided")
    supported = capability.reasoning_effort_ids
    if requested == "ultra":
        preferred = capability.multi_agent_reasoning_effort
        if preferred is not None and preferred != "ultra" and preferred in supported:
            return preferred
        if "max" in supported:
            return "max"
        non_ultra = [effort for effort in supported if effort != "ultra"]
        if non_ultra:
            return non_ultra[-1]
        raise ChatGPTOAuthInvalidRequestError("the requested model has no wire reasoning effort for ultra")
    if requested not in supported:
        if requested == "none" and allow_disabled_fallback:
            for candidate in ("none", "minimal", "persistent", "disabled", "low"):
                if candidate in supported:
                    return "disabled" if candidate == "persistent" else candidate
            for candidate in supported:
                if candidate != "ultra":
                    return "disabled" if candidate == "persistent" else candidate
            if (
                capability.default_reasoning_level is not None
                and capability.default_reasoning_level != "ultra"
            ):
                return (
                    "disabled"
                    if capability.default_reasoning_level == "persistent"
                    else capability.default_reasoning_level
                )
            return None
        raise ChatGPTOAuthInvalidRequestError("reasoning_effort is not supported for the requested model")
    return "disabled" if requested == "persistent" else requested


def _reject_unsupported_stop(stop: Sequence[str] | None) -> None:
    if stop is None:
        return
    raise ChatGPTOAuthInvalidRequestError("stop is not supported by the private Codex OAuth HTTP transport")


def _apply_responses_lite_payload(payload: dict[str, Any], tools_payload: Sequence[dict[str, Any]]) -> None:
    raw_tools = payload.get("tools")
    if not isinstance(raw_tools, list) or any(not isinstance(tool, dict) for tool in raw_tools):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite tools must be an object array")
    hosted_tool_types = sorted(
        {str(tool["type"]) for tool in tools_payload if tool.get("type") in {"web_search", "image_generation"}}
    )
    if hosted_tool_types:
        raise ChatGPTOAuthInvalidRequestError(
            "Responses Lite cannot execute hosted tools without a standalone runtime: "
            + ", ".join(hosted_tool_types)
            + f"; set {RESPONSES_LITE_ENV}=off to use classic Responses"
        )

    if "instructions" in payload:
        instructions = payload.pop("instructions")
        if not isinstance(instructions, str):
            raise ChatGPTOAuthInvalidRequestError("Responses Lite instructions must be a string")
    else:
        instructions = ""
    payload.pop("tools")
    if "tool_choice" in payload and payload["tool_choice"] != "auto":
        raise ChatGPTOAuthInvalidRequestError("Responses Lite tool_choice must be the exact string 'auto'")
    payload["parallel_tool_calls"] = False
    input_items = payload.get("input")
    if not isinstance(input_items, list):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite input must be an array")
    developer_items: list[dict[str, Any]] = [
        {
            "type": "additional_tools",
            "role": "developer",
            "tools": list(tools_payload),
        }
    ]
    if instructions:
        developer_items.append(
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": instructions}],
            }
        )
    payload["input"] = [*developer_items, *input_items]
    if "reasoning" not in payload:
        reasoning: dict[str, Any] = {}
        payload["reasoning"] = reasoning
    else:
        reasoning = payload["reasoning"]
    if not isinstance(reasoning, dict):
        raise ChatGPTOAuthInvalidRequestError("Responses Lite reasoning must be an object")
    reasoning["context"] = "all_turns"
    payload["_codex_as_api_responses_lite"] = True


def _ensure_reasoning_encrypted_content(payload: dict[str, Any]) -> None:
    if "include" not in payload:
        include: list[Any] = []
        payload["include"] = include
    else:
        include = payload["include"]
    if not isinstance(include, list):
        raise ChatGPTOAuthInvalidRequestError("include must be an array")
    if "reasoning.encrypted_content" not in include:
        include.append("reasoning.encrypted_content")


def _responses_transport_headers(
    payload: dict[str, Any],
    *,
    catalog_key: CatalogKey | None = None,
    extra_headers: dict[str, str] | None = None,
) -> _TransportHeaders:
    headers = dict(extra_headers) if extra_headers else {}
    if payload.pop("_codex_as_api_responses_lite", False) is True:
        headers[LITE_HEADER_NAME] = LITE_HEADER_VALUE
    return _TransportHeaders(headers, catalog_key=catalog_key)


def _compact_raw_events(events: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    keep = [event for event in events if event.get("type") == "web_search_call"]
    for event in events[-20:]:
        if event not in keep:
            keep.append(event)
    return keep


_CONTEXTUAL_USER_MARKER_PAIRS = (
    ("# agents.md instructions", "</instructions>"),
    ("<environment_context>", "</environment_context>"),
    ("<skill>", "</skill>"),
    ("<user_shell_command>", "</user_shell_command>"),
    ("<turn_aborted>", "</turn_aborted>"),
    ("<subagent_notification>", "</subagent_notification>"),
    ("<recommended_plugins>", "</recommended_plugins>"),
)
_HOOK_PROMPT_RE = re.compile(
    r'^<hook_prompt\s+[^>]*hook_run_id="([^"]+)"[^>]*>[\s\S]*</hook_prompt>$',
    re.IGNORECASE,
)
_EXTERNAL_CONTEXT_RE = re.compile(r"^<external_([^>]+)>[\s\S]*</external_([^>]+)>$")
_INTERNAL_CONTEXT_RE = re.compile(
    r'^<codex_internal_context source="[a-z][a-z0-9_]*">[\s\S]*</codex_internal_context>$'
)


def _is_hook_prompt_text(text: str) -> bool:
    match = _HOOK_PROMPT_RE.fullmatch(text.strip())
    return match is not None and match.group(1).strip() != ""


def _is_contextual_user_text(text: str) -> bool:
    trimmed = text.strip()
    lowered = trimmed.lower()
    if any(lowered.startswith(start) and lowered.endswith(end) for start, end in _CONTEXTUAL_USER_MARKER_PAIRS):
        return True
    external = _EXTERNAL_CONTEXT_RE.fullmatch(trimmed)
    if external is not None and external.group(1) == external.group(2):
        return True
    if _INTERNAL_CONTEXT_RE.fullmatch(trimmed) is not None:
        return True
    if lowered.startswith("<goal_context>") and lowered.endswith("</goal_context>"):
        return True
    return (
        trimmed.startswith("Warning: The maximum number of unified exec processes you can keep open is")
        or (
            trimmed.startswith("Warning: apply_patch was requested via ")
            and trimmed.endswith("Use the apply_patch tool instead of exec_command.")
        )
        or trimmed.startswith("Warning: Your account was flagged for potentially high-risk cyber activity")
    )


def _is_real_user_or_hook_message(content: list[dict[str, Any]]) -> bool:
    texts = [part["text"] for part in content if part.get("type") == "input_text" and isinstance(part.get("text"), str)]
    has_visible_hook = any(_is_hook_prompt_text(text) for text in texts)
    if (
        has_visible_hook
        and len(texts) == len(content)
        and all(_is_hook_prompt_text(text) or _is_contextual_user_text(text) for text in texts)
    ):
        return True
    return not any(_is_hook_prompt_text(text) or _is_contextual_user_text(text) for text in texts)


def _validate_compacted_history_item(
    item: dict[str, Any],
    *,
    index: int,
    source: str,
) -> None:
    item_type = item.get("type")
    if not isinstance(item_type, str):
        _raise_compaction_error(
            source,
            f"remote compact {source} item {index} requires a string type",
        )
    try:
        _validate_response_item_optional_fields(item, item_type)
    except ChatGPTOAuthProtocolError as exc:
        _raise_compaction_error(
            source,
            f"remote compact {source} {item_type} item {index} is invalid: {exc}",
        )
    if item_type == "agent_message":
        author = item.get("author")
        recipient = item.get("recipient")
        content = item.get("content")
        if not isinstance(author, str) or not isinstance(recipient, str) or not isinstance(content, list):
            _raise_compaction_error(
                source,
                f"remote compact {source} agent_message item {index} requires "
                "string author/recipient and content array",
            )
        for part_index, part in enumerate(content):
            if not isinstance(part, dict):
                _raise_compaction_error(
                    source,
                    f"remote compact {source} agent_message item {index} content part {part_index} must be an object",
                )
            part_type = part.get("type")
            valid_text = part_type == "input_text" and isinstance(part.get("text"), str)
            valid_encrypted = part_type == "encrypted_content" and isinstance(part.get("encrypted_content"), str)
            if not valid_text and not valid_encrypted:
                _raise_compaction_error(
                    source, f"remote compact {source} agent_message item {index} content part {part_index} is invalid"
                )
        return
    if item_type in {"compaction", "compaction_summary"}:
        if not isinstance(item.get("encrypted_content"), str):
            _raise_compaction_error(
                source, f"remote compact {source} {item_type} item {index} requires string encrypted_content"
            )
        return
    if item_type == "context_compaction":
        encrypted_content = item.get("encrypted_content")
        if encrypted_content is not None and not isinstance(encrypted_content, str):
            _raise_compaction_error(
                source, f"remote compact {source} context_compaction item {index} encrypted_content must be a string"
            )
        return
    if item_type == "additional_tools":
        tools = item.get("tools")
        if (
            item.get("role") != "developer"
            or not isinstance(tools, list)
            or any(not isinstance(tool, dict) for tool in tools)
        ):
            _raise_compaction_error(
                source,
                f"remote compact {source} additional_tools item {index} requires developer role and object tools",
            )
        return
    if item_type in {"reasoning", "function_call"}:
        try:
            _validate_response_output_item(item)
        except ChatGPTOAuthProtocolError as exc:
            _raise_compaction_error(
                source,
                f"remote compact {source} {item_type} item {index} is invalid: {exc}",
            )
        return
    if item_type != "message":
        _raise_compaction_error(
            source,
            f"remote compact {source} item {index} has an unsupported type",
        )
    role = item.get("role")
    if role not in {"user", "assistant", "developer"}:
        _raise_compaction_error(
            source,
            f"remote compact {source} message item {index} has an unsupported role",
        )
    content = item.get("content")
    if not isinstance(content, list):
        _raise_compaction_error(source, f"remote compact {source} message item {index} must have a content array")
    for part_index, part in enumerate(content):
        if not isinstance(part, dict):
            _raise_compaction_error(
                source, f"remote compact {source} message item {index} content part {part_index} must be an object"
            )
        part_type = part.get("type")
        valid_text = part_type in {"input_text", "output_text"} and isinstance(part.get("text"), str)
        valid_image = part_type == "input_image" and isinstance(part.get("image_url"), str)
        valid_audio = part_type == "input_audio" and isinstance(part.get("audio_url"), str)
        if valid_image:
            detail = part.get("detail")
            valid_image = detail is None or (isinstance(detail, str) and detail in {"auto", "low", "high", "original"})
        if not valid_text and not valid_image and not valid_audio:
            _raise_compaction_error(
                source, f"remote compact {source} message item {index} content part {part_index} is invalid"
            )


def _raise_compaction_error(source: str, message: str) -> NoReturn:
    if source == "output":
        raise ChatGPTOAuthProtocolError(message)
    raise ChatGPTOAuthInvalidRequestError(message)


def _filter_compacted_history_items(
    items: Sequence[Any],
    *,
    source: str = "output",
) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            _raise_compaction_error(
                source,
                f"remote compact {source} item {index} must be an object",
            )
        _validate_compacted_history_item(item, index=index, source=source)
        item_type = item.get("type")
        role = item.get("role")
        keep = (
            (item_type == "message" and role == "assistant")
            or (item_type == "message" and role == "user" and _is_real_user_or_hook_message(item["content"]))
            or item_type in {"agent_message", "compaction", "compaction_summary", "context_compaction"}
        )
        if keep:
            compacted.append(item)
    return compacted


def _web_search_event_from_response_item(
    item: dict[str, Any],
) -> dict[str, Any] | None:
    if item.get("type") != "web_search_call":
        return None
    tool_id = item.get("id")
    if not isinstance(tool_id, str):
        raise ChatGPTOAuthProtocolError("web_search_call requires a string id")
    raw_action = item.get("action")
    if not isinstance(raw_action, dict):
        raise ChatGPTOAuthProtocolError("web_search_call requires an action object")
    action = cast(dict[str, Any], raw_action)
    query = _web_search_query_from_action(action)
    sources = _web_search_sources_from_action(action)
    return {
        "type": "web_search_call",
        "id": tool_id,
        "input": {"query": query},
        "content": sources,
    }


def normalize_native_responses_input(
    input_value: object,
    *,
    target_model: str | None = None,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    if isinstance(input_value, str):
        return [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": input_value}],
            }
        ]
    if not isinstance(input_value, list):
        raise ChatGPTOAuthInvalidRequestError("input must be a string or an array of items")
    if not input_value and not allow_empty:
        raise ChatGPTOAuthInvalidRequestError("input must be a non-empty string or array of items")
    items: list[dict[str, Any]] = []
    for index, raw_item in enumerate(input_value):
        if not isinstance(raw_item, dict):
            raise ChatGPTOAuthInvalidRequestError(f"input[{index}] must be an object")
        if "type" in raw_item:
            raw_type = raw_item["type"]
            if not isinstance(raw_type, str) or not raw_type:
                raise ChatGPTOAuthInvalidRequestError(f"input[{index}].type must be a non-empty string")
            item_type = raw_type
        elif isinstance(raw_item.get("role"), str):
            item_type = "message"
        else:
            raise ChatGPTOAuthInvalidRequestError(f"input[{index}] requires a string type or role")
        if item_type == "message":
            role = raw_item.get("role")
            if not isinstance(role, str) or role not in {"user", "assistant", "system", "developer"}:
                raise ChatGPTOAuthInvalidRequestError(
                    f"input[{index}].role must be one of: user, assistant, system, developer"
                )
            default_text_type = "output_text" if role == "assistant" else "input_text"
            raw_content = raw_item.get("content")
            if isinstance(raw_content, str):
                content_parts: list[dict[str, Any]] = [{"type": default_text_type, "text": raw_content}]
            elif isinstance(raw_content, list):
                content_parts = []
                for part_index, part in enumerate(raw_content):
                    if not isinstance(part, dict):
                        raise ChatGPTOAuthInvalidRequestError(
                            f"input[{index}].content[{part_index}] must be an object"
                        )
                    part_type = part.get("type")
                    if part_type in {"input_text", "output_text", "text"}:
                        if not isinstance(part.get("text"), str):
                            raise ChatGPTOAuthInvalidRequestError(
                                f"input[{index}].content[{part_index}].text must be a string"
                            )
                        normalized_type = default_text_type if part_type == "text" else part_type
                        content_parts.append({"type": normalized_type, "text": part["text"]})
                    elif part_type == "input_image":
                        image_url = part.get("image_url")
                        if not isinstance(image_url, str) or not image_url.strip():
                            raise ChatGPTOAuthInvalidRequestError(
                                f"input[{index}].content[{part_index}].image_url must be a non-empty string"
                            )
                        image_part: dict[str, Any] = {"type": "input_image", "image_url": image_url}
                        if part.get("detail") is not None:
                            detail = part["detail"]
                            if not isinstance(detail, str) or detail not in KNOWN_IMAGE_DETAILS:
                                raise ChatGPTOAuthInvalidRequestError(
                                    "image detail must be one of: auto, low, high, original"
                                )
                            image_part["detail"] = detail
                        content_parts.append(image_part)
                    else:
                        raise ChatGPTOAuthInvalidRequestError(
                            f"input[{index}].content[{part_index}].type {part_type!r} is not supported"
                        )
            else:
                raise ChatGPTOAuthInvalidRequestError(f"input[{index}].content must be a string or array")
            message_item: dict[str, Any] = {"type": "message", "role": role, "content": content_parts}
            if isinstance(raw_item.get("id"), str) and raw_item["id"]:
                message_item["id"] = raw_item["id"]
            if isinstance(raw_item.get("status"), str) and raw_item["status"]:
                message_item["status"] = raw_item["status"]
            items.append(message_item)
            continue
        if item_type == "function_call":
            if (
                not isinstance(raw_item.get("call_id"), str)
                or not raw_item["call_id"]
                or not isinstance(raw_item.get("name"), str)
                or not raw_item["name"]
                or not isinstance(raw_item.get("arguments"), str)
            ):
                raise ChatGPTOAuthInvalidRequestError(
                    f"input[{index}] function_call requires string call_id, name, and arguments"
                )
            call_item: dict[str, Any] = {
                "type": "function_call",
                "call_id": raw_item["call_id"],
                "name": raw_item["name"],
                "arguments": raw_item["arguments"],
            }
            if isinstance(raw_item.get("id"), str) and raw_item["id"]:
                call_item["id"] = raw_item["id"]
            if isinstance(raw_item.get("status"), str) and raw_item["status"]:
                call_item["status"] = raw_item["status"]
            items.append(call_item)
            continue
        if item_type == "function_call_output":
            if not isinstance(raw_item.get("call_id"), str) or not raw_item["call_id"]:
                raise ChatGPTOAuthInvalidRequestError(
                    f"input[{index}] function_call_output requires string call_id"
                )
            if not isinstance(raw_item.get("output"), (str, list)):
                raise ChatGPTOAuthInvalidRequestError(
                    f"input[{index}] function_call_output requires string or array output"
                )
            output_item: dict[str, Any] = {
                "type": "function_call_output",
                "call_id": raw_item["call_id"],
                "output": deepcopy(raw_item["output"]),
            }
            if isinstance(raw_item.get("id"), str) and raw_item["id"]:
                output_item["id"] = raw_item["id"]
            if isinstance(raw_item.get("status"), str) and raw_item["status"]:
                output_item["status"] = raw_item["status"]
            items.append(output_item)
            continue
        if item_type == "reasoning":
            rest_item = deepcopy(raw_item)
            item_model: str | None = None
            if "model" in rest_item:
                raw_model = rest_item.pop("model")
                if not isinstance(raw_model, str) or not raw_model or raw_model.strip() != raw_model:
                    raise ChatGPTOAuthInvalidRequestError(
                        f"input[{index}].model must be a non-empty trimmed string"
                    )
                item_model = raw_model
            encrypted_content = rest_item.get("encrypted_content")
            if isinstance(encrypted_content, str) and encrypted_content:
                try:
                    validated = validate_replayable_reasoning_item({**rest_item, "type": "reasoning"})
                except ValueError as exc:
                    raise ChatGPTOAuthInvalidRequestError(str(exc)) from exc
                if (
                    item_model is not None
                    and target_model
                    and not is_reasoning_model_compatible(item_model, target_model)
                ):
                    continue
                items.append(validated)
                continue
            rest_item["type"] = "reasoning"
            _validate_compacted_history_item(rest_item, index=index, source="input")
            items.append(rest_item)
            continue
        if item_type in {"compaction", "compaction_summary", "context_compaction", "agent_message"}:
            _validate_compacted_history_item(raw_item, index=index, source="input")
            items.append(deepcopy(raw_item))
            continue
        raise ChatGPTOAuthInvalidRequestError(
            f"input[{index}].type {item_type!r} is not supported by the Codex OAuth Responses endpoint"
        )
    return items


def normalize_native_responses_tools(
    tools: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if tools is None:
        return []
    out: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] must be an object")
        typ = tool.get("type")
        if typ == "function":
            raw_nested = tool.get("function")
            if raw_nested is not None and not isinstance(raw_nested, dict):
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}].function must be an object")
            fn_source = raw_nested if isinstance(raw_nested, dict) else tool
            name = fn_source.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ChatGPTOAuthInvalidRequestError(
                    f"tools[{index}] function tool requires a non-empty name"
                )
            raw_parameters = fn_source.get("parameters")
            if raw_parameters is None:
                parameters: dict[str, Any] = {"type": "object", "properties": {}}
            elif isinstance(raw_parameters, dict):
                parameters = deepcopy(raw_parameters)
            else:
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] function parameters must be an object")
            raw_strict = fn_source.get("strict")
            if raw_strict is None:
                strict = False
            elif isinstance(raw_strict, bool):
                strict = raw_strict
            else:
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] function strict must be a boolean")
            raw_description = fn_source.get("description")
            if raw_description is not None and not isinstance(raw_description, str):
                raise ChatGPTOAuthInvalidRequestError(f"tools[{index}] function description must be a string")
            normalized: dict[str, Any] = {
                "type": "function",
                "name": name,
                "parameters": parameters,
                "strict": strict,
            }
            if isinstance(raw_description, str):
                normalized["description"] = raw_description
            out.append(normalized)
            continue
        if typ in {"web_search", "web_search_preview", "web_search_preview_2025_03_11"}:
            web_tool: dict[str, Any] = {"type": "web_search"}
            search_context_size = tool.get("search_context_size")
            if search_context_size is not None:
                if not isinstance(search_context_size, str) or search_context_size not in {"low", "medium", "high"}:
                    raise ChatGPTOAuthInvalidRequestError(
                        f"tools[{index}].search_context_size must be low, medium, or high"
                    )
                web_tool["search_context_size"] = search_context_size
            filters = tool.get("filters")
            if filters is not None:
                if not isinstance(filters, dict):
                    raise ChatGPTOAuthInvalidRequestError(f"tools[{index}].filters must be an object")
                web_tool["filters"] = deepcopy(filters)
            user_location = tool.get("user_location")
            if user_location is not None:
                if not isinstance(user_location, dict):
                    raise ChatGPTOAuthInvalidRequestError(f"tools[{index}].user_location must be an object")
                web_tool["user_location"] = deepcopy(user_location)
            out.append(web_tool)
            continue
        if typ == "image_generation":
            out.append(deepcopy(tool))
            continue
        raise ChatGPTOAuthInvalidRequestError(
            f"tools[{index}].type {typ!r} is not supported by the Codex OAuth transport"
        )
    return out


def _optional_web_search_action_string(
    action: dict[str, Any],
    field: str,
) -> str | None:
    """Return a non-blank optional string field from a web_search_call action."""
    value = action.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ChatGPTOAuthProtocolError(f"web_search_call action {field} must be a string")
    return value if value.strip() else None


def _web_search_query_from_action(action: dict[str, Any]) -> str:
    action_type = action.get("type")
    if not isinstance(action_type, str):
        raise ChatGPTOAuthProtocolError("web_search_call action type must be a string")
    if action_type == "open_page":
        url = _optional_web_search_action_string(action, "url")
        return f"open_page: {url}" if url is not None else "open_page"
    if action_type == "find_in_page":
        pattern = _optional_web_search_action_string(action, "pattern")
        url = _optional_web_search_action_string(action, "url")
        if pattern is not None and url is not None:
            return f"find_in_page: {pattern} ({url})"
        detail = pattern if pattern is not None else url
        return f"find_in_page: {detail}" if detail is not None else "find_in_page"
    if action_type != "search":
        raise ChatGPTOAuthProtocolError(
            f"web_search_call action type {action_type!r} cannot be represented by this facade"
        )

    queries = action.get("queries")
    if queries is not None:
        if not isinstance(queries, list):
            raise ChatGPTOAuthProtocolError("web_search_call action queries must be an array")
        if any(not isinstance(value, str) for value in queries):
            raise ChatGPTOAuthProtocolError("web_search_call action queries must contain only strings")
    query = action.get("query")
    if query is not None and not isinstance(query, str):
        raise ChatGPTOAuthProtocolError("web_search_call action query must be a string")
    if isinstance(queries, list) and queries:
        query_strings = cast(list[str], queries)
        if isinstance(query, str) and query not in query_strings:
            raise ChatGPTOAuthProtocolError("web_search_call action query conflicts with queries")
        if len(query_strings) == 1:
            return query if isinstance(query, str) else query_strings[0]
        return " | ".join(query_strings)
    if isinstance(query, str):
        return query
    raise ChatGPTOAuthProtocolError("web_search_call action requires a query")


def _web_search_sources_from_action(action: dict[str, Any]) -> list[dict[str, Any]]:
    sources = action.get("sources")
    if sources is None and action.get("type") in {"open_page", "find_in_page"}:
        return []
    if not isinstance(sources, list):
        raise ChatGPTOAuthProtocolError("web_search_call action requires a sources array")
    return _normalize_web_search_sources(sources)


def _normalize_web_search_sources(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ChatGPTOAuthProtocolError("web search sources must be an array")
    out: list[dict[str, Any]] = []
    for index, source in enumerate(value):
        if not isinstance(source, dict):
            raise ChatGPTOAuthProtocolError(f"web search source {index} must be an object")
        url = source.get("url")
        # Upstream can emit sources without a url (e.g. built-in data providers
        # backing a hosted web_search). Skip those rather than failing the whole
        # response; Anthropic web_search_result blocks require a url.
        if url is None or url == "":
            continue
        if not isinstance(url, str):
            raise ChatGPTOAuthProtocolError(f"web search source {index} url must be a string or null")
        title = source.get("title")
        if title is not None and not isinstance(title, str):
            raise ChatGPTOAuthProtocolError(f"web search source {index} title must be a string or null")
        result: dict[str, Any] = {
            "type": "web_search_result",
            "url": url,
        }
        if title is not None:
            result["title"] = title
        page_age = source.get("page_age")
        if page_age is not None and not isinstance(page_age, str):
            raise ChatGPTOAuthProtocolError(f"web search source {index} page_age must be a string or null")
        if page_age is not None:
            result["page_age"] = page_age
        out.append(result)
    return out


def _set_reasoning_payload(
    payload: dict[str, Any],
    reasoning_effort: str | None,
    *,
    reasoning_mode: str | None = None,
    reasoning_context: str | None = None,
    include_encrypted_content: bool = True,
) -> None:
    if reasoning_effort is None and reasoning_mode is None and reasoning_context is None:
        return
    existing = payload.get("reasoning")
    if "reasoning" in payload and not isinstance(existing, dict):
        raise ChatGPTOAuthInvalidRequestError("reasoning must be an object")
    reasoning = dict(existing) if isinstance(existing, dict) else {}
    existing_mode = reasoning.get("mode")
    if existing_mode is not None:
        if not isinstance(existing_mode, str) or existing_mode not in KNOWN_REASONING_MODES:
            raise ChatGPTOAuthInvalidRequestError("reasoning.mode must be one of: standard, pro")
        raise ChatGPTOAuthInvalidRequestError("reasoning.mode is not supported by the ChatGPT Codex OAuth transport")
    reasoning.pop("mode", None)
    if reasoning_effort is not None:
        if not isinstance(reasoning_effort, str) or reasoning_effort == "":
            raise ChatGPTOAuthInvalidRequestError("reasoning_effort must be a non-empty string when provided")
        reasoning["effort"] = reasoning_effort
    if reasoning_mode is not None:
        if not isinstance(reasoning_mode, str) or reasoning_mode not in KNOWN_REASONING_MODES:
            raise ChatGPTOAuthInvalidRequestError("reasoning.mode must be one of: standard, pro")
        raise ChatGPTOAuthInvalidRequestError("reasoning.mode is not supported by the ChatGPT Codex OAuth transport")
    if reasoning_context is not None:
        if not isinstance(reasoning_context, str) or reasoning_context not in KNOWN_REASONING_CONTEXTS:
            raise ChatGPTOAuthInvalidRequestError("reasoning.context must be one of: auto, current_turn, all_turns")
        reasoning["context"] = reasoning_context
    if reasoning:
        payload["reasoning"] = reasoning
    if reasoning and include_encrypted_content:
        _ensure_reasoning_encrypted_content(payload)


def _validate_positive_finite(value: float, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return float(value)


def _tool_call_from_response_item(item: dict[str, Any]) -> ToolCall | None:
    item_type = item.get("type")
    if item_type == "custom_tool_call":
        raise ChatGPTOAuthProtocolError("custom_tool_call is not supported by the public tool contract")
    if item_type != "function_call":
        return None
    name = item.get("name")
    if not isinstance(name, str):
        raise ChatGPTOAuthProtocolError(f"{item.get('type')} requires a string name")
    field = "arguments"
    raw_args = item.get(field)
    if not isinstance(raw_args, str):
        raise ChatGPTOAuthProtocolError(f"{item_type} requires a string {field}")
    call_id = item.get("call_id")
    if not isinstance(call_id, str):
        raise ChatGPTOAuthProtocolError(f"{item_type} requires a string call_id")
    return ToolCall(id=call_id, name=name, arguments=raw_args)


def _text_from_response_items(items: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in items:
        item_type = item.get("type")
        if item_type != "message":
            if item_type not in {
                "function_call",
                "image_generation_call",
                "reasoning",
                "web_search_call",
            }:
                raise ChatGPTOAuthProtocolError("response output item has an unsupported type")
            continue
        if item.get("role") != "assistant":
            raise ChatGPTOAuthProtocolError("response message item role must be 'assistant'")
        content = item.get("content")
        if not isinstance(content, list):
            raise ChatGPTOAuthProtocolError("response message item requires a content array")
        for index, part in enumerate(content):
            if not isinstance(part, dict):
                raise ChatGPTOAuthProtocolError(f"response message content[{index}] must be an object")
            part_type = part.get("type")
            if part_type != "output_text":
                raise ChatGPTOAuthProtocolError("response message content has an unsupported type")
            text = part.get("text")
            if not isinstance(text, str):
                raise ChatGPTOAuthProtocolError(f"response message content[{index}] requires string text")
            if text:
                parts.append(text)
    return "".join(parts)


def _usage_from_response(value: Any) -> Usage | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ChatGPTOAuthProtocolError("response usage must be an object")
    unsupported_aliases = sorted(
        set(value)
        & {
            "prompt_tokens",
            "completion_tokens",
            "prompt_tokens_details",
            "cached_input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        }
    )
    if unsupported_aliases:
        raise ChatGPTOAuthProtocolError(
            "response usage contains unsupported token aliases: " + ", ".join(unsupported_aliases)
        )
    prompt = value.get("input_tokens")
    completion = value.get("output_tokens")
    total = value.get("total_tokens")
    if (
        not isinstance(prompt, int)
        or isinstance(prompt, bool)
        or prompt < 0
        or not isinstance(completion, int)
        or isinstance(completion, bool)
        or completion < 0
    ):
        raise ChatGPTOAuthProtocolError("response usage requires non-negative integer input_tokens and output_tokens")
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise ChatGPTOAuthProtocolError("response usage requires non-negative integer total_tokens")
    if total != prompt + completion:
        raise ChatGPTOAuthProtocolError("response usage total_tokens must equal input_tokens plus output_tokens")
    token_details = value.get("input_tokens_details")
    if token_details is not None and not isinstance(token_details, dict):
        raise ChatGPTOAuthProtocolError("response usage input_tokens_details must be an object or null")
    cached_tokens = None
    cache_write_tokens = None
    if isinstance(token_details, dict):
        cached_tokens = _usage_integer(
            token_details.get("cached_tokens"),
            "cached_tokens",
        )
        if token_details.get("cache_write_tokens") is not None:
            cache_write_tokens = _usage_integer(
                token_details["cache_write_tokens"],
                "cache_write_tokens",
            )
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cached_tokens=cached_tokens,
        cache_write_tokens=cache_write_tokens,
    )


def _usage_integer(value: object, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ChatGPTOAuthProtocolError(f"response usage {field} must be a non-negative integer")
    return value
