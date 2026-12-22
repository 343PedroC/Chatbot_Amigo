"""Servidor API local con FastAPI, streaming SSE, Lock=1, CORS y rate limit (Modulo 3).

Debe ejecutarse con un unico worker para conservar el Lock y el rate limit en memoria:
    uvicorn src.server:create_app --factory --workers 1
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
import hmac
import inspect
import ipaddress
import json
import logging
import math
import os
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import httpx
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import iterate_in_threadpool
from starlette.types import ASGIApp, Receive, Scope, Send

from src.persona_chat import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaConnectionError,
    OllamaError,
    OllamaTimeoutError,
    OutputSanitizerBuffer,
    build_chat_messages,
    load_few_shot_examples,
    load_style_profile,
    stream_ollama_chat,
)

logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = ("http://localhost:8000", "http://127.0.0.1:8000")
DEFAULT_RATE_LIMIT_MAX_REQUESTS = 10
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60.0
DEFAULT_LOCK_TIMEOUT_SECONDS = 30.0
DEFAULT_RETRY_AFTER_BUSY_SECONDS = 5
DEFAULT_MAX_MESSAGE_LENGTH = 2000
DEFAULT_MAX_HISTORY_ITEMS = 50
DEFAULT_MAX_BODY_BYTES = 65_536
DEFAULT_HEALTH_TIMEOUT_SECONDS = 3.0
DEFAULT_HEALTH_CACHE_TTL_SECONDS = 5.0
DEFAULT_HEALTH_BUSY_GRACE_SECONDS = 60.0
DEFAULT_GLOBAL_DAILY_MAX_REQUESTS = 500
DEFAULT_GLOBAL_MONTHLY_MAX_REQUESTS = 10_000
DAILY_QUOTA_WINDOW_SECONDS = 86_400.0
MONTHLY_QUOTA_WINDOW_SECONDS = 30 * 86_400.0

DEFAULT_TRUSTED_PROXY_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class _ApiHTTPException(HTTPException):
    """HTTPException con codigo de error estable para distinguir cuota global de rate limit por IP."""

    def __init__(
        self,
        *,
        status_code: int,
        detail: str,
        error_code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail, headers=headers)
        self.error_code = error_code


class ChatHistoryItem(BaseModel):
    """Turno previo valido dentro del historial de conversacion."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=DEFAULT_MAX_MESSAGE_LENGTH)

    @field_validator("content")
    @classmethod
    def _validate_non_empty_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("El contenido del historial no puede estar vacio.")
        return value


class ChatRequest(BaseModel):
    """Esquema de entrada para POST /chat."""

    message: str = Field(..., min_length=1, max_length=DEFAULT_MAX_MESSAGE_LENGTH)
    history: list[ChatHistoryItem] = Field(
        default_factory=list,
        max_length=DEFAULT_MAX_HISTORY_ITEMS,
    )

    @field_validator("message")
    @classmethod
    def _validate_non_empty_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("El mensaje no puede estar vacio.")
        return value


class SlidingWindowRateLimiter:
    """Limitador de peticiones en memoria mediante ventana deslizante con purga de buckets."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._buckets: dict[str, deque[float]] = {}

    def _prune_expired(self, cutoff: float) -> None:
        """Elimina buckets cuya actividad mas reciente ya expiro para acotar la memoria."""
        for key in list(self._buckets):
            bucket = self._buckets[key]
            if not bucket or bucket[-1] <= cutoff:
                self._buckets.pop(key, None)
            else:
                break

    def check_and_consume(self, key: str) -> tuple[bool, int]:
        """Comprueba si la clave tiene cuota disponible y registra la peticion si procede."""
        if self._max_requests <= 0 or self._window_seconds <= 0:
            return True, 0

        now = self._clock()
        cutoff = now - self._window_seconds
        self._prune_expired(cutoff)

        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = deque()
            self._buckets[key] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self._max_requests:
            retry_after = max(1, math.ceil(bucket[0] + self._window_seconds - now))
            return False, retry_after

        bucket.append(now)
        # Mantener orden por ultimo acceso para que _prune_expired sea O(1) amortizado.
        self._buckets[key] = self._buckets.pop(key)
        return True, 0


class _PayloadTooLargeError(Exception):
    """Error interno cuando el cuerpo HTTP supera el limite configurado."""


class _BodySizeLimitMiddleware:
    """Middleware ASGI puro para limitar el tamano del cuerpo sin romper streaming."""

    def __init__(self, app: ASGIApp, max_body_bytes: int = DEFAULT_MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self.max_body_bytes <= 0:
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    content_length = int(value.decode("ascii"))
                except ValueError:
                    response = JSONResponse(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        content={"error": "Cabecera Content-Length invalida.", "code": "invalid"},
                    )
                    await response(scope, receive, send)
                    return
                if content_length > self.max_body_bytes:
                    response = JSONResponse(
                        status_code=413,
                        content={
                            "error": "El cuerpo de la peticion supera el tamano maximo permitido.",
                            "code": "invalid",
                        },
                    )
                    await response(scope, receive, send)
                    return

        received_bytes = 0
        response_started = False
        too_large = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received_bytes, too_large
            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_body_bytes:
                    too_large = True
                    raise _PayloadTooLargeError()
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if too_large and not response_started:
                return
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _PayloadTooLargeError:
            pass

        if too_large and not response_started:
            response = JSONResponse(
                status_code=413,
                content={
                    "error": "El cuerpo de la peticion supera el tamano maximo permitido.",
                    "code": "invalid",
                },
            )
            await response(scope, receive, send)


class _InnerErrorMiddleware:
    """Captura excepciones no controladas dentro de CORSMiddleware para preservar cabeceras CORS."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception:
            logger.exception("Error interno no controlado en ruta %s", scope.get("path", ""))
            if response_started:
                raise
            response = JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"error": "Error interno inesperado.", "code": "internal"},
            )
            await response(scope, receive, send)


class _ManagedStreamingResponse(StreamingResponse):
    """StreamingResponse que garantiza liberar recursos aunque el stream no llegue a iniciarse."""

    def __init__(
        self,
        *args: Any,
        on_complete: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._on_complete = on_complete

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_complete()


def _parse_cors_origins(cors_origins: Sequence[str] | None) -> list[str]:
    if cors_origins is not None:
        return [origin.strip().rstrip("/") for origin in cors_origins if origin and origin.strip()]
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "si", "on"}


class GlobalQuotaLimiter:
    """Cuota global diaria y mensual en memoria para proteger CPU y limites del tunel."""

    def __init__(
        self,
        daily_max_requests: int,
        monthly_max_requests: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._daily_max = daily_max_requests
        self._monthly_max = monthly_max_requests
        self._clock = clock
        self._daily: deque[float] = deque()
        self._monthly: deque[float] = deque()

    @staticmethod
    def _prune(bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def check_and_consume(self) -> tuple[bool, int]:
        now = self._clock()
        self._prune(self._daily, now - DAILY_QUOTA_WINDOW_SECONDS)
        self._prune(self._monthly, now - MONTHLY_QUOTA_WINDOW_SECONDS)

        retry_candidates: list[int] = []
        if self._daily_max > 0 and len(self._daily) >= self._daily_max:
            remaining = max(0.0, self._daily[0] + DAILY_QUOTA_WINDOW_SECONDS - now)
            retry_candidates.append(max(1, math.ceil(remaining)))
        if self._monthly_max > 0 and len(self._monthly) >= self._monthly_max:
            remaining = max(0.0, self._monthly[0] + MONTHLY_QUOTA_WINDOW_SECONDS - now)
            retry_candidates.append(max(1, math.ceil(remaining)))

        if retry_candidates:
            return False, max(retry_candidates)

        if self._daily_max > 0:
            self._daily.append(now)
        if self._monthly_max > 0:
            self._monthly.append(now)
        return True, 0


def _extract_request_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    api_token = request.headers.get("x-api-token", "").strip()
    return api_token or None


def _normalize_ip_key(raw_host: str) -> str | None:
    """Valida una IP y agrupa direcciones IPv6 por prefijo /64 para rate limiting."""
    try:
        addr = ipaddress.ip_address(raw_host.strip())
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address):
        return str(ipaddress.IPv6Network(f"{addr}/64", strict=False))
    return str(addr)


def _is_trusted_host(host: str, trusted_hosts: frozenset[str]) -> bool:
    if not host:
        return False
    if host in trusted_hosts:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return str(addr) in trusted_hosts


def _extract_client_ip(
    request: Request,
    trusted_proxy_hosts: frozenset[str] = DEFAULT_TRUSTED_PROXY_HOSTS,
) -> str:
    """Extrae la IP cliente validando el ultimo salto fiable de X-Forwarded-For."""
    peer_host = request.client.host if request.client else ""
    if _is_trusted_host(peer_host, trusted_proxy_hosts):
        forwarded_for = request.headers.get("x-forwarded-for", "")
        if forwarded_for:
            for hop in reversed(forwarded_for.split(",")):
                candidate = hop.strip()
                if not candidate:
                    continue
                normalized = _normalize_ip_key(candidate)
                if normalized is None:
                    # Si el ultimo salto esta malformado, no confiamos en saltos anteriores.
                    break
                if _is_trusted_host(candidate, trusted_proxy_hosts):
                    continue
                return normalized
    return _normalize_ip_key(peer_host) or (peer_host or "unknown")


def _format_sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _sse_error_payload(exc: Exception) -> tuple[str, str]:
    """Devuelve codigo estable y mensaje publico generico para errores de inferencia."""
    if isinstance(exc, OllamaConnectionError):
        return "unavailable", "El asistente no esta disponible en este momento. Intenta de nuevo en unos momentos."
    if isinstance(exc, OllamaTimeoutError):
        return "timeout", "La respuesta tardo demasiado en generarse. Intenta de nuevo."
    if isinstance(exc, OllamaError):
        return "generation_error", "No se pudo generar la respuesta en este momento."
    return "internal", "Error interno inesperado al generar la respuesta."


def _http_error_code(status_code: int) -> str:
    if status_code == status.HTTP_401_UNAUTHORIZED:
        return "unauthorized"
    if status_code == status.HTTP_429_TOO_MANY_REQUESTS:
        return "rate_limited"
    if status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
        return "busy"
    if 400 <= status_code < 500:
        return "invalid"
    return "internal"


async def _default_ollama_health_check(base_url: str, client: httpx.AsyncClient) -> bool:
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    response = await client.get(tags_url)
    return response.status_code == 200


async def _iter_stream_chunks(stream: Iterable[str] | AsyncIterable[str]) -> AsyncIterator[str]:
    if isinstance(stream, AsyncIterable):
        ait = aiter(stream)
        try:
            while True:
                try:
                    yield await anext(ait)
                except StopAsyncIteration:
                    break
        finally:
            aclose = getattr(ait, "aclose", None)
            if callable(aclose):
                await aclose()
        return

    iterator = iter(stream)
    try:
        async for chunk in iterate_in_threadpool(iterator):
            yield chunk
    finally:
        close_fn = getattr(iterator, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except ValueError:
                pass


def create_app(
    *,
    style_profile: dict[str, Any] | None = None,
    few_shot_messages: list[dict[str, str]] | None = None,
    chat_streamer: Callable[[list[dict[str, str]]], Iterable[str] | AsyncIterable[str]] | None = None,
    ollama_health_check: Callable[[], bool | Awaitable[bool]] | None = None,
    cors_origins: Sequence[str] | None = None,
    rate_limit_max_requests: int | None = None,
    rate_limit_window_seconds: float | None = None,
    global_daily_max_requests: int | None = None,
    global_monthly_max_requests: int | None = None,
    auth_token: str | None = None,
    enable_docs: bool | None = None,
    lock_timeout_seconds: float | None = None,
    clock: Callable[[], float] | None = None,
    model_name: str | None = None,
    trusted_proxy_hosts: Iterable[str] | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    health_cache_ttl_seconds: float = DEFAULT_HEALTH_CACHE_TTL_SECONDS,
) -> FastAPI:
    """Construye la aplicacion FastAPI con dependencias inyectables para local y tests."""
    resolved_model = model_name or os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL
    resolved_ollama_url = os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_URL
    resolved_style = load_style_profile() if style_profile is None else style_profile
    resolved_few_shot = (
        load_few_shot_examples() if few_shot_messages is None else few_shot_messages
    )
    resolved_cors = _parse_cors_origins(cors_origins)
    resolved_rate_max = (
        _env_int("RATE_LIMIT_MAX_REQUESTS", DEFAULT_RATE_LIMIT_MAX_REQUESTS)
        if rate_limit_max_requests is None
        else rate_limit_max_requests
    )
    resolved_rate_window = (
        _env_float("RATE_LIMIT_WINDOW_SECONDS", DEFAULT_RATE_LIMIT_WINDOW_SECONDS)
        if rate_limit_window_seconds is None
        else rate_limit_window_seconds
    )
    resolved_lock_timeout = (
        _env_float("LOCK_TIMEOUT_SECONDS", DEFAULT_LOCK_TIMEOUT_SECONDS)
        if lock_timeout_seconds is None
        else lock_timeout_seconds
    )
    resolved_daily_max = (
        _env_int("GLOBAL_DAILY_MAX_REQUESTS", DEFAULT_GLOBAL_DAILY_MAX_REQUESTS)
        if global_daily_max_requests is None
        else global_daily_max_requests
    )
    resolved_monthly_max = (
        _env_int("GLOBAL_MONTHLY_MAX_REQUESTS", DEFAULT_GLOBAL_MONTHLY_MAX_REQUESTS)
        if global_monthly_max_requests is None
        else global_monthly_max_requests
    )
    if auth_token is None:
        resolved_auth_token = os.environ.get("API_AUTH_TOKEN", "").strip() or None
    else:
        resolved_auth_token = auth_token.strip() or None
    resolved_enable_docs = (
        _env_bool("ENABLE_DOCS", False) if enable_docs is None else bool(enable_docs)
    )
    resolved_trusted_proxies = (
        DEFAULT_TRUSTED_PROXY_HOSTS
        if trusted_proxy_hosts is None
        else frozenset(trusted_proxy_hosts)
    )
    active_clock = clock or time.monotonic

    active_streamer = chat_streamer or (
        lambda msgs: stream_ollama_chat(msgs, model=resolved_model, base_url=resolved_ollama_url)
    )

    health_client: httpx.AsyncClient | None = None
    if ollama_health_check is None:
        health_client = httpx.AsyncClient(timeout=httpx.Timeout(DEFAULT_HEALTH_TIMEOUT_SECONDS))
        active_health_check: Callable[[], bool | Awaitable[bool]] = lambda: _default_ollama_health_check(
            resolved_ollama_url,
            health_client,
        )
    else:
        active_health_check = ollama_health_check

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if health_client is not None:
                await health_client.aclose()

    inference_lock = asyncio.Lock()
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=resolved_rate_max,
        window_seconds=resolved_rate_window,
        clock=active_clock,
    )
    global_quota = GlobalQuotaLimiter(
        daily_max_requests=resolved_daily_max,
        monthly_max_requests=resolved_monthly_max,
        clock=active_clock,
    )

    health_cache: dict[str, Any] = {
        "checked_at": None,
        "last_ok_at": None,
        "ok": False,
    }

    application = FastAPI(
        title="Chatbot Amigo API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if resolved_enable_docs else None,
        redoc_url="/redoc" if resolved_enable_docs else None,
        openapi_url="/openapi.json" if resolved_enable_docs else None,
    )

    # Orden en user_middleware: CORSMiddleware queda mas externo que _InnerErrorMiddleware y _BodySizeLimitMiddleware.
    application.add_middleware(_BodySizeLimitMiddleware, max_body_bytes=max_body_bytes)
    application.add_middleware(_InnerErrorMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_cors,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "Authorization",
            "X-API-Token",
            "ngrok-skip-browser-warning",
        ],
        expose_headers=["Retry-After"],
    )

    @application.exception_handler(HTTPException)
    async def _http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        code = getattr(exc, "error_code", None) or _http_error_code(exc.status_code)
        message = exc.detail if isinstance(exc.detail, str) else "Error en la peticion."
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": message, "code": code},
            headers=exc.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": "Peticion invalida.", "code": "invalid"},
        )

    @application.get("/health")
    async def health() -> dict[str, Any]:
        """Informa el estado del servidor local, modelo y disponibilidad de Ollama."""
        now = active_clock()
        is_busy = inference_lock.locked()
        checked_at = health_cache["checked_at"]

        if checked_at is not None and (now - checked_at) < health_cache_ttl_seconds:
            ollama_ok = bool(health_cache["ok"])
        else:
            ollama_ok = False
            try:
                result = active_health_check()
                if inspect.isawaitable(result):
                    ollama_ok = bool(await result)
                else:
                    ollama_ok = bool(result)
            except Exception:
                logger.exception("Fallo al comprobar disponibilidad del motor de inferencia.")
                ollama_ok = False

            last_ok_at = health_cache["last_ok_at"]
            if (
                not ollama_ok
                and is_busy
                and last_ok_at is not None
                and (now - last_ok_at) <= DEFAULT_HEALTH_BUSY_GRACE_SECONDS
            ):
                ollama_ok = True
            elif ollama_ok:
                health_cache["last_ok_at"] = now

            health_cache["checked_at"] = now
            health_cache["ok"] = ollama_ok

        return {
            "status": "ok",
            "model": resolved_model,
            "busy": is_busy,
            "ollama_ok": ollama_ok,
        }

    @application.post("/chat")
    async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
        """Procesa un turno de chat en streaming SSE protegiendo RAM y cuota con Lock=1 y rate limit."""
        if resolved_auth_token is not None:
            provided_token = _extract_request_token(request)
            if not provided_token or not hmac.compare_digest(provided_token, resolved_auth_token):
                raise _ApiHTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="No autorizado.",
                    error_code="unauthorized",
                    headers={"WWW-Authenticate": "Bearer"},
                )

        client_ip = _extract_client_ip(request, trusted_proxy_hosts=resolved_trusted_proxies)
        allowed, retry_after = rate_limiter.check_and_consume(client_ip)
        if not allowed:
            raise _ApiHTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Demasiadas peticiones. Espera un momento antes de volver a intentarlo.",
                error_code="rate_limited",
                headers={"Retry-After": str(retry_after)},
            )

        quota_allowed, quota_retry = global_quota.check_and_consume()
        if not quota_allowed:
            raise _ApiHTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Se alcanzo el limite global de uso temporal. Intenta de nuevo mas tarde.",
                error_code="quota_exceeded",
                headers={"Retry-After": str(quota_retry)},
            )

        messages = build_chat_messages(
            payload.message,
            history=[item.model_dump() for item in payload.history],
            style_profile=resolved_style,
            few_shot_messages=resolved_few_shot,
        )

        try:
            await asyncio.wait_for(inference_lock.acquire(), timeout=resolved_lock_timeout)
        except TimeoutError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="El servidor esta ocupado atendiendo otra peticion. Intenta de nuevo en unos segundos.",
                headers={"Retry-After": str(DEFAULT_RETRY_AFTER_BUSY_SECONDS)},
            ) from exc

        released = False

        def release_once() -> None:
            nonlocal released
            if not released:
                released = True
                if inference_lock.locked():
                    inference_lock.release()

        async def event_stream() -> AsyncIterator[str]:
            sanitizer = OutputSanitizerBuffer()
            try:
                stream = active_streamer(messages)
                async for chunk in _iter_stream_chunks(stream):
                    emitted = sanitizer.push(chunk)
                    if emitted:
                        yield _format_sse_event("token", {"content": emitted})
                tail = sanitizer.flush()
                if tail:
                    yield _format_sse_event("token", {"content": tail})
                yield _format_sse_event("done", {"done": True})
            except Exception as exc:
                tail = sanitizer.flush()
                if tail:
                    yield _format_sse_event("token", {"content": tail})
                code, message = _sse_error_payload(exc)
                logger.exception("Error durante streaming en /chat (code=%s)", code)
                yield _format_sse_event("error", {"error": message, "code": code})
            finally:
                release_once()

        try:
            return _ManagedStreamingResponse(
                event_stream(),
                on_complete=release_once,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )
        except Exception:
            release_once()
            raise

    return application


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.server:create_app", factory=True, host="127.0.0.1", port=8000, workers=1)
