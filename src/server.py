"""Servidor API local con FastAPI, streaming SSE, Lock=1, CORS y rate limit (Modulo 3)."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Iterable, Sequence
import inspect
import json
import math
import os
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import httpx
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import iterate_in_threadpool

from src.persona_chat import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaConnectionError,
    OllamaError,
    OllamaTimeoutError,
    build_chat_messages,
    load_style_profile,
    select_few_shot_examples,
    stream_ollama_chat,
)

DEFAULT_CORS_ORIGINS = ("http://localhost:8000", "http://127.0.0.1:8000")
DEFAULT_RATE_LIMIT_MAX_REQUESTS = 10
DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60.0
DEFAULT_LOCK_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_MESSAGE_LENGTH = 2000

_TRUSTED_PROXY_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


class ChatHistoryItem(BaseModel):
    """Turno previo valido dentro del historial de conversacion."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def _validate_non_empty_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("El contenido del historial no puede estar vacio.")
        return value


class ChatRequest(BaseModel):
    """Esquema de entrada para POST /chat."""

    message: str = Field(..., min_length=1, max_length=DEFAULT_MAX_MESSAGE_LENGTH)
    history: list[ChatHistoryItem] = Field(default_factory=list)

    @field_validator("message")
    @classmethod
    def _validate_non_empty_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("El mensaje no puede estar vacio.")
        return value


class SlidingWindowRateLimiter:
    """Limitador de peticiones en memoria mediante ventana deslizante por clave."""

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

    def check_and_consume(self, key: str) -> tuple[bool, int]:
        """Comprueba si la clave tiene cuota disponible y registra la peticion si procede."""
        if self._max_requests <= 0 or self._window_seconds <= 0:
            return True, 0

        now = self._clock()
        cutoff = now - self._window_seconds
        bucket = self._buckets.setdefault(key, deque())

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self._max_requests:
            retry_after = max(1, math.ceil(bucket[0] + self._window_seconds - now))
            return False, retry_after

        bucket.append(now)
        return True, 0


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


def _extract_client_ip(request: Request) -> str:
    peer_host = request.client.host if request.client else ""
    if peer_host in _TRUSTED_PROXY_HOSTS:
        forwarded_for = request.headers.get("x-forwarded-for", "")
        if forwarded_for:
            first_hop = forwarded_for.split(",")[0].strip()
            if first_hop:
                return first_hop
    return peer_host or "unknown"


def _format_sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _friendly_error_message(exc: Exception) -> str:
    if isinstance(exc, OllamaConnectionError):
        return "No se pudo conectar con Ollama. Comprueba que el servicio local este activo."
    if isinstance(exc, OllamaTimeoutError):
        return "Tiempo de espera agotado al consultar Ollama. Intenta de nuevo en unos momentos."
    if isinstance(exc, OllamaError):
        return "Ollama devolvio un error al generar la respuesta."
    return "Error interno inesperado al generar la respuesta."


async def _default_ollama_health_check(base_url: str) -> bool:
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    async with httpx.AsyncClient(timeout=1.0) as client:
        response = await client.get(tags_url)
    return response.status_code == 200


async def _iter_stream_chunks(stream: Iterable[str] | AsyncIterable[str]) -> AsyncIterator[str]:
    if isinstance(stream, AsyncIterable):
        async for chunk in stream:
            yield chunk
        return
    async for chunk in iterate_in_threadpool(stream):
        yield chunk


def create_app(
    *,
    style_profile: dict[str, Any] | None = None,
    few_shot_messages: list[dict[str, str]] | None = None,
    chat_streamer: Callable[[list[dict[str, str]]], Iterable[str] | AsyncIterable[str]] | None = None,
    ollama_health_check: Callable[[], bool | Awaitable[bool]] | None = None,
    cors_origins: Sequence[str] | None = None,
    rate_limit_max_requests: int | None = None,
    rate_limit_window_seconds: float | None = None,
    lock_timeout_seconds: float | None = None,
    clock: Callable[[], float] | None = None,
    model_name: str | None = None,
) -> FastAPI:
    """Construye la aplicacion FastAPI con dependencias inyectables para local y tests."""
    resolved_model = model_name or os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL
    resolved_ollama_url = os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_URL
    resolved_style = load_style_profile() if style_profile is None else style_profile
    resolved_few_shot = (
        select_few_shot_examples() if few_shot_messages is None else few_shot_messages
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

    active_streamer = chat_streamer or (
        lambda msgs: stream_ollama_chat(msgs, model=resolved_model, base_url=resolved_ollama_url)
    )
    active_health_check = ollama_health_check or (
        lambda: _default_ollama_health_check(resolved_ollama_url)
    )

    inference_lock = asyncio.Lock()
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=resolved_rate_max,
        window_seconds=resolved_rate_window,
        clock=clock or time.monotonic,
    )

    application = FastAPI(title="Chatbot Amigo API", version="0.1.0")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_cors,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "ngrok-skip-browser-warning"],
    )

    @application.get("/health")
    async def health() -> dict[str, Any]:
        """Informa el estado del servidor local, modelo y disponibilidad de Ollama."""
        ollama_ok = False
        try:
            result = active_health_check()
            if inspect.isawaitable(result):
                ollama_ok = bool(await result)
            else:
                ollama_ok = bool(result)
        except Exception:
            ollama_ok = False

        return {
            "status": "ok",
            "model": resolved_model,
            "busy": inference_lock.locked(),
            "ollama_ok": ollama_ok,
        }

    @application.post("/chat")
    async def chat(payload: ChatRequest, request: Request) -> StreamingResponse:
        """Procesa un turno de chat en streaming SSE protegiendo RAM y cuota con Lock=1 y rate limit."""
        client_ip = _extract_client_ip(request)
        allowed, retry_after = rate_limiter.check_and_consume(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Demasiadas peticiones. Espera un momento antes de volver a intentarlo.",
                headers={"Retry-After": str(retry_after)},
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
            ) from exc

        async def event_stream() -> AsyncIterator[str]:
            try:
                stream = active_streamer(messages)
                async for chunk in _iter_stream_chunks(stream):
                    if chunk:
                        yield _format_sse_event("token", {"content": chunk})
                yield _format_sse_event("done", {"done": True})
            except Exception as exc:
                yield _format_sse_event("error", {"error": _friendly_error_message(exc)})
            finally:
                inference_lock.release()

        try:
            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )
        except Exception:
            inference_lock.release()
            raise

    return application


app = create_app()
