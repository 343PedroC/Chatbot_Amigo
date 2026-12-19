"""Tests unitarios para src/server.py usando FastAPI y motor Ollama mockeado."""

import asyncio
import json
import time
from typing import Any

from fastapi.testclient import TestClient
import httpx

from src.persona_chat import (
    DEFAULT_MAX_HISTORY,
    OllamaConnectionError,
    OllamaTimeoutError,
)
from src.server import create_app


def _parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    """Parsea una respuesta text/event-stream en una lista de eventos {event, data}."""
    events: list[dict[str, Any]] = []
    normalized = raw_text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        raw_data = "\n".join(data_lines)
        parsed_data = json.loads(raw_data) if raw_data else None
        events.append({"event": event_name, "data": parsed_data})
    return events


def test_health_reports_status_and_ollama_availability() -> None:
    """GET /health informa estado del servidor, modelo, ocupacion y disponibilidad de Ollama."""
    app_up = create_app(
        style_profile={},
        few_shot_messages=[],
        model_name="qwen3.5:4b",
        ollama_health_check=lambda: True,
    )
    with TestClient(app_up) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model"] == "qwen3.5:4b"
        assert body["busy"] is False
        assert body["ollama_ok"] is True

    app_down = create_app(
        style_profile={},
        few_shot_messages=[],
        ollama_health_check=lambda: False,
    )
    with TestClient(app_down) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["ollama_ok"] is False

    def _failing_check() -> bool:
        raise RuntimeError("fallo inesperado")

    app_error = create_app(
        style_profile={},
        few_shot_messages=[],
        ollama_health_check=_failing_check,
    )
    with TestClient(app_error) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["ollama_ok"] is False


def test_chat_rejects_empty_or_invalid_payload() -> None:
    """POST /chat valida el payload con Pydantic y devuelve 422 ante entradas invalidas."""
    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
    )
    invalid_payloads = [
        {},
        {"message": ""},
        {"message": "   \n\t  "},
        {"message": "x" * 2001},
        {"message": "hola", "history": [{"role": "system", "content": "hack"}]},
        {"message": "hola", "history": "no-es-lista"},
    ]

    with TestClient(app) as client:
        for payload in invalid_payloads:
            resp = client.post("/chat", json=payload)
            assert resp.status_code == 422, f"Se esperaba 422 para payload: {payload}"


def test_chat_streams_sse_tokens_and_done_event() -> None:
    """POST /chat entrega streaming SSE valido preservando saltos de linea en JSON."""
    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["hola ", "que tal\n", "todo bien?"]),
    )

    with TestClient(app) as client:
        resp = client.post("/chat", json={"message": "ey"})

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert "no-cache" in resp.headers.get("cache-control", "").lower()
    assert resp.headers.get("x-accel-buffering", "").lower() == "no"

    events = _parse_sse_events(resp.text)
    assert events == [
        {"event": "token", "data": {"content": "hola "}},
        {"event": "token", "data": {"content": "que tal\n"}},
        {"event": "token", "data": {"content": "todo bien?"}},
        {"event": "done", "data": {"done": True}},
    ]


def test_chat_builds_prompt_with_trimmed_history_and_no_pii() -> None:
    """Delegar en build_chat_messages recorta historial a DEFAULT_MAX_HISTORY e incluye few-shot."""
    captured_messages: list[list[dict[str, str]]] = []
    synthetic_profile = {"lowercase_start_ratio": 0.9, "avg_words_per_turn": 5}
    synthetic_few_shot = [
        {"role": "user", "content": "que haces"},
        {"role": "assistant", "content": "aqui de chill"},
    ]

    def _fake_streamer(messages: list[dict[str, str]]):
        captured_messages.append(messages)
        yield "listo"

    app = create_app(
        style_profile=synthetic_profile,
        few_shot_messages=synthetic_few_shot,
        chat_streamer=_fake_streamer,
    )

    long_history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turno {i}"}
        for i in range(DEFAULT_MAX_HISTORY + 4)
    ]

    with TestClient(app) as client:
        resp = client.post("/chat", json={"message": "pregunta final", "history": long_history})

    assert resp.status_code == 200
    assert len(captured_messages) == 1
    msgs = captured_messages[0]

    assert msgs[0]["role"] == "system"
    assert "minuscula" in msgs[0]["content"].lower()
    assert "C:\\Users" not in msgs[0]["content"]
    assert msgs[1:3] == synthetic_few_shot

    expected_tail = long_history[-DEFAULT_MAX_HISTORY:]
    assert msgs[3:-1] == expected_tail
    assert msgs[-1] == {"role": "user", "content": "pregunta final"}


def test_chat_handles_ollama_errors_cleanly() -> None:
    """Los errores de Ollama emiten evento error seguro sin exponer rutas internas ni trazas."""

    def _conn_error_streamer(_messages: list[dict[str, str]]):
        yield "inicio "
        raise OllamaConnectionError(r"Fallo interno en C:\Users\privado\chats_processed")

    app_conn = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=_conn_error_streamer,
    )
    with TestClient(app_conn) as client:
        resp = client.post("/chat", json={"message": "hola"})

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    assert events[0] == {"event": "token", "data": {"content": "inicio "}}
    assert events[-1]["event"] == "error"
    err_msg = events[-1]["data"]["error"]
    assert "ollama" in err_msg.lower() or "conectar" in err_msg.lower()
    assert "C:\\Users" not in err_msg

    def _timeout_streamer(_messages: list[dict[str, str]]):
        if False:
            yield ""
        raise OllamaTimeoutError("timeout")

    app_timeout = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=_timeout_streamer,
    )
    with TestClient(app_timeout) as client:
        resp = client.post("/chat", json={"message": "hola"})

    events = _parse_sse_events(resp.text)
    assert events[-1]["event"] == "error"
    assert "espera" in events[-1]["data"]["error"].lower() or "tiempo" in events[-1]["data"]["error"].lower()


def test_chat_serializes_concurrent_requests_with_lock_and_times_out() -> None:
    """asyncio.Lock garantiza concurrencia=1, libera tras errores y devuelve 503 si vence el timeout."""

    async def _run_scenario() -> None:
        active = 0
        max_active = 0
        should_fail = False

        def _slow_sync_streamer(messages: list[dict[str, str]]):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                if should_fail:
                    raise OllamaConnectionError("error simulado")
                time.sleep(0.08)
                yield f"eco:{messages[-1]['content']}"
            finally:
                active -= 1

        app = create_app(
            style_profile={},
            few_shot_messages=[],
            chat_streamer=_slow_sync_streamer,
            lock_timeout_seconds=2.0,
        )

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1, r2 = await asyncio.gather(
                client.post("/chat", json={"message": "uno"}),
                client.post("/chat", json={"message": "dos"}),
            )
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert max_active == 1

            should_fail = True
            r_err = await client.post("/chat", json={"message": "fallo"})
            assert r_err.status_code == 200
            assert _parse_sse_events(r_err.text)[-1]["event"] == "error"

            should_fail = False
            r_ok = await client.post("/chat", json={"message": "despues"})
            assert r_ok.status_code == 200
            assert _parse_sse_events(r_ok.text)[0]["data"] == {"content": "eco:despues"}

        # Ahora probamos timeout cuando el lock sigue ocupado
        def _very_slow_streamer(_messages: list[dict[str, str]]):
            time.sleep(0.25)
            yield "lento"

        app_short_timeout = create_app(
            style_profile={},
            few_shot_messages=[],
            chat_streamer=_very_slow_streamer,
            lock_timeout_seconds=0.05,
        )
        transport_short = httpx.ASGITransport(app=app_short_timeout)
        async with httpx.AsyncClient(transport=transport_short, base_url="http://test") as client:
            first_task = asyncio.create_task(client.post("/chat", json={"message": "primero"}))
            await asyncio.sleep(0.02)
            second_resp = await client.post("/chat", json={"message": "segundo"})
            first_resp = await first_task

            assert first_resp.status_code == 200
            assert second_resp.status_code == 503

    asyncio.run(_run_scenario())


def test_cors_allows_configured_origin_and_blocks_unknown() -> None:
    """CORS autoriza el origen de GitHub Pages y ngrok-skip-browser-warning; bloquea otros origenes."""
    allowed_origin = "https://mi-usuario.github.io"
    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
        cors_origins=[allowed_origin],
    )

    with TestClient(app) as client:
        preflight_ok = client.options(
            "/chat",
            headers={
                "Origin": allowed_origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,ngrok-skip-browser-warning",
            },
        )
        assert preflight_ok.status_code == 200
        assert preflight_ok.headers.get("access-control-allow-origin") == allowed_origin
        allowed_headers = preflight_ok.headers.get("access-control-allow-headers", "").lower()
        assert "ngrok-skip-browser-warning" in allowed_headers

        post_blocked = client.post(
            "/chat",
            json={"message": "hola"},
            headers={"Origin": "https://intruso.example"},
        )
        assert post_blocked.headers.get("access-control-allow-origin") != "https://intruso.example"


def test_rate_limit_blocks_excess_requests_per_ip_and_resets() -> None:
    """Rate limit por IP devuelve 429 con Retry-After, aisla por IP, excluye /health y expira."""
    now = [100.0]

    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
        ollama_health_check=lambda: True,
        rate_limit_max_requests=2,
        rate_limit_window_seconds=60.0,
        clock=lambda: now[0],
    )

    ip_a = {"X-Forwarded-For": "203.0.113.10"}
    ip_b = {"X-Forwarded-For": "203.0.113.20"}

    with TestClient(app) as client:
        assert client.post("/chat", json={"message": "1"}, headers=ip_a).status_code == 200
        assert client.post("/chat", json={"message": "2"}, headers=ip_a).status_code == 200

        blocked = client.post("/chat", json={"message": "3"}, headers=ip_a)
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) >= 1

        # Otra IP no se ve afectada
        assert client.post("/chat", json={"message": "1"}, headers=ip_b).status_code == 200

        # /health no consume ni queda bloqueado por rate limit
        assert client.get("/health", headers=ip_a).status_code == 200

        # Al avanzar la ventana temporal vuelve a permitir peticiones
        now[0] += 61.0
        assert client.post("/chat", json={"message": "4"}, headers=ip_a).status_code == 200
