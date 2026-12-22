"""Tests unitarios para src/server.py usando FastAPI y motor Ollama mockeado."""

import asyncio
import json
import threading
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

import src.server as server_module
from src.persona_chat import (
    DEFAULT_MAX_HISTORY,
    OllamaConnectionError,
    OllamaTimeoutError,
)
from src.server import SlidingWindowRateLimiter, create_app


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
            body = resp.json()
            assert isinstance(body.get("error"), str)
            assert body.get("code") == "invalid"
            assert "detail" not in body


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
    assert "ruta_privada" not in msgs[0]["content"]
    assert msgs[1:3] == synthetic_few_shot

    expected_tail = long_history[-DEFAULT_MAX_HISTORY:]
    assert msgs[3:-1] == expected_tail
    assert msgs[-1] == {"role": "user", "content": "pregunta final"}


def test_chat_handles_ollama_errors_cleanly() -> None:
    """Los errores de Ollama emiten evento error seguro sin exponer rutas internas ni trazas."""

    def _conn_error_streamer(_messages: list[dict[str, str]]):
        yield "inicio "
        raise OllamaConnectionError(r"Fallo interno en D:\ruta_privada\chats_processed")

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
    assert events[-1]["data"]["code"] == "unavailable"
    assert "ollama" not in err_msg.lower()
    assert "servicio local" not in err_msg.lower()
    assert "ruta_privada" not in err_msg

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
    assert events[-1]["data"]["code"] == "timeout"
    assert "ollama" not in events[-1]["data"]["error"].lower()


def test_chat_serializes_concurrent_requests_with_lock_and_times_out() -> None:
    """asyncio.Lock garantiza concurrencia=1, libera tras errores y devuelve 503 si vence el timeout."""

    async def _run_scenario() -> None:
        active = 0
        max_active = 0
        should_fail = False
        first_in_flight = threading.Event()
        release_in_flight = threading.Event()
        use_barrier = True

        def _slow_sync_streamer(messages: list[dict[str, str]]):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            try:
                if should_fail:
                    raise OllamaConnectionError("error simulado")
                if use_barrier:
                    first_in_flight.set()
                    release_in_flight.wait(timeout=2.0)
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
            t1 = asyncio.create_task(client.post("/chat", json={"message": "uno"}))
            while not first_in_flight.is_set():
                await asyncio.sleep(0)
            t2 = asyncio.create_task(client.post("/chat", json={"message": "dos"}))
            await asyncio.sleep(0)
            release_in_flight.set()
            r1, r2 = await asyncio.gather(t1, t2)
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert max_active == 1

            use_barrier = False

            should_fail = True
            r_err = await client.post("/chat", json={"message": "fallo"})
            assert r_err.status_code == 200
            assert _parse_sse_events(r_err.text)[-1]["event"] == "error"

            should_fail = False
            r_ok = await client.post("/chat", json={"message": "despues"})
            assert r_ok.status_code == 200
            assert _parse_sse_events(r_ok.text)[0]["data"] == {"content": "eco:despues"}

        # Ahora probamos timeout cuando el lock sigue ocupado usando eventos deterministicos
        entered_first = threading.Event()
        release_first = threading.Event()

        def _blocking_streamer(_messages: list[dict[str, str]]):
            entered_first.set()
            release_first.wait(timeout=2.0)
            yield "lento"

        app_short_timeout = create_app(
            style_profile={},
            few_shot_messages=[],
            chat_streamer=_blocking_streamer,
            lock_timeout_seconds=0.05,
        )
        transport_short = httpx.ASGITransport(app=app_short_timeout)
        async with httpx.AsyncClient(transport=transport_short, base_url="http://test") as client:
            first_task = asyncio.create_task(client.post("/chat", json={"message": "primero"}))
            while not entered_first.is_set():
                await asyncio.sleep(0)

            second_resp = await client.post("/chat", json={"message": "segundo"})
            release_first.set()
            first_resp = await first_task

            assert first_resp.status_code == 200
            assert second_resp.status_code == 503
            assert second_resp.json()["code"] == "busy"
            assert int(second_resp.headers["retry-after"]) >= 1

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
        trusted_proxy_hosts={"testclient"},
    )

    ip_a = {"X-Forwarded-For": "203.0.113.10"}
    ip_b = {"X-Forwarded-For": "203.0.113.20"}

    with TestClient(app) as client:
        assert client.post("/chat", json={"message": "1"}, headers=ip_a).status_code == 200
        assert client.post("/chat", json={"message": "2"}, headers=ip_a).status_code == 200

        blocked = client.post("/chat", json={"message": "3"}, headers=ip_a)
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) >= 1
        assert blocked.json()["code"] == "rate_limited"

        # Otra IP no se ve afectada
        assert client.post("/chat", json={"message": "1"}, headers=ip_b).status_code == 200

        # /health no consume ni queda bloqueado por rate limit
        assert client.get("/health", headers=ip_a).status_code == 200

        # Al avanzar la ventana temporal vuelve a permitir peticiones
        now[0] += 61.0
        assert client.post("/chat", json={"message": "4"}, headers=ip_a).status_code == 200


def test_server_module_has_no_eager_app_on_import() -> None:
    """Importar src.server no debe instanciar app ni leer archivos reales en tiempo de import."""
    assert not hasattr(server_module, "app")


def test_lock_released_when_client_disconnects_before_stream_starts() -> None:
    """C1: Si la respuesta se cancela antes de arrancar el generador, el lock debe quedar libre."""
    streamer_started = False

    def _never_started(_msgs: list[dict[str, str]]):
        nonlocal streamer_started
        streamer_started = True
        yield "ok"

    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=_never_started,
        lock_timeout_seconds=0.1,
    )

    async def _scenario() -> None:
        body_bytes = json.dumps({"message": "hola"}).encode("utf-8")
        sent_body = False

        async def receive() -> dict[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                raise asyncio.CancelledError()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/chat",
            "raw_path": b"/chat",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body_bytes)).encode("ascii")),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }

        with pytest.raises(asyncio.CancelledError):
            await app(scope, receive, send)

        assert streamer_started is False

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            health = await client.get("/health")
            assert health.json()["busy"] is False
            ok_resp = await client.post("/chat", json={"message": "siguiente"})
            assert ok_resp.status_code == 200

    asyncio.run(_scenario())


def test_sync_generator_closed_and_lock_released_on_midstream_abort() -> None:
    """A7: Abortar a mitad de stream invoca generator.close() y deja busy=False."""
    closed_event = threading.Event()
    first_yielded = threading.Event()

    def _abortable_gen(_msgs: list[dict[str, str]]):
        try:
            first_yielded.set()
            yield "parte1"
            yield "parte2"
            yield "parte3"
        finally:
            closed_event.set()

    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=_abortable_gen,
        lock_timeout_seconds=0.1,
    )

    async def _scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            async with client.stream("POST", "/chat", json={"message": "hola"}) as resp:
                assert resp.status_code == 200
                lines_iter = resp.aiter_lines()
                first_line = await lines_iter.__anext__()
                assert "token" in first_line
            assert closed_event.is_set()
            health = await client.get("/health")
            assert health.json()["busy"] is False

    asyncio.run(_scenario())


def test_chat_rejects_oversized_history_items_and_request_body() -> None:
    """A1: Limita longitud de content en historial, numero de items y tamano total del cuerpo."""
    app_default = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
    )

    with TestClient(app_default) as client:
        too_long_item = client.post(
            "/chat",
            json={"message": "hola", "history": [{"role": "user", "content": "a" * 2001}]},
        )
        assert too_long_item.status_code == 422
        assert too_long_item.json()["code"] == "invalid"

        too_many_items = client.post(
            "/chat",
            json={
                "message": "hola",
                "history": [{"role": "user", "content": "x"} for _ in range(51)],
            },
        )
        assert too_many_items.status_code == 422
        assert too_many_items.json()["code"] == "invalid"

    app_small = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
        max_body_bytes=512,
    )
    with TestClient(app_small) as client:
        oversized_body = client.post(
            "/chat",
            content=json.dumps({"message": "a" * 600}),
            headers={"Content-Type": "application/json"},
        )
        assert oversized_body.status_code == 413
        assert oversized_body.json()["code"] == "invalid"

        # Tambien bloquea cuerpos chunked sin cabecera Content-Length
        def _chunked_body():
            yield b'{"message":"'
            yield b"a" * 600
            yield b'"}'

        chunked_oversized = client.post(
            "/chat",
            content=_chunked_body(),
            headers={"Content-Type": "application/json"},
        )
        assert chunked_oversized.status_code == 413
        assert chunked_oversized.json()["code"] == "invalid"


def test_rate_limit_validates_ip_uses_rightmost_xff_groups_ipv6_and_purges_buckets() -> None:
    """A4/B1: testclient no es confiable por defecto; XFF usa ultimo salto valido, agrupa IPv6 /64 y purga buckets."""
    now = [100.0]

    # Sin trusted_proxy_hosts={"testclient"}, XFF debe ignorarse
    app_default_trust = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
        rate_limit_max_requests=1,
        rate_limit_window_seconds=60.0,
        clock=lambda: now[0],
    )
    with TestClient(app_default_trust) as client:
        assert client.post("/chat", json={"message": "1"}, headers={"X-Forwarded-For": "198.51.100.1"}).status_code == 200
        # Mismo peer "testclient" aunque cambie XFF, porque testclient ya no es proxy de confianza por defecto
        assert client.post("/chat", json={"message": "2"}, headers={"X-Forwarded-For": "198.51.100.2"}).status_code == 429

    # Con proxy de confianza configurado, usa ultimo salto valido (añadido por ngrok), agrupa IPv6 /64 y rechaza basura
    app_proxy = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
        rate_limit_max_requests=1,
        rate_limit_window_seconds=60.0,
        clock=lambda: now[0],
        trusted_proxy_hosts={"testclient"},
    )
    with TestClient(app_proxy) as client:
        # El atacante intenta falsificar el primer salto, pero ngrok añade 203.0.113.50 al final
        assert client.post("/chat", json={"message": "1"}, headers={"X-Forwarded-For": "198.51.100.1, 203.0.113.50"}).status_code == 200
        assert client.post("/chat", json={"message": "2"}, headers={"X-Forwarded-For": "198.51.100.2, 203.0.113.50"}).status_code == 429

        # IPv6 en el mismo /64 comparte cuota
        assert client.post("/chat", json={"message": "1"}, headers={"X-Forwarded-For": "2001:db8:abcd:1::1"}).status_code == 200
        assert client.post("/chat", json={"message": "2"}, headers={"X-Forwarded-For": "2001:db8:abcd:1::99"}).status_code == 429

        # XFF invalido cae al peer sin romper
        assert client.post("/chat", json={"message": "1"}, headers={"X-Forwarded-For": "basura-no-ip"}).status_code == 200

    # Purga de buckets expirados en SlidingWindowRateLimiter
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0, clock=lambda: now[0])
    assert limiter.check_and_consume("203.0.113.1")[0] is True
    assert limiter.check_and_consume("203.0.113.2")[0] is True
    assert len(limiter._buckets) == 2
    now[0] += 11.0
    assert limiter.check_and_consume("203.0.113.3")[0] is True
    assert list(limiter._buckets.keys()) == ["203.0.113.3"]


def test_cors_exposes_retry_after_and_unifies_error_responses_including_500() -> None:
    """M2: CORS expone Retry-After y envuelve errores 422/429/500 con formato unico {error, code}."""
    allowed_origin = "https://mi-usuario.github.io"
    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _msgs: iter(["ok"]),
        cors_origins=[allowed_origin],
        rate_limit_max_requests=1,
        rate_limit_window_seconds=60.0,
    )

    @app.get("/boom")
    async def _boom() -> dict[str, str]:
        raise RuntimeError("fallo secreto interno")

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post("/chat", json={"message": "1"}, headers={"Origin": allowed_origin}).status_code == 200
        limited = client.post("/chat", json={"message": "2"}, headers={"Origin": allowed_origin})
        assert limited.status_code == 429
        assert limited.headers.get("access-control-allow-origin") == allowed_origin
        expose = limited.headers.get("access-control-expose-headers", "").lower()
        assert "retry-after" in expose
        assert limited.json()["code"] == "rate_limited"

        boom_resp = client.get("/boom", headers={"Origin": allowed_origin})
        assert boom_resp.status_code == 500
        assert boom_resp.headers.get("access-control-allow-origin") == allowed_origin
        boom_body = boom_resp.json()
        assert boom_body["code"] == "internal"
        assert "fallo secreto" not in boom_body["error"]


def test_health_caches_checks_and_stays_ok_when_busy_after_recent_ok() -> None:
    """M4: /health cachea por ~5s y no marca ollama_ok=False si esta busy tras un OK reciente."""
    now = [100.0]
    calls = 0
    health_result = True
    entered = threading.Event()
    release = threading.Event()

    def _health_check() -> bool:
        nonlocal calls
        calls += 1
        return health_result

    def _busy_streamer(_msgs: list[dict[str, str]]):
        entered.set()
        release.wait(timeout=2.0)
        yield "listo"

    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=_busy_streamer,
        ollama_health_check=_health_check,
        health_cache_ttl_seconds=5.0,
        clock=lambda: now[0],
    )

    async def _scenario() -> None:
        nonlocal health_result
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.get("/health")
            r2 = await client.get("/health")
            assert r1.json()["ollama_ok"] is True
            assert r2.json()["ollama_ok"] is True
            assert calls == 1

            now[0] += 6.0
            task = asyncio.create_task(client.post("/chat", json={"message": "hola"}))
            while not entered.is_set():
                await asyncio.sleep(0)

            health_result = False
            r_busy = await client.get("/health")
            assert r_busy.json()["busy"] is True
            assert r_busy.json()["ollama_ok"] is True

            release.set()
            await task

    asyncio.run(_scenario())


def test_docs_disabled_by_default_and_can_be_enabled_explicitly() -> None:
    """M3: /docs, /redoc y /openapi.json estan desactivados por defecto en produccion."""
    app_prod = create_app(style_profile={}, few_shot_messages=[], chat_streamer=lambda _m: iter(["ok"]))
    with TestClient(app_prod) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

    app_dev = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _m: iter(["ok"]),
        enable_docs=True,
    )
    with TestClient(app_dev) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_optional_shared_auth_token_protects_chat_only_and_supports_cors() -> None:
    """M1/M8: Si API_AUTH_TOKEN esta configurado, /chat exige Bearer o X-API-Token y permite preflight CORS."""
    allowed_origin = "https://mi-usuario.github.io"
    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _m: iter(["ok"]),
        ollama_health_check=lambda: True,
        cors_origins=[allowed_origin],
        auth_token="secreto-compartido-test",
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        preflight = client.options(
            "/chat",
            headers={
                "Origin": allowed_origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,authorization,x-api-token,ngrok-skip-browser-warning",
            },
        )
        assert preflight.status_code == 200
        allow_headers = preflight.headers.get("access-control-allow-headers", "").lower()
        assert "authorization" in allow_headers
        assert "x-api-token" in allow_headers

        missing = client.post("/chat", json={"message": "hola"}, headers={"Origin": allowed_origin})
        assert missing.status_code == 401
        assert missing.json()["code"] == "unauthorized"
        assert missing.headers.get("access-control-allow-origin") == allowed_origin

        wrong = client.post(
            "/chat",
            json={"message": "hola"},
            headers={"Origin": allowed_origin, "Authorization": "Bearer incorrecto"},
        )
        assert wrong.status_code == 401
        assert wrong.json()["code"] == "unauthorized"

        ok_bearer = client.post(
            "/chat",
            json={"message": "hola"},
            headers={"Origin": allowed_origin, "Authorization": "Bearer secreto-compartido-test"},
        )
        assert ok_bearer.status_code == 200

        ok_header = client.post(
            "/chat",
            json={"message": "hola"},
            headers={"Origin": allowed_origin, "X-API-Token": "secreto-compartido-test"},
        )
        assert ok_header.status_code == 200


def test_global_daily_and_monthly_quotas_enforce_429_and_reset() -> None:
    """M1: Cuota global diaria y mensual devuelve 429 quota_exceeded con Retry-After sin gastar cupo si falla auth."""
    now = [1000.0]
    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _m: iter(["ok"]),
        rate_limit_max_requests=100,
        rate_limit_window_seconds=60.0,
        global_daily_max_requests=2,
        global_monthly_max_requests=3,
        auth_token="token-valido",
        clock=lambda: now[0],
        trusted_proxy_hosts={"testclient"},
    )

    with TestClient(app) as client:
        # Peticiones sin token valido no consumen cuota global
        assert client.post("/chat", json={"message": "intruso"}).status_code == 401

        h_ip1 = {"X-Forwarded-For": "203.0.113.1", "X-API-Token": "token-valido"}
        h_ip2 = {"X-Forwarded-For": "203.0.113.2", "X-API-Token": "token-valido"}
        h_ip3 = {"X-Forwarded-For": "203.0.113.3", "X-API-Token": "token-valido"}

        assert client.post("/chat", json={"message": "1"}, headers=h_ip1).status_code == 200
        assert client.post("/chat", json={"message": "2"}, headers=h_ip2).status_code == 200

        # Tercera peticion desde otra IP choca contra cuota global diaria=2
        daily_blocked = client.post("/chat", json={"message": "3"}, headers=h_ip3)
        assert daily_blocked.status_code == 429
        assert daily_blocked.json()["code"] == "quota_exceeded"
        assert int(daily_blocked.headers["retry-after"]) >= 1

        # Al pasar >24h se libera la cuota diaria y entra la 3a del mes
        now[0] += 86401.0
        assert client.post("/chat", json={"message": "3"}, headers=h_ip3).status_code == 200

        # Avanzamos otro dia: la cuota diaria esta libre, pero la mensual=3 sigue agotada
        now[0] += 86401.0
        monthly_blocked = client.post("/chat", json={"message": "4"}, headers=h_ip1)
        assert monthly_blocked.status_code == 429
        assert monthly_blocked.json()["code"] == "quota_exceeded"

        # Al superar los 30 dias desde el primer consumo, vuelve a estar disponible
        now[0] += 30 * 86400.0
        assert client.post("/chat", json={"message": "5"}, headers=h_ip1).status_code == 200


def test_chat_sse_sanitizes_leaked_pii_and_placeholders_in_stream() -> None:
    """M3: El endpoint /chat filtra PII y placeholders aunque vengan divididos entre tokens SSE."""
    app = create_app(
        style_profile={},
        few_shot_messages=[],
        chat_streamer=lambda _m: iter(["llamo al 612 ", "345 678 o escribe a [EMA", "IL]"]),
    )
    with TestClient(app) as client:
        resp = client.post("/chat", json={"message": "hola"})

    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)
    full_text = "".join(ev["data"]["content"] for ev in events if ev["event"] == "token")
    assert "612 345 678" not in full_text
    assert "[EMAIL]" not in full_text
    assert "llamo al" in full_text
