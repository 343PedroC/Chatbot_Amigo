"""Tests de estructura, seguridad y logica JS para el Modulo 4 (Frontend web L.I.C.H)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
INDEX_HTML = WEB_DIR / "index.html"
STYLES_CSS = WEB_DIR / "styles.css"
SSE_JS = WEB_DIR / "sse.js"
APP_JS = WEB_DIR / "app.js"


def _run_node_script(script: str) -> dict:
    node_bin = shutil.which("node")
    assert node_bin is not None, "Se requiere Node.js para validar la logica JS del frontend."
    result = subprocess.run(
        [node_bin, "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, f"Fallo ejecucion Node:\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
    return json.loads(result.stdout)


def test_web_files_exist() -> None:
    """Los archivos base del frontend sin build deben existir en web/."""
    for path in (INDEX_HTML, STYLES_CSS, SSE_JS, APP_JS):
        assert path.is_file(), f"Falta archivo obligatorio del frontend: {path.relative_to(ROOT)}"


def test_html_structure_and_brand_title() -> None:
    """index.html debe ser responsive, accesible y mostrar el titulo L.I.C.H."""
    html = INDEX_HTML.read_text(encoding="utf-8")

    assert "<!doctype html>" in html.lower()
    assert 'name="viewport"' in html
    assert "L.I.C.H" in html
    assert 'aria-live="polite"' in html
    assert "<form" in html
    assert "<textarea" in html
    assert 'src="./sse.js"' in html
    assert 'src="./app.js"' in html
    assert 'href="./styles.css"' in html


def test_css_supports_mobile_and_color_schemes() -> None:
    """styles.css debe contemplar viewport movil y esquemas claro/oscuro."""
    css = STYLES_CSS.read_text(encoding="utf-8")

    assert "100dvh" in css
    assert "prefers-color-scheme" in css
    assert "@media" in css


def test_no_hardcoded_tunnel_urls_or_secrets_in_web() -> None:
    """Ningun archivo en web/ debe hardcodear URLs de ngrok ni tokens privados."""
    forbidden_patterns = (
        re.compile(r"ngrok-free\.app", re.IGNORECASE),
        re.compile(r"ngrok\.io", re.IGNORECASE),
        re.compile(r"ngrok\.app", re.IGNORECASE),
        re.compile(r"https?://localhost:11434", re.IGNORECASE),
        re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}"),
    )

    for path in WEB_DIR.rglob("*"):
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        for pattern in forbidden_patterns:
            assert not pattern.search(content), (
                f"Patron prohibido ({pattern.pattern}) encontrado en {path.relative_to(ROOT)}"
            )


def test_xss_safe_dom_and_required_transport_patterns() -> None:
    """El codigo JS debe evitar sinks XSS y cubrir ngrok, AbortController, Retry-After y storage."""
    combined_js = "\n".join(
        path.read_text(encoding="utf-8") for path in (SSE_JS, APP_JS)
    )
    html = INDEX_HTML.read_text(encoding="utf-8")

    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert unsafe not in combined_js, f"Uso inseguro de '{unsafe}' encontrado en web/"
        assert unsafe not in html, f"Uso inseguro de '{unsafe}' encontrado en index.html"

    assert "textContent" in combined_js
    assert "ngrok-skip-browser-warning" in combined_js
    assert "AbortController" in combined_js
    assert "Retry-After" in combined_js
    assert "replaceState" in combined_js
    assert "localStorage" in combined_js
    assert "sessionStorage" in combined_js
    assert "visibilitychange" in combined_js


def test_js_syntax_valid_in_node() -> None:
    """sse.js y app.js deben tener sintaxis JavaScript valida."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "Se requiere Node.js para comprobar sintaxis JS."
    for path in (SSE_JS, APP_JS):
        res = subprocess.run(
            [node_bin, "--check", str(path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"Error de sintaxis en {path.name}: {res.stderr}"


def test_sse_parser_handles_split_chunks_crlf_and_events() -> None:
    """El parser SSE debe reconstruir eventos partidos entre chunks, CRLF, token, done y error."""
    script = r"""
const core = require('./web/sse.js');
const parser = core.createSseParser();

const chunks = [
  'event: token\r\ndata: {"content": "Ho',
  'la "}\r\n\r\n: keepalive\n\nevent: token\ndata: {"content": "mundo"}\n\n',
  'event: error\ndata: {"error": "Fallo", "code": "timeout"}\n\n',
  'event: done\ndata: {"done": true}\n\n',
];

const events = [];
for (const chunk of chunks) {
  events.push(...parser.feed(chunk));
}
events.push(...parser.finish());

console.log(JSON.stringify({ events }));
"""
    data = _run_node_script(script)
    assert data["events"] == [
        {"event": "token", "data": {"content": "Hola "}},
        {"event": "token", "data": {"content": "mundo"}},
        {"event": "error", "data": {"error": "Fallo", "code": "timeout"}},
        {"event": "done", "data": {"done": True}},
    ]


def test_sse_parser_supports_multiline_data() -> None:
    """El parser SSE debe unir multiples lineas data: dentro del mismo frame."""
    script = r"""
const core = require('./web/sse.js');
const parser = core.createSseParser();
const events = parser.feed('event: token\ndata: {"content":\ndata: "ok"}\n\n');
events.push(...parser.finish());
console.log(JSON.stringify({ events }));
"""
    data = _run_node_script(script)
    assert data["events"] == [{"event": "token", "data": {"content": "ok"}}]


def test_hash_api_extraction_validation_and_cleaning() -> None:
    """extractApiUrlFromHash debe aceptar http/https, limpiar #api= y rechazar esquemas inseguros."""
    script = r"""
const core = require('./web/sse.js');
const valid = core.extractApiUrlFromHash('#api=https%3A%2F%2Fdemo.example.com%2F');
const withOther = core.extractApiUrlFromHash('#foo=1&api=http://127.0.0.1:8000/');
const xss = core.extractApiUrlFromHash('#api=javascript:alert(1)');
const creds = core.extractApiUrlFromHash('#api=https://user:pass@example.com');
const absent = core.extractApiUrlFromHash('#section=chat');
console.log(JSON.stringify({ valid, withOther, xss, creds, absent }));
"""
    data = _run_node_script(script)
    assert data["valid"] == {
        "found": True,
        "apiUrl": "https://demo.example.com",
        "cleanedHash": "",
    }
    assert data["withOther"] == {
        "found": True,
        "apiUrl": "http://127.0.0.1:8000",
        "cleanedHash": "#foo=1",
    }
    assert data["xss"] == {
        "found": True,
        "apiUrl": None,
        "cleanedHash": "",
    }
    assert data["creds"] == {
        "found": True,
        "apiUrl": None,
        "cleanedHash": "",
    }
    assert data["absent"] == {
        "found": False,
        "apiUrl": None,
        "cleanedHash": "#section=chat",
    }


def test_history_trimming_and_retry_after_and_health_classification() -> None:
    """Valida recorte de historial a 8 turnos, Retry-After y clasificacion de /health."""
    script = r"""
const core = require('./web/sse.js');

const longHistory = [];
for (let i = 0; i < 12; i += 1) {
  longHistory.push({ role: i % 2 === 0 ? 'user' : 'assistant', content: `msg-${i}` });
}
longHistory.push({ role: 'system', content: 'ignored' });
longHistory.push({ role: 'user', content: '   ' });

const trimmed = core.trimHistory(longHistory, 8);
const retryValid = core.parseRetryAfterSeconds('15', 5);
const retryInvalid = core.parseRetryAfterSeconds('abc', 5);
const retryZero = core.parseRetryAfterSeconds('0', 5);

const states = {
  unconfigured: core.classifyHealthState(null, false, false),
  offline: core.classifyHealthState(null, true, true),
  busy: core.classifyHealthState({ status: 'ok', busy: true, ollama_ok: true, model: 'qwen3.5:4b' }, true, false),
  ollamaDown: core.classifyHealthState({ status: 'ok', busy: false, ollama_ok: false, model: 'qwen3.5:4b' }, true, false),
  online: core.classifyHealthState({ status: 'ok', busy: false, ollama_ok: true, model: 'qwen3.5:4b' }, true, false),
};

console.log(JSON.stringify({ trimmed, retryValid, retryInvalid, retryZero, states }));
"""
    data = _run_node_script(script)
    assert len(data["trimmed"]) == 8
    assert data["trimmed"][0]["content"] == "msg-4"
    assert data["trimmed"][-1]["content"] == "msg-11"
    assert data["retryValid"] == 15
    assert data["retryInvalid"] == 5
    assert data["retryZero"] == 1
    assert data["states"]["unconfigured"]["state"] == "unconfigured"
    assert data["states"]["offline"]["state"] == "offline"
    assert data["states"]["busy"]["state"] == "busy"
    assert data["states"]["ollamaDown"]["state"] == "ollama_down"
    assert data["states"]["online"]["state"] == "online"
    assert data["states"]["online"]["canSend"] is True
    assert data["states"]["busy"]["canSend"] is False
