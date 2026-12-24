"""Tests de despliegue, configuracion segura y verificacion /health para el Modulo 5."""

from __future__ import annotations

from pathlib import Path
import re

from fastapi.testclient import TestClient

from src.server import create_app

ROOT = Path(__file__).resolve().parent.parent
ENV_EXAMPLE = ROOT / ".env.example"
PAGES_WORKFLOW = ROOT / ".github" / "workflows" / "pages.yml"
SCRIPTS_DIR = ROOT / "scripts"
START_PS1 = SCRIPTS_DIR / "start_local.ps1"
CHECK_HEALTH_PS1 = SCRIPTS_DIR / "check_health.ps1"
STOP_PS1 = SCRIPTS_DIR / "stop_local.ps1"
START_BAT = SCRIPTS_DIR / "start_local.bat"
STOP_BAT = SCRIPTS_DIR / "stop_local.bat"
DEPLOY_DOC = ROOT / "docs" / "despliegue.md"

USER_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\Users\\|/home/[A-Za-z0-9_.-]+/|/Users/[A-Za-z0-9_.-]+/)",
    re.IGNORECASE,
)


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        assert "=" in line, f"Linea invalida en {path.name}: {raw_line}"
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def test_env_example_exists_with_safe_defaults() -> None:
    """Debe existir .env.example con variables de memoria, CORS, token y sin secretos reales."""
    assert ENV_EXAMPLE.is_file(), "Falta .env.example en la raiz del proyecto."
    env_vars = _parse_env_file(ENV_EXAMPLE)

    required_keys = {
        "OLLAMA_MODEL",
        "OLLAMA_BASE_URL",
        "OLLAMA_NUM_PARALLEL",
        "OLLAMA_MAX_LOADED_MODELS",
        "CORS_ORIGINS",
        "API_AUTH_TOKEN",
        "RATE_LIMIT_MAX_REQUESTS",
        "RATE_LIMIT_WINDOW_SECONDS",
        "GLOBAL_DAILY_MAX_REQUESTS",
        "GLOBAL_MONTHLY_MAX_REQUESTS",
        "NGROK_URL",
        "PAGES_BASE_URL",
        "LOCAL_HOST",
        "LOCAL_PORT",
    }
    missing = required_keys - set(env_vars)
    assert not missing, f"Faltan claves en .env.example: {sorted(missing)}"

    assert env_vars["OLLAMA_NUM_PARALLEL"] == "1"
    assert env_vars["OLLAMA_MAX_LOADED_MODELS"] == "1"
    assert env_vars["LOCAL_HOST"] == "127.0.0.1"
    assert env_vars["LOCAL_PORT"] == "8000"
    assert env_vars["API_AUTH_TOKEN"] == "", (
        ".env.example debe dejar API_AUTH_TOKEN vacio para no versionar tokens."
    )
    assert "tu-usuario.github.io" in env_vars["CORS_ORIGINS"]
    assert "tu-subdominio.ngrok-free.app" in env_vars["NGROK_URL"]


def test_github_pages_workflow_is_valid_and_scoped_to_web() -> None:
    """El workflow de GitHub Pages debe publicar solo web/ con permisos minimos."""
    assert PAGES_WORKFLOW.is_file(), "Falta .github/workflows/pages.yml."
    content = PAGES_WORKFLOW.read_text(encoding="utf-8")

    assert "pages: write" in content
    assert "id-token: write" in content
    assert "contents: read" in content
    assert "actions/checkout@v4" in content
    assert "actions/upload-pages-artifact@" in content
    assert "actions/deploy-pages@" in content
    assert re.search(r"path:\s*['\"]?(?:\./)?web['\"]?", content), (
        "upload-pages-artifact debe apuntar exclusivamente a ./web."
    )
    assert "data/" not in content
    assert ".env" not in content


def test_windows_launch_scripts_enforce_ram_limits_single_worker_ngrok_v3_and_token() -> None:
    """Los scripts locales deben coordinar Ollama, Uvicorn --workers 1, ngrok --url y token."""
    for script_path in (START_PS1, CHECK_HEALTH_PS1, STOP_PS1, START_BAT, STOP_BAT):
        assert script_path.is_file(), f"Falta script obligatorio: {script_path.relative_to(ROOT)}"

    start_ps1 = START_PS1.read_text(encoding="utf-8")
    check_ps1 = CHECK_HEALTH_PS1.read_text(encoding="utf-8")
    start_bat = START_BAT.read_text(encoding="utf-8")
    stop_bat = STOP_BAT.read_text(encoding="utf-8")

    # Limites de RAM para Ollama y 1 worker para FastAPI en 127.0.0.1
    assert "OLLAMA_NUM_PARALLEL" in start_ps1
    assert "OLLAMA_MAX_LOADED_MODELS" in start_ps1
    assert "src.server:create_app" in start_ps1
    assert "--factory" in start_ps1
    assert "--workers 1" in start_ps1
    assert "127.0.0.1" in start_ps1

    # Sintaxis ngrok CLI v3 (--url en lugar del obsoleto --domain)
    assert "--url" in start_ps1
    assert "--domain" not in start_ps1

    # Generacion/validacion obligatoria de API_AUTH_TOKEN y generacion de enlace #api=
    assert "API_AUTH_TOKEN" in start_ps1
    assert "#api=" in start_ps1

    # Verificacion de /health con cabecera anti-intersticial de ngrok
    assert "/health" in check_ps1
    assert "ngrok-skip-browser-warning" in check_ps1

    # Accesos directos .bat portables
    assert "%~dp0start_local.ps1" in start_bat
    assert "%~dp0stop_local.ps1" in stop_bat
    assert "ExecutionPolicy Bypass" in start_bat


def test_deploy_docs_and_scripts_contain_no_secrets_or_user_paths() -> None:
    """Ni docs ni scripts ni .env.example deben contener rutas locales ni secretos reales."""
    assert DEPLOY_DOC.is_file(), "Falta docs/despliegue.md."
    doc_text = DEPLOY_DOC.read_text(encoding="utf-8")
    assert "CORS_ORIGINS" in doc_text
    assert "API_AUTH_TOKEN" in doc_text
    assert "--url" in doc_text
    assert "/health" in doc_text

    real_ngrok_re = re.compile(
        r"https?://(?!tu-subdominio\.ngrok-free\.app)[a-z0-9-]+\.ngrok-free\.(?:app|dev)",
        re.IGNORECASE,
    )
    bearer_secret_re = re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}")

    files_to_audit = [ENV_EXAMPLE, PAGES_WORKFLOW, DEPLOY_DOC, START_PS1, CHECK_HEALTH_PS1, STOP_PS1, START_BAT, STOP_BAT]
    for path in files_to_audit:
        text = path.read_text(encoding="utf-8")
        assert not USER_PATH_RE.search(text), f"Ruta local de usuario encontrada en {path.relative_to(ROOT)}"
        assert not real_ngrok_re.search(text), f"Posible URL real de ngrok en {path.relative_to(ROOT)}"
        assert not bearer_secret_re.search(text), f"Posible secreto Bearer en {path.relative_to(ROOT)}"


def test_deploy_health_endpoint_cors_and_mandatory_token() -> None:
    """Verifica /health, CORS exacto de GitHub Pages y proteccion de /chat con token obligatorio."""
    pages_origin = "https://ejemplo-amigo.github.io"
    pages_origin_with_path = "https://ejemplo-amigo.github.io/Chatbot_Amigo"
    token = "token-despliegue-seguro-12345"

    app_ok = create_app(
        style_profile={},
        few_shot_messages=[],
        cors_origins=[pages_origin],
        auth_token=token,
        model_name="qwen3.5:4b",
        ollama_health_check=lambda: True,
        chat_streamer=lambda _msgs: iter(["hola"]),
    )

    with TestClient(app_ok) as client:
        # Preflight CORS desde origen exacto de GitHub Pages con cabecera ngrok
        preflight = client.options(
            "/health",
            headers={
                "Origin": pages_origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "ngrok-skip-browser-warning",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == pages_origin

        # /health permanece consultable para el indicador online/offline del frontend
        health_resp = client.get(
            "/health",
            headers={
                "Origin": pages_origin,
                "ngrok-skip-browser-warning": "true",
            },
        )
        assert health_resp.status_code == 200
        assert health_resp.headers.get("access-control-allow-origin") == pages_origin
        assert health_resp.json() == {
            "status": "ok",
            "model": "qwen3.5:4b",
            "busy": False,
            "ollama_ok": True,
        }

        # Un Origin con ruta no debe ser aceptado por CORS
        bad_origin_resp = client.get("/health", headers={"Origin": pages_origin_with_path})
        assert bad_origin_resp.headers.get("access-control-allow-origin") is None

        # /chat exige API_AUTH_TOKEN obligatorio
        unauth_resp = client.post(
            "/chat",
            json={"message": "que tal", "history": []},
            headers={"Origin": pages_origin},
        )
        assert unauth_resp.status_code == 401
        assert unauth_resp.json()["code"] == "unauthorized"

        auth_resp = client.post(
            "/chat",
            json={"message": "que tal", "history": []},
            headers={
                "Origin": pages_origin,
                "Authorization": f"Bearer {token}",
                "ngrok-skip-browser-warning": "true",
            },
        )
        assert auth_resp.status_code == 200
        assert "event: done" in auth_resp.text
