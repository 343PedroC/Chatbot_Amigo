"""Motor de personalidad y cliente streaming para Ollama /api/chat (Modulo 2)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import re
from typing import Any

import httpx

DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_NUM_CTX = 4096
DEFAULT_MAX_HISTORY = 8
DEFAULT_FEW_SHOT_COUNT = 4
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_DATASET_PATH = Path(r"C:\Users\pedri\Documents\chats_processed\dataset.jsonl")
DEFAULT_STYLE_PROFILE_PATH = Path(r"C:\Users\pedri\Documents\chats_processed\style_profile.json")

_ALLOWED_CHAT_ROLES = {"user", "assistant"}
_PLACEHOLDER_RE = re.compile(r"\[[A-Z0-9_]+\]")


class OllamaError(RuntimeError):
    """Error base al comunicarse con el servidor local de Ollama."""


class OllamaConnectionError(OllamaError):
    """Error de red o conexion cuando Ollama no esta accesible."""


class OllamaTimeoutError(OllamaError):
    """Error cuando Ollama excede el tiempo maximo de respuesta."""


def _resolve_path(path: Path | None, env_var: str, default_path: Path) -> Path:
    if path is not None:
        return path
    env_value = os.environ.get(env_var, "").strip()
    return Path(env_value) if env_value else default_path


def load_style_profile(path: Path | None = None) -> dict[str, Any]:
    """Carga la ficha agregada de estilo desde disco o devuelve dict vacio si no existe."""
    resolved = _resolve_path(path, "CHATBOT_STYLE_PROFILE_PATH", DEFAULT_STYLE_PROFILE_PATH)
    if not resolved.is_file():
        return {}
    data = json.loads(resolved.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _describe_style_rules(style_profile: dict[str, Any]) -> list[str]:
    """Traduce metricas cuantitativas de estilo en pautas concretas de redaccion."""
    rules: list[str] = []

    lowercase_ratio = float(style_profile.get("lowercase_start_ratio", 0.0) or 0.0)
    if lowercase_ratio >= 0.5:
        rules.append("Empieza la mayoria de frases en minuscula, con tono informal de chat.")

    newline_ratio = float(style_profile.get("newline_turn_ratio", 0.0) or 0.0)
    if newline_ratio >= 0.3:
        rules.append("Separa ideas en lineas cortas o burbujas usando saltos de linea.")

    avg_words = style_profile.get("avg_words_per_turn")
    if isinstance(avg_words, (int, float)) and avg_words > 0:
        if avg_words < 10:
            rules.append("Responde de forma breve y directa, sin parrafos largos.")
        else:
            rules.append("Mantiene un ritmo conversacional cercano y natural sin rodeos.")

    laughter_count = int(style_profile.get("laughter_count", 0) or 0)
    if laughter_count > 0:
        rules.append("Incluye risas coloquiales (por ejemplo jajaja) solo cuando encajen con el humor.")

    punctuation = style_profile.get("punctuation_counts")
    if isinstance(punctuation, dict) and punctuation.get("ellipsis", 0) > 0:
        rules.append("Usa puntos suspensivos de forma moderada cuando marque pausa coloquial.")

    return rules


def build_system_prompt(style_profile: dict[str, Any] | None = None) -> str:
    """Construye el system prompt centrado en el estilo linguistico y libre de PII."""
    profile = style_profile or {}
    lines = [
        "Eres un asistente conversacional que responde preguntas de cualquier tema en espanol.",
        "Imita unicamente la forma de hablar y el estilo expresivo mostrado en los ejemplos.",
        "Reglas estrictas de privacidad y veracidad:",
        "- Nunca inventes ni menciones datos personales, nombres reales, biografia, telefonos, correos o anecdotas privadas.",
        "- Si te preguntan por tu vida personal o recuerdos, responde con naturalidad sin inventar hechos biograficos.",
        "- No imites etiquetas tecnicas ni marcadores entre corchetes.",
    ]

    style_rules = _describe_style_rules(profile)
    if style_rules:
        lines.append("Rasgos de estilo a seguir:")
        lines.extend(f"- {rule}" for rule in style_rules)

    return "\n".join(lines)


def _is_clean_few_shot_pair(user_text: str, assistant_text: str) -> bool:
    if not user_text.strip() or not assistant_text.strip():
        return False
    if _PLACEHOLDER_RE.search(user_text) or _PLACEHOLDER_RE.search(assistant_text):
        return False
    return len(assistant_text.split()) >= 2


def select_few_shot_examples(
    dataset_path: Path | None = None,
    k: int = DEFAULT_FEW_SHOT_COUNT,
    seed: int | None = None,
) -> list[dict[str, str]]:
    """Selecciona hasta k pares user/assistant limpios de dataset.jsonl como ejemplos few-shot."""
    if k <= 0:
        return []

    resolved = _resolve_path(dataset_path, "CHATBOT_DATASET_PATH", DEFAULT_DATASET_PATH)
    if not resolved.is_file():
        return []

    valid_pairs: list[tuple[str, str]] = []
    with resolved.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            msgs = record.get("messages")
            if not isinstance(msgs, list) or len(msgs) != 2:
                continue
            user_msg, assistant_msg = msgs[0], msgs[1]
            if user_msg.get("role") != "user" or assistant_msg.get("role") != "assistant":
                continue
            user_text = user_msg.get("content", "")
            assistant_text = assistant_msg.get("content", "")
            if isinstance(user_text, str) and isinstance(assistant_text, str):
                if _is_clean_few_shot_pair(user_text, assistant_text):
                    valid_pairs.append((user_text, assistant_text))

    if not valid_pairs:
        return []

    if len(valid_pairs) > k:
        selected = random.Random(seed).sample(valid_pairs, k)
    else:
        selected = valid_pairs

    few_shot: list[dict[str, str]] = []
    for user_text, assistant_text in selected:
        few_shot.append({"role": "user", "content": user_text})
        few_shot.append({"role": "assistant", "content": assistant_text})
    return few_shot


def trim_history(
    history: list[dict[str, Any]] | None,
    max_messages: int = DEFAULT_MAX_HISTORY,
) -> list[dict[str, str]]:
    """Conserva los ultimos max_messages mensajes validos (user/assistant) en orden."""
    if not history or max_messages <= 0:
        return []

    cleaned: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in _ALLOWED_CHAT_ROLES and isinstance(content, str) and content.strip():
            cleaned.append({"role": role, "content": content})

    return cleaned[-max_messages:]


def build_chat_messages(
    user_message: str,
    history: list[dict[str, Any]] | None = None,
    style_profile: dict[str, Any] | None = None,
    few_shot_messages: list[dict[str, str]] | None = None,
    max_history: int = DEFAULT_MAX_HISTORY,
) -> list[dict[str, str]]:
    """Ensambla [system] + [few-shot] + [historial recortado] + [mensaje actual]."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("El mensaje del usuario no puede estar vacio.")

    system_msg = {"role": "system", "content": build_system_prompt(style_profile)}
    valid_few_shot = trim_history(few_shot_messages, max_messages=len(few_shot_messages or []))
    trimmed_history = trim_history(history, max_messages=max_history)

    return [
        system_msg,
        *valid_few_shot,
        *trimmed_history,
        {"role": "user", "content": user_message},
    ]


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        body = response.read().decode("utf-8", errors="replace").strip()
        if not body:
            return response.reason_phrase or "sin detalle"
        parsed = json.loads(body)
        if isinstance(parsed, dict) and "error" in parsed:
            return str(parsed["error"])
        return body
    except (ValueError, UnicodeDecodeError):
        return response.reason_phrase or "sin detalle"


def stream_ollama_chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    base_url: str | None = None,
    num_ctx: int = DEFAULT_NUM_CTX,
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> Iterator[str]:
    """Envia mensajes a Ollama /api/chat en streaming (think=false) y entrega fragmentos de texto."""
    resolved_model = model or os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL
    resolved_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_URL).rstrip("/")
    endpoint = f"{resolved_url}/api/chat"

    payload = {
        "model": resolved_model,
        "messages": messages,
        "think": False,
        "stream": True,
        "options": {"num_ctx": num_ctx},
    }

    cm = nullcontext(client) if client is not None else httpx.Client(timeout=timeout)
    try:
        with cm as active_client:
            with active_client.stream("POST", endpoint, json=payload, timeout=timeout) as response:
                if response.status_code >= 400:
                    detail = _extract_error_detail(response)
                    raise OllamaError(f"Error HTTP {response.status_code} de Ollama: {detail}")

                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise OllamaError(f"Respuesta NDJSON invalida de Ollama: {exc}") from exc

                    if "error" in chunk:
                        raise OllamaError(f"Error de Ollama: {chunk['error']}")

                    content = chunk.get("message", {}).get("content")
                    if isinstance(content, str) and content:
                        yield content

                    if chunk.get("done") is True:
                        break
    except httpx.TimeoutException as exc:
        raise OllamaTimeoutError("Tiempo de espera agotado al consultar Ollama.") from exc
    except (httpx.ConnectError, httpx.NetworkError) as exc:
        raise OllamaConnectionError(
            "No se pudo conectar con Ollama. Comprueba que el servicio este activo."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaError(f"Error HTTP inesperado al consultar Ollama: {exc}") from exc
