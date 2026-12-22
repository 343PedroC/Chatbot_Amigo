"""Motor de personalidad y cliente streaming para Ollama /api/chat (Modulo 2).

En entornos de 8 GB de RAM se recomienda ejecutar Ollama con
OLLAMA_NUM_PARALLEL=1 y OLLAMA_MAX_LOADED_MODELS=1.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import nullcontext
import json
import logging
import os
from pathlib import Path
import random
import re
import time
from typing import Any

import httpx

DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_NUM_CTX = 4096
DEFAULT_NUM_PREDICT = 350
DEFAULT_MAX_HISTORY = 8
DEFAULT_MAX_PROMPT_CHARS = 9000
DEFAULT_FEW_SHOT_COUNT = 4
DEFAULT_KEEP_ALIVE = "30m"
DEFAULT_MAX_GENERATION_SECONDS = 240.0
DEFAULT_OLLAMA_TIMEOUT = httpx.Timeout(connect=5.0, read=180.0, write=10.0, pool=5.0)
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_DATASET_PATH = Path("data/processed/dataset.jsonl")
DEFAULT_STYLE_PROFILE_PATH = Path("data/processed/style_profile.json")
DEFAULT_FEW_SHOT_PATH = Path("data/processed/few_shot.json")
DEFAULT_MAX_FEW_SHOT_EXAMPLE_CHARS = 300
DEFAULT_MAX_FEW_SHOT_TOTAL_CHARS = 1200

logger = logging.getLogger(__name__)

_ALLOWED_CHAT_ROLES = {"user", "assistant"}
_PLACEHOLDER_RE = re.compile(r"\[[A-Z0-9_]{2,20}\]")
_TEMPLATE_CONTROL_MARKER_RE = re.compile(
    r"(?:<\|(?:im_start|im_end|endoftext|system|user|assistant)\|>|<start_of_turn>|<end_of_turn>|\[/?INST\]|<</?SYS>>)",
    re.IGNORECASE,
)
_OUTPUT_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_OUTPUT_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[\s-]?\d{4}){3,7}(?:[\s-]?\d{1,4})?\b", re.IGNORECASE)
_OUTPUT_DNI_NIE_RE = re.compile(r"\b(?:\d{8}|[XYZ]\d{7})[-\s]?[A-HJ-NP-TV-Z]\b", re.IGNORECASE)
_OUTPUT_PHONE_RE = re.compile(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?!\w)")
_OUTPUT_MASK = "[oculto]"
_THINKING_MODEL_PREFIXES = ("qwen3", "deepseek-r1", "qwq", "gpt-oss")
_SYNTHETIC_USER_PROMPTS = (
    "¿Qué tal todo?",
    "Cuéntame más",
    "¿Cómo lo ves?",
    "¿Qué planes tienes?",
)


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
    """Carga la ficha agregada de estilo desde disco o devuelve dict vacio si falla o no existe."""
    resolved = _resolve_path(path, "CHATBOT_STYLE_PROFILE_PATH", DEFAULT_STYLE_PROFILE_PATH)
    if not resolved.is_file():
        return {}
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("No se pudo cargar style_profile.json (%s); se usa perfil vacio.", type(exc).__name__)
        return {}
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

    total_turns = int(style_profile.get("total_turns", 0) or 0)
    laughter_count = int(style_profile.get("laughter_count", 0) or 0)
    if total_turns > 0 and (laughter_count / total_turns) >= 0.05:
        rules.append("Incluye risas coloquiales (por ejemplo jajaja) solo cuando encajen con el humor.")

    punctuation = style_profile.get("punctuation_counts")
    ellipsis_count = int(punctuation.get("ellipsis", 0) or 0) if isinstance(punctuation, dict) else 0
    if total_turns > 0 and (ellipsis_count / total_turns) >= 0.05:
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


def _is_clean_few_shot_pair(
    user_text: str,
    assistant_text: str,
    max_example_chars: int = DEFAULT_MAX_FEW_SHOT_EXAMPLE_CHARS,
) -> bool:
    if not user_text.strip() or not assistant_text.strip():
        return False
    if _PLACEHOLDER_RE.search(user_text) or _PLACEHOLDER_RE.search(assistant_text):
        return False
    if max_example_chars > 0 and (
        len(user_text) > max_example_chars or len(assistant_text) > max_example_chars
    ):
        return False
    return len(assistant_text.split()) >= 2


def _pack_few_shot_pairs(
    pairs: list[tuple[str, str]],
    k: int,
    seed: int | None,
    max_total_chars: int,
    *,
    sanitize_user_turns: bool = False,
) -> list[dict[str, str]]:
    if not pairs or k <= 0:
        return []

    selected = random.Random(seed).sample(pairs, k) if len(pairs) > k else pairs
    few_shot: list[dict[str, str]] = []
    used_chars = 0
    for idx, (user_text, assistant_text) in enumerate(selected):
        effective_user = (
            _SYNTHETIC_USER_PROMPTS[idx % len(_SYNTHETIC_USER_PROMPTS)]
            if sanitize_user_turns
            else user_text
        )
        pair_chars = len(effective_user) + len(assistant_text)
        if max_total_chars > 0 and (used_chars + pair_chars) > max_total_chars:
            continue
        few_shot.append({"role": "user", "content": effective_user})
        few_shot.append({"role": "assistant", "content": assistant_text})
        used_chars += pair_chars
    return few_shot


def select_few_shot_examples(
    dataset_path: Path | None = None,
    k: int = DEFAULT_FEW_SHOT_COUNT,
    seed: int | None = None,
    *,
    include_user_messages: bool = False,
    max_example_chars: int = DEFAULT_MAX_FEW_SHOT_EXAMPLE_CHARS,
    max_total_chars: int = DEFAULT_MAX_FEW_SHOT_TOTAL_CHARS,
) -> list[dict[str, str]]:
    """Selecciona ejemplos limpios de dataset.jsonl ocultando por defecto los mensajes del interlocutor."""
    if k <= 0:
        return []

    resolved = _resolve_path(dataset_path, "CHATBOT_DATASET_PATH", DEFAULT_DATASET_PATH)
    if not resolved.is_file():
        return []

    valid_pairs: list[tuple[str, str]] = []
    try:
        with resolved.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                msgs = record.get("messages")
                if not isinstance(msgs, list) or len(msgs) != 2:
                    continue
                user_msg, assistant_msg = msgs[0], msgs[1]
                if not isinstance(user_msg, dict) or not isinstance(assistant_msg, dict):
                    continue
                if user_msg.get("role") != "user" or assistant_msg.get("role") != "assistant":
                    continue
                user_text = user_msg.get("content", "")
                assistant_text = assistant_msg.get("content", "")
                if isinstance(user_text, str) and isinstance(assistant_text, str):
                    if _is_clean_few_shot_pair(
                        user_text, assistant_text, max_example_chars=max_example_chars
                    ):
                        valid_pairs.append((user_text, assistant_text))
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("No se pudo leer dataset few-shot (%s).", type(exc).__name__)
        return []

    return _pack_few_shot_pairs(
        valid_pairs,
        k=k,
        seed=seed,
        max_total_chars=max_total_chars,
        sanitize_user_turns=not include_user_messages,
    )


def load_few_shot_examples(
    few_shot_path: Path | None = None,
    k: int = DEFAULT_FEW_SHOT_COUNT,
    seed: int | None = None,
    *,
    max_example_chars: int = DEFAULT_MAX_FEW_SHOT_EXAMPLE_CHARS,
    max_total_chars: int = DEFAULT_MAX_FEW_SHOT_TOTAL_CHARS,
) -> list[dict[str, str]]:
    """Carga ejemplos few-shot curados (prompts sinteticos) desde JSON tolerando errores."""
    if k <= 0:
        return []

    resolved = _resolve_path(few_shot_path, "CHATBOT_FEW_SHOT_PATH", DEFAULT_FEW_SHOT_PATH)
    if not resolved.is_file():
        return []

    try:
        raw_data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("No se pudo cargar few_shot.json (%s); se omite.", type(exc).__name__)
        return []

    if not isinstance(raw_data, list):
        return []

    valid_pairs: list[tuple[str, str]] = []
    for item in raw_data:
        if not isinstance(item, dict):
            continue
        if "user" in item and "assistant" in item:
            user_text = item["user"]
            assistant_text = item["assistant"]
        elif isinstance(item.get("messages"), list) and len(item["messages"]) == 2:
            m0, m1 = item["messages"]
            if not (isinstance(m0, dict) and isinstance(m1, dict)):
                continue
            if m0.get("role") != "user" or m1.get("role") != "assistant":
                continue
            user_text = m0.get("content", "")
            assistant_text = m1.get("content", "")
        else:
            continue

        if isinstance(user_text, str) and isinstance(assistant_text, str):
            if _is_clean_few_shot_pair(
                user_text, assistant_text, max_example_chars=max_example_chars
            ):
                valid_pairs.append((user_text, assistant_text))

    return _pack_few_shot_pairs(
        valid_pairs,
        k=k,
        seed=seed,
        max_total_chars=max_total_chars,
        sanitize_user_turns=False,
    )


def neutralize_template_markers(text: str) -> str:
    """Neutraliza marcadores de plantilla/control del chat para evitar inyeccion de roles."""
    cleaned = _TEMPLATE_CONTROL_MARKER_RE.sub(" ", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _replace_phone_if_valid(match: re.Match[str]) -> str:
    digits = sum(1 for ch in match.group(0) if ch.isdigit())
    return _OUTPUT_MASK if 9 <= digits <= 15 else match.group(0)


def sanitize_output_text(text: str) -> str:
    """Filtra placeholders tecnicos y PII accidental en texto generado por el modelo."""
    if not text:
        return text
    sanitized = _PLACEHOLDER_RE.sub(_OUTPUT_MASK, text)
    sanitized = _OUTPUT_EMAIL_RE.sub(_OUTPUT_MASK, sanitized)
    sanitized = _OUTPUT_IBAN_RE.sub(_OUTPUT_MASK, sanitized)
    sanitized = _OUTPUT_DNI_NIE_RE.sub(_OUTPUT_MASK, sanitized)
    sanitized = _OUTPUT_PHONE_RE.sub(_replace_phone_if_valid, sanitized)
    return sanitized


class OutputSanitizerBuffer:
    """Buffer incremental para filtrar PII y placeholders aunque lleguen partidos entre chunks."""

    def __init__(self, max_hold_chars: int = 48) -> None:
        self._max_hold_chars = max_hold_chars
        self._buffer = ""

    def _safe_split_index(self) -> int:
        buf = self._buffer
        if not buf:
            return 0
        window_start = max(0, len(buf) - self._max_hold_chars)
        candidates: list[int] = [len(buf)]

        last_open = buf.rfind("[", window_start)
        if last_open != -1 and buf.find("]", last_open) == -1:
            if re.fullmatch(r"[A-Z0-9_]*", buf[last_open + 1 :]):
                candidates.append(last_open)

        dotted_prefix = re.search(r"[A-Za-z0-9._%+-]+\.[A-Za-z0-9._%+-]*\Z", buf[window_start:])
        if dotted_prefix is not None:
            candidates.append(window_start + dotted_prefix.start())

        at_idx = buf.find("@", window_start)
        if at_idx != -1:
            email_start = re.search(r"[A-Za-z0-9._%+-]+\Z", buf[:at_idx])
            candidates.append(email_start.start() if email_start else at_idx)

        numeric_start = re.search(
            r"(?:[A-Za-z]{1,2}\s*)?(?:\+\s*\d|\(\s*\d|\d)",
            buf[window_start:],
        )
        if numeric_start is not None:
            candidates.append(window_start + numeric_start.start())

        return max(0, min(candidates))

    def push(self, chunk: str) -> str:
        """Incorpora un chunk y devuelve el prefijo ya seguro y sanitizado."""
        if not chunk:
            return ""
        self._buffer += chunk
        safe_end = self._safe_split_index()
        if safe_end == 0 and len(self._buffer) > self._max_hold_chars:
            # Si una cadena larga supera la ventana, sanitizamos antes de soltar hasta el primer espacio o limite.
            self._buffer = sanitize_output_text(self._buffer)
            overflow = len(self._buffer) - self._max_hold_chars
            ws_pos = self._buffer.find(" ", overflow)
            safe_end = ws_pos + 1 if ws_pos != -1 else overflow
        if safe_end <= 0:
            return ""
        ready = self._buffer[:safe_end]
        self._buffer = self._buffer[safe_end:]
        return sanitize_output_text(ready)

    def flush(self) -> str:
        """Sanitiza y vacia el resto pendiente al terminar el stream."""
        if not self._buffer:
            return ""
        remaining = sanitize_output_text(self._buffer)
        self._buffer = ""
        return remaining


def sanitize_output_stream(chunks: Iterable[str]) -> Iterator[str]:
    """Envuelve un iterable de chunks de texto aplicando OutputSanitizerBuffer."""
    buffer = OutputSanitizerBuffer()
    for chunk in chunks:
        emitted = buffer.push(chunk)
        if emitted:
            yield emitted
    tail = buffer.flush()
    if tail:
        yield tail


def trim_history(
    history: list[dict[str, Any]] | None,
    max_messages: int = DEFAULT_MAX_HISTORY,
) -> list[dict[str, str]]:
    """Conserva los ultimos max_messages mensajes validos empezando siempre en turno user."""
    if not history or max_messages <= 0:
        return []

    cleaned: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in _ALLOWED_CHAT_ROLES and isinstance(content, str):
            safe_content = neutralize_template_markers(content)
            if safe_content:
                cleaned.append({"role": role, "content": safe_content})

    result = cleaned[-max_messages:]
    while result and result[0]["role"] != "user":
        result.pop(0)
    return result


def build_chat_messages(
    user_message: str,
    history: list[dict[str, Any]] | None = None,
    style_profile: dict[str, Any] | None = None,
    few_shot_messages: list[dict[str, str]] | None = None,
    max_history: int = DEFAULT_MAX_HISTORY,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
) -> list[dict[str, str]]:
    """Ensambla [system] + [few-shot] + [historial recortado] + [mensaje actual] con tope de caracteres."""
    if not isinstance(user_message, str):
        raise ValueError("El mensaje del usuario no puede estar vacio.")
    safe_user_message = neutralize_template_markers(user_message)
    if not safe_user_message:
        raise ValueError("El mensaje del usuario no puede estar vacio.")

    system_msg = {"role": "system", "content": build_system_prompt(style_profile)}
    valid_few_shot = trim_history(few_shot_messages, max_messages=len(few_shot_messages or []))
    trimmed_history = trim_history(history, max_messages=max_history)

    if max_prompt_chars > 0:
        fixed_chars = (
            len(system_msg["content"])
            + sum(len(msg["content"]) for msg in valid_few_shot)
            + len(safe_user_message)
        )
        history_chars = sum(len(msg["content"]) for msg in trimmed_history)
        while trimmed_history and (fixed_chars + history_chars) > max_prompt_chars:
            dropped = trimmed_history.pop(0)
            history_chars -= len(dropped["content"])
        while trimmed_history and trimmed_history[0]["role"] != "user":
            trimmed_history.pop(0)

    return [
        system_msg,
        *valid_few_shot,
        *trimmed_history,
        {"role": "user", "content": safe_user_message},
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


def _supports_think_param(model_name: str) -> bool:
    base = model_name.rsplit("/", 1)[-1].strip().lower()
    return any(base.startswith(prefix) for prefix in _THINKING_MODEL_PREFIXES)


def stream_ollama_chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    base_url: str | None = None,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    keep_alive: str | int | float = DEFAULT_KEEP_ALIVE,
    think: bool | None = None,
    max_duration: float = DEFAULT_MAX_GENERATION_SECONDS,
    timeout: float | httpx.Timeout = DEFAULT_OLLAMA_TIMEOUT,
    clock: Callable[[], float] = time.monotonic,
    client: httpx.Client | None = None,
) -> Iterator[str]:
    """Envia mensajes a Ollama /api/chat en streaming con timeout, tope total y think seguro por modelo."""
    resolved_model = model or os.environ.get("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL
    resolved_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_URL).rstrip("/")
    endpoint = f"{resolved_url}/api/chat"

    payload: dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "stream": True,
        "keep_alive": keep_alive,
        "options": {"num_ctx": num_ctx, "num_predict": num_predict},
    }
    if think is not None:
        payload["think"] = think
    elif _supports_think_param(resolved_model):
        payload["think"] = False

    started_at = clock()
    cm = nullcontext(client) if client is not None else httpx.Client(timeout=timeout)
    try:
        with cm as active_client:
            with active_client.stream("POST", endpoint, json=payload, timeout=timeout) as response:
                if response.status_code >= 400:
                    detail = _extract_error_detail(response)
                    raise OllamaError(f"Error HTTP {response.status_code} de Ollama: {detail}")

                for raw_line in response.iter_lines():
                    if max_duration > 0 and (clock() - started_at) > max_duration:
                        raise OllamaTimeoutError("Tiempo de espera total agotado al generar la respuesta.")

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
                        if chunk.get("done_reason") == "length":
                            logger.info("Generacion truncada al alcanzar num_predict=%s.", num_predict)
                        break
    except httpx.TimeoutException as exc:
        raise OllamaTimeoutError("Tiempo de espera agotado al consultar Ollama.") from exc
    except (httpx.ConnectError, httpx.NetworkError) as exc:
        raise OllamaConnectionError(
            "No se pudo conectar con Ollama. Comprueba que el servicio este activo."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaError(f"Error HTTP inesperado al consultar Ollama: {exc}") from exc
