"""Limpieza, anonimizacion y exportacion a JSONL de chats de WhatsApp (2 personas)."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

# Cabecera de WhatsApp tolerante a 12h/24h, variantes a.m./p.m./AM/PM, año 2/4 digitos y marcas Unicode.
_DATE_TIME_PATTERN = (
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4},?\s*\d{1,2}:\d{2}(?::\d{2})?"
    r"(?:[\s\u202f\xa0\u200e\u200f]*[ap]\.?[\s\u202f\xa0\u200e\u200f]*m\.?)?"
)
_HEADER_RE = re.compile(
    r"^[\ufeff\u200e\u200f\u202a-\u202e\u2066-\u2069]*"
    rf"(?:({_DATE_TIME_PATTERN})[\s\u200e\u200f]+-[\s\u200e\u200f]+(.*)"
    rf"|\[({_DATE_TIME_PATTERN})\][\s\u200e\u200f]+(.*))$",
    re.IGNORECASE,
)
_AUTHOR_MSG_RE = re.compile(r"^([^:]+):(?:\s(.*)|$)$")
_SYSTEM_NOTICE_RE = re.compile(
    r"^(?:"
    r"(?:cambiaste|cambió|cambiaron)\s+(?:el\s+asunto|la\s+descripción|el\s+ícono|el\s+icono|tu\s+código|el\s+código|la\s+configuración)"
    r"|se\s+cambió\s+(?:tu\s+código|el\s+código|la\s+descripción|el\s+asunto)"
    r"|los\s+mensajes(?:\s+y\s+las\s+llamadas)?\s+(?:temporales|están\s+cifrados)"
    r"|(?:activaste|desactivaste|activó|desactivó)\s+los\s+mensajes\s+temporales"
    r"|(?:creaste|añadiste|eliminaste|saliste|te\s+uniste)\b"
    r"|.+?\s+(?:cambió\s+(?:el\s+asunto|la\s+descripción|su\s+número)|activó\s+los\s+mensajes|desactivó\s+los\s+mensajes)"
    r")",
    re.IGNORECASE,
)

_DISCARDED_LOWER = {
    "<multimedia omitido>",
    "multimedia omitido",
    "imagen omitida",
    "audio omitido",
    "sticker omitido",
    "video omitido",
    "vídeo omitido",
    "gif omitido",
    "documento omitido",
    "tarjeta de contacto omitida",
    "se eliminó este mensaje.",
    "se eliminó este mensaje",
    "eliminaste este mensaje.",
    "eliminaste este mensaje",
}
_EDITED_TAG_RE = re.compile(r"[ \t\r\n]*<Se editó este mensaje>")
_VCARD_RE = re.compile(r"BEGIN:VCARD\b.*?END:VCARD", re.IGNORECASE | re.DOTALL)
_ATTACHMENT_LINE_RE = re.compile(
    r"^\s*[^\r\n]+?\s*\(archivo adjunto\)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'()\[\]]+?(?=[.,;:!?)\]]*(?:\s|$))",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DOMAIN_URL_RE = re.compile(
    r"\b(?:[a-z0-9-]+\.)+(?:com|es|org|net|io|dev|app|me|co|info|edu|gov|tv|gg|ly|be|ai)"
    r"(?:/[^\s<>\"'()\[\]]*)?(?=[.,;:!?)\]]*(?:\s|$))",
    re.IGNORECASE,
)
_IBAN_RE = re.compile(
    r"\b[A-Za-z]{2}\d{2}(?:[\s-]?\d{4}){3,7}(?:[\s-]?\d{1,4})?\b"
)
_DNI_NIE_RE = re.compile(
    r"\b(?:\d{8}[-\s]?[A-Za-z]|[XYZxyz][-\s]?\d{7}[-\s]?[A-Za-z])\b"
)
_HANDLE_RE = re.compile(r"(?:^|(?<=\s))@[A-Za-z0-9_.]{2,}\b")
_PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?!\w)"
)

_PLACEHOLDER_MASK_RE = re.compile(r"\[[A-Z0-9_]+\]")
_WORD_RE = re.compile(r"\b([^\W\d_]+)\b", re.UNICODE)
_LAUGHTER_RE = re.compile(r"\b(?:(?:ja|je|ji|jo|js){2,}j?|(?:ha){2,}h?|xd+)\b", re.IGNORECASE)
_PERSON_CUE_RE = re.compile(
    r"(?:^|[\s\"'¿¡([«])(?:con|para|pa|hacia|entre|a|de|soy|llama\s+a|dile\s+a|aviso\s+a|avisa\s+a|vi\s+a)\s+$",
    re.IGNORECASE,
)
_COMMON_SPANISH_WORDS = frozenset(
    {
        "que", "como", "para", "pero", "porque", "cuando", "donde", "quien", "cual", "este", "esta",
        "esto", "estos", "estas", "ese", "esa", "eso", "esos", "esas", "aquel", "aquella", "algo",
        "nada", "todo", "toda", "todos", "todas", "mucho", "mucha", "muchos", "poco", "poca",
        "muy", "mas", "menos", "bien", "mal", "aqui", "alli", "alla", "luego", "ahora", "antes",
        "despues", "siempre", "nunca", "todavia", "aun", "ayer", "hoy", "manana", "tarde", "noche",
        "dia", "dias", "semana", "mes", "ano", "anos", "hora", "horas", "vez", "veces", "cosa",
        "cosas", "casa", "calle", "trabajo", "curro", "clase", "clases", "coche", "metro", "bus",
        "cafe", "agua", "comida", "cena", "cenar", "comer", "dormir", "salir", "venir", "volver",
        "estar", "estoy", "estas", "esta", "estamos", "estan", "tener", "tengo", "tienes", "tiene",
        "hacer", "hago", "haces", "hace", "hacerlo", "decir", "digo", "dices", "dice", "dije",
        "dile", "aviso", "avisa", "poner", "puedo", "puede", "puedes", "quiero", "quieres", "quiere",
        "creo", "crees", "sabes", "sabe", "sabia", "vamos", "vais", "van", "voy", "vas", "fui",
        "fue", "vino", "vienes", "viene", "venir", "visto", "ver", "veo", "ves", "mira", "mirar",
        "hola", "buenas", "buenos", "vale", "claro", "bueno", "pues", "entonces", "tambien",
        "tampoco", "igual", "quizas", "igual", "seguro", "verdad", "enserio", "serio", "tranqui",
        "luego", "rato", "pronto", "solo", "sola", "juntos", "gente", "persona", "amigo", "amiga",
        "amigos", "familia", "madre", "padre", "hermano", "hermana", "primo", "prima", "jajaja",
        "jaja", "jeje", "jiji", "haha", "xd", "por", "con", "sin", "sobre", "tras", "entre",
        "desde", "hasta", "hacia", "del", "los", "las", "una", "uno", "unos", "unas", "nos", "vos",
        "ellos", "ellas", "usted", "mio", "mia", "tuyo", "tuya", "suyo", "suya", "nuestro", "otra",
        "otro", "otros", "otras", "mismo", "misma", "cada", "cualquier", "algun", "alguno", "alguna",
        "ningun", "ninguno", "ninguna", "nadie", "alguien", "tan", "tanto", "tanta", "super", "mega",
        "peli", "serie", "partido", "examen", "fiesta", "plan", "planes", "finde", "viernes",
        "sabado", "domingo", "lunes", "martes", "miercoles", "jueves", "joder", "ostia", "hostia",
        "tio", "tia", "bro", "ey", "oye", "esa", "ese", "asi", "ahi", "alli",
    }
)
DEFAULT_TURN_GAP_MINUTES = 180.0
DEFAULT_PAIR_GAP_MINUTES = 360.0


@dataclass
class RawMessage:
    """Mensaje individual extraido de una exportacion de WhatsApp."""

    timestamp: str
    author: str | None
    text: str


@dataclass
class Turn:
    """Turno conversacional consolidado de mensajes consecutivos de un autor."""

    author: str
    text: str
    message_count: int = 1
    started_at: datetime | None = None
    ended_at: datetime | None = None


def _parse_whatsapp_timestamp(raw_ts: str) -> datetime | None:
    """Parsea la fecha y hora de una cabecera de WhatsApp a datetime si es reconocible."""
    cleaned = (
        raw_ts.replace("\u202f", " ")
        .replace("\xa0", " ")
        .replace("\u200e", "")
        .replace("\u200f", "")
        .strip()
    )
    cleaned = re.sub(r"\s+", " ", cleaned.replace(",", " "))
    match = re.match(
        r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\s*([ap])\.?\s*m\.?)?$",
        cleaned,
        re.IGNORECASE,
    )
    if not match:
        return None
    day, month, year_raw, hour_raw, minute_raw, second_raw, meridiem = match.groups()
    year = int(year_raw)
    if len(year_raw) == 2:
        year += 2000
    hour = int(hour_raw)
    if meridiem:
        meridiem_lower = meridiem.lower()
        if meridiem_lower == "p" and hour < 12:
            hour += 12
        elif meridiem_lower == "a" and hour == 12:
            hour = 0
    second = int(second_raw or 0)
    try:
        return datetime(year, int(month), int(day), hour, int(minute_raw), second)
    except ValueError:
        try:
            return datetime(year, int(day), int(month), hour, int(minute_raw), second)
        except ValueError:
            return None


def parse_whatsapp_chat(raw_text: str) -> list[RawMessage]:
    """Parsea un texto exportado de WhatsApp separando avisos de sistema y mensajes multilinea."""
    messages: list[RawMessage] = []

    for line in raw_text.splitlines():
        header_match = _HEADER_RE.match(line)
        if header_match:
            if header_match.group(1) is not None:
                timestamp, payload = header_match.group(1), header_match.group(2)
            else:
                timestamp, payload = header_match.group(3), header_match.group(4)
            author_match = None if _SYSTEM_NOTICE_RE.match(payload.strip()) else _AUTHOR_MSG_RE.match(payload)
            if author_match:
                author, text = author_match.group(1), author_match.group(2) or ""
                messages.append(RawMessage(timestamp=timestamp, author=author.strip(), text=text))
            else:
                messages.append(RawMessage(timestamp=timestamp, author=None, text=payload))
        elif messages:
            messages[-1].text = f"{messages[-1].text}\n{line}"

    return messages


def clean_message_text(text: str) -> str | None:
    """Elimina multimedia/mensajes borrados/adjuntos/vCards y limpia la etiqueta de edicion."""
    normalized = text.replace("\u200e", "").replace("\u200f", "")
    normalized = _EDITED_TAG_RE.sub("", normalized)
    has_stripped_block = bool(_VCARD_RE.search(normalized) or _ATTACHMENT_LINE_RE.search(normalized))
    normalized = _VCARD_RE.sub("", normalized)
    normalized = _ATTACHMENT_LINE_RE.sub("", normalized)

    stripped = normalized.strip()
    if not stripped or stripped.lower() in _DISCARDED_LOWER:
        return None
    return stripped if has_stripped_block else normalized


def merge_consecutive_turns(
    messages: list[RawMessage],
    max_gap_minutes: float = DEFAULT_TURN_GAP_MINUTES,
) -> list[Turn]:
    """Agrupa mensajes consecutivos del mismo autor salvo si media un hueco temporal largo."""
    turns: list[Turn] = []
    for msg in messages:
        if msg.author is None:
            continue
        msg_dt = _parse_whatsapp_timestamp(msg.timestamp)
        within_gap = True
        if turns and turns[-1].ended_at is not None and msg_dt is not None and max_gap_minutes > 0:
            within_gap = (msg_dt - turns[-1].ended_at).total_seconds() <= max_gap_minutes * 60.0

        if turns and turns[-1].author == msg.author and within_gap:
            turns[-1].text = f"{turns[-1].text}\n{msg.text}"
            turns[-1].message_count += 1
            if msg_dt is not None:
                turns[-1].ended_at = msg_dt
        else:
            turns.append(
                Turn(
                    author=msg.author,
                    text=msg.text,
                    message_count=1,
                    started_at=msg_dt,
                    ended_at=msg_dt,
                )
            )
    return turns


def _replace_phone_if_valid(match: re.Match[str]) -> str:
    candidate = match.group(0)
    digit_count = sum(ch.isdigit() for ch in candidate)
    return "[TEL]" if digit_count >= 7 else candidate


def _fold_text_with_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Pliega texto a minusculas sin tildes conservando los spans originales por caracter."""
    folded_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    for idx, ch in enumerate(text):
        decomposed = unicodedata.normalize("NFD", ch)
        base_chars = [c.lower() for c in decomposed if unicodedata.category(c) != "Mn"]
        if not base_chars:
            if spans:
                prev_start, _ = spans[-1]
                spans[-1] = (prev_start, idx + 1)
            continue
        for base in base_chars:
            folded_chars.append(base)
            spans.append((idx, idx + 1))
    return "".join(folded_chars), spans


def _fold_simple(text: str) -> str:
    return "".join(
        ch.lower()
        for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def redact_pii(text: str, redact_map: dict[str, str] | None = None) -> str:
    """Redacta URLs, correos, DNI/NIE, IBAN, @usuarios, telefonos y entidades aprobadas."""
    result = _URL_RE.sub("[URL]", text)
    result = _EMAIL_RE.sub("[EMAIL]", result)
    result = _DOMAIN_URL_RE.sub("[URL]", result)
    result = _IBAN_RE.sub("[IBAN]", result)
    result = _DNI_NIE_RE.sub("[DNI]", result)
    result = _HANDLE_RE.sub("[USUARIO]", result)
    result = _PHONE_CANDIDATE_RE.sub(_replace_phone_if_valid, result)

    if redact_map:
        folded_lookup: dict[str, str] = {}
        for term, replacement in redact_map.items():
            folded_term = _fold_simple(term).strip()
            if folded_term and folded_term not in folded_lookup:
                folded_lookup[folded_term] = replacement

        if folded_lookup:
            folded_text, spans = _fold_text_with_spans(result)
            ordered_terms = sorted(folded_lookup, key=len, reverse=True)
            combined_re = re.compile(
                rf"(?<!\w)(?:{'|'.join(re.escape(t) for t in ordered_terms)})(?!\w)"
            )
            pieces: list[str] = []
            last_orig_idx = 0
            for match in combined_re.finditer(folded_text):
                orig_start = spans[match.start()][0]
                orig_end = spans[match.end() - 1][1]
                pieces.append(result[last_orig_idx:orig_start])
                pieces.append(folded_lookup[match.group(0)])
                last_orig_idx = orig_end
            pieces.append(result[last_orig_idx:])
            result = "".join(pieces)

    return result


def detect_internal_capitalized_entities(turns: list[Turn]) -> dict[str, list[dict[str, Any]]]:
    """Detecta posibles entidades (mayusculas internas y candidatos en minuscula) para revision humana."""
    counts: Counter[str] = Counter()
    contexts: dict[str, list[str]] = {}

    lower_counts: Counter[str] = Counter()
    lower_cues: Counter[str] = Counter()
    lower_contexts: dict[str, list[str]] = {}

    for turn in turns:
        for line in turn.text.splitlines():
            masked_line = _PLACEHOLDER_MASK_RE.sub(lambda m: "_" * len(m.group(0)), line)
            snippet = line.strip()
            for match in _WORD_RE.finditer(masked_line):
                word = match.group(1)
                prefix_raw = masked_line[: match.start()]
                prefix_stripped = prefix_raw.rstrip(" \t\"'¿¡([«")

                if word[0].isupper():
                    if prefix_stripped and prefix_stripped[-1] not in ".?!…":
                        counts[word] += 1
                        word_contexts = contexts.setdefault(word, [])
                        if snippet not in word_contexts and len(word_contexts) < 5:
                            word_contexts.append(snippet)
                elif word.islower() and len(word) >= 3:
                    folded = _fold_simple(word)
                    if folded in _COMMON_SPANISH_WORDS:
                        continue
                    lower_counts[word] += 1
                    if _PERSON_CUE_RE.search(prefix_raw):
                        lower_cues[word] += 1
                    word_contexts = lower_contexts.setdefault(word, [])
                    if snippet not in word_contexts and len(word_contexts) < 5:
                        word_contexts.append(snippet)

    entities = [
        {"word": word, "count": count, "contexts": contexts[word]}
        for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    lowercase_candidates = [
        {"word": word, "count": count, "contexts": lower_contexts[word]}
        for word, count in sorted(lower_counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= 2 or (lower_cues[word] >= 1 and len(word) >= 4)
    ]
    return {"entities": entities, "lowercase_candidates": lowercase_candidates}


def _validate_two_person_chat(
    messages: list[RawMessage], target_author: str, source_name: str = ""
) -> None:
    prefix = f"[{source_name}] " if source_name else ""
    authors = {msg.author for msg in messages if msg.author is not None}
    if len(authors) != 2:
        raise ValueError(
            f"{prefix}La conversacion debe tener exactamente 2 personas (encontradas: {len(authors)})."
        )
    if target_author not in authors:
        raise ValueError(
            f"{prefix}El autor objetivo indicado con --target no pertenece a la conversacion."
        )


def build_dialogue_pairs(
    turns: list[Turn],
    target_author: str,
    max_gap_minutes: float = DEFAULT_PAIR_GAP_MINUTES,
) -> list[dict[str, Any]]:
    """Convierte turnos en pares conversacionales user/assistant descartando extremos sueltos o desconectados."""
    pairs: list[dict[str, Any]] = []
    pending_user_turn: Turn | None = None

    for turn in turns:
        if turn.author == target_author:
            if pending_user_turn is not None:
                within_gap = True
                if (
                    pending_user_turn.ended_at is not None
                    and turn.started_at is not None
                    and max_gap_minutes > 0
                ):
                    within_gap = (
                        turn.started_at - pending_user_turn.ended_at
                    ).total_seconds() <= max_gap_minutes * 60.0

                if within_gap:
                    pairs.append(
                        {
                            "messages": [
                                {"role": "user", "content": pending_user_turn.text},
                                {"role": "assistant", "content": turn.text},
                            ]
                        }
                    )
                pending_user_turn = None
        else:
            pending_user_turn = turn

    return pairs


def build_style_profile(turns: list[Turn], target_author: str) -> dict[str, Any]:
    """Calcula metricas agregadas de estilo del hablante objetivo sin exponer identidad ni textos."""
    target_turns = [turn for turn in turns if turn.author == target_author]
    total_turns = len(target_turns)
    if total_turns == 0:
        raise ValueError("No hay turnos validos para construir la ficha de estilo.")

    total_bubbles = sum(turn.message_count for turn in target_turns)
    total_words = sum(len(turn.text.split()) for turn in target_turns)
    total_chars = sum(len(turn.text) for turn in target_turns)
    newline_turns = sum(1 for turn in target_turns if "\n" in turn.text)
    lowercase_starts = sum(
        1 for turn in target_turns if turn.text and turn.text[0].isalpha() and turn.text[0].islower()
    )

    exclamations = sum(turn.text.count("!") for turn in target_turns)
    questions = sum(turn.text.count("?") for turn in target_turns)
    ellipses = sum(turn.text.count("...") for turn in target_turns)
    laughter_count = sum(len(_LAUGHTER_RE.findall(turn.text)) for turn in target_turns)

    return {
        "total_turns": total_turns,
        "total_bubbles": total_bubbles,
        "avg_bubbles_per_turn": round(total_bubbles / total_turns, 2),
        "avg_words_per_turn": round(total_words / total_turns, 2),
        "avg_chars_per_turn": round(total_chars / total_turns, 2),
        "newline_turn_ratio": round(newline_turns / total_turns, 2),
        "lowercase_start_ratio": round(lowercase_starts / total_turns, 2),
        "punctuation_counts": {
            "exclamation": exclamations,
            "question": questions,
            "ellipsis": ellipses,
        },
        "laughter_count": laughter_count,
    }


def _resolve_input_files(input_path: Path) -> list[Path]:
    """Resuelve un archivo .txt individual o todos los .txt ordenados dentro de una carpeta."""
    if not input_path.exists():
        raise FileNotFoundError(f"No existe la ruta de entrada: {input_path}")
    if input_path.is_dir():
        txt_files = sorted(
            path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() == ".txt"
        )
        if not txt_files:
            raise ValueError(f"No se encontraron archivos .txt en la carpeta: {input_path}")
        return txt_files
    return [input_path]


def _process_single_file(
    file_path: Path,
    target_author: str,
    redact_map: dict[str, str] | None,
) -> tuple[list[Turn], list[dict[str, Any]]]:
    """Parsea, valida y limpia un unico archivo .txt sin mezclar turnos con otros chats."""
    raw_text = file_path.read_text(encoding="utf-8")
    parsed = parse_whatsapp_chat(raw_text)
    _validate_two_person_chat(parsed, target_author, source_name=file_path.name)

    cleaned_messages: list[RawMessage] = []
    for msg in parsed:
        if msg.author is None:
            continue
        cleaned = clean_message_text(msg.text)
        if cleaned is not None:
            cleaned_messages.append(
                RawMessage(timestamp=msg.timestamp, author=msg.author, text=cleaned)
            )

    turns = merge_consecutive_turns(cleaned_messages)
    for turn in turns:
        turn.text = redact_pii(turn.text, redact_map=redact_map)

    pairs = build_dialogue_pairs(turns, target_author=target_author)
    return turns, pairs


def process_whatsapp_export(
    input_path: Path,
    target_author: str,
    output_dir: Path,
    redact_map: dict[str, str] | None = None,
) -> dict[str, Path]:
    """Ejecuta el pipeline sobre un .txt o una carpeta de .txt consolidando las salidas."""
    input_files = _resolve_input_files(input_path)

    all_turns: list[Turn] = []
    all_pairs: list[dict[str, Any]] = []
    for file_path in input_files:
        turns, pairs = _process_single_file(
            file_path=file_path,
            target_author=target_author,
            redact_map=redact_map,
        )
        all_turns.extend(turns)
        all_pairs.extend(pairs)

    entities_report = detect_internal_capitalized_entities(all_turns)
    style_profile = build_style_profile(all_turns, target_author=target_author)
    style_profile["files_processed"] = len(input_files)

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "dataset.jsonl"
    entities_path = output_dir / "review_entities.json"
    style_path = output_dir / "style_profile.json"

    with dataset_path.open("w", encoding="utf-8") as fh:
        for pair in all_pairs:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")

    entities_path.write_text(
        json.dumps(entities_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    style_path.write_text(
        json.dumps(style_profile, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "dataset": dataset_path,
        "review_entities": entities_path,
        "style_profile": style_path,
    }


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada CLI para limpiar uno o varios chats de WhatsApp de 2 personas."""
    parser = argparse.ArgumentParser(
        description="Limpia y anonimiza chats de WhatsApp (2 personas) hacia JSONL."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Ruta a un archivo .txt exportado o a una carpeta con archivos .txt.",
    )
    parser.add_argument("--target", required=True, help="Nombre exacto de la persona a imitar.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directorio de salida (por defecto data/processed).",
    )
    parser.add_argument(
        "--redact-map",
        type=Path,
        default=None,
        help="JSON opcional con reemplazos aprobados tras revisar review_entities.json.",
    )
    args = parser.parse_args(argv)

    redact_map: dict[str, str] | None = None
    if args.redact_map is not None:
        redact_map = json.loads(args.redact_map.read_text(encoding="utf-8"))

    process_whatsapp_export(
        input_path=args.input,
        target_author=args.target,
        output_dir=args.output_dir,
        redact_map=redact_map,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
