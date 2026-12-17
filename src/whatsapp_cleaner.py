"""Limpieza, anonimizacion y exportacion a JSONL de chats de WhatsApp (2 personas)."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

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

_DISCARDED_EXACT = {
    "<Multimedia omitido>",
    "Se eliminó este mensaje.",
    "Se eliminó este mensaje",
    "Eliminaste este mensaje.",
    "Eliminaste este mensaje",
}
_EDITED_TAG_RE = re.compile(r"[ \t\r\n]*<Se editó este mensaje>")

_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'()\[\]]+?(?=[.,;:!?)\]]*(?:\s|$))",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_CANDIDATE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{2,4}(?!\w)"
)

_PLACEHOLDER_MASK_RE = re.compile(r"\[[A-Z0-9_]+\]")
_WORD_RE = re.compile(r"\b([^\W\d_]+)\b", re.UNICODE)
_LAUGHTER_RE = re.compile(r"\b(?:(?:ja|je|ji|jo|js){2,}j?|(?:ha){2,}h?|xd+)\b", re.IGNORECASE)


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
            author_match = _AUTHOR_MSG_RE.match(payload)
            if author_match:
                author, text = author_match.group(1), author_match.group(2) or ""
                messages.append(RawMessage(timestamp=timestamp, author=author.strip(), text=text))
            else:
                messages.append(RawMessage(timestamp=timestamp, author=None, text=payload))
        elif messages:
            messages[-1].text = f"{messages[-1].text}\n{line}"

    return messages


def clean_message_text(text: str) -> str | None:
    """Elimina multimedia/mensajes borrados y limpia la etiqueta de edicion conservando el texto."""
    normalized = text.replace("\u200e", "").replace("\u200f", "")
    normalized = _EDITED_TAG_RE.sub("", normalized)

    if normalized.strip() in _DISCARDED_EXACT or not normalized.strip():
        return None
    return normalized


def merge_consecutive_turns(messages: list[RawMessage]) -> list[Turn]:
    """Agrupa mensajes consecutivos del mismo autor en un unico turno unido por saltos de linea."""
    turns: list[Turn] = []
    for msg in messages:
        if msg.author is None:
            continue
        if turns and turns[-1].author == msg.author:
            turns[-1].text = f"{turns[-1].text}\n{msg.text}"
            turns[-1].message_count += 1
        else:
            turns.append(Turn(author=msg.author, text=msg.text, message_count=1))
    return turns


def _replace_phone_if_valid(match: re.Match[str]) -> str:
    candidate = match.group(0)
    digit_count = sum(ch.isdigit() for ch in candidate)
    return "[TEL]" if digit_count >= 7 else candidate


def redact_pii(text: str, redact_map: dict[str, str] | None = None) -> str:
    """Redacta URLs, correos, telefonos y reemplazos aprobados por el usuario."""
    result = _URL_RE.sub("[URL]", text)
    result = _EMAIL_RE.sub("[EMAIL]", result)
    result = _PHONE_CANDIDATE_RE.sub(_replace_phone_if_valid, result)

    if redact_map:
        for term in sorted(redact_map, key=len, reverse=True):
            replacement = redact_map[term]
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")
            result = pattern.sub(replacement, result)

    return result


def detect_internal_capitalized_entities(turns: list[Turn]) -> dict[str, list[dict[str, Any]]]:
    """Detecta palabras con mayuscula inicial en mitad de frase para revision humana."""
    counts: Counter[str] = Counter()
    contexts: dict[str, list[str]] = {}

    for turn in turns:
        for line in turn.text.splitlines():
            masked_line = _PLACEHOLDER_MASK_RE.sub(lambda m: "_" * len(m.group(0)), line)
            for match in _WORD_RE.finditer(masked_line):
                word = match.group(1)
                if not word[0].isupper():
                    continue

                prefix_stripped = masked_line[: match.start()].rstrip(" \t\"'¿¡([«")
                if not prefix_stripped or prefix_stripped[-1] in ".?!…":
                    continue

                counts[word] += 1
                snippet = line.strip()
                word_contexts = contexts.setdefault(word, [])
                if snippet not in word_contexts and len(word_contexts) < 5:
                    word_contexts.append(snippet)

    entities = [
        {"word": word, "count": count, "contexts": contexts[word]}
        for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    return {"entities": entities}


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


def build_dialogue_pairs(turns: list[Turn], target_author: str) -> list[dict[str, Any]]:
    """Convierte turnos en pares conversacionales user/assistant descartando extremos sueltos."""
    pairs: list[dict[str, Any]] = []
    pending_user_text: str | None = None

    for turn in turns:
        if turn.author == target_author:
            if pending_user_text is not None:
                pairs.append(
                    {
                        "messages": [
                            {"role": "user", "content": pending_user_text},
                            {"role": "assistant", "content": turn.text},
                        ]
                    }
                )
                pending_user_text = None
        else:
            pending_user_text = turn.text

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
