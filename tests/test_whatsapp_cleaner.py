"""Tests unitarios y de integracion para src/whatsapp_cleaner.py usando fixtures sinteticos."""

import json
from pathlib import Path

import pytest

from src.whatsapp_cleaner import (
    RawMessage,
    Turn,
    build_dialogue_pairs,
    build_style_profile,
    clean_message_text,
    detect_internal_capitalized_entities,
    main,
    merge_consecutive_turns,
    parse_whatsapp_chat,
    process_whatsapp_export,
    redact_pii,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_parsea_cabeceras_unicode_y_multilinea() -> None:
    """Parsea espacios Unicode (\u202f, \xa0), BOM/\u200e y lineas de continuacion."""
    raw = (FIXTURES_DIR / "chat_basico.txt").read_text(encoding="utf-8")
    messages = parse_whatsapp_chat(raw)

    autores = [m.author for m in messages if m.author is not None]
    assert set(autores) == {"PersonaA", "PersonaB"}

    multilinea = [m for m in messages if m.author == "PersonaA" and "lista de hoy" in m.text]
    assert len(multilinea) == 1
    assert multilinea[0].text == "mira la lista de hoy:\n10/11 pendiente\n- traer pan"

    raw_priv = (FIXTURES_DIR / "chat_privacidad.txt").read_text(encoding="utf-8")
    priv_messages = parse_whatsapp_chat(raw_priv)
    assert priv_messages[0].author == "PersonaA"
    assert "llamame al +34 600 123 456" in priv_messages[0].text


@pytest.mark.parametrize(
    "header_line",
    [
        "10/11/2025, 10:39 p. m. - PersonaA: Hola",
        "10/11/2025, 10:39 a.m. - PersonaA: Hola",
        "10/11/2025, 10:39 pm - PersonaA: Hola",
        "10/11/2025, 10:39 PM - PersonaA: Hola",
        "10/11/2025, 10:39 P.\xa0M.\u200e - PersonaA: Hola",
        "10/11/25, 10:39 p. m. - PersonaA: Hola",
        "10/11/2025 10:39 p. m. - PersonaA: Hola",
        "10-11-2025, 10:39:15 p. m. - PersonaA: Hola",
        "10/11/2025, 22:39 - PersonaA: Hola",
        "[10/11/2025, 10:39:15 p. m.] PersonaA: Hola",
    ],
)
def test_parsea_variantes_header_android(header_line: str) -> None:
    """Acepta variantes reales de fecha, hora 12h/24h, mayusculas y marcas invisibles."""
    raw = f"{header_line}\n2025 - continuacion sin cabecera"
    messages = parse_whatsapp_chat(raw)

    assert len(messages) == 1
    assert messages[0].author == "PersonaA"
    assert messages[0].text == "Hola\n2025 - continuacion sin cabecera"


def test_filtra_avisos_sistema_multimedia_eliminados_y_conserva_editados() -> None:
    """Descarta sistema, multimedia y eliminados; conserva el texto sin etiqueta de edicion."""
    assert clean_message_text("\u200e<Multimedia omitido>") is None
    assert clean_message_text("<Multimedia omitido>") is None
    assert clean_message_text("\u200eSe eliminó este mensaje.") is None
    assert clean_message_text("\u200eEliminaste este mensaje.") is None
    assert clean_message_text("vale genial \u200e<Se editó este mensaje>") == "vale genial"
    assert clean_message_text("  <Se editó este mensaje>") is None

    raw = (FIXTURES_DIR / "chat_basico.txt").read_text(encoding="utf-8")
    parsed = parse_whatsapp_chat(raw)
    cleaned_texts = [
        clean_message_text(m.text)
        for m in parsed
        if m.author is not None
    ]
    cleaned_texts = [t for t in cleaned_texts if t is not None]

    joined = "\n".join(cleaned_texts)
    assert "cifrados de extremo a extremo" not in joined
    assert "Llamada de voz perdida" not in joined
    assert "Multimedia omitido" not in joined
    assert "eliminó este mensaje" not in joined.lower()
    assert "Eliminaste este mensaje" not in joined
    assert "<Se editó este mensaje>" not in joined
    assert "vale genial" in cleaned_texts


def test_une_turnos_consecutivos_y_preserva_estilo_coloquial() -> None:
    """Une mensajes consecutivos con \\n y mantiene intacta la ortografia coloquial."""
    raw = (FIXTURES_DIR / "chat_basico.txt").read_text(encoding="utf-8")
    parsed = [m for m in parse_whatsapp_chat(raw) if m.author is not None]
    cleaned = []
    for m in parsed:
        text = clean_message_text(m.text)
        if text is not None:
            m.text = text
            cleaned.append(m)

    turns = merge_consecutive_turns(cleaned)
    assert [(t.author, t.message_count) for t in turns] == [
        ("PersonaA", 2),
        ("PersonaB", 2),
        ("PersonaA", 1),
        ("PersonaB", 1),
        ("PersonaA", 1),
    ]
    assert turns[0].text == "Hola q tal\ntodo bien?"
    assert turns[1].text == "Ey q pasa!!\nxq me dices eso jajaja"
    assert turns[4].text == "entonces vamos luego???"


def test_anonimiza_pii_estructurada_y_mapa_de_reemplazos() -> None:
    """Redacta telefonos, URLs y correos; aplica mapa opcional sin romper el estilo."""
    texto = (
        "llamame al +34 600 123 456 o al 612-345-678, "
        "mira https://ejemplo.local/ruta?x=1 y www.sitio-ficticio.es "
        "o escribe a prueba.ficticia@correo.example; quedamos con Carlos en Sevilla, JAJA"
    )
    redacted = redact_pii(texto, redact_map={"Carlos": "[PERSONA]", "Sevilla": "[LUGAR]"})

    assert "+34 600 123 456" not in redacted
    assert "612-345-678" not in redacted
    assert "https://ejemplo.local/ruta?x=1" not in redacted
    assert "www.sitio-ficticio.es" not in redacted
    assert "prueba.ficticia@correo.example" not in redacted
    assert "Carlos" not in redacted
    assert "Sevilla" not in redacted

    assert redacted.count("[TEL]") == 2
    assert redacted.count("[URL]") == 2
    assert "[EMAIL]" in redacted
    assert "[PERSONA]" in redacted
    assert "[LUGAR]" in redacted
    assert "JAJA" in redacted


def test_detecta_mayusculas_internas_incluyendo_todo_mayusculas() -> None:
    """Reporta mayusculas en mitad de frase (incluidas ALL CAPS) e ignora inicio o tras . ? !."""
    raw = (FIXTURES_DIR / "chat_privacidad.txt").read_text(encoding="utf-8")
    parsed = [m for m in parse_whatsapp_chat(raw) if m.author is not None]
    for m in parsed:
        m.text = redact_pii(clean_message_text(m.text) or "")
    turns = merge_consecutive_turns(parsed)

    report = detect_internal_capitalized_entities(turns)
    words = {item["word"]: item["count"] for item in report["entities"]}

    assert words["Carlos"] == 2
    assert words["Sevilla"] == 1
    assert words["IBM"] == 1
    assert words["OK"] == 1
    assert words["JAJA"] == 1

    for ignored in ("Claro", "Hoy", "En", "Mañana", "TEL", "URL", "EMAIL"):
        assert ignored not in words


@pytest.mark.parametrize(
    "chat_text,target",
    [
        (
            "10/11/2025, 10:40\u202fp.\u202fm. - PersonaA: Hola\n",
            "PersonaA",
        ),
        (
            "10/11/2025, 10:40\u202fp.\u202fm. - Los mensajes están cifrados.\n",
            "PersonaA",
        ),
        (
            "10/11/2025, 10:40\u202fp.\u202fm. - PersonaA: Hola\n"
            "10/11/2025, 10:41\u202fp.\u202fm. - PersonaB: Ey\n"
            "10/11/2025, 10:42\u202fp.\u202fm. - PersonaC: Buenas\n",
            "PersonaB",
        ),
        (
            "10/11/2025, 10:40\u202fp.\u202fm. - PersonaA: Hola\n"
            "10/11/2025, 10:41\u202fp.\u202fm. - PersonaB: Ey\n",
            "PersonaZ",
        ),
    ],
)
def test_falla_si_participantes_distinto_de_dos_o_target_inexistente(
    chat_text: str, target: str
) -> None:
    """Exige exactamente 2 personas en la conversacion y que el target exista."""
    with pytest.raises(ValueError):
        process_whatsapp_export_text_helper(chat_text, target)


def process_whatsapp_export_text_helper(chat_text: str, target: str) -> None:
    """Helper local de test para validar errores sobre texto directo."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        input_file = tmp_path / "chat.txt"
        input_file.write_text(chat_text, encoding="utf-8")
        process_whatsapp_export(
            input_path=input_file,
            target_author=target,
            output_dir=tmp_path / "out",
        )


def test_construye_pares_jsonl_descartando_extremos_sin_pareja() -> None:
    """Descarta turno inicial de assistant sin pregunta y turno final de user sin respuesta."""
    raw = (
        "10/11/2025, 10:39\u202fp.\u202fm. - PersonaB: Empiezo yo solo\n"
        "10/11/2025, 10:40\u202fp.\u202fm. - PersonaA: Hola q tal\n"
        "10/11/2025, 10:41\u202fp.\u202fm. - PersonaB: Todo bien\n"
        "10/11/2025, 10:42\u202fp.\u202fm. - PersonaA: Quedo suelto al final\n"
    )
    parsed = [m for m in parse_whatsapp_chat(raw) if m.author is not None]
    turns = merge_consecutive_turns(parsed)
    pairs = build_dialogue_pairs(turns, target_author="PersonaB")

    assert pairs == [
        {
            "messages": [
                {"role": "user", "content": "Hola q tal"},
                {"role": "assistant", "content": "Todo bien"},
            ]
        }
    ]


def test_genera_ficha_de_estilo_sin_identidades_ni_mensajes_crudos() -> None:
    """Produce metricas agregadas del objetivo sin filtrar nombres reales ni textos completos."""
    raw = (FIXTURES_DIR / "chat_basico.txt").read_text(encoding="utf-8")
    parsed = [m for m in parse_whatsapp_chat(raw) if m.author is not None]
    cleaned = []
    for m in parsed:
        text = clean_message_text(m.text)
        if text is not None:
            m.text = text
            cleaned.append(m)
    turns = merge_consecutive_turns(cleaned)

    profile = build_style_profile(turns, target_author="PersonaB")
    serialized = json.dumps(profile, ensure_ascii=False)

    assert profile["total_turns"] == 2
    assert profile["total_bubbles"] == 3
    assert profile["avg_bubbles_per_turn"] == pytest.approx(1.5)
    assert profile["punctuation_counts"]["exclamation"] == 2
    assert profile["laughter_count"] >= 1
    assert "PersonaA" not in serialized
    assert "PersonaB" not in serialized
    assert "Ey q pasa" not in serialized


def test_cli_end_to_end_genera_jsonl_reporte_y_ficha_en_tmp_path(tmp_path: Path) -> None:
    """Ejecuta el flujo completo por CLI escribiendo dataset.jsonl, review_entities.json y style_profile.json."""
    out_dir = tmp_path / "processed"
    redact_map_path = tmp_path / "redact_map.json"
    redact_map_path.write_text(
        json.dumps({"Carlos": "[PERSONA]", "Sevilla": "[LUGAR]"}),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--input",
            str(FIXTURES_DIR / "chat_privacidad.txt"),
            "--target",
            "PersonaB",
            "--output-dir",
            str(out_dir),
            "--redact-map",
            str(redact_map_path),
        ]
    )
    assert exit_code == 0

    dataset_path = out_dir / "dataset.jsonl"
    entities_path = out_dir / "review_entities.json"
    style_path = out_dir / "style_profile.json"

    assert dataset_path.is_file()
    assert entities_path.is_file()
    assert style_path.is_file()

    lines = dataset_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    parsed_lines = [json.loads(line) for line in lines]
    for entry in parsed_lines:
        assert [m["role"] for m in entry["messages"]] == ["user", "assistant"]

    dataset_text = dataset_path.read_text(encoding="utf-8")
    for forbidden in ("PersonaA", "PersonaB", "Carlos", "Sevilla", "+34", "ejemplo.local", "correo.example"):
        assert forbidden not in dataset_text
    assert "JAJA" in dataset_text
    assert "IBM" in dataset_text
    assert "OK" in dataset_text

    entities = json.loads(entities_path.read_text(encoding="utf-8"))
    entity_words = {item["word"] for item in entities["entities"]}
    assert {"IBM", "OK", "JAJA"}.issubset(entity_words)
    assert "Carlos" not in entity_words
    assert "Sevilla" not in entity_words


def test_procesa_carpeta_con_multiples_txt_sin_mezclar_turnos(tmp_path: Path) -> None:
    """Acepta una carpeta con varios .txt de 2 personas y consolida salidas sin mezclar turnos."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "processed"

    (raw_dir / "01_chat_uno.txt").write_text(
        "10/11/2025, 10:40\u202fp.\u202fm. - PersonaA: Hola, viste a Carlos?\n"
        "10/11/2025, 10:41\u202fp.\u202fm. - PersonaB: Buenas\n"
        "10/11/2025, 10:42\u202fp.\u202fm. - PersonaA: Quedo suelto al final\n",
        encoding="utf-8",
    )
    (raw_dir / "02_chat_dos.txt").write_text(
        "11/11/2025, 9:00\u202fa.\u202fm. - PersonaB: Empiezo yo en chat 2\n"
        "11/11/2025, 9:01\u202fa.\u202fm. - PersonaC: Que pasa en Madrid?\n"
        "11/11/2025, 9:02\u202fa.\u202fm. - PersonaB: Todo bien con Carlos jajaja!\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--input",
            str(raw_dir),
            "--target",
            "PersonaB",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    lines = (out_dir / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = [json.loads(line) for line in lines]
    assert pairs == [
        {
            "messages": [
                {"role": "user", "content": "Hola, viste a Carlos?"},
                {"role": "assistant", "content": "Buenas"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Que pasa en Madrid?"},
                {"role": "assistant", "content": "Todo bien con Carlos jajaja!"},
            ]
        },
    ]

    entities = json.loads((out_dir / "review_entities.json").read_text(encoding="utf-8"))
    words = {item["word"]: item["count"] for item in entities["entities"]}
    assert words["Carlos"] == 2
    assert words["Madrid"] == 1

    style = json.loads((out_dir / "style_profile.json").read_text(encoding="utf-8"))
    assert style["files_processed"] == 2
    assert style["total_turns"] == 3
    assert style["laughter_count"] == 1
    assert style["punctuation_counts"]["exclamation"] == 1


def test_falla_si_carpeta_vacia_inexistente_o_algun_txt_invalido(tmp_path: Path) -> None:
    """Falla si la carpeta no existe, no tiene .txt o algun .txt no es de exactamente 2 personas."""
    out_dir = tmp_path / "out"

    with pytest.raises(FileNotFoundError):
        process_whatsapp_export(tmp_path / "no_existe", "PersonaB", out_dir)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        process_whatsapp_export(empty_dir, "PersonaB", out_dir)

    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "01_ok.txt").write_text(
        "10/11/2025, 10:40\u202fp.\u202fm. - PersonaA: Hola\n"
        "10/11/2025, 10:41\u202fp.\u202fm. - PersonaB: Ey\n",
        encoding="utf-8",
    )
    (mixed_dir / "02_grupo.txt").write_text(
        "10/11/2025, 10:40\u202fp.\u202fm. - PersonaA: Hola\n"
        "10/11/2025, 10:41\u202fp.\u202fm. - PersonaB: Ey\n"
        "10/11/2025, 10:42\u202fp.\u202fm. - PersonaC: Buenas\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="02_grupo.txt"):
        process_whatsapp_export(mixed_dir, "PersonaB", out_dir)


def test_redact_pii_es_insensible_a_mayusculas_y_tildes() -> None:
    """Anonimiza variantes con/sin tildes o distintas mayusculas sin tocar palabras mas largas."""
    raw = "Vi a ángel, ANGEL y Ángel con jose y JOSÉ, pero Ángeles no vino."
    redacted = redact_pii(raw, redact_map={"Ángel": "[AMIGO]", "José": "[AMIGO]"})
    assert redacted == "Vi a [AMIGO], [AMIGO] y [AMIGO] con [AMIGO] y [AMIGO], pero Ángeles no vino."


def test_detecta_posibles_nombres_propios_en_minuscula() -> None:
    """Detecta candidatos probables a nombres propios aunque esten escritos en minuscula."""
    turns = [
        Turn("PersonaA", "fui con carlos a cenar y luego vino lucia"),
        Turn("PersonaB", "dile a carlos que me escriba luego jajaja"),
        Turn("PersonaA", "vale, ahora aviso a lucia y a carlos en casa"),
    ]
    report = detect_internal_capitalized_entities(turns)
    assert "entities" in report
    assert "lowercase_candidates" in report

    candidate_words = {item["word"] for item in report["lowercase_candidates"]}
    assert "carlos" in candidate_words
    assert "lucia" in candidate_words
    assert "casa" not in candidate_words


def test_redacta_dni_nie_iban_handles_y_dominios_sin_esquema() -> None:
    """Redacta DNI, NIE, IBAN, @handles y dominios sin esquema ademas de correos y telefonos."""
    raw = (
        "Mi DNI es 12345678A, el NIE X1234567B y la cuenta ES91 2100 0418 4502 0005 1332. "
        "Sigueme en @mi_usuario, mira instagram.com/miperfil o wa.me/34600111222 "
        "y escribe a alguien@dominio.es."
    )
    redacted = redact_pii(raw)
    assert "12345678A" not in redacted and "[DNI]" in redacted
    assert "X1234567B" not in redacted
    assert "ES91 2100" not in redacted and "[IBAN]" in redacted
    assert "@mi_usuario" not in redacted and "[USUARIO]" in redacted
    assert "instagram.com/miperfil" not in redacted
    assert "wa.me/34600111222" not in redacted
    assert "alguien@dominio.es" not in redacted and "[EMAIL]" in redacted


def test_descarta_adjuntos_multimedia_omitidos_y_vcards() -> None:
    """Descarta multimedia omitido en texto, archivos adjuntos y bloques VCARD."""
    assert clean_message_text("imagen omitida") is None
    assert clean_message_text("audio omitido") is None
    assert clean_message_text("sticker omitido") is None
    assert clean_message_text("IMG-20251110-WA0001.jpg (archivo adjunto)") is None
    assert clean_message_text("PTT-20251110-WA0002.opus (archivo adjunto)") is None
    assert clean_message_text("BEGIN:VCARD\nVERSION:3.0\nFN:Alguien\nTEL:600111222\nEND:VCARD") is None
    assert clean_message_text("IMG-20251110-WA0001.jpg (archivo adjunto)\nmira esta foto") == "mira esta foto"


def test_hueco_temporal_separa_turnos_y_corta_emparejamiento() -> None:
    """Un hueco temporal largo divide turnos del mismo autor y evita emparejar turnos aislados."""
    messages = [
        RawMessage("10/11/2025, 10:00", "PersonaA", "hola"),
        RawMessage("10/11/2025, 10:01", "PersonaA", "estas?"),
        RawMessage("10/11/2025, 16:30", "PersonaA", "buenas tardes"),
        RawMessage("10/11/2025, 16:35", "PersonaB", "hola!"),
    ]
    turns = merge_consecutive_turns(messages)
    assert len(turns) == 3
    assert turns[0].text == "hola\nestas?"
    assert turns[1].text == "buenas tardes"

    stale_turns = [
        RawMessage("10/11/2025, 09:00", "PersonaA", "mensaje de la manana"),
        RawMessage("10/11/2025, 20:30", "PersonaB", "tema totalmente distinto"),
    ]
    merged_stale = merge_consecutive_turns(stale_turns)
    assert build_dialogue_pairs(merged_stale, target_author="PersonaB") == []


def test_avisos_de_sistema_con_dos_puntos_no_cuentan_como_tercer_autor(tmp_path: Path) -> None:
    """Avisos de sistema de WhatsApp que contienen ':' no deben contarse como tercer participante."""
    chat = (
        "10/11/2025, 10:40\u202fp.\u202fm. - Cambiaste el asunto a: Plan del finde\n"
        "10/11/2025, 10:41\u202fp.\u202fm. - Los mensajes temporales están activados: 24 horas\n"
        "10/11/2025, 10:42\u202fp.\u202fm. - PersonaA: Hola que tal\n"
        "10/11/2025, 10:43\u202fp.\u202fm. - PersonaB: Todo bien por aqui\n"
    )
    parsed = parse_whatsapp_chat(chat)
    assert parsed[0].author is None
    assert parsed[1].author is None

    in_file = tmp_path / "chat.txt"
    in_file.write_text(chat, encoding="utf-8")
    outputs = process_whatsapp_export(in_file, target_author="PersonaB", output_dir=tmp_path / "out")
    assert outputs["dataset"].is_file()

