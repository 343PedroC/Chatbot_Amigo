"""Guardrails del repositorio y verificacion de tests obligatorios por feature."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_gemini_md_exists_and_within_line_limit() -> None:
    """GEMINI.md debe existir y mantenerse en un maximo de 40 lineas."""
    gemini_path = ROOT / "GEMINI.md"
    assert gemini_path.is_file(), "Falta GEMINI.md en la raiz del proyecto."
    lines = gemini_path.read_text(encoding="utf-8").splitlines()
    assert 1 <= len(lines) <= 40, f"GEMINI.md tiene {len(lines)} lineas (maximo 40)."


def test_spec_md_exists() -> None:
    """SPEC.md debe existir antes de implementar cualquier codigo."""
    spec_path = ROOT / "SPEC.md"
    assert spec_path.is_file(), "Falta SPEC.md en la raiz del proyecto."
    assert spec_path.read_text(encoding="utf-8").strip(), "SPEC.md no puede estar vacio."


def test_no_sensitive_data_or_models_in_repo() -> None:
    """Evita que chats reales (.txt/.jsonl) o modelos (.gguf) entren al repositorio."""
    ignored_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache"}
    forbidden_suffixes = {".jsonl", ".gguf", ".bin", ".safetensors"}

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in ignored_dirs for part in path.parts):
            continue

        rel = path.relative_to(ROOT)
        assert path.suffix.lower() not in forbidden_suffixes, (
            f"Archivo prohibido en el repositorio: {rel}"
        )

        if path.suffix.lower() == ".txt":
            in_fixtures = rel.parts[:2] == ("tests", "fixtures")
            is_requirements = rel.name.startswith("requirements") and len(rel.parts) == 1
            assert in_fixtures or is_requirements, (
                f"Archivo .txt fuera de tests/fixtures/: {rel}. "
                "Nunca subas chats reales al repositorio."
            )


def test_every_src_module_has_tests() -> None:
    """Exige que cada modulo en src/ tenga su archivo de tests en tests/."""
    src_dir = ROOT / "src"
    if not src_dir.exists():
        return

    tests_dir = ROOT / "tests"
    for module_path in src_dir.rglob("*.py"):
        if module_path.name == "__init__.py" or module_path.name.startswith("_"):
            continue

        expected_test = tests_dir / f"test_{module_path.stem}.py"
        assert expected_test.is_file(), (
            f"Falta test obligatorio para '{module_path.relative_to(ROOT)}': "
            f"crea '{expected_test.relative_to(ROOT)}'."
        )
        content = expected_test.read_text(encoding="utf-8")
        assert "def test_" in content, (
            f"'{expected_test.relative_to(ROOT)}' debe definir al menos un test ('def test_...')."
        )
