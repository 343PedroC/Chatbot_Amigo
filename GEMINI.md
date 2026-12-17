# GEMINI.md — Chatbot Amigo

## Stack
- **Entorno local:** Windows 64-bit (i5-8265U, 8 GB RAM, sin GPU dedicada, ~16 GB SSD libres).
- **LLM local:** Ollama (`qwen3.5:4b`, `think: false`, `num_ctx: 4096`; `gemma3:4b` respaldo).
- **Datos y backend local:** Python 3.12+, FastAPI + Uvicorn (SSE, cola 1), WhatsApp `.txt` (2 personas) → JSONL.
- **Entrenamiento futuro:** LoRA en Google Colab/Kaggle (Unsloth) → GGUF en portátil.
- **Web y acceso:** HTML/CSS/JS en GitHub Pages → ngrok gratuito (`*.ngrok-free.app`) → FastAPI local.
- **Calidad y CI:** `pytest` + GitHub Actions (`.github/workflows/ci.yml`).

## Reglas
- Responde siempre en español y explica el fundamento teórico: el objetivo es aprender.
- Analiza una tarea principal a la vez y consulta al humano antes de decidir arquitectura, datos, privacidad o publicación.
- Lee `SPEC.md` antes de implementar; no escribas código de un módulo sin criterio de prueba definido.
- Mantén conversaciones cortas y enfocadas por tarea: usa `/compact` o abre un chat nuevo al cambiar de módulo.
- Imita **únicamente** la forma de hablar de la persona (léxico, muletillas, ritmo) desde chats entre 2 personas, sin datos de su vida.
- Prioriza la calidad de respuesta sobre la velocidad; el bot solo opera con el portátil encendido.
- Exige tests automáticos (`tests/test_<modulo>.py`) por cada feature antes de darla por terminada.
- Verifica en la web versiones, modelos o límites gratuitos antes de recomendarlos.
- Mantén este `GEMINI.md` en un máximo de 40 líneas.

## Prohibiciones
- PROHIBIDO subir al repositorio o a CI chats reales (`.txt`, `.jsonl`), nombres, teléfonos o mensajes de terceros.
- PROHIBIDO entrenar un modelo desde cero o elegir modelos que superen los 8 GB de RAM sin probarlos antes.
- PROHIBIDO incluir hechos biográficos, secretos, anécdotas o datos personales de la persona en prompts, datasets o respuestas.
- PROHIBIDO escribir código de aplicación antes de aprobar `SPEC.md` y definir sus criterios de prueba.
- PROHIBIDO dar por válida una feature sin tests propios que pasen en local y en GitHub Actions.
- PROHIBIDO hardcodear tokens, contraseñas, URLs privadas de túneles o claves en el código.
- PROHIBIDO modificar arquitectura, stack o permisos de publicación sin aprobación explícita del humano.

## Flujo por módulo
1. Abrir chat nuevo (o `/compact`) centrado en un solo módulo de `SPEC.md`.
2. Aclarar dudas con el humano (habilidades, rol humano vs IA, teoría).
3. Escribir primero los tests en `tests/` con datos sintéticos (`tests/fixtures/`).
4. Implementar el módulo mínimo en `src/` hasta que `pytest` pase.
5. Confirmar que el CI en GitHub Actions queda en verde antes de pasar al siguiente módulo.

## Documentos de referencia
- Contexto y traspaso: `contexto_proyecto_chatbot.md`
- Especificación y decisiones abiertas: `SPEC.md`