# SPEC.md — Chatbot Amigo

> **Estado:** `APROBADO v1.0` — Revisado con `/grill-me`. Listo para implementar módulo por módulo (1 módulo por chat, empezando por tests en `tests/`).

## 1. Objetivo y alcance

- **Propósito:** Crear una interfaz web de chat desplegada en internet con un LLM capaz de responder preguntas generales imitando **únicamente la forma de hablar** (vocabulario, expresiones, muletillas, risas, ortografía coloquial y ritmo) de una persona real.
- **Meta secundaria:** Aprender el funcionamiento práctico y teórico de cada pieza (regex/limpieza de datos, prompting, inferencia local, SSE, túneles, LoRA y CI).
- **Límite estricto de personalidad:** El bot **no** debe conocer, almacenar ni reproducir datos personales, biografía, nombres reales, teléfonos ni anécdotas de la persona. Solo imita estilo lingüístico a partir de conversaciones entre **2 personas** exportadas de WhatsApp (`.txt`).
- **Criterio de éxito:** El usuario y un grupo reducido de amigos cercanos pueden chatear desde la web, hacer preguntas de cualquier tema y reconocer claramente la esencia expresiva de la persona.

## 2. Restricciones de hardware y operación

- **Equipo anfitrión:** Portátil Windows 64-bit, Intel Core i5-8265U (4C/8T), 8 GB de RAM (7,85 GB usables), sin GPU dedicada, SSD 238 GB (~16 GB libres iniciales).
- **Disponibilidad:** El chatbot solo responde cuando el portátil está encendido y conectado.
- **Prioridad:** Calidad de las respuestas por encima de la velocidad.
- **Presupuesto de memoria en inferencia:** `num_ctx = 4096`, historial máximo de **6–8 mensajes recientes**, y **concurrencia = 1 petición simultánea** (cola con `asyncio.Lock`) para evitar paginación en SSD.

## 3. Decisiones cerradas en `/grill-me`

### Modelo base (Módulo 0 resuelto por investigación)
- **Modelo principal:** `qwen3.5:4b` en Ollama (`Q4_K_M`, ~2,5–3,3 GB en RAM) con **`think: false`** en las llamadas a `/api/chat` (evita desperdiciar tiempo de CPU y contexto en tokens de razonamiento ocultos).
- **Alternativa configurable (`OLLAMA_MODEL`):** `gemma3:4b` (~2,9–4,3 GB, incluye pesos multimodales), reservado como respaldo si en pruebas futuras con el usuario se prefiere su tono conversacional en español y la RAM lo permite.
- **Justificación:** En 8 GB de RAM compartidos con Windows, `qwen3.5:4b` deja mayor margen libre para la *KV cache* (`num_ctx = 4096`), ofrece sólido español multilingüe y funciona sin problemas de precisión `fp16` al entrenar LoRA con Unsloth en Google Colab (T4 gratuita).

### Formato `.txt` de WhatsApp y estrategia de limpieza (Módulo 1)
- **Formato confirmado (exportación Android en español, 12h):**
  - Cabecera de línea: `DD/MM/YYYY, HH:MM[espacio]\u202f[a.|p.]\u202fm. - <Autor>: <Mensaje>`
  - **Detalle crítico:** WhatsApp inserta espacios Unicode no divisibles (`\u202f` / `\xa0`) antes de `a. m.` / `p. m.`. El parser debe aceptar `\s` Unicode (`[\s\u202f\xa0]+`) en el bloque horario.
  - **Ejemplo sintético (inventado para especificación y tests):**
    ```text
    10/11/2025, 10:39 p. m. - Los mensajes y las llamadas están cifrados de extremo a extremo. Solo las personas en este chat pueden leerlos, escucharlos o compartirlos. *Más información*
    10/11/2025, 10:39 p. m. - PersonaB: <Multimedia omitido>
    10/11/2025, 10:40 p. m. - PersonaA: Hola que tal
    10/11/2025, 10:40 p. m. - PersonaA: Todo bien o que
    ```
- **Reglas de limpieza y privacidad:**
  - El hablante objetivo se pasa por parámetro CLI (`--target "<Nombre>"`) al ejecutar localmente y **nunca** se guarda en el código, ni en el JSONL final ni en git.
  - Eliminar avisos de sistema (cifrado, llamadas, cambios de código, etc.) y mensajes vacíos tras quitar `<Multimedia omitido>` / equivalentes.
  - Unir mensajes consecutivos del mismo autor en un único turno conservando saltos de línea (`\n`).
  - Redactar automáticamente teléfonos, URLs y correos electrónicos (`[TEL]`, `[URL]`, `[EMAIL]`).
  - **Detección de posibles entidades/PII para revisión humana:** marcar palabras con mayúscula inicial en mitad de frase (después de espacios o signos no terminales) en un reporte local (`review_entities.json` dentro de `data/processed/`, ignorado por git) para que el humano revise si son nombres propios o lugares antes de aprobar el dataset.
  - **Preservar intacto el estilo:** no corregir ortografía coloquial, tildes omitidas, abreviaturas, muletillas, modismos ni formas de reírse.

### Arquitectura web, túnel y acceso (Módulos 3, 4 y 5)
- **Backend local:** Python 3.12 + **FastAPI + Uvicorn**, streaming **SSE** (`text/event-stream`), cola de 1 petición simultánea (`asyncio.Lock`), CORS restringido al origen de GitHub Pages y **rate limit básico por IP**.
- **Frontend web:** **HTML, CSS y JS puro** alojado en **GitHub Pages** (sin paso de build), consumiendo SSE y mostrando estado claro cuando el portátil esté apagado/desconectado. Debe enviar la cabecera `ngrok-skip-browser-warning: true` en `fetch()`.
- **Túnel:** **ngrok gratuito** con su dominio estático asignado (`*.ngrok-free.app`, tope 1 GB/mes y 20.000 peticiones/mes, sin límite de duración de sesión).
- **Control de acceso (v1):** Sin autenticación de usuario en v1 (solo enlace compartido con amigos cercanos), apoyado en CORS + rate limit por IP en FastAPI para proteger la cuota de ngrok y los 8 GB de RAM.

## 4. Diagrama de arquitectura aprobada

```text
Web estática (HTML/CSS/JS en GitHub Pages)
        │ HTTPS + SSE + cabecera ngrok-skip-browser-warning
        ▼
Túnel ngrok gratuito (dominio estático *.ngrok-free.app)
        │
        ▼
Backend FastAPI + Uvicorn (puerto local, CORS + rate limit + Lock=1)
        │ HTTP localhost (/api/chat, stream=true, think=false, num_ctx=4096)
        ▼
Ollama → qwen3.5:4b (Q4_K_M) / futuro LoRA GGUF
```

## 5. Plan de módulos y criterios de prueba

Cada módulo se desarrollará en una conversación dedicada (chat nuevo o `/compact`), escribiendo primero los tests en `tests/` con fixtures sintéticos (`tests/fixtures/`).

| Módulo | Responsabilidad | Archivos principales | Tests obligatorios (`pytest`) |
|---|---|---|---|
| **1. Limpieza y estilo** | Parsear `.txt` 2 personas (con `\u202f`), unir turnos, quitar avisos/multimedia/PII, reportar posibles nombres propios en mitad de frase, exportar JSONL + ficha de estilo | `src/whatsapp_cleaner.py`, `tests/fixtures/` | Formato Android `\u202f`, multilínea, unión de turnos, filtro multimedia/sistema, anonimización, detección de mayúsculas internas, JSONL válido |
| **2. Motor de personalidad** | Construir system prompt + ejemplos de estilo (sin PII), limitar historial (6–8 msgs), llamar a Ollama (`think: false`, `num_ctx: 4096`, streaming) | `src/persona_chat.py` | Prompt sin PII, recorte de historial, mock de Ollama SSE, manejo de errores/timeout |
| **3. Servidor API local** | FastAPI con `/health` y `/chat` (SSE), `asyncio.Lock`, CORS y rate limit por IP | `src/server.py` | `/health`, validación de payload, streaming SSE mockeado, rate limit y lock |
| **4. Frontend web** | UI de chat responsive en HTML/CSS/JS puro, indicador online/offline, lectura de stream SSE | `web/` | Smoke/validación de estructura y lógica JS |
| **5. Túnel y despliegue** | Guía/scripts de arranque (Ollama + Uvicorn + ngrok) y publicación en GitHub Pages | `docs/` o scripts locales | Verificación `/health` sin secretos en repo |
| **6. Evaluación y LoRA** | Protocolo humano ("¿suena a la persona?") y notebook Colab/Unsloth → GGUF cuando haya suficientes datos | `notebooks/` / guía | Validación de esquema del dataset de entrenamiento |

## 6. Reglas transversales de calidad y CI

- **Cero datos reales en git/CI:** `tests/test_repo_guardrails.py` bloquea `.txt` fuera de `tests/fixtures/`, `.jsonl`, `.gguf` y exige que todo módulo `src/<nombre>.py` tenga `tests/test_<nombre>.py`.
- **Flujo estricto:** Test fallando (rojo) → implementación mínima → `pytest` en verde → CI de GitHub Actions en verde → cambio de chat/módulo.
