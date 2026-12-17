# Proyecto: chatbot LLM con personalidad

Documento de traspaso. Estado al 14 de diciembre de 2026.

## 1. Instrucciones para el asistente de IA

- Responde en español.
- Antes de avanzar, haz preguntas sobre el desarrollo hasta tener claro el plan de acción.
- Analiza las tareas principales **una a la vez**. Para cada una, discute:
  - ¿Qué habilidades, conocimientos o capacidades de IA específicas se necesitan?
  - ¿Qué partes se benefician de fortalezas humanas únicas?
  - ¿Qué partes pueden aprovechar las capacidades de la IA?
  - ¿Dónde puede la colaboración tener el mayor impacto?
- El humano supervisa y decide lo importante. Consúltalo antes de tomar decisiones de arquitectura, datos, privacidad o publicación.
- Explica el fundamento teórico de lo que se construye: el objetivo es aprender.
- Verifica en la web lo que pueda haber cambiado (modelos, versiones, límites de servicios gratuitos).

## 2. Contexto

**Objetivo:** aprender y ganar fluidez con la IA.

**Producto:** interfaz de chat, desplegada en internet, con un LLM estilo GPT que responda preguntas de cualquier tema. Cada respuesta debe estar muy marcada por la forma de hablar de una persona real (palabras, expresiones, estilo).

**Criterio de éxito:** el usuario y unos amigos muy cercanos pueden chatear con él, responde preguntas generales y suena a la persona.

**Recursos:**
- Sin fecha límite y sin presupuesto.
- Varias horas al día.
- Un portátil, asistentes de IA, internet y electricidad.

**Perfil del humano:** ha programado muchas páginas web y sabe armar y dirigir arquitectura.

**Portátil (Windows, 64 bits):**
- CPU Intel Core i5-8265U (4 núcleos, 8 hilos)
- 8 GB de RAM (7,85 usables; en una captura había 7,1 GB ocupados)
- Intel UHD Graphics 620, sin GPU dedicada
- SSD de 238 GB con unos 16 GB libres (conseguirá más espacio)

**Datos:**
- Exportación de WhatsApp en `.txt`, en español, de unos 27 KB (conseguirá más).
- Son de otra persona, que está de acuerdo con el proyecto y aceptó que sus mensajes puedan subirse a la nube.

## 3. Decisiones tomadas

- El chat funcionará **solo cuando el portátil esté encendido y conectado**.
- Se prioriza la **calidad** de las respuestas sobre la velocidad.
- El modelo debe alojarse, idealmente, en el propio portátil.
- Se puede usar la nube para entrenar.

## 4. Propuestas (aún sin confirmar o probar)

- **No entrenar desde cero:** partir de un modelo abierto pequeño.
- **Personalidad en dos etapas:** primero instrucciones y ejemplos de estilo; después ajuste fino con LoRA cuando haya más datos (27 KB es poco).
- **Entrenamiento:** GPU gratuita en Google Colab o Kaggle (por ejemplo, con Unsloth), exportar a GGUF y ejecutar en el portátil.
- **Arquitectura:** `Web (GitHub Pages o Vercel) → túnel seguro → servidor en el portátil → Ollama → modelo`
- **Modelo inicial:** Qwen3.5 4B (unos 3,3 GB), comparado con Gemma 3 4B. No se ha probado en el equipo.
- **Alcance de la personalidad:** imitar solo la forma de hablar, sin datos de su vida.

## 5. Plan de delegación

| # | Tarea | Humano | IA |
|---|---|---|---|
| 1 | Arquitectura y modelo base | Decide | Opciones y teoría |
| 2 | Preparar los datos | Permisos, filtrado y aprobación | Script de limpieza |
| 3 | Dar la personalidad | Juzga si suena a la persona | Instrucciones, ejemplos y LoRA |
| 4 | Ejecutar el modelo en el PC | Instala y prueba | Guía y código |
| 5 | Interfaz de chat | Diseña y dirige | Código |
| 6 | Publicar y proteger el acceso | Decide quién entra | Configuración |
| 7 | Evaluar y mejorar | Con la persona y los amigos | Método de prueba |

## 6. Estado actual

### Tarea 1: arquitectura y modelo (pendiente de prueba)

Instalar Ollama, cerrar otros programas y ejecutar:

```
ollama run qwen3.5:4b --verbose
```

Dentro del chat, escribir `/set nothink`. Hacer 5 preguntas en español. Repetir las mismas con `ollama run gemma3:4b --verbose`. Anotar la calidad y el `eval rate` (tokens por segundo).

### Tarea 2: preparar los datos (en análisis)

- **Habilidades:** Python, expresiones regulares, limpieza de datos, formato JSONL.
- **Fortaleza humana:** reconocer frases típicas, entender bromas y contexto, decidir qué es privado.
- **Fortaleza de la IA:** separar mensajes, eliminar avisos y multimedia, ocultar teléfonos, contar muletillas.
- **Mayor impacto conjunto:** crear una "ficha de personalidad"; la IA detecta patrones y el humano los corrige con la persona.
- **Responsable:** el humano aprueba los datos; la IA escribe el script.
- **Teoría:** los ejemplos de entrenamiento son pares de mensaje y respuesta, así que importa a qué respondía la persona. Los mensajes cortos seguidos conviene unirlos en un turno, conservando los saltos de línea.
- **Privacidad:** quitar nombres, teléfonos y mensajes de terceros.

## 7. Preguntas pendientes

1. ¿Cuál es el formato del `.txt`? Compartir de 3 a 5 líneas con nombres y contenido inventados.
2. ¿Los chats son entre dos personas o de grupos?
3. ¿El bot imitará solo la forma de hablar o también conocerá datos de la persona?

## 8. Siguiente paso

Probar los dos modelos y responder las preguntas pendientes. Luego, escribir el script de limpieza.
