# Guía de despliegue y operación local — L.I.C.H (Módulo 5)

Esta guía cubre la publicación del frontend estático `web/` en **GitHub Pages** y la puesta en marcha local en **Windows 64-bit (8 GB RAM)** coordinando **Ollama → Uvicorn → ngrok → `/health`**.

---

## 1. Requisitos previos en el portátil

1. **Entorno Python 3.12+** con las dependencias de `requirements.txt` instaladas en `.venv`:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Ollama** instalado y con el modelo descargado:
   ```powershell
   ollama pull qwen3.5:4b
   ```
3. **ngrok CLI v3** instalado y autenticado con tu cuenta gratuita (1 dominio estático `*.ngrok-free.app`, tope de 1 GB/mes y 20.000 peticiones/mes):
   ```powershell
   ngrok config add-authtoken <TU_AUTHTOKEN_DE_NGROK>
   ```
   Anota el dominio estático que aparece en tu panel de ngrok (se usará en `--url`, ya que en CLI v3 reemplaza a `--domain`).

---

## 2. Publicar `web/` en GitHub Pages

El repositorio incluye [`.github/workflows/pages.yml`](../.github/workflows/pages.yml), que empaqueta únicamente `./web` sin paso de *build* usando `actions/upload-pages-artifact` y `actions/deploy-pages`.

1. En GitHub, abre **Settings → Pages** de tu repositorio.
2. En **Build and deployment → Source**, selecciona **GitHub Actions**.
3. Cada *push* a `main`/`master` que modifique `web/**` (o una ejecución manual desde la pestaña **Actions**) publicará el sitio en `https://<tu-usuario>.github.io/<nombre-repo>/`.

---

## 3. Configurar `.env` local (nunca subir a git)

Copia `.env.example` como `.env` en la raíz del proyecto (`.gitignore` ya lo excluye):

```powershell
Copy-Item .env.example .env
```

Edita `.env` con tus valores reales:

* `CORS_ORIGINS`: **solo** esquema y dominio de GitHub Pages, **sin ruta ni barra final**.
  * Correcto: `https://miusuario.github.io`
  * Incorrecto: `https://miusuario.github.io/Chatbot_Amigo/` (el navegador nunca envía la ruta en la cabecera `Origin`).
* `NGROK_URL`: tu dominio estático completo con `https://` (p. ej. `https://tu-subdominio.ngrok-free.app`).
* `PAGES_BASE_URL`: la URL completa de tu sitio en Pages (aquí sí incluye el nombre del repositorio).
* `API_AUTH_TOKEN`: déjalo vacío la primera vez si quieres que `start_local.ps1` genere uno aleatorio criptográficamente seguro y lo guarde en tu `.env` local, o escribe uno propio de al menos 16 caracteres. **Es obligatorio** para enviar mensajes a `POST /chat`.
* `OLLAMA_NUM_PARALLEL=1` y `OLLAMA_MAX_LOADED_MODELS=1`: mantenlos siempre en `1` para proteger los 8 GB de RAM.

---

## 4. Arranque, verificación `/health` y apagado

### Arranque rápido
Puedes hacer doble clic en `scripts/start_local.bat` o ejecutar en PowerShell:

```powershell
.\scripts\start_local.ps1
```

El script ejecuta la secuencia completa:
1. Valida `.env`, genera/verifica `API_AUTH_TOKEN` y fija las variables de memoria de Ollama.
2. Comprueba o arranca `ollama serve` y verifica que `qwen3.5:4b` esté descargado.
3. Levanta FastAPI en `127.0.0.1:8000` con `--workers 1` para conservar en memoria `asyncio.Lock`, el *rate limit* y las cuotas globales.
4. Inicia el túnel con sintaxis v3: `ngrok http 8000 --url <NGROK_URL>`.
5. Ejecuta `scripts/check_health.ps1` contra `/health` (local y público con `ngrok-skip-browser-warning: true`).
6. Imprime y copia al portapapeles el enlace listo con `#api=<NGROK_URL>`, además de recordarte tu `API_AUTH_TOKEN` para compartirlo por separado con tus amigos.

### Comprobar estado en cualquier momento
```powershell
.\scripts\check_health.ps1
```

### Apagado limpio
Haz doble clic en `scripts/stop_local.bat` o ejecuta:
```powershell
.\scripts\stop_local.ps1
```

---

## 5. Lista rápida de privacidad y seguridad

* No subas nunca `.env`, tokens reales ni capturas con tu `NGROK_URL` o `API_AUTH_TOKEN` al repositorio.
* Comparte el enlace `#api=...` y el `API_AUTH_TOKEN` por un canal privado distinto si quieres mayor precaución; el frontend guarda la URL en `localStorage` y el token únicamente en `sessionStorage` de la pestaña actual.
* No abras directamente la URL `.ngrok-free.app` en la barra del navegador si quieres evitar el aviso intersticial de ngrok; usa siempre el enlace de GitHub Pages (el frontend ya envía `ngrok-skip-browser-warning: true` en cada `fetch()`).
