$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$EnvFile = Join-Path $RepoRoot ".env"
$PidFile = Join-Path ([System.IO.Path]::GetTempPath()) "lich-local-pids.json"

function New-RandomToken {
    $bytes = New-Object byte[] 24
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $rng.GetBytes($bytes)
    } finally {
        $rng.Dispose()
    }
    $raw = [Convert]::ToBase64String($bytes)
    return $raw.TrimEnd("=").Replace("+", "-").Replace("/", "_")
}

function Read-DotEnvLines {
    param([string]$Path)
    return @(Get-Content -Path $Path -Encoding UTF8)
}

function Parse-DotEnvMap {
    param([string[]]$Lines)
    $map = @{}
    foreach ($rawLine in $Lines) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#")) {
            continue
        }
        $idx = $line.IndexOf("=")
        if ($idx -lt 1) {
            continue
        }
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
            if ($val.Length -ge 2) {
                $val = $val.Substring(1, $val.Length - 2)
            }
        }
        $map[$key] = $val
    }
    return $map
}

function Set-DotEnvValue {
    param(
        [string]$Path,
        [string]$Key,
        [string]$Value
    )
    $lines = Read-DotEnvLines -Path $Path
    $updated = $false
    $newLines = New-Object System.Collections.Generic.List[string]
    foreach ($line in $lines) {
        if ($line -match "^\s*$([Regex]::Escape($Key))\s*=") {
            $newLines.Add("${Key}=${Value}")
            $updated = $true
        } else {
            $newLines.Add($line)
        }
    }
    if (-not $updated) {
        $newLines.Add("${Key}=${Value}")
    }
    [System.IO.File]::WriteAllLines($Path, $newLines, (New-Object System.Text.UTF8Encoding($false)))
}

if (-not (Test-Path $EnvFile)) {
    Write-Host "[ERROR] No existe .env en la raiz del proyecto." -ForegroundColor Red
    Write-Host "Copia .env.example como .env y configura CORS_ORIGINS, NGROK_URL y PAGES_BASE_URL."
    exit 1
}

$envLines = Read-DotEnvLines -Path $EnvFile
$envMap = Parse-DotEnvMap -Lines $envLines

# Validacion de configuracion obligatoria
$corsOrigins = if ($envMap.ContainsKey("CORS_ORIGINS")) { $envMap["CORS_ORIGINS"] } else { "" }
$ngrokUrl = if ($envMap.ContainsKey("NGROK_URL")) { $envMap["NGROK_URL"] } else { "" }
$pagesBaseUrl = if ($envMap.ContainsKey("PAGES_BASE_URL")) { $envMap["PAGES_BASE_URL"] } else { "" }

if (-not $corsOrigins -or $corsOrigins -match "tu-usuario\.github\.io") {
    Write-Host "[ERROR] Configura CORS_ORIGINS en .env con tu origen real de GitHub Pages (ej. https://usuario.github.io)." -ForegroundColor Red
    exit 1
}
foreach ($origin in $corsOrigins.Split(",")) {
    $trimmedOrigin = $origin.Trim()
    if (-not $trimmedOrigin) { continue }
    if ($trimmedOrigin -notmatch "^https?://[^/]+$") {
        Write-Host "[ERROR] CORS_ORIGINS invalido: '$trimmedOrigin'. Debe ser esquema://host[:puerto] sin ruta ni barra final." -ForegroundColor Red
        exit 1
    }
}

if (-not $ngrokUrl -or $ngrokUrl -match "tu-subdominio\.ngrok-free\.app" -or $ngrokUrl -notmatch "^https://[^/\s]+$") {
    Write-Host "[ERROR] Configura NGROK_URL en .env con tu dominio estatico real de ngrok (ej. https://<alias>.ngrok-free.app)." -ForegroundColor Red
    exit 1
}

if (-not $pagesBaseUrl -or $pagesBaseUrl -match "tu-usuario\.github\.io" -or $pagesBaseUrl -notmatch "^https?://\S+$") {
    Write-Host "[ERROR] Configura PAGES_BASE_URL en .env con la URL publica de tu sitio en GitHub Pages." -ForegroundColor Red
    exit 1
}

# Generacion o validacion obligatoria de API_AUTH_TOKEN
$apiToken = if ($envMap.ContainsKey("API_AUTH_TOKEN")) { $envMap["API_AUTH_TOKEN"] } else { "" }
$generatedNewToken = $false
if (-not $apiToken -or $apiToken -match "^CAMBIAR") {
    $apiToken = New-RandomToken
    Set-DotEnvValue -Path $EnvFile -Key "API_AUTH_TOKEN" -Value $apiToken
    $envMap["API_AUTH_TOKEN"] = $apiToken
    $generatedNewToken = $true
} elseif ($apiToken.Length -lt 16 -or $apiToken -match "\s") {
    Write-Host "[ERROR] API_AUTH_TOKEN debe tener al menos 16 caracteres y no contener espacios." -ForegroundColor Red
    exit 1
}

# Valores por defecto seguros para 8 GB de RAM
if (-not $envMap.ContainsKey("OLLAMA_MODEL") -or -not $envMap["OLLAMA_MODEL"]) { $envMap["OLLAMA_MODEL"] = "qwen3.5:4b" }
if (-not $envMap.ContainsKey("OLLAMA_BASE_URL") -or -not $envMap["OLLAMA_BASE_URL"]) { $envMap["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434" }
$envMap["OLLAMA_NUM_PARALLEL"] = "1"
$envMap["OLLAMA_MAX_LOADED_MODELS"] = "1"

$localHost = if ($envMap.ContainsKey("LOCAL_HOST") -and $envMap["LOCAL_HOST"]) { $envMap["LOCAL_HOST"] } else { "127.0.0.1" }
$localPort = if ($envMap.ContainsKey("LOCAL_PORT") -and $envMap["LOCAL_PORT"]) { $envMap["LOCAL_PORT"] } else { "8000" }

# Exportar variables al proceso actual (heredadas por Ollama y Uvicorn)
foreach ($entry in $envMap.GetEnumerator()) {
    [System.Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, "Process")
}

# Localizar Python (.venv prioritario) y herramientas CLI
$venvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPython) { $venvPython } else {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $cmd) {
        Write-Host "[ERROR] No se encontro Python. Crea el entorno .venv o instala Python 3.12+." -ForegroundColor Red
        exit 1
    }
    $cmd.Source
}

$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($null -eq $ollamaCmd) {
    Write-Host "[ERROR] No se encontro 'ollama' en el PATH." -ForegroundColor Red
    exit 1
}

$ngrokCmd = Get-Command ngrok -ErrorAction SilentlyContinue
if ($null -eq $ngrokCmd) {
    Write-Host "[ERROR] No se encontro 'ngrok' en el PATH (CLI v3 requerido)." -ForegroundColor Red
    exit 1
}

$startedPids = @{
    ollama = $null
    uvicorn = $null
    ngrok = $null
}

try {
    # 1) Ollama: comprobar si ya responde o arrancarlo con limites de RAM
    $ollamaUrl = $envMap["OLLAMA_BASE_URL"].TrimEnd("/")
    $ollamaUp = $false
    try {
        $null = Invoke-WebRequest -Uri "$ollamaUrl/api/tags" -Method Get -TimeoutSec 2 -UseBasicParsing
        $ollamaUp = $true
        Write-Host "[INFO] Ollama ya estaba en ejecucion en $ollamaUrl."
    } catch {
        Write-Host "[INFO] Iniciando Ollama (OLLAMA_NUM_PARALLEL=1, OLLAMA_MAX_LOADED_MODELS=1)..."
        $ollamaProc = Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden -PassThru
        $startedPids.ollama = $ollamaProc.Id

        $deadline = (Get-Date).AddSeconds(30)
        while ((Get-Date) -lt $deadline) {
            try {
                $null = Invoke-WebRequest -Uri "$ollamaUrl/api/tags" -Method Get -TimeoutSec 2 -UseBasicParsing
                $ollamaUp = $true
                break
            } catch {
                Start-Sleep -Seconds 1
            }
        }
    }

    if (-not $ollamaUp) {
        throw "Ollama no respondio en $ollamaUrl dentro de 30 segundos."
    }

    # Comprobar que el modelo configurado esta descargado
    $tagsResp = Invoke-RestMethod -Uri "$ollamaUrl/api/tags" -Method Get -TimeoutSec 5
    $targetModel = $envMap["OLLAMA_MODEL"]
    $hasModel = $false
    if ($tagsResp.models) {
        foreach ($m in $tagsResp.models) {
            if ($m.name -eq $targetModel -or $m.name -eq "${targetModel}:latest") {
                $hasModel = $true
                break
            }
        }
    }
    if (-not $hasModel) {
        throw "El modelo '$targetModel' no esta instalado en Ollama. Ejecuta: ollama pull $targetModel"
    }

    # 2) Uvicorn (--workers 1 en 127.0.0.1)
    $localApiUrl = "http://${localHost}:${localPort}"
    $portBusy = $false
    try {
        $null = Invoke-WebRequest -Uri "$localApiUrl/health" -Method Get -TimeoutSec 2 -UseBasicParsing
        $portBusy = $true
    } catch {
        $portBusy = $false
    }
    if ($portBusy) {
        throw "Ya hay un servicio respondiendo en $localApiUrl. Ejecuta scripts\stop_local.ps1 antes de reiniciar."
    }

    Write-Host "[INFO] Iniciando FastAPI/Uvicorn (--workers 1) en $localApiUrl..."
    $uvicornArgs = @(
        "-m", "uvicorn", "src.server:create_app",
        "--factory",
        "--host", $localHost,
        "--port", $localPort,
        "--workers", "1"
    )
    $uvicornProc = Start-Process -FilePath $pythonExe -ArgumentList $uvicornArgs -WorkingDirectory $RepoRoot -WindowStyle Minimized -PassThru
    $startedPids.uvicorn = $uvicornProc.Id

    # 3) ngrok CLI v3 con --url
    Write-Host "[INFO] Iniciando tunel ngrok hacia puerto $localPort ($ngrokUrl)..."
    $ngrokProc = Start-Process -FilePath $ngrokCmd.Source -ArgumentList @("http", $localPort, "--url", $ngrokUrl) -WorkingDirectory $RepoRoot -WindowStyle Minimized -PassThru
    $startedPids.ngrok = $ngrokProc.Id

    # Guardar PIDs en archivo temporal del sistema (fuera del repositorio)
    $startedPids | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

    # 4) Verificacion end-to-end contra /health
    & (Join-Path $PSScriptRoot "check_health.ps1") -LocalUrl $localApiUrl -TunnelUrl $ngrokUrl -WaitSeconds 25
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo la verificacion /health."
    }

    # 5) Enlace listo con #api=
    $shareUrl = "$($pagesBaseUrl.TrimEnd('/'))/#api=$($ngrokUrl.TrimEnd('/'))"
    try {
        Set-Clipboard -Value $shareUrl
        $copiedNote = " (copiado al portapapeles)"
    } catch {
        $copiedNote = ""
    }

    Write-Host ""
    Write-Host "================ L.I.C.H EN LINEA ================" -ForegroundColor Cyan
    Write-Host "Enlace web$copiedNote :"
    Write-Host "  $shareUrl" -ForegroundColor Green
    Write-Host ""
    if ($generatedNewToken) {
        Write-Host "Token generado y guardado en .env local (compartelo por separado):" -ForegroundColor Yellow
    } else {
        Write-Host "Token obligatorio activo desde .env (compartelo por separado):" -ForegroundColor Yellow
    }
    Write-Host "  $apiToken"
    Write-Host ""
    Write-Host "Para apagar el sistema ejecuta: scripts\stop_local.bat"
    Write-Host "==================================================" -ForegroundColor Cyan
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    foreach ($procId in @($startedPids.ngrok, $startedPids.uvicorn, $startedPids.ollama)) {
        if ($procId) {
            Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
        }
    }
    if (Test-Path $PidFile) {
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    }
    exit 1
}
