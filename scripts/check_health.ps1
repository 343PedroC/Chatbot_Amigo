param(
    [string]$LocalUrl = "",
    [string]$TunnelUrl = "",
    [int]$WaitSeconds = 15
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$EnvFile = Join-Path $RepoRoot ".env"

function Read-DotEnv {
    param([string]$Path)
    $map = @{}
    if (-not (Test-Path $Path)) {
        return $map
    }
    foreach ($rawLine in (Get-Content -Path $Path -Encoding UTF8)) {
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

function Test-HealthEndpoint {
    param(
        [string]$BaseUrl,
        [int]$TimeoutSeconds,
        [string]$Label
    )

    $endpoint = ($BaseUrl.TrimEnd("/")) + "/health"
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    $headers = @{ "ngrok-skip-browser-warning" = "true" }
    $lastError = ""

    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $endpoint -Method Get -Headers $headers -TimeoutSec 5 -UseBasicParsing
            if ($resp.StatusCode -eq 200) {
                $payload = $resp.Content | ConvertFrom-Json
                if ($payload.status -eq "ok" -and $payload.ollama_ok -eq $true) {
                    Write-Host ("[OK] {0} ({1}) -> model={2}, busy={3}, ollama_ok={4}" -f $Label, $endpoint, $payload.model, $payload.busy, $payload.ollama_ok) -ForegroundColor Green
                    return $true
                }
                $lastError = "Respuesta /health incompleta o ollama_ok=$($payload.ollama_ok)"
            } else {
                $lastError = "HTTP $($resp.StatusCode)"
            }
        } catch {
            $lastError = $_.Exception.Message
        }
        Start-Sleep -Seconds 1
    }

    Write-Host ("[ERROR] {0} ({1}) no supero /health: {2}" -f $Label, $endpoint, $lastError) -ForegroundColor Red
    return $false
}

$envValues = Read-DotEnv -Path $EnvFile

if (-not $LocalUrl) {
    $hostVal = if ($envValues.ContainsKey("LOCAL_HOST") -and $envValues["LOCAL_HOST"]) { $envValues["LOCAL_HOST"] } else { "127.0.0.1" }
    $portVal = if ($envValues.ContainsKey("LOCAL_PORT") -and $envValues["LOCAL_PORT"]) { $envValues["LOCAL_PORT"] } else { "8000" }
    $LocalUrl = "http://${hostVal}:${portVal}"
}

if (-not $TunnelUrl -and $envValues.ContainsKey("NGROK_URL")) {
    $candidate = $envValues["NGROK_URL"]
    if ($candidate -and ($candidate -notmatch "tu-subdominio\.ngrok-free\.app")) {
        $TunnelUrl = $candidate
    }
}

$localOk = Test-HealthEndpoint -BaseUrl $LocalUrl -TimeoutSeconds $WaitSeconds -Label "Backend local"
if (-not $localOk) {
    exit 1
}

if ($TunnelUrl) {
    $tunnelOk = Test-HealthEndpoint -BaseUrl $TunnelUrl -TimeoutSeconds $WaitSeconds -Label "Tunel ngrok"
    if (-not $tunnelOk) {
        exit 1
    }
}

exit 0
