$ErrorActionPreference = "Stop"

$PidFile = Join-Path ([System.IO.Path]::GetTempPath()) "lich-local-pids.json"

if (-not (Test-Path $PidFile)) {
    Write-Host "[INFO] No hay procesos registrados por start_local.ps1."
    exit 0
}

$pids = Get-Content -Path $PidFile -Raw -Encoding UTF8 | ConvertFrom-Json

foreach ($entry in @(
    @{ Name = "ngrok"; Id = $pids.ngrok },
    @{ Name = "uvicorn"; Id = $pids.uvicorn },
    @{ Name = "ollama"; Id = $pids.ollama }
)) {
    if ($entry.Id) {
        $proc = Get-Process -Id $entry.Id -ErrorAction SilentlyContinue
        if ($null -ne $proc) {
            Stop-Process -Id $entry.Id -Force -ErrorAction SilentlyContinue
            Write-Host "[OK] Detenido $($entry.Name) (PID $($entry.Id))." -ForegroundColor Green
        }
    }
}

Remove-Item -Path $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "[INFO] Entorno local detenido."
