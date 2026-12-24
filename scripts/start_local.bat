@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_local.ps1" %*
if errorlevel 1 (
    echo.
    echo Hubo un error al iniciar L.I.C.H. Revisa el mensaje anterior.
    pause
    exit /b 1
)
echo.
pause
