@echo off
REM Stops the PRO Quant engine by closing its console window.
setlocal
echo [*] Stopping PRO Quant engine...
taskkill /f /fi "WINDOWTITLE eq PRO Quant Engine*" >nul 2>&1
if errorlevel 1 (
    echo [i] No "PRO Quant Engine" window found.
) else (
    echo [ok] Stopped.
)
endlocal
