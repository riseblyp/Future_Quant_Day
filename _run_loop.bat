@echo off
REM --------------------------------------------------------------
REM  Auto-restart wrapper for PRO Quant engine.
REM  Invoked by launch.bat via `start "PRO Quant Engine"`.
REM  Loops forever — restarts python 30s after any non-clean exit.
REM
REM  Stop conditions (no restart):
REM    - Python returns exit code 0 (graceful)
REM    - User Ctrl+C in this window (errorlevel != 0 but treated specially)
REM      → press Ctrl+C twice or close the window if you want it gone.
REM --------------------------------------------------------------
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set RESTART_COUNT=0

:loop
echo.
echo ============================================================
echo [%DATE% %TIME%] Starting engine (restart #!RESTART_COUNT!)
echo ============================================================
"%PY%" "%~dp0run.py"
set EXITCODE=!errorlevel!
echo.
echo ============================================================
echo [%DATE% %TIME%] python exited with code !EXITCODE!.

if !EXITCODE! equ 0 (
    echo Clean exit, not restarting.
    pause
    exit /b 0
)

REM Windows의 Ctrl+C native exit code는 -1073741510 (0xC000013A)인데
REM cmd 변수론 부호가 안 맞아 비교 어려움. 대신 사용자에게 5초 grace를 주고,
REM 그 동안 추가 Ctrl+C가 오면 두 번째에 자연스럽게 종료. 한번이면 재시작.
echo Crash detected. Restarting in 30s — press Ctrl+C twice within 5s to abort.
timeout /t 5 /nobreak
echo Continuing restart...
timeout /t 25 /nobreak >nul

set /a RESTART_COUNT+=1
if !RESTART_COUNT! geq 20 (
    echo.
    echo [!] Restart limit (20) reached in this session. Bailing out.
    echo     Check logs and trade_history.json before relaunching.
    pause
    exit /b 1
)
goto loop
