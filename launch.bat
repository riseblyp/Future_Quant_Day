@echo off
REM --------------------------------------------------------------
REM  PRO Quant v3.1 - double-click launcher
REM  - Opens a visible "PRO Quant Engine" console so you can see
REM    what's happening. Close that window to stop the engine.
REM  - Waits for the dashboard port, then opens the browser.
REM  - Falls through to a pause if something goes wrong so you can
REM    read the message before the window closes.
REM --------------------------------------------------------------
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set HOST=127.0.0.1
set PORT=8765

REM -- locate python --------------------------------------------
REM Uses whatever "python" is first on PATH.
REM (Developed and run on Python 3.14; 3.10+ should work.)
REM To pin a specific interpreter, set PY here, e.g.:
REM     set PY=C:\Path\To\python.exe
set PY=python
where %PY% >nul 2>&1
if !errorlevel! neq 0 (
    echo [ERROR] Python not found on PATH. Install Python 3.10+ first.
    pause
    exit /b 1
)
echo [*] python: %PY%

REM -- pre-flight: required modules must import -----------------
"%PY%" -c "import aiohttp, pandas, numpy, pytz, requests, yfinance, scipy" 1>nul 2>preflight.log
if errorlevel 1 (
    echo.
    echo [ERROR] Python dependency import failed:
    type preflight.log
    echo.
    echo Install with:
    echo     "%PY%" -m pip install -r requirements.txt
    del preflight.log >nul 2>&1
    pause
    exit /b 1
)
del preflight.log >nul 2>&1

REM -- kill any stale engine on this port -----------------------
REM (if we don't the old python keeps serving the old UI and a
REM  restart never actually restarts -- classic foot-gun)
echo [*] Stopping any previous engine on port %PORT%...
taskkill /f /fi "WINDOWTITLE eq PRO Quant Engine*" >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :%PORT% ^| findstr LISTENING') do (
    echo     killing PID %%a
    taskkill /f /pid %%a >nul 2>&1
)
timeout /t 2 /nobreak >nul

REM -- confirm port is free ------------------------------------
"%PY%" -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(('%HOST%',%PORT%))==0 else 1)" >nul 2>&1
if %errorlevel%==0 (
    echo [WARN] Port %PORT% still in use, retrying kill...
    for /f "tokens=5" %%a in ('netstat -aon ^| findstr :%PORT%') do taskkill /f /pid %%a >nul 2>&1
    timeout /t 2 /nobreak >nul
)

echo [*] Launching engine in a new console window with auto-restart.
echo     Close that window or Ctrl+C in it to stop.
echo.

REM 2026-05-02: 자동 재시작 래퍼. _run_loop.bat이 실제 재시작 로직을 가지고 있고
REM 여기서는 그 스크립트를 새 창에서 띄움.
start "PRO Quant Engine" cmd /c "chcp 65001 >nul & set DASHBOARD_HOST=%HOST%& set DASHBOARD_PORT=%PORT%& set PY=%PY%& ""%~dp0_run_loop.bat"""

echo [*] Waiting for dashboard (up to 90 s)...
set /a tries=0
:wait
set /a tries+=1
"%PY%" -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(('%HOST%',%PORT%))==0 else 1)" >nul 2>&1
if not errorlevel 1 goto :ready
if %tries% geq 90 goto :timeout
timeout /t 1 /nobreak >nul
goto :wait

:ready
echo [ok] Dashboard live - opening browser.
start "" "http://%HOST%:%PORT%/"
goto :eof

:timeout
echo.
echo [!] Dashboard did not start within 90 seconds.
echo     Check the "PRO Quant Engine" console window for errors.
echo     Common causes: missing API keys, missing Python deps, network issues.
echo.
pause
endlocal
