@echo off
REM ==============================================================
REM  PRO Quant v3.1 - dashboard launcher (ASCII-only)
REM    Double-click to start engine + open browser.
REM    Engine runs in a visible console window so errors are seen.
REM    Close that console to stop the engine.
REM ==============================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set HOST=127.0.0.1
set PORT=8765

REM --- locate python ------------------------------------------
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

REM --- preflight: required modules must import ---------------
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

REM --- kill any stale engine on this port --------------------
REM (if we skipped this the OLD python would keep serving the OLD
REM UI and every restart would look identical to the previous run)
echo [*] Stopping any previous engine on port %PORT%...
taskkill /f /fi "WINDOWTITLE eq PRO Quant Engine*" >nul 2>&1
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :%PORT% ^| findstr LISTENING') do (
    echo     killing PID %%a
    taskkill /f /pid %%a >nul 2>&1
)
timeout /t 2 /nobreak >nul

REM --- confirm port is free ----------------------------------
"%PY%" -c "import socket,sys;s=socket.socket();s.settimeout(0.3);sys.exit(0 if s.connect_ex(('%HOST%',%PORT%))==0 else 1)" >nul 2>&1
if %errorlevel%==0 (
    echo [WARN] Port %PORT% still in use, retrying kill...
    for /f "tokens=5" %%a in ('netstat -aon ^| findstr :%PORT%') do taskkill /f /pid %%a >nul 2>&1
    timeout /t 2 /nobreak >nul
)

echo [*] Launching fresh engine in a new console window.
echo     Keep that window open. Close it to stop the engine.
echo.

REM Start engine in a visible cmd that stays open (cmd /k).
start "PRO Quant Engine" cmd /k "chcp 65001 >nul & set DASHBOARD_HOST=%HOST%& set DASHBOARD_PORT=%PORT%& ""%PY%"" ""%~dp0run.py"""

echo [*] Waiting for dashboard (up to 90 s)...
set /a tries=0
:wait
set /a tries+=1
"%PY%" -c "import socket,sys;s=socket.socket();s.settimeout(0.3);sys.exit(0 if s.connect_ex(('%HOST%',%PORT%))==0 else 1)" >nul 2>&1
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
echo     Common causes: missing API key, firewall, or network issue.
echo.
pause
endlocal
