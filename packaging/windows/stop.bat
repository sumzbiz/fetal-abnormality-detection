@echo off
rem FetalScan Check: stop the local server.
setlocal EnableExtensions
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
set "FSC_PORT=8000"
if not exist "%PY%" (
  echo FetalScan Check has not been set up yet, so there is nothing to stop.
  goto :end
)
"%PY%" -m app.backend.serve --stop
:end
endlocal
timeout /t 4 >nul 2>&1
