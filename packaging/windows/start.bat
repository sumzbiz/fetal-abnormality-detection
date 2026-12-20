@echo off
rem FetalScan Check: start the app on this computer and open it in the browser.
rem Everything stays inside this folder: Python, the packages, logs and the audit log.
setlocal EnableExtensions
title FetalScan Check
cd /d "%~dp0"
set "APP=%~dp0"
if not defined FSC_PORT set "FSC_PORT=8000"
set "PORT=%FSC_PORT%"
set "UV=%APP%tools\uv.exe"
set "VENV=%APP%.venv"
set "PY=%APP%.venv\Scripts\python.exe"
set "UV_CACHE_DIR=%APP%.uv-cache"
set "UV_PYTHON_INSTALL_DIR=%APP%python"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_NO_CONFIG=1"
set "PYTHONUTF8=1"
if not exist "%APP%logs" mkdir "%APP%logs"

echo.
echo   FetalScan Check - research prototype for decision support
echo   ---------------------------------------------------------
echo.

rem uv.exe ships in tools\. If it is missing, for example removed by an antivirus, the normal
rem package installs the same uv version with its official installer into tools\ (PATH unchanged).
if not exist "%UV%" if not exist "%APP%wheelhouse" call :install_uv
if not exist "%UV%" (
  echo   The file tools\uv.exe is missing. Extract the whole zip again and retry.
  goto :fail
)

rem The offline package ships Python and every package; the normal package downloads them once.
set "OFFLINE="
if exist "%APP%wheelhouse" set "OFFLINE=1"
if defined OFFLINE set "UV_OFFLINE=1"
if defined OFFLINE set "UV_PYTHON_DOWNLOADS=never"

rem A copied or moved folder leaves a broken environment behind: rebuild it.
if exist "%PY%" (
  "%PY%" -c "import fastapi, onnxruntime, cv2, reportlab" >nul 2>&1 || (
    echo   Repairing the Python environment...
    rmdir /s /q "%VENV%" >nul 2>&1
  )
)

if not exist "%PY%" (
  echo   First start: setting up Python and the packages. This happens only once.
  if defined OFFLINE (
    echo   Using the files inside this folder, no internet needed.
  ) else (
    echo   This needs the internet and takes a few minutes, about 110 MB.
  )
  echo   Progress is written to logs\setup.log
  echo.
  "%UV%" venv "%VENV%" --python @PYTHON_VERSION@ >> "%APP%logs\setup.log" 2>&1
  if errorlevel 1 goto :setupfail
  if defined OFFLINE (
    "%UV%" pip install --python "%PY%" --no-index --find-links "%APP%wheelhouse" -r "%APP%requirements-runtime.txt" >> "%APP%logs\setup.log" 2>&1
  ) else (
    "%UV%" pip install --python "%PY%" -r "%APP%requirements-runtime.txt" >> "%APP%logs\setup.log" 2>&1
  )
  if errorlevel 1 goto :setupfail
  echo   Set-up finished.
  echo.
)

rem The compiled packages need the Microsoft Visual C++ runtime; explain if it is missing.
"%PY%" -m app.backend.serve --check-runtime
if errorlevel 1 goto :fail

rem Already running? Then just open it.
"%PY%" -m app.backend.serve --running
if not errorlevel 1 (
  echo   FetalScan Check is already running. Opening it in your browser.
  if not defined FSC_NO_BROWSER start "" "http://127.0.0.1:%PORT%/"
  goto :end
)

"%PY%" -m app.backend.serve --port-free
if errorlevel 1 (
  echo   Port %PORT% is used by another program, so the app cannot start.
  echo   Close that program, or restart the computer, and try again.
  goto :fail
)

echo   Starting the server...
start "FetalScan Check server" /min "%PY%" -m app.backend.serve
"%PY%" -m app.backend.serve --wait 120
if errorlevel 1 (
  echo   The server did not start within two minutes. See logs\server.log
  goto :fail
)

echo   Ready. Opening http://127.0.0.1:%PORT%/ in your browser.
echo   To stop the app, run stop.bat or close the "FetalScan Check server" window.
if not defined FSC_NO_BROWSER start "" "http://127.0.0.1:%PORT%/"
goto :end

:setupfail
echo.
echo   Set-up did not finish. The details are in logs\setup.log
if not defined OFFLINE echo   Check the internet connection, or use the offline package.
rmdir /s /q "%VENV%" >nul 2>&1

:fail
echo.
pause
exit /b 1

:install_uv
echo   tools\uv.exe is missing. Installing uv @UV_VERSION@ with its official installer...
setlocal
set "UV_INSTALL_DIR=%APP%tools"
set "UV_NO_MODIFY_PATH=1"
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/@UV_VERSION@/install.ps1 | iex" >> "%APP%logs\setup.log" 2>&1
endlocal
if not exist "%UV%" if exist "%APP%tools\bin\uv.exe" copy /y "%APP%tools\bin\uv.exe" "%UV%" >nul
exit /b 0

:end
endlocal
timeout /t 5 >nul 2>&1
exit /b 0
