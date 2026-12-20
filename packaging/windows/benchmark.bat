@echo off
rem FetalScan Check: measure how long one analysis takes on this computer.
setlocal EnableExtensions
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run start.bat once first, so that Python and the packages are set up.
  goto :end
)
echo Measuring, this takes under a minute...
echo.
"%PY%" -m app.backend.benchmark
echo.
echo The result is also saved in logs\benchmark.txt
:end
endlocal
pause
