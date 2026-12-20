@echo off
rem FetalScan Check: put a "FetalScan Check" icon on the desktop that starts the app.
rem Run it once. If this folder is moved, run it again.
setlocal EnableExtensions
cd /d "%~dp0"
set "FSC_APP=%~dp0"

powershell -NoProfile -Command "$app = $env:FSC_APP.TrimEnd('\'); $dir = $env:FSC_SHORTCUT_DIR; if (-not $dir) { $dir = [Environment]::GetFolderPath('Desktop') }; $lnk = Join-Path $dir 'FetalScan Check.lnk'; $s = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk); $s.TargetPath = Join-Path $app 'start.bat'; $s.WorkingDirectory = $app; $s.IconLocation = (Join-Path $app 'fetalscan.ico') + ',0'; $s.Description = 'Start FetalScan Check and open it in the browser'; $s.Save(); if (-not (Test-Path -LiteralPath $lnk)) { exit 1 }"
if errorlevel 1 (
  echo.
  echo   The desktop icon could not be created.
  echo   Instead: right-click start.bat, choose Show more options, then Send to, Desktop.
  echo.
  pause
  exit /b 1
)

echo.
echo   Done: "FetalScan Check" is now on the desktop. Double-click it to start the app.
echo   If you move this folder, run make_desktop_icon.bat again.
echo.
endlocal
timeout /t 8 >nul 2>&1
exit /b 0
