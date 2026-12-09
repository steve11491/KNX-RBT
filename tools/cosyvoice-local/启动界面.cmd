@echo off
chcp 65001 >nul
set "PYTHONUTF8=1"
set "TEMP=%~dp0runtime\temp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
cd /d "%~dp0"
"%~dp0..\CosyVoice\.venv\Scripts\python.exe" -u "%~dp0app.py"
if errorlevel 1 pause
