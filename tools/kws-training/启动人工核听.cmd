@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
"..\CosyVoice\.venv\Scripts\python.exe" -u review_app.py
pause
