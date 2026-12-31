@echo off
cd /d "%~dp0"
".\venv\Scripts\python.exe" tools\start_charlie.py --charlie
if errorlevel 1 pause
