@echo off
cd /d "%~dp0"
".\venv\Scripts\python.exe" -m metal_girl --doomer
if errorlevel 1 pause
