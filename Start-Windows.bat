@echo off
cd /d "%~dp0"
py -3 -m venv .venv || goto failed
.venv\Scripts\python -m pip install -r requirements.txt || goto failed
.venv\Scripts\python run.py
:failed
pause
