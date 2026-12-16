@echo off
REM Corre las pruebas automaticas
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install -q -r requirements-dev.txt
python -m pytest -q
pause
