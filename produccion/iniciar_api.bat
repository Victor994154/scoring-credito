@echo off
REM Levanta la API de scoring en tu laptop (Windows) y abre la documentacion
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install -q -r requirements-dev.txt
start "" http://127.0.0.1:8000/docs
uvicorn servicio.main:app --port 8000
