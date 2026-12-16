@echo off
REM Crea el entorno, instala dependencias, entrena y abre la app (Windows)
cd /d %~dp0
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate
python -m pip install -r requirements.txt
python entrenar.py
streamlit run app.py
