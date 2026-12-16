@echo off
REM Manda trafico de prueba a la API (debe estar corriendo con iniciar_api.bat)
cd /d %~dp0
call .venv\Scripts\activate
python simular_trafico.py normal --resultados
python simular_trafico.py deriva --invalidas 10
start "" http://127.0.0.1:8000/monitoreo
pause
