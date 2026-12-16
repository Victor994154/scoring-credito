# Imagen de la API de scoring. Construir desde la carpeta produccion:
#   docker build -t scoring-api .
#   docker run -p 8000:8000 scoring-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    RUTA_REGISTRO=/app/registros/predicciones.db

WORKDIR /app

# Dependencias primero: Docker reutiliza esta capa si solo cambia el código
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY servicio/ servicio/
COPY artefactos/scorecard_v1.json artefactos/referencia_v1.json artefactos/

# No correr como root dentro del contenedor
RUN useradd --create-home api && mkdir -p /app/registros && chown -R api /app/registros
USER api

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/salud')"

# La nube define PORT; en local se usa 8000
CMD ["sh", "-c", "uvicorn servicio.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
