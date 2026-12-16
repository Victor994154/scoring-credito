"""Configuración por variables de entorno (así se configura igual en tu laptop,
en Docker y en la nube, sin tocar el código)."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

RUTA_MODELO = Path(os.getenv("RUTA_MODELO", BASE / "artefactos" / "scorecard_v1.json"))
RUTA_REFERENCIA = Path(os.getenv("RUTA_REFERENCIA", BASE / "artefactos" / "referencia_v1.json"))
RUTA_REGISTRO = os.getenv("RUTA_REGISTRO", str(BASE / "registros" / "predicciones.db"))
# Si se define, las rutas /v1/* y /monitoreo piden la cabecera X-API-Key.
API_KEY = os.getenv("API_KEY") or None
