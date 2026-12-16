import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from servicio.main import crear_app

BASE = Path(__file__).resolve().parents[1]
MUESTRA = json.loads((BASE / "artefactos" / "muestra_prueba.json").read_text(encoding="utf-8"))
VARIABLES = ["cuenta_cheques", "historial_crediticio", "ahorros", "plazo_meses", "antiguedad_empleo",
             "proposito", "otros_planes_pago", "vivienda", "pago_pct_ingreso"]


def solicitud(i=0, **cambios):
    base = {k: MUESTRA[i][k] for k in VARIABLES}
    base.update(cambios)
    return base


@pytest.fixture
def cliente(tmp_path):
    app = crear_app(ruta_registro=tmp_path / "pruebas.db", api_key="")
    with TestClient(app) as c:
        yield c


@pytest.fixture
def cliente_con_clave(tmp_path):
    app = crear_app(ruta_registro=tmp_path / "pruebas.db", api_key="secreta")
    with TestClient(app) as c:
        yield c
