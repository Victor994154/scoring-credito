"""Pruebas de la API: python -m pytest -q   (desde la carpeta produccion)"""
from .conftest import MUESTRA, solicitud


def test_salud(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200 and r.json()["estado"] == "ok"


def test_score_devuelve_todo(cliente):
    r = cliente.post("/v1/score", json={"solicitud_id": "a1", **solicitud(0)})
    assert r.status_code == 200
    d = r.json()
    assert d["solicitud_id"] == "a1"
    assert d["decision"] == ("aprobar" if d["score"] >= d["corte"] else "rechazar")
    assert 0 < d["probabilidad_no_pago"] < 1
    assert len(d["detalle"]) == 9
    perdidas = [x["puntos_perdidos"] for x in d["razones"]]
    assert len(perdidas) <= 3 and perdidas == sorted(perdidas, reverse=True)
    assert all(p > 0 for p in perdidas)


def test_misma_calificacion_que_el_modelo_original(cliente):
    """Paridad: la API reproduce el score de la scorecard entrenada en las 300 de prueba."""
    lote = [{"solicitud_id": m["id"], **solicitud(i)} for i, m in enumerate(MUESTRA)]
    r = cliente.post("/v1/score/lote", json={"solicitudes": lote})
    assert r.status_code == 200
    obtenidos = [x["score"] for x in r.json()["resultados"]]
    assert obtenidos == [m["score_esperado"] for m in MUESTRA]


def test_peor_score_mas_probabilidad(cliente):
    a = cliente.post("/v1/score", json=solicitud(0)).json()
    b = cliente.post("/v1/score", json=solicitud(0, cuenta_cheques="saldo negativo (< 0 DM)",
                                                   plazo_meses=60)).json()
    assert b["score"] < a["score"] and b["probabilidad_no_pago"] > a["probabilidad_no_pago"]


def test_categoria_invalida_se_rechaza_y_se_registra(cliente):
    r = cliente.post("/v1/score", json=solicitud(0, vivienda="Renta"))
    assert r.status_code == 422
    rep = cliente.get("/v1/monitoreo").json()
    assert rep["calidad_datos"]["rechazadas_por_validacion"] == 1
    assert "vivienda" in rep["calidad_datos"]["campos_con_errores"]


def test_rangos_y_campos(cliente):
    assert cliente.post("/v1/score", json=solicitud(0, plazo_meses=0)).status_code == 422
    assert cliente.post("/v1/score", json=solicitud(0, pago_pct_ingreso=5)).status_code == 422
    assert cliente.post("/v1/score", json=solicitud(0, campo_raro=1)).status_code == 422
    sin_campo = solicitud(0)
    del sin_campo["ahorros"]
    assert cliente.post("/v1/score", json=sin_campo).status_code == 422


def test_advertencia_fuera_de_rango(cliente):
    d = cliente.post("/v1/score", json=solicitud(0, plazo_meses=100)).json()
    assert d["advertencias"] and "fuera de lo visto" in d["advertencias"][0]


def test_lote_vacio_se_rechaza(cliente):
    assert cliente.post("/v1/score/lote", json={"solicitudes": []}).status_code == 422


def test_clave_de_api(cliente_con_clave):
    assert cliente_con_clave.get("/salud").status_code == 200
    assert cliente_con_clave.post("/v1/score", json=solicitud(0)).status_code == 401
    r = cliente_con_clave.post("/v1/score", json=solicitud(0), headers={"X-API-Key": "secreta"})
    assert r.status_code == 200
    assert cliente_con_clave.get("/monitoreo?clave=secreta").status_code == 200


def test_info_modelo(cliente):
    d = cliente.get("/v1/modelo").json()
    assert d["version"] == "scorecard-v1" and d["corte"] == 520
