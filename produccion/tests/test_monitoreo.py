import random

from servicio.monitoreo import auc, ks, psi

from .conftest import MUESTRA, VARIABLES, solicitud


def _mandar(cliente, filas, prefijo):
    lote = [{"solicitud_id": f"{prefijo}-{i}", **f} for i, f in enumerate(filas)]
    assert cliente.post("/v1/score/lote", json={"solicitudes": lote}).status_code == 200


def test_psi_y_auc_basicos():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1], [0.5, 0.5]) == 0.5
    assert ks([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_sin_datos(cliente):
    assert cliente.get("/v1/monitoreo").json()["estado"] == "sin_datos"


def test_poblacion_normal_es_estable(cliente):
    _mandar(cliente, [solicitud(i) for i in range(len(MUESTRA))], "n")
    rep = cliente.get("/v1/monitoreo").json()
    assert rep["n_solicitudes"] == 300
    assert rep["score"]["psi"] < 0.10
    assert all(v["nivel"] != "rojo" for v in rep["variables"])
    assert rep["estado"] == "verde"


def test_deriva_se_detecta(cliente):
    rnd = random.Random(1)
    filas = []
    for i in range(len(MUESTRA)):
        f = solicitud(i)
        if rnd.random() < 0.6:
            f["plazo_meses"] = 48
        if rnd.random() < 0.5:
            f["cuenta_cheques"] = "saldo negativo (< 0 DM)"
        filas.append(f)
    _mandar(cliente, filas, "d")
    rep = cliente.get("/v1/monitoreo").json()
    assert rep["score"]["psi"] > 0.25
    assert rep["estado"] == "rojo"
    rojas = {v["variable"] for v in rep["variables"] if v["nivel"] == "rojo"}
    assert {"plazo_meses", "cuenta_cheques"} <= rojas
    html = cliente.get("/monitoreo").text
    assert "Actuar" in html and "<svg" in html


def test_desempeno_con_resultados_reales(cliente):
    _mandar(cliente, [solicitud(i) for i in range(len(MUESTRA))], "r")
    res = [{"solicitud_id": f"r-{i}", "malo": m["malo"]} for i, m in enumerate(MUESTRA)]
    res.append({"solicitud_id": "no-existe", "malo": 1})
    r = cliente.post("/v1/resultados", json={"resultados": res}).json()
    assert r["guardados"] == 300 and r["solicitudes_desconocidas"] == ["no-existe"]
    d = cliente.get("/v1/monitoreo").json()["desempeno"]
    assert abs(d["gini"] - d["gini_validacion"]) < 0.05  # mismo dato de prueba => mismo Gini
    assert d["tasa_malos_aprobados"] < d["tasa_malos"]
