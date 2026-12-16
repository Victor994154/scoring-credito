"""Manda solicitudes de prueba a la API para ver el monitoreo en acción.

Escenarios:
  normal  -> las 300 solicitudes de prueba, tal cual (la población no cambió)
  deriva  -> las mismas, pero con plazos más largos, más cuentas en negativo y
             más gente que renta (simula que el banco empezó a atraer otro perfil)

Uso (con la API corriendo):
  python simular_trafico.py normal --resultados
  python simular_trafico.py deriva --invalidas 10
  python simular_trafico.py deriva --url https://tu-api.onrender.com --clave TU_CLAVE

Solo usa la librería estándar de Python.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import urllib.error
import urllib.request
from pathlib import Path

MUESTRA = Path(__file__).resolve().parent / "artefactos" / "muestra_prueba.json"
VARIABLES = ["cuenta_cheques", "historial_crediticio", "ahorros", "plazo_meses", "antiguedad_empleo",
             "proposito", "otros_planes_pago", "vivienda", "pago_pct_ingreso"]


def llamar(url: str, ruta: str, cuerpo: dict, clave: str | None):
    req = urllib.request.Request(url.rstrip("/") + ruta, data=json.dumps(cuerpo).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json", **({"X-API-Key": clave} if clave else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def con_deriva(filas: list[dict], semilla: int) -> list[dict]:
    rnd = random.Random(semilla)
    salida = []
    for f in filas:
        f = dict(f)
        if rnd.random() < 0.6:
            f["plazo_meses"] = rnd.choice([36, 42, 48, 60])
        if rnd.random() < 0.5:
            f["cuenta_cheques"] = "saldo negativo (< 0 DM)"
        if rnd.random() < 0.5:
            f["vivienda"] = "renta"
        salida.append(f)
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("escenario", choices=["normal", "deriva"])
    ap.add_argument("--url", default=os.getenv("URL_API", "http://127.0.0.1:8000"))
    ap.add_argument("--clave", default=os.getenv("API_KEY"))
    ap.add_argument("--resultados", action="store_true",
                    help="después de calificar, manda si cada cliente pagó o no (para medir el Gini)")
    ap.add_argument("--invalidas", type=int, default=0, help="manda N solicitudes con errores a propósito")
    ap.add_argument("--semilla", type=int, default=7)
    args = ap.parse_args()

    muestra = json.loads(MUESTRA.read_text(encoding="utf-8"))
    filas = [{k: m[k] for k in VARIABLES} for m in muestra]
    if args.escenario == "deriva":
        filas = con_deriva(filas, args.semilla)
    prefijo = f"{args.escenario}-{args.semilla}"
    solicitudes = [{"solicitud_id": f"{prefijo}-{m['id']}", **f} for m, f in zip(muestra, filas)]

    estado, resp = llamar(args.url, "/v1/score/lote", {"solicitudes": solicitudes}, args.clave)
    if estado != 200:
        raise SystemExit(f"Error {estado}: {resp}")
    print(f"Calificadas {resp['n']} solicitudes ({args.escenario}); aprobadas {resp['aprobados']} "
          f"({resp['aprobados'] / resp['n']:.0%}).")

    if args.resultados:
        res = [{"solicitud_id": f"{prefijo}-{m['id']}", "malo": int(m["malo"])} for m in muestra]
        estado, r = llamar(args.url, "/v1/resultados", {"resultados": res}, args.clave)
        print(f"Resultados reales registrados: {r.get('guardados')}")

    if args.invalidas:
        rnd = random.Random(args.semilla)
        errores = [("vivienda", "Renta"), ("plazo_meses", 0), ("pago_pct_ingreso", 9), ("ahorros", None)]
        for i in range(args.invalidas):
            campo, valor = rnd.choice(errores)
            mala = dict(solicitudes[i], solicitud_id=f"{prefijo}-mala-{i}", **{campo: valor})
            llamar(args.url, "/v1/score", mala, args.clave)
        print(f"Mandé {args.invalidas} solicitudes inválidas (deben regresar error 422).")

    print(f"Ve el tablero en {args.url.rstrip('/')}/monitoreo")


if __name__ == "__main__":
    main()
