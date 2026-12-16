"""Genera el reporte de monitoreo como archivo HTML, sin levantar la API.

Uso (desde la carpeta produccion):
    python -m servicio.reporte                      # usa registros/predicciones.db
    python -m servicio.reporte --desde 2026-12-01 --salida reporte.html
"""
import argparse
import json
from pathlib import Path

from . import config
from .modelo import Scorecard
from .monitoreo import cargar_referencia, html_reporte, reporte
from .registro import Registro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registro", default=config.RUTA_REGISTRO)
    ap.add_argument("--desde", default=None)
    ap.add_argument("--salida", default="reporte_monitoreo.html")
    args = ap.parse_args()
    if not Path(args.registro).exists():
        raise SystemExit(f"No encuentro la bitácora {args.registro}. Corre la API y manda solicitudes primero.")
    rep = reporte(Scorecard(config.RUTA_MODELO), cargar_referencia(config.RUTA_REFERENCIA),
                  Registro(args.registro), args.desde)
    Path(args.salida).write_text(html_reporte(rep), encoding="utf-8")
    print(f"Estado: {rep['estado']} · {rep['n_solicitudes']} solicitudes")
    for a in rep["alertas"]:
        print(f"  [{a['nivel']}] {a['mensaje']}")
    print(f"Reporte guardado en {args.salida}")
    Path(args.salida).with_suffix(".json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
