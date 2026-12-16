"""Exporta la scorecard entrenada a artefactos JSON listos para producción.

Por qué: el .joblib depende de la versión exacta de pandas/pyarrow con que se
guardó (es un pickle). En producción conviene un artefacto de texto, versionado
y con huella (hash), que se pueda revisar en un PR y cargar sin pandas.

Genera en produccion/artefactos/:
- scorecard_v1.json    reglas de agrupación, puntos y corte (el "modelo")
- referencia_v1.json   distribución de entrenamiento (base para medir deriva)
- muestra_prueba.json  las 300 solicitudes de prueba (para simular tráfico)

Uso (desde la carpeta scoring-credito, con el entorno del proyecto original):
    python produccion/exportar_modelo.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.datos import OBJETIVO, TRADUCCIONES, cargar_datos  # noqa: E402
from src.scorecard import FACTOR, MOMIOS_BASE, OFFSET, PDO, SCORE_BASE, calcular_score  # noqa: E402

SEMILLA = 42  # la misma partición que entrenar.py
SALIDA = Path(__file__).resolve().parent / "artefactos"
VERSION = "scorecard-v1"


def _limpio(v):
    """Convierte tipos de numpy a tipos nativos de Python para JSON."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def main():
    SALIDA.mkdir(exist_ok=True)
    sc = joblib.load(RAIZ / "models" / "scorecard.joblib")
    binner, puntos, corte, variables = sc["binner"], sc["puntos"], sc["corte"], sc["variables"]

    df = cargar_datos()
    train, test = train_test_split(df, test_size=0.3, stratify=df[OBJETIVO], random_state=SEMILLA)

    # ------------------------------------------------------------------ modelo
    vars_json = []
    for v in variables:
        regla = binner.reglas[v]
        t = puntos[puntos["variable"] == v].sort_values("indice_bin")
        grupos = [{"indice": int(f.indice_bin), "etiqueta": str(f.bin), "woe": float(f.woe),
                   "puntos": int(f.puntos), "tasa_malos_train": float(f.tasa_malos_train)}
                  for f in t.itertuples()]
        entrada = {"nombre": v, "tipo": regla["tipo"], "grupos": grupos}
        if regla["tipo"] == "numerica":
            entrada["cortes"] = [_limpio(c) for c in regla["cortes"]]
            entrada["min_train"] = _limpio(train[v].min())
            entrada["max_train"] = _limpio(train[v].max())
        else:
            entrada["mapa"] = {str(k): int(i) for k, i in regla["mapa"].items()}
            # todas las categorías válidas del dato original (contrato de datos)
            entrada["categorias_validas"] = sorted(TRADUCCIONES[v].values())
        vars_json.append(entrada)

    metricas = json.loads((RAIZ / "reports" / "metricas.json").read_text(encoding="utf-8"))
    modelo = {
        "version": VERSION,
        "creado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fuente": "models/scorecard.joblib (entrenar.py, German Credit UCI)",
        "escala": {"score_base": SCORE_BASE, "momios_base": MOMIOS_BASE, "pdo": PDO,
                   "factor": float(FACTOR), "offset": float(OFFSET)},
        "corte": float(corte),
        "variables": vars_json,
        "metricas_prueba": metricas["scorecard"]["test"],
    }

    # Verificación: el artefacto JSON debe dar exactamente el mismo score
    score_original = calcular_score(binner, puntos, test[variables])
    score_json = np.array([_score_desde_json(modelo, fila) for fila in test[variables].to_dict("records")])
    assert np.array_equal(score_original, score_json), "El JSON no reproduce la scorecard"

    texto_modelo = json.dumps(modelo, ensure_ascii=False, indent=2)
    (SALIDA / "scorecard_v1.json").write_text(texto_modelo, encoding="utf-8")
    huella = hashlib.sha256(texto_modelo.encode("utf-8")).hexdigest()[:12]

    # ------------------------------------------------------------- referencia
    score_tr = calcular_score(binner, puntos, train[variables])
    cortes_score = np.unique(np.quantile(score_tr, np.linspace(0, 1, 11)))[1:-1].tolist()
    idx = np.searchsorted(cortes_score, score_tr, side="left")
    prop_score = (np.bincount(idx, minlength=len(cortes_score) + 1) / len(score_tr)).tolist()

    dist_vars = {}
    for v in vars_json:
        n_grupos = len(v["grupos"])
        ib = binner.indice_bin(v["nombre"], train[v["nombre"]])
        dist_vars[v["nombre"]] = (np.bincount(ib, minlength=n_grupos) / len(ib)).tolist()

    referencia = {
        "version_modelo": VERSION,
        "huella_modelo": huella,
        "origen": "entrenamiento (700 solicitudes, partición 70/30 semilla 42)",
        "n": int(len(train)),
        "score": {"cortes": cortes_score, "proporciones": prop_score,
                  "media": float(score_tr.mean()), "desv": float(score_tr.std())},
        "tasa_aprobacion": float((score_tr >= corte).mean()),
        "tasa_malos": float(train[OBJETIVO].mean()),
        "variables": dist_vars,
    }
    (SALIDA / "referencia_v1.json").write_text(json.dumps(referencia, ensure_ascii=False, indent=2),
                                               encoding="utf-8")

    # ---------------------------------------------------------------- muestra
    muestra = [{**{k: _limpio(val) for k, val in fila.items()}, "id": f"prueba-{i:03d}",
                "score_esperado": int(sc_)}
               for i, (fila, sc_) in enumerate(zip(test[variables + [OBJETIVO]].to_dict("records"),
                                                    score_original))]
    (SALIDA / "muestra_prueba.json").write_text(json.dumps(muestra, ensure_ascii=False, indent=1),
                                                encoding="utf-8")

    print(f"Listo: {VERSION} (huella {huella}), corte {corte:.0f}, "
          f"aprobación en train {referencia['tasa_aprobacion']:.1%}")
    print(f"Archivos en {SALIDA}")


def _score_desde_json(modelo, fila) -> float:
    total = 0
    for v in modelo["variables"]:
        x = fila[v["nombre"]]
        if v["tipo"] == "numerica":
            i = int(np.searchsorted(v["cortes"], x, side="left"))
        else:
            i = v["mapa"][x]
        total += v["grupos"][i]["puntos"]
    return float(total)


if __name__ == "__main__":
    main()
