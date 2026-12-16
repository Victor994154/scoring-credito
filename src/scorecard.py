"""Convierte la regresión logística sobre WoE en una tarjeta de puntos.

Escala estándar de la industria:
- Score base de 600 puntos cuando los momios son 50 buenos : 1 malo.
- PDO (points to double the odds) = 20: cada 20 puntos más, los momios
  de que el cliente pague se duplican.
"""
import numpy as np
import pandas as pd

SCORE_BASE = 600
MOMIOS_BASE = 50
PDO = 20

FACTOR = PDO / np.log(2)
OFFSET = SCORE_BASE - FACTOR * np.log(MOMIOS_BASE)


def tabla_puntos(binner, variables: list[str], coeficientes: dict, intercepto: float) -> pd.DataFrame:
    """Puntos por cada grupo de cada variable.

    El modelo estima logit(PD) = b0 + sum(bi * WoE_i), y ln(momios de pagar)
    = -logit(PD). Repartimos el intercepto en partes iguales entre variables.
    """
    n = len(variables)
    filas = []
    for v in variables:
        t = binner.tabla_bins(v)
        b = coeficientes[v]
        puntos = -FACTOR * b * t["woe"] + (OFFSET - FACTOR * intercepto) / n
        for k, (_, fila) in enumerate(t.iterrows()):
            filas.append({
                "variable": v, "indice_bin": k, "bin": fila["bin"], "woe": round(fila["woe"], 4),
                "tasa_malos_train": round(fila["tasa_malos"], 4), "puntos": int(round(puntos.iloc[k])),
            })
    return pd.DataFrame(filas)


def calcular_score(binner, puntos: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """Score total = suma de puntos de cada variable según el grupo del cliente."""
    total = np.zeros(len(X))
    for v, t in puntos.groupby("variable"):
        p = t.sort_values("indice_bin")["puntos"].values
        idx = binner.indice_bin(v, X[v])
        # categoría nueva -> puntos del grupo con WoE más cercano a 0 (riesgo promedio)
        neutro = p[np.argmin(np.abs(t.sort_values("indice_bin")["woe"].values))]
        total += np.where(idx >= 0, p[np.clip(idx, 0, len(p) - 1)], neutro)
    return total


def score_a_pd(score) -> np.ndarray:
    """Probabilidad de incumplimiento implícita en un score."""
    momios_pagar = np.exp((np.atleast_1d(np.asarray(score, dtype=float)) - OFFSET) / FACTOR)
    return 1 / (1 + momios_pagar)
