"""Métricas que usa un área de riesgo de crédito para validar un modelo."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def ks(y, p) -> float:
    """Kolmogorov-Smirnov: máxima separación entre la distribución acumulada
    de buenos y malos. En banca, KS > 0.3 suele considerarse aceptable."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def resumen_metricas(y, p) -> dict:
    """p = probabilidad estimada de ser MALO (incumplir)."""
    auc = roc_auc_score(y, p)
    return {
        "auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "ks": round(ks(y, p), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def psi(esperado, actual, bins: int = 10) -> float:
    """Population Stability Index entre dos distribuciones de score.
    < 0.1 estable, 0.1-0.25 vigilar, > 0.25 cambio importante."""
    esperado, actual = np.asarray(esperado), np.asarray(actual)
    cortes = np.unique(np.quantile(esperado, np.linspace(0, 1, bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    e = np.histogram(esperado, cortes)[0] / len(esperado)
    a = np.histogram(actual, cortes)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def tabla_calibracion(y, p, bins: int = 5) -> pd.DataFrame:
    """Compara la probabilidad promedio predicha vs. la tasa real de malos por grupo."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["grupo"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False) + 1
    t = df.groupby("grupo").agg(n=("y", "size"), pd_predicha=("p", "mean"), tasa_real=("y", "mean"))
    return t.reset_index()


def tabla_cortes(score, y, cortes, costo_malo_aprobado: float = 5.0,
                 costo_bueno_rechazado: float = 1.0) -> pd.DataFrame:
    """Para cada punto de corte (se aprueba si score >= corte) calcula
    tasa de aprobación, tasa de malos entre aprobados y costo esperado.

    La matriz de costos 5:1 viene de la documentación original del dataset:
    aprobar a alguien que no paga cuesta 5 veces más que rechazar a alguien
    que sí habría pagado.
    """
    score, y = np.asarray(score), np.asarray(y)
    filas = []
    for c in cortes:
        aprobado = score >= c
        n_ap = aprobado.sum()
        malos_ap = (y[aprobado] == 1).sum()
        buenos_rech = (y[~aprobado] == 0).sum()
        costo = (costo_malo_aprobado * malos_ap + costo_bueno_rechazado * buenos_rech) / len(y)
        filas.append({
            "corte": c,
            "tasa_aprobacion": n_ap / len(y),
            "tasa_malos_aprobados": malos_ap / n_ap if n_ap else np.nan,
            "malos_capturados": 1 - malos_ap / max((y == 1).sum(), 1),
            "buenos_rechazados": buenos_rech / max((y == 0).sum(), 1),
            "costo_por_solicitud": costo,
        })
    return pd.DataFrame(filas)
