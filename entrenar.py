"""Pipeline completo del proyecto de scoring de crédito.

Uso:
    python entrenar.py

Genera:
    reports/   métricas, tablas y gráficas
    models/    scorecard y XGBoost entrenados (los usa app.py)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src import graficas
from src.datos import OBJETIVO, VARIABLES_EXCLUIDAS, cargar_datos, variables_modelo
from src.metricas import psi, resumen_metricas, tabla_calibracion, tabla_cortes
from src.scorecard import FACTOR, OFFSET, PDO, SCORE_BASE, calcular_score, tabla_puntos
from src.woe import BinningWoE

SEMILLA = 42
RAIZ = Path(__file__).resolve().parent
REPORTES = RAIZ / "reports"
FIGURAS = REPORTES / "figuras"
MODELOS = RAIZ / "models"
IV_MINIMO = 0.02
CORR_MAXIMA = 0.7
P_VALOR_MAX = 0.10


# ---------------------------------------------------------------------------
# 1. Datos
# ---------------------------------------------------------------------------
def preparar():
    df = cargar_datos()
    numericas, categoricas = variables_modelo(df)
    train, test = train_test_split(df, test_size=0.3, stratify=df[OBJETIVO], random_state=SEMILLA)
    return df, train, test, numericas, categoricas


# ---------------------------------------------------------------------------
# 2. Scorecard: WoE + selección de variables + regresión logística
# ---------------------------------------------------------------------------
def seleccionar_variables(binner, X_woe, y):
    """IV mínimo -> quitar variables muy correlacionadas -> logística con
    eliminación hacia atrás (signo incorrecto o p-valor alto)."""
    tiv = binner.tabla_iv()
    candidatas = tiv.loc[tiv["iv"] >= IV_MINIMO, "variable"].tolist()  # ordenadas por IV

    elegidas = []
    for v in candidatas:
        if all(abs(X_woe[v].corr(X_woe[e])) < CORR_MAXIMA for e in elegidas):
            elegidas.append(v)

    bitacora = []
    while True:
        modelo = sm.Logit(y.values, sm.add_constant(X_woe[elegidas])).fit(disp=0)
        coefs = modelo.params.drop("const")
        pvals = modelo.pvalues.drop("const")
        # Con WoE = ln(%buenos/%malos), el coeficiente para P(malo) debe ser negativo
        signo_malo = coefs[coefs > 0]
        if len(signo_malo):
            v = signo_malo.idxmax()
            bitacora.append(f"{v}: sale por signo contrario ({coefs[v]:+.3f})")
        elif pvals.max() > P_VALOR_MAX:
            v = pvals.idxmax()
            bitacora.append(f"{v}: sale por p-valor {pvals[v]:.3f} > {P_VALOR_MAX}")
        else:
            break
        elegidas.remove(v)
    return elegidas, modelo, bitacora


def entrenar_scorecard(train, numericas, categoricas):
    y = train[OBJETIVO]
    binner = BinningWoE().fit(train, y, numericas, categoricas)
    X_woe = binner.transform(train)
    variables, modelo, bitacora = seleccionar_variables(binner, X_woe, y)
    coefs = modelo.params.drop("const").to_dict()
    intercepto = float(modelo.params["const"])
    puntos = tabla_puntos(binner, variables, coefs, intercepto)
    return {"binner": binner, "variables": variables, "modelo": modelo, "coefs": coefs,
            "intercepto": intercepto, "puntos": puntos, "bitacora": bitacora}


def pd_scorecard(sc, X):
    """Probabilidad de no pago con la logística (sin redondear puntos)."""
    X_woe = sc["binner"].transform(X, sc["variables"])
    z = sc["intercepto"] + sum(sc["coefs"][v] * X_woe[v] for v in sc["variables"])
    return 1 / (1 + np.exp(-z.values))


# ---------------------------------------------------------------------------
# 3. Modelo retador: XGBoost
# ---------------------------------------------------------------------------
def matriz_xgb(X, numericas, categoricas, columnas=None):
    M = pd.get_dummies(X[numericas + categoricas], columns=categoricas, dtype=float)
    # XGBoost no acepta "<", "[" o "]" en los nombres de columnas
    M.columns = [str(c).replace("<", "menor").replace("[", "(").replace("]", ")") for c in M.columns]
    if columnas is not None:
        M = M.reindex(columns=columnas, fill_value=0.0)
    return M


def entrenar_xgb(train, numericas, categoricas):
    M = matriz_xgb(train, numericas, categoricas)
    base = XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", random_state=SEMILLA,
                         n_jobs=4)
    rejilla = {"max_depth": [2, 3, 4], "min_child_weight": [1, 5], "n_estimators": [150, 300],
               "reg_lambda": [1, 10]}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    gs = GridSearchCV(base, rejilla, scoring="roc_auc", cv=cv, n_jobs=1)
    gs.fit(M, train[OBJETIVO])
    return {"modelo": gs.best_estimator_, "columnas": list(M.columns), "mejores": gs.best_params_,
            "auc_cv": float(gs.best_score_)}


def importancia_permutacion(xgb, test, numericas, categoricas, repeticiones=30):
    """Revuelve una variable original (antes del one-hot) y mide la caída del AUC."""
    rng = np.random.default_rng(SEMILLA)
    y = test[OBJETIVO].values
    base = roc_auc_score(y, xgb["modelo"].predict_proba(
        matriz_xgb(test, numericas, categoricas, xgb["columnas"]))[:, 1])
    filas = []
    for v in numericas + categoricas:
        caidas = []
        for _ in range(repeticiones):
            T = test.copy()
            T[v] = rng.permutation(T[v].values)
            p = xgb["modelo"].predict_proba(matriz_xgb(T, numericas, categoricas, xgb["columnas"]))[:, 1]
            caidas.append(base - roc_auc_score(y, p))
        filas.append({"variable": v, "caida_auc": np.mean(caidas), "desv": np.std(caidas)})
    return pd.DataFrame(filas).sort_values("caida_auc", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Validación cruzada de ambos modelos (todo el pipeline dentro de cada fold)
# ---------------------------------------------------------------------------
def validacion_cruzada(train, numericas, categoricas, params_xgb):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    res = {"scorecard": [], "xgboost": []}
    for i_tr, i_va in cv.split(train, train[OBJETIVO]):
        tr, va = train.iloc[i_tr], train.iloc[i_va]
        sc = entrenar_scorecard(tr, numericas, categoricas)
        res["scorecard"].append(roc_auc_score(va[OBJETIVO], pd_scorecard(sc, va)))
        cols = list(matriz_xgb(tr, numericas, categoricas).columns)
        m = XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="logloss", random_state=SEMILLA, n_jobs=4, **params_xgb)
        m.fit(matriz_xgb(tr, numericas, categoricas), tr[OBJETIVO])
        p = m.predict_proba(matriz_xgb(va, numericas, categoricas, cols))[:, 1]
        res["xgboost"].append(roc_auc_score(va[OBJETIVO], p))
    return {k: {"auc_media": round(float(np.mean(v)), 4), "auc_desv": round(float(np.std(v)), 4),
                "gini_media": round(float(2 * np.mean(v) - 1), 4)} for k, v in res.items()}


# ---------------------------------------------------------------------------
# 5. Punto de corte
# ---------------------------------------------------------------------------
def elegir_corte(score_train, y_train, aprobacion_minima=0.5):
    """Se elige con TRAIN el corte que minimiza el costo esperado (5:1),
    sujeto a aprobar al menos `aprobacion_minima` de las solicitudes
    (la matriz 5:1 no incluye el ingreso por intereses, así que sin piso
    el modelo rechazaría demasiado para un negocio real)."""
    cortes = np.arange(np.floor(score_train.min()), np.ceil(score_train.max()) + 1, 1)
    t = tabla_cortes(score_train, y_train, cortes)
    sin_piso = t.loc[t["costo_por_solicitud"].idxmin()]
    t = t[t["tasa_aprobacion"] >= aprobacion_minima]
    elegido = t.loc[t["costo_por_solicitud"].idxmin()]
    return float(elegido["corte"]), {"corte": float(sin_piso["corte"]),
                                     "tasa_aprobacion_train": round(float(sin_piso["tasa_aprobacion"]), 4),
                                     "tasa_malos_aprobados_train": round(float(sin_piso["tasa_malos_aprobados"]), 4)}


def tabla_bandas(score_train, score_test, y_test, n_bandas=10):
    """Bandas de score (deciles de train) con su tasa de malos en prueba."""
    cortes = np.unique(np.quantile(score_train, np.linspace(0, 1, n_bandas + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    banda = pd.cut(score_test, cortes, include_lowest=True)
    t = pd.DataFrame({"banda": banda, "malo": np.asarray(y_test), "score": score_test})
    g = t.groupby("banda", observed=True).agg(clientes=("malo", "size"), malos=("malo", "sum"),
                                              score_min=("score", "min"), score_max=("score", "max"))
    g["tasa_malos"] = g["malos"] / g["clientes"]
    g = g.iloc[::-1]  # de mejor a peor score
    g["aprobacion_acumulada"] = g["clientes"].cumsum() / g["clientes"].sum()
    g["tasa_malos_acumulada"] = g["malos"].cumsum() / g["clientes"].cumsum()
    g.index = g.index.astype(str)
    return g.reset_index()


# ---------------------------------------------------------------------------
def main():
    for d in (REPORTES, FIGURAS, MODELOS):
        d.mkdir(parents=True, exist_ok=True)

    print("1) Cargando y explorando datos…")
    df, train, test, numericas, categoricas = preparar()
    graficas.eda(df, FIGURAS / "01_exploracion.png")
    resumen_eda = {
        "filas": len(df), "columnas_originales": 20, "faltantes": 0,
        "tasa_malos_total": round(float(df[OBJETIVO].mean()), 4),
        "train": len(train), "test": len(test),
        "tasa_malos_train": round(float(train[OBJETIVO].mean()), 4),
        "tasa_malos_test": round(float(test[OBJETIVO].mean()), 4),
        "variables_excluidas_por_equidad": VARIABLES_EXCLUIDAS,
    }

    print("2) Scorecard (WoE + logística)…")
    sc = entrenar_scorecard(train, numericas, categoricas)
    tiv = sc["binner"].tabla_iv()
    tiv.to_csv(REPORTES / "information_value.csv", index=False)
    graficas.iv(tiv, FIGURAS / "02_information_value.png")
    graficas.woe_variables(sc["binner"], sc["variables"], FIGURAS / "03_riesgo_por_grupo.png")
    sc["puntos"].to_csv(REPORTES / "scorecard_puntos.csv", index=False)
    (REPORTES / "logistica_resumen.txt").write_text(
        str(sc["modelo"].summary()) + "\n\nEliminación de variables:\n" + "\n".join(sc["bitacora"]),
        encoding="utf-8")

    score_tr = calcular_score(sc["binner"], sc["puntos"], train)
    score_te = calcular_score(sc["binner"], sc["puntos"], test)
    pd_te = pd_scorecard(sc, test)
    pd_tr = pd_scorecard(sc, train)

    print("3) XGBoost (búsqueda de hiperparámetros con CV)…")
    xgb = entrenar_xgb(train, numericas, categoricas)
    p_xgb_te = xgb["modelo"].predict_proba(matriz_xgb(test, numericas, categoricas, xgb["columnas"]))[:, 1]
    p_xgb_tr = xgb["modelo"].predict_proba(matriz_xgb(train, numericas, categoricas, xgb["columnas"]))[:, 1]
    imp = importancia_permutacion(xgb, test, numericas, categoricas)
    imp.to_csv(REPORTES / "xgboost_importancia.csv", index=False)
    graficas.importancia(imp, FIGURAS / "08_xgboost_importancia.png")

    print("4) Validación cruzada…")
    cv = validacion_cruzada(train, numericas, categoricas, xgb["mejores"])

    print("5) Métricas, calibración y corte…")
    m_sc_te, m_sc_tr = resumen_metricas(test[OBJETIVO], pd_te), resumen_metricas(train[OBJETIVO], pd_tr)
    m_x_te, m_x_tr = resumen_metricas(test[OBJETIVO], p_xgb_te), resumen_metricas(train[OBJETIVO], p_xgb_tr)
    graficas.roc(test[OBJETIVO], pd_te, p_xgb_te, m_sc_te, m_x_te, FIGURAS / "04_roc.png")
    graficas.ks_y_distribucion(score_te, test[OBJETIVO], FIGURAS / "05_score_y_ks.png")
    cal_sc = tabla_calibracion(test[OBJETIVO], pd_te)
    cal_x = tabla_calibracion(test[OBJETIVO], p_xgb_te)
    graficas.calibracion(cal_sc, cal_x, FIGURAS / "06_calibracion.png")
    pd.concat([cal_sc.assign(modelo="scorecard"), cal_x.assign(modelo="xgboost")]) \
        .to_csv(REPORTES / "calibracion.csv", index=False)

    corte, corte_sin_piso = elegir_corte(score_tr, train[OBJETIVO].values)
    cortes = np.arange(np.floor(score_te.min()), np.ceil(score_te.max()) + 1, 1)
    t_cortes = tabla_cortes(score_te, test[OBJETIVO].values, cortes)
    t_cortes.to_csv(REPORTES / "tabla_cortes_prueba.csv", index=False)
    graficas.tradeoff(t_cortes, corte, FIGURAS / "07_aprobacion_vs_malos.png")
    bandas = tabla_bandas(score_tr, score_te, test[OBJETIVO])
    bandas.to_csv(REPORTES / "bandas_score.csv", index=False)

    y_te = test[OBJETIVO].values
    aprobado_sc = score_te >= corte
    tasa_aprob = aprobado_sc.mean()
    # XGBoost al MISMO % de aprobación para compararlos justo
    umbral_x = np.quantile(p_xgb_te, tasa_aprob)
    aprobado_x = p_xgb_te <= umbral_x
    # Comparación "sin modelo": aprobar a todos
    cm = confusion_matrix(y_te, (~aprobado_sc).astype(int), labels=[0, 1])

    def resumen_decision(aprobado):
        return {"tasa_aprobacion": round(float(aprobado.mean()), 4),
                "tasa_malos_aprobados": round(float(y_te[aprobado].mean()), 4),
                "malos_detectados": round(float(1 - y_te[aprobado].sum() / y_te.sum()), 4),
                "buenos_rechazados": round(float((~aprobado & (y_te == 0)).sum() / (y_te == 0).sum()), 4)}

    resultados = {
        "datos": resumen_eda,
        "escala_score": {"score_base": SCORE_BASE, "momios_base": "50:1", "pdo": PDO,
                         "factor": round(FACTOR, 4), "offset": round(OFFSET, 4)},
        "scorecard": {"variables": sc["variables"], "num_variables": len(sc["variables"]),
                      "train": m_sc_tr, "test": m_sc_te, "cv_train": cv["scorecard"],
                      "eliminacion": sc["bitacora"]},
        "xgboost": {"mejores_parametros": xgb["mejores"], "auc_cv_busqueda": round(xgb["auc_cv"], 4),
                    "train": m_x_tr, "test": m_x_te, "cv_train": cv["xgboost"]},
        "estabilidad_psi_score_train_vs_test": round(psi(score_tr, score_te), 4),
        "corte": {
            "puntos": corte, "criterio": "mínimo costo esperado en train (costo 5 por malo aprobado, 1 por bueno rechazado), aprobando >= 50%",
            "corte_costo_minimo_sin_piso": corte_sin_piso,
            "scorecard_prueba": resumen_decision(aprobado_sc),
            "xgboost_mismo_pct_aprobacion": resumen_decision(aprobado_x),
            "aprobar_a_todos": {"tasa_aprobacion": 1.0, "tasa_malos_aprobados": round(float(y_te.mean()), 4)},
            "matriz_confusion_scorecard": {"buenos_aprobados": int(cm[0, 0]), "buenos_rechazados": int(cm[0, 1]),
                                           "malos_aprobados": int(cm[1, 0]), "malos_rechazados": int(cm[1, 1])},
        },
        "rango_score_prueba": [float(score_te.min()), float(score_te.max())],
    }
    (REPORTES / "metricas.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False),
                                            encoding="utf-8")

    joblib.dump({"binner": sc["binner"], "variables": sc["variables"], "coefs": sc["coefs"],
                 "intercepto": sc["intercepto"], "puntos": sc["puntos"], "corte": corte},
                MODELOS / "scorecard.joblib")
    joblib.dump(xgb, MODELOS / "xgboost.joblib")

    print("\nListo. Resumen:")
    print(json.dumps({k: resultados[k] for k in ("scorecard", "xgboost", "corte")}, indent=2,
                     ensure_ascii=False))
    return resultados


if __name__ == "__main__":
    main()
