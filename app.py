"""App para calificar a un solicitante con la scorecard.

Uso (desde la carpeta del proyecto, después de correr entrenar.py):
    streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.scorecard import calcular_score, score_a_pd

RAIZ = Path(__file__).resolve().parent
RUTA_MODELO = RAIZ / "models" / "scorecard.joblib"

NOMBRES = {
    "cuenta_cheques": "Cuenta de cheques",
    "historial_crediticio": "Historial crediticio",
    "ahorros": "Ahorros",
    "plazo_meses": "Plazo del crédito (meses)",
    "antiguedad_empleo": "Antigüedad en el empleo",
    "proposito": "Propósito del crédito",
    "otros_planes_pago": "Otros créditos a plazos",
    "vivienda": "Vivienda",
    "pago_pct_ingreso": "Pago como % del ingreso (1 = bajo, 4 = alto)",
    "monto_credito": "Monto del crédito (DM)",
    "edad": "Edad",
    "propiedad": "Propiedad",
}

st.set_page_config(page_title="Scoring de crédito", page_icon="💳", layout="centered")
st.title("💳 Scoring de crédito")
st.caption("Scorecard entrenada con German Credit (UCI). Proyecto de portafolio, no es un producto real.")

if not RUTA_MODELO.exists():
    st.error("No encuentro el modelo. Corre primero: python entrenar.py")
    st.stop()

sc = joblib.load(RUTA_MODELO)
binner, puntos, corte = sc["binner"], sc["puntos"], sc["corte"]

st.subheader("Datos del solicitante")
solicitud = {}
col1, col2 = st.columns(2)
for i, v in enumerate(sc["variables"]):
    regla = binner.reglas[v]
    with (col1 if i % 2 == 0 else col2):
        if regla["tipo"] == "categorica":
            opciones = sorted(regla["mapa"])
            solicitud[v] = st.selectbox(NOMBRES.get(v, v), opciones, key=v)
        else:
            minimo, maximo = (1, 4) if v == "pago_pct_ingreso" else (1, 120)
            solicitud[v] = st.number_input(NOMBRES.get(v, v), min_value=minimo, max_value=maximo,
                                           value=min(max(12, minimo), maximo), step=1, key=v)

X = pd.DataFrame([solicitud])
score = float(calcular_score(binner, puntos, X)[0])
pd_cliente = float(score_a_pd(score)[0])
aprobado = score >= corte

st.divider()
c1, c2, c3 = st.columns(3)
c1.metric("Score", f"{score:.0f} pts")
c2.metric("Prob. de no pago", f"{pd_cliente:.1%}")
c3.metric("Decisión", "✅ Aprobar" if aprobado else "❌ Rechazar", help=f"Se aprueba con {corte:.0f} puntos o más")

st.subheader("¿De dónde salen los puntos?")
filas = []
for v in sc["variables"]:
    t = puntos[puntos["variable"] == v].sort_values("indice_bin")
    idx = int(binner.indice_bin(v, X[v])[0])
    fila = t.iloc[idx] if idx >= 0 else t.iloc[(t["woe"].abs()).argmin()]
    filas.append({"Variable": NOMBRES.get(v, v), "Grupo": fila["bin"], "Puntos": int(fila["puntos"]),
                  "% malos del grupo (train)": f"{fila['tasa_malos_train']:.0%}"})
st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)
st.caption("Escala: 600 puntos = momios 50:1 de pagar; cada 20 puntos los momios se duplican (PDO = 20).")
