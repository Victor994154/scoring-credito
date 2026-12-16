"""Carga y limpieza del dataset German Credit (Statlog, UCI).

Renombra columnas al español, traduce las categorías y crea la variable
objetivo `malo` (1 = el cliente cayó en incumplimiento, 0 = pagó bien).
"""
from pathlib import Path

import pandas as pd

RUTA_DATOS = Path(__file__).resolve().parents[1] / "data" / "german_credit_raw.csv"

COLUMNAS = {
    "status_of_existing_checking_account": "cuenta_cheques",
    "duration_in_month": "plazo_meses",
    "credit_history": "historial_crediticio",
    "purpose": "proposito",
    "credit_amount": "monto_credito",
    "savings_account_and_bonds": "ahorros",
    "present_employment_since": "antiguedad_empleo",
    "installment_rate_in_percentage_of_disposable_income": "pago_pct_ingreso",
    "personal_status_and_sex": "estado_civil_sexo",
    "other_debtors_or_guarantors": "avales",
    "present_residence_since": "anios_residencia",
    "property": "propiedad",
    "age_in_years": "edad",
    "other_installment_plans": "otros_planes_pago",
    "housing": "vivienda",
    "number_of_existing_credits_at_this_bank": "num_creditos_banco",
    "job": "empleo",
    "number_of_people_being_liable_to_provide_maintenance_for": "dependientes",
    "telephone": "telefono",
    "foreign_worker": "trabajador_extranjero",
    "creditability": "creditability",
}

TRADUCCIONES = {
    "cuenta_cheques": {
        "no checking account": "sin cuenta de cheques",
        "... < 0 DM": "saldo negativo (< 0 DM)",
        "0 <= ... < 200 DM": "saldo 0 a 200 DM",
        "... >= 200 DM / salary assignments for at least 1 year": "saldo >= 200 DM o nómina >= 1 año",
    },
    "historial_crediticio": {
        "existing credits paid back duly till now": "créditos actuales al corriente",
        "critical account/ other credits existing (not at this bank)": "cuenta crítica / créditos en otros bancos",
        "delay in paying off in the past": "atrasos en el pasado",
        "all credits at this bank paid back duly": "todo pagado en este banco",
        "no credits taken/ all credits paid back duly": "sin créditos / todo pagado",
    },
    "proposito": {
        "radio/television": "radio/televisión",
        "car (new)": "auto nuevo",
        "furniture/equipment": "muebles/equipo",
        "car (used)": "auto usado",
        "business": "negocio",
        "education": "educación",
        "repairs": "reparaciones",
        "domestic appliances": "electrodomésticos",
        "others": "otros",
        "retraining": "capacitación",
    },
    "ahorros": {
        "... < 100 DM": "< 100 DM",
        "unknown/ no savings account": "sin ahorros / desconocido",
        "100 <= ... < 500 DM": "100 a 500 DM",
        "500 <= ... < 1000 DM": "500 a 1000 DM",
        "... >= 1000 DM": ">= 1000 DM",
    },
    "antiguedad_empleo": {
        "1 <= ... < 4 years": "1 a 4 años",
        "... >= 7 years": ">= 7 años",
        "4 <= ... < 7 years": "4 a 7 años",
        "... < 1 year": "< 1 año",
        "unemployed": "desempleado",
    },
    "estado_civil_sexo": {
        "male : single": "hombre soltero",
        "female : divorced/separated/married": "mujer divorciada/separada/casada",
        "male : married/widowed": "hombre casado/viudo",
        "male : divorced/separated": "hombre divorciado/separado",
    },
    "avales": {"none": "ninguno", "guarantor": "aval", "co-applicant": "co-acreditado"},
    "propiedad": {
        "car or other, not in attribute Savings account/bonds": "auto u otro bien",
        "real estate": "bien inmueble",
        "building society savings agreement/ life insurance": "ahorro para vivienda / seguro de vida",
        "unknown / no property": "sin propiedad / desconocido",
    },
    "otros_planes_pago": {"none": "ninguno", "bank": "con otro banco", "stores": "con tiendas"},
    "vivienda": {"own": "propia", "rent": "renta", "for free": "sin costo"},
    "empleo": {
        "skilled employee / official": "empleado calificado",
        "unskilled - resident": "no calificado - residente",
        "management/ self-employed/ highly qualified employee/ officer": "directivo / independiente / muy calificado",
        "unemployed/ unskilled - non-resident": "desempleado / no calificado - no residente",
    },
    "telefono": {"none": "no", "yes, registered under the customers name": "sí, a su nombre"},
    "trabajador_extranjero": {"yes": "sí", "no": "no"},
}

# Variables que NO entran al modelo por riesgo de discriminación
# (sexo/estado civil y nacionalidad). Un banco no debería decidir con ellas.
VARIABLES_EXCLUIDAS = ["estado_civil_sexo", "trabajador_extranjero"]

OBJETIVO = "malo"


def cargar_datos(ruta=RUTA_DATOS) -> pd.DataFrame:
    """Lee el CSV original y regresa un DataFrame limpio en español."""
    df = pd.read_csv(ruta)
    df = df.rename(columns=COLUMNAS)

    # Validaciones básicas de calidad
    assert df.shape == (1000, 21), f"Forma inesperada: {df.shape}"
    assert df.isna().sum().sum() == 0, "Hay valores faltantes"
    assert not df.duplicated().any(), "Hay filas duplicadas"

    for col, mapa in TRADUCCIONES.items():
        faltan = set(df[col].unique()) - set(mapa)
        assert not faltan, f"Categorías sin traducir en {col}: {faltan}"
        df[col] = df[col].map(mapa).astype(object)

    df[OBJETIVO] = (df.pop("creditability") == "bad").astype(int)
    return df


def variables_modelo(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Regresa (numéricas, categóricas) que sí pueden usarse en el modelo."""
    candidatas = [c for c in df.columns if c not in VARIABLES_EXCLUIDAS + [OBJETIVO]]
    numericas = [c for c in candidatas if pd.api.types.is_numeric_dtype(df[c])]
    categoricas = [c for c in candidatas if c not in numericas]
    return numericas, categoricas
