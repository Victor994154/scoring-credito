"""Pruebas rápidas: python -m pytest -q"""
import numpy as np
import pandas as pd

from src.datos import VARIABLES_EXCLUIDAS, cargar_datos, variables_modelo
from src.metricas import ks, psi
from src.scorecard import OFFSET, score_a_pd
from src.woe import BinningWoE


def test_datos_limpios():
    df = cargar_datos()
    assert df.shape == (1000, 21)
    assert df["malo"].mean() == 0.3
    num, cat = variables_modelo(df)
    assert not set(VARIABLES_EXCLUIDAS) & set(num + cat)


def test_woe_monotono_en_plazo():
    df = cargar_datos()
    b = BinningWoE().fit(df, df["malo"], ["plazo_meses"], [])
    tasas = b.tabla_bins("plazo_meses")["tasa_malos"].values
    assert np.all(np.diff(tasas) >= 0)  # a mayor plazo, mayor riesgo


def test_categoria_nueva_no_rompe():
    df = cargar_datos()
    b = BinningWoE().fit(df, df["malo"], [], ["vivienda"])
    out = b.transform(pd.DataFrame({"vivienda": ["categoría inventada"]}))
    assert out.iloc[0, 0] == 0.0


def test_escala_score():
    # En el score base (600) los momios son 50:1 -> PD = 1/51
    assert abs(score_a_pd(600)[0] - 1 / 51) < 1e-9
    assert OFFSET < 600


def test_metricas_basicas():
    y = np.array([0, 0, 1, 1])
    assert ks(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert psi(np.arange(100), np.arange(100)) < 1e-6
