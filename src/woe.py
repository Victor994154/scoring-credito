"""Agrupación (binning) con Weight of Evidence (WoE) e Information Value (IV).

Es la técnica clásica de los scorecards bancarios:
- Cada variable se parte en pocos grupos (bins) con suficiente población.
- A cada grupo se le asigna su WoE = ln(% de buenos / % de malos).
  WoE > 0  -> el grupo es de menor riesgo que el promedio.
  WoE < 0  -> el grupo es de mayor riesgo que el promedio.
- El IV resume qué tanto separa la variable a buenos de malos:
  < 0.02 inútil, 0.02-0.1 débil, 0.1-0.3 media, 0.3-0.5 fuerte, > 0.5 muy fuerte.

Todo se ajusta SOLO con datos de entrenamiento para no filtrar información
del conjunto de prueba.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SUAVIZADO = 0.5  # evita ln(0) cuando un grupo no tiene buenos o malos


def _woe_iv(buenos: np.ndarray, malos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dist_b = (buenos + SUAVIZADO) / (buenos.sum() + SUAVIZADO * len(buenos))
    dist_m = (malos + SUAVIZADO) / (malos.sum() + SUAVIZADO * len(malos))
    woe = np.log(dist_b / dist_m)
    iv = (dist_b - dist_m) * woe
    return woe, iv


def _es_monotono(tasas: list[float]) -> bool:
    d = np.diff(tasas)
    return bool(np.all(d >= 0) or np.all(d <= 0))


class BinningWoE:
    """Ajusta bins + WoE para varias variables y transforma datos a WoE."""

    def __init__(self, min_pct_bin: float = 0.05, max_bins: int = 5, bins_iniciales: int = 10):
        self.min_pct_bin = min_pct_bin
        self.max_bins = max_bins
        self.bins_iniciales = bins_iniciales
        self.reglas: dict[str, dict] = {}

    # ------------------------------------------------------------------ #
    # Variables numéricas: bins por cuantiles + fusión hasta que el riesgo
    # sea monotónico (más fácil de explicar y más estable).
    # ------------------------------------------------------------------ #
    def _ajustar_numerica(self, x: pd.Series, y: pd.Series) -> dict:
        valores = np.sort(x.unique())
        if len(valores) <= self.bins_iniciales:
            cortes = list(valores[:-1])  # un bin por valor
        else:
            q = np.quantile(x, np.linspace(0, 1, self.bins_iniciales + 1)[1:-1])
            # para variables enteras (monto, edad, plazo) los cortes quedan en enteros
            q = np.round(q) if pd.api.types.is_integer_dtype(x) else np.round(q, 6)
            cortes = sorted(set(q.tolist()))
            cortes = [c for c in cortes if c < x.max()]

        n_min = self.min_pct_bin * len(x)

        def resumen(cortes_):
            idx = np.searchsorted(cortes_, x.values, side="left")
            g = pd.DataFrame({"bin": idx, "y": y.values}).groupby("bin")["y"].agg(["count", "sum"])
            g = g.reindex(range(len(cortes_) + 1), fill_value=0)
            return g["count"].values, g["sum"].values

        while cortes:
            n, malos = resumen(cortes)
            tasa = np.where(n > 0, malos / np.maximum(n, 1), 0)
            pequeno = (n < n_min) | (malos == 0) | (malos == n)
            if pequeno.any() or not _es_monotono(list(tasa)) or len(cortes) + 1 > self.max_bins:
                # fusiona el par de bins vecinos con tasa de malos más parecida,
                # dando prioridad a bins pequeños
                difs = np.abs(np.diff(tasa))
                if pequeno.any():
                    i = int(np.argmax(pequeno))
                    if i == 0:
                        j = 0
                    elif i == len(n) - 1:
                        j = i - 1
                    else:
                        j = i - 1 if difs[i - 1] <= difs[i] else i
                else:
                    j = int(np.argmin(difs))
                cortes.pop(j)
            else:
                break

        n, malos = resumen(cortes)
        buenos = n - malos
        woe, iv = _woe_iv(buenos, malos)
        etiquetas = self._etiquetas_numericas(cortes)
        return {
            "tipo": "numerica",
            "cortes": cortes,
            "tabla": pd.DataFrame({
                "bin": etiquetas, "n": n, "malos": malos, "buenos": buenos,
                "pct_poblacion": n / n.sum(), "tasa_malos": malos / n, "woe": woe, "iv": iv,
            }),
        }

    @staticmethod
    def _etiquetas_numericas(cortes: list[float]) -> list[str]:
        f = lambda v: f"{v:g}"
        if not cortes:
            return ["todos"]
        etiquetas = [f"<= {f(cortes[0])}"]
        for a, b in zip(cortes[:-1], cortes[1:]):
            etiquetas.append(f"({f(a)}, {f(b)}]")
        etiquetas.append(f"> {f(cortes[-1])}")
        return etiquetas

    # ------------------------------------------------------------------ #
    # Variables categóricas: se ordenan por tasa de malos y se agrupan
    # categorías chicas o parecidas.
    # ------------------------------------------------------------------ #
    def _ajustar_categorica(self, x: pd.Series, y: pd.Series) -> dict:
        g = pd.DataFrame({"x": x.values, "y": y.values}).groupby("x")["y"].agg(["count", "sum"])
        g["tasa"] = g["sum"] / g["count"]
        g = g.sort_values("tasa")
        grupos = [[c] for c in g.index]
        n_min = self.min_pct_bin * len(x)

        def stats(gr):
            n = np.array([g.loc[c, "count"].sum() for c in gr])
            m = np.array([g.loc[c, "sum"].sum() for c in gr])
            return n, m

        while len(grupos) > 1:
            n, m = stats(grupos)
            tasa = m / n
            pequeno = (n < n_min) | (m == 0) | (m == n)
            if not pequeno.any() and len(grupos) <= self.max_bins:
                break
            difs = np.abs(np.diff(tasa))
            if pequeno.any():
                i = int(np.argmax(pequeno))
                if i == 0:
                    j = 0
                elif i == len(n) - 1:
                    j = i - 1
                else:
                    j = i - 1 if difs[i - 1] <= difs[i] else i
            else:
                j = int(np.argmin(difs))
            grupos[j] = grupos[j] + grupos.pop(j + 1)

        n, m = stats(grupos)
        woe, iv = _woe_iv(n - m, m)
        mapa = {cat: k for k, gr in enumerate(grupos) for cat in gr}
        return {
            "tipo": "categorica",
            "mapa": mapa,
            "tabla": pd.DataFrame({
                "bin": [" | ".join(gr) for gr in grupos], "n": n, "malos": m, "buenos": n - m,
                "pct_poblacion": n / n.sum(), "tasa_malos": m / n, "woe": woe, "iv": iv,
            }),
        }

    # ------------------------------------------------------------------ #
    def fit(self, X: pd.DataFrame, y: pd.Series, numericas: list[str], categoricas: list[str]):
        self.reglas = {}
        for c in numericas:
            self.reglas[c] = self._ajustar_numerica(X[c], y)
        for c in categoricas:
            self.reglas[c] = self._ajustar_categorica(X[c], y)
        return self

    def indice_bin(self, variable: str, valores: pd.Series) -> np.ndarray:
        r = self.reglas[variable]
        if r["tipo"] == "numerica":
            return np.searchsorted(r["cortes"], pd.Series(valores).values, side="left")
        # categoría nunca vista -> -1 (se le asigna WoE 0, riesgo promedio)
        return pd.Series(valores).map(r["mapa"]).fillna(-1).astype(int).values

    def transform(self, X: pd.DataFrame, variables: list[str] | None = None) -> pd.DataFrame:
        variables = variables or list(self.reglas)
        salida = {}
        for c in variables:
            idx = self.indice_bin(c, X[c])
            woe = self.reglas[c]["tabla"]["woe"].values
            salida[c] = np.where(idx >= 0, woe[np.clip(idx, 0, len(woe) - 1)], 0.0)
        return pd.DataFrame(salida, index=X.index)

    def tabla_iv(self) -> pd.DataFrame:
        filas = [(c, r["tabla"]["iv"].sum(), len(r["tabla"])) for c, r in self.reglas.items()]
        t = pd.DataFrame(filas, columns=["variable", "iv", "num_bins"]).sort_values("iv", ascending=False)
        t["poder"] = pd.cut(t["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                            labels=["inútil", "débil", "medio", "fuerte", "muy fuerte"]).astype(str)
        return t.reset_index(drop=True)

    def tabla_bins(self, variable: str) -> pd.DataFrame:
        return self.reglas[variable]["tabla"].copy()
