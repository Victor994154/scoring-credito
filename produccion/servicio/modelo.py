"""La scorecard en Python puro: sin pandas, sin pickle, solo el JSON versionado.

Así la imagen de Docker pesa poco, arranca rápido y el modelo que corre en
producción es exactamente el archivo que se revisó en el repositorio.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

NOMBRES = {
    "cuenta_cheques": "Cuenta de cheques",
    "historial_crediticio": "Historial crediticio",
    "ahorros": "Ahorros",
    "plazo_meses": "Plazo del crédito",
    "antiguedad_empleo": "Antigüedad en el empleo",
    "proposito": "Propósito del crédito",
    "otros_planes_pago": "Otros créditos a plazos",
    "vivienda": "Vivienda",
    "pago_pct_ingreso": "Pago como % del ingreso",
}


@dataclass
class Resultado:
    score: int
    probabilidad_no_pago: float
    decision: str
    detalle: list[dict]
    razones: list[dict]
    advertencias: list[str]
    grupos: dict[str, int]


class Scorecard:
    def __init__(self, ruta: str | Path):
        texto = Path(ruta).read_text(encoding="utf-8")
        self.huella = hashlib.sha256(texto.encode("utf-8")).hexdigest()[:12]
        self.datos = json.loads(texto)
        self.version: str = self.datos["version"]
        self.corte: float = self.datos["corte"]
        self.escala: dict = self.datos["escala"]
        self.variables: list[dict] = self.datos["variables"]
        self._validar_artefacto()

    def _validar_artefacto(self):
        """Falla al arrancar (no en la primera solicitud) si el artefacto está mal."""
        assert self.variables, "La scorecard no tiene variables"
        for v in self.variables:
            n = len(v["grupos"])
            if v["tipo"] == "numerica":
                assert len(v["cortes"]) == n - 1, f"{v['nombre']}: cortes y grupos no cuadran"
                assert v["cortes"] == sorted(v["cortes"]), f"{v['nombre']}: cortes desordenados"
            else:
                assert set(v["mapa"]) == set(v["categorias_validas"]), f"{v['nombre']}: mapa incompleto"
                assert max(v["mapa"].values()) == n - 1, f"{v['nombre']}: mapa y grupos no cuadran"

    @property
    def nombres_variables(self) -> list[str]:
        return [v["nombre"] for v in self.variables]

    def indice_grupo(self, v: dict, valor) -> int:
        if v["tipo"] == "numerica":
            return bisect.bisect_left(v["cortes"], valor)
        return v["mapa"][valor]

    def score_a_pd(self, score: float) -> float:
        momios_pagar = math.exp((score - self.escala["offset"]) / self.escala["factor"])
        return 1 / (1 + momios_pagar)

    def calificar(self, solicitud: dict, n_razones: int = 3) -> Resultado:
        total = 0
        detalle, grupos, advertencias = [], {}, []
        for v in self.variables:
            nombre = v["nombre"]
            valor = solicitud[nombre]
            i = self.indice_grupo(v, valor)
            g = v["grupos"][i]
            maximo = max(x["puntos"] for x in v["grupos"])
            total += g["puntos"]
            grupos[nombre] = i
            detalle.append({
                "variable": nombre,
                "descripcion": NOMBRES.get(nombre, nombre),
                "valor": valor,
                "grupo": g["etiqueta"],
                "puntos": g["puntos"],
                "puntos_perdidos": maximo - g["puntos"],
                "tasa_malos_del_grupo": round(g["tasa_malos_train"], 4),
            })
            if v["tipo"] == "numerica" and not (v["min_train"] <= valor <= v["max_train"]):
                advertencias.append(
                    f"{NOMBRES.get(nombre, nombre)} = {valor} está fuera de lo visto al entrenar "
                    f"({v['min_train']} a {v['max_train']}); el score es menos confiable."
                )

        pd_ = self.score_a_pd(total)
        # Razones (reason codes): las variables donde el solicitante perdió más
        # puntos contra el mejor grupo posible. Es como se explica un rechazo.
        perdidas = sorted((d for d in detalle if d["puntos_perdidos"] > 0),
                          key=lambda d: d["puntos_perdidos"], reverse=True)
        razones = [{
            "variable": d["variable"],
            "mensaje": f"{d['descripcion']}: {d['grupo']} (resta {d['puntos_perdidos']} pts frente al mejor grupo)",
            "puntos_perdidos": d["puntos_perdidos"],
        } for d in perdidas[:n_razones]]

        return Resultado(
            score=int(total),
            probabilidad_no_pago=round(pd_, 4),
            decision="aprobar" if total >= self.corte else "rechazar",
            detalle=detalle,
            razones=razones,
            advertencias=advertencias,
            grupos=grupos,
        )
