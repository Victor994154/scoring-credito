"""Contrato de datos de la API (validación de entrada y forma de la respuesta).

Las categorías se escriben aquí a mano a propósito: si alguien reentrena y
cambian las categorías del modelo, la prueba tests/test_contrato.py falla y
obliga a actualizar el contrato antes de desplegar.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CuentaCheques = Literal[
    "sin cuenta de cheques", "saldo >= 200 DM o nómina >= 1 año",
    "saldo 0 a 200 DM", "saldo negativo (< 0 DM)",
]
Historial = Literal[
    "cuenta crítica / créditos en otros bancos", "créditos actuales al corriente",
    "atrasos en el pasado", "todo pagado en este banco", "sin créditos / todo pagado",
]
Ahorros = Literal[">= 1000 DM", "sin ahorros / desconocido", "500 a 1000 DM", "100 a 500 DM", "< 100 DM"]
Antiguedad = Literal["4 a 7 años", ">= 7 años", "1 a 4 años", "< 1 año", "desempleado"]
Proposito = Literal[
    "auto nuevo", "auto usado", "capacitación", "educación", "electrodomésticos",
    "muebles/equipo", "negocio", "otros", "radio/televisión", "reparaciones",
]
OtrosPlanes = Literal["ninguno", "con tiendas", "con otro banco"]
Vivienda = Literal["propia", "renta", "sin costo"]

EJEMPLO = {
    "solicitud_id": "sol-0001",
    "cuenta_cheques": "saldo 0 a 200 DM",
    "historial_crediticio": "créditos actuales al corriente",
    "ahorros": "< 100 DM",
    "plazo_meses": 24,
    "antiguedad_empleo": "1 a 4 años",
    "proposito": "auto usado",
    "otros_planes_pago": "ninguno",
    "vivienda": "propia",
    "pago_pct_ingreso": 3,
}


class Solicitud(BaseModel):
    """Datos de un solicitante. Campos de más se rechazan para detectar
    integraciones mal hechas (por ejemplo, un campo con el nombre mal escrito)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EJEMPLO]})

    solicitud_id: str | None = Field(None, max_length=64, description="Id propio para rastrear la solicitud")
    cuenta_cheques: CuentaCheques
    historial_crediticio: Historial
    ahorros: Ahorros
    plazo_meses: int = Field(..., ge=1, le=120, description="Plazo del crédito en meses (1 a 120)")
    antiguedad_empleo: Antiguedad
    proposito: Proposito
    otros_planes_pago: OtrosPlanes
    vivienda: Vivienda
    pago_pct_ingreso: int = Field(..., ge=1, le=4, description="Pago como % del ingreso: 1 = bajo ... 4 = alto")


class Lote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    solicitudes: list[Solicitud] = Field(..., min_length=1, max_length=1000)


class Razon(BaseModel):
    variable: str
    mensaje: str
    puntos_perdidos: int


class Detalle(BaseModel):
    variable: str
    descripcion: str
    valor: str | int
    grupo: str
    puntos: int
    puntos_perdidos: int
    tasa_malos_del_grupo: float


class RespuestaScore(BaseModel):
    solicitud_id: str
    score: int
    probabilidad_no_pago: float
    decision: Literal["aprobar", "rechazar"]
    corte: float
    razones: list[Razon]
    advertencias: list[str]
    detalle: list[Detalle]
    version_modelo: str
    huella_modelo: str


class RespuestaLote(BaseModel):
    n: int
    aprobados: int
    resultados: list[RespuestaScore]


class ResultadoReal(BaseModel):
    """Lo que pasó de verdad con el crédito, meses después de aprobarlo."""
    model_config = ConfigDict(extra="forbid")
    solicitud_id: str = Field(..., max_length=64)
    malo: Literal[0, 1] = Field(..., description="1 = no pagó, 0 = pagó bien")


class LoteResultados(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resultados: list[ResultadoReal] = Field(..., min_length=1, max_length=5000)
