"""API del scoring de crédito.

Correr local:   uvicorn servicio.main:app --reload     (desde la carpeta produccion)
Documentación:  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from . import config
from .esquemas import Lote, LoteResultados, RespuestaLote, RespuestaScore, Solicitud
from .modelo import Scorecard
from .monitoreo import cargar_referencia, html_reporte, reporte
from .registro import Registro

log = logging.getLogger("scoring")
logging.basicConfig(level=logging.INFO, format="%(message)s")


def crear_app(ruta_modelo=None, ruta_referencia=None, ruta_registro=None, api_key=None) -> FastAPI:
    """Fábrica de la app: las pruebas la crean con una base de datos temporal."""
    estado: dict = {}
    clave = api_key if api_key is not None else config.API_KEY

    @asynccontextmanager
    async def ciclo(app: FastAPI):
        # Todo se carga y valida al arrancar: si el artefacto está mal, el
        # contenedor no arranca y la nube no manda tráfico a una versión rota.
        estado["modelo"] = Scorecard(ruta_modelo or config.RUTA_MODELO)
        estado["referencia"] = cargar_referencia(ruta_referencia or config.RUTA_REFERENCIA)
        estado["registro"] = Registro(ruta_registro or config.RUTA_REGISTRO)
        assert estado["referencia"]["huella_modelo"] == estado["modelo"].huella, \
            "La referencia de monitoreo no corresponde a este modelo"
        log.info(json.dumps({"evento": "arranque", "modelo": estado["modelo"].version,
                             "huella": estado["modelo"].huella}))
        yield

    app = FastAPI(
        title="API de scoring de crédito",
        version="1.0.0",
        description="Califica solicitudes con una scorecard (German Credit). Proyecto de portafolio: "
                    "no usar para decidir créditos reales.",
        lifespan=ciclo,
    )

    def verificar_clave(x_api_key: str | None = Header(None), clave_url: str | None = Query(None, alias="clave",
                        include_in_schema=False)):
        if not clave:  # sin clave configurada, la API queda abierta (modo local)
            return
        recibida = x_api_key or clave_url or ""
        if not secrets.compare_digest(recibida, clave):
            raise HTTPException(status_code=401, detail="Falta la cabecera X-API-Key o es incorrecta")

    @app.exception_handler(RequestValidationError)
    async def datos_invalidos(request: Request, exc: RequestValidationError):
        campos = sorted({str(err["loc"][-1]) for err in exc.errors() if err.get("loc")})
        if "registro" in estado:
            estado["registro"].guardar_rechazo(request.url.path, campos)
        log.info(json.dumps({"evento": "rechazo_validacion", "ruta": request.url.path, "campos": campos}))
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})

    def _calificar(sol: Solicitud) -> RespuestaScore:
        inicio = time.perf_counter()
        modelo: Scorecard = estado["modelo"]
        entrada = sol.model_dump(exclude={"solicitud_id"})
        res = modelo.calificar(entrada)
        sid = sol.solicitud_id or f"auto-{uuid.uuid4().hex[:12]}"
        ms = (time.perf_counter() - inicio) * 1000
        estado["registro"].guardar_prediccion(sid, modelo.version, res.score, res.probabilidad_no_pago,
                                              res.decision, res.grupos, entrada, round(ms, 3))
        log.info(json.dumps({"evento": "score", "solicitud_id": sid, "score": res.score,
                             "decision": res.decision, "ms": round(ms, 2)}))
        return RespuestaScore(
            solicitud_id=sid, score=res.score, probabilidad_no_pago=res.probabilidad_no_pago,
            decision=res.decision, corte=modelo.corte, razones=res.razones, advertencias=res.advertencias,
            detalle=res.detalle, version_modelo=modelo.version, huella_modelo=modelo.huella,
        )

    # ------------------------------------------------------------------ rutas
    @app.get("/", include_in_schema=False)
    def inicio():
        return RedirectResponse("/docs")

    @app.get("/salud", tags=["operación"], summary="¿Está viva la API? (la usa la nube para revisar)")
    def salud():
        m = estado.get("modelo")
        return {"estado": "ok", "modelo": m.version if m else None, "huella": m.huella if m else None}

    @app.get("/v1/modelo", tags=["modelo"], summary="Versión, variables, corte y métricas del modelo",
             dependencies=[Depends(verificar_clave)])
    def info_modelo():
        m: Scorecard = estado["modelo"]
        return {"version": m.version, "huella": m.huella, "corte": m.corte, "escala": m.escala,
                "metricas_prueba": m.datos["metricas_prueba"],
                "variables": [{"nombre": v["nombre"], "tipo": v["tipo"],
                               "grupos": [{"grupo": g["etiqueta"], "puntos": g["puntos"]} for g in v["grupos"]]}
                              for v in m.variables]}

    @app.post("/v1/score", response_model=RespuestaScore, tags=["modelo"],
              summary="Califica una solicitud: score, probabilidad, decisión y razones",
              dependencies=[Depends(verificar_clave)])
    def score(sol: Solicitud):
        return _calificar(sol)

    @app.post("/v1/score/lote", response_model=RespuestaLote, tags=["modelo"],
              summary="Califica hasta 1,000 solicitudes en una llamada",
              dependencies=[Depends(verificar_clave)])
    def score_lote(lote: Lote):
        res = [_calificar(s) for s in lote.solicitudes]
        return RespuestaLote(n=len(res), aprobados=sum(r.decision == "aprobar" for r in res), resultados=res)

    @app.post("/v1/resultados", tags=["monitoreo"],
              summary="Registra si el cliente pagó o no (llega meses después)",
              dependencies=[Depends(verificar_clave)])
    def registrar_resultados(lote: LoteResultados):
        reg: Registro = estado["registro"]
        desconocidas = [r.solicitud_id for r in lote.resultados if not reg.existe_solicitud(r.solicitud_id)]
        validos = [(r.solicitud_id, r.malo) for r in lote.resultados if r.solicitud_id not in desconocidas]
        guardados = reg.guardar_resultados(validos) if validos else 0
        return {"guardados": guardados, "solicitudes_desconocidas": desconocidas[:50]}

    @app.get("/v1/monitoreo", tags=["monitoreo"], summary="Reporte de deriva, calidad de datos y desempeño (JSON)",
             dependencies=[Depends(verificar_clave)])
    def monitoreo_json(desde: str | None = Query(None, description="Fecha ISO, p. ej. 2026-12-01")):
        return reporte(estado["modelo"], estado["referencia"], estado["registro"], desde)

    @app.get("/monitoreo", response_class=HTMLResponse, tags=["monitoreo"],
             summary="Tablero de monitoreo (HTML)", dependencies=[Depends(verificar_clave)])
    def monitoreo_html(desde: str | None = Query(None)):
        return html_reporte(reporte(estado["modelo"], estado["referencia"], estado["registro"], desde))

    return app


app = crear_app()
