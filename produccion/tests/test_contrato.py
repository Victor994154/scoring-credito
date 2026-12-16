"""Si se reentrena y cambian las categorías, esta prueba avisa antes de desplegar."""
import json
import typing

from servicio import config, esquemas
from servicio.modelo import Scorecard


def test_categorias_del_contrato_igual_que_el_modelo():
    m = Scorecard(config.RUTA_MODELO)
    campos = esquemas.Solicitud.model_fields
    for v in m.variables:
        assert v["nombre"] in campos, f"Falta {v['nombre']} en el contrato"
        if v["tipo"] == "categorica":
            permitidas = set(typing.get_args(campos[v["nombre"]].annotation))
            assert permitidas == set(v["categorias_validas"]), v["nombre"]


def test_referencia_corresponde_al_modelo():
    m = Scorecard(config.RUTA_MODELO)
    ref = json.loads(config.RUTA_REFERENCIA.read_text(encoding="utf-8"))
    assert ref["huella_modelo"] == m.huella
    assert abs(sum(ref["score"]["proporciones"]) - 1) < 1e-9
    for v in m.variables:
        assert len(ref["variables"][v["nombre"]]) == len(v["grupos"])
