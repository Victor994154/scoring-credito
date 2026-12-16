"""Monitoreo del modelo en producción.

Tres preguntas, de la más rápida a la más lenta de contestar:

1. Calidad de datos: ¿nos están llegando solicitudes rotas? (rechazos de validación,
   valores fuera de lo visto al entrenar)
2. Deriva (drift): ¿la gente que llega se parece a la de entrenamiento?
   - PSI del score y CSI de cada variable (misma fórmula, por grupo).
   - Tasa de aprobación contra la esperada.
   Se puede medir el mismo día: no necesita saber quién pagó.
3. Desempeño: ¿el modelo sigue separando buenos de malos? (Gini/KS/AUC y tasa de
   malos en aprobados). Solo cuando llegan los resultados reales, meses después.

Semáforo de PSI usado en banca: < 0.10 estable, 0.10-0.25 vigilar, > 0.25 actuar.
"""
from __future__ import annotations

import bisect
import html
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PSI_VIGILAR, PSI_ACTUAR = 0.10, 0.25
N_MINIMO = 100            # con menos solicitudes el PSI es ruidoso
N_MINIMO_DESEMPENO = 50   # resultados reales mínimos para medir Gini
CAIDA_GINI_ALERTA = 0.10  # puntos de Gini que se aceptan perder vs. la validación
EPS = 1e-4


def cargar_referencia(ruta: str | Path) -> dict:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def psi(esperado: list[float], actual: list[float]) -> float:
    """PSI entre dos listas de proporciones con los mismos grupos."""
    total = 0.0
    for e, a in zip(esperado, actual):
        e, a = max(e, EPS), max(a, EPS)
        total += (a - e) * math.log(a / e)
    return total


def proporciones(indices: list[int], n_grupos: int) -> list[float]:
    c = Counter(indices)
    n = max(len(indices), 1)
    return [c.get(i, 0) / n for i in range(n_grupos)]


def nivel_psi(valor: float) -> str:
    return "rojo" if valor > PSI_ACTUAR else "amarillo" if valor > PSI_VIGILAR else "verde"


def auc(y: list[int], p: list[float]) -> float:
    """AUC por rangos (Mann-Whitney), con empates. p = prob. de ser malo."""
    pares = sorted(zip(p, y))
    rangos, i = [0.0] * len(pares), 0
    while i < len(pares):
        j = i
        while j + 1 < len(pares) and pares[j + 1][0] == pares[i][0]:
            j += 1
        for k in range(i, j + 1):
            rangos[k] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(1 for _, yy in pares if yy == 1)
    n0 = len(pares) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    suma = sum(r for r, (_, yy) in zip(rangos, pares) if yy == 1)
    return (suma - n1 * (n1 + 1) / 2) / (n1 * n0)


def ks(y: list[int], p: list[float]) -> float:
    n1 = sum(y)
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    acum1 = acum0 = mejor = 0.0
    pares = sorted(zip(p, y), reverse=True)
    i = 0
    while i < len(pares):
        j = i
        while j < len(pares) and pares[j][0] == pares[i][0]:
            acum1 += pares[j][1] / n1
            acum0 += (1 - pares[j][1]) / n0
            j += 1
        mejor = max(mejor, abs(acum1 - acum0))
        i = j
    return mejor


def reporte(modelo, referencia: dict, registro, desde: str | None = None) -> dict:
    preds = registro.predicciones(desde)
    rech = registro.rechazos(desde)
    n = len(preds)
    alertas: list[tuple[str, str]] = []  # (nivel, mensaje)

    rep: dict = {
        "generado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "desde": desde,
        "version_modelo": modelo.version,
        "huella_modelo": modelo.huella,
        "n_solicitudes": n,
        "versiones_vistas": dict(Counter(p["version_modelo"] for p in preds)),
    }

    # 1) Calidad de datos ---------------------------------------------------
    total_llamadas = n + len(rech)
    campos = Counter(c for r in rech for c in r["campos"])
    rep["calidad_datos"] = {
        "rechazadas_por_validacion": len(rech),
        "tasa_rechazo": round(len(rech) / total_llamadas, 4) if total_llamadas else 0.0,
        "campos_con_errores": dict(campos.most_common(10)),
    }
    if total_llamadas and len(rech) / total_llamadas > 0.05:
        alertas.append(("rojo", f"{len(rech) / total_llamadas:.0%} de las llamadas llegan con datos "
                                f"inválidos; revisar la integración (campos: {', '.join(campos)})."))

    if n == 0:
        rep.update({"estado": "sin_datos", "alertas": [], "score": None, "variables": [],
                    "aprobacion": None, "desempeno": None})
        return rep

    if n < N_MINIMO:
        alertas.append(("amarillo", f"Solo hay {n} solicitudes; con menos de {N_MINIMO} el PSI es ruidoso."))

    # 2) Deriva del score ----------------------------------------------------
    cortes = referencia["score"]["cortes"]
    ref_prop = referencia["score"]["proporciones"]
    scores = [p["score"] for p in preds]
    act_prop = proporciones([bisect.bisect_left(cortes, s) for s in scores], len(ref_prop))
    psi_score = psi(ref_prop, act_prop)
    etiquetas = ([f"≤ {cortes[0]:g}"] + [f"{a:g}–{b:g}" for a, b in zip(cortes[:-1], cortes[1:])]
                 + [f"> {cortes[-1]:g}"])
    media = sum(scores) / n
    rep["score"] = {
        "psi": round(psi_score, 4),
        "nivel": nivel_psi(psi_score),
        "media_actual": round(media, 1),
        "media_referencia": round(referencia["score"]["media"], 1),
        "grupos": [{"banda": e, "referencia": round(r, 4), "actual": round(a, 4)}
                   for e, r, a in zip(etiquetas, ref_prop, act_prop)],
    }
    if psi_score > PSI_ACTUAR:
        alertas.append(("rojo", f"PSI del score = {psi_score:.2f}: la población cambió mucho. "
                                "Revisar qué variables se movieron y considerar recalibrar o reentrenar."))
    elif psi_score > PSI_VIGILAR:
        alertas.append(("amarillo", f"PSI del score = {psi_score:.2f}: cambio moderado, vigilar."))

    # Aprobación -------------------------------------------------------------
    tasa_ap = sum(1 for p in preds if p["decision"] == "aprobar") / n
    tasa_ref = referencia["tasa_aprobacion"]
    rep["aprobacion"] = {"actual": round(tasa_ap, 4), "referencia": round(tasa_ref, 4),
                         "diferencia_pp": round(100 * (tasa_ap - tasa_ref), 1),
                         "probabilidad_media": round(sum(p["probabilidad"] for p in preds) / n, 4)}
    if abs(tasa_ap - tasa_ref) > 0.10:
        alertas.append(("amarillo", f"La aprobación está en {tasa_ap:.0%} contra {tasa_ref:.0%} esperado."))

    # Deriva por variable (CSI) ---------------------------------------------
    variables = []
    for v in modelo.variables:
        nombre = v["nombre"]
        ref = referencia["variables"][nombre]
        act = proporciones([p["grupos"][nombre] for p in preds], len(ref))
        valor = psi(ref, act)
        variables.append({
            "variable": nombre, "csi": round(valor, 4), "nivel": nivel_psi(valor),
            "grupos": [{"grupo": g["etiqueta"], "referencia": round(r, 4), "actual": round(a, 4)}
                       for g, r, a in zip(v["grupos"], ref, act)],
        })
    variables.sort(key=lambda x: x["csi"], reverse=True)
    rep["variables"] = variables
    movidas = [x["variable"] for x in variables if x["nivel"] == "rojo"]
    if movidas:
        alertas.append(("rojo", "Variables con cambio fuerte (CSI > 0.25): " + ", ".join(movidas) + "."))

    # 3) Desempeño con resultados reales ------------------------------------
    con_res = registro.predicciones_con_resultado(desde)
    if len(con_res) >= N_MINIMO_DESEMPENO:
        y = [r["malo"] for r in con_res]
        p = [r["probabilidad"] for r in con_res]
        a = auc(y, p)
        aprob = [r for r in con_res if r["decision"] == "aprobar"]
        gini_val = modelo.datos["metricas_prueba"]["gini"]
        rep["desempeno"] = {
            "n_con_resultado": len(con_res),
            "auc": round(a, 4), "gini": round(2 * a - 1, 4), "ks": round(ks(y, p), 4),
            "gini_validacion": gini_val,
            "tasa_malos": round(sum(y) / len(y), 4),
            "tasa_malos_aprobados": round(sum(r["malo"] for r in aprob) / len(aprob), 4) if aprob else None,
        }
        if (2 * a - 1) < gini_val - CAIDA_GINI_ALERTA:
            alertas.append(("rojo", f"El Gini bajó a {2 * a - 1:.2f} (validación {gini_val:.2f}): "
                                    "el modelo perdió poder; toca reentrenar."))
    else:
        rep["desempeno"] = {"n_con_resultado": len(con_res),
                            "nota": f"Se mide con {N_MINIMO_DESEMPENO}+ resultados reales (POST /v1/resultados)."}

    orden = {"verde": 0, "amarillo": 1, "rojo": 2}
    rep["estado"] = max((nivel for nivel, _ in alertas), key=orden.get, default="verde")
    rep["alertas"] = [{"nivel": nv, "mensaje": m} for nv, m in alertas]
    return rep


# --------------------------------------------------------------------------- HTML
COLORES = {"verde": "#1a7f37", "amarillo": "#b7791f", "rojo": "#c62828", "sin_datos": "#6b7280"}
TEXTO_ESTADO = {"verde": "Estable", "amarillo": "Vigilar", "rojo": "Actuar", "sin_datos": "Sin datos"}


def _badge(nivel: str) -> str:
    return (f'<span class="badge" style="background:{COLORES.get(nivel, "#6b7280")}">'
            f'{TEXTO_ESTADO.get(nivel, nivel)}</span>')


def _barras(grupos: list[dict], clave: str) -> str:
    """Gráfica de barras en SVG: referencia (gris) vs. actual (azul)."""
    ancho, alto, margen = 640, 200, 28
    n = len(grupos)
    maximo = max([g["referencia"] for g in grupos] + [g["actual"] for g in grupos] + [0.01])
    paso = (ancho - 2 * margen) / n
    barra = paso * 0.38
    partes = [f'<svg viewBox="0 0 {ancho} {alto + 40}" class="grafica" role="img" '
              f'aria-label="Distribución de referencia contra actual">']
    for i, g in enumerate(grupos):
        x = margen + i * paso
        for j, (k, color) in enumerate((("referencia", "#9ca3af"), ("actual", "#2563eb"))):
            h = g[k] / maximo * alto
            partes.append(f'<rect x="{x + j * barra + 2:.1f}" y="{alto - h + 8:.1f}" width="{barra:.1f}" '
                          f'height="{h:.1f}" fill="{color}"><title>{html.escape(g[clave])}: '
                          f'{k} {g[k]:.1%}</title></rect>')
        partes.append(f'<text x="{x + barra:.1f}" y="{alto + 26}" font-size="10" text-anchor="middle">'
                      f'{html.escape(g[clave])}</text>')
    partes.append("</svg>")
    return "".join(partes)


def html_reporte(rep: dict) -> str:
    e = html.escape
    filas_alertas = "".join(f"<li>{_badge(a['nivel'])} {e(a['mensaje'])}</li>" for a in rep["alertas"]) \
        or "<li>Sin alertas.</li>"
    cuerpo = [f"""
<h1>Monitoreo del scoring de crédito</h1>
<p class="sub">Modelo {e(rep['version_modelo'])} (huella {e(rep['huella_modelo'])}) ·
generado {e(rep['generado'])} UTC{(' · desde ' + e(rep['desde'])) if rep['desde'] else ''}</p>
<div class="tarjetas">
  <div class="tarjeta"><div class="et">Estado</div><div class="v">{_badge(rep['estado'])}</div></div>
  <div class="tarjeta"><div class="et">Solicitudes</div><div class="v">{rep['n_solicitudes']:,}</div></div>"""]
    if rep.get("score"):
        s, ap = rep["score"], rep["aprobacion"]
        cuerpo.append(f"""
  <div class="tarjeta"><div class="et">PSI del score</div><div class="v">{s['psi']:.3f} {_badge(s['nivel'])}</div></div>
  <div class="tarjeta"><div class="et">Aprobación</div><div class="v">{ap['actual']:.1%}</div>
    <div class="et">esperada {ap['referencia']:.1%}</div></div>""")
    cuerpo.append(f"""
  <div class="tarjeta"><div class="et">Rechazadas por datos inválidos</div>
    <div class="v">{rep['calidad_datos']['rechazadas_por_validacion']}</div>
    <div class="et">{rep['calidad_datos']['tasa_rechazo']:.1%} de las llamadas</div></div>
</div>
<h2>Alertas</h2><ul class="alertas">{filas_alertas}</ul>""")

    if rep.get("score"):
        s = rep["score"]
        cuerpo.append(f"""
<h2>Distribución del score</h2>
<p>Media actual {s['media_actual']} vs. {s['media_referencia']} en entrenamiento.
<span class="ley"><i style="background:#9ca3af"></i>entrenamiento <i style="background:#2563eb"></i>producción</span></p>
{_barras(s['grupos'], 'banda')}
<h2>Deriva por variable (CSI)</h2>
<table><tr><th>Variable</th><th>CSI</th><th>Estado</th><th>Grupo que más cambió</th></tr>""")
        for v in rep["variables"]:
            g = max(v["grupos"], key=lambda x: abs(x["actual"] - x["referencia"]))
            cuerpo.append(f"<tr><td>{e(v['variable'])}</td><td>{v['csi']:.3f}</td><td>{_badge(v['nivel'])}</td>"
                          f"<td>{e(g['grupo'])}: {g['referencia']:.0%} → {g['actual']:.0%}</td></tr>")
        cuerpo.append("</table>")

    d = rep.get("desempeno")
    if d:
        cuerpo.append("<h2>Desempeño con resultados reales</h2>")
        if "gini" in d:
            tma = "—" if d["tasa_malos_aprobados"] is None else f"{d['tasa_malos_aprobados']:.1%}"
            cuerpo.append(f"""<table><tr><th>Resultados</th><th>Gini</th><th>Gini en validación</th><th>KS</th>
<th>% malos</th><th>% malos en aprobados</th></tr><tr><td>{d['n_con_resultado']}</td><td>{d['gini']:.3f}</td>
<td>{d['gini_validacion']:.3f}</td><td>{d['ks']:.3f}</td><td>{d['tasa_malos']:.1%}</td><td>{tma}</td></tr></table>""")
        else:
            cuerpo.append(f"<p>{d['n_con_resultado']} resultados registrados. {e(d['nota'])}</p>")

    estilo = """body{font-family:system-ui,Segoe UI,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#111}
.sub{color:#555}.tarjetas{display:flex;flex-wrap:wrap;gap:12px}.tarjeta{border:1px solid #ddd;border-radius:8px;padding:10px 14px;min-width:150px}
.et{font-size:12px;color:#666}.v{font-size:22px;font-weight:600;margin:4px 0}.badge{color:#fff;border-radius:10px;padding:2px 8px;font-size:12px;vertical-align:middle}
table{border-collapse:collapse;width:100%;margin:8px 0}td,th{border-bottom:1px solid #eee;padding:6px;text-align:left;font-size:14px}
.alertas li{margin:6px 0}.grafica{width:100%;max-width:640px}.ley i{display:inline-block;width:10px;height:10px;margin:0 4px 0 10px}"""
    return (f"<!doctype html><html lang='es'><head><meta charset='utf-8'><title>Monitoreo scoring</title>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{estilo}</style></head>"
            f"<body>{''.join(cuerpo)}</body></html>")
