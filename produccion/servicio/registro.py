"""Bitácora de predicciones en SQLite.

Cada solicitud calificada queda guardada con su entrada, su score y la versión
del modelo. Es la materia prima del monitoreo y de la auditoría ("¿por qué se
rechazó a este cliente el 3 de marzo?").

En la nube gratuita el disco se borra al reiniciar; para algo real se cambia
la ruta por una base administrada (Postgres) sin tocar el resto del código.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

ESQUEMA = """
CREATE TABLE IF NOT EXISTS predicciones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha TEXT NOT NULL,
    solicitud_id TEXT NOT NULL,
    version_modelo TEXT NOT NULL,
    score INTEGER NOT NULL,
    probabilidad REAL NOT NULL,
    decision TEXT NOT NULL,
    grupos TEXT NOT NULL,
    entrada TEXT NOT NULL,
    latencia_ms REAL
);
CREATE INDEX IF NOT EXISTS ix_pred_fecha ON predicciones(fecha);
CREATE INDEX IF NOT EXISTS ix_pred_sol ON predicciones(solicitud_id);
CREATE TABLE IF NOT EXISTS rechazos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha TEXT NOT NULL,
    ruta TEXT NOT NULL,
    campos TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS resultados (
    solicitud_id TEXT PRIMARY KEY,
    malo INTEGER NOT NULL,
    fecha TEXT NOT NULL
);
"""


def ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Registro:
    def __init__(self, ruta: str | Path):
        self.ruta = str(ruta)
        if self.ruta != ":memory:":
            Path(self.ruta).parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(self.ruta, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._con.executescript(ESQUEMA)
            self._con.commit()

    def guardar_prediccion(self, solicitud_id, version, score, probabilidad, decision, grupos, entrada,
                           latencia_ms):
        with self._lock:
            self._con.execute(
                "INSERT INTO predicciones (fecha, solicitud_id, version_modelo, score, probabilidad, decision,"
                " grupos, entrada, latencia_ms) VALUES (?,?,?,?,?,?,?,?,?)",
                (ahora(), solicitud_id, version, score, probabilidad, decision,
                 json.dumps(grupos), json.dumps(entrada, ensure_ascii=False), latencia_ms),
            )
            self._con.commit()

    def guardar_rechazo(self, ruta: str, campos: list[str]):
        with self._lock:
            self._con.execute("INSERT INTO rechazos (fecha, ruta, campos) VALUES (?,?,?)",
                              (ahora(), ruta, json.dumps(campos)))
            self._con.commit()

    def guardar_resultados(self, resultados: list[tuple[str, int]]) -> int:
        with self._lock:
            self._con.executemany(
                "INSERT INTO resultados (solicitud_id, malo, fecha) VALUES (?,?,?) "
                "ON CONFLICT(solicitud_id) DO UPDATE SET malo = excluded.malo, fecha = excluded.fecha",
                [(s, m, ahora()) for s, m in resultados],
            )
            self._con.commit()
        return len(resultados)

    # ------------------------------------------------------------- lecturas
    def predicciones(self, desde: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM predicciones", ()
        if desde:
            q, args = q + " WHERE fecha >= ?", (desde,)
        with self._lock:
            filas = self._con.execute(q + " ORDER BY id", args).fetchall()
        return [{**dict(f), "grupos": json.loads(f["grupos"])} for f in filas]

    def rechazos(self, desde: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM rechazos", ()
        if desde:
            q, args = q + " WHERE fecha >= ?", (desde,)
        with self._lock:
            filas = self._con.execute(q, args).fetchall()
        return [{**dict(f), "campos": json.loads(f["campos"])} for f in filas]

    def predicciones_con_resultado(self, desde: str | None = None) -> list[dict]:
        """Última predicción de cada solicitud que ya tiene resultado real."""
        q = ("SELECT p.solicitud_id, p.score, p.probabilidad, p.decision, r.malo FROM predicciones p "
             "JOIN resultados r ON r.solicitud_id = p.solicitud_id "
             "WHERE p.id IN (SELECT MAX(id) FROM predicciones GROUP BY solicitud_id)")
        args = ()
        if desde:
            q, args = q + " AND p.fecha >= ?", (desde,)
        with self._lock:
            return [dict(f) for f in self._con.execute(q, args).fetchall()]

    def existe_solicitud(self, solicitud_id: str) -> bool:
        with self._lock:
            return self._con.execute("SELECT 1 FROM predicciones WHERE solicitud_id = ? LIMIT 1",
                                     (solicitud_id,)).fetchone() is not None

    def borrar_todo(self):
        with self._lock:
            self._con.executescript("DELETE FROM predicciones; DELETE FROM rechazos; DELETE FROM resultados;")
            self._con.commit()
