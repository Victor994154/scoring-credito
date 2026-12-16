# 🚀 Scoring de crédito en producción

La scorecard del proyecto (`../`) convertida en un **servicio que funciona de verdad**: una API que califica solicitudes, guarda cada decisión, explica por qué rechaza y **avisa cuando el modelo empieza a fallar**.

Es la parte de *ML engineering* del proyecto: no solo entrenar un modelo, sino ponerlo a trabajar y cuidarlo.

```
solicitud ──► POST /v1/score ──► score, probabilidad, decisión y 3 razones
                    │
                    ▼
             bitácora (SQLite) ──► /monitoreo: deriva (PSI), datos inválidos, Gini real
                    ▲
meses después ──► POST /v1/resultados (¿pagó o no?)
```

## Qué incluye

| Pieza | Qué hace | Archivo |
|---|---|---|
| Artefacto del modelo | La scorecard exportada a JSON versionado con huella (hash). Sin pickle, sin pandas en producción. | `artefactos/scorecard_v1.json` |
| API | FastAPI con validación estricta de entrada, documentación automática y clave opcional | `servicio/main.py` |
| Razones del rechazo | Las 3 variables donde el cliente perdió más puntos (*reason codes*, como piden los reguladores) | `servicio/modelo.py` |
| Bitácora | Cada predicción con entrada, score, versión del modelo y latencia | `servicio/registro.py` |
| Monitoreo | PSI del score, CSI por variable, tasa de aprobación, datos inválidos y Gini/KS con resultados reales | `servicio/monitoreo.py` |
| Tablero | Página HTML con semáforo y alertas | `GET /monitoreo` |
| Simulador | Manda tráfico normal o "con deriva" para ver las alertas | `simular_trafico.py` |
| Docker | Imagen de ~56 MB, usuario sin privilegios, *healthcheck* | `Dockerfile` |
| Pruebas | 17 pruebas: paridad con el modelo original, validación, clave, deriva y desempeño | `tests/` |

## Correrlo en tu laptop (Windows)

Necesitas Python 3.11 o más nuevo.

1. **Levantar la API:** doble clic en `iniciar_api.bat`. Crea el entorno, instala y abre `http://127.0.0.1:8000/docs`.
   ✅ Checkpoint: ves la página "API de scoring de crédito" con las rutas en verde y azul.
2. **Probar una solicitud:** en `/docs` abre `POST /v1/score` → **Try it out** → **Execute** (ya trae un ejemplo).
   ✅ Checkpoint: respuesta 200 con `"score": 508`, `"decision": "rechazar"` y tres razones.
3. **Simular tráfico:** con la API corriendo, doble clic en `simular.bat`. Manda 300 solicitudes normales con sus resultados reales, luego 300 "con deriva" y 10 con errores, y abre el tablero.
   ✅ Checkpoint: el tablero dice **Actuar** y señala `plazo_meses` y `vivienda` como las variables que cambiaron; el Gini con resultados reales sale 0.558, igual que en la validación.
4. **Pruebas:** doble clic en `probar.bat`.
   ✅ Checkpoint: `17 passed`.

Para empezar de cero, borra la carpeta `registros/` (ahí vive la bitácora).

**Reporte sin levantar la API:** `python -m servicio.reporte` genera `reporte_monitoreo.html` y su `.json`.

**Mac/Linux:** igual, pero con `source .venv/bin/activate` y `uvicorn servicio.main:app --port 8000`.

## Rutas de la API

| Ruta | Para qué |
|---|---|
| `GET /salud` | La nube la usa para saber si el servicio está vivo |
| `GET /v1/modelo` | Versión, huella, corte, puntos por grupo y métricas de validación |
| `POST /v1/score` | Califica una solicitud |
| `POST /v1/score/lote` | Hasta 1,000 solicitudes por llamada |
| `POST /v1/resultados` | Registra si cada cliente pagó (`malo` = 1 no pagó, 0 pagó) |
| `GET /v1/monitoreo` | Reporte de monitoreo en JSON (`?desde=2026-12-01` para una ventana) |
| `GET /monitoreo` | El mismo reporte como tablero HTML |

Ejemplo con `curl`:

```bash
curl -X POST http://127.0.0.1:8000/v1/score -H "Content-Type: application/json" -d "{\"cuenta_cheques\": \"saldo 0 a 200 DM\", \"historial_crediticio\": \"créditos actuales al corriente\", \"ahorros\": \"< 100 DM\", \"plazo_meses\": 24, \"antiguedad_empleo\": \"1 a 4 años\", \"proposito\": \"auto usado\", \"otros_planes_pago\": \"ninguno\", \"vivienda\": \"propia\", \"pago_pct_ingreso\": 3}"
```

Si mandas una categoría que no existe (`"vivienda": "Renta"`), un número fuera de rango (`"plazo_meses": 0`) o un campo de más, la API responde **422** con el error exacto, y el rechazo cuenta en el monitoreo de calidad de datos.

### Clave de acceso

Si defines la variable de entorno `API_KEY`, las rutas `/v1/*` piden la cabecera `X-API-Key`. El tablero también acepta `/monitoreo?clave=TU_CLAVE` para abrirlo en el navegador. Sin `API_KEY` la API queda abierta (útil en tu laptop).

## Cómo funciona el monitoreo

| Qué mide | Cuándo se puede medir | Alerta |
|---|---|---|
| **Calidad de datos:** % de llamadas rechazadas por validación y qué campos fallan | Al instante | > 5% de llamadas inválidas |
| **Fuera de rango:** valores numéricos que no se vieron al entrenar (p. ej. plazo de 100 meses) | Al instante, viene en `advertencias` de cada respuesta | — |
| **PSI del score:** compara la distribución de scores de hoy contra entrenamiento (10 bandas) | El mismo día, sin saber quién pagó | 0.10 vigilar, 0.25 actuar |
| **CSI por variable:** el mismo cálculo por cada variable del modelo; dice *qué* cambió | El mismo día | > 0.25 actuar |
| **Tasa de aprobación** contra el 50% esperado | El mismo día | ±10 puntos |
| **Gini, KS y % de malos en aprobados** con resultados reales | Meses después, con 50+ resultados | Gini cae más de 0.10 vs. validación |

Con menos de 100 solicitudes el tablero avisa que el PSI todavía es ruidoso.

## Docker

```bash
docker build -t scoring-api .
docker run -p 8000:8000 -e API_KEY=una-clave-larga scoring-api
```

✅ Checkpoint: `http://127.0.0.1:8000/salud` responde `{"estado": "ok", ...}`.

La imagen solo lleva FastAPI, Uvicorn, Pydantic, el código y los dos JSON del modelo. Lee el puerto de la variable `PORT`, que es como lo pasa la nube.

## Desplegarla en la nube (Render, plan gratuito)

Render construye la imagen desde tu repositorio de GitHub y te da una dirección pública con HTTPS. El plan gratuito se apaga tras 15 minutos sin tráfico (la siguiente llamada tarda cerca de un minuto en despertarlo), da 750 horas al mes y **su disco se borra al reiniciar**, así que la bitácora se pierde en cada reinicio. Para una demo de portafolio está bien; para algo real usarías una base Postgres.

1. **Subir el proyecto a GitHub:** el repositorio es la carpeta `scoring-credito` completa (incluye `produccion/`). Puede ser privado.
2. Entra a render.com con tu cuenta de GitHub → **New** → **Web Service** → elige el repositorio.
3. Configura:
   - **Language:** Docker
   - **Root Directory:** `produccion`
   - **Instance Type:** Free
   - **Health Check Path** (en Advanced): `/salud`
   - **Environment Variables:** `API_KEY` = una clave larga que inventes (guárdala, la necesitas para llamar la API)
4. **Create Web Service** y espera a que el log diga `Application startup complete`.
   ✅ Checkpoint: `https://TU-SERVICIO.onrender.com/salud` responde `ok`.
5. Prueba con tráfico desde tu laptop:
   ```
   python simular_trafico.py normal --resultados --url https://TU-SERVICIO.onrender.com --clave TU_CLAVE
   python simular_trafico.py deriva --url https://TU-SERVICIO.onrender.com --clave TU_CLAVE
   ```
   y abre `https://TU-SERVICIO.onrender.com/monitoreo?clave=TU_CLAVE`.
6. Cada `git push` a la rama principal vuelve a desplegar solo (*continuous deployment*).

**Otra opción:** Google Cloud Run también corre esta imagen sin cambios (`gcloud run deploy scoring-api --source . --set-env-vars API_KEY=...` desde esta carpeta). Tiene una capa gratuita mensual, pero pide registrar una tarjeta en la cuenta de facturación.

## Si reentrenas el modelo

1. En la carpeta del proyecto: `python entrenar.py` (regenera `models/`).
2. `python produccion/exportar_modelo.py` (regenera los JSON; revisa que el score del JSON sea idéntico al del modelo entrenado).
3. `probar.bat`. Si cambiaron las categorías, `tests/test_contrato.py` falla y te dice qué actualizar en `servicio/esquemas.py`.
4. Sube la versión en `exportar_modelo.py` (`scorecard-v2`) para que la bitácora distinga qué modelo tomó cada decisión.

## Cómo lo contaría en una entrevista

> "Después de construir la scorecard la puse en producción como una API con FastAPI en Docker, desplegada en Render. Exporté el modelo a un JSON versionado con hash para no depender de un pickle, y una prueba de paridad verifica que la API da exactamente el mismo score que el modelo entrenado en las 300 solicitudes de prueba. Cada respuesta trae la decisión y las tres razones principales. Todo se registra, y el monitoreo mide PSI del score y de cada variable, calidad de datos y, cuando llegan los resultados reales, el Gini. Lo probé simulando un cambio de población: el tablero marcó que el plazo y la vivienda se movieron y que la aprobación cayó de 50% a 37%."

Preguntas que te pueden hacer:

- **¿Por qué JSON y no el pickle?** Un pickle depende de las versiones exactas de pandas y scikit-learn y puede ejecutar código al cargarse. El JSON se revisa en un PR, tiene hash y la imagen queda ligera.
- **¿Cómo sabes que la API calcula igual que el notebook?** Prueba de paridad sobre todo el set de prueba, y el exportador se niega a guardar si el JSON no reproduce el score.
- **¿Qué es data drift vs. concept drift?** *Data drift*: cambia quién llega (lo ves con PSI, el mismo día). *Concept drift*: cambia la relación entre variables y no pago (solo lo ves con resultados reales, por eso existe `/v1/resultados`).
- **¿Qué harías si el PSI sale en rojo?** Revisar el CSI para ver qué variable se movió, confirmar que no sea un error de integración (por eso se monitorean los rechazos), y decidir con negocio si recalibrar el corte o reentrenar.
- **¿Por qué validación estricta?** Un campo mal escrito en la integración haría que el modelo calificara con datos incompletos sin que nadie lo note. Es mejor fallar con 422 y contarlo.
- **¿Qué le falta para un banco real?** Base de datos administrada, autenticación de verdad (OAuth), registro de auditoría inmutable, modelo retador en modo sombra (XGBoost calificando en paralelo sin decidir), pruebas de carga y aprobación del área de riesgo antes de cada versión.

## Límites

Mismos que el proyecto: datos de Alemania de los 90 en marcos alemanes. Sirve para demostrar el método, no para decidir créditos reales.
