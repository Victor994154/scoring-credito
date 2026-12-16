# 💳 Scoring de crédito: ¿a quién le presto?

Modelo de riesgo de crédito de originación construido como lo haría un área de riesgo de un banco: **binning con WoE/IV → regresión logística → tarjeta de puntos → punto de corte**, comparado contra un modelo retador **XGBoost**.

Datos: **German Credit (Statlog, UCI)**, 1,000 solicitudes con 30% de clientes que no pagaron. Ver `data/FUENTE.md`.

## Resultados principales (datos de prueba, 300 solicitudes)

| | Scorecard | XGBoost |
|---|---|---|
| AUC | **0.779** | 0.783 |
| Gini | **0.558** | 0.565 |
| KS | **0.465** | 0.454 |
| % malos dentro de lo aprobado (aprobando 51.7%) | **12.9%** | 13.6% |

- Con un corte de **520 puntos** se aprueba al 51.7% y la tasa de malos baja de **30% a 12.9%**.
- Elegí la **scorecard**: rinde igual que XGBoost en la decisión, se sobreajusta menos y se puede explicar variable por variable.
- Score estable entre entrenamiento y prueba (PSI = 0.015).
- Sexo/estado civil y nacionalidad se **excluyeron** del modelo por equidad.

El análisis completo y en lenguaje de negocio está en **[REPORTE.md](REPORTE.md)**.

![ROC](reports/figuras/04_roc.png)
![Corte](reports/figuras/07_aprobacion_vs_malos.png)

## Estructura

```
scoring-credito/
├── data/german_credit_raw.csv   datos originales (UCI)
├── src/
│   ├── datos.py        carga, limpieza, traducción al español
│   ├── woe.py          binning, WoE e IV (implementado desde cero)
│   ├── scorecard.py    conversión a puntos (600 pts = 50:1, PDO 20)
│   ├── metricas.py     AUC, Gini, KS, PSI, calibración, tabla de cortes
│   └── graficas.py
├── entrenar.py         pipeline completo -> reports/ y models/
├── app.py              app de Streamlit para calificar a un solicitante
├── notebooks/analisis_scoring.ipynb   recorrido paso a paso (ya ejecutado)
├── reports/            métricas, tablas y gráficas
├── models/             modelos entrenados
└── tests/              pruebas con pytest
```

## Cómo correrlo

**Windows:** doble clic en `iniciar.bat` (crea el entorno, instala, entrena y abre la app).

**Manual:**
```bash
python -m venv .venv
.venv\Scripts\activate          # en Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python entrenar.py              # ~30 segundos, regenera reports/ y models/
streamlit run app.py            # calificar a un solicitante
python -m pytest -q             # pruebas
```

Probado con Python 3.13, pandas 3.0, scikit-learn 1.10, xgboost 3.4 y statsmodels 0.15.

## Metodología

1. **Limpieza:** renombrar y traducir variables, revisar faltantes y duplicados, crear `malo = 1` si no pagó.
2. **Partición:** 70/30 estratificada (semilla 42). Todo se ajusta solo con entrenamiento.
3. **Binning WoE:** numéricas en cuantiles fusionados hasta que el riesgo sea monotónico; categóricas agrupadas por tasa de malos. Mínimo 5% de población por grupo, máximo 5 grupos.
4. **Selección:** IV ≥ 0.02 → quitar variables con correlación > 0.7 → logística con eliminación hacia atrás (signo incorrecto o p-valor > 0.10). Quedan 9 variables.
5. **Scorecard:** coeficientes × WoE convertidos a puntos enteros.
6. **Retador:** XGBoost con one-hot y búsqueda de hiperparámetros con validación cruzada de 5 folds.
7. **Validación:** AUC, Gini, KS, Brier, calibración por quintiles, PSI, matriz de confusión, validación cruzada con el pipeline completo dentro de cada fold.
8. **Corte:** mínimo costo esperado (5 por malo aprobado, 1 por bueno rechazado) con piso de 50% de aprobación, elegido en entrenamiento y medido en prueba.

## Cómo lo contaría en una entrevista

> "Construí un scorecard de originación con el dataset German Credit. Agrupé las variables con WoE, seleccioné por Information Value y ajusté una regresión logística con 9 variables, que convertí a puntos con la escala típica de 600 puntos y PDO de 20. En prueba tuvo un Gini de 0.56 y un KS de 0.47. Lo comparé contra XGBoost: ganaba menos de un punto de AUC pero se sobreajustaba más y no se puede explicar igual, así que me quedé con la logística. Con un corte de 520 puntos aprobamos a la mitad y la tasa de malos en lo aprobado baja de 30% a 13%."

Preguntas que me pueden hacer y cómo respondo:
- **¿Por qué WoE y no one-hot?** Linealiza la relación con el logit, maneja categorías raras, da puntos fáciles de leer y es el estándar regulatorio.
- **¿Gini vs AUC?** Gini = 2·AUC − 1. En banca se reporta más el Gini; arriba de 0.5 es bueno para originación.
- **¿Qué es el KS?** La máxima separación entre la distribución acumulada de buenos y malos; aquí 0.47 en 513 puntos.
- **¿Cómo eliges el corte?** Con el costo de cada error y el apetito de riesgo del negocio; la curva aprobación vs. malos es la herramienta para esa conversación.
- **¿Por qué "cuenta crítica" sale de bajo riesgo?** Sesgo de selección: solo vemos clientes que el banco ya aprobó. Se trata con reject inference.
- **¿Qué monitorearías?** PSI del score y de cada variable, tasa de malos por banda y recalibración a la tasa real de la cartera.

## En producción

La carpeta **[produccion/](produccion/README.md)** convierte esta scorecard en una API con FastAPI y Docker: califica solicitudes con sus razones de rechazo, guarda cada decisión y monitorea la deriva (PSI), la calidad de datos y el Gini con resultados reales. Incluye los pasos para desplegarla gratis en Render.

## Límites
Dataset chico (1,000 registros) y antiguo (Alemania, años 90, marcos alemanes). Sirve para demostrar el método completo, no para decidir créditos reales.
