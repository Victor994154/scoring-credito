# Reporte ejecutivo: scorecard de originación

**En una línea:** con 9 variables de la solicitud, la scorecard aprueba a la mitad de los solicitantes y baja la tasa de clientes que no pagan de **30% a 12.9%** dentro de la cartera aprobada (datos de prueba que el modelo nunca vio).

## 1. Problema
Un banco recibe solicitudes de crédito al consumo y tiene que decidir a quién prestar. Aprobar a alguien que no paga cuesta caro (pérdida del capital); rechazar a alguien que sí habría pagado también cuesta (se pierden intereses). La documentación del dataset pone ese costo en **5 a 1**.

## 2. Datos
- German Credit (UCI): 1,000 solicitudes, 20 variables, **30% de malos**.
- Sin valores faltantes ni duplicados.
- Separación estratificada: 700 para entrenar, 300 para probar (misma tasa de malos en ambas).
- **Variables excluidas por equidad:** sexo/estado civil y nacionalidad. Aunque tuvieran poder predictivo, no deben usarse para negar un crédito.

## 3. Modelos
| | Scorecard (logística + WoE) | XGBoost (retador) |
|---|---|---|
| AUC prueba | **0.779** | 0.783 |
| Gini prueba | **0.558** | 0.565 |
| KS prueba | **0.465** | 0.454 |
| AUC validación cruzada (5 folds, train) | 0.756 ± 0.017 | 0.779 ± 0.027 |
| AUC en entrenamiento | 0.813 | 0.909 |
| Variables | 9 | 18 |
| % malos aprobados al mismo % de aprobación (51.7%) | **12.9%** | 13.6% |

**Lectura:** XGBoost gana muy poco en AUC (menos de 0.01 en prueba) y queda empatado en la decisión de negocio. A cambio, se aleja mucho más entre entrenamiento y prueba (0.91 vs 0.78), lo que indica sobreajuste en un dataset tan chico, y es más difícil de explicar a un cliente rechazado o a un regulador. **Recomiendo la scorecard** como modelo de decisión y dejar XGBoost como retador para monitorear si con más datos la diferencia crece.

## 4. Qué variables pesan
Por Information Value (poder de separar buenos de malos):
1. **Cuenta de cheques** (IV 0.63, muy fuerte): saldo negativo → 48% no paga; sin cuenta de cheques → 12%.
2. **Historial crediticio** (0.25).
3. **Ahorros** (0.22).
4. **Plazo** (0.20): a más de 30 meses no paga 45%; a 9 meses o menos, 16%.
5. Propiedad, antigüedad en el empleo, propósito, otros créditos a plazos y vivienda (0.10 a 0.14).

XGBoost coincide: su variable más importante por mucho es la cuenta de cheques, seguida del plazo y el historial.

Salieron del modelo final por no aportar una vez que estaban las demás: monto, propiedad y edad (p-valor > 0.10).

**Dos patrones raros que hay que saber explicar:**
- "Cuenta crítica / créditos en otros bancos" tiene **menos** malos (18%) que "todo pagado en este banco" (56%).
- "Sin ahorros / desconocido" tiene pocos malos (15%).

No es un error del código: el banco solo observa el comportamiento de los clientes que **aprobó**. Si en su momento solo aprobó "cuentas críticas" muy sólidas por otros lados, esos sobrevivientes se ven buenos. Esto se llama **sesgo de selección** y en un banco real se trata con *reject inference* y con revisión de las reglas junto con el área de negocio.

## 5. Tarjeta de puntos
- Escala estándar: **600 puntos = momios 50:1 de pagar; PDO = 20** (cada 20 puntos los momios se duplican).
- Rango observado en prueba: 423 a 634 puntos.
- Tabla completa en `reports/scorecard_puntos.csv`. Ejemplo: "sin cuenta de cheques" suma 84 puntos y "saldo negativo" suma 40.

## 6. Punto de corte
El corte se elige con datos de **entrenamiento** y se evalúa en prueba:
- Minimizando solo el costo 5:1, el corte óptimo sería **533 puntos**, que aprueba apenas 40%. Esa matriz no incluye los intereses que gana el banco, así que es demasiado conservadora para un negocio real.
- Con un piso de 50% de aprobación, el corte queda en **520 puntos**.

Resultado en prueba (300 solicitudes) con corte 520:

| | Aprobado | Rechazado |
|---|---|---|
| Cliente bueno (210) | 135 | 75 |
| Cliente malo (90) | 20 | 70 |

- Se aprueba **51.7%** de las solicitudes.
- Dentro de lo aprobado, **12.9%** no paga (vs. 30% si se aprobara a todos).
- Se detecta **78%** de los malos; el costo es rechazar al 36% de los buenos.

La curva `reports/figuras/07_aprobacion_vs_malos.png` y la tabla `reports/tabla_cortes_prueba.csv` muestran cómo se mueve ese balance con cualquier otro corte, que es la conversación que se tiene con el área comercial.

## 7. Estabilidad y calibración
- **PSI** del score entre entrenamiento y prueba: **0.015** (< 0.1, estable).
- La calibración por quintiles sigue la diagonal: en el grupo donde la scorecard predice 42% de no pago en promedio, no pagó 38%; en el de 67%, no pagó 65%. El grupo de menor riesgo queda un poco subestimado (predice 5%, real 8%).
- Ojo: la muestra tiene 30% de malos, muy por arriba de una cartera real. Para usar las probabilidades en provisiones habría que recalibrarlas a la tasa real del banco.

## 8. Límites y siguientes pasos
- 1,000 registros es poco: las métricas tienen variación de ±0.02 a 0.03 de AUC entre folds.
- Datos de Alemania de los 90, en marcos alemanes (DM): sirven para demostrar el método, no para decidir créditos hoy.
- Siguientes pasos en un banco real: reject inference, monitoreo mensual de PSI y de la tasa de malos por banda, pruebas de equidad por grupo y un modelo de comportamiento para clientes ya activos.
