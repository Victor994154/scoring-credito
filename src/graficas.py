"""Gráficas del proyecto (PNG estáticos, estilo sobrio y consistente)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

AZUL = "#257de0"     # serie 1: scorecard / buenos
NARANJA = "#f47230"  # serie 2: XGBoost / malos
GRIS = "#9c9c9c"
TEXTO = "#191919"
TEXTO_2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXTO_2, "xtick.color": TEXTO_2,
    "ytick.color": TEXTO_2, "text.color": TEXTO, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def _guardar(fig, ruta):
    fig.savefig(ruta)
    plt.close(fig)


def eda(df, ruta):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    # 1. Variable objetivo
    c = df["malo"].value_counts().sort_index()
    ax[0, 0].bar(["Pagó (bueno)", "No pagó (malo)"], c.values, color=[AZUL, NARANJA], width=0.55)
    for i, v in enumerate(c.values):
        ax[0, 0].text(i, v + 10, f"{v} ({v / len(df):.0%})", ha="center", color=TEXTO)
    ax[0, 0].set_title("Clientes por resultado")
    ax[0, 0].set_ylim(0, c.max() * 1.15)

    # 2. Tasa de malos por cuenta de cheques
    t = df.groupby("cuenta_cheques")["malo"].mean().sort_values()
    ax[0, 1].barh(t.index, t.values, color=AZUL, height=0.55)
    for i, v in enumerate(t.values):
        ax[0, 1].text(v + 0.01, i, f"{v:.0%}", va="center")
    ax[0, 1].axvline(df["malo"].mean(), color=GRIS, ls="--", lw=1)
    ax[0, 1].set_title("% que no pagó según su cuenta de cheques")
    ax[0, 1].set_xlim(0, t.max() * 1.25)
    ax[0, 1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))

    # 3. Tasa de malos por plazo
    bins = [0, 12, 24, 36, 72]
    g = df.groupby(np.digitize(df["plazo_meses"], bins[1:-1], right=True))["malo"].mean()
    etiquetas = ["<= 12", "13-24", "25-36", "> 36"]
    ax[1, 0].bar(etiquetas, g.values, color=AZUL, width=0.55)
    for i, v in enumerate(g.values):
        ax[1, 0].text(i, v + 0.01, f"{v:.0%}", ha="center")
    ax[1, 0].set_title("% que no pagó según el plazo (meses)")
    ax[1, 0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[1, 0].set_ylim(0, g.max() * 1.2)

    # 4. Monto por resultado
    for val, color, nombre in [(0, AZUL, "Pagó"), (1, NARANJA, "No pagó")]:
        ax[1, 1].hist(df.loc[df["malo"] == val, "monto_credito"], bins=30, alpha=0.6,
                      color=color, label=nombre, density=True)
    ax[1, 1].set_title("Distribución del monto del crédito (DM)")
    ax[1, 1].legend()
    ax[1, 1].set_yticks([])
    fig.tight_layout()
    _guardar(fig, ruta)


def iv(tabla_iv, ruta, umbral=0.02):
    t = tabla_iv.sort_values("iv")
    fig, ax = plt.subplots(figsize=(8, 6))
    colores = [AZUL if v >= umbral else GRIS for v in t["iv"]]
    ax.barh(t["variable"], t["iv"], color=colores, height=0.6)
    for i, v in enumerate(t["iv"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(umbral, color=TEXTO_2, ls="--", lw=1)
    ax.text(umbral + 0.005, -0.9, "mínimo 0.02", color=TEXTO_2, fontsize=9)
    ax.set_title("Poder predictivo de cada variable (Information Value)")
    ax.set_xlabel("IV (en gris: no aporta, se descarta)")
    _guardar(fig, ruta)


def woe_variables(binner, variables, ruta):
    n = len(variables)
    cols = 2
    filas = int(np.ceil(n / cols))
    fig, axes = plt.subplots(filas, cols, figsize=(14, 3.2 * filas))
    for ax, v in zip(np.ravel(axes), variables):
        t = binner.tabla_bins(v)
        etiquetas = [e if len(e) < 40 else e[:38] + "…" for e in t["bin"]]
        ax.barh(etiquetas, t["tasa_malos"], color=AZUL, height=0.55)
        for i, r in enumerate(t["tasa_malos"]):
            ax.text(r + 0.01, i, f"{r:.0%}", va="center", fontsize=9)
        ax.set_title(v, fontsize=11)
        ax.set_xlim(0, max(0.7, t["tasa_malos"].max() * 1.25))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.tick_params(axis="y", labelsize=8)
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("% de clientes que no pagaron en cada grupo (datos de entrenamiento)",
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    _guardar(fig, ruta)


def roc(y, p_score, p_xgb, m_score, m_xgb, ruta):
    fig, ax = plt.subplots(figsize=(6, 6))
    for p, color, nombre, m in [(p_score, AZUL, "Scorecard (logística + WoE)", m_score),
                                (p_xgb, NARANJA, "XGBoost", m_xgb)]:
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{nombre}: AUC {m['auc']:.3f}, Gini {m['gini']:.3f}")
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1)
    ax.set_xlabel("% de buenos clientes rechazados")
    ax.set_ylabel("% de malos clientes detectados")
    ax.set_title("Curva ROC en datos de prueba")
    ax.legend(loc="lower right")
    _guardar(fig, ruta)


def ks_y_distribucion(score, y, ruta):
    score, y = np.asarray(score), np.asarray(y)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.linspace(score.min(), score.max(), 25)
    ax[0].hist(score[y == 0], bins=bins, alpha=0.6, color=AZUL, label="Pagó", density=True)
    ax[0].hist(score[y == 1], bins=bins, alpha=0.6, color=NARANJA, label="No pagó", density=True)
    ax[0].set_title("Distribución del score (prueba)")
    ax[0].set_xlabel("Score (más alto = menor riesgo)")
    ax[0].set_yticks([])
    ax[0].legend()

    orden = np.sort(np.unique(score))
    acum_b = [(score[y == 0] <= s).mean() for s in orden]
    acum_m = [(score[y == 1] <= s).mean() for s in orden]
    dif = np.array(acum_m) - np.array(acum_b)
    k = int(np.argmax(dif))
    ax[1].plot(orden, acum_m, color=NARANJA, lw=2, label="Malos acumulados")
    ax[1].plot(orden, acum_b, color=AZUL, lw=2, label="Buenos acumulados")
    ax[1].vlines(orden[k], acum_b[k], acum_m[k], color=TEXTO, lw=1.5)
    ax[1].text(orden[k] - 4, (acum_b[k] + acum_m[k]) / 2, f"KS = {dif[k]:.2f}\nen {orden[k]:.0f} pts", ha="right")
    ax[1].set_title("Estadístico KS (prueba)")
    ax[1].set_xlabel("Score")
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[1].legend(loc="lower right")
    fig.tight_layout()
    _guardar(fig, ruta)


def calibracion(cal_score, cal_xgb, ruta):
    fig, ax = plt.subplots(figsize=(6, 6))
    lim = max(cal_score["tasa_real"].max(), cal_xgb["tasa_real"].max(),
              cal_score["pd_predicha"].max(), cal_xgb["pd_predicha"].max()) * 1.1
    ax.plot([0, lim], [0, lim], color=GRIS, ls="--", lw=1, label="Calibración perfecta")
    ax.plot(cal_score["pd_predicha"], cal_score["tasa_real"], "o-", color=AZUL, lw=2, ms=8, label="Scorecard")
    ax.plot(cal_xgb["pd_predicha"], cal_xgb["tasa_real"], "o-", color=NARANJA, lw=2, ms=8, label="XGBoost")
    ax.set_xlabel("Probabilidad de no pago predicha (promedio del grupo)")
    ax.set_ylabel("% real de no pago en el grupo")
    ax.set_title("Calibración por quintiles (prueba)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(loc="upper left")
    _guardar(fig, ruta)


def tradeoff(tabla, corte, ruta):
    tabla = tabla[tabla["tasa_aprobacion"] >= 0.1]  # abajo de 10% hay muy pocos clientes y la curva es ruido
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tabla["tasa_aprobacion"], tabla["tasa_malos_aprobados"], color=AZUL, lw=2)
    fila = tabla.loc[tabla["corte"] == corte].iloc[0]
    ax.plot(fila["tasa_aprobacion"], fila["tasa_malos_aprobados"], "o", color=NARANJA, ms=10,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"Corte {corte:.0f} pts\naprueba {fila['tasa_aprobacion']:.0%}, "
                f"malos {fila['tasa_malos_aprobados']:.1%}",
                (fila["tasa_aprobacion"], fila["tasa_malos_aprobados"]),
                xytext=(-150, 25), textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color=TEXTO_2))
    ax.set_xlabel("% de solicitudes aprobadas")
    ax.set_ylabel("% de aprobados que no pagan")
    ax.set_title("Más aprobación = más clientes malos dentro (prueba)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    _guardar(fig, ruta)


def importancia(imp, ruta):
    t = imp.sort_values("caida_auc")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(t["variable"], t["caida_auc"], xerr=t["desv"], color=NARANJA, height=0.6,
            error_kw=dict(ecolor=TEXTO_2, lw=1))
    ax.set_title("XGBoost: cuánto baja el AUC si revolvemos cada variable")
    ax.set_xlabel("Caída del AUC en prueba (importancia por permutación)")
    _guardar(fig, ruta)
