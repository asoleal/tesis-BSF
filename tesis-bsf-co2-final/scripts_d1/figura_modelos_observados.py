#!/usr/bin/env python3
"""Figura D1: E0 (Eriksen puro) vs C (modelo completo) vs datos medidos.

Lineas continuas solo en el rango con mediciones (dias 0 a 10); el tramo
10 a 14 se dibuja discontinuo por ser extrapolacion fuera de datos.
Los cierres saturados se dibujan como cotas inferiores (triangulos con
flecha), nunca como valores exactos.

Salida: figuras/d1_modelos_observados{SUF}.png y .pdf
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modelo_d1.parametros import ParametrosEriksen
from modelo_d1.lecho import ParametrosLecho
from modelo_d1.acople import simular_c, rhs, N_LARVAS
from modelo_d1.simulacion import simular_e0
from modelo_d1.camara import carbono_a_ppm_min

DIAS = np.linspace(0, 11, 441)
CORTE_OBS = 10.0  # ultimo dia con cierre de tratamiento; figura hasta dia 11


def serie_c():
    import pandas as pd
    par = pd.read_csv("resultados/d1/calibracion_etapa2.csv").set_index("parametro")["valor"]
    p = ParametrosEriksen(amax=float(par["a_max"]), rho=float(par["rho"]),
                          freno_continuo=True)
    e1 = pd.read_csv("resultados/d1/calibracion_etapa1.csv").set_index("parametro")["valor"]
    pl = ParametrosLecho(k_ref=float(e1["k_ref"]), delta_CS=float(e1["delta_CS"]))
    C = simular_c(DIAS, p, pl)
    y = np.array([C[k] for k in ("B", "Ltot", "D_C", "X", "CO2", "residuo")])
    return np.array([float(carbono_a_ppm_min(rhs(d, y[:, i], p, pl)[4]))
                     for i, d in enumerate(DIAS)])


def serie_e0():
    E0 = simular_e0(DIAS, ParametrosEriksen())
    return carbono_a_ppm_min(N_LARVAS * E0["rCO2"] / 1000.0)


def tramo(ax, dias, valores, hasta, **kw):
    m = dias <= hasta
    ax.plot(dias[m], valores[m], **kw)


SUF = ""
fig, ax = plt.subplots(figsize=(7.0, 4.2))
c_c = serie_c()
c_e0 = np.asarray(serie_e0())

# verificacion de la suma de componentes en la otra figura:
# total = larva + micro por construccion; aqui solo E0 y C.

for valores, color, etiqueta in [(c_c, "black", "Modelo C (Eriksen + lecho Monod)"),
                                 (c_e0, "tab:gray", "E0 (Eriksen puro, sin reajuste)")]:
    tramo(ax, DIAS, valores, CORTE_OBS, color=color, lw=2, label=etiqueta)
    m = DIAS >= CORTE_OBS
    ax.plot(DIAS[m], valores[m], color=color, lw=1.6, ls="--")

ax.plot([], [], color="0.4", lw=1.6, ls="--",
        label="Extrapolación (días 10–11, sin datos)")
ax.plot([10], [285.57], "o", color="tab:red", ms=8, zorder=5,
        label="Cierre exacto observado")
for d, v in [(6, 474.23), (8, 311.82)]:
    ax.plot([d], [v], "^", color="tab:red", ms=10, mfc="none", mew=1.8,
            zorder=5)
    ax.annotate("", xy=(d, v * 1.22), xytext=(d, v),
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.5))
ax.plot([], [], "^", color="tab:red", ms=10, mfc="none", mew=1.8,
        label="Cierre saturado (cota inferior)")

ax.axvline(CORTE_OBS, color="0.85", lw=0.8, zorder=0)
ax.set_xlabel("Día desde el montaje")
ax.set_ylabel(r"Tasa de CO$_2$ (ppm/min)")
ax.set_xlim(0, 11)
ax.set_ylim(0, 560)
ax.legend(fontsize=8, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig(f"figuras/d1_modelos_observados{SUF}.png", dpi=200)
fig.savefig(f"figuras/d1_modelos_observados{SUF}.pdf")
print(f"figuras/d1_modelos_observados{SUF}.png y .pdf generadas")
for d in (6.0, 8.0, 10.0):
    i = np.argmin(abs(DIAS - d))
    print(f"dia {d:.0f}: E0 = {c_e0[i]:.2f}, C = {c_c[i]:.2f}")
