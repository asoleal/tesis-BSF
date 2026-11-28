#!/usr/bin/env python3
"""Figura D1: descomposicion del flujo de CO2 en larva y lecho microbiano.

Panel unico: tasa total de la camara, componente larvario y componente
microbiano del modelo C (sin pastoreo ni acople de alimento), mas los
cierres observados de tratamiento (circulos/triangulos para saturados)
y de controles sin larvas, con la simulacion del lecho solo.

Salida: figuras/d1_flujo_co2.png y .pdf
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modelo_d1.parametros import ParametrosEriksen
from modelo_d1.nucleo import tasas_larva
from modelo_d1.lecho import ParametrosLecho, tasas_lecho
from modelo_d1.acople import simular_c, N_LARVAS, T_CAMARA_C
from modelo_d1.camara import carbono_a_ppm_min
from modelo_d1.simulacion import MONTAJE_ECLOSION_D

P = ParametrosEriksen(amax=1.2504, rho=14.9998)
PL = ParametrosLecho(k_ref=0.5034, delta_CS=0.95)

dias = np.linspace(0, 14, 561)
C = simular_c(dias, P, PL)
larva_ppm, micro_ppm = [], []
for i, d in enumerate(dias):
    q = tasas_larva(max(C["B"][i], 0.0), d + MONTAJE_ECLOSION_D, P)
    mic = tasas_lecho(max(C["D_C"][i], 0.0), max(C["X"][i], 0.0),
                      T_CAMARA_C, PL)
    larva_ppm.append(float(carbono_a_ppm_min(N_LARVAS * q["rCO2"] / 1000.0)))
    micro_ppm.append(float(carbono_a_ppm_min(mic["rCmic"])))
larva_ppm = np.array(larva_ppm)
micro_ppm = np.array(micro_ppm)
total = larva_ppm + micro_ppm

# lecho sin larvas (controles): mismo lecho, N=0 -> solo componente microbiano
from scripts_d1.calibrar_etapa1 import simular_control
dias_ctrl = np.array([6.0, 8.0, 10.0])
ctrl_ppm = simular_control(0.5034, 0.95, dias)

fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.plot(dias, total, color="black", lw=2, label="Total (modelo C)")
ax.plot(dias, larva_ppm, "--", color="tab:blue", lw=1.8,
        label="Respiración larvaria")
ax.plot(dias, micro_ppm, ":", color="tab:green", lw=2.2,
        label="Lecho microbiano (con larvas)")
ax.plot(dias, ctrl_ppm, "-.", color="tab:olive", lw=1.5,
        label="Lecho solo (controles)")

# cierres observados de tratamiento
ax.plot([10], [285.57], "o", color="tab:red", ms=8, zorder=5,
        label="Cierre exacto observado")
for d, v in [(6, 474.23), (8, 311.82)]:
    ax.plot([d], [v], "^", color="tab:red", ms=9, mfc="none", mew=1.8,
            zorder=5)
    ax.annotate("", xy=(d, v * 1.18), xytext=(d, v),
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.4))
ax.plot([], [], "^", color="tab:red", ms=9, mfc="none", mew=1.8,
        label="Cierre saturado (cota inferior)")
ax.plot(dias_ctrl, [52.95, 66.85, 80.34], "s", color="tab:olive", ms=6,
        zorder=5, label="Controles observados")

ax.set_xlabel("Día desde el montaje")
ax.set_ylabel(r"Tasa de CO$_2$ (ppm/min)")
ax.set_xlim(0, 14)
ax.set_ylim(0, None)
ax.legend(fontsize=8, loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig("figuras/d1_flujo_co2.png", dpi=200)
fig.savefig("figuras/d1_flujo_co2.pdf")
print("figuras/d1_flujo_co2.png y .pdf generadas")
print(f"Participacion microbiana del total: dia 6 = {100*micro_ppm[np.argmin(abs(dias-6))]/total[np.argmin(abs(dias-6))]:.1f}%, "
      f"dia 10 = {100*micro_ppm[np.argmin(abs(dias-10))]/total[np.argmin(abs(dias-10))]:.1f}%")
