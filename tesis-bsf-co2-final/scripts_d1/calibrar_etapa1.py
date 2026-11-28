#!/usr/bin/env python3
"""Etapa 1 (D1): calibra k_ref y delta_CS del lecho contra los controles.

Sin larvas (N=0): solo D_C y X [g C]. Los controles son los cierres
Control_Alimento_D1 de CO2, dias larvarios 6, 8 y 10.
Salida: resultados/d1/calibracion_etapa1.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from modelo_d1.lecho import ParametrosLecho, tasas_lecho
from modelo_d1.camara import carbono_a_ppm_min, T_K
from modelo_d1.acople import PULSOS_D1, MS_D1, DELTA_C_ALIM, T_CAMARA_C

T_FIN = 14.0
DIA_MONTAJE_SEP = 3
BOUNDS = {"log10_k_ref": (-3.0, 0.0), "delta_CS": (0.05, 0.95)}
ARRANQUES = [(-1.3, 0.6), (-0.3, 0.6), (-1.3, 0.2), (-0.3, 0.9)]


def simular_control(k_ref: float, delta_CS: float, dias: np.ndarray):
    """Lecho sin larvas con los pulsos D1; devuelve ppm/min en `dias`."""
    p = ParametrosLecho(k_ref=k_ref, delta_CS=delta_CS)
    y = np.array([PULSOS_D1[0][1] * MS_D1 * DELTA_C_ALIM * delta_CS, 1.0])

    def rhs(t, y):
        q = tasas_lecho(y[0], y[1], T_CAMARA_C, p)
        return [q["dD_C"], q["dX"]]

    ppm = {}
    cortes = [0.0, 5.0, T_FIN]
    for a, b in zip(cortes[:-1], cortes[1:]):
        if a > 0.0:
            y[0] += dict(PULSOS_D1)[a] * MS_D1 * DELTA_C_ALIM * delta_CS
        sol = solve_ivp(rhs, (a, b), y, method="LSODA",
                        dense_output=True, rtol=1e-7, atol=1e-10)
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1]
        for d in dias[(dias >= a) & (dias <= b)]:
            D_C, X = sol.sol(d)
            q = tasas_lecho(max(D_C, 0.0), max(X, 0.0), T_CAMARA_C, p)
            ppm[d] = float(carbono_a_ppm_min(q["rCmic"], T_K=T_K))
    return np.array([ppm[d] for d in dias])


def main():
    df = pd.read_csv("datos/procesados/cierres_canonicos.csv")
    ctrl = df[(df["Etiqueta"] == "Control_Alimento_D1") & (df["Gas"] == "co2")]
    dias = ctrl["Dia_Experimento"].to_numpy(float) - DIA_MONTAJE_SEP
    obs = ctrl["tasa_ppm_min_tiempo"].to_numpy(float)

    def residuos(theta):
        return simular_control(10.0 ** theta[0], theta[1], dias) - obs

    lo = np.array([BOUNDS["log10_k_ref"][0], BOUNDS["delta_CS"][0]])
    hi = np.array([BOUNDS["log10_k_ref"][1], BOUNDS["delta_CS"][1]])
    mejor = None
    for arranque in ARRANQUES:
        x0 = np.clip(np.array(arranque), lo + 1e-9, hi - 1e-9)
        sol = least_squares(residuos, x0, bounds=(lo, hi), method="trf")
        if mejor is None or sol.cost < mejor.cost:
            mejor = sol
    k_ref, delta_CS = 10.0 ** mejor.x[0], mejor.x[1]
    pred = simular_control(k_ref, delta_CS, dias)
    rmse = float(np.sqrt(np.mean((pred - obs) ** 2)))
    frontera = abs(np.log10(k_ref) - hi[0]) < 1e-3

    Path("resultados/d1").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "parametro": ["k_ref", "delta_CS"],
        "valor": [k_ref, delta_CS],
        "unidad": ["d^-1", "-"],
        "en_frontera": [frontera, False],
    }).to_csv("resultados/d1/calibracion_etapa1.csv", index=False)

    print(f"k_ref = {k_ref:.4f} d^-1" + (" [FRONTERA SUPERIOR]" if frontera else ""))
    print(f"delta_CS = {delta_CS:.4f}")
    print(f"RMSE = {rmse:.2f} ppm/min ({100*rmse/obs.mean():.1f}% de la media {obs.mean():.2f})")
    for d, o, pr in zip(dias, obs, pred):
        print(f"  dia {d:.0f}: obs = {o:6.2f} | modelo = {pr:6.2f} | error = {100*(pr-o)/o:+.1f}%")


if __name__ == "__main__":
    main()
