#!/usr/bin/env python3
"""Analisis exploratorio: lecho con dos pools de carbono (rapido + lento).

Extension tipo RothC/CENTURY: cada pulso de alimento se reparte en una
fraccion facilmente degradable (D_F, cinetica rapida) y una recalcitrante
(D_S, lenta). Ambas comparten la biomasa microbiana X y la humedad/temperatura.

  rdeg = k_eff_F * X * D_F/(K_SM + D_F) + k_eff_S * X * D_S/(K_SM + D_S)

Nucleo larvario CONGELADO en los valores finales de la etapa 2 sin
pastoreo (a_max=1.5, rho=14.9937); delta_CS = 0.95 fijo de la etapa 1.
Segunda evaluacion, con el integrador corregido y sin pastoreo.
Se calibran solo k_F, k_S y f_F contra las 6 observaciones de gas D1
(3 controles + 3 tratamientos). Pregunta del analisis: el pool rapido
alcanza la cota del dia 6 sin deteriorar los controles ni el cierre exacto?

Salida: resultados/d1/dos_pools.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from modelo_d1.parametros import ParametrosEriksen
from modelo_d1.nucleo import estado_inicial, tasas_larva
from modelo_d1.lecho import ParametrosLecho
from modelo_d1.acople import (ParametrosAcople, PULSOS_D1, MS_D1,
                              DELTA_C_ALIM, N_LARVAS, T_CAMARA_C)
from modelo_d1.camara import carbono_a_ppm_min
from modelo_d1.simulacion import MONTAJE_ECLOSION_D, T_FIN, XDW0_D1

DIA_MONTAJE_SEP = 3
K_SM = 50.0
DELTA_CS = 0.95
P_LARVA = ParametrosEriksen(amax=1.5, rho=14.9937)  # nucleo final sin pastoreo
P_AC = ParametrosAcople()  # sin pastoreo: el modelo D1 final lo elimino
P_LECHO = ParametrosLecho()  # solo para Y_X, Y_Cmic, k_d, Q10, etc.
K_D = P_AC.K_D
BOUNDS = [(-1.0, 1.0), (-3.0, 0.0), (0.05, 0.95)]  # log10 k_F, log10 k_S, f_F
ARRANQUES = [(0.0, -1.3, 0.3), (0.5, -2.0, 0.5), (-0.5, -0.5, 0.2),
             (0.7, -2.5, 0.7)]


def factores(p: ParametrosLecho):
    fT = p.Q10 ** ((T_CAMARA_C - p.T_ref_C) / 10.0)
    return fT * p.theta / (p.K_theta + p.theta)


def rhs_2pools(t, y, k_F, k_S, f_F, con_larvas):
    D_F, D_S, X, B, Ltot = [max(float(v), 0.0) for v in y[:5]]
    fac = factores(P_LECHO)
    rF = k_F * fac * X * D_F / (K_SM + D_F) if D_F > 0 else 0.0
    rS = k_S * fac * X * D_S / (K_SM + D_S) if D_S > 0 else 0.0
    rdeg = rF + rS
    r_endog = P_LECHO.k_d * X
    rCmic = P_LECHO.Y_Cmic * rdeg + r_endog
    if con_larvas:
        phi_D = (D_F + D_S) / (K_D + D_F + D_S) if (D_F + D_S) > 0 else 0.0
        larva = tasas_larva(B, t + MONTAJE_ECLOSION_D, P_LARVA,
                            P_AC.f_dieta * phi_D)
        consumo = N_LARVAS * larva["rA"] / 1000.0
        pastoreo = 0.0
        dB, dL = larva["dB"], larva["dLtot"]
        rCO2_lar = N_LARVAS * larva["rCO2"] / 1000.0
    else:
        consumo = pastoreo = rCO2_lar = dB = dL = 0.0
    # el consumo larvario se reparte entre pools en proporcion a su stock
    tot = D_F + D_S
    c_F = consumo * D_F / tot if tot > 0 else 0.0
    c_S = consumo - c_F
    dCO2 = rCO2_lar + rCmic
    return np.array([-rF - c_F, -rS - c_S,
                     P_LECHO.Y_X * rdeg - r_endog - pastoreo,
                     dB, dL, dCO2])


def simular(k_F, k_S, f_F, dias, con_larvas):
    dias = np.asarray(dias, float)
    D0 = PULSOS_D1[0][1] * MS_D1 * DELTA_C_ALIM * DELTA_CS
    B0, L0 = estado_inicial(XDW0_D1, P_LARVA) if con_larvas else (0.0, 0.0)
    y = np.array([D0 * f_F, D0 * (1 - f_F), 1.0, B0, L0, 0.0])
    salida = np.zeros((6, len(dias)))
    for a, b in [(0.0, 5.0), (5.0, T_FIN)]:
        if a > 0.0:
            Dp = dict(PULSOS_D1)[a] * MS_D1 * DELTA_C_ALIM * DELTA_CS
            y[0] += Dp * f_F
            y[1] += Dp * (1 - f_F)
        seg = dias[(dias >= a) & (dias <= b)]
        sol = solve_ivp(rhs_2pools, (a, b), y, args=(k_F, k_S, f_F, con_larvas),
                        method="LSODA", dense_output=True, rtol=1e-5, atol=1e-8)
        if not sol.success:
            raise RuntimeError(sol.message)
        y = sol.y[:, -1]
        for i, d in enumerate(dias):
            if a < d <= b or (a == 0.0 and d == 0.0):
                salida[:, i] = sol.sol(d)
    return salida


def predicciones(k_F, k_S, f_F, dias_ctrl, dias_trat):
    Yc = simular(k_F, k_S, f_F, dias_ctrl, con_larvas=False)
    Yt = simular(k_F, k_S, f_F, dias_trat, con_larvas=True)
    # tasa instantanea: se reevalua el rhs sobre la trayectoria (Y[5] es el
    # CO2 ACUMULADO; la tasa es su derivada, rhs[5])
    tc = np.array([rhs_2pools(d, Yc[:, i], k_F, k_S, f_F, False)[5]
                   for i, d in enumerate(dias_ctrl)])
    tt = np.array([rhs_2pools(d, Yt[:, i], k_F, k_S, f_F, True)[5]
                   for i, d in enumerate(dias_trat)])
    return carbono_a_ppm_min(tc), carbono_a_ppm_min(tt)


def main():
    df = pd.read_csv("datos/procesados/cierres_canonicos.csv")
    ctrl = df[(df["Etiqueta"] == "Control_Alimento_D1") & (df["Gas"] == "co2")]
    dias_ctrl = ctrl["Dia_Experimento"].to_numpy(float) - DIA_MONTAJE_SEP
    obs_ctrl = ctrl["tasa_ppm_min_tiempo"].to_numpy(float)

    ce = pd.read_csv("datos/procesados/cierres_etiquetados.csv")
    gas = ce[(~ce["excluir_promedio"]) & (ce["Gas"] == "co2")
             & (ce["condicion"] == "tratamiento") & (ce["dieta"] == "D1")
             & (ce["Muestra_ID"] != "experimento1_D1_voraz_tenian_hambre_col1")]
    dias_trat = gas["Dia_Experimento"].to_numpy(float) - DIA_MONTAJE_SEP
    obs_trat = gas["tasa_ppm_min_tiempo"].to_numpy(float)
    sat = gas["Saturado"].to_numpy(bool)

    def residuos(theta):
        k_F, k_S, f_F = 10 ** theta[0], 10 ** theta[1], theta[2]
        pc, pt = predicciones(k_F, k_S, f_F, dias_ctrl, dias_trat)
        r_c = (pc - obs_ctrl) / 25.0
        r_t = np.where(sat & (pt >= obs_trat), 0.0, (pt - obs_trat) / 25.0)
        return np.concatenate([r_c, r_t])

    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])
    mejor = None
    for x0 in ARRANQUES:
        sol = least_squares(residuos, np.clip(x0, lo + 1e-9, hi - 1e-9),
                            bounds=(lo, hi), method="trf")
        if mejor is None or sol.cost < mejor.cost:
            mejor = sol
    k_F, k_S, f_F = 10 ** mejor.x[0], 10 ** mejor.x[1], mejor.x[2]
    pc, pt = predicciones(k_F, k_S, f_F, dias_ctrl, dias_trat)

    res_t = np.where(sat & (pt >= obs_trat), 0.0, pt - obs_trat)
    rmse_c = float(np.sqrt(np.mean((pc - obs_ctrl) ** 2)))
    rmse_t = float(np.sqrt(np.mean(res_t ** 2)))

    Path("resultados/d1").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "parametro": ["k_F", "k_S", "f_F"],
        "valor": [k_F, k_S, f_F],
    }).to_csv("resultados/d1/dos_pools.csv", index=False)

    print(f"k_F = {k_F:.4f} d^-1, k_S = {k_S:.4f} d^-1, f_F = {f_F:.3f}")
    print(f"RMSE controles = {rmse_c:.2f} ppm/min (un pool: 2.07)")
    print(f"RMSE tratamientos censurado = {rmse_t:.2f} ppm/min (un pool: 66.60)")
    print("\nControles:")
    for d, o, pr in zip(dias_ctrl, obs_ctrl, pc):
        print(f"  dia {d:.0f}: obs = {o:6.2f} | 2 pools = {pr:6.2f}")
    print("Tratamientos:")
    for d, o, s, pr in zip(dias_trat, obs_trat, sat, pt):
        print(f"  dia {d:.0f} [{'sat' if s else 'exacto'}]: obs = {o:6.2f} | 2 pools = {pr:6.2f}"
              + ("  [COTA CUBIERTA]" if s and pr >= o else ""))


if __name__ == "__main__":
    main()
