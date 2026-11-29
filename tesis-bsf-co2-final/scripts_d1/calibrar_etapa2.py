#!/usr/bin/env python3
"""Etapa 2 (D1): calibra a_max y rho contra gas y crecimiento (sin pastoreo).

Gas: 3 cierres D1 de tratamiento (dias larvarios 6 y 8 saturados y 10
exacto). Los saturados son cotas inferiores: el residuo es cero si el
modelo predice por encima, y (pred - obs)/25 si queda por debajo.
Se excluye un cierre adicional del dia 6 (Muestra_ID
experimento1_D1_voraz_tenian_hambre_col1) por decision experimental.
Crecimiento: 7 pesajes D1 (dias 0 a 14), residuo ponderado por la
desviacion estandar entre recipientes con piso del 10% del valor.

No hay etapa 3: el experimento no tiene datos de prepupa.
Salida: resultados/d1/calibracion_etapa2.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from modelo_d1.parametros import ParametrosEriksen
from modelo_d1.lecho import ParametrosLecho
from modelo_d1.acople import simular_c, rhs, N_LARVAS
from modelo_d1.camara import carbono_a_ppm_min
from modelo_d1.simulacion import XDW0_D1, MONTAJE_ECLOSION_D
from modelo_d1.nucleo import instar

DIA_MONTAJE_SEP = 3
F_MS = 0.325
PESO_GAS = 25.0  # ppm/min, ponderacion declarada (no metrologica)
BOUNDS = {"a_max": (1.0, 1.5), "rho": (0.5, 15.0)}
ARRANQUES = [(1.2, 3.0), (1.4, 8.0), (1.1, 1.0), (1.5, 12.0), (1.4759, 6.5922)]

# etapa 1 (D1): se lee del CSV de calibracion, fuente unica de parametros
_etapa1 = pd.read_csv("resultados/d1/calibracion_etapa1.csv").set_index("parametro")["valor"]
K_REF = float(_etapa1["k_ref"])
DELTA_CS = float(_etapa1["delta_CS"])


def peso_fresco(B, Ltot, p):
    """B, Ltot del nucleo -> peso fresco [mg] (conversion del archivo)."""
    return ((1.0 - p.delta_LB) * B / (p.delta_CB * p.delta_O)
            + Ltot / p.delta_CL) / F_MS


def predecir(theta, dias_gas, dias_crec, suavizado=True):
    a_max, rho = theta
    p = ParametrosEriksen(amax=a_max, rho=rho, freno_continuo=suavizado)
    pl = ParametrosLecho(k_ref=K_REF, delta_CS=DELTA_CS)
    dias = np.unique(np.concatenate([dias_gas, dias_crec]))
    # la restriccion de prepupa se evalua en rejilla fina, no solo en los
    # dias de medicion (antes se escapaba la transicion entre observaciones)
    dias_fino = np.unique(np.concatenate([dias, np.arange(0.0, 14.01, 0.1)]))
    C = simular_c(dias_fino, p, pl)
    y = np.array([C[k] for k in ("B", "Ltot", "D_C", "X", "CO2", "residuo")])
    y = np.array([C[k] for k in ("B", "Ltot", "D_C", "X", "CO2", "residuo")])
    ppm = {d: float(carbono_a_ppm_min(rhs(d, y[:, i], p, pl)[4]))
           for i, d in enumerate(dias_fino)}
    ph = {d: peso_fresco(max(C["B"][i], 0.0), max(C["Ltot"][i], 0.0), p)
          for i, d in enumerate(dias_fino)}
    dias_t7 = [d for i, d in enumerate(dias_fino)
               if instar(max(C["B"][i], 0.0), d + MONTAJE_ECLOSION_D, p) == 7]
    t7 = min(dias_t7) if dias_t7 else None
    return (np.array([ppm[d] for d in dias_gas]),
            np.array([ph[d] for d in dias_crec]), t7)


def main(suavizado=True):
    import os
    PESO_EXACTO = float(os.environ.get("PESO_EXACTO", "1.0"))
    SUAVIZADO = suavizado
    cierres = pd.read_csv("datos/procesados/cierres_etiquetados.csv")
    gas = cierres[(~cierres["excluir_promedio"]) & (cierres["Gas"] == "co2")
                  & (cierres["condicion"] == "tratamiento") & (cierres["dieta"] == "D1")
                  & (cierres["Muestra_ID"] != "experimento1_D1_voraz_tenian_hambre_col1")]
    dias_gas = gas["Dia_Experimento"].to_numpy(float) - DIA_MONTAJE_SEP
    obs_gas = gas["tasa_ppm_min_tiempo"].to_numpy(float)
    sat = gas["Saturado"].to_numpy(bool)

    crec = pd.read_csv("datos/procesados/crecimiento_canonico.csv")
    crec = crec[crec["dieta"] == "D1"]
    dias_crec = crec["dia_larvario"].to_numpy(float)
    obs_crec = crec["ph_mg"].to_numpy(float)
    de = np.maximum(crec["de_mg"].to_numpy(float), 0.1 * obs_crec)

    def residuos(theta):
        ppm, ph, t7 = predecir(theta, dias_gas, dias_crec, SUAVIZADO)
        # el unico cierre exacto pesa PESO_EXACTO veces mas que los saturados
        w = np.where(sat, 1.0, PESO_EXACTO)
        r_gas = np.where(sat & (ppm >= obs_gas), 0.0, (ppm - obs_gas) / PESO_GAS * w)
        # restriccion observada: la prepupa ocurrio entre los dias 14 y 16;
        # se penaliza cualquier entrada en instar 7 antes del dia 14
        r_t7 = 50.0 * max(0.0, 14.0 - t7) if t7 is not None else 0.0
        return np.concatenate([r_gas, (ph - obs_crec) / de, [r_t7]])

    lo = np.array([b[0] for b in BOUNDS.values()])
    hi = np.array([b[1] for b in BOUNDS.values()])
    mejor = None
    for x0 in ARRANQUES:
        sol = least_squares(residuos, np.clip(x0, lo + 1e-9, hi - 1e-9),
                            bounds=(lo, hi), method="trf")
        if mejor is None or sol.cost < mejor.cost:
            mejor = sol
    a_max, rho = mejor.x
    ppm, ph, t7 = predecir(mejor.x, dias_gas, dias_crec, SUAVIZADO)

    residuo_sat = np.where(sat & (ppm >= obs_gas), 0.0, ppm - obs_gas)
    rmse_cens = float(np.sqrt(np.mean(residuo_sat ** 2)))
    rmse_crec = float(np.sqrt(np.mean((ph - obs_crec) ** 2)))

    sufijo = "" if PESO_EXACTO == 1.0 else f"_w{PESO_EXACTO:g}"
    Path("resultados/d1").mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "parametro": ["a_max", "rho"],
        "valor": [a_max, rho],
        "cota_inferior": lo, "cota_superior": hi,
    }).to_csv(f"resultados/d1/calibracion_etapa2{sufijo}.csv", index=False)

    print(f"a_max = {a_max:.4f} d^-1, rho = {rho:.4f} mg C/d")
    print(f"prepupa: {'dia ' + format(t7, '.1f') if t7 is not None else 'no ocurre antes del dia 14'}")
    print(f"RMSE gas censurado = {rmse_cens:.2f} ppm/min")
    print(f"RMSE crecimiento = {rmse_crec:.2f} mg (media obs = {obs_crec.mean():.1f} mg)")
    print("\nGas (cierre a cierre):")
    for d, o, s, pr in zip(dias_gas, obs_gas, sat, ppm):
        marca = "sat" if s else "exacto"
        print(f"  dia {d:.0f} [{marca}]: obs = {o:7.2f} | modelo = {pr:7.2f}")
    print("\nCrecimiento (peso fresco, mg):")
    for d, o, pr in zip(dias_crec, obs_crec, ph):
        print(f"  dia {d:4.0f}: obs = {o:6.1f} | modelo = {pr:6.1f} | error = {100*(pr-o)/o:+.1f}%")


if __name__ == "__main__":
    main(suavizado="--original" not in sys.argv)  # suavizado por defecto
