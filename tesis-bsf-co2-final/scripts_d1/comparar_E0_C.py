#!/usr/bin/env python3
"""Comparacion E0 (Eriksen puro) vs C (modelo completo calibrado), D1.

Mismos 3 cierres de gas (sin el cierre excluido de larvas hambrientas)
y los mismos 7 pesajes. RMSE de gas censurado: los cierres saturados
solo penalizan si la prediccion queda por debajo de la cota.
Salida: resultados/d1/comparacion_E0_C.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from modelo_d1.parametros import ParametrosEriksen
from modelo_d1.lecho import ParametrosLecho
from modelo_d1.acople import ParametrosAcople, simular_c, rhs, N_LARVAS
from modelo_d1.camara import carbono_a_ppm_min
from modelo_d1.simulacion import simular_e0
from calibrar_etapa2 import peso_fresco, K_REF, DELTA_CS

DIA_MONTAJE_SEP = 3
_params = pd.read_csv("resultados/d1/calibracion_etapa2.csv").set_index("parametro")["valor"]
A_MAX, RHO = float(_params["a_max"]), float(_params["rho"])


def main():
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

    # E0 puro: sin lecho, parametros originales
    p0 = ParametrosEriksen()
    E0 = simular_e0(np.unique(np.concatenate([dias_gas, dias_crec])), p0)
    dias_E0 = E0["dia"]
    ppm_E0 = {d: float(carbono_a_ppm_min(N_LARVAS * E0["rCO2"][i] / 1000.0))
              for i, d in enumerate(dias_E0)}
    ph_E0 = {d: peso_fresco(max(E0["B"][i], 0.0), max(E0["Ltot"][i], 0.0), p0)
             for i, d in enumerate(dias_E0)}

    # C calibrado
    p = ParametrosEriksen(amax=A_MAX, rho=RHO)
    pl = ParametrosLecho(k_ref=K_REF, delta_CS=DELTA_CS)
    pa = ParametrosAcople()
    dias = np.unique(np.concatenate([dias_gas, dias_crec]))
    C = simular_c(dias, p, pl, pa)
    y = np.array([C[k] for k in ("B", "Ltot", "D_C", "X", "CO2", "residuo")])
    ppm_C = {d: float(carbono_a_ppm_min(rhs(d, y[:, i], p, pl, pa)[4]))
             for i, d in enumerate(dias)}
    ph_C = {d: peso_fresco(max(C["B"][i], 0.0), max(C["Ltot"][i], 0.0), p)
            for i, d in enumerate(dias)}

    e0 = np.array([ppm_E0[d] for d in dias_gas])
    cc = np.array([ppm_C[d] for d in dias_gas])
    res = lambda pred: np.where(sat & (pred >= obs_gas), 0.0, pred - obs_gas)
    rmse = lambda pred: float(np.sqrt(np.mean(res(pred) ** 2)))

    filas = pd.DataFrame({
        "dia": dias_gas, "obs": obs_gas, "saturado": sat,
        "E0": e0, "C": cc,
        "err_E0": res(e0), "err_C": res(cc),
    })
    Path("resultados/d1").mkdir(parents=True, exist_ok=True)
    filas.to_csv("resultados/d1/comparacion_E0_C.csv", index=False)

    media = obs_gas.mean()
    print("Gas D1 (ppm/min):")
    print(filas.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nRMSE censurado: E0 = {rmse(e0):.2f} ({100*rmse(e0)/media:.1f}% de la media) "
          f"| C = {rmse(cc):.2f} ({100*rmse(cc)/media:.1f}%)")
    i = ~sat
    print(f"Cierre exacto dia 10: E0 = {100*(e0[i][0]-obs_gas[i][0])/obs_gas[i][0]:+.1f}% "
          f"| C = {100*(cc[i][0]-obs_gas[i][0])/obs_gas[i][0]:+.1f}%")
    for d, o, s in zip(dias_gas, obs_gas, sat):
        if s:
            print(f"Cobertura cota dia {d:.0f}: E0 {'si' if ppm_E0[d] >= o else 'no'} "
                  f"| C {'si' if ppm_C[d] >= o else 'no'}")

    e0g = np.array([ph_E0[d] for d in dias_crec])
    ccg = np.array([ph_C[d] for d in dias_crec])
    print(f"\nRMSE crecimiento: E0 = {np.sqrt(np.mean((e0g-obs_crec)**2)):.2f} mg "
          f"| C = {np.sqrt(np.mean((ccg-obs_crec)**2)):.2f} mg")


if __name__ == "__main__":
    main()
