#!/usr/bin/env python3
"""Sensibilidad local y verificacion de optimalidad de los parametros D1.

1) Perturbaciones locales de k_ref, delta_CS, a_max y rho (+-20%, solo
   hacia el interior en las fronteras), midiendo RMSE de gas censurado,
   RMSE de crecimiento y el cierre exacto del dia 10.
2) Perfil de costo unidimensional alrededor del valor calibrado.
3) Rejilla a_max x rho para descartar otro minimo local con costo menor.

Salida: resultados/d1/sensibilidad_parametros.csv y optimo_rejilla.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from calibrar_etapa2 import predecir, PESO_GAS, DIA_MONTAJE_SEP, K_REF, DELTA_CS
from modelo_d1.parametros import ParametrosEriksen
from modelo_d1.lecho import ParametrosLecho
from modelo_d1.acople import simular_c, rhs
from modelo_d1.nucleo import instar
from modelo_d1.simulacion import MONTAJE_ECLOSION_D
from modelo_d1.camara import carbono_a_ppm_min

_e2 = pd.read_csv("resultados/d1/calibracion_etapa2.csv").set_index("parametro")["valor"]
BASE = {"k_ref": K_REF, "delta_CS": DELTA_CS,
        "a_max": float(_e2["a_max"]), "rho": float(_e2["rho"])}
COTAS = {"k_ref": (1e-3, 1.0), "delta_CS": (0.05, 0.95),
         "a_max": (1.0, 1.5), "rho": (0.5, 15.0)}


def cargar_datos():
    ce = pd.read_csv("datos/procesados/cierres_etiquetados.csv")
    gas = ce[(~ce["excluir_promedio"]) & (ce["Gas"] == "co2")
             & (ce["condicion"] == "tratamiento") & (ce["dieta"] == "D1")
             & (ce["Muestra_ID"] != "experimento1_D1_voraz_tenian_hambre_col1")]
    dias_gas = gas["Dia_Experimento"].to_numpy(float) - DIA_MONTAJE_SEP
    obs_gas = gas["tasa_ppm_min_tiempo"].to_numpy(float)
    sat = gas["Saturado"].to_numpy(bool)
    crec = pd.read_csv("datos/procesados/crecimiento_canonico.csv")
    crec = crec[crec["dieta"] == "D1"]
    return (dias_gas, obs_gas, sat, crec["dia_larvario"].to_numpy(float),
            crec["ph_mg"].to_numpy(float),
            np.maximum(crec["de_mg"].to_numpy(float), 0.1 * crec["ph_mg"]))


def evaluar(k_ref, delta_CS, a_max, rho, datos):
    dias_gas, obs_gas, sat, dias_crec, obs_crec, de = datos
    p = ParametrosEriksen(amax=a_max, rho=rho, freno_continuo=True)
    pl = ParametrosLecho(k_ref=k_ref, delta_CS=delta_CS)
    dias = np.unique(np.concatenate([dias_gas, dias_crec]))
    dias_fino = np.unique(np.concatenate([dias, np.arange(0.0, 14.01, 0.1)]))
    C = simular_c(dias_fino, p, pl)
    y = np.array([C[k] for k in ("B", "Ltot", "D_C", "X", "CO2", "residuo")])
    ppm = {d: float(carbono_a_ppm_min(rhs(d, y[:, i], p, pl)[4]))
           for i, d in enumerate(dias_fino)}
    from calibrar_etapa2 import peso_fresco
    ph = {d: peso_fresco(max(C["B"][i], 0.0), max(C["Ltot"][i], 0.0), p)
          for i, d in enumerate(dias_fino)}
    pg = np.array([ppm[d] for d in dias_gas])
    pc = np.array([ph[d] for d in dias_crec])
    res = np.where(sat & (pg >= obs_gas), 0.0, pg - obs_gas)
    r_gas = res / PESO_GAS
    r_crec = (pc - obs_crec) / de
    dias_t7 = [d for i, d in enumerate(dias_fino)
               if instar(max(C["B"][i], 0.0), d + MONTAJE_ECLOSION_D, p) == 7]
    t7 = min(dias_t7) if dias_t7 else None
    r_t7 = 50.0 * max(0.0, 14.0 - t7) if t7 is not None else 0.0
    return {
        "rmse_gas": float(np.sqrt(np.mean(res ** 2))),
        "rmse_crec": float(np.sqrt(np.mean((pc - obs_crec) ** 2))),
        "dia10": float(pg[-1]),
        "costo": float(0.5 * (np.sum(r_gas ** 2) + np.sum(r_crec ** 2) + r_t7 ** 2)),
    }


def main():
    datos = cargar_datos()
    base = evaluar(**BASE, datos=datos)
    print(f"Base: costo={base['costo']:.3f}, RMSE gas={base['rmse_gas']:.2f}, "
          f"crec={base['rmse_crec']:.2f}, dia10={base['dia10']:.2f}\n")

    filas = []
    for nombre, v0 in BASE.items():
        lo, hi = COTAS[nombre]
        for pct in (-20, -10, -5, 5, 10, 20):
            v = np.clip(v0 * (1 + pct / 100), lo, hi)
            if abs(v - v0) < 1e-9:
                continue
            kw = dict(BASE)
            kw[nombre] = v
            r = evaluar(**kw, datos=datos)
            filas.append({"parametro": nombre, "perturbacion_pct": pct,
                          "valor": v, **r})
            print(f"{nombre:9s} {pct:+4d}% -> costo={r['costo']:8.3f} "
                  f"(base {base['costo']:.3f}), gas={r['rmse_gas']:6.2f}, "
                  f"crec={r['rmse_crec']:6.2f}")
    Path("resultados/d1").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv("resultados/d1/sensibilidad_parametros.csv",
                               index=False)

    # rejilla a_max x rho: hay otro minimo con menor costo?
    rej = []
    for a in np.linspace(1.0, 1.5, 11):
        for r_ in np.linspace(0.5, 15.0, 30):
            ev = evaluar(K_REF, DELTA_CS, a, r_, datos)
            rej.append({"a_max": a, "rho": r_, "costo": ev["costo"]})
    rej = pd.DataFrame(rej)
    rej.to_csv("resultados/d1/optimo_rejilla.csv", index=False)
    mejor = rej.loc[rej["costo"].idxmin()]
    print(f"\nRejilla a_max x rho ({len(rej)} puntos): minimo en "
          f"a_max={mejor['a_max']:.3f}, rho={mejor['rho']:.3f}, "
          f"costo={mejor['costo']:.3f} (base {base['costo']:.3f})")
    n_mejores = int((rej["costo"] < base["costo"] - 1e-6).sum())
    print(f"Puntos de la rejilla con costo MENOR que el calibrado: {n_mejores}")


if __name__ == "__main__":
    main()
