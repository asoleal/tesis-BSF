"""Acople larva-lecho: EXTENSION de este estudio (Monod, sin pastoreo).

Estados por camara: B, Ltot [mg C/larva], D_C, X, CO2, residuo [g C].

  phi_D = D_C/(K_D + D_C)            (limitacion de alimento, Monod)
  a_eff = a * f_dieta * phi_D        (asimilacion modulada)

El pastoreo se elimino del modelo D1: la calibracion lo llevo a
gamma aproximadamente 0 y la sensibilidad mostro que empeora el ajuste
de forma monotona (resultados/d1/sensibilidad_gamma.csv).

Pulsos D1: 500 g frescos en dia 0 y 250 g en dia 5.
D_C del pulso = g_fresco * MS * delta_C_alim * delta_CS  [g C].
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

from .parametros import ParametrosEriksen
from .nucleo import estado_inicial, tasas_larva
from .lecho import ParametrosLecho, tasas_lecho
from .simulacion import MONTAJE_ECLOSION_D, T_FIN, XDW0_D1

N_LARVAS = 700  # larvas por recipiente (sistema.tex, datos/README.md)
T_CAMARA_C = 27.0
MS_D1 = 0.863            # materia seca del alimento D1 [-]
DELTA_C_ALIM = 0.47      # fraccion de carbono de la MS del alimento [-]
PULSOS_D1 = [(0.0, 500.0), (5.0, 250.0)]  # (dia de montaje, g frescos)


@dataclass(frozen=True)
class ParametrosAcople:
    f_dieta: float = 1.0   # calidad relativa; D1 = 1 por definicion
    K_D: float = 50.0      # semisaturacion del Monod de alimento [g C]


def rhs(t: float, y: np.ndarray, p_larva: ParametrosEriksen,
        p_lecho: ParametrosLecho, p_ac: ParametrosAcople) -> np.ndarray:
    B, Ltot, D_C, X = [max(float(v), 0.0) for v in y[:4]]
    micro = tasas_lecho(D_C, X, T_CAMARA_C, p_lecho)
    phi_D = D_C / (p_ac.K_D + D_C) if D_C > 0.0 else 0.0
    larva = tasas_larva(B, t + MONTAJE_ECLOSION_D, p_larva,
                        p_ac.f_dieta * phi_D)
    consumo = N_LARVAS * larva["rA"] / 1000.0      # mg C -> g C
    dCO2 = N_LARVAS * larva["rCO2"] / 1000.0 + micro["rCmic"]
    return np.array([larva["dB"], larva["dLtot"],
                     -consumo - micro["rdeg"],
                     micro["dX"], dCO2, micro["residuo"]])


def simular_c(dias: np.ndarray, p_larva: ParametrosEriksen,
              p_lecho: ParametrosLecho, p_ac: ParametrosAcople,
              xdw0_mg: float = XDW0_D1) -> dict:
    """Simula el sistema acoplado con los pulsos D1, dias desde montaje."""
    dias = np.asarray(dias, dtype=float)
    B0, L0 = estado_inicial(xdw0_mg, p_larva)
    D_C0 = PULSOS_D1[0][1] * MS_D1 * DELTA_C_ALIM * p_lecho.delta_CS
    y = np.array([B0, L0, D_C0, 1.0, 0.0, 0.0])   # X0 = 1 g C (fijo)
    cortes = sorted({0.0, T_FIN} | {d for d, _ in PULSOS_D1 if 0 < d < T_FIN})
    salida = {k: [] for k in ("B", "Ltot", "D_C", "X", "CO2", "residuo")}
    for a, b in zip(cortes[:-1], cortes[1:]):
        seg = dias[(dias >= a) & (dias <= b)]
        if a > 0.0:
            g = dict(PULSOS_D1)[a]
            y[2] += g * MS_D1 * DELTA_C_ALIM * p_lecho.delta_CS
        sol = solve_ivp(rhs, (a, b), y, args=(p_larva, p_lecho, p_ac),
                        method="LSODA", dense_output=True,
                        rtol=1e-5, atol=1e-8)
        if not sol.success:
            raise RuntimeError(sol.message)
        y = np.asarray(sol.sol(b))  # estado exacto al FINAL del segmento
        for d in seg:
            punto = sol.sol(d)
            for i, k in enumerate(salida):
                salida[k].append(punto[i])
    return {"dia": dias, **{k: np.asarray(v) for k, v in salida.items()}}
