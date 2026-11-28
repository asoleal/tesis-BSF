"""Integracion temporal del nucleo de Eriksen, variante D1.

Eje de tiempo: dias desde el montaje (0 a 14).
El nucleo de Eriksen usa tiempo desde la eclosion: t_ecl = t + 4.5,
de modo que tp_min = 13 d desde eclosion equivale a 8.5 d de montaje.

E0 (Eriksen puro) solo tiene dos estados por larva: B y Ltot [mg C].
No hay estado de alimento: los pulsos entran con la extension (bloque 11).
"""

import numpy as np
from scipy.integrate import solve_ivp

from .parametros import ParametrosEriksen
from .nucleo import estado_inicial, tasas_larva

MONTAJE_ECLOSION_D = 4.5  # dias desde eclosion hasta el montaje
T_FIN = 14.0              # duracion del experimento [d]
XDW0_D1 = 4.9 * 0.325     # peso fresco medio dia 0 (crecimiento_canonico) -> 1.59 mg MS


def simular_e0(dias: np.ndarray, p: ParametrosEriksen,
               xdw0_mg: float = XDW0_D1) -> dict:
    """Simula el Eriksen puro para una larva y evalua en `dias` (montaje).

    Devuelve B, Ltot, instar y rCO2 [mg C d^-1] en cada dia pedido.
    Integracion LSODA, como en la implementacion verificada.
    """
    dias = np.asarray(dias, dtype=float)
    B0, L0 = estado_inicial(xdw0_mg, p)

    def rhs(t, y):
        q = tasas_larva(max(y[0], 0.0), t + MONTAJE_ECLOSION_D, p)
        return [q["dB"], q["dLtot"]]

    sol = solve_ivp(rhs, (0.0, float(dias[-1])), [B0, L0],
                    method="LSODA", t_eval=dias, rtol=1e-7, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"fallo la integracion: {sol.message}")

    q = [tasas_larva(max(B, 0.0), d + MONTAJE_ECLOSION_D, p)
         for d, B in zip(dias, sol.y[0])]
    return {
        "dia": dias, "B": sol.y[0], "Ltot": sol.y[1],
        "instar": np.array([x["instar"] for x in q]),
        "rCO2": np.array([x["rCO2"] for x in q]),
    }
