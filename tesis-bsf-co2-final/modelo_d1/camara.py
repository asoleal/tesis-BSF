"""Conversion de tasa de carbono a ppm/min en la camara estatica.

Balance molar (suplementario, sec. sup:balance):
  n_CO2/dt [mol/d] = R_C [g C/d] / 12 [g/mol]
  ppm/d = (dn/dt) / V_aire [m^3] * (R*T/P) [m^3/mol] * 1e6
  ppm/min = ppm/d / 1440

Camara del experimento: V_aire = 12.1 L, T = 27 C = 300.15 K.
"""

import numpy as np

V_AIRE_L = 12.1
T_K = 300.15
P_PA = 101325.0
R_U = 8.314462618  # J/(mol K)


def carbono_a_ppm_min(R_C_g_d, V_aire_L: float = V_AIRE_L,
                      T_K: float = T_K, P_Pa: float = P_PA):
    """R_C en g C/d -> ppm/min de CO2 en el aire de la camara."""
    mol_d = np.asarray(R_C_g_d, dtype=float) / 12.0
    return mol_d / (V_aire_L / 1000.0) * (R_U * T_K / P_Pa) * 1e6 / 1440.0
