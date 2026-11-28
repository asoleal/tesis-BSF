"""Lecho microbiano: EXTENSION de este estudio (no esta en Eriksen).

Unidades: g C por camara y g C d^-1 (el nucleo larvario usa mg C;
la conversion se hace en el acople, bloque 11).

Cinetica Monod sobre el carbono disponible D_C, con biomasa
microbiana X creciente y respiracion endogena. Calibrado contra
los controles sin larvas (etapa 1).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParametrosLecho:
    # Calibrados en etapa 1 (controles sin larvas), por dieta
    k_ref: float = 1.0      # degradacion de referencia [g C d^-1 por g X a T_ref]
    delta_CS: float = 0.665 # fraccion de C disponible del alimento D1 [-]
    # Fijos por identificabilidad o literatura (suplementario, tab:s5-fijos)
    K_SM: float = 50.0      # semisaturacion Monod [g C]
    Y_X: float = 0.4        # rendimiento de biomasa microbiana [-]
    Y_Cmic: float = 0.4     # rendimiento de CO2 microbiano [-]
    k_d: float = 0.05       # respiracion endogena [d^-1]
    Q10: float = 2.0        # sensibilidad termica [-]
    T_ref_C: float = 25.0   # temperatura de referencia [C]
    theta: float = 0.7      # humedad del lecho [-]
    K_theta: float = 0.15   # semisaturacion de humedad [-]

    def __post_init__(self):
        if self.Y_X + self.Y_Cmic > 1.0 + 1e-12:
            raise ValueError("Y_X + Y_Cmic no puede ser mayor que 1")


def tasas_lecho(D_C: float, X: float, T_C: float,
                p: ParametrosLecho) -> dict:
    """Tasas del lecho sin larvas [g C d^-1].

      k_eff  = k_ref * Q10^((T - T_ref)/10) * theta/(K_theta + theta)
      rdeg   = k_eff * X * D_C/(K_SM + D_C)        (Monod)
      r_endog = k_d * X                             (mantenimiento microbiano)
      rCmic  = Y_Cmic * rdeg + r_endog              (CO2 del lecho)
      dD_C   = -rdeg
      dX     = Y_X * rdeg - r_endog
      residuo = (1 - Y_X - Y_Cmic) * rdeg           (carbono no degradable)

    Balance: rdeg = dX + rCmic + residuo (la respiracion endogena
    solo transfiere carbono de X al CO2, no crea ni destruye).
    """
    D_C = max(float(D_C), 0.0)
    X = max(float(X), 0.0)
    factor_T = p.Q10 ** ((T_C - p.T_ref_C) / 10.0)
    factor_theta = p.theta / (p.K_theta + p.theta)
    k_eff = p.k_ref * factor_T * factor_theta
    rdeg = k_eff * X * D_C / (p.K_SM + D_C) if D_C > 0.0 else 0.0
    r_endog = p.k_d * X
    return {
        "k_eff": k_eff, "rdeg": rdeg, "r_endog": r_endog,
        "rCmic": p.Y_Cmic * rdeg + r_endog,
        "dD_C": -rdeg, "dX": p.Y_X * rdeg - r_endog,
        "residuo": (1.0 - p.Y_X - p.Y_Cmic) * rdeg,
    }
