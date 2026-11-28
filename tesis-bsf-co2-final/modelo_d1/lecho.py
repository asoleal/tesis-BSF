"""Lecho microbiano: EXTENSION de este estudio (no esta en Eriksen).

Unidades: g C por camara y g C d^-1 (el nucleo larvario usa mg C;
la conversion se hace en el acople, bloque 11).

Cinetica Monod sobre el carbono disponible D_C, con biomasa
microbiana X creciente y respiracion endogena. Calibrado contra
los controles sin larvas (etapa 1).

Sin factores de temperatura ni humedad: ambas fueron medidas y
constantes durante el experimento (27 C), de modo que k_ref es la
cinetica efectiva a las condiciones del montaje.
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

    def __post_init__(self):
        if self.Y_X + self.Y_Cmic > 1.0 + 1e-12:
            raise ValueError("Y_X + Y_Cmic no puede ser mayor que 1")


def tasas_lecho(D_C: float, X: float, T_C: float,
                p: ParametrosLecho) -> dict:
    """Tasas del lecho sin larvas [g C d^-1].

      k_eff  = k_ref (condiciones constantes del experimento)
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
    k_eff = p.k_ref  # T_C se conserva en la firma por compatibilidad
    rdeg = k_eff * X * D_C / (p.K_SM + D_C) if D_C > 0.0 else 0.0
    r_endog = p.k_d * X
    return {
        "k_eff": k_eff, "rdeg": rdeg, "r_endog": r_endog,
        "rCmic": p.Y_Cmic * rdeg + r_endog,
        "dD_C": -rdeg, "dX": p.Y_X * rdeg - r_endog,
        "residuo": (1.0 - p.Y_X - p.Y_Cmic) * rdeg,
    }
