"""Parametros del nucleo DEB de Eriksen (2022), para la variante D1.

Fuentes: Tabla 1 de Eriksen (2022) y su archivo oficial S1 Data,
segun la correspondencia documentada en el Material Suplementario
(sec. sup:params y sup:correspondencia).

Convencion de tiempo: t se mide desde la eclosion (como en Eriksen).
El montaje experimental ocurre a los 4.5 d; por eso t_p_min = 13 d
desde la eclosion equivale a 8.5 d desde el montaje.

Unidades internas del nucleo: mg C por larva y dias.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ParametrosEriksen:
    # --- Heredados sin reajuste (Tabla 1 y archivo oficial) ---
    YB: float = 0.44        # costo respiratorio de sintesis estructural [-]
    YL: float = 0.42        # costo respiratorio de deposito lipidico [-]
    m: float = 0.08         # mantenimiento especifico [d^-1]
    alpha: float = 1.0      # exponente de frenado de la asimilacion [-]
    beta: float = 1.0       # exponente de frenado del crecimiento [-]
    tp_min: float = 13.0    # tiempo minimo de desarrollo [d desde eclosion]
    delta_I: float = 5.0    # incremento de biomasa entre estadios [-]
    Bmax0: float = 90.0 * 0.49 * 0.9  # 90 mg MS -> 39.69 mg C
    delta_LB: float = 0.1   # lipido asociado a biomasa estructural [-]
    delta_CB: float = 0.49  # fraccion de carbono de la estructura [-]
    delta_CL: float = 0.79  # fraccion de carbono del lipido [-]
    delta_O: float = 0.9    # fraccion organica de la materia seca [-]

    # Continuidad del proceso: el frenado logistico aplica tambien en el
    # instar 5, haciendo continua la transicion 5->6. Se aplica a TODO el
    # nucleo (E0 y C) y se declara como modificacion del modelo de referencia.
    # Con False se recupera el Eriksen original por tramos.
    freno_continuo: bool = True

    # --- De referencia en Eriksen; se recalibran en la etapa 2 ---
    amax: float = 1.0       # asimilacion maxima especifica [d^-1]
    rho: float = 1.0        # decrecimiento del techo Bmax [mg C d^-1]

    # Sin extension de prepupa: el experimento no tiene datos de esa fase.
