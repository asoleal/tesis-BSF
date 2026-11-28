"""Nucleo DEB de Eriksen (2022): techo estructural e instares.

t en dias desde la eclosion; B en mg C por larva.
Correspondencia con el archivo oficial: sec. sup:correspondencia.
"""

from .parametros import ParametrosEriksen


def Bmax_t(t: float, p: ParametrosEriksen) -> float:
    """Techo de biomasa estructural [mg C].

    Eriksen: Bmax(t) = Bmax0 - rho * max(t - tp_min, 0).
    Antes de tp_min el techo es constante; despues decrece linealmente.
    El piso 1e-12 evita divisiones por cero en las razones B/Bmax.
    """
    return max(p.Bmax0 - p.rho * max(t - p.tp_min, 0.0), 1e-12)


def instar(B: float, t: float, p: ParametrosEriksen) -> int:
    """Instar 5, 6 o 7 segun Eriksen.

    Instar 5: B < Bmax0 / delta_I  (larva pequena, asimilacion plena).
    Instar 6: B < Bmax(t)          (crecimiento con frenado).
    Instar 7: B >= Bmax(t)         (prepupa: cesa la asimilacion).
    """
    if B < p.Bmax0 / p.delta_I:
        return 5
    return 7 if B >= Bmax_t(t, p) else 6


def asimilacion(B: float, t: float, p: ParametrosEriksen,
                factor_alimento: float = 1.0) -> tuple[float, float]:
    """Tasa de asimilacion del Eriksen original.

    a por instar [d^-1]:
      instar 5: a = amax
      instar 6: a = amax * max(1 - (B/Bmax(t))^alpha, 0)   (frenado)
      instar 7: a = 0                                      (prepupa)

    Devuelve (a, rA) con rA = a * B en mg C d^-1 por larva.
    factor_alimento (extension de este estudio, bloque 11):
    f_dieta * phi_D, con phi_D = D_C/(K_D + D_C). Por defecto 1.0,
    que recupera el Eriksen puro.
    """
    B = max(float(B), 0.0)
    I = instar(B, t, p)
    if I < 6:
        a = p.amax
    elif I == 6:
        a = p.amax * max(1.0 - (B / Bmax_t(t, p)) ** p.alpha, 0.0)
    else:
        a = 0.0
    a_eff = a * factor_alimento
    return a_eff, a_eff * B


def crecimiento(B: float, t: float, p: ParametrosEriksen,
                factor_alimento: float = 1.0) -> dict:
    """Crecimiento estructural y mantenimiento, instares 5 y 6 [mg C d^-1].

    Eriksen:
      G    = max(1 - (B/Bmax(t))^beta, 0)     (frenado del crecimiento)
      muB  = (a - m)/(1 + YB) * G             (tasa especifica neta)
      rB   = muB * B                          (dB/dt estructural)
      rCB  = YB * rB                          (costo respiratorio de crecer)
      rCm  = m * B                            (mantenimiento)

    Si a < m, muB < 0: la estructura decrece (lo permite Eriksen).
    La prepupa (instar 7) se trata en el bloque 6.
    """
    B = max(float(B), 0.0)
    a, _ = asimilacion(B, t, p, factor_alimento)
    G = max(1.0 - (B / Bmax_t(t, p)) ** p.beta, 0.0)
    muB = ((a - p.m) / (1.0 + p.YB)) * G
    rB = muB * B
    return {"G": G, "muB": muB, "rB": rB, "rCB": p.YB * rB, "rCm": p.m * B}


def lipidos(B: float, t: float, p: ParametrosEriksen,
            factor_alimento: float = 1.0) -> dict:
    """Compartimento lipidico, instares 5 y 6 [mg C d^-1].

    Eriksen:
      sL  = rA - (rB + rCm + rCB)   (remanente de carbono asimilado)
      rL  = sL/(1 + YL)  si sL >= 0 (deposito con costo respiratorio)
      rL  = sL           si sL < 0  (movilizacion de reservas, sin costo)
      rCL = YL * max(rL, 0)         (CO2 del deposito lipidico)

    dLtot = rL + delta_LB * rB: el lipido total tambien incluye el
    asociado a la estructura nueva (delta_LB).
    """
    _, rA = asimilacion(B, t, p, factor_alimento)
    c = crecimiento(B, t, p, factor_alimento)
    sL = rA - (c["rB"] + c["rCm"] + c["rCB"])
    rL = sL / (1.0 + p.YL) if sL >= 0.0 else sL
    return {
        "sL": sL, "rL": rL, "rCL": p.YL * max(rL, 0.0),
        "dLtot": rL + p.delta_LB * c["rB"],
    }


def prepupa(B: float, p: ParametrosEriksen) -> dict:
    """Instar 7 segun el Eriksen original [mg C d^-1].

    Sin asimilacion ni crecimiento: rB = 0, rCB = 0.
    El mantenimiento rCm = m*B se cubre movilizando lipidos:
    sL = -rCm, rL = sL, sin costo respiratorio adicional.

    NOTA (experimento propio): no hay mediciones en prepupa, solo en
    fase larvaria. Por eso no se calibra ninguna extension de prepupa
    (sin f_mant ni k_cat) y este modulo no se contrasta con datos.
    """
    rCm = p.m * max(float(B), 0.0)
    return {
        "rB": 0.0, "rCB": 0.0, "rCm": rCm,
        "sL": -rCm, "rL": -rCm, "rCL": 0.0,
        "dLtot": -rCm,  # los lipidos totales decrecen al ritmo del mantenimiento
    }


def tasas_larva(B: float, t: float, p: ParametrosEriksen,
                factor_alimento: float = 1.0) -> dict:
    """Todas las tasas de una larva [mg C d^-1], segun su instar.

    Cierre de CO2 (Eriksen):
      instares 5/6: rCO2 = rCm + rCB + rCL
      instar 7:     rCO2 = rCm   (solo mantenimiento)

    Balance de carbono que debe cumplirse siempre:
      rA = rB + rL + rCO2   (asimilado = estructura + lipidos + CO2)
    """
    I = instar(B, t, p)
    _, rA = asimilacion(B, t, p, factor_alimento)
    if I < 7:
        c = crecimiento(B, t, p, factor_alimento)
        l = lipidos(B, t, p, factor_alimento)
        tasas = {**c, **l}
    else:
        tasas = prepupa(B, p)
    tasas["instar"] = I
    tasas["rA"] = rA
    tasas["rCO2"] = tasas["rCm"] + tasas["rCB"] + tasas["rCL"]
    tasas["dB"] = tasas["rB"]
    return tasas


def estado_inicial(XDW0_mg: float, p: ParametrosEriksen) -> tuple[float, float]:
    """Estado inicial (B0, Ltot0) desde la materia seca de una larva [mg].

    Experimento D1: 50 mg frescas * 0.325 = 16.25 mg MS por larva.

      B0    = XDW0 * delta_CB * delta_O            (carbono estructural)
      Ltot0 = B0 * delta_LB * delta_CL/(delta_CB * delta_O)

    La razon delta_CL/(delta_CB*delta_O) convierte el lipido asociado
    a la estructura a las unidades de Ltot del archivo de Eriksen.
    """
    B0 = XDW0_mg * p.delta_CB * p.delta_O
    Ltot0 = B0 * p.delta_LB * (p.delta_CL / (p.delta_CB * p.delta_O))
    return B0, Ltot0
