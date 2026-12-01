"""Actuator-disc momentum relations used by each DMST streamtube.

Each streamtube carries an actuator disc (Rankine-Froude). With induction factor
``a`` (local velocity at the disc ``V = (1 - a) V_ref``) the momentum thrust
coefficient, based on the disc's own free-stream velocity ``V_ref``, is::

    C_T = 4 a (1 - a)                                   a <= 0.4

For heavily loaded discs (a > 0.4) momentum theory predicts a reversing wake and
is replaced by Buhl's (2005, NREL/TP-500-36834) form of the Glauert empirical
correction, with tip-loss factor F = 1, which is C^1-continuous at a = 0.4::

    C_T = 8/9 + (4 - 40/9) a + (50/9 - 4) a**2          a > 0.4

In the double-multiple streamtube model (Paraschivoiu 1981, NASA CP-2185;
Paraschivoiu 2002, *Wind Turbine Design*), the upwind disc sees ``V_inf`` and
leaves an equilibrium (wake) velocity ``V_e = (1 - 2 a_up) V_inf``, which is the
free stream for the downwind disc in the same streamtube.

The ideal-power helpers below reproduce the classic textbook optima:

* single disc: C_P = 4 a (1 - a)^2, max 16/27 at a = 1/3 (Betz;
  Manwell, McGowan & Rogers, *Wind Energy Explained*, Sec. 3.2);
* tandem discs (the DMST idealisation of a VAWT): max 16/25 = 0.64 at
  a_up = 1/5, a_down = 1/3 (Newman 1983, J. Wind Eng. Ind. Aerodyn. 15, 347-355).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Induction factor at which the Glauert/Buhl correction takes over.
A_TRANSITION = 0.4
#: Thrust coefficient at the transition, 4 * 0.4 * 0.6.
CT_TRANSITION = 4.0 * A_TRANSITION * (1.0 - A_TRANSITION)

# Buhl (F = 1) quadratic coefficients: C_T = c0 + c1 a + c2 a^2
_C0 = 8.0 / 9.0
_C1 = 4.0 - 40.0 / 9.0
_C2 = 50.0 / 9.0 - 4.0


def thrust_coefficient(a: ArrayLike) -> NDArray[np.float64]:
    """Momentum thrust coefficient C_T(a) with Buhl's high-induction correction."""
    a = np.asarray(a, dtype=float)
    ideal = 4.0 * a * (1.0 - a)
    buhl = _C0 + _C1 * a + _C2 * a**2
    return np.where(a <= A_TRANSITION, ideal, buhl)


def induction_from_thrust(ct: ArrayLike, a_min: float = -1.0, a_max: float = 0.95) -> NDArray[np.float64]:
    """Invert :func:`thrust_coefficient`: induction factor that carries thrust ``ct``.

    Negative ``ct`` (disc accelerating the flow) gives negative ``a``. The result is
    clipped to ``[a_min, a_max]`` so a single wild blade-element evaluation cannot
    push the fixed-point iteration into non-physical territory.
    """
    ct = np.asarray(ct, dtype=float)
    # Light loading: a = (1 - sqrt(1 - C_T)) / 2
    light = 0.5 * (1.0 - np.sqrt(np.maximum(1.0 - ct, 0.0)))
    # Heavy loading: positive root of c2 a^2 + c1 a + (c0 - C_T) = 0
    disc = np.maximum(_C1**2 - 4.0 * _C2 * (_C0 - ct), 0.0)
    heavy = (-_C1 + np.sqrt(disc)) / (2.0 * _C2)
    a = np.where(ct <= CT_TRANSITION, light, heavy)
    return np.clip(a, a_min, a_max)


def ideal_power_coefficient(a: ArrayLike) -> NDArray[np.float64]:
    """Ideal (loss-free) single-disc power coefficient C_P = 4 a (1 - a)^2."""
    a = np.asarray(a, dtype=float)
    return 4.0 * a * (1.0 - a) ** 2


def tandem_power_coefficient(a_up: ArrayLike, a_down: ArrayLike) -> NDArray[np.float64]:
    """Ideal power coefficient of two actuator discs in tandem (DMST idealisation).

    Both discs have the same frontal area A. The upwind disc sees V_inf, the downwind
    disc sees V_e = (1 - 2 a_up) V_inf, so::

        C_P = 4 a_up (1 - a_up)^2 + 4 a_down (1 - a_down)^2 (1 - 2 a_up)^3

    normalised by 1/2 rho A V_inf^3.
    """
    a_up = np.asarray(a_up, dtype=float)
    a_down = np.asarray(a_down, dtype=float)
    return ideal_power_coefficient(a_up) + ideal_power_coefficient(a_down) * (1.0 - 2.0 * a_up) ** 3
