"""Section aerodynamics: thin-airfoil lift, stall cap, and a NACA 0018 drag polar.

The DMST method only needs the section lift and drag coefficients as functions of
the local angle of attack. Following the "simple polar" option used by
Paraschivoiu (2002, *Wind Turbine Design: With Emphasis on Darrieus Concept*) when
tabulated data are unavailable, the polar is built from three pieces:

1. **Attached flow**, ``|alpha| <= alpha_s`` -- thin-airfoil theory
   (Anderson, *Fundamentals of Aerodynamics*, thin symmetric airfoil result)::

       C_L = a0 * alpha            (a0 = 2*pi per radian)
       C_D = C_D0 + k * C_L**2     (parabolic drag polar)

   where ``alpha_s = C_Lmax / a0`` is the angle at which the lift reaches its cap.

2. **Stall transition**, ``alpha_s < |alpha| < alpha_d`` -- the lift is capped at
   ``C_Lmax`` and linearly blended toward the flat-plate value, so the curve is
   continuous (important for the fixed-point iteration to converge).

3. **Deep stall / reversed flow**, ``|alpha| >= alpha_d`` -- flat-plate normal-force
   model (Hoerner; Sheldahl & Klimas, SAND80-2114, 1981)::

       C_L = C_D90 * sin(alpha) * cos(alpha)
       C_D = C_D0 + C_D90 * sin(alpha)**2

The default constants are a *coarse* fit to the symmetric NACA 0018 at chord
Reynolds numbers of a few 1e5 (Sheldahl & Klimas 1981): C_Lmax ~ 1.0, minimum
drag ~ 0.010, C_D90 ~ 1.8. They are not a substitute for measured data at the
team's real Reynolds number -- see README "Limitations".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class AirfoilPolar:
    """Analytic lift/drag polar for a symmetric section (default: NACA 0018 approx.).

    Attributes:
        lift_slope: Attached-flow lift-curve slope a0 [1/rad]. Thin-airfoil theory: 2*pi.
        cl_max: Lift cap C_Lmax [-]; sets the stall angle alpha_s = cl_max / lift_slope.
        cd0: Zero-lift profile drag coefficient C_D0 [-].
        k_drag: Parabolic-polar drag factor k in C_D = C_D0 + k*C_L^2 [-].
        cd_90: Flat-plate drag coefficient at 90 deg, C_D90 [-].
        alpha_deep_stall_deg: Angle alpha_d [deg] beyond which the pure flat-plate
            model applies.
        name: Label for reports.
    """

    lift_slope: float = 2.0 * np.pi
    cl_max: float = 1.0
    cd0: float = 0.010
    k_drag: float = 0.020
    cd_90: float = 1.8
    alpha_deep_stall_deg: float = 30.0
    name: str = "NACA 0018 (analytic approx.)"

    def __post_init__(self) -> None:
        for field in ("lift_slope", "cl_max", "cd0", "cd_90"):
            if not getattr(self, field) > 0.0:
                raise ValueError(f"AirfoilPolar.{field} must be > 0, got {getattr(self, field)!r}")
        if self.k_drag < 0.0:
            raise ValueError(f"AirfoilPolar.k_drag must be >= 0, got {self.k_drag!r}")
        alpha_s_deg = np.degrees(self.alpha_stall)
        if not alpha_s_deg < self.alpha_deep_stall_deg < 90.0:
            raise ValueError(
                "need alpha_stall < alpha_deep_stall_deg < 90 deg; "
                f"got alpha_stall={alpha_s_deg:.2f} deg, alpha_deep_stall_deg={self.alpha_deep_stall_deg}"
            )

    @property
    def alpha_stall(self) -> float:
        """Stall angle alpha_s = C_Lmax / a0 [rad]."""
        return self.cl_max / self.lift_slope

    def coefficients(self, alpha: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(C_L, C_D)`` at angle(s) of attack ``alpha`` [rad], any value in (-pi, pi].

        Lift is odd in alpha, drag is even, and both are continuous everywhere.
        """
        a = np.asarray(alpha, dtype=float)
        abs_a = np.abs(a)
        sign = np.sign(a)
        a_s = self.alpha_stall
        a_d = np.radians(self.alpha_deep_stall_deg)

        # Region 1: thin-airfoil lift + parabolic drag polar.
        cl_att = self.lift_slope * a
        cd_att = self.cd0 + self.k_drag * cl_att**2

        # Region 3: flat plate (valid for any alpha, including reversed flow |alpha| > 90 deg).
        sin_a, cos_a = np.sin(a), np.cos(a)
        cl_fp = self.cd_90 * sin_a * cos_a
        cd_fp = self.cd0 + self.cd_90 * sin_a**2

        # Region 2: weight w goes 1 -> 0 as |alpha| goes alpha_s -> alpha_d.
        w = np.clip((a_d - abs_a) / (a_d - a_s), 0.0, 1.0)
        cl_post = w * sign * self.cl_max + (1.0 - w) * cl_fp
        cd_post = w * (self.cd0 + self.k_drag * self.cl_max**2) + (1.0 - w) * cd_fp

        attached = abs_a <= a_s
        cl = np.where(attached, cl_att, cl_post)
        cd = np.where(attached, cd_att, cd_post)
        return cl, cd
