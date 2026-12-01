"""Double-multiple streamtube (DMST) solver for a straight-bladed (H-rotor) VAWT.

Method: Paraschivoiu, I. (1981) "Double-multiple streamtube model for Darrieus
wind turbines", NASA CP-2185, pp. 19-25; and Paraschivoiu, I. (2002) *Wind Turbine
Design: With Emphasis on Darrieus Concept*, Polytechnic International Press.
For straight blades the blade inclination is delta = 0, so every rotor height
station is identical and the problem is two-dimensional.

Coordinates and sign conventions
--------------------------------
Wind blows along +x. The blade azimuth theta is measured so that theta = 0 is the
most upwind point of the orbit and theta increases in the direction of rotation:

* upwind half:   -pi/2 < theta < pi/2   (cos theta > 0)
* downwind half:  pi/2 < theta < 3pi/2  (cos theta < 0)

The streamtube through azimuth theta has crosswind position y = R sin(theta) and
width dy = R |cos theta| dtheta. The upwind tube at theta pairs with the downwind
tube at pi - theta (same y).

Blade-element relations (Paraschivoiu 2002, DMST section, with delta = 0)
------------------------------------------------------------------------
With V the local streamwise velocity at the disc and X = omega R / V the local
tip-speed ratio::

    W^2   = V^2 [ (X - sin theta)^2 + cos^2 theta ]                       (1)
    alpha = atan2( cos theta, X - sin theta )                             (2)
    C_n   = C_L cos(alpha) + C_D sin(alpha)      (toward rotor axis)      (3)
    C_t   = C_L sin(alpha) - C_D cos(alpha)      (in rotation direction)  (4)

Momentum balance per streamtube
-------------------------------
Time-averaged streamwise force of N blades that each spend dtheta/(2 pi) of a
revolution in the tube, equated with actuator-disc thrust on the tube's frontal
area dy, gives a blade-element thrust coefficient based on the disc free stream
V_ref (V_inf upwind, V_e downwind)::

    C_T,blade = N c W^2 (C_n cos theta + C_t sin theta)
                / (2 pi R |cos theta| V_ref^2)                            (5)

and C_T,blade = C_T,momentum(a) (see :mod:`vawt_dmst.momentum`). Without the
Glauert correction this is Paraschivoiu's u = pi / (f + pi), u = 1 - a.
Equation (5) is solved for ``a`` in every tube by under-relaxed fixed-point
iteration::

    a_{k+1} = a_k + r [ a*(C_T,blade(a_k)) - a_k ]

Fixed-point iteration only converges where the map is contractive. Downwind tubes
behind a heavily loaded upwind tube (V_e -> 0) violate that, so tubes still
unconverged after ``max_iter`` are re-solved by bracketed bisection on the same
equation; :attr:`HalfSolution.bisected` records which tubes needed it.

Downwind tubes are solved after the upwind ones with V_ref = V_e = (1 - 2 a_up) V_inf.

Rotor performance
-----------------
Blade torque is Q_b = 1/2 rho W^2 c H R C_t. Averaging over a revolution::

    Q  = (N / 2 pi) * sum_i  Q_b(theta_i) dtheta
    P  = Q omega
    Cp = P / (1/2 rho A V_inf^3),   A = 2 R H                              (6)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .airfoil import AirfoilPolar
from .momentum import induction_from_thrust

#: Lower clip on induction factor (a < 0 means the disc accelerates the flow).
A_MIN = -1.0


@dataclass(frozen=True)
class Rotor:
    """Straight-bladed (H-type) Darrieus rotor geometry.

    Attributes:
        radius: Rotor radius R to the blade chord line [m].
        height: Blade span H [m].
        blades: Number of blades N [-].
        chord: Blade chord c [m].
        airfoil: Section polar used for every blade element.
    """

    radius: float
    height: float
    blades: int
    chord: float
    airfoil: AirfoilPolar = field(default_factory=AirfoilPolar)

    def __post_init__(self) -> None:
        for name in ("radius", "height", "chord"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f"Rotor.{name} must be a positive finite number, got {value!r}")
        if isinstance(self.blades, bool) or not isinstance(self.blades, (int, np.integer)) or self.blades < 1:
            raise ValueError(f"Rotor.blades must be a positive integer, got {self.blades!r}")
        if self.solidity >= 2.0:
            raise ValueError(f"solidity N c / R = {self.solidity:.3f} is unphysically large (>= 2)")

    @classmethod
    def from_solidity(
        cls, radius: float, height: float, blades: int, solidity: float, airfoil: AirfoilPolar | None = None
    ) -> "Rotor":
        """Build a rotor whose chord gives the requested solidity sigma = N c / R."""
        if not solidity > 0:
            raise ValueError(f"solidity must be > 0, got {solidity!r}")
        return cls(radius, height, blades, solidity * radius / blades, airfoil or AirfoilPolar())

    @property
    def solidity(self) -> float:
        """Rotor solidity sigma = N c / R (Paraschivoiu's convention) [-]."""
        return self.blades * self.chord / self.radius

    @property
    def swept_area(self) -> float:
        """Frontal (swept) area A = 2 R H [m^2]."""
        return 2.0 * self.radius * self.height


@dataclass(frozen=True)
class Flow:
    """Free-stream conditions.

    Attributes:
        wind_speed: Free-stream velocity V_inf [m/s].
        density: Air density rho [kg/m^3].
        kinematic_viscosity: nu [m^2/s], used only to report chord Reynolds number.
    """

    wind_speed: float
    density: float = 1.225
    kinematic_viscosity: float = 1.5e-5

    def __post_init__(self) -> None:
        for name in ("wind_speed", "density", "kinematic_viscosity"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f"Flow.{name} must be a positive finite number, got {value!r}")


@dataclass(frozen=True)
class SolverSettings:
    """Numerical settings for the DMST solve.

    Attributes:
        n_tubes: Streamtubes per half-rotor (azimuth resolution pi / n_tubes).
        relaxation: Under-relaxation factor r in (0, 1] for the fixed-point update.
        tol: Convergence tolerance on |a* - a| in every tube.
        max_iter: Iteration cap per half-rotor.
        a_max: Upper clip on induction factor (keeps u = 1 - a > 0).
        wake_floor: Lower bound on V_e / V_inf, used when the upwind disc is so heavily
            loaded that (1 - 2 a_up) <= 0 (momentum theory has no answer there).
    """

    n_tubes: int = 36
    relaxation: float = 0.3
    tol: float = 1e-7
    max_iter: int = 500
    a_max: float = 0.95
    wake_floor: float = 1e-3

    def __post_init__(self) -> None:
        if self.n_tubes < 4:
            raise ValueError("n_tubes must be >= 4")
        if not 0.0 < self.relaxation <= 1.0:
            raise ValueError("relaxation must be in (0, 1]")
        if not self.tol > 0 or self.max_iter < 1:
            raise ValueError("tol must be > 0 and max_iter >= 1")
        if not 0.0 < self.a_max < 1.0:
            raise ValueError("a_max must be in (0, 1)")
        if not 0.0 < self.wake_floor < 1.0:
            raise ValueError("wake_floor must be in (0, 1)")


@dataclass(frozen=True)
class HalfSolution:
    """Converged state of one half (upwind or downwind) of the rotor, per streamtube."""

    theta: NDArray[np.float64]  #: blade azimuth [rad]
    v_ref: NDArray[np.float64]  #: disc free-stream velocity (V_inf or V_e) [m/s]
    induction: NDArray[np.float64]  #: induction factor a [-]
    velocity: NDArray[np.float64]  #: local disc velocity V = (1 - a) V_ref [m/s]
    relative_velocity: NDArray[np.float64]  #: W [m/s]
    alpha: NDArray[np.float64]  #: angle of attack [rad]
    cl: NDArray[np.float64]
    cd: NDArray[np.float64]
    cn: NDArray[np.float64]
    ct: NDArray[np.float64]
    thrust_coefficient: NDArray[np.float64]  #: C_T,blade based on v_ref, Eq. (5)
    residual: NDArray[np.float64]  #: |a*(a) - a| at exit
    bisected: NDArray[np.bool_]  #: tubes solved by the bisection fallback instead of fixed-point
    iterations: int  #: fixed-point iterations used
    converged: bool  #: every tube solved (by fixed-point or bracketed bisection)


@dataclass(frozen=True)
class OperatingPoint:
    """Rotor performance at one tip-speed ratio.

    ``cp`` is the shaft power coefficient from blade torque, Eq. (6).
    ``cp_extracted`` is the power removed from the flow by the actuator discs,
    sum(T_tube * V_disc); the difference ``cp_extracted - cp`` is profile-drag loss.
    """

    tsr: float
    cp: float
    cq: float
    cp_extracted: float
    thrust_coefficient: float
    power: float  #: shaft power [W]
    torque: float  #: mean rotor torque [N m]
    rpm: float
    chord_reynolds: float  #: rho omega R c / mu based on blade speed only [-]
    upwind: HalfSolution
    downwind: HalfSolution

    @property
    def converged(self) -> bool:
        return self.upwind.converged and self.downwind.converged

    @property
    def iterations(self) -> int:
        return max(self.upwind.iterations, self.downwind.iterations)


def _blade_element(
    theta: NDArray[np.float64],
    v: NDArray[np.float64],
    omega_r: float,
    v_ref: NDArray[np.float64],
    rotor: Rotor,
) -> dict[str, NDArray[np.float64]]:
    """Evaluate Eqs. (1)-(5) for blade elements at azimuth ``theta`` and disc velocity ``v``."""
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    chordwise = omega_r - v * sin_t  # flow from leading toward trailing edge
    normal = v * cos_t  # flow toward the rotor axis
    w2 = chordwise**2 + normal**2  # Eq. (1)
    alpha = np.arctan2(normal, chordwise)  # Eq. (2)
    cl, cd = rotor.airfoil.coefficients(alpha)
    cn = cl * np.cos(alpha) + cd * np.sin(alpha)  # Eq. (3)
    ct = cl * np.sin(alpha) - cd * np.cos(alpha)  # Eq. (4)
    thrust = (
        rotor.blades * rotor.chord * w2 * (cn * cos_t + ct * sin_t)
        / (2.0 * np.pi * rotor.radius * np.abs(cos_t) * v_ref**2)
    )  # Eq. (5)
    return {"w2": w2, "alpha": alpha, "cl": cl, "cd": cd, "cn": cn, "ct": ct, "thrust": thrust}


def _induction_map(
    a: NDArray[np.float64],
    theta: NDArray[np.float64],
    v_ref: NDArray[np.float64],
    omega_r: float,
    rotor: Rotor,
    settings: SolverSettings,
) -> NDArray[np.float64]:
    """The fixed-point map a -> a*(a): blade-element thrust, Eq. (5), inverted through momentum."""
    be = _blade_element(theta, (1.0 - a) * v_ref, omega_r, v_ref, rotor)
    return induction_from_thrust(be["thrust"], a_min=A_MIN, a_max=settings.a_max)


def _bisection_fallback(
    theta: NDArray[np.float64],
    v_ref: NDArray[np.float64],
    omega_r: float,
    rotor: Rotor,
    settings: SolverSettings,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Solve g(a) = a*(a) - a = 0 by bracketing + bisection for tubes where fixed-point failed.

    Fixed-point iteration converges only where -2/r < dg/da < 0. Behind a heavily
    loaded upwind tube the downwind free stream V_e is tiny, Eq. (5) becomes very
    steep in ``a`` and the iteration oscillates although a root exists. Here the
    lightest-loaded root (smallest ``a``) is bracketed on a grid and bisected.

    Returns the induction factors and a mask of tubes for which a bracket was found.
    """
    grid = np.linspace(A_MIN, settings.a_max, 401)
    g = _induction_map(grid[None, :], theta[:, None], v_ref[:, None], omega_r, rotor, settings) - grid[None, :]
    sign_change = np.signbit(g[:, :-1]) != np.signbit(g[:, 1:])
    found = sign_change.any(axis=1)
    first = np.argmax(sign_change, axis=1)
    lo = grid[first]
    hi = grid[first + 1]
    g_lo = g[np.arange(len(theta)), first]
    for _ in range(60):  # interval shrinks by 2^-60 * 0.005: machine precision
        mid = 0.5 * (lo + hi)
        g_mid = _induction_map(mid, theta, v_ref, omega_r, rotor, settings) - mid
        same = np.signbit(g_mid) == np.signbit(g_lo)
        lo = np.where(same, mid, lo)
        g_lo = np.where(same, g_mid, g_lo)
        hi = np.where(same, hi, mid)
    return np.where(found, 0.5 * (lo + hi), np.nan), found


def _solve_half(
    theta: NDArray[np.float64], v_ref: NDArray[np.float64], omega_r: float, rotor: Rotor, settings: SolverSettings
) -> HalfSolution:
    """Fixed-point iteration of Eq. (5) for all streamtubes of one half simultaneously.

    Tubes that have not converged after ``settings.max_iter`` iterations are
    re-solved with :func:`_bisection_fallback`.
    """
    a = np.zeros_like(theta)
    residual = np.full_like(theta, np.inf)
    iterations = 0
    for iterations in range(1, settings.max_iter + 1):
        a_star = _induction_map(a, theta, v_ref, omega_r, rotor, settings)
        residual = np.abs(a_star - a)
        if residual.max() < settings.tol:
            break
        a = a + settings.relaxation * (a_star - a)

    bisected = residual >= settings.tol
    converged = True
    if bisected.any():
        a_fb, found = _bisection_fallback(theta[bisected], v_ref[bisected], omega_r, rotor, settings)
        idx = np.flatnonzero(bisected)
        a[idx[found]] = a_fb[found]
        bisected[idx[~found]] = False
        converged = bool(found.all())
        # Residual of the final state. For a bisected tube it can exceed `tol` when g(a)
        # is near-vertical at the root; the root is still bracketed to machine precision.
        residual = np.abs(_induction_map(a, theta, v_ref, omega_r, rotor, settings) - a)

    v = (1.0 - a) * v_ref
    be = _blade_element(theta, v, omega_r, v_ref, rotor)
    return HalfSolution(
        theta=theta,
        v_ref=v_ref,
        induction=a,
        velocity=v,
        relative_velocity=np.sqrt(be["w2"]),
        alpha=be["alpha"],
        cl=be["cl"],
        cd=be["cd"],
        cn=be["cn"],
        ct=be["ct"],
        thrust_coefficient=be["thrust"],
        residual=residual,
        bisected=bisected,
        iterations=iterations,
        converged=converged,
    )


def solve(rotor: Rotor, flow: Flow, tsr: float, settings: SolverSettings | None = None) -> OperatingPoint:
    """Solve the DMST equations at tip-speed ratio ``tsr = omega R / V_inf``.

    Emits a :class:`RuntimeWarning` if any streamtube fails to converge; the
    returned :class:`OperatingPoint` then has ``converged == False``.
    """
    settings = settings or SolverSettings()
    if not (math.isfinite(tsr) and tsr > 0):
        raise ValueError(f"tip-speed ratio must be positive and finite, got {tsr!r}")

    v_inf = flow.wind_speed
    omega_r = tsr * v_inf
    omega = omega_r / rotor.radius
    n = settings.n_tubes
    dtheta = np.pi / n

    # Upwind: midpoint rule on (-pi/2, pi/2). Midpoints avoid cos(theta) = 0 exactly.
    theta_up = -0.5 * np.pi + (np.arange(n) + 0.5) * dtheta
    up = _solve_half(theta_up, np.full(n, v_inf), omega_r, rotor, settings)

    # Downwind: same streamtubes (same y = R sin theta) on the far side of the orbit.
    theta_dn = np.pi - theta_up
    v_e = v_inf * np.maximum(1.0 - 2.0 * up.induction, settings.wake_floor)
    dn = _solve_half(theta_dn, v_e, omega_r, rotor, settings)

    q_area = 0.5 * flow.density * rotor.swept_area
    blade_torque_per_rad = 0.0
    for half in (up, dn):
        # Q_b = 1/2 rho W^2 c H R C_t
        blade_torque_per_rad += np.sum(
            0.5 * flow.density * half.relative_velocity**2 * rotor.chord * rotor.height * rotor.radius * half.ct
        )
    torque = rotor.blades / (2.0 * np.pi) * blade_torque_per_rad * dtheta  # Eq. (6)
    power = torque * omega
    cp = power / (q_area * v_inf**3)
    cq = torque / (q_area * v_inf**2 * rotor.radius)

    # Tube frontal-area fraction dy / (2R) = |cos theta| dtheta / 2, identical for paired tubes.
    area_frac = 0.5 * np.abs(np.cos(theta_up)) * dtheta
    thrust_up = up.thrust_coefficient * (up.v_ref / v_inf) ** 2  # based on V_inf
    thrust_dn = dn.thrust_coefficient * (dn.v_ref / v_inf) ** 2
    ct_rotor = float(np.sum(area_frac * (thrust_up + thrust_dn)))
    cp_extracted = float(
        np.sum(area_frac * (thrust_up * up.velocity / v_inf + thrust_dn * dn.velocity / v_inf))
    )

    point = OperatingPoint(
        tsr=float(tsr),
        cp=float(cp),
        cq=float(cq),
        cp_extracted=cp_extracted,
        thrust_coefficient=ct_rotor,
        power=float(power),
        torque=float(torque),
        rpm=float(omega * 60.0 / (2.0 * np.pi)),
        chord_reynolds=float(omega_r * rotor.chord / flow.kinematic_viscosity),
        upwind=up,
        downwind=dn,
    )
    if not point.converged:
        warnings.warn(
            f"DMST did not converge at TSR={tsr:g}: no momentum solution could be bracketed in "
            f"{sum(int(((h.residual >= settings.tol) & ~h.bisected).sum()) for h in (up, dn))} streamtube(s); "
            "results at this point are unreliable",
            RuntimeWarning,
            stacklevel=2,
        )
    return point


def sweep(
    rotor: Rotor, flow: Flow, tsrs: ArrayLike, settings: SolverSettings | None = None
) -> list[OperatingPoint]:
    """Solve the DMST model at each tip-speed ratio in ``tsrs``."""
    return [solve(rotor, flow, float(t), settings) for t in np.atleast_1d(np.asarray(tsrs, dtype=float))]


def peak(points: list[OperatingPoint]) -> OperatingPoint:
    """Return the operating point with the highest power coefficient."""
    if not points:
        raise ValueError("no operating points")
    return max(points, key=lambda p: p.cp)
