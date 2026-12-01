"""DMST solver: textbook kinematics, conservation identities, published trends."""

import warnings

import numpy as np
import pytest

from vawt_dmst import AirfoilPolar, Flow, Rotor, SolverSettings, peak, solve, sweep
from vawt_dmst.dmst import _blade_element
from vawt_dmst.momentum import A_TRANSITION, thrust_coefficient

FLOW = Flow(wind_speed=6.0)
BASE = Rotor(radius=0.5, height=1.0, blades=3, chord=0.075)

# Near-ideal section: no drag, linear lift up to ~80 deg (stall never reached at
# moderate TSR and solidity). Used for conservation checks.
INVISCID = AirfoilPolar(cl_max=2 * np.pi * np.radians(80.0), cd0=1e-12, k_drag=0.0, alpha_deep_stall_deg=85.0)


def test_relative_velocity_and_angle_of_attack_textbook_kinematics():
    """Paraschivoiu (2002), straight blade (delta = 0):
    W/V = sqrt((X - sin t)^2 + cos^2 t), alpha = asin(cos t / (W/V))."""
    theta = np.radians(np.array([-80.0, -30.0, 0.0, 30.0, 80.0]))
    v, x = 5.0, 3.0
    be = _blade_element(theta, np.full(5, v), x * v, np.full(5, 6.0), BASE)
    w_over_v = np.sqrt((x - np.sin(theta)) ** 2 + np.cos(theta) ** 2)
    np.testing.assert_allclose(np.sqrt(be["w2"]) / v, w_over_v, rtol=1e-14)
    np.testing.assert_allclose(be["alpha"], np.arcsin(np.cos(theta) / w_over_v), rtol=1e-12)
    # At the upwind-most point alpha = atan(1 / X)
    assert be["alpha"][2] == pytest.approx(np.arctan(1 / x))


def test_converged_state_satisfies_paraschivoiu_streamtube_equation():
    """Without the Glauert correction, Paraschivoiu's DMST gives u = pi / (f + pi) per tube,
    f = (N c / 8 R) (W/V)^2 (C_n cos t + C_t sin t) / |cos t| in this code's sign convention."""
    p = solve(Rotor.from_solidity(0.5, 1.0, 3, 0.15), FLOW, 4.0)
    for half in (p.upwind, p.downwind):
        light = half.induction < A_TRANSITION
        assert light.all()
        u = 1.0 - half.induction
        w_over_v = half.relative_velocity / half.velocity
        t = half.theta
        f = (3 * 0.025 / (8 * 0.5)) * w_over_v**2 * (half.cn * np.cos(t) + half.ct * np.sin(t)) / np.abs(np.cos(t))
        np.testing.assert_allclose(u, np.pi / (f + np.pi), atol=1e-6)


@pytest.mark.parametrize("tsr", [2.0, 3.0, 4.0, 5.0])
def test_blade_thrust_matches_momentum_thrust_everywhere(tsr):
    p = solve(BASE, FLOW, tsr)
    assert p.converged
    for half in (p.upwind, p.downwind):
        unclipped = (half.induction > -0.999) & (half.induction < 0.949)
        np.testing.assert_allclose(
            half.thrust_coefficient[unclipped], thrust_coefficient(half.induction[unclipped]), atol=2e-5
        )


def test_energy_conservation_without_drag():
    """With C_D = 0 the blade force is perpendicular to W, so shaft power must equal the
    power removed from the flow by the actuator discs (sum of T * V)."""
    rotor = Rotor.from_solidity(0.5, 1.0, 3, 0.2, INVISCID)
    for tsr in (3.0, 4.0, 5.0):
        p = solve(rotor, FLOW, tsr)
        assert p.converged
        assert p.cp == pytest.approx(p.cp_extracted, rel=1e-6)


def test_profile_drag_only_removes_power():
    p = solve(BASE, FLOW, 3.0)
    assert p.cp < p.cp_extracted


def test_inviscid_cp_respects_newman_tandem_limit():
    """No DMST solution may exceed the tandem actuator-disc optimum 16/25."""
    for sigma in (0.1, 0.3, 0.6):
        rotor = Rotor.from_solidity(0.5, 1.0, 3, sigma, INVISCID)
        best = peak(sweep(rotor, FLOW, np.arange(2.0, 8.01, 0.5)))
        assert 0.0 < best.cp < 0.64


def test_cp_depends_on_solidity_only():
    """With a Reynolds-independent polar, Eq. (5) and (6) contain N and c only as N c:
    4 blades x 75 mm and 3 blades x 100 mm give identical Cp."""
    a = solve(Rotor(0.5, 1.0, 4, 0.075), FLOW, 3.0)
    b = solve(Rotor(0.5, 1.0, 3, 0.100), FLOW, 3.0)
    assert a.cp == pytest.approx(b.cp, rel=1e-12)


def test_optimum_tsr_falls_as_solidity_rises():
    """Published DMST/experimental trend (Paraschivoiu 2002; Templin 1974):
    higher-solidity rotors peak at lower tip-speed ratio."""
    tsrs = np.arange(1.5, 8.01, 0.1)
    opt = [peak(sweep(Rotor.from_solidity(0.5, 1.0, 3, s), FLOW, tsrs)).tsr for s in (0.15, 0.3, 0.6)]
    assert opt[0] > opt[1] > opt[2]


def test_peak_cp_is_physically_plausible():
    best = peak(sweep(BASE, FLOW, np.arange(1.0, 6.01, 0.25)))
    assert 0.30 < best.cp < 0.55
    assert 2.0 <= best.tsr <= 4.5


def test_streamtube_resolution_convergence():
    coarse = solve(BASE, FLOW, 3.0, SolverSettings(n_tubes=36)).cp
    fine = solve(BASE, FLOW, 3.0, SolverSettings(n_tubes=180)).cp
    assert coarse == pytest.approx(fine, rel=5e-3)


def test_vanishing_solidity_gives_vanishing_induction():
    p = solve(Rotor.from_solidity(0.5, 1.0, 3, 1e-4), FLOW, 4.0)
    assert np.max(np.abs(p.upwind.induction)) < 1e-3
    assert np.max(np.abs(p.downwind.induction)) < 1e-3


def test_downwind_tube_sees_upwind_wake():
    p = solve(BASE, FLOW, 3.0)
    expected = FLOW.wind_speed * np.maximum(1 - 2 * p.upwind.induction, SolverSettings().wake_floor)
    np.testing.assert_allclose(p.downwind.v_ref, expected)
    np.testing.assert_allclose(np.sin(p.downwind.theta), np.sin(p.upwind.theta), atol=1e-14)


def test_power_bookkeeping():
    p = solve(BASE, FLOW, 3.0)
    q = 0.5 * FLOW.density * BASE.swept_area
    assert p.power == pytest.approx(p.cp * q * FLOW.wind_speed**3)
    assert p.power == pytest.approx(p.torque * 3.0 * FLOW.wind_speed / BASE.radius)
    assert p.cq == pytest.approx(p.cp / p.tsr)
    assert p.rpm == pytest.approx(3.0 * 6.0 / 0.5 * 60 / (2 * np.pi))


def test_high_loading_points_converge_via_fallback():
    """Behind heavily loaded upwind tubes fixed-point oscillates; bisection must finish the job."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p = solve(Rotor.from_solidity(0.5, 1.0, 3, 1.0), FLOW, 5.0)
    assert p.converged
    assert p.downwind.bisected.any()


def test_low_tsr_is_poor_and_runaway_tsr_is_negative():
    pts = sweep(Rotor.from_solidity(0.5, 1.0, 3, 0.5), FLOW, [1.0, 8.0])
    assert 0.0 < pts[0].cp < 0.05
    assert pts[1].cp < 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"radius": 0.0, "height": 1.0, "blades": 3, "chord": 0.1},
        {"radius": 0.5, "height": -1.0, "blades": 3, "chord": 0.1},
        {"radius": 0.5, "height": 1.0, "blades": 0, "chord": 0.1},
        {"radius": 0.5, "height": 1.0, "blades": 2.5, "chord": 0.1},
        {"radius": 0.5, "height": 1.0, "blades": 3, "chord": float("nan")},
        {"radius": 0.5, "height": 1.0, "blades": 3, "chord": 0.4},  # sigma = 2.4
    ],
)
def test_invalid_rotor_rejected(kwargs):
    with pytest.raises(ValueError):
        Rotor(**kwargs)


def test_invalid_tsr_and_flow_rejected():
    with pytest.raises(ValueError):
        solve(BASE, FLOW, 0.0)
    with pytest.raises(ValueError):
        Flow(wind_speed=-3.0)
