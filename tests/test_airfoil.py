"""Analytic NACA 0018 polar: thin-airfoil lift, stall cap, flat-plate post-stall."""

import numpy as np
import pytest

from vawt_dmst.airfoil import AirfoilPolar


def test_thin_airfoil_lift_textbook_value():
    """Thin-airfoil theory (Anderson, *Fundamentals of Aerodynamics*): for a symmetric
    section c_l = 2 pi alpha, i.e. c_l = 0.548 at alpha = 5 deg."""
    cl, cd = AirfoilPolar().coefficients(np.radians(5.0))
    assert cl == pytest.approx(2 * np.pi * np.radians(5.0), rel=1e-12)
    assert cl == pytest.approx(0.548, abs=5e-4)
    assert cd == pytest.approx(0.010 + 0.020 * cl**2)


def test_lift_is_capped_at_cl_max_and_stall_angle():
    polar = AirfoilPolar(cl_max=1.0)
    assert np.degrees(polar.alpha_stall) == pytest.approx(9.119, abs=1e-3)
    alphas = np.radians(np.linspace(-180, 180, 7201))
    cl, _ = polar.coefficients(alphas)
    assert np.max(np.abs(cl)) <= 1.0 + 1e-12


def test_symmetry_lift_odd_drag_even():
    alphas = np.radians(np.linspace(0.1, 179.9, 999))
    p = AirfoilPolar()
    cl_p, cd_p = p.coefficients(alphas)
    cl_m, cd_m = p.coefficients(-alphas)
    np.testing.assert_allclose(cl_m, -cl_p, atol=1e-14)
    np.testing.assert_allclose(cd_m, cd_p, atol=1e-14)


def test_polar_is_continuous_everywhere():
    """Jumps would make the fixed-point iteration chatter."""
    alphas = np.radians(np.linspace(-180, 180, 360_001))  # 0.001 deg steps
    cl, cd = AirfoilPolar().coefficients(alphas)
    assert np.max(np.abs(np.diff(cl))) < 2e-3
    assert np.max(np.abs(np.diff(cd))) < 2e-3


def test_flat_plate_limits():
    p = AirfoilPolar(cd0=0.01, cd_90=1.8)
    cl, cd = p.coefficients(np.radians([90.0, 180.0, 45.0]))
    assert cl[0] == pytest.approx(0.0, abs=1e-12)
    assert cd[0] == pytest.approx(1.81)
    assert cl[1] == pytest.approx(0.0, abs=1e-12)
    assert cd[1] == pytest.approx(0.01)
    assert cl[2] == pytest.approx(0.9)  # C_D90 sin cos at 45 deg


@pytest.mark.parametrize(
    "kwargs",
    [{"cl_max": 0.0}, {"cd0": -0.01}, {"k_drag": -1.0}, {"alpha_deep_stall_deg": 5.0}, {"alpha_deep_stall_deg": 95.0}],
)
def test_invalid_polar_rejected(kwargs):
    with pytest.raises(ValueError):
        AirfoilPolar(**kwargs)
