"""Actuator-disc momentum theory, checked against textbook results."""

import numpy as np
import pytest

from vawt_dmst.momentum import (
    A_TRANSITION,
    CT_TRANSITION,
    ideal_power_coefficient,
    induction_from_thrust,
    tandem_power_coefficient,
    thrust_coefficient,
)


def test_betz_limit_textbook_example():
    """Manwell, McGowan & Rogers, *Wind Energy Explained*, Sec. 3.2: the ideal rotor
    has Cp_max = 16/27 = 0.593 at a = 1/3, with C_T = 8/9 at that point."""
    a = np.linspace(0.0, 0.5, 500_001)
    cp = ideal_power_coefficient(a)
    i = np.argmax(cp)
    assert cp[i] == pytest.approx(16 / 27, abs=1e-9)
    assert a[i] == pytest.approx(1 / 3, abs=1e-5)
    assert thrust_coefficient(1 / 3) == pytest.approx(8 / 9)


def test_newman_tandem_disc_limit_textbook_example():
    """Newman (1983), JWEIA 15:347-355, quoted in Paraschivoiu (2002): two actuator
    discs in tandem -- the idealisation underlying DMST -- reach Cp_max = 16/25 = 0.64
    with a_up = 1/5 and a_down = 1/3."""
    a_up = np.linspace(0.0, 0.5, 2001)[:, None]
    a_dn = np.linspace(0.0, 0.5, 2001)[None, :]
    cp = tandem_power_coefficient(a_up, a_dn)
    i, j = np.unravel_index(np.argmax(cp), cp.shape)
    assert cp[i, j] == pytest.approx(16 / 25, abs=1e-6)
    assert a_up[i, 0] == pytest.approx(0.2, abs=1e-3)
    assert a_dn[0, j] == pytest.approx(1 / 3, abs=1e-3)
    # and the closed-form optimum is exact
    assert tandem_power_coefficient(0.2, 1 / 3) == pytest.approx(0.64, abs=1e-12)


def test_glauert_buhl_correction_is_c1_continuous_at_transition():
    eps = 1e-7
    lo, hi = A_TRANSITION - eps, A_TRANSITION + eps
    assert thrust_coefficient(lo) == pytest.approx(thrust_coefficient(hi), abs=1e-6)
    slope_lo = (thrust_coefficient(lo) - thrust_coefficient(lo - eps)) / eps
    slope_hi = (thrust_coefficient(hi + eps) - thrust_coefficient(hi)) / eps
    assert slope_lo == pytest.approx(slope_hi, abs=1e-4)
    assert thrust_coefficient(A_TRANSITION) == pytest.approx(CT_TRANSITION)
    # Buhl's curve reaches C_T = 2 at a = 1 (F = 1)
    assert thrust_coefficient(1.0) == pytest.approx(2.0)


@pytest.mark.parametrize("a", [-0.5, -0.1, 0.0, 0.1, 0.3, 0.4, 0.5, 0.7, 0.9])
def test_induction_inverse_round_trip(a):
    assert induction_from_thrust(thrust_coefficient(a)) == pytest.approx(a, abs=1e-12)


def test_induction_is_clipped():
    assert induction_from_thrust(1e6, a_max=0.95) == pytest.approx(0.95)
    assert induction_from_thrust(-1e6, a_min=-1.0) == pytest.approx(-1.0)
