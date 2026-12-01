"""
Tests for the Newtonian oscillation solver in temperance.solving.solve_oscillations.
"""

import numpy as np
import pytest

from temperance.solving.analytic_eos import polytropic_eos
from temperance.solving.solve_oscillations import NewtonianModes
from temperance.solving.stellar_models import NewtonianStellarModel

K, GAMMA = 123.6, 2.0
RHO_C = 3 * 0.00045


def modes_for(Gamma1=None):
    model = NewtonianStellarModel(polytropic_eos(K=K, Gamma=GAMMA, Gamma1=Gamma1), RHO_C)
    return model, NewtonianModes(model, cowling=True)


def brunt_vaisala_A(modes, x):
    """A = N^2 r / g as the Cowling equations use it: x dy2/dx = A - 1 at y1 = 0, y2 = 1."""
    _, dy2 = modes.nonradial_mode_rhs(x, np.array([0.0, 1.0]), 1.0, 2)
    return x * dy2 + 1.0


@pytest.mark.parametrize("Gamma1", [None, 2.5])
def test_brunt_vaisala_uses_the_equilibrium_sound_speed(Gamma1):
    """A = (m rho / r p) (1/Gamma - 1/Gamma1): zero for an isentropic star, > 0 when Gamma1 > Gamma."""
    model, modes = modes_for(Gamma1)
    nodes = np.array([50, 150, 250, 350, 450])
    r, rho, p, m = model.r[nodes], model.rho[nodes], model.p[nodes], model.m[nodes]
    A = np.array([brunt_vaisala_A(modes, x) for x in r / model.R])
    expected = m * rho / (r * p) * (1 / GAMMA - 1 / (Gamma1 or GAMMA))
    np.testing.assert_allclose(A, expected, rtol=1e-8, atol=1e-10)


def test_g_modes_only_in_a_stratified_star():
    """Below the f-mode, the l = 2 surface condition changes sign only when Gamma1 != Gamma."""
    sigma2 = np.geomspace(0.05, 1.5, 60)                  # the f-mode is at sigma^2 ~ 1.8 (isentropic)

    def sign_changes(modes, model):
        scale = model.M / model.R**3
        values = np.array([modes._shoot_nonradial(s * scale, 2)[2] for s in sigma2])
        return int(np.sum(np.sign(values[:-1]) != np.sign(values[1:])))

    assert sign_changes(*reversed(modes_for())) == 0
    assert sign_changes(*reversed(modes_for(2.5))) >= 2
