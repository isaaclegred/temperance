"""
Tests for the axial (odd-parity) quasinormal modes in
temperance.solving.solve_oscillations.RelativisticModes.
"""

import numpy as np
import pytest
import scipy.integrate
import scipy.optimize

from temperance.solving.analytic_eos import polytropic_eos
from temperance.solving.solve_oscillations import RelativisticModes, regge_wheeler_outgoing
from temperance.solving.stellar_models import (RelativisticStellarModel, TolmanVIIStellarModel,
                                               UniformDensityStellarModel)


@pytest.fixture(scope="module")
def ultracompact():
    """Uniform density, R/M = 2.3: an exterior-barrier well with two trapped l = 2 modes."""
    modes = RelativisticModes(UniformDensityStellarModel(2.3))
    well, trapped = modes.trapped_axial_modes(2, n_scan=80)
    return modes, well, trapped


@pytest.fixture(scope="module")
def weakly_compact():
    """Uniform density, R/M = 100: curvature w-modes only."""
    modes = RelativisticModes(UniformDensityStellarModel(100.0))
    return modes, modes.axial_modes(2, omega_R_min=3.0, omega_R_max=12.5, damping_R_max=6.0, n_re=30, n_im=20)


# ---------------------------------------------------------------------------
# The outgoing exterior solution
# ---------------------------------------------------------------------------

def test_outgoing_solution_does_not_depend_on_the_ray():
    # a strongly damped frequency: the ray only changes the integration path
    omega = 0.5 - 0.6j
    reference = regge_wheeler_outgoing(omega, 2, 1.0, 6.0)
    for theta in (0.5 * np.pi, 0.8 * np.pi):
        np.testing.assert_allclose(regge_wheeler_outgoing(omega, 2, 1.0, 6.0, theta=theta), reference, rtol=1e-8)
    with pytest.raises(ValueError, match="theta"):
        regge_wheeler_outgoing(omega, 2, 1.0, 6.0, theta=0.0)    # the outgoing solution grows along it


def _horizon_ingoing(omega, ell, r_match, delta=1e-9):
    """Black-hole solution ingoing at the horizon, (Z, dZ/dr*) at r_match (M = 1), integrated in
    x = ln(r/2 - 1) from Z = e^{-i omega r*} just outside the horizon."""
    L = ell * (ell + 1)

    def rhs(x, y):
        r = 2.0 * (1.0 + np.exp(x))
        V = (1.0 - 2.0 / r) * (L / r**2 - 6.0 / r**3)
        return [r * y[1], r * (V - omega**2) * y[0]]

    Z0 = np.exp(-1j * omega * (2.0 * (1.0 + delta) + 2.0 * np.log(delta)))
    sol = scipy.integrate.solve_ivp(rhs, (np.log(delta), np.log(r_match / 2.0 - 1.0)), [Z0, -1j * omega * Z0],
                                    method="DOP853", rtol=1e-12, atol=1e-30)
    return sol.y[:, -1]


@pytest.mark.parametrize("ell, exact", [(2, 0.37367168 - 0.08896232j), (3, 0.59944329 - 0.09270305j)])
def test_schwarzschild_quasinormal_modes(ell, exact):
    # the exterior is Schwarzschild for any star: matched to a black hole's
    # horizon it gives the black-hole modes (Leaver 1985), M = 1
    def W(x):
        omega = x[0] + 1j * x[1]
        Zi, Yi = _horizon_ingoing(omega, ell, 4.0)
        Zo, Yo = regge_wheeler_outgoing(omega, ell, 1.0, 4.0)
        w = (Zi * Yo - Zo * Yi) / (abs(Zi) * abs(Zo) * abs(omega))
        return [w.real, w.imag]
    solution = scipy.optimize.root(W, [exact.real * 0.98, exact.imag * 1.05], method="hybr", options={"xtol": 1e-12})
    assert complex(*solution.x) == pytest.approx(exact, abs=1e-6)


# ---------------------------------------------------------------------------
# Strongly damped modes
# ---------------------------------------------------------------------------

def test_uniform_density_curvature_modes(weakly_compact):
    # Re(omega) R of the n = 2, 3, 4 axial curvature modes of a uniform-density
    # star with R/M = 100 (Andersson, Kojima & Kokkotas 1996, Table 2)
    modes, found = weakly_compact
    assert [mode.omega.real * modes.model.R for mode in found] == pytest.approx([5.35, 8.65, 11.87], abs=0.01)
    for mode in found:
        assert mode.solver_info["converged"] and not mode.trapped
        assert mode.mode_type == "w" and mode.solver_info["parity"] == "odd"
        assert 0.3 < mode.quality_factor < 2.0                      # strongly damped
        assert mode.damping_time == pytest.approx(1 / abs(mode.omega.imag))


def test_ultracompact_interface_modes():
    # the two least damped axial interface modes of a uniform-density star with
    # M/R = 0.44, omega M = 0.74 + 0.29i and 0.87 + 0.73i in the e^{+i omega t}
    # convention (Andersson, Kojima & Kokkotas 1996, Table 1)
    star = UniformDensityStellarModel(1 / 0.44)
    found = RelativisticModes(star).axial_modes(2, omega_R_min=1.5, omega_R_max=2.1, damping_R_max=1.8,
                                                n_re=6, n_im=18)
    omegas = np.array([mode.omega * star.M for mode in found])
    for expected in (0.74 - 0.29j, 0.87 - 0.73j):
        assert np.min(np.abs(omegas - expected)) < 0.006


def test_tov_star_modes_do_not_depend_on_the_scan_grid():
    star = RelativisticStellarModel.from_logenthalpy(polytropic_eos(K=100.0, Gamma=2.0), 0.3)
    coarse = RelativisticModes(star).axial_modes(2, omega_R_max=6.0, damping_R_max=4.0, n_re=20, n_im=15)
    fine = RelativisticModes(star).axial_modes(2, omega_R_max=6.0, damping_R_max=4.0, n_re=32, n_im=24)
    assert len(coarse) == len(fine) >= 3
    assert [mode.omega for mode in coarse] == pytest.approx([mode.omega for mode in fine], rel=1e-7)
    assert all(mode.solver_info["converged"] for mode in fine)


def test_exterior_potential_is_regge_wheeler():
    modes = RelativisticModes(UniformDensityStellarModel(2.5))
    r = np.array([5.0, 10.0, 40.0])
    f = 1 - 2 / r
    np.testing.assert_allclose(modes.axial_potential(r, 2), f * (6 / r**2 - 6 / r**3), rtol=1e-10)
    np.testing.assert_allclose(modes.axial_potential(r, 3), f * (12 / r**2 - 6 / r**3), rtol=1e-10)


def test_tortoise_coordinate():
    modes = RelativisticModes(UniformDensityStellarModel(2.5))
    assert modes.tortoise(0.0)[0] == pytest.approx(0.0)
    r = np.linspace(0.1, 20, 400)
    rs = modes.tortoise(r)
    assert np.all(np.diff(rs) > 0)
    outside = r > 3.0
    # dr*/dr = 1 / (1 - 2M/r) outside
    np.testing.assert_allclose(np.gradient(rs, r)[outside][1:-1], (1 / (1 - 2 / r))[outside][1:-1], rtol=1e-3)


def test_potential_well(ultracompact):
    modes, well, _ = ultracompact
    assert well.exists and well.barrier_location == "exterior"
    assert well.r_min < modes.model.R < well.r_max
    assert well.V_min < well.V_max
    # the exterior barrier of Regge-Wheeler l = 2 peaks near r = 3.28 M
    assert well.r_max == pytest.approx(3.28, rel=1e-2)


def test_uniform_density_trapped_l2_spectrum(ultracompact):
    modes, well, trapped = ultracompact
    assert len(trapped) == 2 and all(mode.trapped for mode in trapped)
    fundamental, overtone = trapped
    assert fundamental.quality_factor == pytest.approx(9.5e3, rel=0.02)
    assert fundamental.quality_factor > overtone.quality_factor > 100
    assert [fundamental.n, overtone.n] == [0, 1]
    for mode in trapped:
        assert mode.omega.imag < 0
        assert well.V_min < mode.omega.real**2 < well.V_max
        assert abs(modes.axial_wronskian(mode.omega, 2)) < 1e-7
        assert mode.damping_time == pytest.approx(1 / abs(mode.omega.imag))
        assert mode.quality_factor == pytest.approx(mode.omega.real / (-2 * mode.omega.imag))
        assert mode.mode_type == "w" and mode.solver_info["parity"] == "odd"


def test_wkb_agrees_with_solver_for_fundamental(ultracompact):
    _, _, (fundamental, _) = ultracompact
    assert fundamental.solver_info["wkb_Q"] == pytest.approx(fundamental.quality_factor, rel=0.3)


@pytest.fixture(scope="module")
def ultracompact_l6(ultracompact):
    """The same star at l = 6: its two longest-lived trapped modes have Q > 1e10."""
    modes = ultracompact[0]
    return modes, modes.trapped_axial_modes(6)[1]


def test_flux_Q_agrees_with_resolved_roots(ultracompact, ultracompact_l6):
    _, _, (fundamental, _) = ultracompact
    assert fundamental.solver_info["quality_factor_method"] == "root"
    assert fundamental.solver_info["flux_Q"] == pytest.approx(fundamental.quality_factor, rel=1e-3)
    # the flux identity is exact up to O(1/Q); the root resolves Im(omega) up to Q ~ 1e10
    resolved = [mode for mode in ultracompact_l6[1] if 1e4 < mode.quality_factor < 1e10]
    assert len(resolved) >= 3
    for mode in resolved:
        assert mode.solver_info["quality_factor_method"] == "root"
        assert mode.solver_info["flux_Q"] == pytest.approx(mode.quality_factor, rel=1e-3)


def test_high_Q_trapped_modes_take_Q_from_the_flux_identity(ultracompact_l6):
    modes, trapped = ultracompact_l6
    high = [mode for mode in trapped if mode.quality_factor > modes.trapped_root_Q_max]
    assert len(high) == 2 and high[0].quality_factor == pytest.approx(9.854e12, rel=1e-3)
    for mode in high:
        info = mode.solver_info
        assert info["quality_factor_method"] == "flux" and mode.quality_factor == info["flux_Q"]
        assert mode.omega.real == info["root_omega"].real
        assert mode.quality_factor == pytest.approx(mode.omega.real / (-2 * mode.omega.imag))
        assert mode.damping_time == pytest.approx(1 / abs(mode.omega.imag))
        assert info["wkb_Q"] == pytest.approx(mode.quality_factor, rel=0.3)


def test_flux_Q_does_not_depend_on_small_frequency_errors(ultracompact_l6):
    # matched inside the well; matching at the surface, which lies under the
    # barrier here, changes Q by ~3% for this 1e-6 shift
    modes, trapped = ultracompact_l6
    fundamental = trapped[0]
    shifted = modes.flux_quality_factor(fundamental.omega.real * (1 + 1e-6), 6)
    assert shifted == pytest.approx(fundamental.quality_factor, rel=1e-3)


def test_quality_factor_fallbacks(ultracompact, monkeypatch):
    _, _, (fundamental, _) = ultracompact
    modes = RelativisticModes(UniformDensityStellarModel(2.3))
    modes.trapped_root_Q_max = 1e3                   # pretend the root cannot resolve Q ~ 1e4
    mode = modes.find_axial_mode(fundamental.omega, 2)
    assert mode.solver_info["quality_factor_method"] == "flux"
    assert mode.quality_factor == mode.solver_info["flux_Q"]
    monkeypatch.setattr(modes, "flux_quality_factor", lambda *args, **kwargs: np.nan)
    mode = modes.find_axial_mode(fundamental.omega, 2)
    assert mode.solver_info["quality_factor_method"] == "wkb"
    assert mode.quality_factor == mode.solver_info["wkb_Q"]
    assert mode.omega.imag == pytest.approx(-mode.omega.real / (2 * mode.quality_factor))


def test_untrapped_modes_keep_the_root(weakly_compact):
    for mode in weakly_compact[1]:
        assert mode.solver_info["quality_factor_method"] == "root"
        assert np.isnan(mode.solver_info["flux_Q"])
        assert mode.omega == mode.solver_info["root_omega"]


def test_trapped_modes_are_cached_copies(ultracompact):
    modes, _, trapped = ultracompact
    again = modes.trapped_axial_modes(2, n_scan=80)[1]
    assert [mode.omega for mode in again] == [mode.omega for mode in trapped]
    again[0].solver_info["changed"] = True
    again[0].m = 2
    fresh = modes.trapped_axial_modes(2, n_scan=80)[1][0]
    assert "changed" not in fresh.solver_info and fresh.m == 0


def test_nonradial_dispatch():
    modes = RelativisticModes(UniformDensityStellarModel(100.0))
    found = modes.axial_modes(2)                     # the default box holds two of its modes
    assert [mode.omega for mode in modes.compute_w_modes(2, n_max=5)] == [mode.omega for mode in found]
    mode = modes.compute_nonradial_mode(2, 1, 0, mode_family="w", parity="odd")
    assert mode.omega == found[0].omega and mode.m == 1
    with pytest.raises(ValueError, match="not found"):
        modes.compute_nonradial_mode(2, 0, len(found), mode_family="w", parity="odd")
    with pytest.raises(ValueError, match="trivial"):
        modes.compute_nonradial_mode(2, 0, 0, mode_family="f", parity="odd")
    with pytest.raises(NotImplementedError):
        modes.compute_nonradial_mode(2, 0, 0, mode_family="f", parity="even")


def test_axial_modes_are_cached_copies(weakly_compact):
    modes, found = weakly_compact
    found[0].solver_info["changed"] = True
    again = modes.axial_modes(2, omega_R_min=3.0, omega_R_max=12.5, damping_R_max=6.0, n_re=30, n_im=20)
    assert "changed" not in again[0].solver_info


def test_less_compact_star_has_no_trapped_l2_modes():
    modes = RelativisticModes(UniformDensityStellarModel(3.5))
    assert modes.trapped_axial_modes(2)[1] == []
    assert modes.well_phase(2) < 0.25


def test_minimal_trapping_ell():
    assert RelativisticModes(UniformDensityStellarModel(2.3)).minimal_trapping_ell() == 2
    # values from TrappedNullGeos (trapgeo.axial.minimal_trapping_ell)
    assert RelativisticModes(TolmanVIIStellarModel(3.1)).minimal_trapping_ell() == 16
    assert RelativisticModes(UniformDensityStellarModel(2.9)).minimal_trapping_ell() == 126


def test_matches_trapped_null_geos(ultracompact):
    """Same trapped spectrum as trapgeo.axial on the same star (when available)."""
    trapgeo_background = pytest.importorskip("trapgeo.background")
    from trapgeo.axial import AxialSolver
    _, theirs = AxialSolver(trapgeo_background.uniform_density(2.3), ell=2).trapped_modes(n_scan=80)
    _, _, ours = ultracompact
    # trapgeo's accessors return the exterior e = 0 at r = R exactly, smearing the
    # surface density jump over one grid cell; that shifts the modes slightly
    for mine, other in zip(ours, theirs):
        assert mine.omega.real == pytest.approx(other.omega.real, rel=1e-5)
        assert mine.quality_factor == pytest.approx(other.Q, rel=1e-3)
