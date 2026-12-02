"""Hartle-Thorne slow rotation: solve_relativistic.hartle_thorne_* and stellar_models.RotatingNeutronStar."""
import warnings

import numpy as np
import pytest

from temperance.solving.analytic_eos import polytropic_eos, piecewise_eos, css_eos
from temperance.solving.solve_relativistic import (
    _exterior_brackets, energy_density_jumps, get_tov_family, hartle_thorne_quadrupole_exterior,
    hartle_thorne_quadrupole_rhs, hartle_thorne_solver, lindblom_solver,
)
from temperance.solving.sequences import solve_sequence
from temperance.solving.stellar_models import RelativisticStellarModel, RotatingNeutronStar
from temperance.utilities.units import KM_PER_MSUN, OMEGA_TO_HZ, RHO_SAT_GEOM

POLY = polytropic_eos(K=100.0, Gamma=2.0)          # n = 1
PIECEWISE = piecewise_eos([{"type": "rest_mass_polytrope", "Gamma": 2.0, "K": 60.0, "rho_max": 2 * RHO_SAT_GEOM},
                           {"type": "css", "cs2": 0.55, "e_max": 0.05}])
LNH_CS = (0.1, 0.2, 0.3, 0.5)


def yagi_yunes(x, kind):
    """Yagi & Yunes 2013 (arXiv:1303.1528) Table I fits."""
    a = {"I-Love": (1.47, 0.0817, 0.0149, 2.87e-4, -3.64e-5),
         "I-Q": (1.35, 0.697, -0.143, 9.94e-2, -1.24e-2),
         "Q-Love": (0.194, 0.0936, 0.0474, -4.21e-3, 1.23e-4)}[kind]
    return np.exp(sum(ai * np.log(x)**i for i, ai in enumerate(a)))


def konstantinou_morsink_radius(M, R_km, f_hz):
    """R_eq / R* - 1 at fixed central density, Konstantinou & Morsink 2022 (arXiv:2206.12515)."""
    C = M / R_km
    omega_k = np.sqrt(1.32712440018e11 * M / R_km**3) * np.polyval([-326.48, 180.61, -35.211, 3.304, 0.552], C)
    on = 2 * np.pi * f_hz / omega_k
    return ((np.exp(0.203 * on**2) - 1 + 0.1611 * np.log(1 - (on / 1.1)**4)**2)
            * (1 + np.polyval([-40544.25, 23458.06, -4945.62, 442.60, -15.496, 0.0], C)))


@pytest.fixture(scope="module")
def stars():
    return {name: [RotatingNeutronStar(eos, lnh_c=lnh_c) for lnh_c in LNH_CS]
            for name, eos in (("polytrope", POLY), ("piecewise", PIECEWISE))}


# ---------------------------------------------------------------------------
# The equations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("r", [3.0, 5.0, 11.0, 80.0])   # 80: the small-M/r series
def test_quadrupole_exterior_solves_the_quadrupole_equations(r):
    M, J, A, Omega = 1.0, 0.7, 0.03, 2.0
    dvarpi = 6.0 * J / r**4                              # varpi = Omega - 2J/r^3 outside
    f = 1.0 - 2.0 * M / r
    rhs = hartle_thorne_quadrupole_rhs(*hartle_thorne_quadrupole_exterior(r, M, J, A), r, M, 0.0, 0.0,
                                       m2_source=r**5 / 6.0 * f * dvarpi**2,       # j = 1 outside
                                       h2_source=r**3 / 12.0 / f * dvarpi**2)      # e^{-2nu} = 1/f
    step = 1e-4 * r
    upper = hartle_thorne_quadrupole_exterior(r + step, M, J, A)
    lower = hartle_thorne_quadrupole_exterior(r - step, M, J, A)
    for derivative, up, low in zip(rhs, upper, lower):
        assert derivative == pytest.approx((up - low) / (2 * step), rel=1e-6)


def test_exterior_series_matches_closed_form():
    x = 0.0199999
    f = 1 - 2 * x
    closed_h = 1 - 3 * x + 4 / 3 * x**2 + 2 / 3 * x**3 + f**2 * np.log(f) / (2 * x)
    closed_k = 1 + x - 2 / 3 * x**2 + (1 - 2 * x**2) * np.log(f) / (2 * x)
    series_h, series_k = _exterior_brackets(x)                  # below the switch: the series
    assert series_h == pytest.approx(closed_h, rel=1e-7)
    assert series_k == pytest.approx(closed_k, rel=1e-7)


def test_solver_extends_lindblom_solver():
    lnhs, sol = hartle_thorne_solver(0.25, POLY)
    lnhs_tov, sol_tov = lindblom_solver(0.25, POLY)
    np.testing.assert_allclose(lnhs, lnhs_tov)
    assert sol.shape == (len(lnhs), 12)
    np.testing.assert_allclose(sol[:, :4], sol_tov, rtol=1e-6)


# ---------------------------------------------------------------------------
# RotatingNeutronStar
# ---------------------------------------------------------------------------

def test_background_is_the_relativistic_model():
    star = RotatingNeutronStar(POLY, lnh_c=0.25)
    static = RelativisticStellarModel(POLY, lnh_c=0.25)
    assert star.M == pytest.approx(static.M, rel=1e-6)
    assert star.R == pytest.approx(static.R, rel=1e-6)
    np.testing.assert_allclose(star.r, static.r, rtol=1e-6)
    np.testing.assert_allclose(star.p, static.p)
    np.testing.assert_allclose(star.nu, static.nu, rtol=1e-6, atol=1e-12)


def test_moment_of_inertia_newtonian_limit():
    # n = 1 polytrope: I = (2/3)(1 - 6/pi^2) M R^2
    star = RotatingNeutronStar(POLY, lnh_c=1e-4)
    assert star.I / (star.M * star.R**2) == pytest.approx(2 / 3 * (1 - 6 / np.pi**2), rel=2e-4)


@pytest.mark.parametrize("name", ["polytrope", "piecewise"])
def test_universal_relations(stars, name):
    for star in stars[name]:
        assert star.I_bar == pytest.approx(yagi_yunes(star.Lambda, "I-Love"), rel=0.02)
        assert star.I_bar == pytest.approx(yagi_yunes(star.Q_bar, "I-Q"), rel=0.035)
        assert star.Q_bar == pytest.approx(yagi_yunes(star.Lambda, "Q-Love"), rel=0.03)


@pytest.mark.parametrize("name", ["polytrope", "piecewise"])
def test_spin_corrections_against_full_gr_fits(stars, name):
    # same sign and size as fits to full-GR models (HT runs 5-17% low here)
    f = 205.5
    for star in stars[name]:
        delta = star.at_frequency(f)["R_eq"] / star.R - 1
        assert delta == pytest.approx(konstantinou_morsink_radius(star.M, star.R * KM_PER_MSUN, f), rel=0.25)
        assert star.delta_M > 0


def test_oblate_shape_and_spin_scaling(stars):
    for star in stars["piecewise"]:
        assert star.Q < 0 and star.delta_R_pol < 0 < star.delta_R_eq
        slow, fast = star.at_frequency(200.0), star.at_frequency(400.0)
        assert fast["R_eq"] - star.R == pytest.approx(4 * (slow["R_eq"] - star.R))
        assert fast["Q"] == pytest.approx(4 * slow["Q"]) and fast["J"] == pytest.approx(2 * slow["J"])
        assert slow["J"] == pytest.approx(star.I * 200.0 / OMEGA_TO_HZ)
        assert slow["chi"] == pytest.approx(slow["J"] / star.M**2)
        assert 0 < slow["eccentricity"] < fast["eccentricity"] < 1
        still = star.at_frequency(0.0)
        assert (still["M"], still["R_eq"], still["R_pol"], still["Q"]) == (star.M, star.R, star.R, 0.0)


def test_frame_dragging_profile(stars):
    star = stars["piecewise"][2]
    assert 0 < star.omega_c < 1
    assert star.frame_dragging[0] == pytest.approx(star.omega_c)
    assert np.all(np.diff(star.frame_dragging) < 0)             # decreasing outward
    np.testing.assert_allclose(star.varpi + star.frame_dragging, 1.0)
    inside, outside = star.frame_dragging_of_r([star.R * (1 - 1e-9), star.R * (1 + 1e-9)])
    assert outside == pytest.approx(inside, rel=1e-6)            # 2 I / R^3: continuous at the surface
    assert star.frame_dragging_of_r(10 * star.R) == pytest.approx(2 * star.I / (10 * star.R)**3)


def test_rotation_uses_the_equilibrium_sound_speed():
    """Gamma1 changes only the adiabatic sound speed, which slow rotation and tides must not see."""
    stratified_eos = piecewise_eos([{"type": "rest_mass_polytrope", "Gamma": 2.0, "Gamma1": 2.6, "K": 60.0,
                                     "rho_max": 2 * RHO_SAT_GEOM},
                                    {"type": "css", "cs2": 0.55, "e_max": 0.05}])
    star = RotatingNeutronStar(PIECEWISE, lnh_c=0.3)
    stratified = RotatingNeutronStar(stratified_eos, lnh_c=0.3)
    assert not np.allclose(stratified.cs2, star.cs2)              # the adiabatic profile (for modes) differs
    for key in RotatingNeutronStar.SUMMARY:
        assert getattr(stratified, key) == pytest.approx(getattr(star, key), rel=1e-10)


def test_constructors_and_sequences():
    lnh_c = 0.25
    star = RotatingNeutronStar(POLY, lnh_c=lnh_c)
    again = RotatingNeutronStar.from_central_pressure(POLY, star.central_pressure)
    assert isinstance(again, RotatingNeutronStar) and again.I == pytest.approx(star.I, rel=1e-6)
    stars = solve_sequence(POLY, lnh_c=[0.2, lnh_c], stability=None,
                           star_properties={"rot": lambda m: RotatingNeutronStar(m.eos, lnh_c=m.lnh_c)})
    for key in RotatingNeutronStar.SUMMARY:
        assert f"rot_{key}" in stars
    assert stars["rot_I"].iloc[1] == pytest.approx(star.I)


# ---------------------------------------------------------------------------
# Warnings about energy-density jumps
# ---------------------------------------------------------------------------

RHO_T = 2 * RHO_SAT_GEOM
FOPT = piecewise_eos([{"type": "rest_mass_polytrope", "Gamma": 2.0, "K": 100.0, "rho_max": RHO_T},
                      {"type": "jump", "delta_e": 1e-3},
                      {"type": "css", "cs2": 1.0, "e_max": 0.05}])


def test_no_jump_warning_without_jumps():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        get_tov_family(POLY, [2 * RHO_SAT_GEOM])
        RotatingNeutronStar(PIECEWISE, lnh_c=0.2)
        get_tov_family(FOPT, [0.5 * RHO_T])                     # entirely below the transition


def test_self_bound_surface_warns():
    eos = css_eos(1.0 / 3.0, 1e-3)
    with pytest.warns(UserWarning, match="self-bound"):
        get_tov_family(eos, [2e-3])
    with pytest.warns(UserWarning, match="self-bound"):
        RotatingNeutronStar(eos, lnh_c=0.2)
    lnhs, sol = lindblom_solver(0.2, eos)
    R = np.sqrt(sol[-1, 0])
    (jump,) = energy_density_jumps(eos, 0.2, lnhs[-1], R, sol[-1, 1] * R)
    assert jump["where"] == "surface" and jump["delta_e"] == pytest.approx(1e-3)
    assert jump["eta_term"] == pytest.approx(4 * np.pi * R**3 * 1e-3 / (sol[-1, 1] * R))


def test_phase_transition_warns():
    (transition,) = FOPT.jumps
    with pytest.warns(UserWarning, match="first-order phase transition"):
        get_tov_family(FOPT, [2 * transition["rho_above"]])
    lnh_c = float(FOPT.logenthalpy_of_p(np.array([4 * transition["p"]]))[0])
    with pytest.warns(UserWarning, match="first-order phase transition"):
        RotatingNeutronStar(FOPT, lnh_c=lnh_c)
    (jump,) = energy_density_jumps(FOPT, lnh_c, 1e-14, 8.0, 1.0)
    assert jump["where"] == "interior" and jump["delta_e"] == pytest.approx(1e-3)
