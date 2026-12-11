"""
Tests for temperance.solving.null_geodesics.
"""

import numpy as np
import pytest

from temperance.solving.analytic_eos import piecewise_eos
from temperance.solving.geodesics import tangent_from_momenta, solve_geodesic
from temperance.solving.null_geodesics import (F_null, classify_null_orbits, find_circular_null_orbits,
                                               light_ring_potential, light_rings, optical_potential,
                                               solve_null_geodesic)
from temperance.solving.spacetimes import HartleThorneExterior, HartleThorneSpacetime, Kerr, TOVSpacetime
from temperance.solving.stellar_models import (RelativisticStellarModel, RotatingNeutronStar, TolmanVIIStellarModel,
                                               UniformDensityStellarModel)

CAUSAL_CORE = piecewise_eos([{"type": "rest_mass_polytrope", "Gamma": 2.0, "K": 100.0, "rho_max": 2 * 0.00045},
                             {"type": "css", "cs2": 1.0, "e_max": 0.2}])


@pytest.fixture(scope="module")
def compact_star():
    """R/M = 2.98: a stable light ring inside, the photon sphere outside."""
    return RotatingNeutronStar(CAUSAL_CORE, lnh_c=1.0)


def test_uniform_density_has_stable_orbit_iff_R_lt_3M():
    compact = classify_null_orbits(UniformDensityStellarModel(2.9))
    assert compact.has_stable_orbit and compact.partner == "exterior"
    assert compact.r_unstable == pytest.approx(3.0)
    assert compact.barrier_U == pytest.approx(1 / 27)
    assert not classify_null_orbits(UniformDensityStellarModel(3.05)).has_stable_orbit


def test_tolman_vii_traps_beyond_3M_up_to_3_20():
    summary = classify_null_orbits(TolmanVIIStellarModel(3.1))
    assert summary.has_stable_orbit and summary.partner == "interior"
    assert summary.r_stable < summary.r_unstable < 3.1
    assert classify_null_orbits(TolmanVIIStellarModel(3.19)).has_stable_orbit
    assert not classify_null_orbits(TolmanVIIStellarModel(3.21)).has_stable_orbit
    assert not classify_null_orbits(TolmanVIIStellarModel(3.4)).has_stable_orbit


def test_orbits_are_extrema_of_the_optical_potential():
    model = TolmanVIIStellarModel(3.1)
    orbits, marginal = find_circular_null_orbits(model)
    assert not marginal and len(orbits) == 2
    for orbit in orbits:
        assert F_null(model, orbit.r) == pytest.approx(0.0, abs=1e-9)
        # stability from the sign change agrees with the analytic F'
        assert orbit.stable == (orbit.Fprime > 0)
        h = 1e-4 * orbit.r
        U0, U_minus, U_plus = optical_potential(model, [orbit.r, orbit.r - h, orbit.r + h])
        assert (U_minus > U0 and U_plus > U0) if orbit.stable else (U_minus < U0 and U_plus < U0)


def test_trapping_region():
    summary = classify_null_orbits(TolmanVIIStellarModel(3.1))
    assert 0 < summary.trap_r_min < summary.r_stable < summary.trap_r_max == summary.r_unstable
    assert 0 < summary.well_depth < 1
    assert summary.well_depth == pytest.approx((summary.barrier_U - summary.well_U) / summary.barrier_U)


def test_compact_tov_star_with_causal_core():
    eos = piecewise_eos([{"type": "rest_mass_polytrope", "Gamma": 2.0, "K": 100.0, "rho_max": 2 * 0.00045},
                         {"type": "css", "cs2": 1.0, "e_max": 0.2}])
    star = RelativisticStellarModel.from_logenthalpy(eos, 1.0, n_points=3000)
    assert star.R < 3 * star.M
    summary = classify_null_orbits(star)
    assert summary.has_stable_orbit and summary.partner == "exterior"
    assert summary.r_stable < star.R
    less_compact = RelativisticStellarModel.from_logenthalpy(eos, 0.6, n_points=3000)
    assert not classify_null_orbits(less_compact).has_stable_orbit


def test_matches_trapped_null_geos():
    """Same orbits as trapgeo.nullorbits on the same Tolman VII star (when available)."""
    trapgeo_background = pytest.importorskip("trapgeo.background")
    from trapgeo.nullorbits import classify
    theirs = classify(trapgeo_background.tolman_vii(3.1))
    ours = classify_null_orbits(TolmanVIIStellarModel(3.1))
    assert ours.r_stable == pytest.approx(theirs.r_stable, rel=1e-6)
    assert ours.r_unstable == pytest.approx(theirs.r_unstable, rel=1e-6)
    assert ours.well_depth == pytest.approx(theirs.well_depth, rel=1e-5)
    assert ours.trap_r_min == pytest.approx(theirs.trap_r_min, rel=1e-6)


# ---------------------------------------------------------------------------
# Light rings of any stationary, axisymmetric spacetime
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", [UniformDensityStellarModel(2.3), TolmanVIIStellarModel(3.1)],
                         ids=["uniform density", "tolman vii"])
def test_light_rings_of_static_stars_are_the_roots_of_F(model):
    orbits, _ = find_circular_null_orbits(model)
    rings = light_rings(TOVSpacetime(model))
    for sense in ("prograde", "retrograde"):
        ours = [ring for ring in rings if ring.sense == sense]
        assert [ring.stable for ring in ours] == [orbit.stable for orbit in orbits]
        np.testing.assert_allclose([ring.r for ring in ours], [orbit.r for orbit in orbits], rtol=1e-6)
        for ring, orbit in zip(ours, orbits):
            assert ring.angular_velocity**2 == pytest.approx(orbit.U, rel=1e-6)
            assert np.sign(ring.angular_velocity) == (1 if sense == "prograde" else -1)


def test_light_ring_potential_of_a_static_star_is_root_U():
    model = TolmanVIIStellarModel(3.1)
    r = np.linspace(0.3, 6.0, 9)
    H_plus, H_minus = light_ring_potential(TOVSpacetime(model), r)
    np.testing.assert_allclose(H_plus, np.sqrt(optical_potential(model, r)), rtol=1e-6)
    np.testing.assert_allclose(H_minus, -H_plus, rtol=1e-14)


@pytest.mark.parametrize("a", [0.3, 0.9])
def test_light_rings_of_kerr(a):
    prograde, retrograde = sorted(light_rings(Kerr(1.0, a)), key=lambda ring: ring.sense)
    for ring, sign in ((prograde, 1), (retrograde, -1)):
        assert ring.r == pytest.approx(2 * (1 + np.cos(2 / 3 * np.arccos(-sign * a))), rel=1e-10)
        assert ring.angular_velocity == pytest.approx(sign / (ring.r**1.5 + sign * a), rel=1e-10)
        assert not ring.stable


def test_hartle_thorne_exterior_light_rings_are_kerrs():
    """With Q = -J^2/M the Hartle-Thorne exterior is Kerr to O(chi^2), in radii shifted at O(chi^2)."""
    residuals = []
    for chi in (0.02, 0.04):
        ours = light_rings(HartleThorneExterior(1.0, chi, -chi**2), r_min=2.2)
        kerr = light_rings(Kerr(1.0, chi))
        assert [ring.sense for ring in ours] == [ring.sense for ring in kerr]
        for ring, reference in zip(ours, kerr):
            r = reference.r
            shifted = r + chi**2 / (2 * r) * (1 + 2 / r) * (1 - 1 / r)      # Hartle & Thorne's r(r_BL) at the equator
            residuals.append([abs(ring.r - shifted), abs(ring.angular_velocity - reference.angular_velocity)])
    residuals = np.array(residuals)
    assert np.all(residuals[:2] < [2e-6, 1e-7])
    assert np.all(residuals[2:] / residuals[:2] > 5)                       # O(chi^3)


def test_hartle_thorne_light_rings_split_with_the_spin(compact_star):
    static = light_rings(TOVSpacetime(compact_star))
    assert [ring.stable for ring in static[::2]] == [True, False]
    np.testing.assert_allclose([ring.r for ring in light_rings(HartleThorneSpacetime(compact_star, 0.0))],
                               [ring.r for ring in static], rtol=1e-12)
    Omega_K = np.sqrt(compact_star.M / compact_star.R**3)
    split, shift = [], []
    for fraction in (0.005, 0.01):      # above ~0.02 the prograde photon sphere is inside the star
        rings = light_rings(HartleThorneSpacetime(compact_star, fraction * Omega_K))
        assert len(rings) == 4
        pairs = []
        for stable, reference in ((True, static[0].r), (False, static[2].r)):
            pro = next(ring.r for ring in rings if ring.stable == stable and ring.sense == "prograde")
            retro = next(ring.r for ring in rings if ring.stable == stable and ring.sense == "retrograde")
            pairs.append((pro - retro, (pro + retro) / 2 - reference))
        split.append([pair[0] for pair in pairs])
        shift.append([pair[1] for pair in pairs])
    split, shift = np.array(split), np.array(shift)
    # frame dragging drags the prograde well outward and the prograde barrier inward
    assert np.all(split[:, 0] > 0) and np.all(split[:, 1] < 0)
    np.testing.assert_allclose(split[1] / split[0], 2.0, rtol=0.02)          # O(Omega)
    np.testing.assert_allclose(shift[1] / shift[0], 4.0, rtol=0.1)           # O(Omega^2)


def test_photons_on_a_stable_hartle_thorne_light_ring(compact_star):
    """On the ring a photon stays there; started tangentially next to it, it oscillates around it."""
    spacetime = HartleThorneSpacetime(compact_star, 0.1 * np.sqrt(compact_star.M / compact_star.R**3))
    ring = next(ring for ring in light_rings(spacetime) if ring.stable and ring.sense == "prograde")
    duration = 3 * 2 * np.pi / ring.angular_velocity                       # three orbits, in coordinate time
    for nudge, bound in ((0.0, 1e-7), (1e-3, 1.5e-3)):
        x0 = [0.0, ring.r * (1 + nudge), np.pi / 2, 0.0]
        b = 1.0 / light_ring_potential(spacetime, x0[1])[0][0]              # a turning point at x0
        u0 = tangent_from_momenta(spacetime, x0, {"t": -1.0, "phi": b}, "null")
        geodesic = solve_geodesic(spacetime, x0, u0, duration / u0[0] * 2)
        r = geodesic.r[geodesic.t <= duration]
        assert geodesic.t[-1] >= duration
        assert np.max(np.abs(r / ring.r - 1)) < bound
        if nudge:
            assert np.min(r) < ring.r < np.max(r)                         # oscillates through the ring
    phi = np.interp(duration, geodesic.t, geodesic.phi)
    assert phi == pytest.approx(6 * np.pi, rel=2e-3)


def test_solve_null_geodesic_escapes_from_the_surface(compact_star):
    spacetime = HartleThorneSpacetime(compact_star, 0.05 * np.sqrt(compact_star.M / compact_star.R**3))
    x0 = [0.0, compact_star.R, 1.0, 0.0]
    outward = solve_null_geodesic(spacetime, x0, [1.0, 0.0, 0.0], 1e3, r_max=10 * compact_star.R)
    assert outward.status == "r_max" and outward.kind == "null"
    # tangential at the surface: frame dragging has pulled the prograde photon sphere inside the star,
    # so a prograde photon escapes, while a retrograde one, below its photon sphere, falls back
    rings = light_rings(spacetime)
    assert next(ring.r for ring in rings if not ring.stable and ring.sense == "prograde") < compact_star.R
    assert next(ring.r for ring in rings if not ring.stable and ring.sense == "retrograde") > compact_star.R
    prograde = solve_null_geodesic(spacetime, [0.0, compact_star.R, np.pi / 2, 0.0], [0.0, 0.0, 1.0], 1e3,
                                   r_max=10 * compact_star.R)
    assert prograde.status == "r_max"
    retrograde = solve_null_geodesic(spacetime, [0.0, compact_star.R, np.pi / 2, 0.0], [0.0, 0.0, -1.0], 200.0)
    assert retrograde.status == "affine_end" and np.max(retrograde.r) <= compact_star.R * (1 + 1e-9)
