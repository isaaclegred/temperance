"""
Tests for temperance.solving.spacetimes and temperance.solving.geodesics.
"""

import numpy as np
import pytest
import scipy.integrate
import scipy.optimize

from temperance.solving.analytic_eos import piecewise_eos, polytropic_eos
from temperance.solving.geodesics import (kind_of, norm, observer_velocity, orthonormal_frame, solve_geodesic,
                                          tangent_from_momenta, tangent_vector)
from temperance.solving.spacetimes import (FunctionSpacetime, HartleThorneExterior, HartleThorneSpacetime, Kerr,
                                           Minkowski, Schwarzschild, Spacetime, TOVSpacetime, as_spacetime)
from temperance.solving.stellar_models import (RotatingNeutronStar, TolmanVIIStellarModel,
                                               UniformDensityStellarModel)

# a polytrope with a causal core: R/M = 2.98 at lnh_c = 1, so it has a stable light ring
CAUSAL_CORE = piecewise_eos([{"type": "rest_mass_polytrope", "Gamma": 2.0, "K": 100.0, "rho_max": 2 * 0.00045},
                             {"type": "css", "cs2": 1.0, "e_max": 0.2}])
EQUATOR = np.pi / 2


@pytest.fixture(scope="module")
def compact_star():
    return RotatingNeutronStar(CAUSAL_CORE, lnh_c=1.0)


@pytest.fixture(scope="module")
def polytrope_star():
    return RotatingNeutronStar(polytropic_eos(K=100.0, Gamma=2.0), lnh_c=0.25)


def kepler(star, fraction):
    """fraction of the Keplerian angular velocity sqrt(M / R^3)."""
    return fraction * np.sqrt(star.M / star.R**3)


# ---------------------------------------------------------------------------
# Spacetimes
# ---------------------------------------------------------------------------

SPACETIMES = {
    "schwarzschild": lambda stars: Schwarzschild(1.3),
    "kerr": lambda stars: Kerr(1.0, 0.7),
    "uniform density": lambda stars: TOVSpacetime(UniformDensityStellarModel(2.3)),
    "tolman vii": lambda stars: TOVSpacetime(TolmanVIIStellarModel(3.1)),
    "tov": lambda stars: TOVSpacetime(stars[0]),
    "hartle-thorne": lambda stars: HartleThorneSpacetime(stars[0], kepler(stars[0], 0.3)),
    "hartle-thorne polytrope": lambda stars: HartleThorneSpacetime(stars[1], kepler(stars[1], 0.3)),
    "hartle-thorne exterior": lambda stars: HartleThorneExterior(1.0, 0.3, -0.2),
}


@pytest.mark.parametrize("name", SPACETIMES)
def test_metric_derivatives_match_finite_differences(name, compact_star, polytrope_star):
    spacetime = SPACETIMES[name]((compact_star, polytrope_star))
    scale = getattr(spacetime, "surface_radius", 4.0)
    for r in np.linspace(0.13, 3.0, 9) * scale:
        if r < 1.1 * (spacetime.horizon or 0.0) or (name == "hartle-thorne exterior" and r < 2.5):
            continue
        for theta in (0.4, 1.1, EQUATOR, 2.5):
            x = np.array([0.3, r, theta, 1.0])
            g, dg = spacetime.metric_and_derivatives(x)
            np.testing.assert_allclose(g, spacetime.metric(x))
            finite = Spacetime.metric_derivatives(spacetime, x)
            assert np.max(np.abs(dg - finite)) < 1e-7 * np.max(np.abs(finite))
            assert np.allclose(g, g.T) and np.all(dg[0] == 0.0) and np.all(dg[3] == 0.0)


def test_tov_spacetime_is_schwarzschild_outside_and_its_profile_inside(compact_star):
    spacetime = TOVSpacetime(compact_star)
    for r in (1.01 * compact_star.R, 3.0 * compact_star.R):
        x = [0.0, r, 1.0, 0.0]
        np.testing.assert_allclose(spacetime.metric(x), Schwarzschild(compact_star.M).metric(x), rtol=1e-14)
    r = np.linspace(0.05, 1.0, 7) * compact_star.R
    nu = [spacetime.potentials(value)[0] for value in r]
    np.testing.assert_allclose(nu, compact_star.nu_of_r(r), rtol=1e-5)     # Hermite vs PCHIP interpolants
    lam = [spacetime.potentials(value)[2] for value in r]
    np.testing.assert_allclose(lam, compact_star.lam_of_r(r), rtol=1e-5, atol=1e-5)


def test_hartle_thorne_exterior_is_kerr_to_second_order():
    """Kerr in Boyer-Lindquist, pulled back by Hartle & Thorne's coordinate change, to O(a^3)."""
    M, r, theta = 1.0, 5.0, 0.7

    def to_boyer_lindquist(x, a):
        t, r, theta, phi = x
        c2 = np.cos(theta)**2
        shift = (1 + 2 * M / r) * (1 - M / r) - c2 * (1 - 2 * M / r) * (1 + 3 * M / r)
        return np.array([t, r - a * a / (2 * r) * shift,
                         theta - a * a / (2 * r * r) * (1 + 2 * M / r) * np.sin(theta) * np.cos(theta), phi])

    residuals = []
    for a in (0.02, 0.04):
        x = np.array([0.0, r, theta, 0.0])
        h = 1e-6
        jacobian = np.array([(to_boyer_lindquist(x + h * e, a) - to_boyer_lindquist(x - h * e, a)) / (2 * h)
                             for e in np.eye(4)]).T
        kerr = jacobian.T @ Kerr(M, a).metric(to_boyer_lindquist(x, a)) @ jacobian
        hartle_thorne = HartleThorneExterior(M, M * a, -M * a * a).metric(x)
        assert np.max(np.abs(hartle_thorne - Schwarzschild(M).metric(x))) > 1e-4   # the rotation is resolved
        residuals.append(np.max(np.abs(kerr - hartle_thorne)))
    assert residuals[0] < 1e-6
    assert residuals[1] / residuals[0] > 6           # O(a^3) and beyond (a^4 for the diagonal terms)


def test_hartle_thorne_without_rotation_is_the_static_star(compact_star):
    rotating, static = HartleThorneSpacetime(compact_star, 0.0), TOVSpacetime(compact_star)
    for r in np.array([0.1, 0.6, 1.0, 1.7]) * compact_star.R:
        x = [0.0, r, 0.9, 0.0]
        for a, b in zip(rotating.metric_and_derivatives(x), static.metric_and_derivatives(x)):
            np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)


def test_hartle_thorne_is_continuous_at_the_surface(polytrope_star):
    """h0 and m2 are rebuilt from the profiles; h0', h2', k2', omega' must match the exterior too."""
    spacetime = HartleThorneSpacetime(polytrope_star, 1.0)
    inside = np.array(spacetime.perturbations(polytrope_star.R))
    outside = np.array(spacetime.exterior.perturbations(polytrope_star.R))
    np.testing.assert_allclose(inside[:6], outside[:6], rtol=1e-9)
    # slopes of omega, h0, h2, k2 (m0' and m2' jump with the density gradient at the surface)
    np.testing.assert_allclose(inside[[6, 7, 9, 10]], outside[[6, 7, 9, 10]], rtol=1e-5)


def test_hartle_thorne_global_parameters(polytrope_star):
    Omega = kepler(polytrope_star, 0.2)
    spacetime = HartleThorneSpacetime(polytrope_star, Omega)
    assert spacetime.J == pytest.approx(polytrope_star.I * Omega)
    assert spacetime.Q == pytest.approx(polytrope_star.Q * Omega**2)
    assert spacetime.mass == pytest.approx(polytrope_star.M + polytrope_star.delta_M * Omega**2)
    assert HartleThorneSpacetime(polytrope_star, frequency=300.0).Omega == pytest.approx(
        polytrope_star.at_frequency(300.0)["Omega"])
    r = 1e4
    g = spacetime.metric([0.0, r, EQUATOR, 0.0])
    assert (g[0, 0] + 1.0) * r / 2 == pytest.approx(spacetime.mass, rel=1e-3)
    assert -g[0, 3] * r / 2 == pytest.approx(spacetime.J, rel=1e-3)


def test_as_spacetime(compact_star):
    assert isinstance(as_spacetime(compact_star, Omega=0.01), HartleThorneSpacetime)
    assert isinstance(as_spacetime(compact_star, frequency=200.0), HartleThorneSpacetime)
    assert isinstance(as_spacetime(compact_star), TOVSpacetime)
    assert isinstance(as_spacetime(UniformDensityStellarModel(3.0)), TOVSpacetime)
    kerr = Kerr(1.0, 0.5)
    assert as_spacetime(kerr) is kerr
    with pytest.raises(ValueError):
        as_spacetime(UniformDensityStellarModel(3.0), Omega=0.01)
    with pytest.raises(TypeError):
        as_spacetime(3.0)


# ---------------------------------------------------------------------------
# Initial conditions
# ---------------------------------------------------------------------------

def test_frames_and_tangent_vectors(compact_star):
    spacetime = HartleThorneSpacetime(compact_star, kepler(compact_star, 0.3))
    x = [0.0, 0.7 * compact_star.R, 1.2, 0.4]
    g = spacetime.metric(x)
    for observer in ("normal", "static", [1.0, 0.0, 0.0, 0.05]):
        frame = orthonormal_frame(spacetime, x, observer)
        np.testing.assert_allclose(frame @ g @ frame.T, np.diag([-1.0, 1.0, 1.0, 1.0]), atol=1e-12)
        assert frame[0, 0] > 0
    zamo = observer_velocity(spacetime, x)
    assert (g @ zamo)[3] == pytest.approx(0.0, abs=1e-14)                  # zero angular momentum
    direction = [0.3, -0.2, 0.9]
    null = tangent_vector(spacetime, x, direction, "null", energy=2.0)
    assert norm(spacetime, x, null) == pytest.approx(0, abs=1e-12)
    for kind, speed, value in (("timelike", 0.0, -1.0), ("timelike", 0.6, -1.0),
                               ("spacelike", None, 1.0), ("spacelike", 2.5, 1.0)):
        u = tangent_vector(spacetime, x, direction, kind, speed=speed)
        assert norm(spacetime, x, u) == pytest.approx(value)
        assert kind_of(spacetime, x, u) == kind
    # the energy measured by the observer, and the speed
    k = tangent_vector(spacetime, x, direction, "null", energy=2.0)
    assert -(g @ k) @ zamo == pytest.approx(2.0)
    u = tangent_vector(spacetime, x, direction, "timelike", speed=0.6)
    assert -(g @ u) @ zamo == pytest.approx(1.0 / np.sqrt(1.0 - 0.36))
    for kind, speed in (("timelike", 1.0), ("null", 0.5), ("spacelike", 0.9)):
        with pytest.raises(ValueError):
            tangent_vector(spacetime, x, direction, kind, speed=speed)


def test_tangent_from_momenta():
    spacetime = Kerr(1.0, 0.6)
    x = [0.0, 7.0, 1.0, 0.0]
    for kind in ("timelike", "null", "spacelike"):
        for sign in (1, -1):
            u = tangent_from_momenta(spacetime, x, {"t": -0.97, "phi": 2.5, "theta": 0.4}, kind, sign=sign)
            p = spacetime.metric(x) @ u
            np.testing.assert_allclose(p[[0, 2, 3]], [-0.97, 0.4, 2.5], rtol=1e-13)
            assert np.sign(u[1]) == sign
            assert norm(spacetime, x, u) == pytest.approx({"timelike": -1, "null": 0, "spacelike": 1}[kind], abs=1e-12)
    with pytest.raises(ValueError, match="forbidden"):
        tangent_from_momenta(spacetime, x, {"t": -0.1, "phi": 20.0}, "null")


# ---------------------------------------------------------------------------
# Geodesics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind,speed", [("timelike", 0.5), ("null", None), ("spacelike", 3.0)])
def test_straight_lines_in_flat_spacetime(kind, speed):
    spacetime = Minkowski()
    x0 = [0.0, 5.0, 1.0, 0.3]
    u0 = tangent_vector(spacetime, x0, [0.3, -0.5, 0.8], kind, speed=speed)
    geodesic = solve_geodesic(spacetime, x0, u0, 20.0)
    assert geodesic.status == "affine_end" and geodesic.kind == kind
    for coordinate in np.column_stack([geodesic.t, geodesic.cartesian()]).T:
        fit = np.polyfit(geodesic.affine, coordinate, 1)
        assert np.max(np.abs(np.polyval(fit, geodesic.affine) - coordinate)) < 1e-8
    velocity = np.polyfit(geodesic.affine, geodesic.cartesian(), 1)[0]
    speed_measured = np.linalg.norm(velocity) / np.polyfit(geodesic.affine, geodesic.t, 1)[0]
    assert speed_measured == pytest.approx(1.0 if speed is None else speed)


def test_kind_is_inferred_or_checked():
    spacetime = Schwarzschild(1.0)
    x0 = [0.0, 10.0, EQUATOR, 0.0]
    u0 = 3.0 * tangent_vector(spacetime, x0, [1.0, 0.0, 0.0], "timelike", speed=0.2)
    geodesic = solve_geodesic(spacetime, x0, u0, 1.0)
    assert geodesic.kind == "timelike"
    assert np.max(np.abs(geodesic.constraint)) < 1e-10                     # rescaled to unit norm
    with pytest.raises(ValueError, match="not null"):
        solve_geodesic(spacetime, x0, u0, 1.0, kind="null")
    with pytest.raises(ValueError):
        solve_geodesic(spacetime, x0, u0, 1.0, kind="lightlike")


def test_circular_orbit_in_schwarzschild():
    M, r = 1.0, 10.0
    spacetime = Schwarzschild(M)
    x0 = [0.0, r, EQUATOR, 0.0]
    Omega = np.sqrt(M / r**3)
    # the static observer sees speed r Omega / sqrt(1 - 2M/r)
    u0 = tangent_vector(spacetime, x0, [0.0, 0.0, 1.0], "timelike", speed=r * Omega / np.sqrt(1 - 2 * M / r),
                        observer="static")
    period = 2 * np.pi / Omega * np.sqrt(1 - 3 * M / r)                     # in proper time
    geodesic = solve_geodesic(spacetime, x0, u0, 3 * period)
    assert np.max(np.abs(geodesic.r - r)) < 1e-9
    np.testing.assert_allclose(geodesic.phi, Omega * geodesic.t, atol=1e-9)
    assert geodesic.phi[-1] == pytest.approx(6 * np.pi)
    assert geodesic.energy == pytest.approx((1 - 2 * M / r) / np.sqrt(1 - 3 * M / r))
    assert geodesic.angular_momentum == pytest.approx(np.sqrt(M * r) / np.sqrt(1 - 3 * M / r))


def test_radial_infall_proper_time():
    """Dropped from rest at r0: r = r0 (1 + cos eta) / 2, tau = sqrt(r0^3 / 8M) (eta + sin eta)."""
    M, r0, r1 = 1.0, 10.0, 4.0
    spacetime = Schwarzschild(M)

    def reached(affine, x, u):
        return x[1] - r1
    reached.terminal = True

    x0 = [0.0, r0, 1.0, 0.0]
    geodesic = solve_geodesic(spacetime, x0, tangent_vector(spacetime, x0, kind="timelike"), 100.0,
                              events=[reached])
    eta = np.arccos(2 * r1 / r0 - 1)
    assert geodesic.status == "reached"
    assert geodesic.affine[-1] == pytest.approx(np.sqrt(r0**3 / (8 * M)) * (eta + np.sin(eta)), rel=1e-9)
    # it falls through the horizon in finite proper time: the solver stops just outside it
    geodesic = solve_geodesic(spacetime, x0, tangent_vector(spacetime, x0, kind="timelike"), 100.0)
    assert geodesic.status == "r_min" and geodesic.r[-1] == pytest.approx(2 * M, rel=1e-5)


@pytest.mark.parametrize("spacetime,r0", [(Schwarzschild(1.0), 3.0),
                                          (TOVSpacetime(UniformDensityStellarModel(2.5)), 1.0)],
                         ids=["schwarzschild", "uniform density"])
def test_spacelike_radial_geodesic_measures_proper_distance(spacetime, r0):
    """A radial geodesic orthogonal to the static observers stays at t = const; its length is int e^lam dr."""
    r1 = 8.0

    def reached(affine, x, u):
        return x[1] - r1
    reached.terminal = True

    x0 = [0.0, r0, EQUATOR, 0.0]
    geodesic = solve_geodesic(spacetime, x0, tangent_vector(spacetime, x0, [1.0, 0.0, 0.0], "spacelike"), 100.0,
                              events=[reached])
    assert geodesic.kind == "spacelike" and geodesic.status == "reached"
    assert np.max(np.abs(geodesic.t)) < 1e-12
    if spacetime.horizon:
        length = scipy.integrate.quad(lambda r: 1 / np.sqrt(1 - 2 / r), r0, r1, epsabs=0, epsrel=1e-12)[0]
    else:
        # crosses the surface of the star, where dlam/dr jumps
        assert geodesic.events["breakpoint"]["x"][:, 1] == pytest.approx([2.5])
        lam = UniformDensityStellarModel(2.5).lam_of_r
        length = sum(scipy.integrate.quad(lambda r: np.exp(lam(r)), a, b, epsabs=0, epsrel=1e-12)[0]
                     for a, b in ((r0, 2.5), (2.5, r1)))
    assert geodesic.affine[-1] == pytest.approx(length, rel=1e-8)


def test_light_deflection_in_schwarzschild():
    """Total change of phi along a ray from r_s back to r_s, against the orbit integral."""
    M, b, r_s = 1.0, 20.0, 1000.0
    spacetime = Schwarzschild(M)
    x0 = [0.0, r_s, EQUATOR, 0.0]
    u0 = tangent_from_momenta(spacetime, x0, {"t": -1.0, "phi": b}, "null", sign=-1)
    geodesic = solve_geodesic(spacetime, x0, u0, 1e5, r_max=r_s)
    assert geodesic.status == "r_max"

    # (du/dphi)^2 = 1/b^2 - u^2 + 2M u^3 = (u_turn - u) Q(u), u = 1/r
    u_turn = scipy.optimize.brentq(lambda u: 1 / b**2 - u**2 + 2 * M * u**3, 0.5 / b, 1 / (3 * M))
    B = 2 * M * u_turn - 1

    def Q(u):
        return -(2 * M * u**2 + B * u + B * u_turn)

    phi = 2 * scipy.integrate.quad(lambda u: 1 / np.sqrt(Q(u)), 1 / r_s, u_turn,
                                   weight="alg", wvar=(0, -0.5), epsabs=0, epsrel=1e-12)[0]
    assert geodesic.phi[-1] == pytest.approx(phi, rel=1e-9)


def test_kerr_constants_of_motion_and_reversibility():
    """A generic bound orbit: E and L exactly, the Carter constant and the norm to integration accuracy."""
    a = 0.9
    spacetime = Kerr(1.0, a)
    x0 = [0.0, 10.0, 1.0, 0.0]
    u0 = tangent_vector(spacetime, x0, [0.2, 0.5, 1.0], "timelike", speed=0.36)
    geodesic = solve_geodesic(spacetime, x0, u0, 2000.0)
    assert geodesic.status == "affine_end"
    assert np.all(geodesic.p[:, 0] == geodesic.p[0, 0]) and np.all(geodesic.p[:, 3] == geodesic.p[0, 3])
    E, L = geodesic.energy, geodesic.angular_momentum
    carter = (geodesic.p[:, 2]**2
              + np.cos(geodesic.theta)**2 * (a * a * (1 - E * E) + L * L / np.sin(geodesic.theta)**2))
    assert np.ptp(carter) < 1e-8 * carter[0]
    assert np.max(np.abs(geodesic.constraint)) < 1e-9
    assert np.ptp(geodesic.r) > 1.0 and np.ptp(geodesic.theta) > 0.5     # a generic orbit
    back = solve_geodesic(spacetime, geodesic.x[-1], geodesic.u[-1], -2000.0)
    np.testing.assert_allclose(back.x[-1], x0, atol=1e-6)


def test_any_metric_function():
    """FunctionSpacetime, objects with a metric method and bare functions give the same geodesics."""
    exact = Schwarzschild(1.0)

    class Duck:
        killing = (0, 3)
        mass, horizon = 1.0, 2.0

        def metric(self, x):
            return exact.metric(x)

    class DuckWithDerivatives(Duck):
        def metric_and_derivatives(self, x):
            return exact.metric_and_derivatives(x)

    x0 = [0.0, 8.0, 1.2, 0.0]
    u0 = tangent_vector(exact, x0, [0.1, 0.3, 1.0], "timelike", speed=0.42)
    reference = solve_geodesic(exact, x0, u0, 300.0, dense_output=True)
    for spacetime in (FunctionSpacetime(exact.metric, killing=(0, 3)), Duck(), DuckWithDerivatives(), exact.metric):
        geodesic = solve_geodesic(spacetime, x0, u0, 300.0)
        assert geodesic.status == "affine_end"
        np.testing.assert_allclose(geodesic.x[-1], reference(300.0)[0], rtol=1e-6)


def test_dense_output():
    spacetime = Kerr(1.0, 0.5)
    x0 = [0.0, 9.0, 1.3, 0.0]
    geodesic = solve_geodesic(spacetime, x0, tangent_vector(spacetime, x0, [0, 0.3, 1], "timelike", speed=0.35),
                              50.0, dense_output=True)
    x, p = geodesic(geodesic.affine[5])
    np.testing.assert_allclose(x, geodesic.x[5], rtol=1e-12)
    assert geodesic(np.linspace(0, 50, 7))[0].shape == (7, 4)


def test_trapped_photon_crosses_the_surface_of_a_uniform_density_star():
    """Turning points are the roots of U(r) = 1/b^2, also when the ray crosses the density jump at R."""
    model = UniformDensityStellarModel(2.3)
    spacetime = TOVSpacetime(model)
    r_stable = scipy.optimize.minimize_scalar(spacetime.optical_potential, bounds=(0.3, 2.0), method="bounded").x
    b = 0.9 * np.sqrt(27.0) + 0.1 / np.sqrt(spacetime.optical_potential(r_stable))   # near the barrier top
    x0 = [0.0, r_stable, EQUATOR, 0.0]

    def turning_point(affine, x, u):
        return u[1]

    # A turning point is off by (norm error) / U'(r): at the default tolerance the drift in the norm
    # over these 16 orbits, deep in the star's potential well, moves the outer ones by ~1e-8.
    geodesic = solve_geodesic(spacetime, x0, tangent_from_momenta(spacetime, x0, {"t": -1, "phi": b}), 40.0,
                              events=[turning_point], rtol=1e-12, atol=1e-14)
    turns = geodesic.events["turning_point"]["x"][:, 1]
    inner = scipy.optimize.brentq(lambda r: spacetime.optical_potential(r) - b**-2, 0.05, r_stable)
    outer = scipy.optimize.brentq(lambda r: spacetime.optical_potential(r) - b**-2, r_stable, 3.0)
    assert outer > model.R and len(turns) > 10
    np.testing.assert_allclose(turns[turns < r_stable], inner, rtol=1e-8)
    np.testing.assert_allclose(turns[turns > r_stable], outer, rtol=1e-8)
    assert len(geodesic.events["breakpoint"]["affine"]) >= len(turns) - 1  # in and out at each outer turn
    assert np.max(np.abs(geodesic.constraint)) < 1e-8 * geodesic.u[0, 0]**2


def test_frame_dragging_of_a_zero_angular_momentum_photon(compact_star):
    """A photon with p_phi = 0 rotates at dphi/dt = omega(r), inside and outside the star."""
    spacetime = HartleThorneSpacetime(compact_star, kepler(compact_star, 0.2))
    x0 = [0.0, 0.3 * compact_star.R, EQUATOR, 0.0]
    geodesic = solve_geodesic(spacetime, x0, tangent_vector(spacetime, x0, [1.0, 0.0, 0.0]), 1e4,
                              r_max=4 * compact_star.R)
    assert geodesic.status == "r_max" and abs(geodesic.angular_momentum) < 1e-15
    omega = np.array([spacetime.perturbations(r)[0] for r in geodesic.r])
    np.testing.assert_allclose(geodesic.u[:, 3] / geodesic.u[:, 0], omega, rtol=1e-9)
    assert np.all(np.diff(geodesic.phi) > 0)


def test_ray_through_a_rotating_star(polytrope_star):
    """
    Off the equator, in through the surface and out again: E and L exact, the norm to the tolerance.
    (A smooth EOS: where the sound speed jumps, as at the edge of compact_star's causal core, the
    metric has a kink inside the star and the norm is only kept to ~1e-8.)
    """
    spacetime = HartleThorneSpacetime(polytrope_star, kepler(polytrope_star, 0.3))
    R = polytrope_star.R
    x0 = [0.0, 4 * R, 0.8, 0.0]
    u0 = tangent_vector(spacetime, x0, [-1.0, 0.05, 0.08], "null")
    geodesic = solve_geodesic(spacetime, x0, u0, 1e4, r_max=5 * R, dense_output=True)
    assert geodesic.status == "r_max"
    assert np.min(geodesic.r) < 0.5 * R and len(geodesic.events["breakpoint"]["affine"]) == 2
    assert np.all(geodesic.p[:, [0, 3]] == geodesic.p[0, [0, 3]])
    scale = np.max(np.abs(geodesic.u[:, 0] * geodesic.p[:, 0]))
    assert np.max(np.abs(geodesic.constraint)) < 1e-9 * scale
    assert np.ptp(geodesic.theta) > 0.3
    # The crossings themselves add nothing to the norm: the restart on the surface is integrated,
    # not interpolated across the jump in the metric derivatives, and the steps that touch the
    # surface see the metric from their own side.  Without that, |jump| was up to ~1e-9.
    on_surface = np.flatnonzero(np.abs(geodesic.r / R - 1) < 1e-12)
    assert len(on_surface) == 2
    jumps = geodesic.constraint[on_surface + 1] - geodesic.constraint[on_surface - 1]
    assert np.max(np.abs(jumps)) < 1e-12 * scale
    x, p = geodesic(geodesic.affine[on_surface])
    np.testing.assert_allclose(np.hstack((x, p)), np.hstack((geodesic.x, geodesic.p))[on_surface], rtol=1e-14)
