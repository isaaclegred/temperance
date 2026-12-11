"""
Spacetimes for the geodesic solver (geodesics.py).

A spacetime is anything that gives the metric g_{mu nu}(x) and its first
derivatives at a point x of its coordinate chart.  The geodesic solver calls

    metric_and_derivatives(x) -> (g, dg),   g[mu, nu],  dg[alpha, mu, nu] = d g_{mu nu} / d x^alpha

and reads a few optional attributes (below).  Subclasses of Spacetime only
have to provide ``metric(x)``; the base class then takes the derivatives by
finite differences, which the spacetimes here replace with exact ones.
as_spacetime turns other objects into spacetimes: a bare metric function, an
object with a ``metric(x)`` method, or one of temperance's stellar models.

Every spacetime here uses coordinates (t, r, theta, phi), the radial and
polar helpers of geodesics.py assume that ordering, and lengths are in
units of the mass scale (G = c = 1; Msun = 1 for temperance's stellar
models).

Spacetimes
----------
Minkowski()                     flat, in spherical coordinates
Schwarzschild(M)
Kerr(M, a)                      Boyer-Lindquist coordinates
TOVSpacetime(model)             a static, spherical star: any relativistic
                                model of stellar_models (TOV, uniform density,
                                Tolman VII, prescribed e(r)), Schwarzschild outside
HartleThorneSpacetime(star, Omega=..., frequency=...)
                                a slowly rotating RotatingNeutronStar, to O(Omega^2)
HartleThorneExterior(M, J, Q)   the vacuum Hartle-Thorne metric
FunctionSpacetime(metric, derivatives=None, ...)
                                any metric given as a function

Attributes read by the geodesic solver (Spacetime defaults in brackets)
----------------------------------------------------------------------
coordinates   names of the coordinates [("t", "r", "theta", "phi")]
killing       indices of the coordinates the metric does not depend on; the
              momenta conjugate to them are conserved, e.g. the energy
              E = -p_t and angular momentum L = p_phi [()]
mass          total mass, for default scales [None]
horizon       radius of an event horizon [None]
breakpoints   radii where the metric derivatives jump (a stellar surface
              with a density jump); the solver restarts there instead of
              stepping across [()]
radius(x)     the radial coordinate [x[1]]
"""

from __future__ import annotations

import numpy as np
import scipy.interpolate

from .solve_relativistic import (HARTLE_THORNE_COLUMNS, hartle_thorne_quadrupole_exterior,
                                 hartle_thorne_quadrupole_rhs)
from ..utilities.units import OMEGA_TO_HZ

SPHERICAL = ("t", "r", "theta", "phi")


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------

class Spacetime:
    """
    Base class: a metric on a 4-dimensional coordinate chart.

    Subclasses implement ``metric(x)`` (a 4 x 4 array) and, ideally,
    ``metric_and_derivatives(x)`` with exact derivatives.  The default
    derivatives are fourth-order central differences with step
    ``fd_step * max(1, |x^alpha|)`` (skipping the Killing coordinates).
    """

    coordinates = SPHERICAL
    killing: tuple = ()
    mass: float | None = None
    horizon: float | None = None
    breakpoints: tuple = ()
    fd_step = 1e-3

    def metric(self, x) -> np.ndarray:
        """g_{mu nu} at x."""
        raise NotImplementedError

    def metric_derivatives(self, x) -> np.ndarray:
        """dg[alpha, mu, nu] = d g_{mu nu} / d x^alpha at x (finite differences)."""
        x = np.asarray(x, dtype=float)
        dg = np.zeros((4, 4, 4))
        for alpha in range(4):
            if alpha in self.killing:
                continue
            step = np.zeros(4)
            step[alpha] = self.fd_step * max(1.0, abs(x[alpha]))
            dg[alpha] = (8.0 * (self.metric(x + step) - self.metric(x - step))
                         - (self.metric(x + 2 * step) - self.metric(x - 2 * step))) / (12.0 * step[alpha])
        return dg

    def metric_and_derivatives(self, x):
        """(g, dg) at x; see metric and metric_derivatives."""
        return self.metric(x), self.metric_derivatives(x)

    def inverse_metric(self, x) -> np.ndarray:
        """g^{mu nu} at x."""
        return np.linalg.inv(self.metric(x))

    def radius(self, x) -> float:
        """The radial coordinate of x."""
        return x[1]


class FunctionSpacetime(Spacetime):
    """
    A spacetime from functions: ``metric(x)`` and, optionally,
    ``derivatives(x)`` (dg[alpha, mu, nu]; finite differences if omitted).
    The keyword arguments set the attributes of Spacetime.
    """

    def __init__(self, metric, derivatives=None, *, coordinates=SPHERICAL, killing=(), mass=None,
                 horizon=None, breakpoints=(), fd_step=1e-3):
        self._metric, self._derivatives = metric, derivatives
        self.coordinates, self.killing = tuple(coordinates), tuple(killing)
        self.mass, self.horizon, self.breakpoints = mass, horizon, tuple(breakpoints)
        self.fd_step = fd_step

    def metric(self, x):
        return np.asarray(self._metric(np.asarray(x, dtype=float)), dtype=float)

    def metric_derivatives(self, x):
        if self._derivatives is None:
            return super().metric_derivatives(x)
        return np.asarray(self._derivatives(np.asarray(x, dtype=float)), dtype=float)


def as_spacetime(obj, *, Omega=None, frequency=None) -> Spacetime:
    """
    A Spacetime from ``obj``:

    - a Spacetime is returned as it is;
    - a RotatingNeutronStar gives its HartleThorneSpacetime at the spin
      ``Omega`` (1/Msun) or ``frequency`` (Hz), or with neither the
      non-rotating star (TOVSpacetime);
    - any other relativistic stellar model (anything with nu_of_r, mass,
      pressure and energy_density accessors) gives its TOVSpacetime;
    - an object with a ``metric(x)`` method is wrapped in a
      FunctionSpacetime, using its ``metric_derivatives`` (or
      ``metric_and_derivatives``) and the Spacetime attributes (killing,
      mass, horizon, breakpoints, coordinates) when it has them;
    - a callable is taken to be the metric function.
    """
    spin = Omega is not None or frequency is not None
    if isinstance(obj, Spacetime):
        if spin:
            raise ValueError("a spin only applies to a RotatingNeutronStar")
        return obj
    if hasattr(obj, "frame_dragging") and hasattr(obj, "hartle_thorne_solution"):
        return HartleThorneSpacetime(obj, Omega, frequency=frequency) if spin else TOVSpacetime(obj)
    if spin:
        raise ValueError("a spin only applies to a RotatingNeutronStar")
    if all(hasattr(obj, name) for name in ("nu_of_r", "mass", "pressure", "energy_density")):
        return TOVSpacetime(obj)
    if hasattr(obj, "metric"):
        derivatives = getattr(obj, "metric_derivatives", None)
        if derivatives is None and hasattr(obj, "metric_and_derivatives"):
            derivatives = lambda x: obj.metric_and_derivatives(x)[1]
        return FunctionSpacetime(obj.metric, derivatives,
                                 **{name: getattr(obj, name) for name in
                                    ("coordinates", "killing", "mass", "horizon", "breakpoints")
                                    if hasattr(obj, name)})
    if callable(obj):
        return FunctionSpacetime(obj)
    raise TypeError(f"cannot make a spacetime from {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Static, spherically symmetric spacetimes
# ---------------------------------------------------------------------------

class StaticSphericalSpacetime(Spacetime):
    """
    ds^2 = -e^{2 nu(r)} dt^2 + e^{2 lam(r)} dr^2 + r^2 (dtheta^2 + sin^2 theta dphi^2).

    Subclasses implement ``potentials(r) -> (nu, dnu/dr, lam, dlam/dr)``.
    """

    killing = (0, 3)

    def potentials(self, r):
        raise NotImplementedError

    def metric_and_derivatives(self, x):
        r, theta = float(x[1]), float(x[2])
        nu, dnu, lam, dlam = self.potentials(r)
        sin, cos = np.sin(theta), np.cos(theta)
        e2nu, e2lam = np.exp(2.0 * nu), np.exp(2.0 * lam)
        g = np.diag([-e2nu, e2lam, r * r, r * r * sin * sin])
        dg = np.zeros((4, 4, 4))
        dg[1] = np.diag([-2.0 * dnu * e2nu, 2.0 * dlam * e2lam, 2.0 * r, 2.0 * r * sin * sin])
        dg[2, 3, 3] = 2.0 * r * r * sin * cos
        return g, dg

    def metric(self, x):
        return self.metric_and_derivatives(x)[0]

    def metric_derivatives(self, x):
        return self.metric_and_derivatives(x)[1]

    def inverse_metric(self, x):
        return np.diag(1.0 / np.diag(self.metric(x)))

    def optical_potential(self, r):
        """e^{2 nu} / r^2, whose extrema are the circular null orbits."""
        return float(np.exp(2.0 * self.potentials(float(r))[0])) / r**2


class Minkowski(StaticSphericalSpacetime):
    """Flat spacetime in spherical coordinates."""

    def potentials(self, r):
        return 0.0, 0.0, 0.0, 0.0


def _schwarzschild_potentials(r, M):
    f = 1.0 - 2.0 * M / r
    nu = 0.5 * np.log(f)
    dnu = M / (r * r * f)
    return nu, dnu, -nu, -dnu


class Schwarzschild(StaticSphericalSpacetime):
    """Schwarzschild, in Schwarzschild coordinates."""

    def __init__(self, M: float = 1.0):
        self.mass = float(M)
        self.horizon = 2.0 * self.mass

    def potentials(self, r):
        return _schwarzschild_potentials(r, self.mass)


class _Profiles:
    """
    Smooth radial profiles of a star, evaluated together: values and first
    derivatives at a scalar r.

    Even functions of r are quintic interpolating splines in s = r^2,
    f = F(r^2), and odd ones are r F(r^2), so the profiles are analytic at
    the centre and the metric is C^4 (the geodesic equations smooth enough
    for high-order integrators to keep their accuracy).  A first grid point
    much closer to the centre than the next (the off-centre starting point of
    the TOV solvers, which carries the central values) is dropped.
    """

    DEGREE = 5

    def __init__(self, r, columns: dict, odd=()):
        r = np.asarray(r, dtype=float)
        keep = r > 0.0
        r = r[keep]
        increasing = np.concatenate([[True], np.diff(r) > 0.0])
        r = r[increasing]
        start = 1 if len(r) > 2 and r[0] < 0.25 * r[1] else 0
        r = r[start:]
        self.names = tuple(columns)
        self.odd = np.array([name in odd for name in self.names])
        pieces = []
        for name in self.names:
            values = np.asarray(columns[name], dtype=float)[keep][increasing][start:]
            spline = scipy.interpolate.make_interp_spline(r * r, values / r if name in odd else values,
                                                          k=self.DEGREE)
            pieces.append(scipy.interpolate.PPoly.from_spline(spline))
        x = pieces[0].x
        intervals = np.diff(x) > 0.0                    # drop the repeated end knots
        self.x = np.concatenate([x[:-1][intervals], x[-1:]])
        self.c = np.stack([piece.c[:, intervals] for piece in pieces], axis=-1)   # (6, intervals, functions)
        self._powers = np.arange(self.DEGREE, -1, -1)
        self.dc = self.c[:-1] * self._powers[:-1, None, None]

    def __call__(self, r):
        s = r * r
        i = min(max(int(np.searchsorted(self.x, s, side="right")) - 1, 0), len(self.x) - 2)
        powers = (s - self.x[i]) ** self._powers
        F, dF = powers @ self.c[:, i], powers[1:] @ self.dc[:, i]
        return np.where(self.odd, r * F, F), np.where(self.odd, F + 2.0 * s * dF, 2.0 * r * dF)


def _static_profiles(model) -> dict:
    """nu and lam = -ln(1 - 2m/r) / 2 on the model's grid."""
    r = np.asarray(model.r, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(r > 0.0, -0.5 * np.log(1.0 - 2.0 * np.asarray(model.mass(r), dtype=float) / r), 0.0)
    return {"nu": np.asarray(model.nu_of_r(r), dtype=float), "lam": lam}


class TOVSpacetime(StaticSphericalSpacetime):
    """
    The spacetime of a static, spherical star, from any relativistic model
    of stellar_models (RelativisticStellarModel, RotatingNeutronStar's
    background, UniformDensityStellarModel, TolmanVIIStellarModel,
    PrescribedDensityStellarModel), or anything with the same accessors
    (r, R, M, mass(r), pressure(r), energy_density(r), nu_of_r(r)).

    Inside the star nu and lam are quintic splines in r^2 of the profile
    (see _Profiles), so the metric is smooth and its derivatives are those
    of the interpolant: the Hamiltonian is conserved along geodesics to the
    integration tolerance.  Outside it is Schwarzschild with the star's
    mass.  The surface is a breakpoint: dlam/dr jumps there when e(R) > 0.

    The accuracy is bounded by the profile's: by the precision of the
    structure solve (RelativisticStellarModel's profiles are noisy at
    ~1e-8, RotatingNeutronStar's are integrated to 1e-10), and by kinks
    inside the star, e.g. where the sound speed jumps at a boundary between
    EOS segments (de/dr, hence d^2 lam/dr^2, jumps), which the spline
    smooths over a few grid cells.  Along a ray through such a star g(u, u)
    is then held to ~1e-8 of its terms rather than to the tolerance.
    """

    def __init__(self, model):
        self.model = model
        self.mass, self.surface_radius = float(model.M), float(model.R)
        self.breakpoints = (self.surface_radius,)
        self._interior = _Profiles(model.r, _static_profiles(model))

    def potentials(self, r):
        if r > self.surface_radius:
            return _schwarzschild_potentials(r, self.mass)
        (nu, lam), (dnu, dlam) = self._interior(r)
        return nu, dnu, lam, dlam


# ---------------------------------------------------------------------------
# Kerr
# ---------------------------------------------------------------------------

class Kerr(Spacetime):
    """Kerr, in Boyer-Lindquist coordinates; a > 0 rotates towards +phi."""

    killing = (0, 3)

    def __init__(self, M: float = 1.0, a: float = 0.0):
        if abs(a) > M:
            raise ValueError("|a| > M is a naked singularity")
        self.mass, self.a = float(M), float(a)
        self.horizon = self.mass + np.sqrt(self.mass**2 - self.a**2)

    def metric_and_derivatives(self, x):
        M, a = self.mass, self.a
        r, theta = float(x[1]), float(x[2])
        s, c = np.sin(theta), np.cos(theta)
        s2 = s * s
        Sigma, Delta = r * r + a * a * c * c, r * r - 2.0 * M * r + a * a
        dSigma = (2.0 * r, -2.0 * a * a * s * c)                       # d/dr, d/dtheta
        dDelta = (2.0 * r - 2.0 * M, 0.0)
        g = np.zeros((4, 4))
        g[0, 0] = -1.0 + 2.0 * M * r / Sigma
        g[0, 3] = g[3, 0] = -2.0 * M * a * r * s2 / Sigma
        g[1, 1] = Sigma / Delta
        g[2, 2] = Sigma
        g[3, 3] = (r * r + a * a) * s2 + 2.0 * M * a * a * r * s2 * s2 / Sigma
        dg = np.zeros((4, 4, 4))
        d_r_over_Sigma = ((Sigma - r * dSigma[0]) / Sigma**2, -r * dSigma[1] / Sigma**2)
        d_s2 = (0.0, 2.0 * s * c)
        for k, alpha in enumerate((1, 2)):
            dg[alpha, 0, 0] = 2.0 * M * d_r_over_Sigma[k]
            dg[alpha, 0, 3] = dg[alpha, 3, 0] = -2.0 * M * a * (d_r_over_Sigma[k] * s2 + r / Sigma * d_s2[k])
            dg[alpha, 1, 1] = (dSigma[k] * Delta - Sigma * dDelta[k]) / Delta**2
            dg[alpha, 2, 2] = dSigma[k]
            dg[alpha, 3, 3] = ((2.0 * r if k == 0 else 0.0) * s2 + (r * r + a * a) * d_s2[k]
                               + 2.0 * M * a * a * (d_r_over_Sigma[k] * s2 * s2 + r / Sigma * 2.0 * s2 * d_s2[k]))
        return g, dg

    def metric(self, x):
        return self.metric_and_derivatives(x)[0]

    def metric_derivatives(self, x):
        return self.metric_and_derivatives(x)[1]


# ---------------------------------------------------------------------------
# Hartle-Thorne
# ---------------------------------------------------------------------------

def _hartle_thorne_metric(r, theta, nu, dnu, lam, dlam, perturbations):
    """
    The Hartle (1967) metric, in his form

        ds^2 = -e^{2nu} (1 + 2h) dt^2 + e^{2lam} [1 + 2 mu e^{2lam} / r] dr^2
               + r^2 (1 + 2k) [dtheta^2 + sin^2 theta (dphi - omega dt)^2],

    with h = h0 + h2 P2(cos theta), mu = m0 + m2 P2, k = k2 P2 and
    e^{2lam} / r = 1 / (r - 2m) (Hartle's m-perturbation is mu).  It is
    accurate to O(Omega^2); the products k omega and k omega^2 it keeps are of
    higher order, and keep omega = -g_tphi / g_phiphi, the angular velocity of
    the zero-angular-momentum observers, exactly.  ``perturbations`` is
    (omega, h0, m0, h2, k2, m2) and their r-derivatives, in that order.
    """
    w, h0, m0, h2, k2, m2, dw, dh0, dm0, dh2, dk2, dm2 = perturbations
    s, c = np.sin(theta), np.cos(theta)
    s2, ds2 = s * s, 2.0 * s * c
    P2, dP2 = 1.5 * c * c - 0.5, -3.0 * s * c
    e2nu, e2lam = np.exp(2.0 * nu), np.exp(2.0 * lam)
    h, dh_r, dh_th = h0 + h2 * P2, dh0 + dh2 * P2, h2 * dP2
    mu, dmu_r, dmu_th = m0 + m2 * P2, dm0 + dm2 * P2, m2 * dP2
    k, dk_r, dk_th = k2 * P2, dk2 * P2, k2 * dP2
    q = r * r * (1.0 + 2.0 * k)                                      # g_thth
    dq_r, dq_th = 2.0 * r * (1.0 + 2.0 * k) + 2.0 * r * r * dk_r, 2.0 * r * r * dk_th
    gpp, dgpp_r, dgpp_th = q * s2, dq_r * s2, dq_th * s2 + q * ds2   # g_phph
    g = np.zeros((4, 4))
    dg = np.zeros((4, 4, 4))
    g[0, 0] = -e2nu * (1.0 + 2.0 * h) + w * w * gpp
    dg[1, 0, 0] = -e2nu * (2.0 * dnu * (1.0 + 2.0 * h) + 2.0 * dh_r) + 2.0 * w * dw * gpp + w * w * dgpp_r
    dg[2, 0, 0] = -2.0 * e2nu * dh_th + w * w * dgpp_th
    g[0, 3] = g[3, 0] = -w * gpp
    dg[1, 0, 3] = dg[1, 3, 0] = -(dw * gpp + w * dgpp_r)
    dg[2, 0, 3] = dg[2, 3, 0] = -w * dgpp_th
    e4lam_r = e2lam * e2lam / r
    g[1, 1] = e2lam + 2.0 * mu * e4lam_r
    dg[1, 1, 1] = 2.0 * dlam * e2lam + 2.0 * e4lam_r * (dmu_r + mu * (4.0 * dlam - 1.0 / r))
    dg[2, 1, 1] = 2.0 * dmu_th * e4lam_r
    g[2, 2], dg[1, 2, 2], dg[2, 2, 2] = q, dq_r, dq_th
    g[3, 3], dg[1, 3, 3], dg[2, 3, 3] = gpp, dgpp_r, dgpp_th
    return g, dg


def _hartle_thorne_exterior_perturbations(r, M, J, A, delta_M):
    """
    (omega, h0, m0, h2, k2, m2) and their r-derivatives outside the star
    (Hartle & Thorne 1968): omega = 2J/r^3,

        h0 = -delta_M / (r - 2M) + J^2 / (r^3 (r - 2M)),   m0 = delta_M - J^2 / r^3,
        m2 = (r - 2M) (-h2 + 6 J^2 / r^4),

    and h2, k2 from hartle_thorne_quadrupole_exterior (A from the quadrupole,
    Q = -J^2/M - 8/5 A M^3), their slopes from the l = 2 equations.
    """
    f = 1.0 - 2.0 * M / r
    w, dw = 2.0 * J / r**3, -6.0 * J / r**4
    h0 = (-delta_M + J * J / r**3) / (r - 2.0 * M)
    dh0 = delta_M / (r - 2.0 * M)**2 - J * J * (4.0 * r - 6.0 * M) / (r**4 * (r - 2.0 * M)**2)
    m0, dm0 = delta_M - J * J / r**3, 3.0 * J * J / r**4
    h2, k2 = hartle_thorne_quadrupole_exterior(r, M, J, A)
    dvarpi = -dw
    dh2, dk2 = hartle_thorne_quadrupole_rhs(h2, k2, r, M, 0.0, 0.0,
                                            m2_source=r**5 / 6.0 * f * dvarpi**2,
                                            h2_source=r**3 / 12.0 / f * dvarpi**2)
    bracket = -h2 + 6.0 * J * J / r**4
    m2 = (r - 2.0 * M) * bracket
    dm2 = bracket + (r - 2.0 * M) * (-dh2 - 24.0 * J * J / r**5)
    return tuple(float(v) for v in (w, h0, m0, h2, k2, m2, dw, dh0, dm0, dh2, dk2, dm2))


class HartleThorneExterior(Spacetime):
    """
    The vacuum Hartle-Thorne metric of mass M, angular momentum J and
    quadrupole moment Q (negative for an oblate body), to second order in
    the rotation; valid outside the body.  With Q = -J^2/M it is Kerr to
    O(a^2), in coordinates that differ from Boyer-Lindquist at O(a^2)
    (Hartle & Thorne 1968).

    The background is Schwarzschild with mass ``M`` and the l = 0
    perturbation carries ``delta_M``, so the total mass is M + delta_M
    (delta_M = 0 by default; HartleThorneSpacetime uses the star's
    non-rotating mass and its delta_M, to continue its interior).
    """

    killing = (0, 3)

    def __init__(self, M: float, J: float, Q: float, *, delta_M: float = 0.0):
        self.M0, self.J, self.Q, self.delta_M = float(M), float(J), float(Q), float(delta_M)
        self.mass = self.M0 + self.delta_M
        # not a horizon of the body's spacetime, but where this exterior metric is singular
        self.horizon = 2.0 * self.M0
        self.A = -5.0 / 8.0 * (self.Q + self.J**2 / self.M0) / self.M0**3

    def perturbations(self, r):
        """(omega, h0, m0, h2, k2, m2) and their r-derivatives at r."""
        return _hartle_thorne_exterior_perturbations(r, self.M0, self.J, self.A, self.delta_M)

    def metric_and_derivatives(self, x):
        r = float(x[1])
        nu, dnu, lam, dlam = _schwarzschild_potentials(r, self.M0)
        return _hartle_thorne_metric(r, float(x[2]), nu, dnu, lam, dlam, self.perturbations(r))

    def metric(self, x):
        return self.metric_and_derivatives(x)[0]

    def metric_derivatives(self, x):
        return self.metric_and_derivatives(x)[1]


class HartleThorneSpacetime(Spacetime):
    """
    The spacetime of a slowly, uniformly rotating star to O(Omega^2)
    (Hartle 1967; Hartle & Thorne 1968), from a RotatingNeutronStar at
    angular velocity ``Omega`` (1/Msun) or spin ``frequency`` (Hz).

    The metric is that of _hartle_thorne_metric.  Inside the star (r <= R,
    the non-rotating radius, in Hartle's coordinates):

    - nu and lam are those of the non-rotating star (TOVSpacetime);
    - omega = Omega - varpi;
    - h2, k2, m0 are the RotatingNeutronStar profiles;
    - h0 = gamma - p0* + r^2 e^{-2nu} varpi^2 / 3 (hydrostatic equilibrium
      of the l = 0 sector), the constant gamma making h0 continuous at R;
    - m2 = (r - 2m) [-h2 + (8 pi / 3) r^4 (e + p) e^{2lam} j^2 varpi^2
      + j^2 r^4 varpi'^2 / 6], j^2 = e^{-2(nu + lam)};

    the background and the perturbations are quintic splines in r^2 of the
    profiles (see _Profiles).  Outside the star it is HartleThorneExterior
    with the background mass M, J = I Omega, Q and delta_M of the star, so
    the metric is continuous at R (and C^1 when e(R) = 0); R is a
    breakpoint.

    The rotating star's surface is at r = R + xi(theta), within O(Omega^2) of
    R; the interior functions are used up to R and the exterior beyond,
    which is consistent at O(Omega^2) when the density vanishes at the
    surface.  Attributes: Omega, J, Q, delta_M, mass (= M + delta_M),
    surface_radius (R), background (the TOVSpacetime), exterior.
    """

    killing = (0, 3)

    def __init__(self, star, Omega: float | None = None, *, frequency: float | None = None):
        if (Omega is None) == (frequency is None):
            raise ValueError("give exactly one of Omega and frequency")
        self.star = star
        self.Omega = float(Omega if Omega is not None else frequency / OMEGA_TO_HZ)
        self.background = TOVSpacetime(star)
        M, R = float(star.M), float(star.R)
        self.surface_radius, self.breakpoints = R, (R,)
        self.J, self.Q = star.I * self.Omega, star.Q * self.Omega**2
        self.delta_M = star.delta_M * self.Omega**2
        self.mass = M + self.delta_M
        self.exterior = HartleThorneExterior(M, self.J, self.Q, delta_M=self.delta_M)

        columns = {**_static_profiles(star), **self.interior_profiles(star)}
        self._interior = _Profiles(star.r, columns, odd=("m0", "m2"))

    @staticmethod
    def interior_profiles(star) -> dict:
        """
        omega per Omega, and h0, m0, h2, k2, m2 per Omega^2, on the star's grid
        (see the class docstring).
        """
        r = np.asarray(star.r, dtype=float)
        M, R = float(star.M), float(star.R)
        nu, lam = np.asarray(star.nu, dtype=float), np.asarray(star.lam, dtype=float)
        e, p, m = (np.asarray(v, dtype=float) for v in (star.e, star.p, star.m))
        varpi = np.asarray(star.varpi, dtype=float)
        y = np.asarray(star.hartle_thorne_solution, dtype=float)[:, HARTLE_THORNE_COLUMNS.index("y")]
        dvarpi = y * varpi / r
        p0_tilde = np.asarray(star.p0) - r**2 * np.exp(-2.0 * nu) * varpi**2 / 3.0
        h0 = p0_tilde[-1] - star.m0[-1] / (R - 2.0 * M) - p0_tilde
        j2 = np.exp(-2.0 * (nu + lam))
        m2 = (r - 2.0 * m) * (-np.asarray(star.h2)
                              + 8.0 * np.pi / 3.0 * r**4 * (e + p) * np.exp(2.0 * lam) * j2 * varpi**2
                              + j2 * r**4 * dvarpi**2 / 6.0)
        return {"omega": np.asarray(star.frame_dragging, dtype=float), "h0": h0,
                "m0": np.asarray(star.m0, dtype=float), "h2": np.asarray(star.h2, dtype=float),
                "k2": np.asarray(star.k2, dtype=float), "m2": m2}

    def potentials(self, r):
        """Background (nu, dnu/dr, lam, dlam/dr) at r."""
        return self.background.potentials(r)

    def perturbations(self, r):
        """(omega, h0, m0, h2, k2, m2) and their r-derivatives at r, at this spin."""
        if r > self.surface_radius:
            return self.exterior.perturbations(r)
        values, slopes = self._interior(r)
        scale = np.array([self.Omega] + [self.Omega**2] * 5)
        return tuple(np.concatenate([values[2:] * scale, slopes[2:] * scale]))

    def metric_and_derivatives(self, x):
        r = float(x[1])
        if r > self.surface_radius:
            return self.exterior.metric_and_derivatives(x)
        values, slopes = self._interior(r)
        scale = np.array([self.Omega] + [self.Omega**2] * 5)
        perturbations = np.concatenate([values[2:] * scale, slopes[2:] * scale])
        return _hartle_thorne_metric(r, float(x[2]), values[0], slopes[0], values[1], slopes[1],
                                     perturbations)

    def metric(self, x):
        return self.metric_and_derivatives(x)[0]

    def metric_derivatives(self, x):
        return self.metric_and_derivatives(x)[1]
