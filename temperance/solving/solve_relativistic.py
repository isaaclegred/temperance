"""
Solve the Tolman-Oppenheimer-Volkoff equations using Lindblom's log-enthalpy
formulation (Lindblom 1992).

The independent variable is the log-enthalpy lnh = ln(h), which decreases
monotonically from the centre (lnh = lnh_c) to the surface (lnh → 0).
Integration is carried out in the variable -lnh so the solver always steps
in the positive direction.

State vector
------------
    u   = r^2            (avoids the r=0 singularity)
    v   = m(r) / r       (compactness proxy; C = v at the surface)
    eta = tidal Love number variable (logarithmic derivative of metric pert.)
    v_b = M_baryon / r   (baryon mass enclosed)

The TOV equations in this form are (Lindblom 1992, Eqs. 4-5):

    du/d(-lnh) =  2 (1-2v) / (4π p + v/u)
    dv/d(-lnh) =  (4π e - v/u) * (1-2v) / (4π p + v/u)

with the common factor  cf = (1-2v) / (4π p + v/u).

Slow rotation
-------------
hartle_thorne_solver integrates the same system together with the
Hartle (1967) / Hartle & Thorne (1968) perturbations of a slowly, uniformly
rotating star: the frame dragging at O(Omega) and the l = 0 and l = 2
sectors at O(Omega^2).  hartle_thorne_global_properties matches them to the
exterior to give the moment of inertia, the quadrupole moment and the
changes of mass and radius.  stellar_models.RotatingNeutronStar wraps both.

Sound speed
-----------
The tidal and rotational perturbations are static: they connect
neighbouring equilibrium stars, so the perturbed energy density follows the
background EoS.  Both solvers therefore use the equilibrium sound speed
eos.equilibrium_cs2_of_logenthalpy (dp/de along the EoS), not the adiabatic
eos.cs2_of_logenthalpy that the oscillation modes use; the two differ when
an EoS has an adiabatic index Gamma1 different from its equilibrium one.

Units
-----
All quantities in geometric units (G = c = 1).  Radii are in units where
1 solar mass = KM_PER_MSUN ≈ 1.4766 km (temperance.utilities.units).
"""

import os
import sys
import warnings

import numpy as np
import scipy.integrate
import pandas as pd
from scipy.special import hyp2f1

import matplotlib.pyplot as plt

try:
    from .analytic_eos import (
        xp, ode_solver, print_val,
        polytropic_eos, css_eos, interpolated_eos, piecewise_eos,
    )
    from ..utilities.units import KM_PER_MSUN, CGS_DENSITY_TO_GEOM, RHO_SAT_GEOM
except ImportError:
    # Allow direct script execution: add the inner temperance/ dir to sys.path.
    _inner = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    sys.path.insert(0, _inner)
    from solving.analytic_eos import (
        xp, ode_solver, print_val,
        polytropic_eos, css_eos, interpolated_eos, piecewise_eos,
    )
    from utilities.units import KM_PER_MSUN, CGS_DENSITY_TO_GEOM, RHO_SAT_GEOM

_EOS_TYPES = (interpolated_eos, polytropic_eos, css_eos, piecewise_eos)


def _wrap_eos(eos):
    """Return eos unchanged if already a known type, else wrap in interpolated_eos."""
    if not isinstance(eos, _EOS_TYPES):
        return interpolated_eos(eos)
    return eos


# ---------------------------------------------------------------------------
# Tidal deformability ODE
# ---------------------------------------------------------------------------

def lindblom_tidal_deformability_rhs(eta, u, du, v, e, p, one_over_cs2, ell=2):
    """
    RHS of the tidal Love-number ODE in Lindblom's log-enthalpy variables.

    The perturbation variable eta = d ln H / d ln r tracks the logarithmic
    gradient of the even-parity metric perturbation H.  Its equation of
    motion is (Hinderer 2008, adapted to Lindblom variables):

        deta/d(-lnh) = -prefactor * [eta(eta-1) + A*eta - B]

    where

        f        = 1 - 2v                             (metric factor)
        prefactor = du / (2u)                          (= d ln r / d(-lnh))
        A        = (2/f) * [1 - 3v - 2π u (e + 3p)]
        B        = (1/f) * [ℓ(ℓ+1) - 4π u (e+p) (3 + 1/cs²)]

    Parameters
    ----------
    eta : float
        Current value of the tidal variable.
    u : float
        r^2 at the current point.
    du : float
        d(r^2)/d(-lnh) at the current point.
    v : float
        m(r)/r at the current point.
    e : float
        Total energy density at the current point.
    p : float
        Pressure at the current point.
    one_over_cs2 : float
        Inverse equilibrium sound speed squared, de/dp along the EoS (not
        the adiabatic one; see the module docstring).
    ell : int
        Tidal harmonic (default 2 for quadrupole).

    Returns
    -------
    float
        deta / d(-lnh).
    """
    f = 1.0 - 2.0 * v
    prefactor = du / (2.0 * u)
    A = (2.0 / f) * (1.0 - 3.0 * v - 2.0 * xp.pi * u * (e + 3.0 * p))
    B = (1.0 / f) * (ell * (ell + 1) - 4.0 * xp.pi * u * (e + p) * (3.0 + one_over_cs2))
    return -prefactor * (eta * (eta - 1.0) + A * eta - B)


def _lindblom_derivatives(u, v, eta, v_b, p, e, cs2, rho, ell):
    """
    d/d(-lnh) of the Lindblom state [u, v, eta, v_b], and the common factor
    cf = (1-2v) / (4π p + v/u) (so that dr/d(-lnh) = cf / r).  cs2 is the
    equilibrium sound speed squared.
    """
    v_over_u = v / u
    cf = (1.0 - 2.0 * v) / (4.0 * xp.pi * p + v_over_u)

    du   = 2.0 * cf
    dv   = (4.0 * xp.pi * e - v_over_u) * cf
    deta = lindblom_tidal_deformability_rhs(eta, u, du, v, e, p, 1.0 / cs2, ell=ell)
    # Extra sqrt(1-2v) from the GR volume element for the baryon mass integral
    dv_b = (4.0 * xp.pi * rho / xp.sqrt(1.0 - 2.0 * v) - v_b / u) * cf
    return cf, xp.array([du, dv, deta, dv_b])


def _central_state(lnhc, eos):
    """
    Taylor-expanded [u, v] a step delta_lnh = 1e-5 lnh_c off the centre, and
    the central energy density and pressure.
    """
    initial_stepsize = xp.array(1e-5) * lnhc
    ec = eos.e_of_logenthalpy(xp.array([lnhc]))[0]
    pc = eos.p_of_logenthalpy(xp.array([lnhc]))[0]
    w_initial = pc / ec
    u0 = 6.0 / xp.sqrt(4.0 * xp.pi * ec) * initial_stepsize / (1.0 + 3.0 * w_initial)
    v0 = 2.0 * initial_stepsize / (1.0 + 3.0 * w_initial)
    return u0, v0, ec, pc


def _output_grid(lnhc, termination_lnh, points_to_solve_for, lnh_grid):
    """The -lnh values to report the solution at (see lindblom_solver)."""
    if lnh_grid is None:
        return xp.linspace(-lnhc, -termination_lnh, points_to_solve_for)
    lnh_grid = np.asarray(lnh_grid, dtype=float)
    if not np.isclose(lnh_grid[0], lnhc) or np.any(np.diff(lnh_grid) >= 0):
        raise ValueError("lnh_grid must decrease strictly from lnhc")
    return -lnh_grid


# ---------------------------------------------------------------------------
# Jumps in the energy density
# ---------------------------------------------------------------------------

#: A self-bound surface is reported when the jump term 4π R^3 e(R) / M it
#: would add to eta exceeds this (an ordinary crust gives about 1e-13).
SURFACE_JUMP_TOLERANCE = 1e-6


def energy_density_jumps(eos, lnhc, lnh_surface, R, M):
    """
    The places inside a star where the energy density jumps while the
    pressure and log-enthalpy are continuous: the first-order transitions
    of a piecewise_eos (its ``jumps``) between the centre and the surface,
    and the surface of a self-bound star (e(R) > 0, e.g. css_eos).

    Parameters
    ----------
    eos : EOS object
    lnhc, lnh_surface : float
        Central and surface (termination) log-enthalpy of the star.
    R, M : float
        Radius and mass of the star (geometric units).

    Returns
    -------
    list of dict
        One per jump, with keys ``where`` ("interior" or "surface"), ``lnh``,
        ``delta_e`` (energy density just inside minus just outside) and, for
        the surface, ``eta_term`` = 4π R^3 e(R) / M.
    """
    found = []
    for jump in getattr(eos, "jumps", None) or []:
        if lnh_surface < jump["lnh"] < lnhc:
            found.append({"where": "interior", "lnh": float(jump["lnh"]),
                          "delta_e": float(jump["e_above"] - jump["e_below"])})
    e_surface = float(eos.e_of_logenthalpy(xp.array([lnh_surface]))[0])
    eta_term = 4.0 * np.pi * R**3 * e_surface / M
    if eta_term > SURFACE_JUMP_TOLERANCE:
        found.append({"where": "surface", "lnh": float(lnh_surface), "delta_e": e_surface,
                      "eta_term": float(eta_term)})
    return found


def _warn_about_jumps(eos, lnhc, lnh_surface, R, M, affected, stacklevel=3):
    """
    Warn that ``affected`` may be incorrect when the energy density jumps in
    the star.  The messages are fixed strings, so Python's warning filters
    show each once per call site rather than once per star.
    """
    jumps = energy_density_jumps(eos, lnhc, lnh_surface, R, M)
    where = {jump["where"] for jump in jumps}
    if "interior" in where:
        warnings.warn(
            f"The energy density jumps inside this star (a first-order phase transition): "
            f"{affected} may be incorrect, because the jump condition at the transition "
            f"is not applied yet.", stacklevel=stacklevel)
    if "surface" in where:
        warnings.warn(
            f"The energy density does not vanish at the surface of this star (a self-bound "
            f"star): {affected} may be incorrect, because the surface jump condition is not "
            f"applied yet.", stacklevel=stacklevel)


# ---------------------------------------------------------------------------
# Core TOV integrator
# ---------------------------------------------------------------------------

def lindblom_solver(lnhc, eos, termination_lnh=1e-14, ell=2, points_to_solve_for=500,
                    verbose=False, lnh_grid=None):
    """
    Integrate the TOV equations from the centre outward using log-enthalpy.

    Initial conditions are Taylor-expanded near the centre (r → 0):

        u_0  = [6 / sqrt(4π e_c)] * δ_lnh / (1 + 3 w_c)
        v_0  = 2 * δ_lnh / (1 + 3 w_c)
        eta_0 = ell
        v_b_0 = 0

    where  w_c = p_c / e_c  is the central equation-of-state parameter and
    δ_lnh = 1e-5 * lnh_c  is the first integration step.

    Parameters
    ----------
    lnhc : float
        Central log-enthalpy (lnh at r=0).
    eos : EOS object
        Must implement e_of_logenthalpy, p_of_logenthalpy,
        equilibrium_cs2_of_logenthalpy, rho_of_logenthalpy.
    termination_lnh : float
        Log-enthalpy value where integration stops (proxy for the stellar
        surface, where lnh → 0).  Default 1e-14.
    ell : int
        Tidal harmonic for the Love-number integration.  Default 2.
    points_to_solve_for : int
        Number of equally-spaced log-enthalpy grid points.  Default 500.
    verbose : bool
        Print the central log-enthalpy and energy density.  Default False.
    lnh_grid : array-like, optional
        Log-enthalpies to return the solution at, decreasing from lnhc
        (instead of points_to_solve_for equally spaced values down to
        termination_lnh).  The integration itself is adaptive; this only
        sets where the solution is reported, e.g. densely near the surface.

    Returns
    -------
    lnhs : ndarray, shape (points_to_solve_for,)
        Log-enthalpy grid, decreasing from lnhc to termination_lnh.
    solution : ndarray, shape (points_to_solve_for, 4)
        Columns: [u, v, eta, v_b] on the lnhs grid.
    """
    u0, v0, ec, _ = _central_state(lnhc, eos)
    if verbose:
        print_val("Central log-enthalpy: {lnhc}", lnhc=lnhc)
        print_val("Central energy density: {ec}", ec=ec)

    initial_state = xp.array([u0, v0, float(ell), 0.0])

    def rhs(state, minus_lnh):
        lnh = -minus_lnh
        if lnh < 0.0:
            # Guard: solver may evaluate RHS slightly past the surface.
            return xp.array([100.0, 100.0, 1000.0, 1000.0])

        u, v, eta, v_b = state[0], state[1], state[2], state[3]
        p   = eos.p_of_logenthalpy(xp.array([lnh]))[0]
        e   = eos.e_of_logenthalpy(xp.array([lnh]))[0]
        cs2 = eos.equilibrium_cs2_of_logenthalpy(xp.array([lnh]))[0]
        rho = eos.rho_of_logenthalpy(xp.array([lnh]))[0]
        return _lindblom_derivatives(u, v, eta, v_b, p, e, cs2, rho, ell)[1]

    lnhs_solved = _output_grid(lnhc, termination_lnh, points_to_solve_for, lnh_grid)
    solution = ode_solver(rhs, initial_state, lnhs_solved)
    return -lnhs_solved, solution


# ---------------------------------------------------------------------------
# Love number / tidal deformability
# ---------------------------------------------------------------------------

def eta_to_love_number(eta_R, C, ell=2):
    """
    Convert the surface tidal variable eta_R and compactness C = M/R to the
    dimensionless tidal deformability Lambda = (2/3) k_ell / C^5.

    The Love number k_2 is computed following Hinderer (2008) / Flanagan &
    Hinderer (2008).  The hypergeometric function F = 2F1(3, 5; 6; 2C) and
    its radial derivative appear in the exterior matching condition.

    Parameters
    ----------
    eta_R : float
        Value of the tidal variable at the stellar surface.
    C : float
        Compactness M/R (equals v at the last integration point).
    ell : int
        Tidal harmonic.  Only ell=2 is implemented.

    Returns
    -------
    float
        Dimensionless tidal deformability Lambda = (2/3) k_2 / C^5.

    Notes
    -----
    eta_R must already include any jump conditions: where the energy
    density jumps by Delta e (inside minus outside) at radius r,
    eta -> eta - 4π r^3 Delta e / (m + 4π r^3 p) (Damour & Nagar 2009;
    Postnikov et al. 2010), which lindblom_solver does not apply yet.  It
    matters for self-bound stars (the surface) and for first-order phase
    transitions; get_tov_family warns about both.
    """
    if ell != 2:
        raise NotImplementedError("Only ell=2 is implemented")
    if C**6 == 0.0:
        print("C = 0.0?", C)
        return np.inf 
    f_R = 1.0 - 2.0 * C
    F = hyp2f1(3.0, 5.0, 6.0, 2.0 * C)

    def dFdz():
        z = 2.0 * C
        return (5.0 / (2.0 * z**6)) * (
            z * (-60.0 + z * (150.0 + z * (-110.0 + 3.0 * z * (5.0 + z))))
            / (z - 1.0) ** 3
            + 60.0 * np.log(1.0 - z)
        )

    RdFdr = -2.0 * C * dFdz()
    k2 = 0.5 * (eta_R - 2.0 - 4.0 * C / f_R) / (
        RdFdr - F * (eta_R + 3.0 - 4.0 * C / f_R)
    )
    return (2.0 / 3.0) * (k2 / C**5)


# ---------------------------------------------------------------------------
# Slow rotation: Hartle (1967), Hartle & Thorne (1968)
# ---------------------------------------------------------------------------
#
# Metric to O(Omega^2), with P2 = P2(cos theta) and g_tt = -e^{2 nu} as above
# (Hartle and Yagi & Yunes write e^nu, so their nu is twice ours):
#
#   ds^2 = -e^{2nu} [1 + 2(h0 + h2 P2)] dt^2
#          + e^{2lam} [1 + 2(m0 + m2 P2) / (r - 2m)] dr^2
#          + r^2 [1 + 2 k2 P2] [dtheta^2 + sin^2 theta (dphi - omega dt)^2]
#
# O(Omega): varpi = Omega - omega obeys (r^4 j varpi')' = 16 pi r^4 (e+p) e^{2lam} j varpi,
#   j = e^{-(nu+lam)}.  With y = d ln varpi / d ln r this is the Riccati equation
#       r dy/dr = -y (y + 3) + 4 pi r^2 (e + p) e^{2lam} (y + 4),
#   free of nu and j; outside varpi = Omega - 2J/r^3, so I = J/Omega = R^3 y_R / (6 + 2 y_R).
# l = 2: Yagi & Yunes 2013 (arXiv:1303.1528) Eqs. (27)-(34), see
#   hartle_thorne_quadrupole_rhs and hartle_thorne_quadrupole_exterior.
# l = 0: Urbanec, Miller & Stuchlik 2013 (arXiv:1301.5925) Eqs. (17)-(22), (37),
#   with the total derivative in dp0*/dr absorbed by carrying
#   p0_tilde = p0* - r^2 e^{-2nu} varpi^2 / 3.
#
# The O(Omega^2) sources all carry e^{-2nu} = e^{2 lnh} / (1 - 2M/R), whose
# constant is only known at the surface; the equations are linear in those
# sources, so the solver integrates with the constant set to 1 and rescales
# the particular solutions at the end.
#
# See todo/hartle_thorne.md for the derivations, checks and known typos in
# the literature.

#: Columns of the hartle_thorne_solver solution.  The first four are those of
#: lindblom_solver.  varpi is normalised to 1 at the centre; the O(Omega^2)
#: columns (h2_p, k2_p, h2_h, k2_h, m0, p0_tilde) belong to that normalisation.
HARTLE_THORNE_COLUMNS = ("u", "v", "eta", "v_b", "y", "ln_varpi",
                         "h2_p", "k2_p", "h2_h", "k2_h", "m0", "p0_tilde")

# Series of the exterior l = 2 brackets in x = M/r (Yagi & Yunes Eqs. 31-32),
# coefficients of x^4 ... x^11; the closed forms cancel catastrophically
# (O(1) terms summing to O(x^4)) at small x.
_H2_BRACKET_SERIES = np.array([-8 / 15, -8 / 15, -64 / 105, -16 / 21, -64 / 63, -64 / 45,
                               -1024 / 495, -512 / 165])
_K2_BRACKET_SERIES = np.array([-8 / 15, -4 / 3, -96 / 35, -16 / 3, -640 / 63, -96 / 5,
                               -3584 / 99, -1024 / 15])
_BRACKET_SERIES_BELOW = 0.02


def _exterior_brackets(x):
    x = np.asarray(x, dtype=float)
    powers = x[..., None] ** np.arange(4, 12)
    series_h, series_k = powers @ _H2_BRACKET_SERIES, powers @ _K2_BRACKET_SERIES
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.0 - 2.0 * x
        log_f = np.log(f)
        closed_h = 1 - 3 * x + 4 / 3 * x**2 + 2 / 3 * x**3 + f**2 * log_f / (2 * x)
        closed_k = 1 + x - 2 / 3 * x**2 + (1 - 2 * x**2) * log_f / (2 * x)
    small = x < _BRACKET_SERIES_BELOW
    return np.where(small, series_h, closed_h), np.where(small, series_k, closed_k)


def _quadrupole_exterior_basis(r, M):
    """
    Coefficients of J^2 and of A in the exterior h2 and k2:
    h2 = J^2 h2_J + A h2_A,  k2 = J^2 k2_J + A k2_A.
    """
    bracket_h, bracket_k = _exterior_brackets(M / r)
    h2_J = (1.0 + M / r) / (M * r**3)
    h2_A = -3.0 * r**2 / (M * (r - 2.0 * M)) * bracket_h
    k2_J = -(1.0 + 2.0 * M / r) / (M * r**3)
    k2_A = 3.0 * r / M * bracket_k
    return h2_J, h2_A, k2_J, k2_A


def hartle_thorne_quadrupole_exterior(r, M, J, A):
    """
    Exterior l = 2 solution (Yagi & Yunes 2013 Eqs. 31-32, the closed forms
    of Hartle's associated-Legendre solutions):

        h2 = (1 + M/r) J^2 / (M r^3)
             - 3 A r^2 / (M (r - 2M)) [1 - 3M/r + 4M^2/(3r^2) + 2M^3/(3r^3) + r f^2 ln f / (2M)]
        k2 = -(1 + 2M/r) J^2 / (M r^3)
             + 3 A r / M [1 + M/r - 2M^2/(3r^2) + r (1 - 2M^2/r^2) ln f / (2M)],   f = 1 - 2M/r.

    The quadrupole moment is Q = -J^2/M - (8/5) A M^3.

    Returns
    -------
    (h2, k2)
    """
    h2_J, h2_A, k2_J, k2_A = _quadrupole_exterior_basis(r, M)
    return J**2 * h2_J + A * h2_A, J**2 * k2_J + A * k2_A


def hartle_thorne_quadrupole_rhs(h2, k2, r, m, p, e, m2_source=0.0, h2_source=0.0):
    """
    dh2/dr and dk2/dr in the l = 2 sector (Yagi & Yunes 2013 Eqs. 28-30,
    whose K2 is our k2):

        m2      = -r e^{-2lam} h2 + m2_source
        dk2/dr  = -dh2/dr + X
        dh2/dr  = -a dk2/dr + Y

    with e^{2lam} = 1/(1 - 2m/r) and

        X = (r - 3m - 4π p r^3)/r^2 e^{2lam} h2 + (r - m + 4π p r^3)/r^3 e^{4lam} m2
        Y = (3 - 4π (e+p) r^2)/r e^{2lam} h2 + 2/r e^{2lam} k2
            + (1 + 8π p r^2)/r^2 e^{4lam} m2 + h2_source
        a = (r - m + 4π p r^3)/r e^{2lam},

    solved for dh2/dr = (Y - a X)/(1 - a).  The sources come from the frame
    dragging, j^2 = e^{-2(nu+lam)}:

        m2_source = r^5 j^2 [e^{-2lam} varpi'^2 + 16π (e+p) varpi^2] / 6
        h2_source = r^3 e^{-2nu} varpi'^2 / 12 - 4π (e+p) r^3 varpi^2 e^{-2nu} e^{2lam} / 3

    and vanish for the homogeneous solution.
    """
    e2lam = 1.0 / (1.0 - 2.0 * m / r)
    m2 = -r / e2lam * h2 + m2_source
    X = ((r - 3.0 * m - 4.0 * xp.pi * p * r**3) / r**2 * e2lam * h2
         + (r - m + 4.0 * xp.pi * p * r**3) / r**3 * e2lam**2 * m2)
    Y = ((3.0 - 4.0 * xp.pi * (e + p) * r**2) / r * e2lam * h2 + 2.0 / r * e2lam * k2
         + (1.0 + 8.0 * xp.pi * p * r**2) / r**2 * e2lam**2 * m2 + h2_source)
    a = (r - m + 4.0 * xp.pi * p * r**3) / r * e2lam
    dh2 = (Y - a * X) / (1.0 - a)
    return dh2, X - dh2


def hartle_thorne_solver(lnhc, eos, termination_lnh=1e-14, points_to_solve_for=500,
                         verbose=False, lnh_grid=None, rtol=1e-10, atol=1e-16, mxstep=50000):
    """
    Integrate the TOV equations with the Hartle-Thorne slow-rotation
    perturbations, from the centre outward in log-enthalpy.

    The state is [u, v, eta, v_b] of lindblom_solver (the tidal variable is
    for ell = 2) followed by

        y         d ln varpi / d ln r, varpi = Omega - omega   (O(Omega))
        ln_varpi  with varpi = 1 at the centre                 (O(Omega))
        h2_p, k2_p  particular l = 2 solution                  (O(Omega^2))
        h2_h, k2_h  homogeneous l = 2 solution (h2 = r^2 at the centre)
        m0, p0_tilde  l = 0 sector, p0_tilde = p0* - r^2 e^{-2nu} varpi^2 / 3

    (see HARTLE_THORNE_COLUMNS), all on the same log-enthalpy grid.  Near the
    centre y = (16π/5)(e_c + p_c) r^2, h2 = -k2 = B r^2, m0 ~ r^5 and
    p0* ~ r^2, so the O(Omega^2) variables start from 0 (and the homogeneous
    l = 2 solution from h2 = r^2).  The last output point is taken as the
    surface.  hartle_thorne_global_properties matches the solution to the
    exterior.

    Energy-density jumps (first-order transitions, self-bound surfaces) are
    integrated straight through: the frame dragging and the l = 2 sector
    need no jump conditions, but the tidal eta and the l = 0 sector do, and
    they are not applied yet; a warning says so.

    Parameters
    ----------
    lnhc : float
        Central log-enthalpy.
    eos, termination_lnh, points_to_solve_for, verbose, lnh_grid
        As for lindblom_solver.
    rtol, atol, mxstep
        Passed to the ODE solver.  The O(Omega^2) variables are tiny for
        low-compactness stars, hence the small atol and large mxstep.

    Returns
    -------
    lnhs : ndarray
    solution : ndarray, shape (N, 12)
        Columns as in HARTLE_THORNE_COLUMNS.
    """
    u0, v0, ec, pc = _central_state(lnhc, eos)
    if verbose:
        print_val("Central log-enthalpy: {lnhc}", lnhc=lnhc)
        print_val("Central energy density: {ec}", ec=ec)
    initial_state = xp.array([u0, v0, 2.0, 0.0,
                              16.0 * xp.pi / 5.0 * (ec + pc) * u0, 0.0,
                              0.0, 0.0, u0, -u0,
                              0.0, 0.0])

    def rhs(state, minus_lnh):
        lnh = -minus_lnh
        if lnh < 0.0:
            # Guard: solver may evaluate RHS slightly past the surface.
            return xp.concatenate([xp.array([100.0, 100.0, 1000.0, 1000.0]), xp.zeros(8)])

        u, v, eta, v_b, y, ln_varpi, h2_p, k2_p, h2_h, k2_h, m0, p0_tilde = state
        a = xp.array([lnh])
        p   = eos.p_of_logenthalpy(a)[0]
        e   = eos.e_of_logenthalpy(a)[0]
        cs2 = eos.equilibrium_cs2_of_logenthalpy(a)[0]          # static: de/dp along the EoS
        rho = eos.rho_of_logenthalpy(a)[0]
        cf, d_tov = _lindblom_derivatives(u, v, eta, v_b, p, e, cs2, rho, 2)

        r = xp.sqrt(u)
        m = v * r
        e2lam = 1.0 / (1.0 - 2.0 * v)
        em2nu = xp.exp(2.0 * lnh)                # e^{-2nu}, up to the constant fixed at the end
        j2 = em2nu * (1.0 - 2.0 * v)             # e^{-2(nu+lam)}
        varpi = xp.exp(ln_varpi)
        dvarpi = y * varpi / r
        e_plus_p = e + p

        # O(Omega): frame dragging
        dy = (-y * (y + 3.0) + 4.0 * xp.pi * u * e_plus_p * e2lam * (y + 4.0)) / r

        # O(Omega^2), l = 2
        m2_source = r**5 / 6.0 * j2 * (dvarpi**2 / e2lam + 16.0 * xp.pi * e_plus_p * varpi**2)
        h2_source = (r**3 / 12.0 * em2nu * dvarpi**2
                     - 4.0 * xp.pi / 3.0 * e_plus_p * r**3 * varpi**2 * em2nu * e2lam)
        dh2_p, dk2_p = hartle_thorne_quadrupole_rhs(h2_p, k2_p, r, m, p, e, m2_source, h2_source)
        dh2_h, dk2_h = hartle_thorne_quadrupole_rhs(h2_h, k2_h, r, m, p, e)

        # O(Omega^2), l = 0
        dj2 = -8.0 * xp.pi * r * e_plus_p * e2lam * j2
        p0 = p0_tilde + u * em2nu * varpi**2 / 3.0
        dm0 = (4.0 * xp.pi * u * e_plus_p / cs2 * p0 + r**4 * j2 * dvarpi**2 / 12.0
               - r**3 * varpi**2 * dj2 / 3.0)
        dp0_tilde = (-m0 * (1.0 + 8.0 * xp.pi * u * p) / (r - 2.0 * m)**2
                     - 4.0 * xp.pi * e_plus_p * u * p0 / (r - 2.0 * m)
                     + r**4 * j2 * dvarpi**2 / (12.0 * (r - 2.0 * m)))

        d_dr = xp.array([dy, y / r, dh2_p, dk2_p, dh2_h, dk2_h, dm0, dp0_tilde])
        return xp.concatenate([d_tov, d_dr * (cf / r)])

    lnhs_solved = _output_grid(lnhc, termination_lnh, points_to_solve_for, lnh_grid)
    solution = np.array(ode_solver(rhs, initial_state, lnhs_solved, rtol=rtol, atol=atol, mxstep=mxstep))
    lnhs = -lnhs_solved

    # e^{-2nu} = e^{2 (lnh - lnh_R)} / (1 - 2M/R): rescale the particular solutions
    lnh_R, C = float(lnhs[-1]), float(solution[-1, 1])
    sourced = [HARTLE_THORNE_COLUMNS.index(name) for name in ("h2_p", "k2_p", "m0", "p0_tilde")]
    solution[:, sourced] *= np.exp(-2.0 * lnh_R) / (1.0 - 2.0 * C)

    R = float(np.sqrt(solution[-1, 0]))
    _warn_about_jumps(eos, lnhc, lnh_R, R, C * R,
                      "the tidal deformability and the l = 0 rotational corrections "
                      "(changes of mass and radius)")
    return lnhs, solution


def moment_of_inertia(y_R, R):
    """
    Moment of inertia I = J / Omega = R^3 y_R / (6 + 2 y_R) from the surface
    value of the frame-dragging variable y = d ln varpi / d ln r (geometric
    units, Msun^3).
    """
    return R**3 * y_R / (6.0 + 2.0 * y_R)


def _hartle_thorne_matching(solution):
    """
    Match the solution at its last point (the surface) to the exterior.

    Returns (Omega, c, A): the angular velocity for varpi(0) = 1, and the
    coefficients of the homogeneous interior and of the exterior l = 2
    solutions (h2 = h2_p + c h2_h inside), for that normalisation.
    """
    u, v, _, _, y, ln_varpi, h2_p, k2_p, h2_h, k2_h, _, _ = solution[-1]
    R = np.sqrt(u)
    M = v * R
    varpi_R = np.exp(ln_varpi)
    J = R**3 * y * varpi_R / 6.0             # R^4 varpi'(R) / 6
    Omega = varpi_R + 2.0 * J / R**3
    h2_J, h2_A, k2_J, k2_A = _quadrupole_exterior_basis(R, M)
    c, A = np.linalg.solve([[h2_h, -h2_A], [k2_h, -k2_A]],
                           [J**2 * h2_J - h2_p, J**2 * k2_J - k2_p])
    return Omega, c, A


def hartle_thorne_global_properties(lnhs, solution):
    """
    Global properties of a slowly rotating star from a hartle_thorne_solver
    solution, at fixed central density.

    Quantities of order Omega^2 are given per unit Omega^2 (Omega in units
    of 1/Msun; temperance.utilities.units.OMEGA_TO_HZ converts to Hz), so a
    star spinning at Omega has e.g. M + delta_M Omega^2.

    The radii are circumferential (Hartle's gauge has no l = 0 term in
    g_theta_theta):

        R_eq  = R + xi0 + (xi2 + R k2(R)) P2(0),   P2(0) = -1/2
        R_pol = R + xi0 + xi2 + R k2(R)

    with xi0 = p0* R (R - 2M) / M and xi2 = -R (R - 2M) [h2 + R^2 e^{-2nu} varpi^2 / 3] / M
    at the surface (Yagi & Yunes Eq. 27).  delta_M = m0(R) + J^2/R^3 assumes
    the energy density vanishes at the surface.

    Returns
    -------
    dict with keys
        M, R, C, M_baryon, Lambda       the non-rotating star (geometric units)
        I, I_bar                        moment of inertia J/Omega, and I / M^3
        omega_c                         frame-dragging angular velocity at the centre over Omega
        Q, Q_bar                        quadrupole moment per Omega^2 (negative: oblate),
                                        and -Q / (M^3 chi^2) with chi = J / M^2
        delta_M                         mass change per Omega^2
        delta_R_eq, delta_R_pol         circumferential radius changes per Omega^2
    """
    u, v, eta, v_b, y, ln_varpi, h2_p, k2_p, h2_h, k2_h, m0, p0_tilde = solution[-1]
    R = float(np.sqrt(u))
    M = float(v * R)
    C = float(v)
    Omega, c, A = _hartle_thorne_matching(solution)
    varpi_R = np.exp(ln_varpi)
    J = R**3 * y * varpi_R / 6.0
    em2nu_R = 1.0 / (1.0 - 2.0 * C)
    h2_R, k2_R = h2_p + c * h2_h, k2_p + c * k2_h
    p0_R = p0_tilde + R**2 * em2nu_R * varpi_R**2 / 3.0
    xi0 = p0_R * R * (R - 2.0 * M) / M
    xi2 = -R * (R - 2.0 * M) * (h2_R + R**2 * em2nu_R * varpi_R**2 / 3.0) / M
    Q = -J**2 / M - 8.0 / 5.0 * A * M**3
    I = J / Omega
    per_Omega2 = 1.0 / Omega**2
    return {
        "M": M, "R": R, "C": C, "M_baryon": float(v_b * R), "Lambda": eta_to_love_number(eta, C),
        "I": float(I), "I_bar": float(I / M**3), "omega_c": float(1.0 - 1.0 / Omega),
        "Q": float(Q * per_Omega2), "Q_bar": float(-Q * per_Omega2 * M / I**2),
        "delta_M": float((m0 + J**2 / R**3) * per_Omega2),
        "delta_R_eq": float((xi0 - 0.5 * (xi2 + R * k2_R)) * per_Omega2),
        "delta_R_pol": float((xi0 + xi2 + R * k2_R) * per_Omega2),
    }


def hartle_thorne_profiles(lnhs, solution):
    """
    Radial profiles of the rotational perturbations on the solution's grid:
    varpi / Omega and omega / Omega at O(Omega); h2, k2, m0 and p0* per
    Omega^2.  (h0 and m2 are not returned.)
    """
    Omega, c, _ = _hartle_thorne_matching(solution)
    columns = dict(zip(HARTLE_THORNE_COLUMNS, np.asarray(solution).T))
    u, v = columns["u"], columns["v"]
    varpi = np.exp(columns["ln_varpi"])
    # e^{-2nu} = e^{2 (lnh - lnh_R)} / (1 - 2M/R)
    em2nu = np.exp(2.0 * (np.asarray(lnhs) - lnhs[-1])) / (1.0 - 2.0 * v[-1])
    p0 = columns["p0_tilde"] + u * em2nu * varpi**2 / 3.0
    return {
        "varpi": varpi / Omega,
        "omega": 1.0 - varpi / Omega,
        "h2": (columns["h2_p"] + c * columns["h2_h"]) / Omega**2,
        "k2": (columns["k2_p"] + c * columns["k2_h"]) / Omega**2,
        "m0": columns["m0"] / Omega**2,
        "p0": p0 / Omega**2,
    }


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

def solve_tov(eos, rho_c, *args, **kwargs):
    """
    Solve the TOV equations for a single central density.

    Parameters
    ----------
    eos : EOS object or DataFrame
        Equation of state.  If a DataFrame is passed it is wrapped in
        interpolated_eos automatically.
    rho_c : float
        Central baryon density (geometric units).
    *args, **kwargs
        Forwarded to lindblom_solver (e.g. termination_lnh, ell,
        points_to_solve_for).

    Returns
    -------
    lnhs : ndarray
    solution : ndarray, shape (N, 4)
        Columns: [u, v, eta, v_b].
    """
    eos = _wrap_eos(eos)
    rho_c = float(xp.asarray(rho_c).flat[0])
    lnhc = eos.logenthalpy_of_rho(xp.array([rho_c]))[0]
    return lindblom_solver(lnhc, eos, *args, **kwargs)


def construct_star(eos, rho_c, *args, **kwargs):
    """
    Integrate the TOV equations and return a radial profile DataFrame.

    Parameters
    ----------
    eos : EOS object or DataFrame
    rho_c : float
        Central baryon density.

    Returns
    -------
    pandas.DataFrame
        Columns: baryon_density, r, m, m_baryon  (all in geometric units).
    """
    lnhs, sols = solve_tov(eos, rho_c, *args, **kwargs)
    r = np.sqrt(sols[:, 0])
    return pd.DataFrame({
        "baryon_density": eos.rho_of_logenthalpy(lnhs),
        "r":       r,
        "m":       sols[:, 1] * r,
        "m_baryon": sols[:, 3] * r,
    })


def get_tov_family(eos, densities, outpath=None):
    """
    Compute global properties for a sequence of central densities.

    Parameters
    ----------
    eos : EOS object or DataFrame
    densities : array-like
        Central baryon densities to solve for (geometric units).
    outpath : str, optional
        If given, write the result DataFrame to this CSV path.

    Returns
    -------
    pandas.DataFrame
        Columns: central_baryon_density, M [Msun], R [km], Lambda, M_baryon [Msun].

    Warns
    -----
    UserWarning
        When the energy density jumps inside a star (a first-order phase
        transition of a piecewise_eos, or the surface of a self-bound star):
        Lambda does not yet include the jump condition on eta there and may
        be incorrect.
    """
    eos = _wrap_eos(eos)
    Rs, Ms, Lambdas, rhocs, Ms_baryon = [], [], [], [], []

    for density in densities:
        density = xp.array([density])
        lnhs, sols = solve_tov(eos, density)

        r_surf  = np.sqrt(sols[-1, 0])
        C       = float(sols[-1, 1])       # v at surface = M/R
        eta_R   = float(sols[-1, 2])
        vb_surf = float(sols[-1, 3])
        _warn_about_jumps(eos, float(lnhs[0]), float(lnhs[-1]), r_surf, r_surf * C,
                          "the tidal deformability Lambda")

        Rs.append(r_surf * KM_PER_MSUN)    # km
        Ms.append(r_surf * C)              # solar masses
        Lambdas.append(eta_to_love_number(eta_R, C))
        rhocs.append(float(eos.rho_of_logenthalpy(xp.array([lnhs[0]]))[0]) / CGS_DENSITY_TO_GEOM)
        Ms_baryon.append(r_surf * vb_surf)

    data = pd.DataFrame({
        "central_baryon_density": np.array(rhocs),
        "M":        np.array(Ms),
        "R":        np.array(Rs),
        "Lambda":   np.array(Lambdas),
        "M_baryon": np.array(Ms_baryon),
    })
    if outpath is not None:
        data.to_csv(outpath, index=False)
    return data


# ---------------------------------------------------------------------------
# Quick-start example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    eos = polytropic_eos(K=123.6, Gamma=2.0)

    tabulation_densities = np.geomspace(RHO_SAT_GEOM * 1e-10, RHO_SAT_GEOM * 1e1, 200)
    poly_eos = pd.DataFrame({
        "baryon_density":    tabulation_densities / CGS_DENSITY_TO_GEOM,
        "pressurec2":        eos.p_of_rho(tabulation_densities) / CGS_DENSITY_TO_GEOM,
        "energy_densityc2":  eos.e_of_rho(tabulation_densities) / CGS_DENSITY_TO_GEOM,
    })
    poly_eos.to_csv("poly_100_2.csv", index=False)

    densities = np.linspace(RHO_SAT_GEOM, 8 * RHO_SAT_GEOM, 100)
    family = get_tov_family(eos, densities, outpath="macro-poly_100_2.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(family["R"], family["M"])
    ax1.set_xlabel("R (km)")
    ax1.set_ylabel("M (Msun)")
    ax1.set_xlim(10, 20)
    ax1.set_ylim(0.2, 2.5)
    ax2.plot(family["M"], family["Lambda"])
    ax2.set_yscale("log")
    ax2.set_xlabel("M (Msun)")
    ax2.set_ylabel("Lambda")
    ax2.set_xlim(0.2, 2.5)
    ax2.set_ylim(1, 1e4)
    fig.tight_layout()
    fig.savefig("mr-mlambda-poly_100_2.pdf", bbox_inches="tight")
