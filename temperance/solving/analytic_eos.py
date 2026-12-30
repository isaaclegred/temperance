"""
Analytic and tabulated equations of state for neutron star structure calculations.

All EOS classes expose a common log-enthalpy interface used by the TOV and
Newtonian structure solvers.  The log-enthalpy is defined as

    lnh = ln(h)  where  h = exp( integral dp / (e + p) )

so that lnh = 0 at zero pressure and lnh = lnh_c > 0 at the centre.

Common interface
----------------
Every EOS class provides the following callables (all accept array arguments):

    rho_of_logenthalpy(lnh)   -> baryon density
    p_of_logenthalpy(lnh)     -> pressure
    e_of_logenthalpy(lnh)     -> total energy density
    cs2_of_logenthalpy(lnh)   -> adiabatic sound speed squared  dp/de|_s
    equilibrium_cs2_of_logenthalpy(lnh)
                              -> equilibrium sound speed squared, dp/de
                                 along the beta-equilibrium slice
    logenthalpy_of_rho(rho)   -> inverse: log-enthalpy from baryon density
    logenthalpy_of_p(p)       -> inverse: log-enthalpy from pressure
    p_of_rho(rho)             -> pressure from baryon density
    e_of_rho(rho)             -> energy density from baryon density

Sound speeds
------------
The adiabatic sound speed describes compression too fast for the matter to
return to equilibrium (e.g. to beta equilibrium); the equilibrium sound
speed is the slope of the beta-equilibrated EoS.  In general, the
equilibrium sound speed is used when no other adiabatic sound speed is
available.  Static perturbations (tidal Love numbers, Hartle-Thorne slow
rotation) *require* the microscopic perturbations to follow the
equilibrium EoS for consistency of the perturbed Einstein and fluid
equations.  Dynamical perturbations may be determined by the adiabatic
sound speed, the equilibrium sound speed, or neither.  In this code,
unless otherwise stated, we assume the adiabatic sound speed is the
relevant sound speed for perturbations, though this should change.

Units
-----
All quantities are in geometric units (G = c = 1) unless noted otherwise.
The conversion from CGS used by interpolated_eos is

    rho [geom] = rho [g/cm^3] * CGS_DENSITY_TO_GEOM   (= 0.00045 / 2.8e14)

so that nuclear saturation density (~2.8e14 g/cm^3) maps to ~0.00045 in
geometric units; see temperance.utilities.units.
"""

import numpy as np
import scipy
import scipy.integrate
import scipy.interpolate
import scipy.optimize

try:
    from ..utilities.units import CGS_DENSITY_TO_GEOM
except ImportError:  # run as a script from inside the package
    from utilities.units import CGS_DENSITY_TO_GEOM

# ---------------------------------------------------------------------------
# JAX / NumPy backend selection
# The try block attempts to import JAX for JIT-compiled ODE integration.
# If JAX is unavailable, the code falls back to numpy + scipy transparently.
# ---------------------------------------------------------------------------

try:
    raise ImportError  # remove this line to enable JAX
    import jax
    from jax import config
    from jax.scipy.integrate import trapezoid

    config.update("jax_enable_x64", True)

    import jax.numpy as jnp
    xp = jax.numpy
    xp.trapz = trapezoid
    from jax.experimental import ode
    from jax.scipy.interpolate import RegularGridInterpolator as interp1d
    ode_solver = ode.odeint

    def print_val(statement, val):
        jax.debug.print(statement, val=val)

except ImportError:
    xp = np
    from scipy.interpolate import interp1d as spinterp1d
    # match the JAX RegularGridInterpolator call signature: points as a 1-tuple
    interp1d = lambda x, y, method, **kwargs: spinterp1d(x[0], y, kind=method, **kwargs)
    ode_solver = scipy.integrate.odeint

    def print_val(statement, **kwargs):
        val = list(kwargs.items())[0]
        print(f"{statement} = {val}")

try:
    import jax.scipy as jsp
except ImportError:
    import scipy as jsp


# Heavy / optional dependencies — imported lazily at point of use so that
# lightweight classes (polytropic_eos, interpolated_eos, …) remain importable
# without requiring 'universality', 'jax', or a fully-installed package tree.
# ---------------------------------------------------------------------------
# EOS classes
# ---------------------------------------------------------------------------

class polytropic_eos:
    """
    Simple polytropic equation of state:  p = K * rho^Gamma.

    Parameters
    ----------
    K : float
        Polytropic constant (geometric units).
    Gamma : float
        Adiabatic index used for the pressure-density relation.
    Gamma1 : float, optional
        Out-of-equilibrium (dynamical) adiabatic index used for the
        adiabatic sound speed.  Defaults to Gamma when omitted (isentropic
        case).  The equilibrium sound speed always uses Gamma.
    """

    def __init__(self, K, Gamma, Gamma1=None):
        self.K = K
        self.Gamma = Gamma
        self.Gamma1 = Gamma if Gamma1 is None else Gamma1

        # expm1 and log1p, not exp(lnh) - 1 and log(1 + x): near the surface
        # (lnh -> 0) these cancel and lose ~|log10 lnh| digits
        self.rho_of_logenthalpy = lambda lnh: (
            xp.expm1(lnh) * (self.Gamma - 1.0) / (self.K * self.Gamma)
        ) ** (1.0 / (Gamma - 1.0))

        self.p_of_logenthalpy = lambda lnh: (
            self.K * self.rho_of_logenthalpy(lnh) ** self.Gamma
        )
        self.e_of_logenthalpy = lambda lnh: (
            self.rho_of_logenthalpy(lnh)
            + self.p_of_logenthalpy(lnh) / (self.Gamma - 1.0)
        )
        # cs2 = (dp/drho) / (de/drho) = Gamma1 * p / (rho * h)
        self.cs2_of_logenthalpy = lambda lnh: (
            self.Gamma1
            * self.K
            * self.rho_of_logenthalpy(lnh) ** (self.Gamma - 1.0)
            / xp.exp(lnh)
        )
        # dp/de along p = K rho^Gamma: Gamma in place of Gamma1
        self.equilibrium_cs2_of_logenthalpy = lambda lnh: (
            self.Gamma
            * self.K
            * self.rho_of_logenthalpy(lnh) ** (self.Gamma - 1.0)
            / xp.exp(lnh)
        )
        self.logenthalpy_of_rho = lambda rho: xp.log1p(
            self.K * self.Gamma * rho ** (self.Gamma - 1.0) / (self.Gamma - 1.0)
        )
        self.p_of_rho = lambda rho: self.K * rho ** self.Gamma
        self.e_of_rho = lambda rho: rho + self.p_of_rho(rho) / (self.Gamma - 1.0)
        self.logenthalpy_of_p = lambda p: self.logenthalpy_of_rho(
            (p / self.K) ** (1.0 / self.Gamma))

class energy_density_polytrope:
    """
    Polytropic EOS expressed in terms of energy density: p = A * e^kappa.

    Unlike polytropic_eos (p = K rho^Gamma in the baryon density rho), the
    independent thermodynamic variable here is the total energy density e.
    The exponent kappa = d ln p / d ln e is therefore not an adiabatic index
    d ln p / d ln rho: along this EoS that index is kappa (e + p) / e.  The
    different names (A, kappa rather than K, Gamma) keep the two apart.  This
    form is convenient for piecewise constructions because pressure
    continuity at segment boundaries directly constrains A without
    reference to baryon density.

    The log-enthalpy integral dp/(e+p) has a closed form:

        lnh(e) = kappa/(kappa-1) * ln(1 + A * e^(kappa-1))

    with inverse:

        e(lnh) = ((exp((kappa-1)/kappa * lnh) - 1) / A)^(1/(kappa-1))

    The equilibrium sound speed, dp/de along the EoS, is kappa * p / e.  The
    adiabatic sound speed equals it unless Gamma1 is given, in which case it
    is Gamma1 * p / (e + p).

    Parameters
    ----------
    A : float
        Polytropic constant (geometric units).
    kappa : float
        Exponent of the equilibrium relation p = A * e^kappa.
        Must satisfy kappa > 1.
    Gamma1 : float, optional
        Adiabatic index d ln p / d ln rho |_s (as for polytropic_eos), giving
        the adiabatic sound speed Gamma1 * p / (e + p).  By default the
        matter is isentropic: the adiabatic sound speed is the equilibrium
        one (equivalently Gamma1 = kappa (e + p) / e, which varies with e).
    e_max : float
        Upper end of the precomputed (rho -> lnh) lookup table.
        Should exceed the maximum energy density expected in the star.
    n_table : int
        Number of points in the lookup table.
    """

    def __init__(self, A, kappa, Gamma1=None, e_max=1.0, n_table=2000):
        self.A = A
        self.kappa = kappa
        self.Gamma1 = Gamma1          # None: isentropic

        # ------------------------------------------------------------------
        # Closed-form relations in terms of e
        # ------------------------------------------------------------------
        def _e_of_lnh(lnh):
            # Invert lnh = kappa/(kappa-1) * ln(1 + A*e^(kappa-1)); expm1 and
            # log1p (below) keep full precision near the surface, lnh -> 0
            return (xp.expm1(lnh * (kappa - 1.0) / kappa) / A) ** (1.0 / (kappa - 1.0))

        self.e_of_logenthalpy = _e_of_lnh

        self.p_of_logenthalpy = lambda lnh: A * _e_of_lnh(lnh) ** kappa

        self.rho_of_logenthalpy = lambda lnh: (
            (_e_of_lnh(lnh) + A * _e_of_lnh(lnh) ** kappa) / xp.exp(lnh)
        )

        # dp/de = kappa * A * e^(kappa-1) = kappa * p / e
        self.equilibrium_cs2_of_logenthalpy = lambda lnh: (
            kappa * A * _e_of_lnh(lnh) ** (kappa - 1.0)
        )
        if Gamma1 is None:
            self.cs2_of_logenthalpy = self.equilibrium_cs2_of_logenthalpy
        else:
            # cs2 = Gamma1 * p / (e + p)  (GR adiabatic sound speed)
            self.cs2_of_logenthalpy = lambda lnh: (
                Gamma1 * A * _e_of_lnh(lnh) ** kappa
                / (_e_of_lnh(lnh) + A * _e_of_lnh(lnh) ** kappa)
            )

        # ------------------------------------------------------------------
        # Precompute (rho -> lnh) lookup table for the inverse direction
        # ------------------------------------------------------------------
        e_table   = np.linspace(e_max * 1e-8, e_max, n_table)
        lnh_table = kappa / (kappa - 1.0) * np.log1p(A * e_table ** (kappa - 1.0))
        p_table   = A * e_table ** kappa
        rho_table = (e_table + p_table) / np.exp(lnh_table)

        kw = dict(kind="cubic", bounds_error=False, fill_value="extrapolate")
        self.logenthalpy_of_rho = scipy.interpolate.interp1d(rho_table, lnh_table, **kw)
        self.p_of_rho           = scipy.interpolate.interp1d(rho_table, p_table,   **kw)
        self.e_of_rho           = scipy.interpolate.interp1d(rho_table, e_table,   **kw)

        # Direct e-based accessors (used internally by piecewise_eos)
        self.p_of_e   = lambda e: A * e ** kappa
        self.e_of_p   = lambda p: (p / A) ** (1.0 / kappa)
        self.lnh_of_e = lambda e: kappa / (kappa - 1.0) * xp.log1p(A * e ** (kappa - 1.0))
        self.logenthalpy_of_p = lambda p: self.lnh_of_e(self.e_of_p(p))


class css_eos:
    """
    Constant-speed-of-sound EOS above a transition energy density e0.

    Below e0 the matter is pressure-free (p = 0, modelling a low-density
    crust, with rho = e); above e0 the pressure is linear in energy density
    with slope cs2.

    With X = ((1 + cs2) e - cs2 e0) / e0, the first law d ln rho = de / (e + p)
    and continuity at e0 give the closed forms

        p     = cs2 (e - e0)
        rho   = e0 X^(1 / (1 + cs2))
        lnh   = cs2 / (1 + cs2) ln X          (h = (e + p) / rho)
        e     = [e0 exp((1 + cs2) lnh / cs2) + cs2 e0] / (1 + cs2)
        rho   = e0 exp(lnh / cs2)

    so lnh = 0 and rho = e at e = e0.

    Parameters
    ----------
    cs2 : float
        Constant sound speed squared (in units of c^2); the adiabatic and
        equilibrium sound speeds are both cs2.
    e0 : float
        Transition energy density (geometric units) where the CSS phase begins.
    """

    def __init__(self, cs2, e0):
        self.cs2 = cs2
        self.e0 = e0

        def X_of_e(e):
            return ((1.0 + cs2) * e - cs2 * e0) / e0

        self.p_of_e = lambda e: xp.where(e < e0, 0.0, cs2 * (e - e0))
        self.rho_of_e = lambda e: xp.where(
            e < e0, e, e0 * xp.abs(X_of_e(e)) ** (1.0 / (1.0 + cs2)))
        self.enthalpy_of_e = lambda e: (e + self.p_of_e(e)) / self.rho_of_e(e)
        self.e_of_rho = lambda rho: xp.where(
            rho < e0, rho, e0 * ((rho / e0) ** (1.0 + cs2) + cs2) / (1.0 + cs2))
        self.e_of_logenthalpy = lambda lnh: (
            e0 * (xp.exp((1.0 + cs2) * lnh / cs2) + cs2) / (1.0 + cs2)
        )
        # p = cs2 (e - e0) with the subtraction done analytically, so that p
        # keeps full precision near the surface, lnh -> 0 (p = 0 for lnh < 0)
        self.p_of_logenthalpy = lambda lnh: xp.maximum(
            cs2 * e0 * xp.expm1((1.0 + cs2) * lnh / cs2) / (1.0 + cs2), 0.0)
        self.rho_of_logenthalpy = lambda lnh: e0 * xp.exp(lnh / cs2)
        self.cs2_of_logenthalpy = lambda lnh: xp.full_like(xp.asarray(lnh, dtype=float), cs2)
        self.equilibrium_cs2_of_logenthalpy = self.cs2_of_logenthalpy
        self.logenthalpy_of_rho = lambda rho: xp.where(
            rho < e0, 0.0, cs2 * xp.log(xp.maximum(rho, e0) / e0))
        self.p_of_rho = lambda rho: self.p_of_e(self.e_of_rho(rho))
        # e = e0 + p / cs2, so X = 1 + (1 + cs2) p / (cs2 e0)
        self.logenthalpy_of_p = lambda p: cs2 / (1.0 + cs2) * xp.log1p(
            (1.0 + cs2) * p / (cs2 * e0))


class interpolated_eos:
    """
    Tabulated EOS read from a DataFrame and interpolated with splines.

    The log-enthalpy grid is constructed by numerically integrating
    dp / (e + p) over the tabulated pressure column, starting from lnh = 0 at
    the lowest tabulated pressure.  The sound speed is taken from the
    ``cs2_column`` column when the table has one (e.g. ``cs2c2`` in the
    Zenodo EOS sets), and otherwise derived as d(lnh) / d(ln rho) by
    numerical differentiation.  A table holds only this one sound speed,
    which should be the equilibrium one (dp/de along the table, as
    ``cs2c2`` is in the Zenodo sets): both ``cs2_of_logenthalpy`` and
    ``equilibrium_cs2_of_logenthalpy`` return it.

    Attributes ``p_max``, ``e_max``, ``rho_max`` and ``lnh_max`` give the
    top of the table (geometric units).

    Parameters
    ----------
    eos : pandas.DataFrame
        Table with columns:
          - ``baryon_density``    baryon number density (g/cm^3 or cgs)
          - ``pressurec2``        pressure / c^2            (same units)
          - ``energy_densityc2``  energy density / c^2      (same units)
    conversion_factor : float
        Multiplicative factor converting cgs columns to geometric units.
        Default (CGS_DENSITY_TO_GEOM) converts g/cm^3 at nuclear saturation
        (~2.8e14) to ~0.00045.
    method : str
        Interpolation scheme passed to the backend, e.g. ``"linear"`` (the
        default) or ``"cubic"``.  Before this was honoured every table was
        interpolated linearly whatever was passed, so ``"linear"`` reproduces
        earlier results.
    cs2_column : str or None
        Column holding the sound speed squared (dimensionless), used when
        present.  None always uses the finite-difference estimate.
    """

    def __init__(self, eos, conversion_factor=CGS_DENSITY_TO_GEOM, method="linear",
                 cs2_column="cs2c2"):
        self.eos = eos
        logenthalpy = xp.array(
            scipy.integrate.cumulative_trapezoid(
                1.0 / (eos["pressurec2"] + eos["energy_densityc2"]),
                eos["pressurec2"],
                initial=0,
            )
        )
        baryon_density = xp.array(eos["baryon_density"]) * conversion_factor
        pressurec2 = xp.array(eos["pressurec2"]) * conversion_factor
        energy_densityc2 = xp.array(eos["energy_densityc2"]) * conversion_factor
        if cs2_column is not None and cs2_column in eos:
            cs2 = xp.array(eos[cs2_column], dtype=float)
        else:
            cs2 = xp.array(np.gradient(logenthalpy, np.log(baryon_density)))

        self.p_max = float(pressurec2[-1])
        self.e_max = float(energy_densityc2[-1])
        self.rho_max = float(baryon_density[-1])
        self.lnh_max = float(logenthalpy[-1])

        self.cs2_of_logenthalpy = interp1d((logenthalpy,), cs2, method=method)
        self.equilibrium_cs2_of_logenthalpy = self.cs2_of_logenthalpy
        self.rho_of_logenthalpy = interp1d((logenthalpy,), baryon_density, method=method)
        self.p_of_rho = interp1d((baryon_density,), pressurec2, method=method)
        self.e_of_rho = interp1d((baryon_density,), energy_densityc2, method=method)
        self.p_of_logenthalpy = interp1d((logenthalpy,), pressurec2, method=method)
        self.e_of_logenthalpy = interp1d((logenthalpy,), energy_densityc2, method=method)
        self.logenthalpy_of_rho = interp1d((baryon_density,), logenthalpy, method=method)
        self.logenthalpy_of_p = interp1d((pressurec2,), logenthalpy, method=method)


class _PiecewiseInterpolator:
    """
    Interpolate a function that is smooth on each of several consecutive
    x-intervals but may jump (or kink) between them.

    ``pieces`` is a list of (x, y) arrays, each with increasing x, in order of
    increasing x; consecutive pieces may share an endpoint.  At a shared
    endpoint the later (higher-x) piece is used.  With a single piece this is
    exactly scipy.interpolate.interp1d.
    """

    def __init__(self, pieces, kind="cubic"):
        self.edges = np.array([x[0] for x, _ in pieces[1:]], dtype=float)
        self.functions = [
            scipy.interpolate.interp1d(x, y, kind=kind if len(x) > 3 else "linear",
                                       bounds_error=False, fill_value="extrapolate")
            for x, y in pieces
        ]

    def __call__(self, x):
        if len(self.functions) == 1:
            return self.functions[0](x)
        x = np.asarray(x, dtype=float)
        flat = np.atleast_1d(x).ravel()
        piece = np.searchsorted(self.edges, flat, side="right")
        out = np.empty_like(flat)
        for k, function in enumerate(self.functions):
            selected = piece == k
            if selected.any():
                out[selected] = function(flat[selected])
        return out.reshape(x.shape)


class piecewise_eos:
    """
    Piecewise EoS assembled from polytropic, constant-speed-of-sound and
    first-order-transition segments.

    Segments are joined with pressure continuity enforced at each boundary.
    The cumulative log-enthalpy is tracked analytically across segments.
    A precomputed table spanning all segments backs the public interface.

    Parameters
    ----------
    segments : list of dict
        Each dict describes one segment.  Supported types:

        Energy-density polytrope, p = A e^kappa (see energy_density_polytrope)::

            {"type": "polytrope", "kappa": float, "e_max": float}
            {"type": "polytrope", "kappa": float, "A": float, "e_max": float}

        A is inferred from pressure continuity at the lower boundary for all
        segments after the first; it must be given explicitly for the first.
        The adiabatic sound speed is the equilibrium one, kappa p / e,
        unless an optional ``"Gamma1"`` key (an adiabatic index
        d ln p / d ln rho) sets it to Gamma1 p / (e + p).

        Rest-mass polytrope, p = K rho^Gamma, e = (1 + a) rho + p / (Gamma - 1)::

            {"type": "rest_mass_polytrope", "Gamma": float, "K": float, "rho_max": float}
            {"type": "rest_mass_polytrope", "Gamma": float, "e_max": float}

        The usual piecewise-polytrope segment (Read et al. 2009).  As the
        first segment K is required and a = 0; later segments get K and a
        from continuity of p and e.  The upper boundary is given by
        ``"rho_max"`` or ``"e_max"``.  An optional ``"Gamma1"`` overrides
        the dynamical adiabatic index (it changes only the adiabatic sound
        speed).

        CSS segment::

            {"type": "css", "cs2": float, "e_max": float}

        p = p_lo + cs2 * (e - e_lo) where (e_lo, p_lo) are set automatically
        from the previous segment's upper boundary.  CSS segments must not
        be the first segment (p=0 at e=0 would produce a singular lnh).

        First-order phase transition (latent-heat jump)::

            {"type": "jump", "delta_e": float}

        At the current pressure p_t the energy density jumps from e_t to
        e_t + delta_e (a Maxwell construction).  The pressure and
        log-enthalpy are continuous; the baryon density jumps by
        (e_t + delta_e + p_t) / (e_t + p_t).  Must not be first or last.

    n_table : int
        Number of grid points per segment used when building the table.

    Notes
    -----
    Each segment is interpolated with its own cubic spline, so the kinks
    between segments are not smoothed over.  Functions of lnh (e, rho and
    the sound speeds) are discontinuous at a jump, since lnh is constant
    across it; at exactly the transition lnh they return the high-density
    limit.  The
    transitions are listed in ``jumps``, each a dict with keys ``lnh``,
    ``p``, ``e_below``, ``e_above``, ``rho_below`` and ``rho_above``.
    Functions of rho are continuous: inside the coexistence interval p and
    lnh are constant and e is linear in rho.  TOV integration in lnh is
    unaffected because p and lnh are continuous.

    Examples
    --------
    >>> eos = piecewise_eos([
    ...     {"type": "polytrope", "kappa": 4/3, "A": 0.01,  "e_max": 1e-4},
    ...     {"type": "polytrope", "kappa": 2.5,              "e_max": 5e-4},
    ...     {"type": "css",       "cs2":  0.6,               "e_max": 2e-3},
    ... ])

    A hadronic polytrope, a latent-heat jump and a causal core::

    >>> eos = piecewise_eos([
    ...     {"type": "rest_mass_polytrope", "Gamma": 2.0, "K": 100.0, "rho_max": 9e-4},
    ...     {"type": "jump", "delta_e": 1e-3},
    ...     {"type": "css", "cs2": 1.0, "e_max": 2e-2},
    ... ])
    """

    def __init__(self, segments, n_table=500):
        if not segments:
            raise ValueError("segments must be non-empty.")
        for seg in segments:
            if seg["type"] == "polytrope" and ("Gamma" in seg or "K" in seg):
                raise ValueError('An energy-density polytrope segment, p = A e^kappa, takes "kappa" '
                                 'and "A"; "Gamma" and "K" belong to rest_mass_polytrope segments.')
        first = segments[0]
        if first["type"] == "polytrope" and "A" not in first:
            raise ValueError("The first polytropic segment must specify A.")
        if first["type"] == "rest_mass_polytrope" and "K" not in first:
            raise ValueError("The first polytropic segment must specify K.")
        if first["type"] == "css":
            raise ValueError("The first segment cannot be CSS (lnh diverges at e=0 with p=0).")
        if first["type"] == "jump" or segments[-1]["type"] == "jump":
            raise ValueError("A jump segment cannot be the first or last segment.")

        # One table piece per (non-jump) segment, each including its lower
        # boundary, so that every segment gets its own spline and kinks or
        # jumps between segments are not smoothed over.  Each piece is a
        # dict of arrays e, p, lnh, cs2 (adiabatic), cs2_eq (equilibrium);
        # rho follows from the others.
        pieces = []
        jump_before = []   # the jump (dict) preceding each piece, or None
        self.jumps = []

        e_lo   = 0.0
        p_lo   = 0.0
        lnh_lo = 0.0
        pending_jump = None

        for i, seg in enumerate(segments):
            if seg["type"] == "jump":
                if seg["delta_e"] <= 0:
                    raise ValueError("delta_e must be positive.")
                if pending_jump is not None:
                    raise ValueError("Two consecutive jump segments; combine them into one.")
                e_hi = e_lo + seg["delta_e"]
                rho_below = (e_lo + p_lo) / np.exp(lnh_lo)
                pending_jump = {"lnh": lnh_lo, "p": p_lo, "e_below": e_lo, "e_above": e_hi,
                                "rho_below": rho_below,
                                "rho_above": rho_below * (e_hi + p_lo) / (e_lo + p_lo)}
                self.jumps.append(pending_jump)
                e_lo = e_hi
                continue

            if seg["type"] == "rest_mass_polytrope":
                e_grid, p_grid, lnh_grid, cs2_grid, cs2_eq_grid = self._rest_mass_polytrope(
                    seg, i, e_lo, p_lo, lnh_lo, n_table)
            else:
                e_hi    = seg["e_max"]
                # The first segment avoids e=0; later ones start at (and
                # include) the previous segment's upper boundary.
                if i == 0:
                    e_grid = np.linspace(e_hi * 1e-8, e_hi, n_table)
                else:
                    e_grid = np.linspace(e_lo, e_hi, n_table + 1)

                if seg["type"] == "polytrope":
                    kappa = seg["kappa"]
                    A     = seg["A"] if i == 0 else p_lo / e_lo ** kappa

                    p_grid = A * e_grid ** kappa

                    # lnh = lnh_lo + kappa/(kappa-1) * ln((1 + A*e^(kappa-1)) / ref)
                    # ref = 1 + A*e_lo^(kappa-1);  at e_lo=0 this is 1.
                    ref      = 1.0 + A * e_lo ** (kappa - 1.0) if e_lo > 0.0 else 1.0
                    lnh_grid = lnh_lo + kappa / (kappa - 1.0) * np.log(
                        (1.0 + A * e_grid ** (kappa - 1.0)) / ref
                    )
                    cs2_eq_grid = kappa * p_grid / e_grid          # dp/de = kappa A e^(kappa-1)
                    if "Gamma1" in seg:
                        cs2_grid = seg["Gamma1"] * p_grid / (e_grid + p_grid)
                    else:
                        cs2_grid = cs2_eq_grid                     # isentropic

                elif seg["type"] == "css":
                    cs2_val  = seg["cs2"]
                    p_grid   = p_lo + cs2_val * (e_grid - e_lo)

                    # integral_{e_lo}^{e} dp/(e'+p') = cs2/(1+cs2) * ln((e+p(e)) / (e_lo+p_lo))
                    lnh_grid = lnh_lo + cs2_val / (1.0 + cs2_val) * np.log(
                        (e_grid + p_grid) / (e_lo + p_lo)
                    )
                    cs2_grid = np.full_like(e_grid, cs2_val)
                    cs2_eq_grid = cs2_grid

                else:
                    raise ValueError(f"Unknown segment type '{seg['type']}'.")

            piece = {"e": e_grid, "p": p_grid, "lnh": lnh_grid, "cs2": cs2_grid,
                     "cs2_eq": cs2_eq_grid}
            piece["rho"] = (e_grid + p_grid) / np.exp(lnh_grid)
            pieces.append(piece)
            jump_before.append(pending_jump)
            pending_jump = None

            e_lo   = float(e_grid[-1])
            p_lo   = float(p_grid[-1])
            lnh_lo = float(lnh_grid[-1])

        def by(x, y):
            return _PiecewiseInterpolator([(piece[x], piece[y]) for piece in pieces])

        self.e_of_logenthalpy   = by("lnh", "e")
        self.p_of_logenthalpy   = by("lnh", "p")
        self.rho_of_logenthalpy = by("lnh", "rho")
        self.cs2_of_logenthalpy = by("lnh", "cs2")
        self.equilibrium_cs2_of_logenthalpy = by("lnh", "cs2_eq")
        self.logenthalpy_of_p   = by("p", "lnh")

        # Functions of rho also cover the coexistence interval of each jump,
        # where p and lnh are constant and e = (e_below + p) rho / rho_below - p.
        rho_pieces = {key: [] for key in ("lnh", "p", "e")}
        for piece, jump in zip(pieces, jump_before):
            if jump is not None:
                rho = np.array([jump["rho_below"], jump["rho_above"]])
                rho_pieces["lnh"].append((rho, np.full(2, jump["lnh"])))
                rho_pieces["p"].append((rho, np.full(2, jump["p"])))
                rho_pieces["e"].append((rho, np.array([jump["e_below"], jump["e_above"]])))
            for key in rho_pieces:
                rho_pieces[key].append((piece["rho"], piece[key]))
        self.logenthalpy_of_rho = _PiecewiseInterpolator(rho_pieces["lnh"])
        self.p_of_rho           = _PiecewiseInterpolator(rho_pieces["p"])
        self.e_of_rho           = _PiecewiseInterpolator(rho_pieces["e"])

    @staticmethod
    def _rest_mass_polytrope(seg, i, e_lo, p_lo, lnh_lo, n_table):
        """
        Grid for p = K rho^Gamma, e = (1 + a) rho + p / (Gamma - 1): arrays
        e, p, lnh, cs2 (adiabatic) and cs2_eq (equilibrium).
        """
        Gamma  = seg["Gamma"]
        Gamma1 = seg.get("Gamma1", Gamma)
        if i == 0:
            K, a, rho_lo = seg["K"], 0.0, 0.0
        else:
            rho_lo = (e_lo + p_lo) / np.exp(lnh_lo)
            K = p_lo / rho_lo ** Gamma
            a = e_lo / rho_lo - 1.0 - K * rho_lo ** (Gamma - 1.0) / (Gamma - 1.0)

        def e_of_rho(rho):
            return (1.0 + a) * rho + K * rho ** Gamma / (Gamma - 1.0)

        if "rho_max" in seg:
            rho_hi = seg["rho_max"]
        else:
            upper = max(seg["e_max"], 2.0 * rho_lo)
            while e_of_rho(upper) < seg["e_max"]:
                upper *= 2.0
            rho_hi = scipy.optimize.brentq(lambda rho: e_of_rho(rho) - seg["e_max"],
                                           rho_lo, upper, xtol=1e-16, rtol=1e-14)
        if i == 0:
            rho_grid = np.geomspace(rho_hi * 1e-8, rho_hi, n_table)
        else:
            rho_grid = np.linspace(rho_lo, rho_hi, n_table + 1)
        p_grid = K * rho_grid ** Gamma
        e_grid = e_of_rho(rho_grid)
        # h = (e + p) / rho = 1 + a + K Gamma rho^(Gamma-1) / (Gamma - 1)
        lnh_grid = np.log(1.0 + a + K * Gamma * rho_grid ** (Gamma - 1.0) / (Gamma - 1.0))
        cs2_grid = Gamma1 * p_grid / (e_grid + p_grid)
        cs2_eq_grid = Gamma * p_grid / (e_grid + p_grid)    # dp/de = K Gamma rho^(Gamma-1) / h
        return e_grid, p_grid, lnh_grid, cs2_grid, cs2_eq_grid


class analytic_composition_dependent_eos:
    """
    Take a 1-D EoS and add leading-order composition dependent corrections
    around beta-equilibrium

    Parameters
    ----------
    eos_1d : object
        A 1D EOS object.
    saturation_params : dict
        Dictionary containing the saturation parameters:
        - ``"nsat"``: baryon density at saturation (in geometric units).
        - ``"EB"``: binding energy per baryon at saturation (in geometric units).
    symmetry_params : dict, optional
        Dictionary containing the symmetry energy parameter:
        - ``"S"``: symmetry energy at saturation (in fm^-3).
        - ``"L"``: slope of the symmetry energy at saturation (in MeV).
   
    nuclear_masses : dict, optional
        Dictionary containing the nuclear masses.
    density_range : tuple, optional
        The range of baryon densities to consider (in geometric units).
    """

    def __init__(self, eos_1d, saturation_params={"EB": -16, "nsat": 0.16}, symmetry_params=None, nuclear_masses=None, density_range=None):
        from temperance.solving import nuclear_properties  # jax dependency — lazy
        self.nsat = saturation_params["nsat"]
        self.E_bind = saturation_params["EB"]
        self.K0 = saturation_params.get("K0", 240.0)
        if symmetry_params is not None:
            self.S = symmetry_params["S"]
            self.L = symmetry_params["L"]
            self.Ksym = symmetry_params["Ksym"]
            self.Ybeta = symmetry_params.get("Ybeta", 0.04)
        else:
            S0, L0, Ksym ,Ybeta  = nuclear_properties.get_symmetry_parameters(density_range=density_range, **nuclear_masses, E0=self.E_bind, K0=self.K0, n0=self.nsat, beta_equilibrated_energy_density=eos_1d.e_of_rho,)
            self.S = S0
            self.L = L0
            self.Ksym = Ksym
            self.Ybeta = Ybeta
        self.eos_1d = eos_1d

        # Nuclear masses in MeV; use provided values or standard defaults.
        _DEFAULT_MASSES = {"mp": 938.272, "mn": 939.565, "mN": 931.494, "me": 0.511}
        _nm = nuclear_masses if nuclear_masses is not None else {}
        self._mp = _nm.get("mp", _DEFAULT_MASSES["mp"])
        self._mn = _nm.get("mn", _DEFAULT_MASSES["mn"])
        self._mN = _nm.get("mN", _DEFAULT_MASSES["mN"])
        self._me = _nm.get("me", _DEFAULT_MASSES["me"])

        # Precompute Ybeta(n) by solving beta equilibrium on a density grid so
        # the specific internal energy can be evaluated at arbitrary composition.
        if density_range is not None:
            _n_lo = float(np.min(density_range))
            _n_hi = float(np.max(density_range))
        else:
            _n_lo, _n_hi = 0.3 * self.nsat, 6.0 * self.nsat
        _n_grid = np.linspace(_n_lo, _n_hi, 40)
        _Ybeta_arr = np.empty(len(_n_grid))
        for _i, _n_i in enumerate(_n_grid):
            try:
                _e_i = float(np.atleast_1d(eos_1d.e_of_rho(np.array([_n_i])))[0])
                _sol = nuclear_properties.get_beta_eq_charge_fraction(
                    _n_i, self._mp, self._mn, self._mN, self._me,
                    self.E_bind, self.K0, self.nsat, _e_i,
                )
                _Ybeta_arr[_i] = _sol.root
            except Exception:
                _Ybeta_arr[_i] = float(self.Ybeta)
        self._Ybeta_of_n = scipy.interpolate.interp1d(
            _n_grid, _Ybeta_arr, kind="linear", fill_value="extrapolate"
        )

        # specific_internal_energy_of_nB_and_yq(nB, Yq) -> e / (mN * nB) - 1
        #
        # Total energy density = beta-eq energy (from 1D EoS)
        #   + nuclear out-of-equilibrium correction: nB * S(nB) * [(1-2Yq)^2 - (1-2Ybeta)^2]
        #   + change in lepton energy: e_lep(nB, Yq) - e_lep(nB, Ybeta)
        def _sie(nB, Yq):
            nB = np.atleast_1d(np.asarray(nB, dtype=float))
            Yq = np.atleast_1d(np.asarray(Yq, dtype=float))
            e_beta = np.array([
                float(np.atleast_1d(self.eos_1d.e_of_rho(np.array([_n])))[0])
                for _n in nB
            ])
            S_n = np.asarray(nuclear_properties.compute_symmetry_energy_per_nucleon(
                nB, self.nsat, self.S, self.L, self.Ksym
            ), dtype=float)
            Ybeta_n = np.clip(self._Ybeta_of_n(nB), 1e-6, 0.5)
            delta_e_nuc = nB * S_n * ((1.0 - 2.0 * Yq)**2 - (1.0 - 2.0 * Ybeta_n)**2)
            e_lep_yq, _ = nuclear_properties.default_electron_energy_density_and_chemical_potenial(
                nB, Yq, self._me, 197.3
            )
            e_lep_beta, _ = nuclear_properties.default_electron_energy_density_and_chemical_potenial(
                nB, Ybeta_n, self._me, 197.3
            )
            e_total = (e_beta + delta_e_nuc
                       + np.asarray(e_lep_yq, float) - np.asarray(e_lep_beta, float))
            return e_total / (self._mN * nB) - 1.0

        self.specific_internal_energy_of_nB_and_yq = _sie




class interpolated_eos_density_and_charge_fraction:
    """
    A 2-D EoS interpolated from a table of baryon density and charge fraction.
    """
    def __init__(self, thermo, nb, Yq, method="cubic"):
        """
        Initialize the 2-D interpolated EoS.

        Parameters
        ----------
        thermo : pandas.DataFrame
            DataFrame containing the thermodynamic quantities.
        nb : pandas.DataFrame
            DataFrame containing the baryon density values.
        Yq : pandas.DataFrame
            DataFrame containing the charge fraction values, with column ``"Yq"``.
        method : str, optional
            Interpolation method to use (default is "cubic").
        """
        self.thermo = thermo
        self.nb = nb
        self.Yq = Yq
        self.method = method

        nb_vals = np.asarray(nb["nb"])   # (n_nb,)
        Yq_vals = np.asarray(Yq["Yq"])  # (n_Yq,)
        n_nb, n_Yq = len(nb_vals), len(Yq_vals)

        if "inb" in thermo.columns and "iYq" in thermo.columns:
            # CompOSE path: sort by (inb, iYq) → nb-outer, Yq-inner → shape (n_nb, n_Yq)
            thermo_s = thermo.sort_values(["inb", "iYq"])
            p_2d = thermo_s["p_per_nb"].values.reshape(n_nb, n_Yq)
            e_2d = thermo_s["e_per_nbmn_minus_1"].values.reshape(n_nb, n_Yq)
        else:
            # MUSES / meshgrid(nb, Yq) path: Yq-outer, nb-inner → transpose to (n_nb, n_Yq)
            p_2d = thermo["p_per_nb"].values.reshape(n_Yq, n_nb).T
            e_2d = thermo["e_per_nbmn_minus_1"].values.reshape(n_Yq, n_nb).T

        self.pressure_of_nB_and_yq = scipy.interpolate.RegularGridInterpolator(
            (nb_vals, Yq_vals), p_2d, method=method, bounds_error=False, fill_value=None
        )
        self.specific_internal_energy_of_nB_and_yq = scipy.interpolate.RegularGridInterpolator(
            (nb_vals, Yq_vals), e_2d, method=method, bounds_error=False, fill_value=None
        )
    @staticmethod
    def from_3d_compose_table(thermo, nb, T, Yq):
        """
        Create a 2-D interpolated EoS from a 3-D table by fixing the charge fraction.

        Parameters
        ----------
        thermo : pandas.DataFrame
            DataFrame containing the thermodynamic quantities.
        nb : pandas.DataFrame
            DataFrame containing the baryon density values.
        T : pandas.DataFrame
            DataFrame containing the temperature values.
        Yq : pandas.DataFrame
            DataFrame containing the charge fraction values, with column ``"Yq"``.

        Returns
        -------
        interpolated_eos_density_and_charge_fraction
            An instance of the 2-D interpolated EoS with fixed charge fraction.
        """
        import temperance.external.read_3d_compose_table as read_3d_compose_table  # lazy
        # Find the thermo under chemical equilibrium (minimizing free energy).
        thermo_eq = read_3d_compose_table.find_2d_eos_by_taking_T_equal_minT(thermo, nb, T)

        # Return an instance of the 2-D interpolated EoS.
        return interpolated_eos_density_and_charge_fraction(thermo_eq, nb, Yq)
    @staticmethod
    def from_muses_format(table, T_ref=None, M_N=939.565, n_nb=50, n_yq=20):
        """
        Create an interpolated_eos_density_and_charge_fraction from a MUSES-format table.

        The MUSES format is a 10-column headerless CSV/whitespace file with columns:
          1  Temperature (T)                       [MeV]
          2  Baryon chemical potential (mu_B)       [MeV]
          3  Strange chemical potential (mu_S)      [MeV]
          4  Electric charge chemical potential (mu_Q) [MeV]
          5  Baryon density (n_B)                  [1/fm^3]
          6  Strange density (n_S)                 [1/fm^3]
          7  Electric charge density (n_Q)         [1/fm^3]
          8  Energy density (epsilon)              [MeV/fm^3]
          9  Pressure (P)                          [MeV/fm^3]
         10  Entropy density (s)                   [1/fm^3]

        Parameters
        ----------
        table : str or pandas.DataFrame
            Path to the MUSES file, or a pre-loaded DataFrame.  If a path,
            the file is read with automatic separator detection (comma or
            whitespace).
        T_ref : float or None
            Temperature slice to select.  Defaults to the minimum temperature
            present in the file (i.e. the cold slice).
        M_N : float
            Nucleon mass [MeV] used to compute the dimensionless binding energy
            e / (n_B * M_N) - 1.  Default is the free neutron mass 939.565 MeV.
        n_nb : int
            Number of points in the regular baryon-density output grid.
        n_yq : int
            Number of points in the regular charge-fraction output grid.

        Returns
        -------
        interpolated_eos_density_and_charge_fraction
        """
        import pandas as pd
        from scipy.interpolate import griddata

        MUSES_COLS = [
            "T", "mu_B", "mu_S", "mu_Q",
            "n_B", "n_S", "n_Q",
            "e", "p",
            "s",
        ]

        if isinstance(table, str):
            df = pd.read_csv(
                table, header=None, names=MUSES_COLS,
                sep=r"\s+|,", engine="python",
            )
        else:
            df = table.copy()
            df.columns = MUSES_COLS[: len(df.columns)]

        # Select temperature slice
        if T_ref is None:
            T_ref = float(df["T"].min())
        df = df[np.isclose(df["T"], T_ref, atol=1e-8 * max(1.0, abs(T_ref)))].copy()
        df = df[df["n_B"] > 0.0].copy()   # drop vacuum rows

        # Derived quantities
        df["Y_Q"] = df["n_Q"] / df["n_B"]
        df["p_per_nb"] = df["p"] / df["n_B"]
        df["e_per_nbmn_minus_1"] = df["e"] / (df["n_B"] * M_N) - 1.0

        # Build a regular (n_B, Y_Q) output grid by interpolating the
        # scattered (n_B, Y_Q) points from the MUSES sweep.
        points = df[["n_B", "Y_Q"]].values

        nb_grid = np.linspace(df["n_B"].min(), df["n_B"].max(), n_nb)
        Yq_grid = np.linspace(df["Y_Q"].min(), df["Y_Q"].max(), n_yq)
        NB, YQ  = np.meshgrid(nb_grid, Yq_grid)
        grid_pts = np.column_stack([NB.ravel(), YQ.ravel()])

        p_grid = griddata(points, df["p_per_nb"].values,          grid_pts, method="linear")
        e_grid = griddata(points, df["e_per_nbmn_minus_1"].values, grid_pts, method="linear")

        thermo = pd.DataFrame({
            "p_per_nb":             p_grid,
            "e_per_nbmn_minus_1":   e_grid,
        })
        nb_df = pd.DataFrame({"nb": nb_grid})
        Yq_df = pd.DataFrame({"Yq": Yq_grid})

        return interpolated_eos_density_and_charge_fraction(thermo, nb_df, Yq_df)
        