"""
Radial and nonradial oscillation modes of neutron stars.

Two top-level modules:
  - NewtonianModes:    modes in Newtonian gravity (Cowling or full)
  - RelativisticModes: modes in full GR (fluid + spacetime perturbations)

Within NewtonianModes there is a helper class NewtonianTidalOverlap for
computing overlap integrals of eigenfunctions with the external tidal field.

Convention for mode labels
--------------------------
ell : int >= 0
    Angular degree. ell=0 -> radial, ell=1 -> dipole (spurious in Newtonian),
    ell>=2 -> nonradial (f, p, g modes).
m : int, |m| <= ell
    Azimuthal order.  Frequencies are m-degenerate for non-rotating stars,
    but m is kept for future extension to rotating stars.
n : int >= 0
    Radial order.  n=0 is the fundamental (f) mode, n>=1 are p-modes.
    Negative n labels g-modes in some conventions (not used here).

For GR only: w-modes (purely spacetime) are returned when ell >= 2 and the
solver is run in spacetime-perturbation mode.  Axial (odd-parity) modes are
computed by RelativisticModes.axial_modes: the strongly damped curvature and
interface w-modes of any star, and the weakly damped modes trapped in the
potential well of an ultracompact star (also trapped_axial_modes).  Polar
w-modes are not implemented yet.

Units: frequencies are in the units of the stellar model (geometric, 1/Msun
for temperance's models); convert with temperance.utilities.units
(OMEGA_TO_HZ for omega, MSUN_TO_S for damping times).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
import scipy.integrate
import scipy.interpolate
import scipy.optimize
from dataclasses import dataclass, field, replace
from typing import Optional

from .stellar_models import NewtonianStellarModel, RelativisticStellarModel


# ---------------------------------------------------------------------------
# Shared result types
# ---------------------------------------------------------------------------

@dataclass
class OscillationMode:
    """Container for a single oscillation mode solution."""
    ell: int
    m: int
    n: int
    omega: complex                     # angular frequency (units of the stellar model)
    frequency: float                   # Re(omega) / (2 pi), same units
    damping_time: Optional[float]      # 1 / |Im(omega)|, same units (None if undamped)
    xi_r: Optional[np.ndarray] = None  # radial displacement eigenfunction on radial grid
    xi_h: Optional[np.ndarray] = None  # horizontal displacement eigenfunction
    pressure_perturbation: Optional[np.ndarray] = None
    radial_grid: Optional[np.ndarray] = None  # r-coordinates for eigenfunctions
    mode_type: str = "unknown"         # "f", "p", "g", "w", or "radial"
    solver_info: dict = field(default_factory=dict)
    quality_factor: Optional[float] = None   # Re(omega) / (-2 Im(omega)) for damped modes
    trapped: Optional[bool] = None           # Re(omega)^2 inside a potential well (axial w-modes)

    @property
    def is_radial(self) -> bool:
        return self.ell == 0


@dataclass
class TidalOverlapResult:
    """Container for a tidal overlap integral."""
    ell: int
    n: int
    Q_nl: float          # dimensionless overlap integral Q_{n ell}
    kappa_nl: float      # effective tidal coupling constant
    mode: OscillationMode


@dataclass
class PotentialWell:
    """
    A well in the axial potential V_l(r): a minimum bounded on the outside
    by a barrier maximum.  Modes with V_min < Re(omega)^2 < V_max are
    trapped, leaking out only by tunnelling through the barrier.
    """
    exists: bool
    r_min: float = np.nan       # radius of the well minimum
    V_min: float = np.nan
    r_max: float = np.nan       # radius of the bounding barrier maximum
    V_max: float = np.nan
    barrier_location: str = ""  # "interior" / "exterior"


def _count_nodes(y: np.ndarray) -> int:
    """Count zero-crossings (nodes) in array y, ignoring exact zeros."""
    signs = np.sign(y[y != 0.0])
    return int(np.sum(np.diff(signs) != 0))

# ---------------------------------------------------------------------------
# Newtonian module
# ---------------------------------------------------------------------------

class NewtonianModes:
    """
    Compute oscillation modes of a neutron star in Newtonian gravity.

    The fluid perturbation equations (Cowling approximation or full, depending
    on ``cowling``) are solved as an eigenvalue problem on the stellar
    background provided by a TOV solution or Newtonian structure solution.

    Parameters
    ----------
    stellar_model : NewtonianStellarModel
        Solved Newtonian structure model providing r, rho, p, m, Gamma1 and
        equilibrium_cs2.  The perturbations are adiabatic (Gamma1); gradients
        of the background, such as d rho / dr in the Brunt-Vaisala frequency,
        follow the EoS (equilibrium_cs2), so a star with Gamma1 different from
        its equilibrium index is stratified.
    cowling : bool
        If True, freeze gravitational potential perturbations (Cowling
        approximation).  Faster but less accurate, especially for g-modes.
    """

    def __init__(self, stellar_model: NewtonianStellarModel, *, cowling: bool = True):
        self.model = stellar_model
        self.cowling = cowling
        self._build_interpolators()

    def _build_interpolators(self) -> None:
        """Build cubic interpolators for all background profile quantities."""
        m = self.model
        kw = dict(kind="linear", bounds_error=False, fill_value=0.0)
        self._rho_i    = scipy.interpolate.interp1d(m.r, m.rho,    **kw)
        self._p_i      = scipy.interpolate.interp1d(m.r, m.p,      **kw)
        self._m_i      = scipy.interpolate.interp1d(m.r, m.m,      **kw)
        self._equilibrium_cs2_i = scipy.interpolate.interp1d(m.r, m.equilibrium_cs2, **kw)
        self._Gamma1_i = scipy.interpolate.interp1d(m.r, m.Gamma1, **kw)

    # ------------------------------------------------------------------
    # Radial modes  (ell = 0)
    # ------------------------------------------------------------------

    def radial_mode_rhs(self, r: float, Z: np.ndarray, omega2: float, version_1: bool = False) -> list:
        """
        RHS of the Newtonian radial oscillation ODE.

        Cowling (self.cowling=True): state = [y1, y2], delta_phi frozen to zero.
        Full    (self.cowling=False): state = [y1, y2, y4], y4 = d(delta_phi)/dr.

        Variables
        ---------
        y1 = xi_r                      (radial displacement)
        y2 = -delta_p                  (Gamma1*p * div xi, Lagrangian pressure pert.)
        y4 = d(delta_phi)/dr           (gradient of gravitational potential pert.)

        Equations
        ---------
            dy1/dr = y2 / (Gamma1*p) - 2*y1/r
            dy2/dr = + 4/r * dp/dr * y1 - omega^2 * rho * y1 [- 4*pi*rho^2*y1 if Cowling]
            dy4/dr = 4*pi*(rho*g/cs_eq^2*y1 - rho/(Gamma1*p)*y2) - 2*y4/r
                                                       [only in full case]

        The 4*pi*rho term in dy2 comes from d(g)/dr in the *background* Poisson
        equation and is present in both Cowling and full versions.  In dy4 the
        Eulerian density perturbation is Delta rho - xi_r d rho/dr, where the
        background gradient d rho/dr = -rho g / cs_eq^2 uses the equilibrium
        sound speed.
        """
        rho = float(self._rho_i(r))
        p   = float(self._p_i(r))
        G1  = float(self._Gamma1_i(r))
        m_r = float(self._m_i(r))
        cs2 = float(self._equilibrium_cs2_i(r))

        g   = m_r / r**2
        G1p = G1 * p

        y1, y2 = Z[0], Z[1]
        y4 = 0.0 if self.cowling else float(Z[2])

        dy1 = y2 / G1p - 2.0 * y1 / r
        dy2 =  -4/r * g * rho * y1 - rho * omega2 * y1 

        if self.cowling:
            return [dy1, dy2 - 4 * np.pi * rho**2 * y1]

        delta_rho = rho * g / cs2 * y1 - rho / G1p * y2
        dy4 = 4.0 * np.pi * delta_rho - 2.0 * y4 / r
        return [dy1, dy2, dy4]

    def _shoot_radial(self, omega2: float):
        """
        Integrate radial equations from center to surface for trial omega^2.

        Returns
        -------
        r_grid  : ndarray
        y1      : ndarray   xi_r on r_grid
        y2_surf : float     -delta_p at r=R  (eigenvalue condition: must be 0)
        """
        m = self.model
        r0, r1 = m.r[0], m.r[-2]   # start just off centre, stop just inside surface

        rho_c = float(self._rho_i(r0))
        G1_c  = float(self._Gamma1_i(r0))
        p_c   = float(self._p_i(r0))

        # Near-centre Taylor expansion (xi_r = r, div xi = 3 => y2 = 3 Gamma1 p):
        y1_0 = r0
        y2_0 = 3.0 * G1_c * p_c
        # delta_phi ~ const - (2*pi*rho_c/3)*r^2, so y4 = d(delta_phi)/dr ~ -4*pi*rho_c*r
        ic = [y1_0, y2_0] if self.cowling else [y1_0, y2_0, -4.0 * np.pi * rho_c * r0]

        sol = scipy.integrate.solve_ivp(
            lambda r, Z: self.radial_mode_rhs(r, Z, omega2),
            [r0, r1], ic,
            method="RK45", dense_output=False,
            # rtol=1e-9, atol=1e-11,
            # max_step=(r1 - r0) / 200,
        )
        return sol.t, sol.y[0], float(sol.y[1, -1])

    def find_single_radial_mode(self, omega_guess: float) -> OscillationMode:
        """
        Find the radial mode nearest to omega_guess by root-finding on the
        surface boundary condition y2(R) = 0.  This corresponds to Delta p = 0 at the surface.

        Parameters
        ----------
        omega_guess : float
            Initial guess for the angular eigenfrequency (geometric units).

        Returns
        -------
        OscillationMode
            ell=0, m=0; n is inferred from node count of xi_r.
        """
        omega2_guess = omega_guess**2

        def bc(omega2):
            _, _, y2s = self._shoot_radial(omega2)
            print(f"omega^2 = {omega2:.4g}, surface BC = {y2s:.4g}")
            return y2s

        # Bracket by stretching the guess ±50 %
        lo, hi = 0.5 * omega2_guess, 1.5 * omega2_guess
        # Widen until we have a sign change
        for _ in range(20):
            if bc(lo) * bc(hi) < 0:
                break
            lo *= 0.5
            hi *= 2.0
        else:
            raise RuntimeError(
                f"Could not bracket a root near omega_guess={omega_guess:.4g}. "
                "Try a different initial guess."
            )

        omega2_found = scipy.optimize.brentq(bc, lo, hi, xtol=1e-16, rtol=1e-10)
        r_grid, y1, _ = self._shoot_radial(omega2_found)
        n_nodes = _count_nodes(y1)
        print(f"Found root: omega^2 = {omega2_found:.6g}, n_nodes = {n_nodes}")
        omega_found = np.sqrt(complex(omega2_found))

        return OscillationMode(
            ell=0, m=0, n=n_nodes,
            omega=complex(omega_found),
            frequency=omega_found / (2.0 * np.pi),
            damping_time=None,
            xi_r=y1 / np.abs(y1).max(),
            radial_grid=r_grid,
            mode_type="radial",
            solver_info={"omega2": omega2_found},
        )

    def compute_radial_mode(self, n: int, n_scan: int = 300) -> OscillationMode:
        """
        Compute the n-th Newtonian radial oscillation mode (ell=0).

        Scans omega^2 from near zero up to a generous upper bound, locates all
        sign changes in the surface boundary condition y2(R), then refines the
        n-th bracket with Brent's method.  The radial order is verified by
        counting nodes in xi_r.

        Parameters
        ----------
        n : int >= 0
            Radial order.  n=0 has no nodes (fundamental), n=1 has one node, …
        n_scan : int
            Number of trial frequencies used in the initial scan.

        Returns
        -------
        OscillationMode
            ell=0, m=0, mode_type='radial'.
        """
        m = self.model
        # Characteristic dynamical frequency scale
        omega_char = float(np.sqrt(m.M / m.R**3))
        # This could be bad if very close to the maximum mass, some modes will flip sign
        omega2_min = -omega_char**2
        # Upper bound: empirically (n+2)*pi overtone multiples with a safety factor
        omega2_max = ((n + 3) * np.pi * omega_char) ** 2 * 4.0

        omega2_scan = np.linspace(omega2_min, omega2_max, n_scan)

        def bc(omega2):
            _, _, y2s = self._shoot_radial(omega2)
            return y2s

        bc_vals = np.array([bc(o2) for o2 in omega2_scan])

        # Find brackets where bc changes sign
        brackets = []
        for i in range(len(bc_vals) - 1):
            if np.isfinite(bc_vals[i]) and np.isfinite(bc_vals[i + 1]):
                if bc_vals[i] * bc_vals[i + 1] < 0.0:
                    brackets.append((omega2_scan[i], omega2_scan[i + 1]))

        if n >= len(brackets):
            raise ValueError(
                f"Mode n={n} not found: only {len(brackets)} mode(s) detected "
                f"in omega^2 range [{omega2_min:.3g}, {omega2_max:.3g}]. "
                "Increase n_scan or increase the scan range via omega2_max."
            )

        lo, hi = brackets[n]
        omega2_found, diagnostics = scipy.optimize.brentq(bc, lo, hi, xtol=1e-16, rtol=1e-10, full_output=True)
        r_grid, y1, _ = self._shoot_radial(omega2_found)
        n_nodes = _count_nodes(y1)
        omega_found = np.sqrt(complex(omega2_found))

        return OscillationMode(
            ell=0, m=0, n=n_nodes,
            omega=complex(omega_found),
            frequency=omega_found / (2.0 * np.pi),
            damping_time=None,
            xi_r=y1 / np.abs(y1).max(),
            radial_grid=r_grid,
            mode_type="radial",
            solver_info={"omega2": omega2_found, "n_nodes_found": n_nodes},
        )

    def compute_radial_spectrum(self, n_max: int) -> list[OscillationMode]:
        """Return the first n_max+1 radial modes (n=0 … n_max)."""
        # This implementation is bad: it should look for modes and regardless of 
        # which it finds store it as long as it hasn't already been found.
        return [self.compute_radial_mode(n) for n in range(n_max + 1)]

    # ------------------------------------------------------------------
    # Nonradial modes  (ell >= 2)
    # ------------------------------------------------------------------

    def _nonradial_central_ic(self, x0: float, ell: int, config=1) -> list:
        """
        Near-centre Taylor initial conditions for the Newtonian nonradial ODE.

        The regular solution near r = 0 behaves as r^ell for the displacement.
        For the Cowling approximation (self.cowling=True) the state is [y1, y2];
        for the full system (self.cowling=False) the state is [y1, y2, y3, y4].

        Variables follow the Christensen-Dalsgaard convention (see
        compute_nonradial_mode docstring):
            y1 = xi_r / r
            y2 = ell*(ell+1)/R * xi_h     (horizontal displacement combination)
            y3 = -x phi' / (g r)          (potential perturbation; full only)
            y4 = x^2 d/dx(y3/x)           (potential gradient; full only)

        Returns
        -------
        list of float
            Initial condition vector at r = r0.
        """
        if config == 1:
            return np.array([1, ell+1, 0, 0]) * x0**(ell-1)
        elif config == 2:
            return np.array([1, ell+1, 1, ell-2]) * x0**(ell-1)
        
        raise ValueError(f"Invalid config {config} for nonradial central IC.")
    def _nonradial_boundary_ic(self, x1: float, ell: int, config: int, sigma: float) -> list:
        """
        Near-surface Taylor initial conditions for the Newtonian nonradial ODE.

        The regular solution near r = R behaves as (R-r)^s with s = l-1.  The
        state vector is the same as for the central IC.

        Returns
        -------
        list of float
            Initial condition vector at r = r1.
        """
        if config == 1:
            return np.array([1, ell * (ell+1) / sigma**2, 0, 0])
        elif config == 2:
            return np.array([1, 0.0, 1, -ell])
        
        raise ValueError(f"Invalid config {config} for nonradial boundary IC.")
    

    def nonradial_mode_rhs(self, x: float, Z: np.ndarray, omega2: float, ell: int) -> list:
        """
        RHS of the Newtonian nonradial oscillation ODE system.

        Independent variable is x = r/R in [0, 1].  Internally r = x*R.

        Cowling (self.cowling=True):  state Z = [y1, y2],       phi' frozen.
        Full    (self.cowling=False): state Z = [y1, y2, y3, y4].

        Variables (Christensen-Dalsgaard convention):
            y1 = xi_r / r
            y2 = ell*(ell+1)/R * xi_h
            y3 = -x phi' / (g r)          (full only)
            y4 = x^2 d/dx(y3/x)           (full only)

        sigma^2 = omega^2 R^3 / (G M) is the dimensionless eigenfrequency;
        omega2 = sigma^2 * G*M/R^3 is passed directly.

        Parameters
        ----------
        x : float
            Dimensionless radius x = r/R in [0, 1].
        Z : ndarray
            Current state vector (length 2 for Cowling, 4 for full).
        omega2 : float
            Trial angular eigenfrequency squared.
        ell : int
            Angular degree (>= 2).

        Returns
        -------
        list of float
            dZ/dx evaluated at x.
        """
        R   = self.model.R
        r   = x * R

        rho = float(self._rho_i(r))
        p   = float(self._p_i(r))
        G1  = float(self._Gamma1_i(r))
        m_r = float(self._m_i(r))
        cs2 = float(self._equilibrium_cs2_i(r))

        # Christensen-Dalsgaard structure coefficients (G=1, Newtonian)
        # V_g = -1/Gamma1 * dlnp/dlnr = G m rho / (Gamma1 p r)
        V_g = m_r * rho / (G1 * p * r)
        # U = c1 = 4 pi r^3 rho / m
        U   = 4.0 * np.pi * r**3 * rho / m_r
        # A = 1/Gamma1 dlnp/dlnr - dlnrho/dlnr; using HSE and drho/dr = dp/(cs2 dr),
        # with the background gradient along the EoS (equilibrium cs2).  A = N^2 r / g
        # vanishes when Gamma1 equals the equilibrium index and is > 0 when stably stratified.
        A   = m_r / r * (1.0 / cs2 - rho / (G1 * p))
        # eta = l(l+1) g / (omega^2 r) = l(l+1) m / (omega^2 r^3)
        ll1 = ell * (ell + 1)
        eta = ll1 * m_r / (omega2 * r**3)

       

        # Equations (11-14): x dy/dx = (...), so dy/dx = (...) / x
        if self.cowling:
            y1, y2 = Z[0], Z[1]
            dy1 = ((V_g - 2.0) * y1 + (1.0 - V_g / eta) * y2) / x
            dy2 = ((ll1 - eta * A) * y1 + (A - 1.0) * y2) / x
            return [dy1, dy2]

        y1, y2, y3, y4 = Z[0], Z[1], Z[2], Z[3]
        dy1 = ((V_g - 2.0) * y1 + (1.0 - V_g / eta) * y2 - V_g * y3) / x
        dy2 = ((ll1 - eta * A) * y1 + (A - 1.0) * y2 + eta * A * y3) / x
        dy3 = (y3 + y4) / x
        dy4 = (-A * U * y1 - U * V_g / eta * y2
               + (ll1 + U * (A - 2.0) + U * V_g) * y3
               + 2.0 * (1.0 - U) * y4) / x
        return [dy1, dy2, dy3, dy4]

    def _shoot_nonradial(self, omega2: float, ell: int, reconstruct: bool = False):
        """
        Integrate nonradial equations from centre to surface for trial omega^2.

        Construct 4 solutions:
        Config 1 and 2 from the center
        and Config 1 and 2 from the surface.
        Then match them at an intermediate point (arbitrary, but for simplicity half the radius)
        Parameters
        ----------
        omega2 : float
            Trial angular eigenfrequency squared.
        ell : int
            Angular degree.
        reconstruct : bool
            If True and not Cowling, find the null-space linear combination of
            the two center solutions that satisfies the surface BCs and
            integrate it from centre to surface.  Should be True only when
            called at a converged eigenvalue (to recover the eigenfunction).
            Ignored in the Cowling approximation (always correct there).

        Returns
        -------
        x_grid  : ndarray   dimensionless radii x = r/R from the center integration
        y1      : ndarray   xi_r / r on x_grid  (center config-1 solution)
        bc      : float     eigenvalue condition:
                            Cowling -> y2 at the surface (must vanish)
                            Full    -> det of normalized 4x4 matching matrix (must vanish)
        """
        m    = self.model
        R    = m.R
        M    = m.M

        x0 = m.r[0]  / R    # dimensionless center start (just off r=0)
        x1 = m.r[-2] / R    # dimensionless surface stop  (just inside R)
        x_m = 0.5            # matching point

        ode = lambda x, Z: self.nonradial_mode_rhs(x, Z, omega2, ell)

        # ------------------------------------------------------------------
        # Cowling approximation: simple center -> surface shooting.
        # Eigenvalue condition: y2(x=x1) = 0  (Delta p = 0 at surface).
        # ------------------------------------------------------------------
        if self.cowling:
            ic = self._nonradial_central_ic(x0, ell, config=1)[:2]
            sol = scipy.integrate.solve_ivp(
                ode, [x0, x1], ic, method="RK45",
            )
            return sol.t, sol.y[0], float(sol.y[1, -1])

        # ------------------------------------------------------------------
        # Full system: 2-sided matching at x_m.
        #
        # Dimensionless frequency sigma^2 = omega^2 R^3 / (G M).
        # Use abs so the IC formula sigma^-2 stays finite while scanning
        # negative omega^2 (g-mode / stability regime).
        # ------------------------------------------------------------------
        sigma = np.sqrt(abs(omega2) * R**3 / M)

        # Center config 1: integrate to surface with dense output so we can
        # cheaply evaluate the state at x_m without a separate integration.
        ic_c1  = self._nonradial_central_ic(x0,  ell, config=1)
        sol_c1 = scipy.integrate.solve_ivp(
            ode, [x0, x1], ic_c1, method="RK45", dense_output=True,
        )
        Z_c1 = sol_c1.sol(x_m)   # 4-vector at matching point

        # Center config 2: integrate only to matching point
        ic_c2  = self._nonradial_central_ic(x0,  ell, config=2)
        sol_c2 = scipy.integrate.solve_ivp(
            ode, [x0, x_m], ic_c2, method="RK45",
        )
        Z_c2 = sol_c2.y[:, -1]

        # Surface configs: integrate backward from surface to matching point
        ic_s1  = self._nonradial_boundary_ic(x1, ell, config=1, sigma=sigma)
        sol_s1 = scipy.integrate.solve_ivp(
            ode, [x1, x_m], ic_s1, method="RK45",
        )
        Z_s1 = sol_s1.y[:, -1]

        ic_s2  = self._nonradial_boundary_ic(x1, ell, config=2, sigma=sigma)
        sol_s2 = scipy.integrate.solve_ivp(
            ode, [x1, x_m], ic_s2, method="RK45",
        )
        Z_s2 = sol_s2.y[:, -1]

        # ------------------------------------------------------------------
        # Matching matrix: columns are the 4 solution vectors at x_m.
        # Eigenvalue condition: det = 0.
        # Normalize each column to prevent scale differences from swamping
        # the determinant.
        # ------------------------------------------------------------------
        mat   = np.column_stack([Z_c1, Z_c2, Z_s1, Z_s2])
        norms = np.linalg.norm(mat, axis=0)
        norms[norms == 0.0] = 1.0
        det   = np.linalg.det(mat / norms)

        if not reconstruct:
            return sol_c1.t, sol_c1.y[0], det

        # Reconstruct the true eigenfunction: find the null vector of the
        # (column-normalised) matching matrix.  The null vector v gives
        # coefficients for [c1, c2, s1, s2]; mapping back through the column
        # norms gives the weights for the original (un-normalised) solutions.
        _, _, Vt = np.linalg.svd(mat / norms)
        print(mat)
        print("norms are", norms)
        v = Vt[-1]                          # approximate null vector
        a1 = v[0] / norms[0]
        a2 = v[1] / norms[1]

        ic_eigen = a1 * np.asarray(ic_c1, dtype=float) + a2 * np.asarray(ic_c2, dtype=float)
        sol_eigen = scipy.integrate.solve_ivp(ode, [x0, x1], ic_eigen, method="RK45")
        return sol_eigen.t, sol_eigen.y[0], det

    def find_single_nonradial_mode(self, ell: int, m: int, omega_guess: float) -> OscillationMode:
        """
        Find the nonradial mode nearest to omega_guess by root-finding on the
        surface boundary condition.

        Brackets the root by stretching the initial guess, then refines with
        Brent's method.  The radial order n is inferred from the node count
        of xi_r after convergence.

        Parameters
        ----------
        ell : int >= 2
            Angular degree.
        m : int
            Azimuthal order (|m| <= ell); stored in result, does not affect
            the eigenvalue for non-rotating stars.
        omega_guess : float
            Initial guess for the angular eigenfrequency (rad/s or geometric
            units consistent with the stellar model).

        Returns
        -------
        OscillationMode
            ell, m as given; n inferred from node count; damping_time=None.
        """
        omega2_guess = omega_guess ** 2

        def match(omega2):
            _, _, val = self._shoot_nonradial(omega2, ell)
            return val

        lo, hi = 0.5 * omega2_guess, 1.5 * omega2_guess
        for _ in range(20):
            if match(lo) * match(hi) < 0:
                break
            lo *= 0.5
            hi *= 2.0
        else:
            raise RuntimeError(
                f"Could not bracket a root near omega_guess={omega_guess:.4g}. "
                "Try a different initial guess."
            )

        omega2_found = scipy.optimize.brentq(match, lo, hi, xtol=1e-16, rtol=1e-10)

        x_grid, y1, _ = self._shoot_nonradial(omega2_found, ell, reconstruct=True)
        n_nodes = _count_nodes(y1)
        omega_found = np.sqrt(complex(omega2_found))
        mode_type = "f" if n_nodes == 0 else "p"

        return OscillationMode(
            ell=ell, m=m, n=n_nodes,
            omega=complex(omega_found),
            frequency=omega_found / (2.0 * np.pi),
            damping_time=None,
            xi_r=y1 / np.abs(y1).max(),
            radial_grid=x_grid * self.model.R,
            mode_type=mode_type,
            solver_info={"omega2": omega2_found},
        )

    def compute_nonradial_mode(
        self, ell: int, m: int, n: int, *, mode_family: str = "p"
    ) -> OscillationMode:
        """
        Compute a nonradial oscillation mode with given (ell, m, n).

        Solves the coupled system for fluid perturbations (xi_r, xi_h, p').
        In the Cowling approximation this reduces to the two-variable
        Cowling equations; otherwise the full four-variable system including
        the potential perturbation phi' is used.

        Follow the approach outlined in https://arxiv.org/pdf/0710.3106 (Christensen-Dalsgaard 2007)

        Define the following variables
        x = r/R
        A1 = q/x^3 [q = m(r)/M]
        A2 = V_g = -1/Gamma1 * dlnp/dlnr = G * m * rho / (Gamma1 * p * r)
        A3 = Gamma1
        A4 = A = 1/Gamma1 * dlnp/dlnr - dlnrho/dlnr = N^2 / (g/R)  ( N the Brunt-Vaisala frequency)
        A5 = c1 = 4 pi * r^3 * rho / m

        The system consists of the following ODEs for the state vector Y = [y1, y2, y3, y4] where
        y1 = xi_r / r
        y2 = x * (p'/rho + phi') * (l(l+1) / omega^2 r^2) = (l)(l+1) / R * xi_h
        y3 = -x phi'/(gr)
        y4 = x^2 d/dx(y3/x)

        omega^2 = GM/R^3 * sigma^2  defines the dimensionless frequnecy sigma

        
        Parameters
        ----------
        ell : int >= 2
            Angular degree.
        m : int
            Azimuthal order; must satisfy |m| <= ell.  Frequency is
            m-independent for non-rotating stars; the parameter is stored
            in the result for bookkeeping.
        n : int >= 0
            Radial order.  n=0 selects the fundamental (f) mode,
            n=1,2,... select p-modes.  Negative values may be used
            for g-mode families in future extensions.
        mode_family : {"p", "g", "f"}
            Which branch of the spectrum to target.  "f" is equivalent
            to n=0 on the p-branch.

        Returns
        -------
        OscillationMode
        """
        if ell < 2:
            raise ValueError(
                f"Nonradial modes require ell >= 2; got ell={ell}. "
                "Use compute_radial_mode for ell=0."
            )
        if abs(m) > ell:
            raise ValueError(f"|m|={abs(m)} > ell={ell}")

        mod = self.model
        omega_char = float(np.sqrt(mod.M / mod.R**3))
        omega2_min = 1e-4 * omega_char**2
        omega2_max = ((n + 3) * np.pi * omega_char) ** 2 * 4.0

        n_scan = 300
        omega2_scan = np.linspace(omega2_min, omega2_max, n_scan)

        def match(omega2):
            _, _, val = self._shoot_nonradial(omega2, ell)
            return val

        match_vals = np.array([match(o2) for o2 in omega2_scan])

        brackets = []
        for i in range(len(match_vals) - 1):
            if np.isfinite(match_vals[i]) and np.isfinite(match_vals[i + 1]):
                if match_vals[i] * match_vals[i + 1] < 0.0:
                    brackets.append((omega2_scan[i], omega2_scan[i + 1]))

        if n >= len(brackets):
            raise ValueError(
                f"Mode n={n} not found: only {len(brackets)} mode(s) detected "
                f"in omega^2 range [{omega2_min:.3g}, {omega2_max:.3g}]. "
                "Increase n_scan or widen the scan range."
            )

        lo, hi = brackets[n]
        omega2_found, diagnostics = scipy.optimize.brentq(
            match, lo, hi, xtol=1e-16, rtol=1e-10, full_output=True
        )

        x_grid, y1, _ = self._shoot_nonradial(omega2_found, ell, reconstruct=True)
        n_nodes = _count_nodes(y1)
        omega_found = np.sqrt(complex(omega2_found))
        mode_type = "f" if n_nodes == 0 else "p"

        return OscillationMode(
            ell=ell, m=m, n=n_nodes,
            omega=complex(omega_found),
            frequency=omega_found / (2.0 * np.pi),
            damping_time=None,
            xi_r=y1 / np.abs(y1).max(),
            radial_grid=x_grid * mod.R,
            mode_type=mode_type,
            solver_info={"omega2": omega2_found, "n_nodes_found": n_nodes},
        )

    def compute_nonradial_spectrum(
        self, ell: int, n_max: int, *, mode_family: str = "p"
    ) -> list[OscillationMode]:
        """Return modes n=0 … n_max for given ell (m=0 by convention)."""
        return [
            self.compute_nonradial_mode(ell, 0, n, mode_family=mode_family)
            for n in range(n_max + 1)
        ]


class NewtonianTidalOverlap:
    """
    Compute overlap integrals of oscillation eigenfunctions with the
    external tidal field.

    The dimensionless overlap integral Q_{n ell} controls the tidal
    excitability of each mode and appears in the dynamical tide response
    of the star.  For a mode with eigenfunction xi and tidal potential U_ell:

        Q_{n ell} = (1/MR^ell) * integral_0^R rho * xi_r * dU_ell/dr r^2 dr

    plus a surface term from the horizontal displacement.

    Parameters
    ----------
    stellar_model : NewtonianStellarModel
        Same background model passed to NewtonianModes.
    mode_calculator : NewtonianModes
        Instance used to obtain (or reuse) eigenfunctions.
    """

    def __init__(self, stellar_model: NewtonianStellarModel, mode_calculator: NewtonianModes):
        self.model = stellar_model
        self.modes = mode_calculator

    def compute_overlap(self, ell: int, n: int) -> TidalOverlapResult:
        """
        Compute the tidal overlap integral Q_{n ell} for the mode (ell, n).

        Retrieves or computes the eigenfunction for mode (ell, m=0, n), then
        evaluates the radial integral of the eigenfunction against the tidal
        potential U_ell ~ r^ell P_ell(cos theta).

        Parameters
        ----------
        ell : int >= 2
            Angular degree of the tidal harmonic.
        n : int >= 0
            Radial order of the mode.

        Returns
        -------
        TidalOverlapResult
            Contains Q_nl, kappa_nl, and the underlying OscillationMode.
        """
        raise NotImplementedError

    def compute_overlap_spectrum(
        self, ell: int, n_max: int
    ) -> list[TidalOverlapResult]:
        """Return overlap integrals for modes n=0 … n_max at given ell."""
        return [self.compute_overlap(ell, n) for n in range(n_max + 1)]

    def effective_tidal_coupling(self, ell: int, n_max: int) -> float:
        """
        Compute the total effective tidal coupling constant kappa_ell by
        summing contributions from modes n=0 … n_max.

        This is related to the static tidal Love number k_ell in the limit
        that all mode frequencies are large compared to the tidal frequency.

        Parameters
        ----------
        ell : int >= 2
        n_max : int
            Truncation order for the mode sum.

        Returns
        -------
        float
            Sum_{n=0}^{n_max} kappa_{n ell}.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# The Regge-Wheeler exterior
# ---------------------------------------------------------------------------

def _regge_wheeler_series(omega, ell, M, r, n_series):
    """
    Asymptotic series of the outgoing Regge-Wheeler solution,
    Z = e^{i omega r*} u with u = sum_k a_k r^{-k}, a_0 = 1 and

        2 i omega (k+1) a_{k+1} = [k(k+1) - l(l+1)] a_k - 2M (k^2 - 4) a_{k-1}.

    Returns (u, du/dr) at r (complex r allowed).
    """
    L = ell * (ell + 1)
    a = np.zeros(n_series + 1, dtype=complex)
    a[0] = 1.0
    a[1] = -L / (2j * omega)
    for k in range(1, n_series):
        a[k + 1] = ((k * (k + 1) - L) * a[k] - 2.0 * M * (k * k - 4) * a[k - 1]) / (2j * omega * (k + 1))
    k = np.arange(n_series + 1)
    return np.sum(a * r ** (-k)), np.sum(-k * a * r ** (-k - 1.0))


def regge_wheeler_outgoing(omega, ell: int, M: float, r: float, *, theta: float | None = None,
                           n_series: int = 24, rtol: float = 1e-11):
    """
    The purely outgoing solution of the Regge-Wheeler (axial, spin 2)
    equation outside a spherically symmetric body of mass M,

        d^2 Z / dr*^2 + [omega^2 - (1 - 2M/r)(l(l+1)/r^2 - 6M/r^3)] Z = 0,

    r* = r + 2M ln(r / 2M - 1), normalised so that Z -> e^{i omega r*} as
    r -> infinity (time dependence e^{-i omega t}, so damped modes have
    Im(omega) < 0).  Returns (Z, dZ/dr*) at the real radius r > 2M.

    The solution starts from its asymptotic series (_regge_wheeler_series)
    far out along the complex ray r + s e^{i theta}, s > 0, and is
    integrated back to r.  On the ray the outgoing solution decays outward
    like e^{-s Im(omega e^{i theta})}, so whatever ingoing solution the
    truncated series lets in is suppressed on the way back, however
    strongly damped the mode.  (On the real axis the ingoing part instead
    grows by e^{2 |Im omega| (r*_far - r*)}, which only weakly damped modes
    tolerate.)  The default theta = pi/2 - arg(omega)/2 gives
    Im(omega e^{i theta}) = |omega| cos(arg(omega)/2) > |omega|/sqrt(2)
    for |arg omega| < pi/2; the ray stays in the upper half plane, away from
    the singular points r = 0 and r = 2M.  Continuing into the complex r
    plane follows Andersson (1992) and Andersson, Kokkotas & Schutz (1995),
    who integrate a phase-amplitude form along anti-Stokes lines (where the
    two solutions are comparable); here the ray is instead one along which
    the outgoing solution dies away.

    Parameters
    ----------
    omega : complex
        Frequency (units of 1/M_unit, e.g. 1/Msun), with Re(omega) > 0.
    ell : int >= 2
    M : float
        Mass of the body (same units).
    r : float
        Real radius > 2M where the solution is returned, e.g. the surface.
    theta : float, optional
        Direction of the ray; must make Im(omega e^{i theta}) > 0.
    n_series : int
        Terms of the asymptotic series.
    rtol : float
        Relative tolerance of the integration.
    """
    omega = complex(omega)
    if theta is None:
        theta = 0.5 * np.pi - 0.5 * np.angle(omega)
    direction = np.exp(1j * theta)
    kappa = (omega * direction).imag            # decay rate of the outgoing solution along the ray
    if kappa <= 0.0:
        raise ValueError("theta must make Im(omega e^{i theta}) > 0")
    L = ell * (ell + 1)
    # far enough that the outgoing solution has decayed by e^{-25} and that
    # |omega r| is well beyond the angular barrier, where the series holds
    s_max = max(25.0 / kappa, 50.0 * M, 3.0 * (ell + 1) / abs(omega))
    r_far = r + s_max * direction
    u, du = _regge_wheeler_series(omega, ell, M, r_far, n_series)
    y = np.array([u, 1j * omega * u + (1.0 - 2.0 * M / r_far) * du], dtype=complex)
    w2 = omega**2

    def rhs(s, y):
        x = r + s * direction
        f = 1.0 - 2.0 * M / x
        V = f * (L / x**2 - 6.0 * M / x**3)
        return [direction * y[1] / f, direction * (V - w2) * y[0] / f]

    # the solution grows by ~e^{kappa s} on the way in: integrate in pieces,
    # renormalising, and restore the scale (and e^{i omega r*}) at the end
    log_scale = 1j * omega * (r_far + 2.0 * M * np.log(r_far / (2.0 * M) - 1.0))
    edges = np.linspace(s_max, 0.0, int(np.ceil(kappa * s_max / 200.0)) + 1)
    for s0, s1 in zip(edges[:-1], edges[1:]):
        sol = scipy.integrate.solve_ivp(rhs, (s0, s1), y, method="DOP853", rtol=rtol, atol=1e-30)
        y = sol.y[:, -1]
        norm = np.max(np.abs(y))
        y = y / norm
        log_scale += np.log(norm)
    return y[0] * np.exp(log_scale), y[1] * np.exp(log_scale)


# ---------------------------------------------------------------------------
# Relativistic module
# ---------------------------------------------------------------------------

class RelativisticModes:
    """
    Compute oscillation modes of a neutron star in full general relativity.

    Implemented:
      - radial modes (compute_radial_mode);
      - axial (odd-parity) quasinormal modes, which for a non-rotating
        perfect-fluid star are pure spacetime w-modes: a single wave
        equation with the Regge-Wheeler potential outside the star
        (axial_modes, trapped_axial_modes, find_axial_mode).  They need only
        the background metric and e, p, m, so they work for any spherically
        symmetric model with the RelativisticProfile accessors (TOV stars,
        UniformDensityStellarModel, TolmanVIIStellarModel,
        PrescribedDensityStellarModel).
    Not implemented yet: polar (even-parity) nonradial modes, i.e. the
    fluid f, p, g modes (Lindblom & Detweiler 1983; Detweiler & Lindblom
    1985) and polar w-modes (Zerilli equation outside the star).

    Parameters
    ----------
    stellar_model : RelativisticStellarModel or RelativisticProfile
        Solved model providing r, rho, p, e, Gamma1, m, nu, lam (the
        EoS-free benchmark models have no rho, cs2 or Gamma1, which only the
        radial modes need).
    include_spacetime : bool
        If True, couple fluid and spacetime perturbations (full problem).
        If False, freeze metric perturbations (GR Cowling approximation).
    """

    # Above this Q the root of axial_wronskian no longer resolves Im(omega):
    # the leakage is a ~1/Q effect in the Wronskian, whose noise floor is
    # ~1e-10 to 1e-12.  Trapped modes beyond it (or whose root has Im(omega)
    # >= 0) take Q from flux_quality_factor instead, or failing that from
    # the WKB estimate; solver_info["quality_factor_method"] says which.
    trapped_root_Q_max = 1e10

    def __init__(self, stellar_model: RelativisticStellarModel, *, include_spacetime: bool = True):
        self.model = stellar_model
        self.include_spacetime = include_spacetime
        self._axial_cache = {}
        self._trapped_cache = {}
        self._axial_modes_cache = {}
        self._build_interpolators()

    def _build_interpolators(self) -> None:
        """
        Build cubic interpolators for the background profiles.  Models
        without an EOS (e.g. UniformDensityStellarModel) have no rho, cs2 or
        Gamma1; those interpolators are then None, which is fine for the
        axial modes but not for the fluid (radial) modes.
        """
        m = self.model
        kw = dict(kind="cubic", bounds_error=False, fill_value=0.0)
        def interpolator(values):
            return None if values is None else scipy.interpolate.interp1d(m.r, values, **kw)
        self._rho_i    = interpolator(m.rho)
        self._p_i      = interpolator(m.p)
        self._e_i      = interpolator(m.e)
        self._m_i      = interpolator(m.m)
        self._cs2_i    = interpolator(m.cs2)
        self._Gamma1_i = interpolator(m.Gamma1)
        self._nu_i     = interpolator(m.nu)
        self._lam_i    = interpolator(m.lam)
        # dν/dr from the TOV equation: (m + 4π r³ p) / (r² (1 − 2m/r))
        with np.errstate(divide="ignore", invalid="ignore"):
            dnu_dr = np.where(m.r > 0, (m.m + 4.0 * np.pi * m.r**3 * m.p)
                              / (m.r**2 * (1.0 - 2.0 * m.m / m.r)), 0.0)
        self._dnu_dr_i = interpolator(dnu_dr)

    # ------------------------------------------------------------------
    # Radial modes  (ell = 0)
    # ------------------------------------------------------------------

    def radial_mode_rhs(self, r: float, Z: np.ndarray, omega2: float) -> list:
        """
        RHS of the GR radial oscillation ODE 
        See https://journals.aps.org/prd/pdf/10.1103/PhysRevD.108.103035.

        The situation is morally speaking identical to the Newtonian case

        State vector Z = [y1, y2] where
            y1 = ...  (Displacement, xi)
            y2 = ...  (Lagrangian pressure perturbation, Delta p)

        Background quantities available via self._*_i interpolators:
            rho, p, e, m, cs2, Gamma1, nu, lam

        where  e^{2 lam} = 1/(1 - 2m/r),  e^{2 nu} = -g_tt.

        """
        # Get background quantities
        e = float(self._e_i(r))
        p   = float(self._p_i(r))
        G1  = float(self._Gamma1_i(r))
        m_r = float(self._m_i(r))
        nu = float(self._nu_i(r))
        lam = float(self._lam_i(r))
        cs2 = float(self._cs2_i(r))
        dnu_dr = float(self._dnu_dr_i(r))

        e2lam  = np.exp(2.0 * lam)          # 1 / (1 - 2m/r)
        em2nu  = np.exp(-2.0 * nu)          # 1 / (-g_tt)

        y1, y2 = Z[0], Z[1]

        # Eq. (1): dξ/dr = (dν/dr − 3/r) ξ − ΔP / (r Γ P)
        dy1 = (dnu_dr - 3.0 / r) * y1 - y2 / (r * G1 * p)

        # Eq. (2): d(ΔP)/dr
        #   = [e^{2λ}(ω² e^{-2ν} − 8π P) + (dν/dr)(4/r + dν/dr)] (e+P) r ξ
        #     − [dν/dr + 4π(e+P) r e^{2λ}] ΔP
        coeff_xi = (e2lam * (omega2 * em2nu - 8.0 * np.pi * p)
                    + dnu_dr * (4.0 / r + dnu_dr)) * (e + p) * r
        coeff_dp = dnu_dr + 4.0 * np.pi * (e + p) * r * e2lam
        dy2 = coeff_xi * y1 - coeff_dp * y2

        return [dy1, dy2]

    def _shoot_radial(self, omega2: float):
        """
        Integrate GR radial equations from center to surface for trial omega^2.

        Returns
        -------
        r_grid  : ndarray
        y1      : ndarray   first state variable on r_grid
        y2_surf : float     surface boundary value  (eigenvalue condition: must be 0)
        """
        m = self.model
        r0, r1 = m.r[0], m.r[-2]

        # TODO: set near-centre Taylor-expansion initial conditions
        ic = self._radial_central_ic(r0)

        sol = scipy.integrate.solve_ivp(
            lambda r, Z: self.radial_mode_rhs(r, Z, omega2),
            [r0, r1], ic,
            method="RK45", dense_output=False,
            rtol=1e-9, atol=1e-11,
            max_step=(r1 - r0) / 200,
        )
        return sol.t, sol.y[0], float(sol.y[1, -1])

    def _radial_central_ic(self, r0: float) -> list:
        """
        Near-centre Taylor initial conditions for the GR radial ODE.

        Near r = 0, ξ approaches a constant A (regular at the origin) while
        ΔP must cancel the 3/r singularity in Eq. (1).  Substituting
        ξ = A, dξ/dr = 0 into Eq. (1) and keeping the leading 1/r terms:

            0 = −(3/r) A − ΔP / (r Γ P)   ⟹   ΔP = −3 Γ P A

        Normalising with A = 1:
            y1(r₀) = 1
            y2(r₀) = −3 Γ₁(r₀) P(r₀)

        The eigenvalue condition at the surface is y2(R) = ΔP(R) = 0.
        """
        G1_c = float(self._Gamma1_i(r0))
        p_c  = float(self._p_i(r0))
        return [1.0, -3.0 * G1_c * p_c]

    def find_single_radial_mode(self, omega_guess: float) -> OscillationMode:
        """
        Find the GR radial mode nearest to omega_guess by root-finding on the
        surface boundary condition.

        Parameters
        ----------
        omega_guess : float
            Initial guess for the angular eigenfrequency (geometric units).

        Returns
        -------
        OscillationMode
            ell=0, m=0, damping_time=None; n inferred from node count of y1.
        """
        omega2_guess = omega_guess**2

        def bc(omega2):
            _, _, y2s = self._shoot_radial(omega2)
            return y2s

        lo, hi = 0.5 * omega2_guess, 1.5 * omega2_guess
        for _ in range(20):
            if bc(lo) * bc(hi) < 0:
                break
            lo *= 0.5
            hi *= 2.0
        else:
            raise RuntimeError(
                f"Could not bracket a root near omega_guess={omega_guess:.4g}."
            )

        omega2_found = scipy.optimize.brentq(bc, lo, hi, xtol=1e-16, rtol=1e-10)
        r_grid, y1, _ = self._shoot_radial(omega2_found)
        n_nodes = _count_nodes(y1)
        omega_found = np.sqrt(complex(omega2_found))

        return OscillationMode(
            ell=0, m=0, n=n_nodes,
            omega=complex(omega_found),
            frequency=omega_found / (2.0 * np.pi),
            damping_time=None,
            xi_r=y1 / np.abs(y1).max(),
            radial_grid=r_grid,
            mode_type="radial",
            solver_info={"omega2": omega2_found},
        )

    def compute_radial_mode(self, n: int, n_scan: int = 300) -> OscillationMode:
        """
        Compute the n-th GR radial oscillation mode (ell=0).

        Scans omega^2 from near zero to a generous upper bound, locates all
        sign changes in the surface boundary condition, then refines the n-th
        bracket with Brent's method.  Radial order is verified by counting
        nodes in the first state variable.

        Frequencies are real (radial modes do not emit gravitational waves).
        The stability criterion omega^2 > 0 gives the onset of radial
        instability at the mass maximum.

        Parameters
        ----------
        n : int >= 0
            Radial order.  n=0 is the fundamental radial mode.
        n_scan : int
            Number of trial frequencies used in the initial scan.

        Returns
        -------
        OscillationMode
            ell=0, m=0, damping_time=None.
        """
        m = self.model
        omega_char = float(np.sqrt(m.M / m.R**3))
        omega2_min = -omega_char**2
        omega2_max = ((n + 3) * np.pi * omega_char) ** 2 * 4.0

        omega2_scan = np.linspace(omega2_min, omega2_max, n_scan)

        def bc(omega2):
            _, _, y2s = self._shoot_radial(omega2)
            return y2s

        bc_vals = np.array([bc(o2) for o2 in omega2_scan])

        brackets = []
        for i in range(len(bc_vals) - 1):
            if np.isfinite(bc_vals[i]) and np.isfinite(bc_vals[i + 1]):
                if bc_vals[i] * bc_vals[i + 1] < 0.0:
                    brackets.append((omega2_scan[i], omega2_scan[i + 1]))

        if n >= len(brackets):
            raise ValueError(
                f"Mode n={n} not found: only {len(brackets)} mode(s) detected "
                f"in omega^2 range [{omega2_min:.3g}, {omega2_max:.3g}]. "
                "Increase n_scan or the scan range."
            )

        lo, hi = brackets[n]
        omega2_found = scipy.optimize.brentq(bc, lo, hi, xtol=1e-16, rtol=1e-10)
        r_grid, y1, _ = self._shoot_radial(omega2_found)
        n_nodes = _count_nodes(y1)
        omega_found = np.sqrt(complex(omega2_found))

        return OscillationMode(
            ell=0, m=0, n=n_nodes,
            omega=complex(omega_found),
            frequency=omega_found / (2.0 * np.pi),
            damping_time=None,
            xi_r=y1 / np.abs(y1).max(),
            radial_grid=r_grid,
            mode_type="radial",
            solver_info={"omega2": omega2_found, "n_nodes_found": n_nodes},
        )

    def compute_radial_spectrum(self, n_max: int) -> list[OscillationMode]:
        """Return the first n_max+1 radial modes (n=0 … n_max)."""
        return [self.compute_radial_mode(n) for n in range(n_max + 1)]

    # ------------------------------------------------------------------
    # Nonradial modes  (ell >= 2)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Axial (odd-parity) perturbations
    # ------------------------------------------------------------------
    #
    # Chandrasekhar & Ferrari 1991; Kokkotas & Schmidt 1999, Sec. 6:
    #
    #     d^2 Z / dr*^2 + [omega^2 - V_l(r)] Z = 0,   dr*/dr = e^{lam - nu},
    #     V_l = e^{2 nu} [ l(l+1)/r^2 + 4 pi (e - p) - 6 m / r^3 ],
    #
    # which is the Regge-Wheeler potential outside the star.  Axial
    # perturbations of a non-rotating perfect fluid do not couple to the
    # fluid, so this is a single ODE.  Time dependence e^{-i omega t}: damped
    # modes have Im(omega) < 0, with Q = Re(omega) / (-2 Im(omega)).
    #
    # Boundary conditions: Z ~ r^{l+1} at the centre and purely outgoing
    # Z ~ e^{+i omega r*} at infinity.  The outgoing solution
    # (regge_wheeler_outgoing) starts from its asymptotic series far out along
    # a ray in the complex r plane, on which it decays outward, so the
    # condition is well posed however strongly damped the mode; it is
    # integrated back to the surface and matched to the interior solution
    # through the Wronskian of (Z, dZ/dr*).  With the exterior normalised at
    # infinity the Wronskian is analytic in omega: axial_modes counts its
    # zeros by the winding of its phase and refines them by a secant
    # iteration.
    #
    # Checks (test/solving/test_axial_modes.py): Schwarzschild black-hole
    # modes; uniform-density stars against Andersson, Kojima & Kokkotas
    # 1996.  An APR4 star also reproduces the fundamental axial w-mode of
    # Benhar, Berti & Ferrari 1999 (their APR2) to ~1% at the maximum mass.
    #
    # The trapped-mode machinery was moved here from TrappedNullGeos
    # (trapgeo/axial.py).

    def axial_potential(self, r, ell: int):
        """V_l(r): the axial potential, interior + Regge-Wheeler exterior."""
        model, L = self.model, ell * (ell + 1)
        r = np.asarray(r, dtype=float)
        m, e, p = model.mass(r), model.energy_density(r), model.pressure(r)
        return np.exp(2.0 * model.nu_of_r(r)) * (L / r**2 + 4.0 * np.pi * (e - p) - 6.0 * m / r**3)

    def tortoise(self, r):
        """r*(r), with r*(0) = 0: interior quadrature, Schwarzschild outside."""
        model = self.model
        r = np.atleast_1d(np.asarray(r, dtype=float))
        r_int = np.linspace(0.0, model.R, 4000)
        rr = np.maximum(r_int, 1e-12)
        rs_int = scipy.integrate.cumulative_trapezoid(np.exp(model.lam_of_r(rr) - model.nu_of_r(rr)),
                                                      r_int, initial=0.0)
        M = model.M
        exterior = lambda x: x + 2.0 * M * np.log(x / (2.0 * M) - 1.0)
        return np.where(r <= model.R, np.interp(r, r_int, rs_int),
                        rs_int[-1] + exterior(np.maximum(r, model.R)) - exterior(model.R))

    def _axial_interior(self, ell):
        """
        Cached interpolators of V_l and dr*/dr inside the star.  V_l ~ l(l+1)
        e^{2 nu} / r^2 at the centre, so r^2 V_l (smooth, finite at r = 0) is
        interpolated instead: the model grid can be coarse near the centre
        (a TOV grid in log-enthalpy jumps from ~1e-3 R to a few per cent of R).
        """
        if ell not in self._axial_cache:
            model = self.model
            r = np.asarray(model.r, dtype=float)
            r = r[r > 0]
            r2V = scipy.interpolate.PchipInterpolator(r, r**2 * self.axial_potential(r, ell))
            self._axial_cache[ell] = (
                lambda x: r2V(x) / np.asarray(x) ** 2,
                scipy.interpolate.PchipInterpolator(r, np.exp(model.lam_of_r(r) - model.nu_of_r(r))),
            )
        return self._axial_cache[ell]

    def find_potential_well(self, ell: int, r_out_factor: float = 8.0, n: int = 6000) -> PotentialWell:
        """Locate an inner well of V_l bounded by an outer barrier maximum."""
        model = self.model
        r = np.linspace(model.R * 1e-3, r_out_factor * max(model.M, model.R / 3), n)
        r = np.union1d(r, [model.R * (1 - 1e-9), model.R * (1 + 1e-9)])
        V = self.axial_potential(r, ell)
        i_maxima = np.nonzero((V[1:-1] >= V[:-2]) & (V[1:-1] > V[2:]))[0] + 1
        i_minima = np.nonzero((V[1:-1] <= V[:-2]) & (V[1:-1] < V[2:]))[0] + 1
        if i_minima.size == 0 or i_maxima.size == 0:
            return PotentialWell(False)
        i_lo = i_minima[np.argmin(V[i_minima])]
        outer = i_maxima[i_maxima > i_lo]
        if outer.size == 0:
            return PotentialWell(False)
        i_hi = outer[np.argmax(V[outer])]
        return PotentialWell(True, r[i_lo], V[i_lo], r[i_hi], V[i_hi],
                             "interior" if r[i_hi] < model.R else "exterior")

    def _axial_interior_solution(self, omega, ell, r_eval=None, rtol=1e-10, atol=1e-14):
        model = self.model
        V_i, g_i = self._axial_interior(ell)
        r0 = model.R * 1e-4
        y0 = np.array([r0 ** (ell + 1), (ell + 1) * r0**ell * np.exp(float(model.nu_of_r(r0)))], dtype=complex)
        w2 = omega**2
        rhs = lambda r, y: [g_i(r) * y[1], g_i(r) * (V_i(r) - w2) * y[0]]
        return scipy.integrate.solve_ivp(rhs, (r0, model.R * (1 - 1e-12)), y0, rtol=rtol,
                                         atol=atol * r0 ** (ell + 1), method="DOP853", t_eval=r_eval)

    def _axial_interior_batch(self, omegas, ell, n=2400):
        """
        (Z, dZ/dr*) at the surface for many frequencies at once: classical
        RK4 on a fixed grid (geometric near the centre), vectorised over the
        frequencies.  Accurate enough to follow the phase of the Wronskian
        across a scan; roots are refined with _axial_interior_solution.
        """
        key = ("grid", ell, n)
        if key not in self._axial_cache:
            R = self.model.R
            V_i, g_i = self._axial_interior(ell)
            r = np.concatenate([np.geomspace(1e-3 * R, 0.05 * R, n // 10, endpoint=False),
                                np.linspace(0.05 * R, R * (1 - 1e-12), n)])
            mid = 0.5 * (r[1:] + r[:-1])
            self._axial_cache[key] = (r, V_i(r), g_i(r), V_i(mid), g_i(mid))
        r, V, g, V_mid, g_mid = self._axial_cache[key]
        w2 = np.asarray(omegas, dtype=complex) ** 2
        Z = np.full(w2.shape, r[0] ** (ell + 1), dtype=complex)
        Y = np.full(w2.shape, (ell + 1) * r[0] ** ell * np.exp(float(self.model.nu_of_r(r[0]))), dtype=complex)
        for k, h in enumerate(np.diff(r)):
            k1z, k1y = g[k] * Y, g[k] * (V[k] - w2) * Z
            k2z, k2y = g_mid[k] * (Y + 0.5 * h * k1y), g_mid[k] * (V_mid[k] - w2) * (Z + 0.5 * h * k1z)
            k3z, k3y = g_mid[k] * (Y + 0.5 * h * k2y), g_mid[k] * (V_mid[k] - w2) * (Z + 0.5 * h * k2z)
            k4z, k4y = g[k + 1] * (Y + h * k3y), g[k + 1] * (V[k + 1] - w2) * (Z + h * k3z)
            Z = Z + h / 6.0 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
            Y = Y + h / 6.0 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        return Z, Y

    @staticmethod
    def _normalised_wronskian(Zi, Yi, Ze, Ye, omega):
        norm = (np.sqrt(abs(Zi) ** 2 + abs(Yi / omega) ** 2)
                * np.sqrt(abs(Ze) ** 2 + abs(Ye / omega) ** 2))
        return (Zi * Ye - Ze * Yi) / (norm * abs(omega))

    def _axial_exterior(self, omega, ell, rtol=1e-11):
        """(Z, dZ/dr*) of the purely outgoing solution at the surface (regge_wheeler_outgoing)."""
        return regge_wheeler_outgoing(omega, ell, self.model.M, self.model.R, rtol=rtol)

    def _axial_exterior_profile(self, omega, ell, r):
        """
        The outgoing exterior solution Z on real radii r >= R (increasing),
        integrated outward from its surface value.  Outward is the stable
        direction for a damped mode, whose outgoing solution grows outward.
        """
        M, L, w2 = self.model.M, ell * (ell + 1), complex(omega) ** 2

        def rhs(x, y):
            f = 1.0 - 2.0 * M / x
            V = f * (L / x**2 - 6.0 * M / x**3)
            return [y[1] / f, (V - w2) * y[0] / f]

        sol = scipy.integrate.solve_ivp(rhs, (self.model.R, r[-1]), np.array(self._axial_exterior(omega, ell)),
                                        method="DOP853", rtol=1e-10, atol=1e-30, t_eval=r)
        return sol.y[0]

    def axial_wronskian(self, omega, ell: int):
        """
        Normalised Wronskian of the regular interior solution and the purely
        outgoing exterior solution at r = R; it vanishes at an axial mode.
        Its phase is that of the (analytic) unnormalised Wronskian.
        """
        omega = complex(omega)
        interior = self._axial_interior_solution(omega, ell)
        Zi, Yi = interior.y[0, -1], interior.y[1, -1]
        Ze, Ye = self._axial_exterior(omega, ell)
        return self._normalised_wronskian(Zi, Yi, Ze, Ye, omega)

    def wkb(self, omega_r: float, ell: int, well: PotentialWell | None = None):
        """
        Bohr-Sommerfeld phase (integral of k dr* across the allowed region of
        the well) and the Gamow estimate of Q for a real frequency omega_r.
        Returns (phase, Q); (nan, nan) if there is no well or no allowed region.
        """
        well = well or self.find_potential_well(ell)
        if not well.exists:
            return np.nan, np.nan
        r = np.linspace(self.model.R * 1e-4, well.r_max * 6, 20000)
        rs = self.tortoise(r)
        V = self.axial_potential(r, ell)
        E = omega_r**2
        allowed = (V < E) & (r < well.r_max)
        if not allowed.any():
            return np.nan, np.nan
        k = np.sqrt(np.clip(E - V, 0, None))
        phase = trapezoid(np.where(allowed, k, 0.0), rs)
        crossing_time = trapezoid(np.where(allowed & (k > 0), 1.0 / np.maximum(k, 1e-30), 0.0), rs)
        forbidden = (V > E) & (r > well.r_min)
        theta = trapezoid(np.where(forbidden, np.sqrt(np.clip(V - E, 0, None)), 0.0), rs)
        return phase, 2.0 * E * crossing_time * np.exp(2.0 * theta)

    def well_phase(self, ell: int, well: PotentialWell | None = None) -> float:
        """Bohr-Sommerfeld phase of the whole well (at the barrier top), in units of pi."""
        well = well or self.find_potential_well(ell)
        if not well.exists:
            return 0.0
        phase, _ = self.wkb(np.sqrt(well.V_max) * (1 - 1e-6), ell, well)
        return phase / np.pi

    def flux_quality_factor(self, omega_r: float, ell: int, well: PotentialWell | None = None,
                            rtol: float = 1e-11) -> float:
        """
        Q of a mode trapped in the potential well, from the flux identity at
        the real frequency omega_r = Re(omega); exact up to O(1/Q).

        For a mode, d/dr* Im(Z* dZ/dr*) = -Im(omega^2) |Z|^2.  Integrated
        from the centre to a radius r_b beyond the barrier,
            Q = Re(omega) / (2 |Im(omega)|) = omega_r^2 N / F,
            N = int_0^{r_b} |Z|^2 dr*,   F = Im(Z* dZ/dr*)(r_b),
        F being the flux carried away by the outgoing wave.  Z is the
        outgoing solution at omega_r, integrated inward from r_b through the
        barrier (its growing, stable direction) to the bottom of the well,
        and continued to the centre by the regular solution matched there.
        The tunnelling factor ~Q then appears as the size of a computed
        solution, not as a cancellation, so this works at any Q; the root of
        axial_wronskian resolves Im(omega) only while 1/Q is above its noise
        floor (Q <~ 1e10).  The match has to be inside the well: the surface
        of an ultracompact star can lie under the barrier at the mode
        frequency, where matching would amplify any error in omega_r
        exponentially.

        Returns nan if there is no well or an integration fails.
        """
        well = well or self.find_potential_well(ell)
        if not well.exists:
            return np.nan
        M, R = self.model.M, self.model.R
        L, w2 = ell * (ell + 1), float(omega_r) ** 2
        V_i, g_i = self._axial_interior(ell)
        R_in = R * (1.0 - 1e-12)

        def interior(r, y):                                  # y = (Z, dZ/dr*, N)
            g = g_i(r)
            return [g * y[1], g * (V_i(r) - w2) * y[0], g * abs(y[0]) ** 2]

        def exterior(r, y):
            f = 1.0 - 2.0 * M / r
            V = f * (L / r**2 - 6.0 * M / r**3)
            return [y[1] / f, (V - w2) * y[0] / f, abs(y[0]) ** 2 / f]

        def carry(y, a, b):
            """Integrate (Z, dZ/dr*, N) from r = a to b, switching equations at the surface."""
            pieces = [(0.0, R_in, interior), (R_in, np.inf, exterior)]
            for lo, hi, rhs in (pieces if b > a else pieces[::-1]):
                start, end = np.clip(a, lo, hi), np.clip(b, lo, hi)
                if start != end:
                    sol = scipy.integrate.solve_ivp(rhs, (start, end), y, method="DOP853", rtol=rtol, atol=1e-30)
                    if not sol.success:
                        return None
                    y = sol.y[:, -1]
            return y

        r_b, r_m, r0 = max(1.5 * well.r_max, R), min(well.r_min, R_in), R * 1e-4
        Zb, Yb = regge_wheeler_outgoing(complex(omega_r), ell, M, r_b, rtol=rtol)
        flux = (np.conj(Zb) * Yb).imag
        outgoing = carry(np.array([Zb, Yb, 0.0], dtype=complex), r_b, r_m)
        # regular solution, normalised to Z(r0) = 1
        regular = carry(np.array([1.0, (ell + 1) / r0 * np.exp(float(self.model.nu_of_r(r0))), 0.0],
                                 dtype=complex), r0, r_m)
        if outgoing is None or regular is None:
            return np.nan
        # least-squares match of (Z, dZ/dr* / omega); they agree to O(1/Q) at a mode
        (Zo, Yo, N_o), (Zu, Yu, N_u) = outgoing, regular
        scale = (Zo * np.conj(Zu) + Yo * np.conj(Yu) / w2) / (abs(Zu) ** 2 + abs(Yu) ** 2 / w2)
        N = abs(scale) ** 2 * N_u.real - N_o.real            # N_o accumulated inward, so it is negative
        Q = w2 * N / flux
        return float(Q) if np.isfinite(Q) and Q > 0 else np.nan

    def find_axial_mode(self, omega_guess: complex, ell: int, *, well: PotentialWell | None = None,
                        tol: float = 1e-12, residual_tol: float = 1e-7) -> OscillationMode:
        """
        Refine an axial quasinormal mode from a complex frequency guess (a
        root of axial_wronskian) and characterise it: quality factor,
        whether it is trapped in the potential well, node count of the
        interior eigenfunction and, for a trapped mode, the flux-identity
        and WKB estimates of Q (solver_info "flux_Q", "wkb_Q").

        Q and Im(omega) come from the root unless the mode is trapped and
        the root's Q exceeds trapped_root_Q_max (or its Im(omega) >= 0),
        where the root no longer resolves Im(omega).  Then Im(omega) is set
        to -Re(omega) / (2 Q) with Q from flux_quality_factor, or from WKB if
        that fails; solver_info["quality_factor_method"] is "root", "flux" or
        "wkb", and solver_info["root_omega"] keeps the root itself.

        The Wronskian is analytic in omega up to a positive normalisation,
        so a complex secant iteration converges in a few steps; if it does
        not, a two-dimensional root finder (hybr) takes over.  The root counts
        as converged if the iteration settles or the normalised Wronskian
        there is below ``residual_tol`` (it is ~1 away from modes).  For very
        high-Q modes the iteration can stall at the Wronskian's numerical
        noise floor (~1e-10) even though it has found the root.
        """
        omega_guess = complex(omega_guess)
        omega, settled = self._axial_secant(omega_guess, ell, tol)
        residual_value = float(abs(self.axial_wronskian(omega, ell)))
        if not (settled or residual_value < residual_tol):
            def residual(x):
                W = self.axial_wronskian(x[0] + 1j * x[1], ell)
                return [W.real, W.imag]
            solution = scipy.optimize.root(residual, [omega_guess.real, omega_guess.imag], method="hybr",
                                           options={"xtol": tol})
            omega, settled = complex(solution.x[0], solution.x[1]), bool(solution.success)
            residual_value = float(abs(self.axial_wronskian(omega, ell)))
        well = well or self.find_potential_well(ell)
        return self._characterise_axial_mode(omega, ell, well, settled or residual_value < residual_tol,
                                             residual_value)

    def _axial_secant(self, omega, ell, tol, max_iter=30):
        """
        Complex secant iteration on the Wronskian; returns (omega, settled).
        Settled: a relative step below max(tol, 1e-10) or |W| < 1e-14.  Once
        |W| has stopped decreasing for three steps the iteration has reached
        the Wronskian's noise floor (set by the integrators, ~1e-8 to 1e-10
        relative in omega); it then returns the best point, unsettled, for
        find_axial_mode to judge by its residual.
        """
        step_tol = max(tol, 1e-10)

        def analytic(w):
            # the unnormalised Wronskian is analytic in omega, which the secant
            # method needs to converge superlinearly; scale it by one constant
            Zi, Yi = self._axial_interior_solution(w, ell).y[:, -1]
            Ze, Ye = self._axial_exterior(w, ell)
            return Zi * Ye - Ze * Yi, self._normalised_wronskian(Zi, Yi, Ze, Ye, w)

        w_prev, w = omega, omega + 1e-3 * abs(omega) * (1 - 1j)
        (W_prev, W_norm), (W, _) = analytic(w_prev), analytic(w)
        scale = W_norm / W_prev if W_prev != 0 else 1.0
        W_prev, W = W_prev * scale, W * scale
        best, stale = (abs(W), w), 0
        for _ in range(max_iter):
            if abs(W) < 1e-14:
                return w, True
            if W == W_prev or not np.isfinite(W):
                break
            w_next = w - W * (w - w_prev) / (W - W_prev)
            if not (w_next.real > 0.0 and np.isfinite(w_next)):
                break
            w_prev, W_prev, w = w, W, w_next
            if abs(w - w_prev) < step_tol * abs(w):
                return w, True
            W = analytic(w)[0] * scale
            best, stale = ((abs(W), w), 0) if abs(W) < best[0] else (best, stale + 1)
            if stale >= 3:
                break
        return best[1], False

    def _characterise_axial_mode(self, omega, ell, well, converged, residual_value=np.nan):
        root_omega = omega
        Q = omega.real / (-2.0 * omega.imag) if omega.imag < 0 else np.inf
        trapped = bool(well.exists and well.V_min < omega.real**2 < well.V_max)
        r_in = np.linspace(self.model.R * 1e-4, self.model.R * (1 - 1e-12), 800)
        Z_in = self._axial_interior_solution(omega, ell, r_eval=r_in).y[0]
        # interior eigenfunction rotated to be mostly real, for counting nodes
        phase = np.angle(Z_in[np.argmax(abs(Z_in))])
        nodes = _count_nodes((Z_in * np.exp(-1j * phase)).real)
        ratio = np.nan
        if well.exists:
            # amplitude in the well vs just beyond the barrier, outer solution scaled to match at R
            r_out = np.linspace(self.model.R, max(well.r_max * 1.5, self.model.R * 1.01), 200)
            Z_out = self._axial_exterior_profile(omega, ell, r_out)
            scale = Z_in[-1] / Z_out[0] if Z_out[0] != 0 else 1.0
            ratio = float(np.max(abs(Z_in)) / max(abs(Z_out[-1] * scale), 1e-300))
        _, wkb_Q = self.wkb(omega.real, ell, well) if well.exists else (np.nan, np.nan)
        flux_Q = self.flux_quality_factor(omega.real, ell, well) if trapped else np.nan
        method = "root"
        if trapped and not Q <= self.trapped_root_Q_max:
            # the root's Im(omega) is lost in the Wronskian's noise (or has the
            # wrong sign): take Q from the flux identity, else from WKB
            estimate, method = (flux_Q, "flux") if np.isfinite(flux_Q) and flux_Q > 0 else (wkb_Q, "wkb")
            if np.isfinite(estimate) and estimate > 0:
                Q, omega = estimate, complex(omega.real, -omega.real / (2.0 * estimate))
            else:
                method = "root"
        return OscillationMode(
            ell=ell, m=0, n=nodes,
            omega=omega,
            frequency=omega.real / (2.0 * np.pi),
            damping_time=1.0 / abs(omega.imag) if omega.imag != 0 else None,
            radial_grid=r_in,
            mode_type="w",
            quality_factor=float(Q),
            trapped=trapped,
            solver_info={"parity": "odd", "converged": converged, "wronskian": residual_value,
                         "n_nodes": nodes,
                         "well_amplitude_ratio": ratio, "wkb_Q": float(wkb_Q),
                         "flux_Q": float(flux_Q), "quality_factor_method": method,
                         "root_omega": root_omega},
        )

    def trapped_axial_modes(self, ell: int, *, n_scan: int = 150, max_modes: int = 20,
                            wkb_prefilter: float | None = 0.25):
        """
        Weakly damped axial modes with Re(omega)^2 inside the potential well
        (between V_min and the barrier top), sorted by Re(omega).

        The well band is scanned along the real axis for minima of
        |Wronskian|, each refined with find_axial_mode.  ``wkb_prefilter``
        skips the (expensive) search when the Bohr-Sommerfeld phase of the
        whole well is below that many pi; the n = 0 quasi-bound state needs
        about 0.5 pi, the margin guards against WKB error at low ell.
        Above Q ~ 1e10 the quality factors come from flux_quality_factor
        (see find_axial_mode).

        The result is cached per (ell, settings); the modes returned are
        copies, so changing them does not affect later calls.

        Returns (well, modes).
        """
        key = (ell, n_scan, max_modes, wkb_prefilter)
        if key not in self._trapped_cache:
            self._trapped_cache[key] = self._scan_trapped_axial_modes(ell, n_scan, max_modes, wkb_prefilter)
        well, modes = self._trapped_cache[key]
        return well, [replace(mode, solver_info=dict(mode.solver_info)) for mode in modes]

    def _scan_trapped_axial_modes(self, ell, n_scan, max_modes, wkb_prefilter):
        well = self.find_potential_well(ell)
        if not well.exists:
            return well, []
        if wkb_prefilter is not None and self.well_phase(ell, well) < wkb_prefilter:
            return well, []
        omega_lo = np.sqrt(max(well.V_min, 0.0)) * 1.0001
        omega_hi = np.sqrt(well.V_max) * 0.9999
        grid = np.linspace(omega_lo, omega_hi, n_scan)
        absW = np.array([abs(self.axial_wronskian(w - 1e-8j, ell)) for w in grid])
        candidates = np.nonzero((absW[1:-1] < absW[:-2]) & (absW[1:-1] < absW[2:]))[0] + 1
        modes = []
        for i in candidates[:max_modes]:
            mode = self.find_axial_mode(grid[i] - 1j * 1e-4 * grid[i], ell, well=well)
            omega = mode.omega
            if (not mode.solver_info["converged"] or omega.imag > 0
                    or any(abs(omega - other.omega) < 1e-7 * abs(omega) for other in modes)):
                continue
            modes.append(mode)
        modes.sort(key=lambda mode: mode.omega.real)
        return well, modes

    def axial_modes(self, ell: int, *, omega_R_max: float = 8.0, damping_R_max: float = 6.0,
                    omega_R_min: float = 0.1, n_re: int = 40, n_im: int = 30) -> list[OscillationMode]:
        """
        Axial (odd-parity) quasinormal modes in the box
        omega_R_min < Re(omega) R < omega_R_max, 0 < -Im(omega) R < damping_R_max,
        sorted by Re(omega).  Every star has
          - curvature w-modes, a sequence with Re(omega) R spaced by ~pi and
            slowly growing damping; the least damped of them is what the
            literature calls the fundamental axial w-mode (e.g. Benhar, Berti
            & Ferrari 1999);
          - interface (w_II-like) modes, damped much more strongly
            (-Im(omega) >~ Re(omega)), which can have lower Re(omega), so the
            first mode in the list is not necessarily the fundamental
            curvature mode.
        An ultracompact star (R < 3M) also has weakly damped modes trapped in
        its potential well (``trapped`` is True for those).  The default box
        covers neutron stars (R/M ~ 3-10); the curvature modes of much less
        compact stars are more strongly damped (-Im(omega) R ~ 4-5 at
        R/M = 100).

        Zeros of axial_wronskian are located with the argument principle:
        on a grid of (n_re + 1) x (n_im + 1) frequencies, a cell around which
        the phase of the (analytic) Wronskian winds contains a zero, which
        find_axial_mode then refines.  The grid has to be fine enough that
        the phase changes by less than pi between neighbouring points; the
        defaults resolve modes about one grid cell apart, and a coarse grid
        can miss modes.  Weakly damped modes (Im(omega) within the first row
        of cells) come from trapped_axial_modes instead.

        The result is cached per (ell, settings); the modes returned are
        copies.  OscillationMode.n is the node count of the interior
        eigenfunction (its real part, rotated to be mostly real); the list
        index orders the modes by Re(omega).
        """
        key = (ell, omega_R_min, omega_R_max, damping_R_max, n_re, n_im)
        if key not in self._axial_modes_cache:
            self._axial_modes_cache[key] = self._scan_axial_modes(ell, *key[1:])
        return [replace(mode, solver_info=dict(mode.solver_info)) for mode in self._axial_modes_cache[key]]

    def _scan_axial_modes(self, ell, omega_R_min, omega_R_max, damping_R_max, n_re, n_im):
        R = self.model.R
        well = self.find_potential_well(ell)
        re = np.linspace(omega_R_min, omega_R_max, n_re + 1) / R
        im = -np.linspace(0.0, damping_R_max, n_im + 1) / R
        grid = re[None, :] + 1j * im[:, None]
        Zi, Yi = self._axial_interior_batch(grid, ell)
        # the scan only needs the phase of the Wronskian, so a looser tolerance will do
        exterior = np.array([self._axial_exterior(w, ell, rtol=1e-7)
                             for w in grid.ravel()]).T.reshape(2, *grid.shape)
        W = self._normalised_wronskian(Zi, Yi, exterior[0], exterior[1], grid)
        step = lambda a, b: np.angle(b / a)             # phase change along an edge, in (-pi, pi]
        winding = np.rint((step(W[:-1, :-1], W[:-1, 1:]) + step(W[:-1, 1:], W[1:, 1:])
                           + step(W[1:, 1:], W[1:, :-1]) + step(W[1:, :-1], W[:-1, :-1])) / (2.0 * np.pi))
        in_box = lambda w: (omega_R_min <= w.real * R <= omega_R_max) and (-damping_R_max <= w.imag * R < 0.0)
        modes = []

        def keep(mode):
            w = mode.omega
            if (mode.solver_info["converged"] and in_box(w)
                    and not any(abs(w - other.omega) < 1e-6 * abs(w) for other in modes)):
                modes.append(mode)
                return True
            return False

        for i, j in np.argwhere(winding != 0):
            corners = [re[j] + 1j * im[i], re[j + 1] + 1j * im[i], re[j + 1] + 1j * im[i + 1], re[j] + 1j * im[i + 1]]
            centre = np.mean(corners)
            cell = lambda w: (re[j] - (re[1] - re[0]) <= w.real <= re[j + 1] + (re[1] - re[0])
                              and im[i + 1] + (im[1] - im[0]) <= w.imag <= im[i] - (im[1] - im[0]))
            found = 0
            for guess in [centre] + corners:          # the centre first; corners for multiple zeros
                mode = self.find_axial_mode(guess, ell, well=well)
                if cell(mode.omega) and keep(mode):
                    found += 1
                if found >= abs(winding[i, j]):
                    break
        for mode in self.trapped_axial_modes(ell)[1]:
            keep(mode)
        modes.sort(key=lambda mode: mode.omega.real)
        return modes

    def minimal_trapping_ell(self, threshold: float = 0.5, ell_max: int = 256):
        """
        Smallest ell whose axial well supports an n = 0 quasi-bound state in
        the Bohr-Sommerfeld sense (well_phase >= threshold * pi), by
        bisection in ell (the phase grows roughly linearly with ell at large
        ell; assumed monotonic).  np.inf if none up to ell_max.
        """
        ok = lambda ell: self.well_phase(int(ell)) >= threshold
        if ok(2):
            return 2
        if not ok(ell_max):
            return np.inf
        lo, hi = 2, ell_max
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        return hi

    # ------------------------------------------------------------------
    # Nonradial modes  (ell >= 2)
    # ------------------------------------------------------------------

    def compute_nonradial_mode(
        self,
        ell: int,
        m: int,
        n: int,
        *,
        mode_family: str = "p",
        parity: str = "even",
    ) -> OscillationMode:
        """
        Compute a nonradial quasi-normal mode with given (ell, m, n) in GR.

        Implemented: axial (parity="odd") w-modes, from axial_modes with its
        default search box; n indexes them in order of increasing Re(omega)
        (curvature, interface and, for an ultracompact star, trapped modes
        together; use axial_modes directly to choose the box).  Not
        implemented yet: polar (even-parity) modes, i.e. the fluid f, p, g
        modes (Lindblom-Detweiler equations) and polar w-modes.

        Parameters
        ----------
        ell : int >= 2
            Angular degree.
        m : int
            Azimuthal order (|m| <= ell).
        n : int >= 0
            Radial order.  For w-modes n labels the w_I overtone sequence.
        mode_family : {"p", "g", "f", "w"}
            Which branch of the spectrum to target.
        parity : {"even", "odd"}
            Perturbation parity.  Most fluid modes are even (polar); odd
            (axial) fluid modes are trivial for a non-rotating star but
            axial w-modes are physical.

        Returns
        -------
        OscillationMode
            omega is complex; damping_time = 1 / |Im(omega)|.
        """
        if ell < 2:
            raise ValueError(
                f"Nonradial modes require ell >= 2; got ell={ell}. "
                "Use compute_radial_mode for ell=0."
            )
        if abs(m) > ell:
            raise ValueError(f"|m|={abs(m)} > ell={ell}")
        if parity not in ("even", "odd"):
            raise ValueError(f"parity must be 'even' or 'odd', got '{parity}'")
        if parity == "odd":
            if mode_family != "w":
                raise ValueError("odd-parity (axial) fluid modes are trivial for a non-rotating star; "
                                 "use mode_family='w'")
            modes = self.axial_modes(ell)
            if n >= len(modes):
                raise ValueError(
                    f"axial w-mode n={n} not found: {len(modes)} axial mode(s) at ell={ell} in the "
                    "default search box; use axial_modes with a larger box.")
            return replace(modes[n], m=m)
        raise NotImplementedError("polar (even-parity) nonradial modes are not implemented yet")

    def compute_nonradial_spectrum(
        self,
        ell: int,
        n_max: int,
        *,
        mode_family: str = "p",
        parity: str = "even",
    ) -> list[OscillationMode]:
        """Return modes n=0 … n_max for given ell (m=0 by convention)."""
        return [
            self.compute_nonradial_mode(
                ell, 0, n, mode_family=mode_family, parity=parity
            )
            for n in range(n_max + 1)
        ]

    def compute_w_modes(self, ell: int, n_max: int) -> list[OscillationMode]:
        """
        The axial (odd-parity) w-modes for given ell in axial_modes' default
        search box, at most n_max + 1 of them in order of increasing
        Re(omega).  (Polar w-modes are not implemented yet.)
        """
        return self.axial_modes(ell)[: n_max + 1]
