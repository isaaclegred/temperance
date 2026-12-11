"""
Geodesics of an arbitrary spacetime: timelike, null or spacelike.

The geodesic equations are integrated in Hamiltonian form, in terms of the
covariant momentum p_mu = g_{mu nu} u^nu, u = dx / d lambda:

    dx^mu / d lambda    = u^mu = g^{mu nu} p_nu,
    dp_alpha / d lambda = (1/2) d_alpha g_{mu nu} u^mu u^nu.

This needs only the metric and its first derivatives (no Christoffel
symbols), and keeps the momenta conjugate to Killing coordinates exactly
constant, since their right-hand sides vanish identically: in a
stationary, axisymmetric spacetime the energy E = -p_t and angular momentum
L = p_phi.  The constraint g(u, u) = -1 (timelike: lambda is the proper
time), 0 (null) or +1 (spacelike: lambda is the proper length) is monitored,
not enforced; Geodesic.constraint gives its violation.

The spacetime can be any Spacetime of spacetimes.py, or anything
as_spacetime accepts (a stellar model, an object with a metric(x) method,
or a metric function).

Initial conditions
------------------
solve_geodesic takes a point x0 and a tangent u0 (contravariant).  The
tangent can be built

- from a direction and a speed in the rest frame of an observer, with
  tangent_vector(spacetime, x, direction, kind, speed=..., energy=...,
  observer=...): the observer is the normal (zero-angular-momentum)
  observer by default, "static", or any timelike four-velocity; the
  direction has components along the observer's orthonormal (r, theta, phi)
  axes; the speed the observer measures is below 1 for a timelike geodesic,
  1 for a null one and above 1 (up to inf, a purely spatial direction) for
  a spacelike one;
- from conserved momenta, with tangent_from_momenta(spacetime, x,
  {"t": -E, "phi": L}, kind, sign=...), which solves the mass shell for
  the remaining component (p_r, unless solve_for says otherwise);
- directly: the kind is then inferred from g(u0, u0), or checked against
  ``kind``.

Coordinates
-----------
The radial stopping conditions (r_max, r_min, breakpoints) use
spacetime.radius(x), and the axis condition assumes coordinates
(t, r, theta, phi).  Spherical coordinates are singular at r = 0 and on the
polar axis: the solver stops there (status "r_min" or "axis").  Integrating
to a negative affine_end traces the geodesic into the past.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.integrate

from .spacetimes import as_spacetime

KINDS = {"timelike": -1.0, "null": 0.0, "spacelike": 1.0}
_STEP_OFF = 1e-7      # first step off a breakpoint, as a fraction of its radius
_ON = 1e-10           # a point within this fraction of a breakpoint's radius is on it
_SIDE = 1e-13         # the right-hand side at a breakpoint is evaluated this far onto the segment's side,
_PAST = 1e-8          # as it is at a point at most this far past it


# ---------------------------------------------------------------------------
# Vectors at a point
# ---------------------------------------------------------------------------

def _index(spacetime, coordinate) -> int:
    return spacetime.coordinates.index(coordinate) if isinstance(coordinate, str) else int(coordinate)


def lower(spacetime, x, u) -> np.ndarray:
    """p_mu = g_{mu nu} u^nu at x."""
    return as_spacetime(spacetime).metric(np.asarray(x, dtype=float)) @ np.asarray(u, dtype=float)


def raise_index(spacetime, x, p) -> np.ndarray:
    """u^mu = g^{mu nu} p_nu at x."""
    return np.linalg.solve(as_spacetime(spacetime).metric(np.asarray(x, dtype=float)), np.asarray(p, dtype=float))


def norm(spacetime, x, u) -> float:
    """g(u, u) at x."""
    u = np.asarray(u, dtype=float)
    return float(u @ as_spacetime(spacetime).metric(np.asarray(x, dtype=float)) @ u)


def kind_of(spacetime, x, u, tol: float = 1e-9) -> str:
    """
    "timelike", "null" or "spacelike": the sign of g(u, u), null when
    |g(u, u)| is below ``tol`` times the sum of |g_{mu nu} u^mu u^nu|.
    """
    u = np.asarray(u, dtype=float)
    terms = np.outer(u, u) * as_spacetime(spacetime).metric(np.asarray(x, dtype=float))
    value = terms.sum()
    if abs(value) <= tol * np.abs(terms).sum():
        return "null"
    return "timelike" if value < 0.0 else "spacelike"


def observer_velocity(spacetime, x, observer="normal") -> np.ndarray:
    """
    The four-velocity of an observer at x:

    - "normal": the observer orthogonal to the t = const slices,
      n^mu = -g^{mu t} / sqrt(-g^{tt}) (the zero-angular-momentum observer
      of a stationary, axisymmetric spacetime);
    - "static": at rest in the coordinates, d_t / sqrt(-g_tt) (none inside
      an ergoregion);
    - a vector: normalised to g(u, u) = -1 and made future directed (u^t > 0),
      e.g. [1, 0, 0, Omega] for an observer corotating with angular velocity Omega.
    """
    spacetime = as_spacetime(spacetime)
    x = np.asarray(x, dtype=float)
    g = spacetime.metric(x)
    if isinstance(observer, str):
        if observer == "normal":
            g_inv = np.linalg.inv(g)
            if g_inv[0, 0] >= 0.0:
                raise ValueError("t is not a time function at x (g^tt >= 0)")
            return -g_inv[:, 0] / np.sqrt(-g_inv[0, 0])
        if observer == "static":
            if g[0, 0] >= 0.0:
                raise ValueError("there is no static observer at x (g_tt >= 0)")
            return np.array([1.0, 0.0, 0.0, 0.0]) / np.sqrt(-g[0, 0])
        raise ValueError(f"unknown observer {observer!r}: 'normal', 'static' or a four-velocity")
    u = np.asarray(observer, dtype=float)
    value = u @ g @ u
    if value >= 0.0:
        raise ValueError("the observer's four-velocity must be timelike")
    u = u / np.sqrt(-value)
    return u if u[0] > 0.0 else -u


def orthonormal_frame(spacetime, x, observer="normal") -> np.ndarray:
    """
    An orthonormal frame at x: row 0 is the observer's four-velocity (see
    observer_velocity), rows 1-3 the Gram-Schmidt orthonormalisation of the
    coordinate directions d_1, d_2, d_3 against it, i.e. the observer's
    (r, theta, phi) axes.  Components are contravariant.
    """
    spacetime = as_spacetime(spacetime)
    x = np.asarray(x, dtype=float)
    g = spacetime.metric(x)
    frame = [observer_velocity(spacetime, x, observer)]
    for i in (1, 2, 3):
        v = np.eye(4)[i]
        v = v + (v @ g @ frame[0]) * frame[0]
        for e in frame[1:]:
            v = v - (v @ g @ e) * e
        frame.append(v / np.sqrt(v @ g @ v))
    return np.array(frame)


def _unit(direction):
    if direction is None:
        raise ValueError("a direction is needed")
    n = np.asarray(direction, dtype=float)
    if n.shape != (3,) or not np.any(n):
        raise ValueError("the direction must be a non-zero 3-vector (r, theta, phi components)")
    return n / np.linalg.norm(n)


def tangent_vector(spacetime, x, direction=None, kind: str = "null", *, speed: float | None = None,
                   energy: float = 1.0, observer="normal") -> np.ndarray:
    """
    The tangent u^mu of a geodesic leaving x along ``direction``, as seen by
    ``observer`` (see observer_velocity).  ``direction`` has components along
    the observer's orthonormal (r, theta, phi) axes (orthonormal_frame) and
    is normalised here; with e_0 the observer and n the direction,

    - timelike:  u = (e_0 + v n) / sqrt(1 - v^2), 0 <= v = speed < 1 (default 0,
      at rest; no direction needed);
    - null:      u = energy (e_0 + n), ``energy`` the frequency the observer
      measures;
    - spacelike: u = (e_0 / v + n) / sqrt(1 - 1/v^2), v = speed > 1 (default
      inf: orthogonal to the observer).

    Timelike and spacelike tangents are unit vectors, so the affine
    parameter is the proper time or length.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {tuple(KINDS)}")
    frame = orthonormal_frame(spacetime, x, observer)
    if kind == "timelike":
        v = 0.0 if speed is None else float(speed)
        if not 0.0 <= v < 1.0:
            raise ValueError("a timelike geodesic needs 0 <= speed < 1")
        if v == 0.0:
            return frame[0]
        return (frame[0] + v * _unit(direction) @ frame[1:]) / np.sqrt(1.0 - v * v)
    if kind == "null":
        if speed not in (None, 1, 1.0):
            raise ValueError("a null geodesic has speed 1")
        return energy * (frame[0] + _unit(direction) @ frame[1:])
    v = np.inf if speed is None else float(speed)
    if not v > 1.0:
        raise ValueError("a spacelike geodesic needs speed > 1 (inf: orthogonal to the observer)")
    return (frame[0] / v + _unit(direction) @ frame[1:]) / np.sqrt(1.0 - 1.0 / v**2)


def tangent_from_momenta(spacetime, x, momenta: dict, kind: str = "null", *, solve_for="r",
                         sign: int = 1, tol: float = 1e-10) -> np.ndarray:
    """
    The tangent u^mu at x with the given covariant momenta, e.g.
    {"t": -E, "phi": L} (keys are coordinate names or indices; components
    not given are 0), the remaining component p_{solve_for} following from
    the mass shell g^{mu nu} p_mu p_nu = -1, 0, +1 for ``kind``.  Of the two
    roots, ``sign`` picks the sign of u^{solve_for} (+1: outward for r).

    Raises ValueError if x is classically forbidden for these momenta; a
    negative discriminant within ``tol`` of zero (a turning point, e.g. a
    circular orbit) is set to zero.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {tuple(KINDS)}")
    spacetime = as_spacetime(spacetime)
    x = np.asarray(x, dtype=float)
    g_inv = np.linalg.inv(spacetime.metric(x))
    k = _index(spacetime, solve_for)
    p = np.zeros(4)
    for key, value in momenta.items():
        i = _index(spacetime, key)
        if i == k:
            raise ValueError(f"p_{spacetime.coordinates[k]} is the component solved for")
        p[i] = value
    B = g_inv[k] @ p
    C = p @ g_inv @ p - KINDS[kind]
    discriminant = B * B - g_inv[k, k] * C
    if discriminant < 0.0:
        scale = B * B + abs(g_inv[k, k]) * (np.abs(np.outer(p, p) * g_inv).sum() + abs(KINDS[kind]))
        if discriminant < -tol * scale:
            raise ValueError("x is classically forbidden for these momenta")
        discriminant = 0.0
    p[k] = (np.sign(sign) * np.sqrt(discriminant) - B) / g_inv[k, k]
    return g_inv @ p


# ---------------------------------------------------------------------------
# The solution
# ---------------------------------------------------------------------------

@dataclass
class Geodesic:
    """
    A solved geodesic.

    affine : (N,) affine parameter (proper time / length for timelike /
             spacelike geodesics), from 0
    x, p   : (N, 4) coordinates and covariant momenta at the solver's steps
    kind   : "timelike", "null" or "spacelike"
    status : why the integration stopped: "affine_end", "r_max", "r_min",
             "axis", the name of a terminal user event, "failed: ..." or
             "max_restarts"
    events : name -> {"affine", "x", "u"} for each event (user events, and
             "breakpoint" for the crossings of the spacetime's breakpoints)

    Properties u (contravariant tangents), t, r, theta, phi, constraint
    (g(u, u) minus its exact value), conserved (the momenta of the Killing
    coordinates), energy (-p_t) and angular_momentum (p_phi); cartesian()
    gives r sin(theta) cos(phi), ... (coordinate, not proper, positions).
    With dense_output, calling the geodesic at an affine parameter
    interpolates (x, p).
    """

    kind: str
    affine: np.ndarray
    x: np.ndarray
    p: np.ndarray
    status: str
    events: dict
    spacetime: object = field(repr=False)
    pieces: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        self._u = None

    @property
    def u(self) -> np.ndarray:
        if self._u is None:
            self._u = np.array([np.linalg.solve(self.spacetime.metric(x), p) for x, p in zip(self.x, self.p)])
        return self._u

    @property
    def constraint(self) -> np.ndarray:
        """g(u, u) - (-1, 0, +1) along the geodesic."""
        return np.einsum("ij,ij->i", self.u, self.p) - KINDS[self.kind]

    def _coordinate(self, name):
        return self.x[:, self.spacetime.coordinates.index(name)]

    t = property(lambda self: self._coordinate("t"))
    r = property(lambda self: self._coordinate("r"))
    theta = property(lambda self: self._coordinate("theta"))
    phi = property(lambda self: self._coordinate("phi"))

    @property
    def conserved(self) -> dict:
        """{"p_<coordinate>": value} for the Killing coordinates."""
        return {f"p_{self.spacetime.coordinates[i]}": float(self.p[0, i]) for i in self.spacetime.killing}

    @property
    def energy(self) -> float:
        return -float(self.p[0, self.spacetime.coordinates.index("t")])

    @property
    def angular_momentum(self) -> float:
        return float(self.p[0, self.spacetime.coordinates.index("phi")])

    def cartesian(self) -> np.ndarray:
        """(N, 3) array of r sin(theta) cos(phi), r sin(theta) sin(phi), r cos(theta)."""
        r, theta, phi = self.r, self.theta, self.phi
        return np.stack([r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi),
                         r * np.cos(theta)], axis=-1)

    def __call__(self, affine):
        """(x, p) at affine parameter(s) ``affine`` (needs dense_output=True)."""
        if not self.pieces:
            raise RuntimeError("solve with dense_output=True to interpolate")
        affine = np.asarray(affine, dtype=float)
        out = np.empty(affine.shape + (8,))
        for index in np.ndindex(affine.shape):
            value = affine[index]
            piece = next((piece for piece in self.pieces
                          if min(piece.t_min, piece.t_max) <= value <= max(piece.t_min, piece.t_max)),
                         None)
            if piece is None:
                raise ValueError(f"affine parameter {value} is outside the solution")
            out[index] = piece(value)
        return out[..., :4], out[..., 4:]


# ---------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------

@dataclass
class _Event:
    name: str
    function: object
    terminal: bool
    direction: float
    breakpoint: float | None = None    # its radius, for a breakpoint


def solve_geodesic(spacetime, x0, u0, affine_end: float, *, kind: str | None = None, normalize: bool = True,
                   r_max: float | None = None, r_min: float | None = None, events=(),
                   rtol: float = 1e-10, atol: float = 1e-12, method: str = "DOP853",
                   max_step: float = np.inf, dense_output: bool = False,
                   max_restarts: int = 10000) -> Geodesic:
    """
    Integrate the geodesic through x0 with tangent u0 from affine parameter
    0 to ``affine_end`` (negative: into the past).

    Parameters
    ----------
    spacetime
        A Spacetime, or anything as_spacetime accepts.
    x0, u0
        Initial point and contravariant tangent (see tangent_vector and
        tangent_from_momenta).
    kind
        "timelike", "null" or "spacelike"; inferred from g(u0, u0) if None,
        otherwise checked against it.
    normalize
        Rescale a timelike or spacelike u0 to unit norm, so that the
        affine parameter is the proper time or length.
    r_max, r_min
        Stop when the radius rises to r_max (status "r_max") or falls to
        r_min (status "r_min").  r_min defaults to just outside the horizon,
        or 0.
    events
        Callables f(affine, x, u) -> float whose zeros are recorded in
        Geodesic.events under f.__name__; an attribute ``terminal = True``
        stops the integration there, ``direction`` restricts the crossings
        as in scipy.integrate.solve_ivp.
    rtol, atol, method, max_step
        Passed to scipy.integrate.solve_ivp.
    dense_output
        Keep the interpolants, so that the Geodesic can be called.
    max_restarts
        The integration restarts at each crossing of a breakpoint of the
        spacetime (e.g. a stellar surface), so that no step straddles the
        jump in the metric derivatives, after a short step off it (two
        segments per crossing); this bounds the number of segments.  The
        steps that touch a breakpoint evaluate the metric from their own
        side of it (the side is taken from the "r" coordinate).
    """
    spacetime = as_spacetime(spacetime)
    x0, u0 = np.asarray(x0, dtype=float), np.asarray(u0, dtype=float)
    inferred = kind_of(spacetime, x0, u0)
    if kind is None:
        kind = inferred
    elif kind not in KINDS:
        raise ValueError(f"kind must be one of {tuple(KINDS)}")
    elif kind != inferred:
        raise ValueError(f"u0 is {inferred} (g(u0, u0) = {norm(spacetime, x0, u0):.3g}), not {kind}; "
                         "build it with tangent_vector or tangent_from_momenta")
    if normalize and kind != "null":
        u0 = u0 / np.sqrt(abs(norm(spacetime, x0, u0)))
    if r_min is None:
        r_min = spacetime.horizon * (1.0 + 1e-6) if spacetime.horizon else 0.0
    forward = 1.0 if affine_end >= 0.0 else -1.0

    metric_and_derivatives = spacetime.metric_and_derivatives
    i_r = spacetime.coordinates.index("r") if "r" in spacetime.coordinates else None
    sides = []          # (radius, +1 or -1): each breakpoint and the side of it the segment is on

    def rhs(_, y):
        x = y[:4]
        for b, side in sides:
            # The metric derivatives jump at a breakpoint, and which side a point on it is given
            # is down to rounding: evaluate it, and a point just past it (the last stages of the
            # step that lands on it), from the segment's own side.
            if -_PAST * b <= side * (x[i_r] - b) < _SIDE * b:
                x = x.copy()
                x[i_r] = b + side * _SIDE * b
        g, dg = metric_and_derivatives(x)
        u = np.linalg.solve(g, y[4:])
        return np.concatenate((u, 0.5 * (dg @ u) @ u))

    def tangent(y):
        return np.linalg.solve(spacetime.metric(y[:4]), y[4:])

    def wrap(function):
        return lambda affine, y: function(affine, y[:4], tangent(y))

    fixed = [_Event("r_min", lambda _, y: spacetime.radius(y[:4]) - r_min, True, -forward)]
    if r_max is not None:
        fixed.append(_Event("r_max", lambda _, y: spacetime.radius(y[:4]) - r_max, True, forward))
    if "theta" in spacetime.coordinates:
        i_theta = spacetime.coordinates.index("theta")
        fixed.append(_Event("axis", lambda _, y: np.sin(y[i_theta]) - 1e-6, True, -1.0))
    fixed += [_Event(getattr(f, "__name__", f"event{i}"), wrap(f), bool(getattr(f, "terminal", False)),
                     float(getattr(f, "direction", 0.0))) for i, f in enumerate(events)]
    breakpoints = [_Event("breakpoint", (lambda b: lambda _, y: spacetime.radius(y[:4]) - b)(b), True, 0.0, b)
                   for b in spacetime.breakpoints]

    affine, y = 0.0, np.concatenate((x0, spacetime.metric(x0) @ u0))
    affines, states, pieces = [np.array([affine])], [y[None, :]], []
    recorded = {}
    status = "max_restarts"
    step_off = _STEP_OFF
    for _ in range(max_restarts):
        # Each segment ends at a breakpoint crossing, so the steps never straddle one.  A segment
        # that starts on a breakpoint (after a crossing, or from x0) first steps off it with that
        # breakpoint ignored, since its event function is zero there.
        on = [event for event in breakpoints
              if abs(spacetime.radius(y[:4]) - event.breakpoint) <= _ON * event.breakpoint]
        if i_r is not None:
            # the side of each breakpoint this segment is on (stepping off to, if it is on it)
            sides[:] = [(event.breakpoint, side) for event in breakpoints
                        for side in [np.sign(forward * tangent(y)[i_r]) if event in on
                                     else np.sign(y[i_r] - event.breakpoint)] if side]
        if on:
            span = step_off * min(event.breakpoint for event in on) / np.linalg.norm(tangent(y))
            end = affine + forward * min(span, abs(affine_end - affine))
            step_off *= 100.0               # in case it is still on it (a tangential start)
        else:
            end, step_off = affine_end, _STEP_OFF
        active = fixed + [event for event in breakpoints if event not in on]
        scipy_events = []
        for event in active:
            function = event.function
            function.terminal, function.direction = event.terminal, event.direction
            scipy_events.append(function)
        solution = scipy.integrate.solve_ivp(rhs, (affine, end), y, method=method, rtol=rtol, atol=atol,
                                             max_step=max_step, events=scipy_events, dense_output=dense_output)
        fired = None
        if solution.status == 1:
            index, fired = next((i, event) for i, (event, times) in enumerate(zip(active, solution.t_events))
                                if event.terminal and len(times) and times[-1] == solution.t[-1])
            if fired.breakpoint is not None:
                # scipy takes the state at an event from the interpolant of the step that straddles
                # it, which across the jump in the metric derivatives at a breakpoint is off by up
                # to ~1e-9 in p (scipy-version dependent), an error the restart would inherit:
                # integrate again from the last step before the breakpoint, which lands on it.
                last = scipy.integrate.solve_ivp(rhs, solution.t[-2:], solution.y[:, -2], method=method,
                                                 rtol=rtol, atol=atol, max_step=max_step,
                                                 dense_output=dense_output)
                if last.success:
                    solution.y[:, -1] = solution.y_events[index][-1] = last.y[:, -1]
                    if dense_output:
                        solution.sol = scipy.integrate.OdeSolution(
                            np.concatenate((solution.sol.ts[:-1], last.sol.ts[1:])),
                            solution.sol.interpolants[:-1] + last.sol.interpolants)
        affines.append(solution.t[1:])
        states.append(solution.y[:, 1:].T)
        if dense_output:
            pieces.append(solution.sol)
        for event, times, values in zip(active, solution.t_events, solution.y_events):
            for time, value in zip(times, values):
                entry = recorded.setdefault(event.name, {"affine": [], "x": [], "u": []})
                entry["affine"].append(time)
                entry["x"].append(value[:4])
                entry["u"].append(tangent(value))
        if solution.status == -1:
            status = f"failed: {solution.message}"
            break
        affine, y = solution.t[-1], solution.y[:, -1]
        if fired is not None and fired.breakpoint is None:
            status = fired.name
            break
        if affine == affine_end:
            status = "affine_end"
            break
    events_out = {name: {key: np.array(value) for key, value in entry.items()} for name, entry in recorded.items()}
    state = np.concatenate(states)
    return Geodesic(kind=kind, affine=np.concatenate(affines), x=state[:, :4], p=state[:, 4:], status=status,
                    events=events_out, spacetime=spacetime, pieces=pieces)
