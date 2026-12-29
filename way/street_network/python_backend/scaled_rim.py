"""Opt-in fixed-boundary experiments on ordinary planar compound pavement."""
import numpy as np

from .quad_charts import FixedRimQuality
from .updates import numerical_time_slices


class RimTrial:
    """One ordinary attempt, never shared across owners or Update calls."""
    def __init__(self):
        self.events = []

    def retry_steps(self, build):
        """Retry the same route without acceleration only after actual use."""
        mark = len(self.events)
        try:
            return (yield from build(self))
        except ValueError as exc:
            if len(self.events) == mark:
                raise
            self.events.append(dict(retry=str(exc)[:240]))
        yield
        return (yield from build(None))

    def fit_steps(self, solver, mesh, *, refinement=False):
        if type(solver) is not FixedRimQuality:
            return (yield from solver.improve_steps(mesh))
        budgets = {300: 32} if refinement else {100: 20, 300: 48}
        budget = budgets.get(solver.iterations)
        if (solver.power == (1 if refinement else 2)
                and budget and 1024 <= len(mesh.quads) <= 8192):
            result = yield from numerical_time_slices(_bounded_steps(solver, mesh, budget))
            if result is not None:
                self.events.append(dict(refinement=refinement, budget=budget, **result[1]))
                return result
        return (yield from solver.improve_steps(mesh))


def _next(a):
    return np.concatenate((a[1:], a[:1]))


def _prev(a):
    return np.concatenate((a[-1:], a[:-1]))


def _bounded_steps(solver, mesh, budget, *, spacing=None):
    inv = None if spacing is None else 1. / spacing**2
    n, faces = len(mesh.xyz), mesh.quads
    if (mesh.xyz.dtype != np.float64 or not 0 < n <= 4 * len(faces)
            or faces.dtype.kind != 'i' or faces.shape != (len(faces), 4)
            or faces.min() < 0 or faces.max() >= n or not np.isfinite(mesh.xyz).all()):
        return None
    ids = faces.T.astype(np.intp, order='C')
    other = _next(ids)
    codes = (np.minimum(ids, other)*n + np.maximum(ids, other)).ravel()
    code, inverse, count = np.unique(codes, return_inverse=True, return_counts=True)
    boundary = code[count == 1]
    if not len(boundary) or count.max() > 2 or np.any(ids == other):
        return None
    forward = np.bincount(inverse.ravel(), weights=(ids < other).ravel())
    if np.any(forward[count == 2] != 1):
        return None
    pinned = np.zeros(n, bool)
    pinned[boundary//n] = pinned[boundary%n] = True
    power = solver.power
    xy = mesh.xyz[:, :2].T.copy()
    rim = np.concatenate((ids, ids[:1]))
    flat = ids.ravel()

    def scatter(a):
        return np.bincount(flat, weights=a.ravel(), minlength=n)

    def energy(coords):
        pts = np.take(coords, rim, axis=1, mode='clip')
        x, y = pts[:, 1:] - pts[:, :-1]
        u, v = _next(x), _next(y)
        j = x*v - y*u
        if not np.isfinite(j).all() or j.min() <= 1.e-10:
            return np.inf, None
        ll = x*x + y*y
        q = (ll + _next(ll))/j
        value = q.sum() if power == 1 else (q*q).sum()*.25
        if inv is not None:
            value += .65 * np.sum(np.maximum(0., ll*inv - 1.)**2)
        return value, (x, y, u, v, j, q, ll)

    value, state = energy(xy)
    if not np.isfinite(value):
        return None
    steps = backtracks = 0
    previous = 0.
    for iteration in range(budget):
        yield
        x, y, u, v, j, q, ll = state
        if (iteration == 0 and np.all(ll.max(0) <= solver.target_ratio**2 * ll.min(0))
                and np.min(j/np.sqrt(ll*_next(ll))) >= .1):
            break
        # Each edge contributes to two corner energies. Scale the scattered
        # negative gradient by half the trace of the local Hessian block.
        w = 1./j if power == 1 else q/j
        z = q*w
        k = 2.*(w + _prev(w))
        gx = k*x - z*v + _prev(z*y)
        gy = k*y + z*u - _prev(z*x)
        h = z/j if power == 1 else (1.5*z - 2./j)/j
        diag = h*_next(ll) + _prev(h*((x+u)**2 + (y+v)**2)) + _prev(_prev(h*ll))
        if inv is not None:
            # Long-edge penalty, with the half trace at both endpoints.
            loss = ll*inv - 1.
            grad = 2.6*inv*np.maximum(0., loss)
            gx += grad*x
            gy += grad*y
            trace = 2.6*inv*np.where(loss > 0., 2.*loss+1., 0.)
            diag += trace + _prev(trace)
        mass = scatter(diag)
        if not np.isfinite(mass).all() or mass.min() <= 0.:
            return None
        direction = np.stack((scatter(gx-_prev(gx)), scatter(gy-_prev(gy))))/mass
        direction[:, pinned] = 0.
        for bt in range(10):
            if bt:
                yield
            proposal = xy + (.85 * 2.**-bt)*direction
            if bt == 0:
                proposal += .73*previous
            cost, trial = energy(proposal)
            if cost < value*(1. - 1.e-12):
                previous = proposal - xy if not bt else 0.
                xy, value, state = proposal, cost, trial
                steps += 1
                backtracks += bt
                break
        else:
            break
    xyz = mesh.xyz.copy()
    xyz[~pinned, :2] = xy.T[~pinned]
    return mesh.with_positions(xyz), dict(steps=steps, energy=float(value), boundary_error=0., backtracks=backtracks)
