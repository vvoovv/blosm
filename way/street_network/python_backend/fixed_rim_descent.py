"""Coordinate-major fixed-rim descent for validated double precision inputs."""
import math

import numpy as np

from .mesh import Mesh


class _Energy:
    def __init__(self, faces, rim, power):
        self.faces, self.rim, self.power = faces, rim, power
        self.points = np.empty((2, len(faces), 5))
        self.edge = np.empty((2, len(faces), 4))
        self.next_edge = np.empty_like(self.edge)
        self.rejected = None

    def evaluate(self, xy):
        if self.rejected is not None:
            i, j, k = self.rejected
            dx, dy = xy[0, j] - xy[0, i], xy[1, j] - xy[1, i]
            if dx * (xy[1, k] - xy[1, j]) - dy * (xy[0, k] - xy[0, j]) <= 1.e-10:
                return math.inf
        # Indices have been range checked before entering the descent.
        np.take(xy, self.rim, axis=1, out=self.points, mode='clip')
        np.subtract(self.points[:, :, 1:], self.points[:, :, :-1], out=self.edge)
        self.next_edge[:, :, :3] = self.edge[:, :, 1:]
        self.next_edge[:, :, 3] = self.edge[:, :, 0]
        x, y = self.edge
        u, v = self.next_edge
        self.jac = x*v - y*u
        if self.jac.min() <= 1.e-10:
            face, corner = divmod(int(self.jac.argmin()), 4)
            self.rejected = tuple(self.faces[face, (corner+i) % 4] for i in range(3))
            return math.inf
        xx, yy = x*x, y*y
        self.squared = xx + yy
        self.numerator = (xx + u*u) + (yy + v*v)
        shape = self.numerator / self.jac
        return float(np.sum(shape) if self.power == 1 else np.sum(shape*shape) / 4.)

    def violation(self, limit, previous):
        # A witness can prove more work is needed, never that we are done.
        if previous is not None:
            lengths = np.sqrt(self.squared[previous])
            if lengths.max() / lengths.min() > limit:
                return previous
        lengths = np.sqrt(self.squared)
        ratio = lengths.max(axis=1) / lengths.min(axis=1)
        if ratio.max() > limit:
            return int(ratio.argmax())
        sine = self.jac / (lengths * np.roll(lengths, -1, axis=1))
        if sine.min() < .1:
            return int(sine.argmin() // 4)
        return None


class _Gradient:
    def __init__(self, faces, vertices):
        self.targets = np.stack([
            np.stack((faces[:, i], faces[:, (i + 1) % 4], faces[:, (i + 2) % 4]))
            for i in range(4)]).reshape(-1).astype(np.intp, copy=False)
        self.terms = np.empty((2, 4, 3, len(faces)))
        self.vertices = vertices

    def evaluate(self, state):
        x, y = state.edge
        u, v = state.next_edge
        d, r = state.jac, state.numerator
        dd = d*d
        # Preserve both divisions and corner/contribution/face scatter order.
        dx = 2.*x/d - r*v/dd
        dy = 2.*y/d + r*u/dd
        du = 2.*u/d + r*y/dd
        dv = 2.*v/d - r*x/dd
        if state.power == 2:
            factor = r / (2.*d)
            for term in (dx, dy, du, dv):
                term *= factor
        for to, a, b in ((self.terms[0], dx, du), (self.terms[1], dy, dv)):
            to[:, 0], to[:, 1], to[:, 2] = -a.T, (a-b).T, b.T
        return np.array([np.bincount(self.targets, weights=v.ravel(), minlength=self.vertices)
                         for v in self.terms])


class _CornerEnergy(_Energy):
    """Keep faces contiguous within each corner for longer descents."""
    def __init__(self, faces, rim, power):
        self.faces, self.rim, self.power = faces, rim.T.copy(), power
        self.points = np.empty((2, 5, len(faces)))
        edges = np.empty_like(self.points)
        self.edge, self.next_edge = edges[:, :4], edges[:, 1:]
        self.rejected = None

    def evaluate(self, xy):
        if self.rejected is not None:
            i, j, k = self.rejected
            dx, dy = xy[0, j] - xy[0, i], xy[1, j] - xy[1, i]
            if dx * (xy[1, k] - xy[1, j]) - dy * (xy[0, k] - xy[0, j]) <= 1.e-10:
                return math.inf
        np.take(xy, self.rim, axis=1, out=self.points, mode='clip')
        np.subtract(self.points[:, 1:], self.points[:, :-1], out=self.edge)
        self.next_edge[:, -1] = self.edge[:, 0]
        x, y = self.edge
        u, v = self.next_edge
        self.jac = (x*v - y*u).T
        if self.jac.min() <= 1.e-10:
            face, corner = divmod(int(self.jac.argmin()), 4)
            self.rejected = tuple(self.faces[face, (corner+i) % 4] for i in range(3))
            return math.inf
        xx, yy = x*x, y*y
        self.squared = (xx + yy).T
        xx += u*u
        yy += v*v
        xx += yy
        self.numerator = xx.T
        np.divide(xx, self.jac.T, out=yy)
        if self.power == 2:
            yy *= yy
        # Sum in original face order so backtracking decisions are identical.
        total = np.sum(yy.T.copy())
        return float(total if self.power == 1 else total / 4.)


class _CornerGradient(_Gradient):
    def evaluate(self, state):
        x, y = state.edge
        u, v = state.next_edge
        d, r = state.jac.T, state.numerator.T
        dd = d*d
        factor = r / (2.*d) if state.power == 2 else None
        for to, a, b in ((self.terms[0], 2.*x/d - r*v/dd, 2.*u/d + r*y/dd),
                         (self.terms[1], 2.*y/d + r*u/dd, 2.*v/d - r*x/dd)):
            if factor is not None:
                a *= factor
                b *= factor
            np.negative(a, out=to[:, 0])
            np.subtract(a, b, out=to[:, 1])
            to[:, 2] = b
        return np.array([np.bincount(self.targets, weights=v.ravel(), minlength=self.vertices)
                         for v in self.terms])


def fit_steps(solver, mesh):
    n, faces = len(mesh.xyz), mesh.quads
    if (mesh.xyz.dtype != np.float64 or not 0 < n <= 2_000_000 or
            faces.dtype.kind != 'i' or faces.ndim != 2 or faces.shape[1] != 4 or
            not len(faces) or faces.min() < 0 or faces.max() >= n or
            not np.isfinite(mesh.xyz).all()):
        return (yield from solver._reference_iterations(mesh))

    # Integer ordering matches sorting by the two endpoint indices. Each
    # incidence of an undirected edge has the same squared length.
    a = faces.ravel().astype(np.int64)
    b = faces[:, [1, 2, 3, 0]].ravel()
    code = np.minimum(a, b)*n + np.maximum(a, b)
    edge, first, count = np.unique(code, return_index=True, return_counts=True)
    boundary = edge[count == 1]
    pinned = np.zeros(n, bool)
    pinned[boundary // n] = True
    pinned[boundary % n] = True
    dst = np.r_[edge % n, edge // n]
    degree = np.bincount(dst, minlength=n)
    if not len(boundary) or not degree.all() or np.any(a == b):
        return (yield from solver._reference_iterations(mesh))
    first = np.tile(first, 2)
    del a, b, code, edge, count, boundary
    xy = mesh.xyz[:, :2].T.copy()
    rim = np.ascontiguousarray(faces[:, [0, 1, 2, 3, 0]], dtype=np.intp)
    large = len(faces) >= 512 and solver.iterations >= 100
    energy, gradient = (_CornerEnergy, _CornerGradient) if large else (_Energy, _Gradient)
    current, trial = (energy(faces, rim, solver.power) for _ in range(2))
    scatter = gradient(faces, n)
    value = current.evaluate(xy)
    if not np.isfinite(value):
        raise ValueError('Quality improvement requires a positive initial mesh')
    accepted, bad = 0, None
    for _ in range(solver.iterations):
        bad = current.violation(solver.target_ratio, bad)
        if bad is None:
            break
        yield
        gradient = scatter.evaluate(current)
        mean2 = np.bincount(dst, weights=current.squared.ravel()[first], minlength=n) / degree
        move = -gradient * mean2 / degree
        move[:, pinned] = 0.
        norm = np.sqrt(move[0]**2 + move[1]**2)
        cap = .2 * np.sqrt(mean2)
        move *= np.minimum(1., np.divide(cap, norm, out=np.ones_like(norm), where=norm > 0.))
        for power in range(16):
            if power:
                yield
            proposal = xy + (2.**-power)*move
            proposed = trial.evaluate(proposal)
            if proposed < value*(1. - 1e-12):
                xy, value = proposal, proposed
                current, trial = trial, current
                accepted += 1
                break
        else:
            break
    result = Mesh(np.column_stack((xy.T, mesh.xyz[:, 2])), faces, mesh.material, dict(mesh.seams))
    error = np.linalg.norm(xy.T[pinned] - mesh.xyz[pinned, :2], axis=1)
    return result, dict(steps=accepted, energy=value, boundary_error=float(error.max()))
