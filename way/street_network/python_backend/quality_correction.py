"""Bounded planar quad correction aimed at the actual publication limits.

Physical rim vertices stay exact. Positive corner Jacobians are mandatory on
every accepted step. Feasibility is measured, never inferred from proxy energy.
"""
import math
import numpy as np
from .updates import drain_steps, numerical_time_slices
from .mesh import Mesh, cross


def correct_publication_rounding(mesh, published, max_cells):
    """Repair a positive planar chart locally when rounding alone spoils its shape."""
    from .four_side_charts import quality
    from .mesh import publication_coordinates

    physical = quality(mesh)
    if physical['maximum_edge_ratio'] > 8. or physical['minimum_corner_sine'] < .03:
        raise ValueError('Physical-hole pavement atlas fails physical-coordinate quality')
    faces = mesh.quads
    points = published.xyz[faces, :2]
    edges = np.roll(points, -1, axis=1) - points
    lengths = np.linalg.norm(edges, axis=2)
    sines = cross(edges, np.roll(edges, -1, axis=1)) / (lengths * np.roll(lengths, -1, axis=1))
    bad = (lengths.max(axis=1) > 8. * lengths.min(axis=1)) | (sines.min(axis=1) < .03)
    adjacent = np.isin(faces, np.unique(faces[bad])).any(axis=1)
    fixed = np.setdiff1d(np.arange(len(mesh.xyz)), faces[adjacent])
    solver = QuadShapeCorrection(max_cells=max_cells, max_iterations=200, maximum_ratio=7.99,
                                 target_ratio=7.6, minimum_sine=.0301, target_sine=.05)
    # The solver also pins every physical boundary vertex, including hole rims.
    fit, _ = yield from solver.improve_steps(published, fixed_vertices=fixed)
    candidate = mesh.with_positions(mesh.xyz + (fit.xyz - published.xyz))
    physical = quality(candidate)
    stored = quality(candidate.with_positions(publication_coordinates(candidate.xyz, 1., physical=True)))
    if any(q['maximum_edge_ratio'] > 8. or q['minimum_corner_sine'] < .03 for q in (physical, stored)):
        raise ValueError('Physical-hole pavement atlas fails stored-coordinate quality')
    return candidate, physical, stored


class QuadShapeCorrection:
    def __init__(self, *, max_iterations=2500, max_cells=50000, maximum_ratio=8., target_ratio=7.75,
                 minimum_sine=.03, target_sine=.05):
        if (type(max_iterations) is not int or max_iterations < 1 or type(max_cells) is not int or max_cells < 1
                or not all(math.isfinite(v) for v in (maximum_ratio, target_ratio, minimum_sine, target_sine))
                or not 1. < target_ratio < maximum_ratio or not 0. < minimum_sine < target_sine < 1.):
            raise ValueError('Invalid quad-shape correction bounds')
        self.max_iterations, self.max_cells = max_iterations, max_cells
        self.maximum_ratio, self.target_ratio = maximum_ratio, target_ratio
        self.minimum_sine, self.target_sine = minimum_sine, target_sine

    @staticmethod
    def _active_faces(faces, fixed):
        # Include every incident face of every movable vertex. Most faces
        # can be constant during the final, local float32 correction.
        if len(faces) < 128 or np.count_nonzero(fixed) < len(fixed)//2:
            return None
        active = np.flatnonzero(~fixed[faces].all(axis=1))
        if not 0 < len(active) <= len(faces)//2:
            return None
        return _ActiveFaces(active, faces[active])

    def evaluate(self, xy, faces, *, gradient=False, _active=None):
        if _active is not None and _active.ratios is not None:
            faces = _active.faces
        edge = np.roll(xy[faces], -1, axis=1) - xy[faces]
        lengths = np.linalg.norm(edge, axis=-1)
        next_edge = np.roll(edge, -1, axis=1)
        jac = cross(edge, next_edge)
        if jac.min() <= 1e-10 or lengths.min() <= 1e-12:
            return math.inf, None, None
        low, high = lengths.argmin(axis=1), lengths.argmax(axis=1)
        rows = np.arange(len(faces))
        a, b = lengths[rows, high], lengths[rows, low]
        ratios = a / b
        sine = jac / (lengths * np.roll(lengths, -1, axis=1))
        # Keep the original reduction order and loss of all pinned faces.
        # Removing even a constant offset can change line-search decisions.
        all_sines = sine
        if _active is not None:
            ratios, all_sines = _active.update(ratios, sine)
        error = np.maximum(0., ratios - self.target_ratio)
        angle_error = np.maximum(0., self.target_sine - all_sines)
        value = float(np.sum(error ** 2) + 64. * np.sum(angle_error ** 2))
        report = dict(maximum_edge_ratio=float(ratios.max()), minimum_corner_sine=float(all_sines.min()),
                      cells_above_ratio_limit=int(np.sum(ratios > self.maximum_ratio)), loss=value)
        if not gradient:
            return value, report, None
        if _active is not None and faces is _active.faces:
            error, angle_error = error[_active.ids], angle_error[_active.ids]
        result = np.zeros_like(xy)
        ge = np.zeros_like(edge)
        ge[rows, high] += (2. * error / (a * b))[:, None] * edge[rows, high]
        ge[rows, low] -= (2. * error * a / b ** 3)[:, None] * edge[rows, low]
        right = lambda v: np.stack((v[..., 1], -v[..., 0]), axis=-1)
        factor = -128. * angle_error
        denominator = lengths * np.roll(lengths, -1, axis=1)
        ga = (right(next_edge) / denominator[..., None]
              - sine[..., None] * edge / lengths[..., None] ** 2) * factor[..., None]
        gb = (-right(edge) / denominator[..., None]
              - sine[..., None] * next_edge / np.roll(lengths, -1, axis=1)[..., None] ** 2) * factor[..., None]
        ge += ga + np.roll(gb, 1, axis=1)
        for i in range(4):
            np.add.at(result, faces[:, i], -ge[:, i])
            np.add.at(result, faces[:, (i + 1) % 4], ge[:, i])
        return value, report, result

    def qualified(self, report):
        return (report is not None and report['maximum_edge_ratio'] <= self.maximum_ratio
                and report['minimum_corner_sine'] >= self.minimum_sine)

    def face_losses(self, points):
        """Evaluate independent line-search trials, rejecting each folded face."""
        edge = np.roll(points, -1, axis=1) - points
        lengths = np.linalg.norm(edge, axis=2)
        turns = cross(edge, np.roll(edge, -1, axis=1))
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = lengths.max(axis=1) / lengths.min(axis=1)
            sine = turns / (lengths * np.roll(lengths, -1, axis=1))
            loss = (np.maximum(0., ratio-self.target_ratio)**2
                    + 64.*np.sum(np.maximum(0., self.target_sine-sine)**2, axis=1))
        valid = (turns.min(axis=1)>1e-10) & (lengths.min(axis=1)>1e-12)
        return np.where(valid, loss, np.inf)

    def improve(self, mesh, *, fixed_vertices=None):
        return drain_steps(self._iterations(mesh, fixed_vertices))

    def improve_steps(self, mesh, *, fixed_vertices=None):
        return numerical_time_slices(self._iterations(mesh, fixed_vertices))

    def _iterations(self, mesh, fixed_vertices):
        mesh.validate()
        if len(mesh.quads) > self.max_cells:
            raise ValueError('Quad-shape correction exceeds its cell budget')
        if np.ptp(mesh.xyz[:, 2]) > 1e-10:
            raise ValueError('Quad-shape correction needs a planar input before height construction')
        extra = np.asarray(() if fixed_vertices is None else fixed_vertices)
        if (extra.ndim != 1 or (extra.size and (extra.dtype.kind not in 'iu'
                or np.any(extra < 0) or np.any(extra >= len(mesh.xyz))))):
            raise ValueError('Quad-shape correction needs valid fixed guide vertex indices')
        extra = np.unique(extra.astype(np.int32))
        xy, faces = mesh.xyz[:, :2].copy(), mesh.quads
        initial_loss, initial, _ = self.evaluate(xy, faces)
        if self.qualified(initial):
            return mesh, dict(qualified=True, iterations=0, accepted_steps=0, final=initial,
                              initial=initial, exact_fixed_rim=True, fixed_guides=len(extra),
                              stop='already_qualified')
        edges = np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        if counts.max() > 2:
            raise ValueError('Quad-shape correction requires manifold edge incidence')
        fixed = np.zeros(len(xy), bool)
        fixed[unique[counts == 1].ravel()] = True
        fixed[extra] = True
        src, dst = np.r_[unique[:, 0], unique[:, 1]], np.r_[unique[:, 1], unique[:, 0]]
        degree = np.bincount(dst, minlength=len(xy))
        if np.any(degree == 0):
            raise ValueError('Quad-shape correction needs incident faces at every vertex')
        active = self._active_faces(faces, fixed)
        moving = None
        if (active is None and type(self) is QuadShapeCorrection and len(faces) >= 256
                and xy.dtype == np.float64 and np.max(np.abs(xy)) <= 1.e8
                and np.count_nonzero(fixed) < len(xy)//2):
            # Retain the complete score, but restrict trial geometry to
            # faces incident to vertices with a nonzero, unpinned force.
            moving = _MovingFaces(fixed)
        if active is not None:
            # Fixed vertices have zero motion. The incoming edge order and
            # original degrees of movable vertices remain unchanged.
            keep = ~fixed[dst]
            src, dst = src[keep], dst[keep]
        best, best_score, accepted = xy.copy(), math.inf, 0
        history, stop, evaluations = [], 'iteration_budget', 0
        def score(report):
            return max(report['maximum_edge_ratio'] / self.maximum_ratio,
                       self.minimum_sine / report['minimum_corner_sine'])
        for iteration in range(self.max_iterations):
            yield
            if moving is None:
                value, report, gradient = self.evaluate(xy, faces, gradient=True, _active=active)
            else:
                value, report, gradient = moving.direction(self, xy, faces)
            if score(report) < best_score:
                best, best_score = xy.copy(), score(report)
            if iteration % 100 == 0:
                history.append(dict(iteration=iteration, **report))
            # A margin avoids publishing a success at the floating-point limit.
            if (report['maximum_edge_ratio'] <= .5 * (self.maximum_ratio + self.target_ratio)
                    and report['minimum_corner_sine'] >= .5 * (self.minimum_sine + self.target_sine)):
                stop = 'qualified'
                break
            length2 = np.sum((xy[src] - xy[dst]) ** 2, axis=1)
            mean2 = np.bincount(dst, weights=length2, minlength=len(xy)) / degree
            move = -gradient * mean2[:, None] / degree[:, None]
            move[fixed] = 0.
            norm = np.linalg.norm(move, axis=1)
            cap = .1 * np.sqrt(mean2)
            move *= np.minimum(1., np.divide(cap, norm, out=np.ones_like(norm), where=norm > 0.))[:, None]
            for line in range(24):
                if line:
                    yield
                candidate = xy + 2. ** -line * move
                trial, trial_report, _ = self.evaluate(candidate, faces, _active=moving or active)
                evaluations += 1
                if trial < value * (1. - 1e-12):
                    if moving is not None:
                        moving.accepted = trial, trial_report
                    xy = candidate
                    accepted += 1
                    break
            else:
                stop = 'line_search_stalled'
                break
        _, last, _ = self.evaluate(xy, faces)
        if score(last) < best_score:
            best = xy.copy()
        _, final, _ = self.evaluate(best, faces)
        result = Mesh(np.column_stack((best, mesh.xyz[:, 2])), faces, mesh.material, dict(mesh.seams))
        result.validate()
        return result, dict(qualified=self.qualified(final), iterations=iteration + 1,
            accepted_steps=accepted, line_search_evaluations=evaluations, initial=initial, initial_loss=initial_loss,
            final=final, history=history, exact_fixed_rim=bool(np.array_equal(best[fixed], mesh.xyz[fixed, :2])),
            fixed_guides=len(extra),
            stop=stop, construction='fixed-rim edge-ratio and angle violation correction')


class _ActiveFaces:
    """One correction call owns the full metrics and its ordered moving subset."""
    def __init__(self, ids, faces):
        self.ids, self.faces = ids, faces
        self.ratios = self.sines = None

    def update(self, ratios, sines):
        if self.ratios is None:
            self.ratios, self.sines = ratios, sines
        else:
            self.ratios[self.ids] = ratios
            self.sines[self.ids] = sines
        return self.ratios, self.sines


class _MovingFaces(_ActiveFaces):
    """Full accepted metrics with one replaceable subset per line search."""
    def __init__(self, fixed):
        super().__init__(None, None)
        self.fixed = fixed
        self.accepted = None

    def direction(self, solver, xy, faces):
        if self.accepted is None:
            value, report, _ = solver.evaluate(xy, faces, _active=self)
        else:
            value, report = self.accepted
        # A squared positive part has zero derivative at the target too.
        bad = (self.ratios > solver.target_ratio) | (self.sines.min(axis=1) < solver.target_sine)
        if not bad.any():
            return value, report, np.zeros_like(xy)
        _, _, gradient = solver.evaluate(xy, faces[bad], gradient=True)
        movable = ((gradient[:, 0] != 0.) | (gradient[:, 1] != 0.)) & ~self.fixed
        # Include neighboring faces even if their current loss is zero.
        # Every trial overwrites these same rows. Only an accepted trial
        # starts another direction, so rejected rows never seed a new step.
        self.ids = np.flatnonzero(movable[faces].any(axis=1))
        if not len(self.ids):
            self.ids = np.arange(len(faces))
        self.faces = faces[self.ids]
        return value, report, gradient
