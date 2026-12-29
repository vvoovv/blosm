"""Bounded profile recovery on early single-disk layouts, before grading."""
from dataclasses import dataclass
import numpy as np
from .mesh import cross
from .shared_block_refinement import _edges, _edge_errors, _acceptable, _pattern, _replace_steps


def _diagonal_steps(mesh, field, idx, count, errors, marked):
    """Probe the common XY point of both possible display diagonals."""
    sides = errors[idx]
    query = np.flatnonzero((sides.max(1) >= .0015) & ~marked[idx].any(1))
    if len(query) > 4096:
        raise ValueError('Profile diagonal probe budget exceeded')
    if not len(query):
        return
    p = mesh.xyz[mesh.quads[query]]
    u, v, w = p[:, 2]-p[:, 0], p[:, 3]-p[:, 1], p[:, 1]-p[:, 0]
    det = cross(u, v)
    if np.any(det <= 0.):
        raise ValueError('Profile probe requires convex quads')
    s, t = cross(w, v)/det, cross(w, u)/det
    if not np.all((s > 0.) & (s < 1.) & (t > 0.) & (t < 1.)):
        raise ValueError('Profile diagonals do not cross inside the quad')
    first = p[:, 0]+u*s[:, None]
    second = p[:, 1]+v*t[:, None]
    h = yield from field.evaluate_steps(first[:, :2])
    loss = np.maximum(abs(h-first[:, 2]), abs(h-second[:, 2]))
    selected = query[loss > .004]
    scores = sides[selected]**2
    odd = scores[:, 0]+scores[:, 2] < scores[:, 1]+scores[:, 3]
    edges = idx[selected[:, None], np.array([0, 2])+odd[:, None]]
    marked[edges[count[edges] == 2]] = True


# The bit order is the original face walk. Stable ordering breaks ties by
# the lower mask and is independent of the order in which cells are yielded.
_MASKS = np.array([[(bits >> j) & 1 for j in range(4)] for bits in range(16)], bool)


def _choices(mask, weights):
    yield mask
    subsets = [v for v in _MASKS[1:] if np.all(~v | mask) and not np.array_equal(v, mask)]
    yield from sorted(subsets, key=lambda v: -np.dot(weights, v))
    yield _MASKS[0]


def _resolve_steps(mesh, patterns, idx, marked, errors):
    """Only remove shared marks. Revisit neighbours after any removal."""
    attempts = 0
    for _ in range(12):
        cells = np.flatnonzero(marked[idx].any(1))
        if len(cells) > 4096:
            raise ValueError('Profile refinement exceeds the local cell budget')
        changed = False
        for cell in cells:
            row = idx[cell]
            mask = marked[row]
            if not mask.any():
                continue
            corners = mesh.xyz[mesh.quads[cell], :2]
            for choice in _choices(mask, errors[row]**2):
                if not choice.any():
                    break
                if attempts >= 16384:
                    raise ValueError('Profile pattern budget exceeded')
                if attempts % 32 == 0:
                    yield
                attempts += 1
                faces, _, xy = _pattern(patterns, choice, corners)
                if _acceptable(faces, xy):
                    break
            if choice is not mask:
                marked[row] = choice
                changed = True
        if not changed:
            return cells
    raise ValueError('Profile patterns did not stabilize')


@dataclass
class ProfileTrial:
    """One product attempt. All tolerances use physical metres."""
    started: bool = False
    added: int = 0

    def refine_steps(self, mesh, field, patterns, max_cells):
        initial = len(mesh.quads)
        if (mesh.uv_layers or len(mesh.seams) != 1 or not 0 < initial <= min(max_cells, 30000)
                or not field.ceiling > field.datum):
            return mesh
        budget = min(max_cells, 7*initial//5)
        base = len(mesh.xyz)
        # A failed field query is itself speculative. Allow a clean replay
        # then, but avoid duplicating ordinary grading after a declined probe.
        self.started = True
        for first, threshold in ((0, .0025), (base, .0015)):
            yield
            idx, a, b, count, length, jump = _edges(mesh)
            errors = yield from _edge_errors(mesh.xyz, field, a, b, count, length, jump, first)
            if not first and errors.max() <= .005:
                self.started = False
                return mesh
            marked = errors > threshold
            if not first:
                yield from _diagonal_steps(mesh, field, idx, count, errors, marked)
            cells = yield from _resolve_steps(mesh, patterns, idx, marked, errors)
            if not len(cells):
                self.started = bool(self.added)
                break
            mesh = yield from _replace_steps(mesh, field, patterns, budget, idx, marked, cells)
            self.added = len(mesh.quads)-initial
        return mesh
