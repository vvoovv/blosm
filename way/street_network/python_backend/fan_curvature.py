"""Local, direct quad bisection on compact fans with concentrated curvature."""
from dataclasses import replace
import numpy as np

from . import compact_quad_charts as compact
from .compact_island import _incident_patch
from .island_quad_charts import _shape, _qualified
from .island_warp import _rows
from .mesh import Mesh
from .slope_projection import corner_matrices


def _severe(mesh):
    rows, scale = _rows(mesh.xyz[:, :2], mesh.quads)
    twist = abs((rows * (mesh.xyz[mesh.quads, 2] - mesh.xyz[0, 2])).sum(1))
    return int(np.count_nonzero((twist > .06) & (twist > .001 * scale)))


def _select(mesh, spacing):
    """Estimate chord error from endpoint gradients and transverse jumps."""
    xyz, faces = mesh.xyz, mesh.quads
    grad = np.einsum('fijk,fk->fij', corner_matrices(mesh), xyz[faces, 2] - xyz[0, 2])
    count = np.bincount(faces.ravel())
    mean = np.stack([np.bincount(faces.ravel(), weights=g.ravel()) / count
                     for g in grad.transpose(2, 0, 1)], axis=1)
    edges = np.stack((faces, np.roll(faces, -1, 1)), axis=2).reshape(-1, 2)
    keys = np.sort(edges, axis=1).astype(np.int64) @ np.array([len(xyz), 1])
    order = np.argsort(keys)
    same = np.diff(keys[order]) == 0
    i, j = order[:-1][same], order[1:][same]
    start, end = grad.reshape(-1, 2), np.roll(grad, -1, 1).reshape(-1, 2)
    # Adjacent faces traverse their common edge in opposite directions.
    jump = np.maximum(np.linalg.norm(start[i]-end[j], axis=1),
                      np.linalg.norm(end[i]-start[j], axis=1))
    edges = edges[i]
    a, b = edges.T
    d = xyz[b, :2]-xyz[a, :2]
    length = np.linalg.norm(d, axis=1)
    chord = abs(((mean[b]-mean[a])*d).sum(1)) / 8.
    score = np.maximum(chord, jump*length/16.) / (.002*spacing)
    score[length < .25*spacing] = 0.
    weights = np.bincount(edges.ravel(), weights=np.repeat(np.minimum(score, 3.)**2, 2),
                          minlength=len(xyz))
    neighbors = {}
    for a, b in edges[score > 1.]:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    active = np.zeros(len(xyz), bool)
    fixed = np.zeros_like(active)
    fixed[mesh.seams[0]] = True
    for node in np.argsort(-weights, kind='stable'):
        if node in neighbors and not fixed[node] and not active[neighbors[node]].any():
            active[node] = True
    return active


def _bisect_steps(mesh, active, limit):
    """A cyclic binary labeling has zero, two or four changes per quad."""
    xyz, faces = mesh.xyz, mesh.quads
    sides = active[faces] != active[np.roll(faces, -1, 1)]
    count = sides.sum(1)
    changed = np.flatnonzero(count)
    opposite = (sides[:, 0] & sides[:, 2]) | (sides[:, 1] & sides[:, 3])
    added = int(np.sum(np.where(count == 4, 3, np.where(opposite, 1, count))))
    if (not added or count.sum() > 2*512 or added > len(faces)//3
            or added + len(faces) > limit):
        raise ValueError('Curvature refinement exceeds its local growth allowance')
    points, midpoints, quads = [], {}, []

    def point(v):
        points.append(v)
        return len(xyz) + len(points) - 1

    def middle(x, y):
        key = min(x, y), max(x, y)
        if key not in midpoints:
            midpoints[key] = point(.5*(xyz[x]+xyz[y]))
        return midpoints[key]

    for index, k in enumerate(changed):
        if index % 64 == 0:
            yield
        mask, face = sides[k], faces[k]
        if count[k] == 4:
            center = point(xyz[face].mean(axis=0))
            for z in range(4):
                quads.append([face[z], middle(face[z], face[(z+1)%4]), center,
                              middle(face[z-1], face[z])])
        elif opposite[k]:
            a, b, c, d = np.roll(face, -np.flatnonzero(mask)[0])
            p, r = middle(a, b), middle(c, d)
            quads.extend([[a, p, r, d], [p, b, c, r]])
        else:
            a, b, c, d = np.roll(face, -np.flatnonzero(mask & np.roll(mask, -1))[0])
            p, r = middle(a, b), middle(b, c)
            center = point(xyz[face].mean(axis=0))
            quads.extend([[a, p, center, d], [p, b, r, center], [center, r, c, d]])
    coords = np.vstack((xyz, points))
    coords[:, 2] = 0.
    return Mesh(coords, np.vstack((faces[count == 0], quads)), mesh.material, dict(mesh.seams))


def _outliers(mesh):
    diagonal = _rows(mesh.xyz[:, :2], mesh.quads)
    if diagonal is None:
        raise ValueError('Cannot assess twist on a nonconvex quad')
    rows, scale = diagonal
    twist = abs((rows * (mesh.xyz[mesh.quads, 2] - mesh.xyz[0, 2])).sum(1))
    return twist, twist/scale


def steep_rim(mesh, twist, gap):
    fixed = np.zeros(len(mesh.xyz), bool)
    fixed[mesh.seams[0]] = True
    return bool(((twist > .06) & (gap > .010) & fixed[mesh.quads].any(1)).any())


def check_graded_rim(mesh):
    if steep_rim(mesh, *_outliers(mesh)):
        raise ValueError('Angular layout retained a severe curb twist after grading')


def _focused_marks(mesh, field, spacing, twist, gap):
    # Mark both spokes around a steep fixed corner. Never bisect a rim edge.
    faces = mesh.quads
    active = np.zeros(len(mesh.xyz), bool)
    active[faces[(twist > .045) & (gap > .004)]] = True
    active[mesh.seams[0]] = False
    # A low-twist face may still miss the curved profile between corners.
    selected = _select(mesh, spacing)
    ids = np.flatnonzero(~active[faces].any(1) & selected[faces].any(1))
    if 0 < len(ids) <= 512:
        centers = mesh.xyz[faces[ids]].mean(1)
        heights = yield from field.evaluate_steps(centers[:, :2])
        extra = ids[abs(centers[:, 2]-heights) > .005]
        nodes = faces[extra]
        active[nodes[selected[nodes]]] = True
    return active


def _focused_steps(chart, mesh, field, spacing, max_cells, twist, gap):
    budget = min(max_cells, 8192, len(mesh.quads)*4//3)
    initial = _severe(mesh)
    peak = twist.max(), gap.max()
    attempts = []
    best = None
    for _ in range(2):
        record = {}
        attempts.append(record)
        try:
            active = yield from _focused_marks(mesh, field, spacing, twist, gap)
            if not active.any():
                record['reason'] = 'no eligible spokes'
                break
            pair = yield from _pass_steps(chart, mesh, field, spacing, budget, focused=active)
        except ValueError as exc:
            record['reason'] = str(exc)[:240]
            break
        if pair is None:
            record['reason'] = 'no further refinement'
            break
        new_t, new_g = _outliers(pair[1])
        record.update(pair[0].metadata['curvature_refinement'])
        record.update(peak_twist=float(new_t.max()), peak_gap=float(new_g.max()))
        if new_t.max() > twist.max() or new_g.max() > gap.max():
            record['reason'] = 'increased peak'
            break
        chart, mesh = pair
        twist, gap = new_t, new_g
        # A first subdivision can temporarily increase the count. Only grade
        # a proposal that improves the peaks without increasing that count.
        if record['after'] <= initial and twist.max() < peak[0] and gap.max() < peak[1]:
            best = pair
    return best, tuple(attempts)


def refine_steps(chart, mesh, field, spacing, max_cells):
    if (chart is not None and 'angular_cuts' in chart.metadata and set(mesh.seams) == {0}
            and len(mesh.quads) < min(8192, max_cells)):
        twist, gap = _outliers(mesh)
        if steep_rim(mesh, twist, gap):
            proposal, attempts = yield from _focused_steps(
                chart, mesh, field, spacing, max_cells, twist, gap)
            chart.metadata['focused_attempts'] = attempts
            if proposal is not None:
                proposal[0].metadata['focused_attempts'] = attempts
                return proposal
    if (chart is None or 'angular_cuts' not in chart.metadata or len(mesh.quads) >= min(8192, max_cells)
            or 100*_severe(mesh) > len(mesh.quads)):
        return (yield from _pass_steps(chart, mesh, field, spacing, max_cells))
    twist, gap = _outliers(mesh)
    if not ((twist > .06) & (gap > .005)).any():
        return None
    proposal, reports = None, []
    budget = min(max_cells, len(mesh.quads)*4//3)
    for _ in range(2):
        marked = (twist > .06) & (gap > .002)
        near = np.zeros(len(mesh.xyz), bool)
        near[mesh.quads[marked]] = True
        try:
            pair = yield from _pass_steps(chart, mesh, field, spacing, budget, near=near)
        except ValueError:
            if proposal is None:
                raise
            break
        if pair is None:
            break
        new_twist, new_gap = _outliers(pair[1])
        if new_twist.max() >= twist.max() or new_gap.max() >= gap.max():
            break
        chart, mesh = proposal = pair
        reports.append(chart.metadata['curvature_refinement'])
        chart.metadata['local_curvature_passes'] = tuple(reports)
        twist, gap = new_twist, new_gap
    return proposal


def _pass_steps(chart, mesh, field, spacing, max_cells, *, near=None, focused=None):
    """Return a separate planar chart and height seed, or decline the trial."""
    limit = min(8192, max_cells)
    if len(mesh.quads) >= limit or set(mesh.seams) != {0}:
        return None
    severe = _severe(mesh)
    if not severe or (focused is None and near is None and 100*severe <= len(mesh.quads)):
        return None
    yield
    active = _select(mesh, spacing) if focused is None else focused
    if near is not None:
        active &= near
    plane = yield from _bisect_steps(mesh, active, limit)
    free = np.arange(len(plane.xyz)) >= len(mesh.xyz)
    free[plane.quads[free[plane.quads].any(1)]] = True
    free[mesh.seams[0]] = False
    ids, local, pins = _incident_patch(plane.quads, free, limit)
    patch = Mesh(plane.xyz[ids], local, mesh.material, {0: pins})
    moved, steps = yield from compact._distribute_steps(patch, spacing)
    plane.xyz[ids] = moved.xyz
    compact._check_region(plane, (mesh.xyz[mesh.seams[0], :2],), limit)
    checks = _shape(plane)
    if not _qualified(checks):
        raise ValueError('Refined fan misses the physical or stored shape limits')
    xyz = plane.xyz.copy()
    xyz[:len(mesh.xyz), 2] = mesh.xyz[:, 2]
    free[:len(mesh.xyz)] = np.any(xyz[:len(mesh.xyz), :2] != mesh.xyz[:, :2], axis=1)
    xyz[free, 2] = yield from field.evaluate_steps(xyz[free, :2])
    candidate = plane.with_positions(xyz)
    after = _severe(candidate)
    if focused is None and after >= severe:
        return None
    report = dict(original_faces=len(mesh.quads), before=severe, after=after,
                  resampled=int(free.sum()), selected=int(active.sum()), distribution_steps=steps)
    recovery = dict(chart.metadata['fixed_rim_compound_recovery'], stored_quality=checks[1])
    metadata = dict(chart.metadata, quality=checks[0], total_quads=len(plane.quads),
                    fixed_rim_compound_recovery=recovery, curvature_refinement=report)
    return replace(chart, mesh=plane, metadata=metadata), candidate
