"""Direct provisional quads for one certified source/reflex exterior.

Shared cuts are computational. Only the complete assembled disk has a
physical boundary, so an interior corner can be relaxed across a cut.
"""
from dataclasses import replace
import numpy as np
from .mesh import Assembler, Mesh, cross, publication_coordinates
from .four_side_charts import FourSidedQuadChart, quality
from .quad_charts import LayeredQuadChart
from .quad_rotations import QuadEdgeRotations
from .local_quad_grading import _collars
from .fixed_rim_quad_repair import _motion, _shape, _conflicting_nodes


def _taper(partition, samples):
    """Redistribute internal samples without changing the block dimensions."""
    xy = samples.xy.copy()
    scale = np.full(len(xy), np.inf)
    for loop in samples.boundary_loops:
        ids = np.asarray(loop)
        lengths = np.linalg.norm(xy[ids] - xy[np.roll(ids, -1)], axis=1)
        scale[ids] = np.minimum(lengths, np.roll(lengths, 1))
    start = len(partition.xy)
    for i, count in sorted(samples.cut_intervals.items()):
        edge = partition.edges[i]
        a, b = edge.first, edge.last
        length = np.linalg.norm(xy[b] - xy[a])
        if count > 2 and 7.3 * min(scale[a], scale[b]) < length/count:
            growth = 2.4 ** np.minimum(np.arange(count), 32)
            cap = np.minimum(7.3*scale[a]*growth, 7.3*scale[b]*growth[::-1])
            if cap.sum() > length:
                lo, hi = 0., length
                for _ in range(40):
                    mid = (lo + hi)*.5
                    if np.minimum(cap, mid).sum() >= length:
                        hi = mid
                    else:
                        lo = mid
                ratios = np.cumsum(np.minimum(cap, hi))[:-1, None]/length
                xy[start:start+count-1] = xy[a] + ratios*(xy[b]-xy[a])
        start += count-1
    rim = list(samples.boundary_refs)
    if start != len(xy) or not np.array_equal(samples.xy[rim], xy[rim]):
        raise ValueError('Internal spacing changed a source sample')
    xy.flags.writeable = False
    return replace(samples, xy=xy)


def _metrics(xy, faces):
    edges = xy[np.roll(faces, -1, 1)] - xy[faces]
    lengths = np.linalg.norm(edges, axis=2)
    turns = cross(edges, np.roll(edges, -1, 1))
    if np.any(lengths <= 0.):
        raise ValueError('Collapsed provisional edge')
    return lengths.max(1)/lengths.min(1), (turns/(lengths*np.roll(lengths, -1, 1))).min(1)


def _leaf_steps(chart, boundary, remaining):
    four = FourSidedQuadChart(chart.patterns, max_cells=remaining, quality_iterations=20)
    if len(boundary) < 12:
        try:
            return (yield from four.build_steps(boundary)).mesh, 'small'
        except ValueError:
            pass
    else:
        best = None
        for _, corners in (yield from four.corners_steps(boundary))[:6]:
            yield
            try:
                mesh, _ = four.map(boundary, corners)
                quality(mesh)
                ratio, sine = _metrics(mesh.xyz[:, :2], mesh.quads)
            except ValueError:
                continue
            r, s = ratio.max(), sine.min()
            if r <= 8. and s >= .03:
                return mesh, 'direct'
            defects = int(np.count_nonzero((ratio > 7.5) | (sine < .08)))
            if r < 160. and s > .018 and defects < .22 * len(mesh.quads) and r*s < 150.:
                cost = len(mesh.quads) + 4*defects
                if best is None or cost < best[0]:
                    best = cost, mesh
                if r < 24. and s > .07:
                    break
        if best is not None:
            return best[1], 'provisional'
    radial = LayeredQuadChart(chart.patterns, spacing=chart.spacing, max_cells=remaining,
                              quality_iterations=0)
    return (yield from radial.build_steps(boundary, require_quality=False)).mesh, 'layered'


def _polish_steps(mesh):
    """Damped per-vertex Newton steps on the sum of inverse mean ratios."""
    faces = mesh.quads
    xy = mesh.xyz[:, :2].copy()
    pinned = np.unique(np.concatenate(list(mesh.seams.values())))
    slots = faces.ravel()

    def values(points):
        p = points[faces]
        a = np.roll(p, -1, 1) - p
        b = np.roll(a, -1, 1)
        d = cross(a, b)
        if not d.min() > 1e-10:
            return None
        q = (a[:, :, 0]**2 + a[:, :, 1]**2 + b[:, :, 0]**2 + b[:, :, 1]**2)/d
        return float(np.sum(q)), a, b, d, q

    current = values(xy)
    if current is None:
        raise ValueError('Provisional block has a folded corner')
    for _ in range(8):
        yield
        value, a, b, d, q = current
        ax, ay = a[:, :, 0], a[:, :, 1]
        bx, by = b[:, :, 0], b[:, :, 1]
        total = np.zeros((5, len(faces), 4))
        for j, gx, gy, hx, hy, k in ((0, -ax, -ay, -by, bx, 2.),
                                     (1, ax-bx, ay-by, ay+by, -ax-bx, 4.),
                                     (2, bx, by, -ay, ax, 2.)):
            u, v = (2.*gx-q*hx)/d, (2.*gy-q*hy)/d
            xx, yy, uv = (k-2*u*hx)/d, (k-2*v*hy)/d, -(u*hy+v*hx)/d
            total += np.roll(np.stack((u, v, xx, uv, yy)), j, 2)
        gx, gy, aa, ab, bb = [np.bincount(slots, weights=x.ravel(), minlength=len(xy)) for x in total]
        det = aa*bb-ab*ab
        det[pinned] = 1.
        if np.any(det == 0.):
            break
        shift = .8*np.column_stack((ab*gy-bb*gx, ab*gx-aa*gy))/det[:, None]
        shift[pinned] = 0.
        for j in range(10):
            trial = xy + (2.**-j)*shift
            vals = values(trial)
            if vals is not None and vals[0] < value:
                current, xy = vals, trial
                break
        else:
            break
    return mesh.with_positions(np.column_stack((xy, mesh.xyz[:, 2])))


def _descent_steps(xy, faces, fixed, damping, ratio, angle, iterations):
    value, system = _shape(xy, faces, True, ratio=ratio, angle=angle)
    if system is None:
        return xy, None
    ids, motion = yield from _motion(faces, fixed, len(xy), system, damping, iterations=iterations)
    if not len(ids):
        return xy, None
    delta = np.zeros_like(xy)
    delta[ids] = motion
    edges = xy[np.roll(faces, -1, 1)] - xy[faces]
    minimum = cross(edges, np.roll(edges, -1, 1))*.12 + 1e-10
    # Shorten moves near endangered quads before reducing the global step.
    use, guard = faces, minimum
    for _ in range(18):
        points = (xy+delta)[use]
        edges = np.roll(points, -1, 1) - points
        bad = (cross(edges, np.roll(edges, -1, 1)) < guard).any(1)
        if not bad.any():
            break
        reduced = np.unique(use[bad])
        delta[reduced] *= .5
        touched = np.zeros(len(xy), bool)
        touched[reduced] = True
        affected = touched[faces].any(axis=1)
        use, guard = faces[affected], minimum[affected]
    for attempt in range(15):
        candidate = xy + 2.**-attempt*delta
        trial, _ = _shape(candidate, faces, ratio=ratio, angle=angle)
        if trial < value:
            damping = np.clip(damping*(.7 if not attempt else 1.4 if attempt > 2 else 1.), .0001, 10.)
            return candidate, damping
    damping *= 4.
    return xy, damping if damping <= 100. else None


def _face_masks(xy, faces, ratio, angle):
    edges = xy[np.roll(faces, -1, 1)] - xy[faces]
    squared = (edges*edges).sum(2)
    if np.any(squared <= 0.):
        raise ValueError('Degenerate edge in provisional chart')
    jac = cross(edges, np.roll(edges, -1, 1))
    aspect = squared.max(1)/squared.min(1)
    sine = (jac/np.sqrt(squared*np.roll(squared, -1, axis=1))).min(1)
    return ((aspect > (ratio*.971)**2) | (sine < angle*1.255),
            (aspect > 63.5) | (sine < .035) | (jac.min(1) <= 1e-10))


def _qualified(mesh):
    for surface in (mesh, mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True))):
        q = quality(surface)
        if q['maximum_edge_ratio'] > 8. or q['minimum_corner_sine'] < .03:
            return False
    return True


def _fit_steps(mesh, max_cells):
    fixed = np.unique(np.concatenate(list(mesh.seams.values())))
    for _ in range(2):
        yield
        faces = mesh.quads.copy()
        used = set()
        for _, first, last, _, replacement in QuadEdgeRotations(max_candidates=2048).proposals(mesh):
            if first not in used and last not in used:
                faces[first], faces[last] = replacement
                used.update((first, last))
        mesh = yield from _polish_steps(Mesh(mesh.xyz, faces, mesh.material, dict(mesh.seams)))
    return (yield from _patch_steps(mesh, max_cells, fixed))


def _patch_steps(mesh, max_cells, fixed, *, local=False):
    xy, faces = mesh.xyz[:, :2], mesh.quads
    conflicts = _conflicting_nodes(mesh)
    marked = np.isin(faces, conflicts).any(axis=1)
    if local:
        from .local_quad_grading import _bad
        marked &= _bad(xy, faces)
    selected = np.flatnonzero(marked)
    if len(selected) > 64 or len(faces) + 4*len(selected) > max_cells:
        raise ValueError('Too many conflicting fixed corners for shared blocks')
    if len(selected):
        xy, faces = _collars(xy, faces, selected)
    ratio, angle = (7., .12) if local else (7.35, .16)
    damping = .02
    active, bad = _face_masks(xy, faces, ratio, angle)
    for it in range(66):
        yield
        basis = xy
        if not bad.any():
            candidate = Mesh(np.column_stack((xy, np.zeros(len(xy)))), faces,
                             mesh.material, dict(mesh.seams))
            if _qualified(candidate):
                if local:
                    return candidate
                return (yield from _compact_steps(candidate, fixed))
            basis = publication_coordinates(candidate.xyz, 1., physical=True)[:, :2]
            _, bad = _face_masks(basis, faces, ratio, angle)
            active |= bad
            if not bad.any():
                break
        if it == 65:
            break
        affected = np.zeros(len(xy), bool)
        if it > 8 and bad.sum() < 300:
            reach = bad
            for _ in range(4):
                affected[faces[reach]] = True
                affected[fixed] = False
                reach = affected[faces].any(1) & active
            lock = np.flatnonzero(~affected)
        else:
            affected[faces[active]] = True
            affected[fixed] = False
            lock = fixed
        use = affected[faces].any(1)
        if not use.any():
            break
        updated, damping = yield from _descent_steps(basis, faces[use], lock, damping,
                                                     ratio, angle, 100 if not local and bad.sum() < 100 else 16)
        xy = updated if basis is xy else xy + (updated-basis)
        if damping is None:
            break
        active[use], bad[use] = _face_masks(xy, faces[use], ratio, angle)
    raise ValueError('Shared block assembly failed its bounded shape fit')


def _compact_steps(mesh, rim):
    """Improve moderate aspect ratios while protecting the tightest cells."""
    xy, faces = mesh.xyz[:, :2].copy(), mesh.quads

    def score(p):
        ratio, sine = _metrics(p, faces)
        return np.maximum(ratio/7.95, .12/np.maximum(sine, 1e-20))

    for _ in range(3):
        q = score(xy)
        fixed = np.union1d(rim, faces[q > .95].ravel())
        active, _ = _face_masks(xy, faces, 3.1, .36)
        touched = np.zeros(len(xy), bool)
        touched[faces[active]] = True
        touched[fixed] = False
        use = faces[touched[faces].any(1)]
        if not len(use):
            break
        trial, _ = yield from _descent_steps(xy, use, fixed, .08, 3.1, .36, 10)
        stored = score(xy.astype(np.float32).astype(float))
        for _ in range(15):
            yield
            bad = np.zeros(len(faces), bool)
            for p, baseline in ((trial, q), (trial.astype(np.float32).astype(float), stored)):
                bad |= score(p) > np.maximum(1., baseline*(1.+1e-8))
                edges = p[np.roll(faces, -1, 1)] - p[faces]
                bad |= cross(edges, np.roll(edges, -1, 1)).min(1) <= 1e-10
            if not bad.any():
                break
            ids = np.unique(faces[bad])
            trial[ids] = (xy[ids]+trial[ids])*.5
        else:
            break
        xy = trial
    candidate = mesh.with_positions(np.column_stack((xy, mesh.xyz[:, 2])))
    if not _qualified(candidate):
        raise ValueError('Shared block compaction lost physical or stored quality')
    return candidate


def assemble_steps(chart, partition, samples):
    if (len(samples.boundary_loops) != 1 or len(samples.rims) < 2 or
            not chart.four_sided or len(samples.xy) > 50000):
        raise ValueError('Shared blocks require one partitioned source exterior')
    samples = _taper(partition, samples)
    assembly, reports, total = Assembler(), [], 0
    limit = min(30000, chart.max_cells)
    for i, rim in enumerate(samples.rims):
        yield
        boundary = samples.xy[list(rim)]
        if limit - total < max(1, len(rim)//2 - 1):
            raise ValueError('Insufficient cells for another shared block')
        mesh, kind = yield from _leaf_steps(chart, boundary, limit-total)
        if not np.array_equal(mesh.xyz[:len(rim), :2], boundary):
            raise ValueError('A shared block changed a prescribed edge')
        total += len(mesh.quads)
        if total > limit:
            raise ValueError('Shared assembly exceeded the provisional cell budget')
        keys = [(0, k) for k in rim] + [(1, i, k) for k in range(len(rim), len(mesh.xyz))]
        assembly.add(mesh.xyz, mesh.quads, keys)
        reports.append(dict(construction=kind, owners=[o.text() for o in partition.blocks[i].owners],
                            initial_cells=len(mesh.quads)))
    mesh = assembly.mesh()
    mesh.seams = {0: np.asarray([assembly.lookup[(0, k)] for k in samples.boundary_loops[0]],
                               dtype=np.int32)}
    refs = {assembly.lookup[(0, k)]: v for k, v in samples.boundary_refs.items()}
    mesh.validate()
    result = yield from _fit_steps(mesh, limit)
    if not np.array_equal(result.xyz[result.seams[0]], mesh.xyz[mesh.seams[0]]):
        raise ValueError('The assembled disk moved its outer rim')
    return samples, result, refs, reports
