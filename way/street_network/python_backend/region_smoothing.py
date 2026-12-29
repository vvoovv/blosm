"""Bounded height fairing on strip-certified compact island pavements."""
import numpy as np

from .compounds import rim_label
from .drainage import BoundaryDrainage
from .island_warp import _rows
from .mesh import cross
from .publication_slopes import PublicationSlopeGuard
from .surface_query import QuadHeightField


def _joint_rows(xy, faces):
    """Four signed differences of transverse gradient per shared edge."""
    a, b = faces.ravel(), np.roll(faces, -1, 1).ravel()
    keys = np.minimum(a, b)*np.int64(len(xy)) + np.maximum(a, b)
    order = np.argsort(keys, kind='stable')
    shared = keys[order[1:]] == keys[order[:-1]]
    left, right = order[:-1][shared], order[1:][shared]
    if (np.any(shared[1:] & shared[:-1]) or not np.array_equal(a[left], b[right])
            or not np.array_equal(b[left], a[right])):
        raise ValueError('Island smoothing requires consistently oriented shared edges')
    other = np.column_stack((np.roll(faces, 1, 1).ravel(), np.roll(faces, 2, 1).ravel()))
    base = np.column_stack((a[left], b[left]))
    ids = np.concatenate((np.repeat(base[:, None, :], 4, axis=1),
                          other[left][:, [0, 0, 1, 1], None],
                          other[right][:, [0, 1, 0, 1], None]), axis=2).reshape(-1, 4)
    start, end, first, last = xy[ids].transpose(1, 0, 2)
    edge = end-start
    length = np.linalg.norm(edge, axis=1)
    tangent = edge/length[:, None]

    def coefficients(point):
        offset = point-start
        return (tangent*offset).sum(1)/length, 1./cross(tangent, offset)

    # The tangent derivative is common. Subtract the two perpendicular
    # derivatives, measured relative to linear interpolation along AB.
    u, i = coefficients(first)
    v, j = coefficients(last)
    return ids, np.column_stack(((u-1.)*i-(v-1.)*j, v*j-u*i, i, -j))


def _mouth_mask(mesh, group, refs):
    sources = {p.region.owner: p for p in group.footprints}
    mouth = np.zeros(len(mesh.xyz), bool)
    for index, seam in mesh.seams.items():
        spans = group.loops[index].spans
        edges = []
        for vertex in seam:
            ref = refs[int(vertex)]
            edge = (ref.edge + int(ref.fraction >= 1.-1.e-9)) % len(spans)
            edges.append(rim_label(spans[edge], sources).kind == 'mouth')
        mouth[seam[np.asarray(edges) | np.roll(edges, 1)]] = True
    return mouth


def _bounds(z, ceiling, faces, fixed, free):
    """Keep the lowest outgoing edge downhill and protect existing flats."""
    caps = np.minimum(.005, np.maximum(0., [z, ceiling-z]))
    caps[:, ~free] = 0.
    a, b = faces.ravel(), np.roll(faces, -1, 1).ravel()
    i, j = np.r_[a, b], np.r_[b, a]
    low = np.full(len(z), np.inf)
    np.minimum.at(low, i, z[j])
    keep = (~fixed[i]) & (z[j] == low[i]) & (z[j] < z[i])
    drop = .49*(z[i[keep]]-z[j[keep]])
    np.minimum.at(caps[0], i[keep], drop)
    np.minimum.at(caps[1], j[keep], drop)
    blocked = ~fixed & (low >= z)
    caps[:, blocked] = 0.
    caps[:, j[blocked[i] & (z[j] == z[i])]] = 0.
    return caps


def _fit_steps(z, caps, ids, rows, weight, *, threshold=.005, iterations=36):
    def scatter(values):
        return np.bincount(ids.ravel(), weights=values.ravel(), minlength=len(z))

    diagonal = scatter(abs(rows)*(abs(rows).sum(1)*weight)[:, None])
    soft = np.maximum(threshold, abs((rows*z[ids]).sum(1)))
    delta = last = np.zeros_like(z)
    denom = (1.+.5+.001)*np.maximum(1.e-10, diagonal)
    for i in range(iterations):
        if i % 4 == 0:
            yield
        residual = (rows*(z+delta)[ids]).sum(1)
        loss = residual-np.clip(residual, -threshold, threshold)
        loss += .5*(residual-np.clip(residual, -soft, soft))
        step = (scatter(rows*(weight*loss)[:, None])+.001*diagonal*delta)/denom
        trial = np.clip(delta-step, -caps[0], caps[1])
        delta = trial+i/(i+3.)*(trial-last)
        last = trial
    return last


def _quality(before, after):
    if (not len(before) or not np.isfinite(after).all()
            or np.any((before <= .06) & (after > .06))
            or after.max() > before.max() or np.sum(after**2) > np.sum(before**2)):
        raise ValueError('Island smoothing transferred a crease or increased slope variation')
    return dict(before=float(before.max()), after=float(after.max()),
                severe_before=int((before > .06).sum()), severe_after=int((after > .06).sum()))


def _limit_changes(z, ids, coefficients, delta):
    """Reduce only contributions pushing a mild crease across its limit."""
    value = (coefficients*z[ids]).sum(1)
    mild = abs(value) <= .06
    value, ids, coefficients = value[mild], ids[mild], coefficients[mild]
    for _ in range(2):
        shifts = coefficients*delta[ids]
        proposed = value+shifts.sum(1)
        hit = abs(proposed) > .06
        if not hit.any():
            return delta
        positive = np.maximum(0., shifts[hit]*np.sign(proposed[hit])[:, None])
        factor = np.clip(1.-(abs(proposed[hit])-.0599)/positive.sum(1), 0., 1.)
        bound = np.ones(len(z))
        np.minimum.at(bound, ids[hit], np.where(positive > 0., factor[:, None], 1.))
        delta = delta*bound
    # A shared vertex may also have been offsetting a neighbor's motion.
    change = (coefficients*delta[ids]).sum(1)
    hit = abs(value+change) > .06
    if hit.any():
        bound = (.06-np.sign(change[hit])*value[hit])/abs(change[hit])
        delta *= .9999*bound.min()
    return delta


def _candidate_steps(mesh, field, fixed, mouth, limit, exaggeration, max_cells, *,
                     angular=False, spacing=.7, regular_rows=False):
    f = mesh.quads
    z = mesh.xyz[:, 2]-field.datum
    diagonal = _rows(mesh.xyz[:, :2], f)
    if diagonal is None:
        return None
    rows, scale = diagonal
    twist = abs((rows*z[f]).sum(1))
    if angular and twist.max() <= .06:
        return None
    yield
    idx, edge_rows = _joint_rows(mesh.xyz[:, :2], f)
    jump = abs((edge_rows*z[idx]).sum(1))
    free = np.zeros(len(z), bool)
    free[f[twist > .033]] = True
    free[idx[jump > .045]] = True
    free[f[free[f].any(1)]] = True
    free[fixed] = False
    free[f[mouth[f].any(1)]] = False
    if not free.any():
        return None
    caps = _bounds(z, field.ceiling-field.datum, f, fixed, free)
    if angular:
        np.minimum(caps, .002*spacing, out=caps)
    ids = np.vstack((f, idx))
    active = (caps.max(0) > 0.)[ids].any(1)
    if not 0 < active.sum() <= 16384:
        return None
    weight = np.r_[np.ones(len(f)), np.full(len(idx), .1)]
    coefficients = np.vstack((rows, edge_rows))[active]
    options = {}
    if regular_rows:
        # Leave smooth crossfall alone. Large faces also need a height-gap bound.
        threshold = np.full(len(ids), .05)
        threshold[:len(f)] = np.minimum(.05, .0035 * scale)
        options = dict(threshold=threshold[active], iterations=16)
    delta = yield from _fit_steps(z, caps, ids[active], coefficients, weight[active], **options)
    if angular:
        delta = _limit_changes(z, ids[active], coefficients, delta)
    if not np.any(delta):
        return None
    xyz = mesh.xyz.copy()
    xyz[:, 2] += delta
    candidate = mesh.with_positions(xyz)
    heights = xyz[:, 2]-field.datum
    report = dict(twist=_quality(twist, abs((rows*heights[f]).sum(1))),
                  shared_edge=_quality(jump, abs((edge_rows*heights[idx]).sum(1))),
                  changed_vertices=int(np.count_nonzero(delta)),
                  maximum_displacement=float(abs(delta).max()))
    guard = PublicationSlopeGuard()
    drainage = BoundaryDrainage(max_cells=max_cells)
    for scale in (None, exaggeration):
        yield
        if scale == 0.:
            continue
        sample = candidate if scale is None else guard.physical_buffer(candidate, field.datum, scale)
        if not sample.quad_slopes().max() <= limit+guard.tolerance:
            return None
        if drainage.fill(sample, fixed)[1]['maximum_fill'] > 1.e-6:
            return None
    if type(field) is QuadHeightField:
        query = field.with_heights(candidate)
    else:
        query = QuadHeightField(candidate, datum=field.datum, ceiling=field.ceiling,
                                metadata=field.metadata, max_cells=max_cells)
    return candidate, query, report


def refine_steps(mesh, field, fixed, group, refs, *, limit, exaggeration, max_cells,
                 angular=False, spacing=.7, regular_rows=False):
    """Decline any unsuccessful trial without changing the certified input."""
    if len(mesh.quads) <= min(8192, max_cells) and len(mesh.xyz) <= 16384:
        try:
            mouth = _mouth_mask(mesh, group, refs)
            result = yield from _candidate_steps(mesh, field, fixed, mouth, limit, exaggeration, max_cells,
                                                angular=angular, spacing=spacing, regular_rows=regular_rows)
            if result is not None:
                return result
        except ValueError:
            pass
    return mesh, field, None
