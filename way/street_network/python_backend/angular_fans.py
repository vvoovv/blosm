"""Bounded chord search for direct quad fans on single physical exteriors."""
import math
import numpy as np

from .decomposition import VisibilitySplitter
from .mesh import cross
from .partition import BoundaryRef, JunctionCut
from .regions import signed_area


def eligible(group, spacing):
    from .compact_quad_charts import fan_eligible
    layout = group.physical_layout
    if (layout is None or len(group.loops) != 1 or group.loops[0].hole
            or getattr(layout, 'source_cycle_full_width_proof', None) is not None
            or any(getattr(layout, key, None) for key in (
                'extended_source_pool', 'native_original_circle_fillets',
                'one_sided_source_preparation', 'ordinary_source_pool_closures',
                'finite_scope_source_proof', 'finite_scope_ports', 'finite_free_pads'))
            or not fan_eligible(group, spacing, reflex=False,
                                dense_pair=len(group.members) == 2 and len(group.claims) == 1)):
        return False
    if not group.claims:
        return len(group.members) == 1 and bool(getattr(layout, 'ordinary_complete_mouth_clearance', None))
    fragments = getattr(layout, 'internal_profile_fragments', None)
    return (len(group.members) > 1 and bool(getattr(layout, 'source_region_union', False))
            and isinstance(fragments, dict) and bool(fragments.get('complete_source_width')))


def _scores_steps(xy, anchors, centers):
    """Maximize each directed chain's worst edge sine, including the closing chord."""
    edges = np.roll(xy, -1, 0) - xy
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() <= 1.e-10:
        raise ValueError('Collapsed angular split boundary')
    n = len(anchors)
    starts = np.arange(n)
    scores = np.full((n, n), -np.inf)
    full = -np.inf
    for start in range(0, len(centers), 64):
        yield
        rays = xy[:, None] - centers[start:start+64]
        radius = np.linalg.norm(rays, axis=2)
        farther = np.maximum(radius, np.roll(radius, -1, 0))
        sine = cross(rays, edges[:, None]) / lengths[:, None] / farther
        full = max(full, sine.min(0).max())
        spans = np.minimum.reduceat(sine, anchors, axis=0)
        worst = np.ones_like(spans)
        r, z = radius[anchors], rays[anchors]
        for k in range(1, n):
            if k % 16 == 0:
                yield
            ends = (starts+k) % n
            worst = np.minimum(worst, spans[(ends-1) % n])
            chord = xy[anchors] - xy[anchors[ends]]
            length = np.linalg.norm(chord, axis=1)
            if length.min() <= 1.e-10:
                raise ValueError('Coincident angular split endpoints')
            margin = cross(z[ends], chord[:, None]) / (length[:, None]*np.maximum(r, r[ends]))
            scores[starts, ends] = np.maximum(scores[starts, ends], np.minimum(margin, worst).max(1))
    return full, scores


def _split_steps(xy, cells):
    edge = np.roll(xy, -1, 0) - xy
    length = np.linalg.norm(edge, axis=1)
    stations = np.r_[0., np.cumsum(length)]
    origin = (xy+.5*edge).T @ length / stations[-1]
    x = xy-origin
    # Integrate the second moment along edges to avoid dense corner bias.
    mid = x+.5*edge
    cov = mid.T @ (length[:, None]*mid) + edge.T @ (length[:, None]*edge)/12.
    values, axes = np.linalg.eigh(cov)
    if values[1]-values[0] <= 1.e-9*values[1]:
        axis = edge[length.argmax()]/length.max()
        axes = np.column_stack((axis, (-axis[1], axis[0])))
    box = x @ axes
    u = (np.arange(17)+.5)/17
    grid = np.stack(np.meshgrid(u, u), axis=2).reshape(-1, 2)
    centers = np.vstack((origin, (box.min(0)+grid*np.ptp(box, axis=0)) @ axes.T+origin))
    prev = np.roll(edge, 1, 0)
    turns = np.arctan2(cross(prev, edge), (prev*edge).sum(1))
    corners = np.argsort(-abs(turns), kind='stable')[:16]
    anchors = np.unique(np.r_[0, corners, np.searchsorted(stations, np.arange(48)/48*stations[-1]) % len(xy)])
    full, scores = yield from _scores_steps(xy, anchors, centers)
    if full >= .14 or (full > 0 and cells < 150):
        return None
    a, b = np.triu_indices(len(anchors), 1)
    i, j = anchors[a], anchors[b]
    weak = np.minimum(scores[a, b], scores[b, a])
    strong = np.maximum(scores[a, b], scores[b, a])
    area = np.r_[0., cross(x, np.roll(x, -1, 0)).cumsum()]
    fraction = (area[j]-area[i]+cross(x[j], x[i]))/area[-1]
    balance = np.minimum(fraction, 1.-fraction)
    viable = (weak > .002) & (balance > .02) & (np.minimum(j-i, len(xy)-(j-i)) >= 6)
    d = np.linalg.norm(xy[j]-xy[i], axis=1)/math.sqrt(.5*area[-1])
    rank = weak + .12*np.minimum(strong, .25) + .21*balance - .035*d
    # Long chords tend to leave two narrow strips with costly radial rows.
    rank -= .07*np.maximum(d-.7, 0.)
    splitter = VisibilitySplitter()
    for k in np.argsort(-np.round(np.where(viable, rank, -np.inf), 7), kind='stable')[:12]:
        if not viable[k]:
            break
        first, last = int(i[k]), int(j[k])
        if splitter.cut_angle(xy, first, last) >= .20 and splitter.visible(xy, first, last):
            if weak[k] <= 1.25*full:
                return None
            return first, last, weak[k]
    return None


def cuts_steps(group, spacing):
    xy = group.loops[0].xy
    if not 4 <= len(xy) <= 2048:
        raise ValueError('Angular layout exceeds its rim budget')
    stack = [(np.arange(len(xy)), 0)]
    chords = []
    owner = group.members[0]
    while stack:
        ids, depth = stack.pop()
        block = xy[ids]
        cells = signed_area(block)/spacing**2
        if cells < 48 or depth >= 3:
            continue
        result = yield from _split_steps(block, cells)
        if result is None:
            continue  # The partitioner still requires a strict visibility kernel.
        i, j, margin = result
        chords.append(JunctionCut(None, owner, owner, BoundaryRef(0, int(ids[i]), 0.),
                                  BoundaryRef(0, int(ids[j]), 0.)))
        if margin < .14:
            stack.extend(((ids[i:j+1], depth+1), (np.r_[ids[j:], ids[:i+1]], depth+1)))
    return tuple(chords)


def angular_fan_steps(parent, group, context, previous, *, repair_budget):
    from .compact_quad_charts import compact_fan_steps
    if not eligible(group, parent.spacing):
        raise ValueError('Angular fans need complete source width evidence')
    if group.loops[0].area >= 256.*parent.spacing**2:
        return (yield from compact_fan_steps(parent, group, context, previous,
                                             repair_budget=repair_budget, angular=True))
    from .cycle_dimensional_retry import certify_layout_steps
    consumed = {claim.section_id for claim in group.claims}
    original = yield from certify_layout_steps(context, group, consumed)
    chart = yield from compact_fan_steps(parent, group, context, previous,
                                         repair_budget=repair_budget, angular=True)
    sampled = yield from certify_layout_steps(context, chart.partition.group, consumed)
    chart.metadata['dense_pair_width'] = dict(original=original, sampled=sampled)
    return chart
