"""Original two-site unions with one complete shared Section."""
import numpy as np

from .intersections import BoundaryCurve
from .junction_bank_transitions import original_corner
from .model import End, Key
from .ordinary_mouth_clearance import _eligible


def pair_sites(context, group):
    from .ownership import footprint_key
    if (group.physical_layout is not None or len(group.members) != 2 or len(group.claims) != 1
            or len(group.footprints) != 2 or len(group.loops) != 1 or group.loops[0].hole):
        return None
    claim = group.claims[0]
    owners = (claim.first_owner, claim.last_owner)
    sources = {f.region.owner: f for f in group.footprints}
    if (set(group.members) != set(owners) or set(sources) != set(owners)
            or len(sources) != 2 or not claim.first_trim > claim.last_trim):
        return None
    sites = {n.key: n for n in context.network.intersections if n.key in sources}
    for end, owner in enumerate(owners):
        src = sources[owner]
        layout = src.layout
        node = sites.get(owner)
        key = End(claim.section_id, end)
        if (node is None or src.region.boundary_only
                or layout is not context.products.get(footprint_key(owner))
                or not _eligible(context, layout) or key not in node.ends
                or len(layout.approaches) != len(node.ends)
                or {End(a.source.id, a.end) for a in layout.approaches} != set(node.ends)):
            return None
        mouth = layout.mouths.get((claim.section_id, end))
        if mouth is None or mouth.station != (claim.first_trim, claim.last_trim)[end]:
            return None
    return sites


def local_curve(resolver, spans, labels, index, owner):
    sites = pair_sites(resolver.context, resolver.group)
    if not sites or owner not in sites:
        return None
    layout = resolver.sources[owner].layout
    if not 0 <= index < min(len(layout.corners), len(layout.boundaries)):
        return None
    curve = layout.boundaries[index]
    if (type(curve) is not BoundaryCurve or curve.corner is not layout.corners[index]
            or curve.corner.center is None or not original_corner(resolver, sites[owner], curve.corner)):
        return None
    indices = {i for i, lab in enumerate(labels) if spans[i].owner == owner
               and lab.kind == 'curb' and lab.index == index}
    start = next((i for i in indices if labels[i].first == 0.), None)
    if start is None:
        return None
    at = 0.
    for offset in range(len(indices)):
        i = (start+offset) % len(labels)
        if i not in indices or labels[i].first != at or not labels[i].last > at:
            return None
        at = labels[i].last
    return curve if at == 1. else None


def native_domain(resolver, owner, arm, side, contact):
    from .junction_bank_transitions import OriginalJunctionBankDomain
    if (arm.source.id == resolver.group.claims[0].section_id or len(arm.path.pieces) != 1
            or arm.source.scope_ends or arm.source.selection_ends):
        return None
    piece = arm.path.pieces[0]
    if piece.section.id != arm.source.id or piece.forward != (arm.end == 0):
        return None
    layout = resolver.sources[owner].layout
    site = next(n for n in resolver.context.network.intersections if n.key == owner)
    mouths = [s for a, s in zip(layout.approaches, layout.outward_stations) if a is arm]
    opposite = [(c, s) for c in layout.corners for a, q, s in
                zip((c.first, c.second), (-1, 1), c.stations) if a is arm and q == -side]
    if len(mouths) != 1 or len(opposite) != 1 or not original_corner(resolver, site, opposite[0][0]):
        return None
    cap = min(opposite[0][1], mouths[0], piece.path.length)
    if not contact < cap <= mouths[0] <= arm.length:
        return None
    return OriginalJunctionBankDomain(owner, arm, side, cap, mouths[0], owner, piece.path, piece.forward)


def lead_knots(curve, high, label, maximum):
    """Yield outward cuts on this chord using the original lead's parameter map."""
    _, stations, cumulative, _ = curve.leads[high]
    begin = curve.lengths[2] if high else 0.
    lo, hi = np.searchsorted(cumulative, np.array([label.first, label.last])*curve.length-begin)
    direction = 2*high-1
    for k in range(max(0, lo-1), min(len(stations), hi+1))[::direction]:
        cut = float((begin+cumulative[k])/curve.length)
        if label.first <= cut <= label.last and stations[k] <= maximum:
            fraction = (cut-label.first)/(label.last-label.first)
            used = fraction if high else 1.-fraction
            if used > 0.:
                yield used, cut, float(stations[k])


def candidate(group, spacing):
    if (group is None or group.physical_layout is not None or len(group.members) != 2
            or len(group.claims) != 1 or len(group.loops) != 1 or group.loops[0].hole):
        return False
    for source in group.footprints:
        for c in getattr(source.layout, 'corners', ()):
            if c.center is None or abs(c.sweep)*c.radius >= spacing:
                continue
            for i, arm in enumerate((c.first, c.second)):
                side = 2*i-1
                other = c.first if i else c.second
                if (c.stations[i] < 0. <= c.stations[1-i] and arm.profile.half
                        and arm.profile.value(side) == arm.profile.rise > other.profile.value(-side)):
                    from .compact_quad_charts import fan_eligible
                    return fan_eligible(group, spacing, reflex=False)
    return False


def approach_width_steps(context, group):
    from .source_strip_containment import certify_intervals_steps
    shared = group.claims[0].section_id
    intervals = {shared: [(0., context[Key('path', shared)].length)]}
    for source in group.footprints:
        layout = source.layout
        for arm, mouth in zip(layout.approaches, layout.outward_stations):
            yield
            if arm.source.id == shared:
                continue
            contacts = [s for c in layout.corners for a, s in
                        zip((c.first, c.second), c.stations) if a is arm]
            if len(contacts) != 2 or not max(0., *contacts) <= mouth <= arm.length:
                raise ValueError('Original approach needs both fixed contacts and its actual mouth')
            near = arm.path.trims(max(0., *contacts))
            for key, far in arm.path.trims(mouth).items():
                sid, end = key
                if sid == shared:
                    raise ValueError('Shared Section cannot also supply an exterior approach')
                total = context[Key('path', sid)].length
                lo, hi = sorted((near.get(key, total if end else 0.), far))
                if hi-lo > 1e-9:
                    intervals.setdefault(sid, []).append((lo, hi))
    return (yield from certify_intervals_steps(context, group, intervals))


def pair_fan_steps(parent, group, context, previous, *, repair_budget):
    from .compact_quad_charts import compact_fan_steps
    if not candidate(group, parent.spacing) or not pair_sites(context, group):
        raise ValueError('Pair fan requires two current original footprints')
    before = yield from approach_width_steps(context, group)
    chart = yield from compact_fan_steps(parent, group, context, previous,
                                         repair_budget=repair_budget, angular=True)
    after = yield from approach_width_steps(context, chart.partition.group)
    chart.metadata['pair_approach_width'] = dict(original=before, sampled=after)
    return chart
