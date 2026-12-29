"""Height-only reconciliation inside an ordinary corner's auxiliary lead."""
import math

import numpy as np

from .conditions import CurbEdge
from .intersections import BoundaryCurve
from .junction_bank_transitions import gradient_maximum, original_corner
from .model import End
from .ordinary_mouth_clearance import ORDINARY_MOUTH_POLICY, _eligible
from .paths import right
from .source_curb_conditions import _SourceRule
from .source_offset_rules import SourceCurvePieces, SourceOffsetRule


def _original_curve(resolver, spans, labels, index):
    group = resolver.group
    owner = spans[0].owner
    if (owner.kind != 'intersection' or group.members != (owner,) or group.claims
            or len(group.footprints) != 1 or len(group.loops) != 1 or group.loops[0].hole
            or group.physical_layout is None or any(s.owner != owner for s in spans)):
        return None
    layout = resolver.sources[owner].layout
    record = getattr(layout, 'ordinary_complete_mouth_clearance', None)
    if (not record or record.get('policy') != ORDINARY_MOUTH_POLICY
            or record.get('original_site') != owner.text()
            or not record.get('original_corners_contacts_radii_preserved')
            or not record.get('complete_source_width') or not _eligible(resolver.context, layout)):
        return None
    site = next((j for j in resolver.context.network.intersections if j.key == owner), None)
    if (site is None or len(layout.approaches) != len(site.ends)
            or {End(a.source.id, a.end) for a in layout.approaches} != set(site.ends)
            or not 0 <= index < min(len(layout.corners), len(group.physical_layout.boundaries))):
        return None
    curve = layout.boundaries[index]
    if (type(curve) is not BoundaryCurve or curve is not group.physical_layout.boundaries[index]
            or curve.corner is not layout.corners[index] or curve.corner.center is None
            or not original_corner(resolver, site, curve.corner)):
        return None
    # Require one complete directed run, including when it wraps past index zero.
    indices = [i for i, lab in enumerate(labels) if lab.kind == 'curb' and lab.index == index]
    start = next((i for i in indices if labels[i].first == 0.), None)
    if start is None:
        return None
    at = 0.
    for offset in range(len(indices)):
        lab = labels[(start+offset) % len(labels)]
        if lab.kind != 'curb' or lab.index != index or lab.first != at or not lab.first < lab.last:
            return None
        at = lab.last
    return curve if at == 1. else None


def auxiliary_steps(resolver, spans, labels, raw, points, ids, baseline, *, reports=None):
    """Reconcile a short generated arc within a proven junction lead."""
    index = labels[ids[0]].index
    curve = _original_curve(resolver, spans, labels, index)
    pair = curve is None
    if pair:
        from .original_pair import local_curve, native_domain, lead_knots
        owner = spans[ids[0]].owner
        curve = local_curve(resolver, spans, labels, index, owner)
        if curve is None or any(spans[i].owner != owner for i in
                                [ids[0]-1, *ids, (ids[-1]+1) % len(raw)]):
            return None
    if curve is None or any(
            labels[i].kind != 'curb' or labels[i].index != index or type(raw[i]) is not _SourceRule
            or raw[i].source_anchor or type(baseline[i]) is not CurbEdge for i in ids):
        return None
    count = len(raw)
    ends = (raw[ids[0]-1], raw[(ids[-1]+1) % count])
    arms = (curve.corner.first, curve.corner.second)
    for side, rule in enumerate(ends):
        if (type(rule) is not SourceOffsetRule or not rule.native
                or rule.curve.approach is not arms[side] or rule.q != 2*side-1):
            return None
    anchors = [ends[0].sample(1.), ends[1].sample(0.)]
    high = int(anchors[1][0] > anchors[0][0])
    direction = 2*high-1
    arm = arms[high]
    contact = curve.corner.stations[high]
    if (not 0. <= curve.corner.stations[1-high] or not arm.profile.half
            or not arm.profile.value(direction) == arm.profile.rise > 0.
            or arm.profile.derivative(direction) != 0.):
        return None

    # A sampled chord can cross the tangent. Keep the native part and
    # its original station breaks, even when it is only millimetres long.
    low = ids[0] if high else ids[-1]
    near = labels[low]
    phase = raw[low].phase[1-high]
    keep = ((phase-near.first) if high else (near.last-phase))/(near.last-near.first)
    if not 0. <= keep < 1.:
        return None
    native = None
    if keep:
        u, v = (near.first, phase) if high else (phase, near.last)
        native = resolver.derived_rule(curve, u, v)
        if (type(native) is not SourceOffsetRule or not native.native
                or native.curve.approach is not arms[1-high] or native.q != -direction
                or min(native._stations(np.array([0., 1.]))) < 0.):
            return None
        anchor = native.sample(float(high))
        if abs(float(anchor[0])-float(anchors[1-high][0])) > 1e-10:
            return None
        anchors[1-high] = anchor
    (za, ga), (zb, gb) = anchors
    ka, kb = float(np.linalg.norm(ga)), float(np.linalg.norm(gb))
    k = max(ka, kb)
    limit = resolver.maximum_slope
    if not k < limit:
        return None
    required = 1.875*abs(float(za)-float(zb))/math.sqrt(limit**2-k**2)
    def vector(i):
        return points[(i+1) % count]-points[i]

    length = sum(np.linalg.norm(vector(i)) for i in ids) - keep*np.linalg.norm(vector(low))
    domain = None
    preferred = required
    if pair:
        # Bound the nominal 1-D interpolation error of quintic smoothstep.
        preferred = max(required, resolver.context.network.settings.spacing *
                        math.sqrt(10.*abs(float(za)-float(zb))/(math.sqrt(3.)*8.*.010)))
    if contact >= 0.:
        if not pair or reports is None:
            return None
        domain = native_domain(resolver, owner, arm, direction, contact)
        if domain is None:
            return None
    extra, choice = [], None
    previous = ids[-1] if high else ids[0]
    for step in range(count):
        if step % 32 == 0:
            yield
        i = (previous+direction) % count
        lab, rule = labels[i], raw[i]
        if (lab.kind != 'curb' or lab.index != index or type(rule) is not SourceOffsetRule
                or not rule.native or rule.curve.approach is not arm or rule.q != direction):
            break
        if pair and spans[i].owner != owner:
            break
        first, last = rule._stations(np.array([0., 1.]))[::direction]
        if not contact <= first < last or (domain is None and last > 0.):
            break
        if domain is not None:
            z, gradient = rule.sample(np.array([0., 1.]))
            if np.any(z != arm.profile.datum+arm.profile.rise) or np.any(gradient != 0.):
                break
            cuts = lead_knots(curve, high, lab, domain.maximum_station)
        else:
            cuts = ((1., None, last),)
        extra.append(i)
        chord = np.linalg.norm(vector(i))
        for number, (fraction, cut, station) in enumerate(cuts):
            if number and number % 32 == 0:
                yield
            total = length+chord*fraction
            if total >= required and (choice is None or total >= preferred):
                choice = len(extra), fraction, cut, station, total
                if total >= preferred:
                    break
        if choice and choice[-1] >= preferred:
            break
        if domain is not None and last >= domain.maximum_station:
            break
        length += chord
        previous = i
    if choice is None:
        return None
    size, fraction, cut, station, _ = choice
    extra = extra[:size]
    active = ids+extra if high else extra[::-1]+ids
    vectors = np.array([vector(i) for i in active])
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or lengths.min() <= 1e-10:
        return None
    units = vectors/lengths[:, None]
    if min(ga @ -right(units[0]), gb @ -right(units[-1])) < -1e-6:
        return None
    lengths[0 if high else -1] *= 1.-keep
    lengths[-1 if high else 0] *= fraction
    stations = np.r_[0., np.cumsum(lengths)]
    if not stations[-1] >= required:
        return None
    replacements = {}
    for j, i in enumerate(active):
        if j % 32 == 0:
            yield
        edge = CurbEdge(float(za), float(zb), ka, kb, float(stations[-1]),
                        float(stations[j]), float(stations[j+1]), tuple(units[j]))
        if not gradient_maximum(edge) <= limit:
            return None
        if i == low and native is not None:
            pieces = ([(near.first, phase, native), (phase, near.last, edge)] if high else
                      [(near.first, phase, edge), (phase, near.last, native)])
            edge = SourceCurvePieces(near.first, near.last, pieces)
        if i == extra[-1] and fraction < 1.:
            lab = labels[i]
            u, v = (cut, lab.last) if high else (lab.first, cut)
            tail = resolver.derived_rule(curve, u, v)
            if (type(tail) is not SourceOffsetRule or not tail.native
                    or tail.curve.approach is not arm or tail.q != direction):
                return None
            pieces = ([(lab.first, cut, edge), (cut, lab.last, tail)] if high else
                      [(lab.first, cut, tail), (cut, lab.last, edge)])
            edge = SourceCurvePieces(lab.first, lab.last, pieces)
        replacements[i] = edge
    if domain is not None:
        reports.append(dict(policy='ORIGINAL_PAIR_INNER_BANK', junction=owner.text(),
            section=arm.source.id, source_end=arm.end, side=direction,
            native_interval=domain.native_interval(contact, station),
            outward_interval=(contact, station), opposite_contact=domain.maximum_station,
            opposite_owner=owner.text(), unchanged_mouth=domain.mouth_station,
            required_length=required, total_transition_length=float(stations[-1]),
            continuous_gradient_bound=math.hypot(1.875*abs(float(za)-float(zb))/stations[-1], k),
            physical_limit=limit, existing_native_knots=True, geometry_profiles_radii_unchanged=True))
    return replacements
