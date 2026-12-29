"""Expose a common crest across two circular corners clipped by a union."""
import numpy as np

from .compounds import rim_label
from .intersections import BoundaryCurve
from .model import Key
from .source_identity import matches_current_section
from .source_offset_rules import SourceCurvePieces, SourceOffsetRule


def _contact(resolver, span, rule, incoming):
    from .ownership import footprint_key
    from .source_curb_conditions import _SourceRule

    label = rim_label(span, resolver.sources)
    source = resolver.sources[span.owner]
    ctx = resolver.context
    if (type(rule) is not SourceCurvePieces or label.kind != 'curb'
            or span.owner not in resolver.group.members
            or source.layout is not ctx.products.get(footprint_key(span.owner))
            or (rule.first, rule.last) != (label.first, label.last)):
        return None
    curve = source.layout.boundaries[label.index]
    if type(curve) is not BoundaryCurve or curve.corner.center is None:
        return None
    corner = curve.corner
    if not any(c is corner for c in source.layout.corners):
        return None
    arm, hidden = ((corner.first, corner.second) if incoming else (corner.second, corner.first))
    # Read from the native lead towards the arc. A lead can contain
    # several original station intervals, all from the same offset rule.
    records = rule.records if incoming else rule.records[::-1]
    native = records[0][2]
    _, _, arc, low, high = records[-1]
    if (type(arc) is not _SourceRule or not arc.corner_fragment or arc.source_anchor
            or (low, high) != (0., 1.) or type(native) is not SourceOffsetRule
            or not native.native or native.curve.approach is not arm
            or any(row[2] is not native for row in records[:-1])):
        return None
    side = -1. if incoming else 1.
    if (not arm.profile.half or arm.profile.rise <= 0. or native.q != side
            or arm.profile.value(side) != arm.profile.rise or arm.profile.derivative(side) != 0.
            or not matches_current_section(ctx, arm.source)
            or not matches_current_section(ctx, hidden.source)
            or arm.profile != ctx[Key('profile', arm.source.id)].oriented(arm.end)):
        return None
    height, gradient = native.sample(1. if incoming else 0.)
    height = float(height)
    if np.any(gradient != 0.) or height != arm.profile.datum + arm.profile.rise:
        return None
    if incoming:
        if arc.first != arc.phase[0] or arc.z0 != height or arc.k0 != 0.:
            return None
    elif arc.last != arc.phase[1] or arc.z1 != height or arc.k1 != 0.:
        return None
    # Only the arc is generated. Preserve the lead object and its full
    # station ledger, including any breaks inside this very chord.
    level = _SourceRule(curve, arc.first, arc.last, height, height, 0., 0.,
                        arc.phase, corner_fragment=True)
    pieces = (((rule.first, arc.first, native), (arc.first, rule.last, level)) if incoming else
              ((rule.first, arc.last, level), (arc.last, rule.last, native)))
    replacement = SourceCurvePieces(rule.first, rule.last, pieces)
    if replacement.polynomial_breaks() != rule.polynomial_breaks():
        return None
    return (span.owner, label.index), hidden, height, replacement


def crest_contacts(resolver, spans, rules, ids):
    """Return local replacements only for one contiguous switch across a shared claim."""
    from .source_curb_conditions import _SourceRule

    left, right = (ids[0]-1) % len(spans), (ids[-1]+1) % len(spans)
    group = resolver.group
    if left == right or group.physical_layout is not None or not group.claims:
        return None
    first = _contact(resolver, spans[left], rules[left], True)
    last = _contact(resolver, spans[right], rules[right], False)
    if first is None or last is None:
        return None
    a, start, za, before = first
    b, end, zb, after = last
    if (a[0] == b[0] or start.source.id != end.source.id or start.end == end.end or za != zb
            or not any(c.section_id == start.source.id and
                       (c.first_owner, c.last_owner)[start.end] == a[0] and
                       (c.first_owner, c.last_owner)[end.end] == b[0] for c in group.claims)):
        return None
    current, previous = a, before.last
    for i in ids:
        label = rim_label(spans[i], resolver.sources)
        rule = rules[i]
        if (label.kind != 'curb' or type(rule) is not _SourceRule or not rule.corner_fragment
                or rule.source_anchor or not rule.phase[0] <= label.first < label.last <= rule.phase[1]):
            return None
        token = spans[i].owner, label.index
        if current == a and token == b:
            current, previous = b, None
        if token != current or (previous is not None and abs(label.first-previous) > 1e-10):
            return None
        previous = label.last
    if current != b or abs(previous-after.first) > 1e-10:
        return None
    return before, after
