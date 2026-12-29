"""Recover an intact circular rise when an arc sample looks like an anchor."""
import math
import numpy as np

from .auxiliary_corner import _original_curve
from .compounds import rim_label
from .paths import right
from .source_curb_conditions import _SourceRule
from .source_offset_rules import SourceCurvePieces, SourceOffsetRule


def _flank(rule, label, side):
    if type(rule) is SourceOffsetRule:
        return rule, None
    if type(rule) is not SourceCurvePieces or (rule.first, rule.last) != (label.first, label.last):
        return None, None
    # Look from the lead toward its contact. A native lead may have
    # multiple station intervals inside the same sampled chord.
    records = rule.records if side == 0 else rule.records[::-1]
    if len(records) < 2:
        return None, None
    native = records[0][2]
    _, _, arc, lo, hi = records[-1]
    if (type(native) is not SourceOffsetRule or type(arc) is not _SourceRule
            or (lo, hi) != (0., 1.) or any(row[2] is not native for row in records[:-1])):
        return None, None
    return native, arc


def intact_steps(resolver, spans, points, raw, ids, alignments):
    """Check true contact jets and bound the whole rise in both metrics."""
    limit = resolver.maximum_slope
    if limit is None or not math.isfinite(limit) or limit <= 0. or len(ids)+2 > len(spans):
        return False
    labels = [rim_label(span, resolver.sources) for span in spans]
    index = labels[ids[0]].index
    curve = _original_curve(resolver, spans, labels, index)
    if curve is None or min(curve.corner.stations) < 0.:
        return False
    phase = tuple(curve.lengths[1:3]/curve.length)
    left, right_id = (ids[0]-1) % len(raw), (ids[-1]+1) % len(raw)
    pieces = []
    ends = []
    for side, i, arm in ((0, left, curve.corner.first), (1, right_id, curve.corner.second)):
        label = labels[i]
        if label.kind != 'curb' or label.index != index:
            return False
        native, arc = _flank(raw[i], label, side)
        if (native is None or not native.native or native.curve.approach is not arm
                or native.q != 2*side-1 or (arc is None and alignments[side] < -1e-6)):
            return False
        if arc is not None:
            expected = (phase[0], label.last) if side == 0 else (label.first, phase[1])
            if (arc.first, arc.last) != expected:
                return False
        elif (label.last if side == 0 else label.first) != phase[side]:
            return False
        at = float(1-side)
        if abs(native._stations(at)-curve.corner.stations[side]) > 1e-8:
            return False
        ends.append(native.sample(at))
        pieces.append(arc)

    sequence = [(i, raw[i]) for i in ids]
    if pieces[0] is not None:
        sequence.insert(0, (left, pieces[0]))
    if pieces[1] is not None:
        sequence.append((right_id, pieces[1]))
    (za, ga), (zb, gb) = ends
    params = np.array([za, zb, np.linalg.norm(ga), np.linalg.norm(gb)])
    at, metric = phase[0], curve.length
    for j, (i, arc) in enumerate(sequence):
        if j % 32 == 0:
            yield
        lab = labels[i]
        if (lab.kind != 'curb' or lab.index != index or type(arc) is not _SourceRule
                or not arc.corner_fragment or arc.source_anchor or arc.phase != phase
                or arc.first != at or arc.length != curve.length
                or not lab.first <= arc.first < arc.last <= lab.last
                or not np.allclose(params, (arc.z0, arc.z1, arc.k0, arc.k1), rtol=0., atol=1e-9)):
            return False
        at = arc.last
        chord = points[(i+1) % len(points)]-points[i]
        length = np.linalg.norm(chord)
        if not math.isfinite(length) or length <= 1e-10:
            return False
        metric = min(metric, length/(lab.last-lab.first))
        if j == 0 or j == len(sequence)-1:
            gradient = ga if j == 0 else gb
            if min(gradient @ -right(arc.tangent), gradient @ -right(chord/length)) < -1e-6:
                return False
    # Quintic smoothstep has peak derivative 1.875. Account for physical
    # chord compression as well as the analytical arc parameterization.
    effective = metric*(phase[1]-phase[0])
    return (at == phase[1] and effective > 0. and
            math.hypot(1.875*abs(za-zb)/effective, max(params[2:])) <= limit)
