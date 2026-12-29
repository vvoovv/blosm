"""Sample a nearly straight, level bank across a short generated circular contact."""
from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .compounds import RimSegment, RimSpan, SampledFootprint, rim_label
from .model import Key
from .regions import BoundaryLoop, Region, RegionUnion
from .source_circular_intervals import PreparedCircularInterval
from .source_curb_coordinates import CurbCoordinates
from .source_exterior_sampling import generated_contact_witnesses
from .source_rim_normalization import ResampledSourceCurb


def eligible(group):
    layout = group.physical_layout
    if (layout is None or group.claims or len(group.members) != 1 or len(group.loops) != 1
            or group.loops[0].hole or not getattr(layout, 'source_cycle_full_width_proof', None)
            or getattr(layout, 'source_rim_normalization', None)
            or getattr(layout, 'source_exterior_sampling', None)):
        return False
    xy = group.loops[0].xy
    if not 8 <= len(xy) <= 2048:
        return False
    lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    if np.count_nonzero(lengths <= .005) < 2 or lengths.max() <= 64.*lengths.min():
        return False
    # Decline outer-edge corners before attempting the alternative chart.
    for source in group.footprints:
        corners = getattr(source.layout, 'corners', ())
        if len(corners) != 1:
            continue
        for curve in getattr(source.layout, 'boundaries', ()):
            circle = getattr(curve, 'original_circle_interval', None)
            if isinstance(circle, PreparedCircularInterval) and circle.original_corner is corners[0]:
                if corners[0].first.profile.half == -1 and corners[0].second.profile.half == 1:
                    return True
    return False


def _window(group):
    """Find both exposed ends of one complete plateau corner, in boundary order."""
    rows = [row for row in generated_contact_witnesses(group)
            if row['generated_contact_phase'] == 'NEGATIVE_AUXILIARY_CONTACT'
            and row['facing_height_policy'] == 'ORIGINAL_EQUAL_PLATEAU']
    if len(rows) != 2 or {row['phase_knots']['curb_side'] for row in rows} != {-1, 1}:
        raise ValueError('Expected a unique pair of exposed generated plateau contacts')
    first, last = sorted(rows, key=lambda row: row['phase_knots']['curb_side'])
    loop, = group.loops
    n = len(loop.xy)
    start = first['boundary_segment']
    count = (last['boundary_segment'] - start) % n + 1
    if count < 4 or count > min(32, n-4) or count % 2:
        raise ValueError('Invalid circular contact span count')
    # Rotate only when the interval would wrap around the array boundary.
    offset = start-1 if start == 0 or start+count+1 >= n else 0
    xy = np.roll(loop.xy, -offset, axis=0)
    spans = loop.spans[offset:] + loop.spans[:offset]
    a = start-1-offset
    b = a+count+2
    if any(s.owner != spans[a+1].owner for s in spans[a+1:b-1]):
        raise ValueError('A source change interrupts the plateau contact')
    return xy, spans, a, b


def _carrier(group, context, points, spans):
    sources = {s.region.owner: s for s in group.footprints}
    labels = [rim_label(s, sources) for s in spans]
    if any(l.kind != 'curb' for l in labels):
        raise ValueError('A bank window cannot cross a mouth or an internal seam')
    curves = {(s.owner, l.index): sources[s.owner].layout.boundaries[l.index]
              for s, l in zip(spans, labels)}
    source = sources[spans[1].owner].layout
    curve = source.boundaries[labels[1].index]
    circle = getattr(curve, 'original_circle_interval', None)
    if (not isinstance(circle, PreparedCircularInterval) or len(source.corners) != 1
            or any(l.index != labels[1].index for l in labels[1:-1])
            or len(curve.points) != len(points)-2
            or not np.allclose(points[1:-1], curve.points, atol=1.e-9, rtol=0.)):
        raise ValueError('Bank sampling requires a complete original circular interval')
    corner, = source.corners
    circle.validate(curve, corner)
    if {lead.bank_side for lead in circle.auxiliary_leads} != {-1, 1}:
        raise ValueError('Missing original circle lead declarations')
    errors = [circle.maximum_chord_error]
    for i, approach, side in ((0, corner.first, -1), (-1, corner.second, 1)):
        bank = curves[spans[i].owner, labels[i].index]
        coord = getattr(bank, 'source_coordinates', None)
        if (not isinstance(coord, CurbCoordinates) or coord.approach is not approach
                or coord.maximum_chord_error is None or not np.all(coord.sides == side)):
            raise ValueError('Level bank needs its original adjacent profile sides')
        coord.validate(bank.points, context)
        # Each bank contribution must be the whole last/first segment next
        # to its root. Never collapse an authored control or a Route seam.
        edge = len(bank.points)-2 if i == 0 else 0
        pair = points[:2] if i == 0 else points[-2:]
        pieces = coord.edge_sources(edge)
        if (len(pieces) != 1 or not np.allclose(bank.points[edge:edge+2], pair,
                                                atol=1.e-9, rtol=0.)):
            raise ValueError('Bank chord crosses a route seam or clipped segment')
        piece, = pieces
        lo, hi = sorted((piece.first_station, piece.last_station))
        knots = piece.path.station(piece.path.knots)
        if np.any((knots > lo+1.e-10) & (knots < hi-1.e-10)):
            raise ValueError('Bank chord contains an authored control')
        errors.append(coord.maximum_chord_error)
    tolerance = context.network.settings.curve_tolerance
    allowance = min(1.e-6, .1*tolerance, tolerance-max(errors))
    if allowance <= 0.:
        raise ValueError('No remaining bank approximation allowance')
    mapped = ResampledSourceCurb(points, spans,
        [(owner, index, cv) for (owner, index), cv in curves.items()], allowance)
    if len(mapped.points) != 3:
        raise ValueError('The bank cannot be represented by two chords')
    mid = int(np.flatnonzero(np.all(points == mapped.points[1], axis=1))[0])
    if mid-1 not in circle.vertex_indices:
        raise ValueError('The remaining turn must be on the original arc')
    for run in (points[:mid+1], points[mid:]):
        if np.any(np.diff(run, axis=0) @ (run[-1]-run[0]) <= 0.):
            raise ValueError('Bank projection would reverse the original source order')
    return mapped, max(errors)


def resample_steps(group, context):
    if not eligible(group):
        raise ValueError('Expected one certified exterior with a short generated bank')
    xy, spans, a, b = _window(group)
    curve, error = _carrier(group, context, xy[a:b+1], spans[a:b])
    owner = Key('bank_contact_carrier', group.members[0].id)
    if any(p.region.owner == owner for p in group.footprints):
        raise ValueError('Duplicate bank carrier')
    t = curve.stations/curve.length
    segments = tuple(RimSegment('curb', 0, u, v) for u, v in zip(t, t[1:]))
    points = np.concatenate((xy[:a], curve.points[:-1], xy[b:]))
    region = Region(owner, points)
    loops = yield from RegionUnion().build_steps((region,))
    if len(loops) != 1 or len(loops[0].xy) != len(points) or loops[0].hole:
        raise ValueError('Bank sampling changed the topology of the exterior')
    labels = spans[:a] + tuple(RimSpan(owner, l) for l in segments) + spans[b:]
    lookup = SimpleNamespace(approaches=(), boundaries=(curve,), rows=len(segments), corners=())
    carrier = SampledFootprint(replace(region, boundary_only=True), segments, lookup)
    trial = replace(group, physical_layout=copy(group.physical_layout),
                    loops=(BoundaryLoop(region.xy, labels),), footprints=group.footprints+(carrier,))
    return trial, dict(curve.report(), original_chord_bound=error,
                       composed_error_bound=error+curve.maximum_projection_error)


def level_bank_steps(parent, group, context, previous, *, repair_budget=None):
    from .compound_chart_recovery import recover_longitudinal_steps
    from .cycle_dimensional_retry import certify_layout_steps
    trial, report = yield from resample_steps(group, context)
    yield from certify_layout_steps(context, trial, set())
    chart = yield from recover_longitudinal_steps(parent, trial, context, previous,
                                                  repair_budget=repair_budget)
    chart.metadata['level_bank_sampling'] = report
    return chart
