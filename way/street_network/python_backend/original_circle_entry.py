"""Recover an original circle entry lost to a numerically coincident bank."""
from copy import copy
from dataclasses import replace

import numpy as np

from .canonical_source_curb_runs import canonicalize
from .compounds import rim_label
from .model import End, Key
from .original_bank_handoffs import _ContactSampler, OriginalBankHandoffUnavailable
from .regions import BoundaryLoop, Region, RegionUnion, SourceSpan
from .sampling import AnalyticalContactError
from .source_bank_reconciliation import SourceBankDiscovery, NativeBankWitness, CircularCornerWitness
from .source_curb_coordinates import CurbCoordinates


def _require(condition, message):
    if not condition:
        raise OriginalBankHandoffUnavailable(message)


def _entry(context, group, first, last, labels):
    finder = SourceBankDiscovery(context, group)
    sources = finder.sources
    arc = finder.describe(last, False)
    _require(isinstance(arc, CircularCornerWitness) and last.owner.kind == 'cycle_corner'
             and labels[1].first == 0., 'Failed handoff does not enter an original circle')
    source = sources[last.owner]
    corner = arc.corner
    curve = source.layout.boundaries[labels[1].index]
    declared = getattr(curve, 'original_circle_interval', None)
    _require(declared is not None, 'Original circle has no declared interval')
    declared.validate(curve, corner)
    _require(declared.prepared_bounds == (0., 1.) and not declared.auxiliary_leads
             and declared.circle_parameters[0] == 0. and declared.circle_parameters[-1] == 1.,
             'Original entry requires an entire source circle')
    site = finder.sites[arc.site]
    ends = tuple(End(arm.source.id, arm.end) for arm in (corner.first, corner.second))
    radius, mode = site.corner_radius(ends[0])
    _require(ends[0] != ends[1] and set(ends) <= set(site.ends)
             and source.layout.original_junction == arc.site and corner.radius_mode == mode
             and corner.requested_radius == radius and (mode != 'STRICT' or corner.radius == radius),
             'Original circle incidence or radius does not match its source')
    for arm in (corner.first, corner.second):
        _require(arm.profile == context[Key('profile', arm.source.id)].oriented(arm.end),
                 'Original circle changed the oriented incoming profile')
    matches = [(li, index) for li, loop in enumerate(group.loops) for index, span in enumerate(loop.spans)
               if span.owner == last.owner and loop.spans[index-1].owner == first.owner
               and rim_label(span, sources) == labels[1] and rim_label(loop.spans[index-1], sources) == labels[0]]
    _require(len(matches) == 1, 'Failed original circle entry must occur exactly once on the union')
    li, start = matches[0]
    loop = group.loops[li]
    count = len(loop.spans)
    before_index, wrong_index = (start-2) % count, (start-1) % count
    stop = start
    for _ in range(count):
        span = loop.spans[stop]
        if span.owner != last.owner or rim_label(span, sources).index != labels[1].index:
            break
        stop = (stop+1) % count
    end = (stop-1) % count
    _require(len({before_index, wrong_index, start, stop}) == 4,
             'Original circle requires a finite loop with two distinct adjacent banks')
    before, wrong, after, tail = (loop.spans[i] for i in (before_index, wrong_index, stop, end))
    _require(all(type(span) is SourceSpan for span in (before, wrong, after, tail)),
             'Original circle entry lost its polygon-edge ancestry')
    banks = (finder.describe(before, True), finder.describe(wrong, True), finder.describe(after, False))
    expected = (arc.first, arc.last, arc.last)
    _require(all(isinstance(bank, NativeBankWitness) and finder.same_bank(bank, target)
                 for bank, target in zip(banks, expected)),
             'Incidental interval is not the opposite native bank of the same fillet')
    source_curves = []
    for span in (before, wrong, after):
        label = rim_label(span, sources)
        boundary = sources[span.owner].layout.boundaries[label.index]
        ledger = getattr(boundary, 'source_coordinates', None)
        _require(type(ledger) is CurbCoordinates, 'Adjacent bank lacks original station provenance')
        ledger.validate(boundary.points, context)
        source_curves.append(boundary)
    entry, exit_point = curve(0.), curve(1.)
    polygon = sources[before.owner].region.xy
    a, b = polygon[before.segment], polygon[(before.segment+1) % len(polygon)]
    _require(np.array_equal(entry, b) and np.array_equal(loop.xy[start], entry),
             'Circle entry is not the exact endpoint of its original incoming bank')
    _require(np.linalg.norm(exit_point-sources[after.owner].region.xy[after.segment]) <= 1e-9
             and abs(after.first) <= 1e-10, 'Circle exit does not meet its original outgoing bank')
    for bank, xy in ((arc.first, entry), (arc.last, exit_point)):
        section = bank.path.section
        offset = section.offset + .5*section.width*bank.side
        _require(np.linalg.norm(bank.path.point(bank.station, offset)-xy) <= 1e-9,
                 'Declared tangent point does not lie on the actual original bank')
    union = RegionUnion()
    _require(abs(1.-rim_label(tail, sources).last)*curve.length <= union.epsilon
             and np.linalg.norm(loop.xy[stop]-exit_point) <= union.epsilon,
             'Original circle exit exceeds the existing welding band')
    incidental = source_curves[1]
    label = rim_label(wrong, sources)
    knots = incidental.stations/incidental.length
    lo, hi = sorted((label.first, label.last))
    points = incidental(np.r_[lo, knots[(knots > lo) & (knots < hi)], hi])
    reference = np.vstack((loop.xy[[wrong_index, start]], points))
    vector = b-a
    norm2 = vector@vector
    _require(norm2 > 0., 'Original incoming edge is collapsed')
    t = (reference-a)@vector/norm2
    error = float(np.linalg.norm(reference-a-t[:, None]*vector, axis=1).max())
    _require(np.min(t) >= before.first-1e-12 and np.max(t) <= 1.+1e-12 and error <= union.epsilon,
             'Changing the incidental owner would move the exposed original bank')
    changed = np.vstack((reference, loop.xy[stop], exit_point))
    low, high = changed.min(axis=0)-union.epsilon, changed.max(axis=0)+union.epsilon
    allowed = {before.owner, wrong.owner, after.owner, last.owner}
    _require(all(source.region.owner in allowed or np.any(source.region.xy.max(axis=0) < low)
                 or np.any(source.region.xy.min(axis=0) > high) for source in group.footprints),
             'Another source could cover the proposed change of bank ownership')
    spans = list(loop.spans)
    spans[before_index] = replace(before, last=1.)
    spans[end] = replace(tail, last=1.)
    del spans[wrong_index]
    xy = loop.xy.copy()
    xy[stop] = exit_point
    xy = np.delete(xy, wrong_index, axis=0)
    union.build((Region(group.members[0], xy[::-1] if loop.hole else xy),))
    loops = list(group.loops)
    loops[li] = BoundaryLoop(xy, tuple(spans))
    layout = copy(group.physical_layout)
    records = getattr(layout, 'original_circle_entry_repairs', ())
    layout.original_circle_entry_repairs = (*records, dict(site=arc.site.text(),
        incoming=arc.first.token, outgoing=arc.last.token, radius=corner.radius,
        contact_stations=tuple(corner.stations), maximum_bank_distance=error))
    return replace(group, loops=tuple(loops), physical_layout=layout)


def certify_entries_steps(context, group):
    """Return the original-source operands after validating every analytical handoff."""
    settings = context.network.settings
    for attempt in range(17):
        yield
        sampler = _ContactSampler(tolerance=settings.curve_tolerance, spacing=settings.spacing, max_samples=20000)
        try:
            sampler.build(group)
        except AnalyticalContactError as failure:
            if attempt == 16:
                raise
            # The sampler works on canonicalized spans. Recover its precise
            # original interval before changing ownership at the failed vertex.
            group, _ = canonicalize(group, settings.spacing)
            try:
                group = _entry(context, group, *sampler.failed_contact)
            except (ValueError, KeyError, AttributeError) as unsupported:
                raise failure from unsupported
        else:
            return group
