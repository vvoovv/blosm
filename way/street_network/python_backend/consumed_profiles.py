"""Height ownership for ordinary, fully consumed junction connectors."""
from dataclasses import replace

import numpy as np

from .compound_coverage import CompoundSourceCoverage
from .compounds import rim_label
from .intersections import Approach, BoundaryCurve, JunctionLayout
from .native_curb_rules import _needs_exact_station_ledger, _SourceRule
from .routes import Route
from .source_offset_rules import SourceOffsetRule


def _ordinary(source):
    layout = source.layout
    if (source.region.owner.kind != 'intersection' or source.region.boundary_only
            or type(layout) is not JunctionLayout or getattr(layout, 'terminal_merged_port', None)
            or any(getattr(layout, k, None) is not None for k in
                   ('source_owned_connector_fillet', 'source_bank_fillet', 'generated_junction_area'))):
        return False
    for arm in layout.approaches:
        if (type(arm) is not Approach or type(arm.path) is not Route or arm.profile.half
                or hasattr(arm, 'field') or hasattr(arm, 'source_mouths')
                or _needs_exact_station_ledger(arm.path)):
            return False
    return all(type(c) is BoundaryCurve and c.continuation is None
               and not any(hasattr(c, k) for k in ('free_cap_banks', 'one_sided_edges', 'source_spans'))
               for c in layout.boundaries)


def _ordinary_leads(group, ids, pair):
    for source in group.footprints:
        for curve in source.layout.boundaries:
            corner = curve.corner
            if corner.first.source.id in ids and corner.second.source.id in ids:
                return False
            for arm, stations, _, _ in getattr(curve, 'leads', ()):
                if arm.source.id in ids and (source.region.owner not in pair
                        or any(p.section.id not in ids for p in arm.path.pieces)
                        or not 0. <= min(stations) <= max(stations) <= arm.path.length):
                    return False
    return True


def _visible_lead(label, length, u, v, cumulative, parameters, reach):
    """Exclude the construction extension beyond both tangent contacts."""
    lo, hi = max(label.first * length, u), min(label.last * length, v)
    if hi <= lo + 1.e-10:
        return False
    a, b = sorted(np.interp((lo - u, hi - u), cumulative, parameters))
    return min(b, reach) - max(a, 0.) > 1.e-8


def consumed_profiles(group, context):
    """Prove full coverage by two real members without losing exposed profiles."""
    from .ownership import footprint_key
    physical = group.physical_layout
    if (not group.claims or len(group.members) < 2 or len(group.loops) != 1 or group.loops[0].hole
            or getattr(physical, 'source_cycle_full_width_proof', None) is not None):
        return frozenset()
    if physical is not None and (len(group.footprints) != 1 or group.footprints[0].layout is not physical
                                 or not physical.absorbed_transitions):
        return frozenset()
    if not all(_ordinary(f) for f in group.footprints):
        return frozenset()
    original = {key: context.products.get(footprint_key(key)) for key in group.members}
    owners = {}
    for key, layout in original.items():
        if type(layout) is not JunctionLayout:
            return frozenset()
        for arm in layout.approaches:
            end = arm.source.id, arm.end
            if end in owners:
                return frozenset()
            owners[end] = key

    sources = {f.region.owner: f for f in group.footprints}
    visible = set()
    reach = {}
    if physical is None:
        for f in group.footprints:
            for c in f.layout.corners:
                for arm, station in zip((c.first, c.second), c.stations):
                    reach[arm] = max(reach.get(arm, 0.), station)
    for span in group.loops[0].spans:
        label = rim_label(span, sources)
        if label.kind == 'mouth':
            arm = sources[span.owner].layout.approaches[label.index]
            visible.update(p.section.id for p in arm.path.pieces)
        elif label.kind == 'curb' and reach:
            curve = sources[span.owner].layout.boundaries[label.index]
            for j, (arm, parameters, cumulative, _) in enumerate(getattr(curve, 'leads', ())):
                if (arm.source.id in visible or getattr(arm.path, 'mouth_piece', None) is not None
                        or getattr(arm.path, 'absorbed_sites', ())):
                    continue
                u, v = curve.lengths[2*j:2*j+2]
                if _visible_lead(label, curve.length, u, v, cumulative, parameters, reach[arm]):
                    visible.update(p.section.id for p in arm.path.pieces)
        elif label.kind != 'curb':
            return frozenset()
    if physical is not None:
        visible.update(p.section.id for a in physical.approaches for p in a.path.pieces)

    # A short prefix can belong to just one member. Require an actual
    # overlap somewhere on the route and full union coverage everywhere.
    claims = {}
    for claim in group.claims:
        pair = frozenset((claim.first_owner, claim.last_owner))
        if claim.first_trim > claim.last_trim:
            claims.setdefault(pair, set()).add(claim.section_id)
    complete = CompoundSourceCoverage(context, group, original).fully_owned
    checked, hidden = set(), set()
    for key, layout in original.items():
        for arm in layout.approaches:
            if type(arm.path) is not Route or arm.profile.half:
                continue
            last = arm.path.pieces[-1]
            other = owners.get((last.section.id, int(last.forward)))
            if other is None or other == key:
                continue
            pair = frozenset((key, other))
            ids = frozenset(p.section.id for p in arm.path.pieces)
            if (ids & visible or not ids <= complete or not ids.intersection(claims.get(pair, ()))
                    or (pair, ids) in checked):
                continue
            checked.add((pair, ids))
            original_pair = replace(group, members=tuple(pair), physical_layout=None)
            if not ids <= CompoundSourceCoverage(context, original_pair, original).fully_owned:
                continue
            if physical is not None or _ordinary_leads(group, ids, pair):
                hidden.update(ids)
    return frozenset(hidden)


def generated_fragment(rule, curve, hidden):
    """Keep the original external lead even on a corner with a hidden arm."""
    if type(rule) is SourceOffsetRule:
        return rule.curve.approach.source.id in hidden
    if type(rule) is _SourceRule:
        return curve.corner.first.source.id in hidden or curve.corner.second.source.id in hidden
    return False
