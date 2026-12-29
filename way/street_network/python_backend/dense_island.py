"""Direct quads on oversampled, width-certified cycles with islands."""
from copy import copy
from dataclasses import replace
import math

import numpy as np

from . import compact_island as local, compact_quad_charts as charts, island_quad_charts as islands
from .compound_cycles import PolylineCurb
from .compounds import RimSegment, RimSpan, rim_label
from .mesh import Mesh
from .regions import BoundaryLoop, Region, RegionUnion, _classify
from .source_curb_coordinates import CurbCoordinates


def eligible(group, spacing):
    layout = group.physical_layout
    if (len(group.loops) != 2 or group.loops[0].hole or not group.loops[1].hole
            or not islands._MAX_RIM < sum(len(r.xy) for r in group.loops) <= 16384
            or not getattr(layout, 'source_cycle_full_width_proof', None)
            or not group.claims or len(group.members) < 2 or islands.paired(group)
            or any(getattr(layout, name, None) for name in (
                'one_sided_source_preparation', 'extended_source_pool', 'native_original_circle_fillets',
                'finite_scope_source_proof', 'ordinary_source_pool_closures', 'coupled_source_owner_proofs',
                'source_rim_normalization', 'retained_arc_fillets'))):
        return False
    sources = {p.region.owner: p for p in group.footprints}
    short = 0
    for ring in group.loops:
        lengths = np.linalg.norm(np.roll(ring.xy, -1, axis=0)-ring.xy, axis=1)
        for i in np.flatnonzero(lengths < spacing/16):
            span = ring.spans[i]
            if _bank(span.owner, rim_label(span, sources), sources) is not None:
                short += 1
    return 2*short > sum(len(r.xy) for r in group.loops)


def _corner_jump(group, lengths):
    """Measure a short prepared corner next to a much longer source bank."""
    from .corner_patch import _PreparedCurve
    sources = {p.region.owner: p for p in group.footprints}
    spans = group.loops[0].spans
    peak = 0.
    for direction in (-1, 1):
        for i in np.flatnonzero(lengths > 64.*np.roll(lengths, -direction)):
            short = spans[(i+direction) % len(spans)]
            bank = spans[i]
            if short.owner.kind != 'cycle_corner' or _bank(bank.owner, rim_label(bank, sources), sources) is None:
                continue
            label = rim_label(short, sources)
            if label.kind == 'curb' and type(sources[short.owner].layout.boundaries[label.index]) is _PreparedCurve:
                peak = max(peak, float(lengths[i]/lengths[(i+direction) % len(spans)]))
    return peak


def dense_exterior(group, spacing):
    """Select abrupt single-island corners or dense multi-island banks."""
    layout = group.physical_layout
    if (not 2 <= len(group.loops) <= 9 or group.loops[0].hole
            or not all(loop.hole for loop in group.loops[1:])
            or not group.claims or len(group.members) < 2
            or not getattr(layout, 'source_cycle_full_width_proof', None)
            # The dictionary is empty when there is no complete shared-site Bundle.
            or not isinstance(getattr(layout, 'source_cycle_proofs', None), dict)
            or not 0. < spacing < math.inf or islands.paired(group)
            or sum(len(loop.xy) for loop in group.loops) > 16384
            or any(getattr(layout, name, None) for name in (
                'one_sided_source_preparation', 'extended_source_pool', 'native_original_circle_fillets',
                'finite_scope_source_proof', 'ordinary_source_pool_closures', 'coupled_source_owner_proofs',
                'source_rim_normalization'))):
        return False
    ring = group.loops[0]
    lengths = np.linalg.norm(np.roll(ring.xy, -1, axis=0)-ring.xy, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1.e-10):
        return False
    if len(group.loops) == 2:
        return (not getattr(layout, 'partial_bundle_width_proof', None)
                and not getattr(layout, 'generated_curb_prepared_neighbor_guard', None)
                and _corner_jump(group, lengths) > 64.)
    short = np.flatnonzero(lengths < spacing/2)
    if 2*len(short) <= len(ring.xy):
        return False
    sources = {p.region.owner: p for p in group.footprints}
    banks = 0
    for i in short:
        span = ring.spans[i]
        if _bank(span.owner, rim_label(span, sources), sources) is not None:
            banks += 1
    return 2*banks > len(ring.xy)


def _bank(owner, label, sources):
    if owner.kind in ('cycle_port', 'cycle_strip') and label.kind == 'curb':
        curve = sources[owner].layout.boundaries[label.index]
        if type(curve) is PolylineCurb and type(getattr(curve, 'source_coordinates', None)) is CurbCoordinates:
            return curve


def _chords(xy, params, curve, allowance, spacing):
    from .provenance_rim_sampling import BudgetedSourceCurb
    if not np.all(np.diff(params) > 0.):
        raise ValueError('Island bank has nonincreasing source parameters')
    reduced = BudgetedSourceCurb(xy, (), (), allowance)
    lookup = {tuple(p): i for i, p in enumerate(xy)}
    if len(lookup) != len(xy):
        raise ValueError('Island bank repeats a physical vertex')
    keep = [lookup[tuple(p)] for p in reduced.points]
    for i, j in zip(keep, keep[1:]):
        z = xy[i:j+1]
        delta = z[-1]-z[0]
        if not np.all(np.diff(z, axis=0) @ delta > 0.):
            raise ValueError('Island bank would reverse along a replacement chord')
        fraction = (params[i:j+1]-params[i])/(params[j]-params[i])
        error = float(np.linalg.norm(z-(z[0]+fraction[:, None]*delta), axis=1).max())
        if error > allowance:
            raise ValueError('Island bank exceeds its matched parameter budget')
        count = max(1, math.ceil(np.linalg.norm(delta)/spacing))
        if count > islands._MAX_RIM:
            raise ValueError('Island chord exceeds its sample budget')
        values = np.linspace(params[i], params[j], count+1)
        points = z[0] + np.arange(count)[:, None]*delta/count
        # Avoid creating a sub-picometre source interval at a native knot.
        for k in range(1, count):
            station = values[k]*curve.length
            idx = np.searchsorted(curve.stations, station)
            for knot in curve.stations[max(0, idx-1):idx+1]:
                if abs(knot-station) <= 1e-12:
                    values[k] = knot/curve.length
                    points[k] = z[0]+(values[k]-params[i])/(params[j]-params[i])*delta
                    break
        if not np.all(np.diff(values) > 0.):
            raise ValueError('Island subdivision lost parameter order')
        yield points, values, error


def _smooth_bank(curve, first, last):
    # Decline a run spanning a cap, an exact path or a Route transition.
    low, high = first*curve.length, last*curve.length
    source = None
    for edge in range(max(0, np.searchsorted(curve.stations, low, 'right')-1),
                      min(len(curve.stations)-1, np.searchsorted(curve.stations, high))):
        a, b = curve.stations[edge:edge+2]
        for piece in curve.source_coordinates.edge_sources(edge):
            if min(high, a+piece.last_fraction*(b-a)) <= max(low, a+piece.first_fraction*(b-a))+1e-12:
                continue
            key = piece.path, piece.authored_side, piece.last_station > piece.first_station
            if (piece.path.exact or piece.authored_side is None or piece.last_station == piece.first_station
                    or source is not None and source != key):
                return False
            source = key
    return source is not None


def _reduce_steps(group, context, spacing, *, exterior_only=False):
    sources = {p.region.owner: p for p in group.footprints}
    tolerance = context.network.settings.curve_tolerance
    loops, maximum, combined, total = [], 0., 0., 0
    for ring in group.loops:
        if exterior_only and ring.hole:
            loops.append(ring)
            total += len(ring.xy)
            if total > islands._MAX_RIM:
                raise ValueError('Reduced island exceeds the rim budget')
            continue
        labels = [rim_label(s, sources) for s in ring.spans]
        keys = [(s.owner, l.kind, l.index) for s, l in zip(ring.spans, labels)]
        starts = [i for i, key in enumerate(keys) if key != keys[i-1]]
        if not starts:
            raise ValueError('Island needs finite curb intervals')
        points, spans = [], []
        for a, b in zip(starts, (*starts[1:], starts[0]+len(keys))):
            yield
            owner, kind, index = keys[a]
            ids = np.arange(a, b+1) % len(keys)
            xy = ring.xy[ids]
            curve = _bank(owner, labels[a], sources)
            if (curve is None or b-a < 4 or
                    not _smooth_bank(curve, labels[a].first, labels[ids[-2]].last)):
                points.extend(xy[:-1])
                spans.extend(ring.spans[k] for k in ids[:-1])
                continue
            coords = curve.source_coordinates
            coords.validate(curve.points, context)
            prior = coords.maximum_chord_error
            if prior is None or not 0. < prior <= min(.001, .05*tolerance):
                raise ValueError('Island bank has no usable source accuracy declaration')
            if any(labels[i].last != labels[j].first for i, j in zip(ids[:-2], ids[1:-1])):
                raise ValueError('Island bank skips a source interval')
            params = np.array([labels[i].first for i in ids[:-1]]+[labels[ids[-2]].last])
            contact = float(np.linalg.norm(curve(params)-xy, axis=1).max())
            allowance = min(.0004, tolerance-prior)-contact
            for piece, values, error in _chords(xy, params, curve, allowance, min(.5, spacing)):
                if total+len(points)+len(piece) > islands._MAX_RIM:
                    raise ValueError('Reduced island exceeds the rim budget')
                maximum = max(maximum, contact+error)
                combined = max(combined, prior+contact+error)
                points.extend(piece)
                spans.extend(RimSpan(owner, RimSegment(kind, index, float(s), float(t)))
                             for s, t in zip(values, values[1:]))
        total += len(points)
        if total > islands._MAX_RIM:
            raise ValueError('Reduced island exceeds the rim budget')
        xy = np.asarray(points)
        xy.flags.writeable = False
        loop = BoundaryLoop(xy, tuple(spans))
        if loop.hole != ring.hole:
            raise ValueError('Island changed orientation')
        yield from RegionUnion().build_steps((Region(group.members[0], xy[::-1] if ring.hole else xy),))
        loops.append(loop)
    from .finite_containment import segments_on_polygon_side
    for loop in loops[1:]:
        yield
        if not segments_on_polygon_side(loop.xy, np.roll(loop.xy, -1, axis=0), loops[0].xy,
                                        inside=True, tolerance=1e-9, classifier=_classify).all():
            raise ValueError('Island leaves its exterior')
    result = replace(group, loops=tuple(loops), physical_layout=copy(group.physical_layout))
    return result, dict(original_edges=sum(len(r.xy) for r in group.loops), reduced_edges=total,
                        added_displacement=maximum, combined_error=combined)


def dense_island_steps(parent, group, context, previous, *, repair_budget):
    return (yield from _build_steps(parent, group, context, previous, repair_budget, False))


def dense_exterior_steps(parent, group, context, previous, *, repair_budget):
    if not dense_exterior(group, parent.spacing):
        raise ValueError('Expected a certified cycle with dense banks or an abrupt exterior corner')
    private = replace(group, physical_layout=copy(group.physical_layout))
    return (yield from _build_steps(parent, private, context, previous, repair_budget, True))


def _build_steps(parent, group, context, previous, repair_budget, exterior_only):
    from .sampling import AnalyticalBoundarySampler
    from .compact_region_islands import _sampled_steps
    from .cycle_dimensional_retry import certify_layout_steps
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
                                        spacing=parent.spacing, max_samples=16384)
    base = yield from sampler.build_steps(group)
    sampled, report = yield from _reduce_steps(base, context, parent.spacing, exterior_only=exterior_only)
    if exterior_only and len(group.loops) == 2:
        xy = group.loops[0].xy
        report.update(selection='abrupt_exterior_corner',
                      maximum_jump=_corner_jump(group, np.linalg.norm(np.roll(xy, -1, axis=0)-xy, axis=1)))
    report['width'] = yield from certify_layout_steps(context, sampled, {c.section_id for c in group.claims})
    chart = yield from _sampled_steps(parent, group, context, previous, repair_budget, sampled, (),
                                      dense=True, uneven=exterior_only)
    chart.metadata['dense_exterior' if exterior_only else 'dense_island'] = report
    return chart


def _focused_marks(mesh, severe, fixed):
    active = np.zeros(len(mesh.xyz), bool)
    active[mesh.quads[severe]] = True
    active[fixed] = False
    # Bisection splits edges only where the labels differ. An all-active
    # interior face would otherwise keep all four edges unsplit.
    for face in mesh.quads[severe]:
        if active[face].all():
            active[face[::2]] = False
    return active


def refine_steps(chart, mesh, field, spacing, max_cells, budget, *, context=None, proof_cache=None):
    from .fan_curvature import _bisect_steps, _outliers
    key = next(k for k in ('dense_exterior', 'tapered_islands', 'dense_island') if k in chart.metadata)
    report = chart.metadata[key]
    grass = sum(len(h.mesh.quads) for h in chart.holes.values())
    limit = min(8192 if key == 'dense_island' else 16384, max_cells-grass, len(mesh.quads)*4//3)
    fixed = np.concatenate(list(mesh.seams.values()))
    bounds = tuple(mesh.xyz[r, :2] for r in mesh.seams.values())
    passes = report['refinement'] = []
    focused = report.get('selection') == 'abrupt_exterior_corner'
    for _ in range(2):
        twist, gap = _outliers(mesh)
        severe = (twist > .06) & (gap > .010)
        if focused and passes:
            from .source_body_heights import prepare_steps
            from .source_body_references import BodyGuideLimits
            guides = yield from prepare_steps(context, chart.partition.group, mesh, chart.boundary_refs,
                proof_cache=proof_cache, limits=BodyGuideLimits(maximum_mesh_cells=min(50000, max_cells-grass)))
            predicted, distance = _outliers(guides.seed)
            severe |= (predicted > .06) & (distance > .010)
            del guides, predicted, distance
        if not severe.any():
            break
        if focused:
            active = _focused_marks(mesh, severe, fixed)
        else:
            active = np.zeros(len(mesh.xyz), bool)
            active[mesh.quads[(twist > .05) & (gap > .006)]] = True
            active[fixed] = False
        plane = yield from _bisect_steps(mesh, active, limit)
        free = np.arange(len(plane.xyz)) >= len(mesh.xyz)
        free[plane.quads[free[plane.quads].any(1)]] = True
        free[fixed] = False
        ids, faces, pins = local._incident_patch(plane.quads, free, 8192)
        patch = Mesh(plane.xyz[ids], faces, mesh.material, {0: pins})
        moved, _ = yield from charts._distribute_steps(patch, spacing)
        plane.xyz[ids] = moved.xyz
        if not islands._qualified(islands._shape(plane)):
            plane, _ = yield from local._fit_steps(plane, limit, budget, retry_ring=True, rounding=True)
        checks = islands._shape(plane)
        if not islands._qualified(checks):
            raise ValueError('Island refinement failed shape checks')
        charts._check_region(plane, bounds, limit)
        changed = np.ones(len(plane.xyz), bool)
        changed[:len(mesh.xyz)] = np.any(plane.xyz[:len(mesh.xyz), :2] != mesh.xyz[:, :2], axis=1)
        plane.xyz[:len(mesh.xyz), 2] = mesh.xyz[:, 2]
        plane.xyz[changed, 2] = yield from field.evaluate_steps(plane.xyz[changed, :2])
        passes.append(len(plane.quads))
        mesh = plane
    if passes:
        xyz = mesh.xyz.copy()
        xyz[:, 2] = 0.
        chart = replace(chart, mesh=mesh.with_positions(xyz))
        chart.metadata.update(quality=checks[0], stored_quality=checks[1], total_quads=len(mesh.quads)+grass)
    chart.metadata['early_subdivision']['remaining_repairs'] = budget.remaining
    return chart, mesh


def check_rims(mesh, *, interior=False):
    from .fan_curvature import _outliers
    twist, gap = _outliers(mesh)
    bad = mesh.quads[(twist > .06) & (gap > .010)]
    if interior and len(bad):
        raise ValueError('Abrupt exterior layout retained a severe twist')
    if len(bad) and np.isin(bad, np.concatenate(list(mesh.seams.values()))).any():
        raise ValueError('Dense island retained a severe rim twist')
