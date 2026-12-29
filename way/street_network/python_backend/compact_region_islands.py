"""Direct computational blocks on fixed, certified pavement and island rims."""
import math
from types import SimpleNamespace

import numpy as np

from . import compact_island as local
from . import compact_quad_charts as charts
from . import hole_banded_chart as grass
from . import island_quad_charts as islands
from .decomposition import VisibilitySplitter
from .fixed_rim_quad_repair import grass_disk_steps
from .local_quad_grading import _bad
from .longitudinal_cuts import even_sided_partition
from .mesh import Mesh, cross
from .model import Key
from .partition import CompoundChartResult, CompoundPartitioner
from .physical_hole_cuts import PhysicalHoleCuts
from .quad_charts import visibility_center
from .regions import signed_area
from .sampling import AnalyticalBoundarySampler
from .source_strip_containment import certify_steps


def eligible(group):
    layout = group.physical_layout
    if (layout is None or not 2 <= len(group.loops) <= 9 or group.loops[0].hole
            or not all(loop.hole for loop in group.loops[1:])
            or not group.claims or len(group.members) < 2
            or getattr(layout, 'one_sided_source_preparation', False)
            or getattr(layout, 'extended_source_pool', None)
            or sum(len(loop.xy) for loop in group.loops) > islands._MAX_RIM):
        return False
    if len(group.loops) > 2:
        return bool(getattr(layout, 'coupled_source_owner_proofs', None)) and islands.eligible(group)
    if getattr(layout, 'native_original_circle_fillets', ()):
        return bool(getattr(layout, 'source_cycle_full_width_proof', None))
    fragments = getattr(layout, 'internal_profile_fragments', None)
    return (bool(getattr(layout, 'source_region_union', False))
            and not getattr(layout, 'source_cycle_full_width_proof', None)
            and isinstance(fragments, dict) and bool(fragments.get('complete_source_width')))


class _BoundedNormals(PhysicalHoleCuts):
    def _source_cuts(self, group, context, labels):
        def point(ref):
            xy = group.loops[ref.loop].xy
            return (1. - ref.fraction)*xy[ref.edge] + ref.fraction*xy[(ref.edge+1) % len(xy)]

        # A normal can graze an island all the way across an unrelated arm.
        # Drop only computational cuts, before repeating visibility analysis.
        cuts = super()._source_cuts(group, context, labels)
        return [c for c in cuts if np.linalg.norm(point(c.first)-point(c.last)) <= 64.*self.spacing]


def _turns(xy):
    edge = xy - np.roll(xy, 1, axis=0)
    following = np.roll(edge, -1, axis=0)
    return np.arctan2(cross(edge, following), np.sum(edge*following, axis=1))


def _diagonals(xy):
    splitter = VisibilitySplitter()
    x = (xy-xy.mean(0)) @ np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    station = (x-x.min()) / np.ptp(x)
    turns = abs(_turns(xy))
    bends = np.flatnonzero((station > .125) & (station < .875) & (turns > .35))
    rank = turns*(1.-abs(.5-station))
    for index in sorted(bends, key=lambda k: -round(float(rank[k]), 7))[:5]:
        i = int(index)
        gap = (np.arange(len(xy))-i) % len(xy)
        other = np.flatnonzero((gap >= 6) & (gap <= len(xy)-6))
        for at in other[np.argsort(abs(x[other]-x[i]), kind='stable')[:12]]:
            j = int(at)
            if splitter.visible(xy, i, j) and splitter.cut_angle(xy, i, j) >= .34:
                yield sorted((i, j))


def _cross_steps(parent, xy, i, j, limit):
    """Split once. The shared chord must have the parity of either rim chain."""
    count = math.ceil(np.linalg.norm(xy[i]-xy[j])/parent.spacing)
    count += (j-i-count) % 2
    if not 2 <= count <= 80:
        raise ValueError('Transverse seam exceeds its interval budget')
    pool = np.vstack((xy, np.linspace(xy[i], xy[j], count+1)[1:-1]))
    seam = np.arange(len(xy), len(pool))
    parts = (np.r_[np.arange(i, j+1), seam[::-1]],
             np.r_[np.arange(j, len(xy)), np.arange(i+1), seam])
    faces, reports = [], []
    remaining = limit
    for ids in parts:
        rim = pool[ids]
        area = signed_area(rim)
        if area <= 0.:
            raise ValueError('Transverse seam reversed a block')
        patch, report = yield from charts._leaf_steps(parent, SimpleNamespace(area=area), rim, remaining)
        reports.append(dict(report, area=area, quads=len(patch.quads)))
        remaining -= len(patch.quads)
        internal = patch.xyz[len(ids):, :2]
        remap = np.r_[ids, np.arange(len(pool), len(pool)+len(internal))]
        pool = np.vstack((pool, internal))
        faces.append(remap[patch.quads])
    mesh = Mesh(np.column_stack((pool, np.zeros(len(pool)))), np.vstack(faces),
                seams={0: np.arange(len(xy))})
    mesh.validate()
    charts._check_disk(mesh, xy, limit)
    return mesh, dict(pattern='cross', parts=reports, diagonal=(i, j))


def _corridor_steps(parent, block, xy, remaining):
    # The radial seed advances by at most 1.25h * 4/3 for each of 48 rings.
    if len(xy) > 100 and block.area >= 256*parent.spacing**2:
        radius = np.linalg.norm(xy-visibility_center(xy), axis=1).max()
        if radius > 80.*parent.spacing:
            for i, j in _diagonals(xy):
                return (yield from _cross_steps(parent, xy, i, j, remaining))
    return (yield from charts._leaf_steps(parent, block, xy, remaining))


def _tip(xy, limit):
    """Two rows ending in one diamond. Keep the opposite seam midpoint fixed."""
    turns = _turns(xy)
    i = int(turns.argmax())
    n = len(xy)
    if n < 8 or n % 2 or turns[i] < math.pi-.20:
        raise ValueError('Expected an even, acute end block')
    left = (i+np.arange(1, n//2)) % n
    right = (i-np.arange(1, n//2)) % n
    middle = np.r_[n+np.arange(n//2-2), (i+n//2) % n]
    axis = xy[middle[-1]]-xy[i]
    axis /= np.linalg.norm(axis)
    a, b = xy[left], xy[right]
    lengths = np.maximum(np.linalg.norm(np.diff(a, axis=0), axis=1),
                         np.linalg.norm(np.diff(b, axis=0), axis=1))
    advance = .14*np.r_[lengths[0], lengths[:-1]]
    center = (a[:-1]+b[:-1])*.5
    narrow = np.linalg.norm(a[:-1]-b[:-1], axis=1) < 2.*advance
    center += (advance*narrow)[:, None]*axis
    points = np.vstack((xy, center))
    faces = np.vstack(([i, left[0], middle[0], right[0]],
                       np.column_stack((left[:-1], left[1:], middle[1:], middle[:-1])),
                       np.column_stack((right[1:], right[:-1], middle[:-1], middle[1:]))))
    mesh = Mesh(np.column_stack((points, np.zeros(len(points)))), faces, 'grass', {0: np.arange(n)})
    mesh.validate()
    charts._check_disk(mesh, xy, limit)
    return mesh


def _grass_leaf_steps(parent, block, xy, limit):
    if 8 <= len(xy) <= 128:
        try:
            mesh = _tip(xy, limit)
            if islands._qualified(islands._shape(mesh)):
                return mesh, dict(pattern='tip')
        except ValueError:
            pass
    return (yield from charts._radial_steps(parent, block, xy, limit))


def _distribute_steps(mesh, spacing, rounds):
    passes = []
    for _ in range(rounds):
        mesh, steps = yield from charts._distribute_steps(mesh, spacing)
        mesh, rotations = charts._rotate_pairs(mesh)
        bad = int(_bad(mesh.xyz[:, :2], mesh.quads, ratio=7.85, sine=.045).sum())
        passes.append(dict(steps=steps, rotations=rotations, bad=bad))
        if not bad or (len(passes) >= 2 and bad < 6):
            break
    return mesh, passes


def _grass_steps(parent, boundary, limit, budget, *, rounding=False):
    h = parent.spacing
    owner = Key('grass_computational_chart', 0)
    source = grass._footprint(owner, boundary)
    if not np.array_equal(source.region.xy, boundary):
        raise ValueError('Grass band input has unresolved intervals')
    source.layout.boundaries = tuple(grass._ExactPolyline(c.points) for c in source.layout.boundaries)
    loop = grass.BoundaryLoop(boundary, tuple(grass.RimSpan(owner, label) for label in source.segments))
    group = grass.CompoundGroup((owner,), (), (source,), (loop,))
    xy = boundary-boundary.mean(axis=0)
    length = float(np.ptp(xy @ np.linalg.eigh(xy.T @ xy)[1][:, -1]))
    count = max(1, math.ceil(length/(1.5*max(signed_area(boundary)/length, 4.*h))))
    if count > 64:
        raise ValueError('Grass disk exceeds its band budget')
    partitioner = CompoundPartitioner(policy=grass._Bands(count), require_visibility=False)
    part = yield from partitioner.build_steps(group, None)
    mesh, _, _, _, reports = yield from charts._assemble_steps(
        parent, part, limit, build_leaf=_grass_leaf_steps)
    # Isolate accepted diamonds from both redistribution and pair rotations.
    movable = np.repeat([r['pattern'] != 'tip' for r in reports], [r['quads'] for r in reports])
    if movable.any():
        ids, inverse = np.unique(mesh.quads[movable], return_inverse=True)
        fixed = np.union1d(mesh.seams[0], mesh.quads[~movable].ravel())
        pins = np.flatnonzero(np.isin(ids, fixed))
        patch = Mesh(mesh.xyz[ids], inverse.reshape(-1, 4), 'grass', {0: pins})
        patch, _ = yield from _distribute_steps(patch, h, 5)
        mesh.xyz[ids] = patch.xyz
        mesh.quads[movable] = ids[patch.quads]
    fit = {}
    if not islands._qualified(islands._shape(mesh)):
        mesh, fit = yield from local._fit_steps(mesh, limit, budget, retry_ring=True, rounding=rounding)
    mesh.material = 'grass'
    charts._check_disk(mesh, boundary, limit)
    checks = grass.audit(mesh, boundary)
    if rounding:
        checks['disk_fit'] = fit
    return grass.ChartResult(mesh, dict(checks, band_count=count, tip_faces=int((~movable).sum())))


def _check_native(context, group, sampled):
    from .bank_circle_preparation import validate, _mouth_points
    from .source_bank_reconciliation import owned_ranges
    current = validate(sampled)
    if (current.members != group.members or current.claims != group.claims
            or owned_ranges(context, current) != owned_ranges(context, group)):
        raise ValueError('Island chart changed original circular join ownership')
    original, actual = _mouth_points(group), _mouth_points(current)
    if original.keys() != actual.keys() or any(not np.array_equal(p, actual[k]) for k, p in original.items()):
        raise ValueError('Island chart changed an original circular join mouth')


def region_island_steps(parent, group, context, previous, *, repair_budget):
    """Offer one complete chart. The product builder checks heights and owns fallback."""
    if not eligible(group):
        raise ValueError('Region island chart needs certified source coverage')
    intervals = islands.original_intervals(context, group) if islands.paired(group) else ()
    h = parent.spacing
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
                                        spacing=h, max_samples=islands._MAX_RIM)
    sampled = yield from sampler.build_steps(group)
    return (yield from _sampled_steps(parent, group, context, previous, repair_budget, sampled, intervals))


def certified_multi_cycle(group):
    layout = group.physical_layout
    if (not 3 <= len(group.loops) <= 9 or group.loops[0].hole
            or not all(loop.hole for loop in group.loops[1:])
            or not group.claims or len(group.members) < 2
            or not getattr(layout, 'source_cycle_full_width_proof', None)
            or not getattr(layout, 'source_cycle_proofs', None)
            or getattr(layout, 'extended_source_pool', None)
            or getattr(layout, 'one_sided_source_preparation', False)
            or getattr(layout, 'native_original_circle_fillets', ())
            or sum(len(loop.xy) for loop in group.loops) > islands._MAX_RIM
            or islands.paired(group)):
        return False
    return True


def uneven_hole_ratio(group):
    """A jump greater than two 8:1 transitions on an internal rim."""
    if not certified_multi_cycle(group):
        return None
    peak = 0.
    for loop in group.loops[1:]:
        lengths = np.linalg.norm(np.roll(loop.xy, -1, axis=0)-loop.xy, axis=1)
        if len(lengths) < 3 or not np.isfinite(lengths).all() or lengths.min() <= 1e-10:
            return None
        neighbors = np.minimum(np.roll(lengths, 1), np.roll(lengths, -1))
        peak = max(peak, float((lengths/neighbors).max()))
    return peak if peak > 64. else None


def uneven_hole_steps(parent, group, context, previous, *, repair_budget):
    from copy import copy
    from dataclasses import replace
    ratio = uneven_hole_ratio(group)
    if ratio is None:
        raise ValueError('Expected a certified cycle with an uneven island rim')
    private = replace(group, physical_layout=copy(group.physical_layout))
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
                                        spacing=parent.spacing, max_samples=islands._MAX_RIM)
    sampled = yield from sampler.build_steps(private)
    result = yield from _sampled_steps(parent, private, context, previous, repair_budget, sampled, (),
                                       uneven=True)
    result.metadata['uneven_holes'] = dict(maximum_jump=ratio,
        corrected_disks=[i for i, disk in result.holes.items()
                         if disk.metadata.get('disk_fit', {}).get('corrected_publication_rounding')])
    return result


def _sampled_steps(parent, group, context, previous, repair_budget, sampled, intervals, *,
                   dense=False, uneven=False, tapered=False):
    layout = group.physical_layout
    cycle = bool(getattr(layout, 'source_cycle_full_width_proof', None))
    h = parent.spacing
    policy = _BoundedNormals(spacing=h, source_corridors=True, hole_bridges=True, existing_vertices=True)
    cuts = yield from policy.cuts_steps(sampled, context)
    partitioner = CompoundPartitioner(policy=policy, require_visibility=False)
    part = yield from partitioner.build_steps(sampled, context, prepared_cuts=cuts)
    part = even_sided_partition(part, max_nodes=partitioner.max_nodes)
    if len(part.blocks) > islands._MAX_BLOCKS:
        raise ValueError('Too many direct island blocks')
    prepared = {}
    if tapered:
        from .tapered_islands import prepare_steps
        part, prepared = yield from prepare_steps(parent, part, partitioner.max_nodes)
    if getattr(layout, 'native_original_circle_fillets', ()):
        _check_native(context, group, part.group)
    # Cycle widths are recertified by the common surface builder. Region
    # unions need their own strip proof without changing the height policy.
    proof = None
    if not cycle:
        proof = yield from certify_steps(context, part.group, {c.section_id for c in group.claims})
    limit = min(islands._MAX_PAVEMENT, parent.max_cells)
    mesh, samples, refs, bounds, reports = yield from charts._assemble_steps(
        parent, part, limit, build_leaf=_corridor_steps if cycle else charts._radial_steps)
    if len(bounds) != len(group.loops):
        raise ValueError('Island partition lost a physical loop')
    mesh, passes = yield from _distribute_steps(mesh, h, 6)
    mesh, fit = yield from local._fit_steps(mesh, limit, repair_budget, retry_ring=True, rounding=dense or uneven)
    mesh, split = yield from local._split_steps(mesh, parent.patterns, h, limit)
    if not islands._qualified(islands._shape(mesh)):
        mesh, split['fit'] = yield from local._fit_steps(mesh, limit, repair_budget, retry_ring=True,
                                                        rounding=dense or uneven)
    charts._check_region(mesh, bounds, limit)
    checks = islands._shape(mesh)
    if not islands._qualified(checks) or set(refs) != set(np.concatenate(list(mesh.seams.values()))):
        raise ValueError('Island chart failed shape or boundary reference checks')
    total, holes = len(mesh.quads), {}
    for i in range(1, len(bounds)):
        yield
        rim = mesh.xyz[mesh.seams[i][::-1], :2]
        available = min(parent.max_cells-total, 8192)
        if available < max(4, len(rim)//2-1):
            raise ValueError('Insufficient island disk budget')
        if tapered:
            disk = prepared[i]
        elif len(rim) > 64:
            disk = yield from _grass_steps(parent, rim, available, repair_budget, rounding=uneven)
        else:
            disk = yield from grass_disk_steps(parent.patterns, rim, h, available)
        if len(disk.mesh.quads) > available or not np.array_equal(disk.mesh.xyz[disk.mesh.seams[0], :2], rim):
            raise ValueError('Island disk exceeded its budget or changed a shared edge')
        holes[i] = disk
        total += len(disk.mesh.quads)
    return CompoundChartResult(mesh, holes, part, samples, refs, dict(
        planar_only=True, members=[k.text() for k in group.members], blocks=reports,
        quality=checks[0], stored_quality=checks[1], total_quads=total, holes=len(holes),
        area_error=part.area_error, chart_policy='CompactRegionIslands', physical_hole_partition=True,
        source_corridors=True, source_hole_bridges=True, existing_cut_vertices=True,
        initial_chart_failures=previous, source_width_visibility=proof,
        compact_layout=dict(passes=passes, fit=fit, split=split, original_paired_intervals=len(intervals)),
        construction='Direct corridor blocks and grass bands with fixed shared rims'))
