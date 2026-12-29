"""Direct quad construction for certified street compounds with several islands."""
import numpy as np

from . import compact_quad_charts as compact
from . import fixed_rim_quad_repair as repair
from .four_side_charts import quality
from .mesh import publication_coordinates
from .paired_interval_atlas import eligible as paired, original_intervals
from .partition import CompoundChartResult, CompoundPartitioner
from .physical_hole_cuts import PhysicalHoleCuts
from .sampling import AnalyticalBoundarySampler


_MAX_RIM = 4096
_MAX_BLOCKS = 96
_MAX_PAVEMENT = 20000


def eligible(group):
    layout = group.physical_layout
    return (3 <= len(group.loops) <= 9 and layout is not None
            and not group.loops[0].hole and all(loop.hole for loop in group.loops[1:])
            and bool(getattr(layout, 'source_cycle_full_width_proof', None))
            and not getattr(layout, 'extended_source_pool', None)
            and not getattr(layout, 'native_original_circle_fillets', ())
            and bool(group.claims) and len(group.members) > 1 and paired(group)
            and sum(len(loop.xy) for loop in group.loops) <= _MAX_RIM)


def uneven_single_island(group):
    """Offer one source-normal trial on a highly uneven paired exterior."""
    layout = group.physical_layout
    if (len(group.loops) != 2 or group.loops[0].hole or not group.loops[1].hole
            or not getattr(layout, 'source_cycle_full_width_proof', None)
            or getattr(layout, 'extended_source_pool', None)
            or getattr(layout, 'native_original_circle_fillets', ())
            or not group.claims or len(group.members) < 2 or not paired(group)
            or sum(len(loop.xy) for loop in group.loops) > _MAX_RIM):
        return False
    xy = group.loops[0].xy
    length = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    return (np.isfinite(length).all() and length.min() > 1.e-10
            and bool(np.any(length > 64. * np.minimum(np.roll(length, 1), np.roll(length, -1)))))


def dense_inner_rim(group):
    """Prefer existing contacts when splitting island chords is expensive.

    An eightfold difference consumes a full 8:1 grading transition even
    before new cuts. This only reorders trials. Reprove the source ranges
    before attempting a layout and again on the resulting partition.
    """
    layout = group.physical_layout
    if (len(group.loops) != 2 or group.loops[0].hole or not group.loops[1].hole
            or not getattr(layout, 'source_cycle_full_width_proof', None)
            or any(getattr(layout, field, None) for field in (
                'extended_source_pool', 'native_original_circle_fillets',
                'one_sided_source_preparation', 'ordinary_source_pool_closures',
                'finite_scope_source_proof'))
            or not group.claims or len(group.members) < 2
            or len(group.loops[1].xy) < 64
            or sum(len(loop.xy) for loop in group.loops) > _MAX_RIM):
        return False
    lengths = []
    for loop in group.loops:
        edges = np.linalg.norm(np.roll(loop.xy, -1, 0) - loop.xy, axis=1)
        if not len(edges) or not np.isfinite(edges).all() or edges.min() <= 1.e-10:
            return False
        lengths.append(np.median(edges))
    return bool(lengths[0] >= 8. * lengths[1])


def inner_rim_steps(parent, group, context, previous, *, repair_budget):
    """Run ordinary correction and its energy continuation on one mesh."""
    from .physical_hole_recovery import build_steps
    return (yield from build_steps(parent, group, context, previous, energy_first=True))


def _small_island_split(group, cuts):
    # A new seam divides one existing island chord in two. A ratio
    # above 8² would consume two full 8:1 transitions in the first fan.
    # This is a cost signal only. Never reject a physical island here.
    for cut in cuts:
        for ref in (cut.first, cut.last):
            if group.loops[ref.loop].hole:
                f = min(ref.fraction, 1. - ref.fraction)
                if 0. < f and 64. * f < 1. - f:
                    return True
    return False


def sampled_island_steps(parent, group, context):
    """Share the two grading tests between candidates with existing rim cuts."""
    from .compounds import rim_label

    if not uneven_single_island(group):
        raise ValueError('Early island layout needs a paired exterior with large grading jumps')
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
                                        spacing=parent.spacing, max_samples=_MAX_RIM)
    sampled = yield from sampler.build_steps(group)
    sources = {p.region.owner: p for p in sampled.footprints}
    labels = [[rim_label(span, sources) for span in loop.spans] for loop in sampled.loops]
    policy = PhysicalHoleCuts(spacing=parent.spacing, source_corridors=True)
    if not _small_island_split(sampled, policy._source_cuts(sampled, context, labels)):
        raise ValueError('The source cuts leave a well-separated island rim')
    yield
    return sampled


def existing_island_steps(parent, group, context, previous, *, repair_budget):
    """Reuse a sampled rim vertex when a source normal would cut a sliver."""
    from .physical_hole_recovery import build_steps
    yield from sampled_island_steps(parent, group, context)
    return (yield from build_steps(parent, group, context, previous, energy_first=True))


def _shape(mesh):
    physical = quality(mesh)
    stored = quality(mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True)))
    return physical, stored


def _qualified(checks):
    return all(q['minimum_corner'] > 1.e-10 and q['maximum_edge_ratio'] <= 8.
               and q['minimum_corner_sine'] >= .03 for q in checks)


def island_steps(parent, group, context, previous, *, repair_budget=None):
    """The ordinary product builder still certifies widths, grades and hole surfaces."""
    if not eligible(group):
        raise ValueError('Island layout needs a certified paired compound')
    intervals = original_intervals(context, group)
    h = parent.spacing
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
                                        spacing=h, max_samples=_MAX_RIM)
    sampled = yield from sampler.build_steps(group)
    policy = PhysicalHoleCuts(spacing=h, source_corridors=True, hole_bridges=True)
    cuts = yield from policy.cuts_steps(sampled, context)
    partitioner = CompoundPartitioner(policy=policy, require_visibility=False)
    part = yield from partitioner.build_steps(sampled, context, prepared_cuts=cuts)
    if len(part.blocks) > _MAX_BLOCKS:
        raise ValueError('Too many direct island blocks')
    limit = min(_MAX_PAVEMENT, parent.max_cells)
    mesh, samples, refs, boundaries, reports = yield from compact._assemble_steps(parent, part, limit)
    if len(boundaries) != len(group.loops):
        raise ValueError('Partition lost a physical island')
    mesh, insets = compact._protect_rim(mesh, limit)
    passes = []
    for _ in range(4):
        mesh, steps = yield from compact._distribute_steps(mesh, h)
        mesh, rotations = compact._rotate_pairs(mesh)
        passes.append(dict(steps=steps, rotations=rotations))
        yield
    correction = None
    if not _qualified(_shape(mesh)):
        mesh, correction = yield from repair.recover_steps(mesh, limit)
    checks = _shape(mesh)
    if not _qualified(checks):
        raise ValueError('Island pavement fails physical or stored shape checks')
    compact._check_region(mesh, boundaries, limit)
    if set(refs) != set(np.concatenate(list(mesh.seams.values()))):
        raise ValueError('Island repair changed boundary references')

    total, holes = len(mesh.quads), {}
    for i in range(1, len(boundaries)):
        yield
        rim = mesh.xyz[mesh.seams[i][::-1], :2]
        if parent.max_cells - total < max(1, len(rim)//2 - 1):
            raise ValueError('No remaining budget for the island rim')
        disk = yield from repair.grass_disk_steps(parent.patterns, rim, h, parent.max_cells-total)
        total += len(disk.mesh.quads)
        if total > parent.max_cells or not np.array_equal(disk.mesh.xyz[disk.mesh.seams[0], :2], rim):
            raise ValueError('Island exceeds cell budget or changed a shared edge')
        holes[i] = disk
    return CompoundChartResult(mesh, holes, part, samples, refs, dict(
        planar_only=True, members=[k.text() for k in group.members], blocks=reports,
        quality=checks[0], stored_quality=checks[1], total_quads=total, holes=len(holes),
        area_error=part.area_error, chart_policy='CompactIslands', physical_hole_partition=True,
        source_corridors=True, source_hole_bridges=True, initial_chart_failures=previous,
        compact_layout=dict(fixed_corner_insets=insets, passes=passes, correction=correction,
                            original_paired_intervals=len(intervals)),
        construction='Shared direct quad blocks between street cross sections and island rims'))
