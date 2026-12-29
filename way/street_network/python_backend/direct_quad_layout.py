"""Early subdivision, sparse repair and an experimental five-quad pattern.

The five-cell template is a disk. Its four external edges are identical to
the parent edges. Only the four inner points vary. A failed trial says
nothing about feasibility under a different topology.
"""
from functools import lru_cache
from itertools import product

import numpy as np

from .mesh import Mesh, cross, publication_coordinates
from .four_side_charts import FourSidedQuadChart, quality
from .quad_charts import ChartResult

# Each side has its own longitudinal inset. Shortening a side by 2t
# leaves 1/2, 1/3 or 1/5 of its original parameter interval. Varying
# opposite insets independently accommodates a taper or skew.
@lru_cache(maxsize=1)
def _pattern_weights():
    bottom, right, top, left = np.asarray(list(product((.25, 1./3., .4), repeat=4))).T
    u = np.column_stack((bottom, 1.-bottom, 1.-top, top))
    v = np.column_stack((left, right, 1.-right, 1.-left))
    weights = np.stack(((1.-u)*(1.-v), u*(1.-v), u*v, (1.-u)*v), axis=-1)
    weights.flags.writeable = False
    return weights


_PATCH = np.asarray(((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6),
                     (3, 0, 4, 7), (4, 5, 6, 7)), dtype=np.int32)
_PATCH.flags.writeable = False


def _cost(xy):
    """Worst normalized violation per quad, in one coordinate system."""
    edge = np.roll(xy, -1, axis=-2) - xy
    turn = cross(edge, np.roll(edge, -1, axis=-2))
    length = np.linalg.norm(edge, axis=-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = length.max(axis=-1) / length.min(axis=-1)
        sine = turn / (length * np.roll(length, -1, axis=-1))
        cost = np.maximum(ratio / 8., .03 / sine.min(axis=-1))
    positive = (turn.min(axis=-1) > 1e-10) & (length.min(axis=-1) > 1e-12)
    return np.where(positive & np.isfinite(cost), cost, np.inf)


def _cost_both(xy):
    stored = publication_coordinates(xy, 1., physical=True)
    return np.maximum(_cost(xy), _cost(stored))


def sparse_defects(seed, max_cells):
    """Preflight a whole mapped block before attempting its first repair."""
    seed.validate()
    if len(seed.quads) > max_cells:
        raise ValueError('Direct chart exceeds the cell budget')
    # This is a work and density budget for a speculative chart, never
    # a reason to reject the physical intersection.
    limit = min(16, len(seed.quads) // 20)
    bad = []
    for start in range(0, len(seed.quads), 1024):
        points = seed.xyz[seed.quads[start:start+1024], :2]
        bad.extend(start + np.flatnonzero(_cost_both(points) > 1.))
        if len(bad) > limit or len(seed.quads) + 4*len(bad) > max_cells:
            raise ValueError('Chart needs more than sparse local repair')
    return np.asarray(bad, dtype=np.intp)


class SparseRepairBudget:
    """One budget per speculative partition, shared by all seeds and blocks."""
    def __init__(self):
        self.remaining = 64

    def reserve(self, seed, max_cells):
        bad = sparse_defects(seed, max_cells)
        if len(bad) > self.remaining:
            raise ValueError('Early subdivision exhausted its local repair budget')
        self.remaining -= len(bad)
        return set(map(int, bad))

    def reserve_collars(self, seed, max_cells):
        """Limit full fixed-face repairs by measured work on the entire seed."""
        # Unlike a sparse inset, a full collar may split a short edge into
        # several rings. Do not start a grid that needs more than perimeter
        # work, or an extreme correction in either coordinate precision.
        if len(seed.quads) > max_cells:
            raise ValueError('Filled grid exceeds the cell budget')
        limit = min(self.remaining, len(seed.seams[0]))
        bad = []
        for start in range(0, len(seed.quads), 1024):
            costs = _cost_both(seed.xyz[seed.quads[start:start+1024], :2])
            bad.extend(start + np.flatnonzero(costs > 1.))
            if (costs.max() > 8. or len(bad) > limit
                    or len(seed.quads) + 4*len(bad) > max_cells):
                raise ValueError('Filled grid needs dense or extreme collar repair')
        self.remaining -= len(bad)
        return set(map(int, bad))


class _SparseCollars:
    """Preflight the whole grid before spending any full local repairs."""
    def __init__(self, budget):
        self.budget = budget

    def reserve_collars(self, seed, max_cells):
        bad = sparse_defects(seed, max_cells)
        if len(bad) and _cost_both(seed.xyz[seed.quads[bad], :2]).max() > 2.:
            raise ValueError('Grid needs an extreme local repair')
        if len(bad) > self.budget.remaining:
            raise ValueError('Source grid exhausted its shared repair budget')
        self.budget.remaining -= len(bad)
        return set(map(int, bad))


def shared_block_steps(builder, group, context, previous, *, repair_budget):
    """Speculative one-loop assembly. The original source atlas follows on failure."""
    from .source_reflex_atlas import build_steps
    return (yield from build_steps(builder, group, context, previous, shared_blocks=True))


def mixed_source_steps(builder, group, context, previous, *, repair_budget):
    from .source_reflex_atlas import build_steps
    return (yield from build_steps(builder, group, context, previous,
                                   collar_budget=_SparseCollars(repair_budget)))


def filled_steps(builder, group, context, previous, *, repair_budget):
    """Use source-normal cuts and full corrections on affordable grids only."""
    from .sampling import AnalyticalBoundarySampler
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
        spacing=builder.spacing, piecewise=builder.piecewise_sampling)
    sampled = yield from sampler.build_steps(group)
    return (yield from builder._filled_source_steps(group, context, sampled, 'early source cuts',
                                                    collar_budget=repair_budget))


def _certified_exterior(group):
    layout = group.physical_layout
    return (layout is not None and len(group.loops) == 1 and not group.loops[0].hole
            and getattr(layout, 'source_cycle_full_width_proof', None) is not None
            and not getattr(layout, 'extended_source_pool', None)
            and not getattr(layout, 'native_original_circle_fillets', ())
            and not getattr(layout, 'one_sided_source_preparation', False)
            and not getattr(layout, 'ordinary_source_pool_closures', ())
            and not getattr(layout, 'finite_scope_source_proof', None))


def early_policy(group, spacing):
    """Propose a partition for an already width-certified, sampled exterior."""
    from . import compound_chart_recovery
    from .reflex_cuts import ReflexCurbCuts

    layout = group.physical_layout
    if len(group.loops) > 1:
        if getattr(layout, 'one_sided_source_preparation', False):
            from .one_sided_charts import uneven_separator, existing_separator_steps
            return existing_separator_steps if uneven_separator(group) else None
        from .island_quad_charts import eligible, island_steps, uneven_single_island, existing_island_steps
        if uneven_single_island(group):
            return existing_island_steps
        return island_steps if eligible(group) else None
    if not _certified_exterior(group):
        return None
    xy = np.asarray(group.loops[0].xy)
    lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    # Long unsampled curb segments distort both the density comparison and
    # the principal axes. Leave those to the analytical sampler first.
    if (lengths.min() <= 1e-12 or lengths.max() > 2.*spacing
            or lengths.max() <= 8. * lengths.min()):
        return None
    compound = len(group.members) > 1 and bool(group.claims)
    if not ReflexCurbCuts.eligible(group):
        # A fan spanning more than two 8:1 grading steps is costly. Prefer
        # cross sections only when each local jump still fits two such steps.
        # Harder adjacent pairs can need a different boundary sampling phase.
        from .physical_hole_cuts import PhysicalHoleCuts
        if (compound and lengths.max() > 64.*lengths.min()
                and PhysicalHoleCuts.filled_eligible(group)):
            relative = lengths / np.roll(lengths, 1)
            jump = max(relative.max(), 1./relative.min())
            if 8. < jump <= 64.:
                return filled_steps
        return None
    if not compound and (len(group.members) != 1 or group.claims):
        return None
    local = xy - xy.mean(axis=0)
    axes = np.linalg.eigh(local.T @ local)[1]
    width, length = np.ptp(local @ axes, axis=0)
    if width <= 1e-7 or length >= max(6.*width, 8.*spacing):
        return None  # The ordinary selector already prioritizes long strips.
    # A compound needs room for at least three width-sized blocks before
    # preferring transverse cuts to cuts between concave curb runs.
    if length >= max((3. if compound else 2.) * width, 8.*spacing):
        return compound_chart_recovery.recover_longitudinal_steps
    if compound:
        return compound_chart_recovery.recover_steps
    return None


def _disk_alternative(group):
    """Cost signals for a single exterior after the other compact policies decline."""
    layout = group.physical_layout
    if layout is None or len(group.loops) != 1 or group.loops[0].hole:
        return ()
    xy = group.loops[0].xy
    if getattr(layout, 'one_sided_source_preparation', False):
        from .one_sided_charts import _uneven_rim, existing_disk_steps, limited_disk_steps
        if getattr(layout, 'provenance_rim_sampling', None):
            return ()
        return (limited_disk_steps, existing_disk_steps) if _uneven_rim(xy) else (limited_disk_steps,)
    if not _certified_exterior(group):
        return ()
    from .source_exterior_sampling import steep_contact, contact_disk_steps, outer_contact_pair
    if not group.claims:
        return (contact_disk_steps,) if outer_contact_pair(group) else ()
    return (contact_disk_steps,) if steep_contact(group) else ()


def graded_band_steps(builder, group, context, previous, *, repair_budget):
    """Space long internal cuts gradually at their two curb contacts."""
    chart = yield from builder._longitudinal_steps(group, context, previous, grade_cuts=True)
    chart.metadata['probe_band_heights'] = True
    return chart


def dense_band_steps(builder, group, context, previous, *, repair_budget):
    """Try the ordinary all-noses partition before fitting a large radial disk.

    The product's CollarTrial limits local grading. Passing the sparse seed
    budget here would change the ordinary recovery's block construction.
    """
    from .compound_chart_recovery import recover_longitudinal_steps
    return (yield from recover_longitudinal_steps(builder, group, context, previous))


def _dense_band(group, spacing):
    """Predict an expensive radial seed without relaxing the physical rim."""
    layout = group.physical_layout
    if (getattr(layout, 'mesh_strategy', None) != 'bands'
            or not getattr(layout, 'ordinary_complete_mouth_clearance', None)
            or len(layout.approaches) != 3 or len(group.members) != 1
            or group.claims or len(group.footprints) != 1
            or len(group.loops) != 1 or group.loops[0].hole
            or getattr(layout, 'source_cycle_full_width_proof', None) is not None
            or any(getattr(layout, key, None) for key in (
                'source_cycle_proofs', 'source_region_union', 'extended_source_pool',
                'native_original_circle_fillets', 'one_sided_source_preparation',
                'ordinary_source_pool_closures', 'finite_scope_source_proof',
                'finite_scope_ports', 'finite_free_pads'))):
        return False
    xy = group.loops[0].xy
    if len(xy) < 1024 or not np.isfinite(xy).all():
        return False
    lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    if lengths.min() <= 1e-12 or np.median(lengths) >= .35 * spacing:
        return False
    # Use the same principal frame as LongitudinalCuts. The actual cuts
    # still have to pass incidence, profile and full surface admission.
    local = xy - xy.mean(axis=0)
    width, length = np.ptp(local @ np.linalg.eigh(local.T @ local)[1], axis=0)
    return width > 1e-7 and length >= max(2.*width, 8.*spacing)


def _short_prefix_disk(group, spacing):
    """Cost gate for many small source chords on a compact three-way disk."""
    from .ordinary_source_prefix_atlas import eligible
    if (not _certified_exterior(group) or group.claims or len(group.members) != 1
            or len(getattr(group.physical_layout, 'approaches', ())) != 3
            or len(group.footprints) <= 1 or not eligible(group)):
        return False
    xy = group.loops[0].xy
    if not 32 <= len(xy) <= 512 or not np.isfinite(xy).all():
        return False
    lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    # A single radial seed has to absorb at least two 8:1 grading steps.
    # Reserve the trial for short chords and a genuinely dense boundary.
    return (1e-12 < lengths.min() < spacing / 128.
            and lengths.max() > 64. * lengths.min() and np.median(lengths) < spacing / 4.)


class CurbSamplingProbe:
    """Offer one split before fitting an oversampled single junction."""
    accepted = False
    samples = 0

    @staticmethod
    def eligible(group):
        return (group.physical_layout is None and not group.claims
                and len(group.members) == len(group.footprints) == len(group.loops) == 1
                and not group.loops[0].hole)

    def costly_rim(self, sampled):
        if self.samples:
            return False
        self.samples = len(sampled.loops[0].xy)
        return self.samples >= 1024

    def piecewise_reflex_steps(self, builder, group, context, previous, *, repair_budget):
        # This is a separate chart owned by the trial. Cap sampling itself,
        # before fitting any faces. The reflex partitioner checks the cuts
        # on the new curve samples, including contact and parity constraints.
        builder.piecewise_sampling = True
        result = yield from builder._reflex_steps(group, context, previous,
                                                 max_samples=self.samples // 4)
        result.metadata['piecewise_curb_sampling'] = dict(
            original_analytical_curves=True, incoming_profiles_unchanged=True,
            curve_tolerance=context.network.settings.curve_tolerance,
            cell_budget=builder.max_cells, ordinary_samples=self.samples,
            piecewise_samples=len(result.partition.group.loops[0].xy))
        return result


class PrefixFitProbe:
    """Offer one alternate construction before a large, distorted radial fit.

    The ordinary seed belongs to the suspended producer. Keep only scalar
    counts here so a rejected split can resume that exact fit.
    """
    def __init__(self):
        self.inspected = False
        self.accepted = False
        self.defects = 0
        self.cells = 0

    def costly(self, mesh):
        if self.inspected:
            return False
        self.inspected = True
        self.cells = len(mesh.quads)
        if self.cells < 2048:
            return False
        for start in range(0, self.cells, 1024):
            points = mesh.xyz[mesh.quads[start:start+1024], :2]
            edges = np.roll(points, -1, axis=1) - points
            squared = np.sum(edges * edges, axis=2)
            self.defects += int(np.count_nonzero(squared.max(1) > 64. * squared.min(1)))
        return 3 * self.defects >= self.cells


def split_prefix_steps(builder, group, context, previous, *, repair_budget):
    """Spend one fit on the first source normal that actually splits the disk."""
    from .ordinary_source_prefix_atlas import first_split_steps
    return (yield from first_split_steps(builder, group, context))


def early_candidates(group, spacing, policy, *, compact=False, source_heights=True):
    """Offer compact disks or single islands ahead of their existing layouts.

    Source-height products request compact selection explicitly. Standalone
    callers keep the sparse policy unless they opt in.
    """
    extra = ()
    if compact and source_heights and group is not None:
        if len(getattr(group, 'loops', ())) > 1:
            if (policy is None and len(group.loops) >= 3
                    and getattr(group.physical_layout, 'extended_source_pool', None)):
                from .source_pool_atlas import first_corridor_steps
                return (first_corridor_steps,)
            from .compact_region_islands import eligible, region_island_steps
            from .compact_region_islands import uneven_hole_ratio, uneven_hole_steps
            if policy is None and uneven_hole_ratio(group) is not None:
                return (uneven_hole_steps,)
            from . import dense_island
            if policy is None and dense_island.eligible(group, spacing):
                return (dense_island.dense_island_steps,)
            from .island_quad_charts import island_steps
            if (policy is None or policy is island_steps) and eligible(group):
                return (region_island_steps,) if policy is None else (region_island_steps, policy)
            from . import tapered_islands
            if policy is None and tapered_islands.eligible(group, spacing):
                return (tapered_islands.tapered_island_steps,)
            if policy is None and dense_island.dense_exterior(group, spacing):
                return (dense_island.dense_exterior_steps,)
            from .island_quad_charts import dense_inner_rim, inner_rim_steps
            if policy is None and dense_inner_rim(group):
                return (inner_rim_steps,)
        from .compound_chart_recovery import recover_steps
        from .compact_quad_charts import fan_eligible, compact_fan_steps
        if policy is None and len(getattr(group, 'loops', ())) == 1:
            from .angular_fans import eligible as angular_eligible, angular_fan_steps
            angular = angular_eligible(group, spacing)
            if _dense_band(group, spacing):
                from .longitudinal_cuts import LongitudinalCuts
                first = (angular_fan_steps,) if angular else ()
                if LongitudinalCuts.eligible(group, spacing):
                    first += (graded_band_steps,)
                return first + (dense_band_steps,)
            if angular:
                return (angular_fan_steps,)
        if ((policy is None or policy is recover_steps)
                and _certified_exterior(group)
                and fan_eligible(group, spacing, reflex=policy is recover_steps)):
            extra = (compact_fan_steps,)
            if policy is None and _elongated_prefix(group):
                from .compound_chart_recovery import assembled_longitudinal_steps
                extra += (assembled_longitudinal_steps,)
        if policy is None and len(getattr(group, 'loops', ())) == 1:
            if _short_prefix_disk(group, spacing):
                # This marker arms a probe on the following contact or
                # ordinary disk. Cheap radial fits keep their original path.
                return extra + (split_prefix_steps,) + (() if extra else _disk_alternative(group))
            if not extra:
                return _disk_alternative(group)
    if policy is None:
        return extra
    from .compound_chart_recovery import recover_longitudinal_steps
    if policy is recover_longitudinal_steps:
        from .level_bank_sampling import eligible, level_bank_steps
        if eligible(group):
            return level_bank_steps, policy
        if compact and source_heights and getattr(group.physical_layout, 'source_union_fallback', None):
            from .source_reflex_atlas import eligible as mixed_eligible
            from .compound_ports import CompoundPortPlanner
            if (_certified_exterior(group) and mixed_eligible(group)
                    and not CompoundPortPlanner.incomplete_ports(group)):
                return policy, shared_block_steps, mixed_source_steps
    if compact:
        from .island_quad_charts import existing_island_steps
        if policy is existing_island_steps:
            from .compact_island import compact_island_steps
            return compact_island_steps, policy
        from .compound_chart_recovery import recover_steps
        if policy is recover_steps:
            from .compact_quad_charts import eligible, compact_reflex_steps
            if eligible(group, spacing):
                return extra + (compact_reflex_steps, policy)
    return extra + (policy,)


def _elongated_prefix(group):
    from .ordinary_source_prefix_atlas import eligible, native_eligible
    from .compound_ports import CompoundPortPlanner
    if group.claims or len(group.members) != 1 or not eligible(group) or native_eligible(group):
        return False
    xy = np.asarray(group.loops[0].xy)
    local = xy - xy.mean(axis=0)
    width, length = np.ptp(local @ np.linalg.eigh(local.T @ local)[1], axis=0)
    return width > 1e-7 and length >= 4.*width and not CompoundPortPlanner.incomplete_ports(group)


def inset_cells(parents):
    """Return four internal XY points per parent, or decline the entire batch."""
    parents = np.asarray(parents, dtype=float)
    if (parents.ndim != 3 or parents.shape[1:] != (4, 2) or not 1 <= len(parents) <= 16
            or not np.isfinite(parents).all() or not np.isfinite(_cost(parents)).all()):
        raise ValueError('Insets need one to sixteen finite positive quads')
    origin = parents[:, :1]
    inner = _pattern_weights() @ (parents-origin)[:, None] + origin[:, None]
    points = np.concatenate((np.broadcast_to(parents[:, None], inner.shape), inner), axis=2)
    costs = _cost_both(points[:, :, _PATCH]).max(axis=-1)
    best = costs.argmin(axis=1)
    rows = np.arange(len(parents))
    if (costs[rows, best] > 1.).any():
        raise ValueError('No five-quad pattern meets the shape limits in both precisions')
    return inner[rows, best], best


def _replace(seed, bad):
    if not len(bad):
        return seed, []
    parents = seed.quads[bad]
    inner, choices = inset_cells(seed.xyz[parents, :2])
    xyz = np.zeros((len(seed.xyz) + 4*len(bad), 3))
    xyz[:len(seed.xyz)] = seed.xyz
    xyz[len(seed.xyz):, :2] = inner.reshape(-1, 2)
    ids = np.arange(len(seed.xyz), len(xyz), dtype=np.int32).reshape(-1, 4)
    patch = np.column_stack((parents, ids))[:, _PATCH]
    # Keep every untouched face intact and every rim index in place.
    faces = np.vstack((np.delete(seed.quads, bad, axis=0), patch.reshape(-1, 4)))
    details = [dict(face=int(i), pattern=int(p), quads=5) for i, p in zip(bad, choices)]
    return Mesh(xyz, faces, seed.material, dict(seed.seams)), details


def inset_physical_faces(mesh, faces, max_cells):
    """Refine a few fixed corners before UV assignment, carrying physical Z."""
    if mesh.uv_layers or len(mesh.quads) + 4*len(faces) > max_cells:
        raise ValueError('Physical insets require an untextured chart within its cell budget')
    result, choices = _replace(mesh, faces)
    if choices:
        weights = _pattern_weights()[[item['pattern'] for item in choices]]
        parent_z = mesh.xyz[mesh.quads[faces], 2:3]
        result.xyz[len(mesh.xyz):, 2] = (weights @ parent_z).ravel()
    return result, choices


def direct_leaf_steps(boundary, patterns, *, max_cells=50000):
    """Probe an already partitioned simple disk. Defer on a miss.

    This routine is deliberately limited to planar, untextured seed meshes
    created here. An owner still has to assemble and certify the final surface.
    """
    rim = np.asarray(boundary, dtype=float)
    if (rim.ndim != 2 or rim.shape[1] != 2 or len(rim) < 4 or len(rim) % 2
            or not np.isfinite(rim).all() or type(max_cells) is not int
            or max_cells < len(rim)//2 - 1):
        raise ValueError('Direct leaf needs an even, finite rim within budget')
    chart = FourSidedQuadChart(patterns, max_cells=max_cells, max_candidates=6)
    options = yield from chart.corners_steps(rim)
    # Prefer a complete unmodified seed over subdividing an earlier candidate.
    first = None
    for _, corners in options[:chart.max_candidates]:
        yield
        try:
            seed, counts = chart.map(rim, corners)
            bad = sparse_defects(seed, max_cells)
            if len(bad) and first is not None:
                continue
            mesh, repairs = _replace(seed, bad)
            physical = quality(mesh)
            stored = quality(mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True)))
        except ValueError:
            continue
        if not chart.accepted(physical) or not chart.accepted(stored):
            continue
        if not np.array_equal(mesh.xyz[:len(rim), :2], rim):
            raise ValueError('Direct leaf changed a rim point')
        first = ChartResult(mesh, dict(construction='direct four-sided grid with sparse five-quad insets',
            quality=physical, stored_quality=stored, atlas_corners=corners, rim_intervals=counts,
            local_collars=repairs, boundary_first=True, exact_physical_rim=True, all_direct_quads=True))
        if not repairs:
            break
    if first is None:
        raise ValueError('No direct grid within the sparse repair budget')
    return first
