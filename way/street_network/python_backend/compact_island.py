"""Bounded direct quads for one certified island with uneven exterior samples.

The candidate owns no source data. Failure at any stage lets the product
builder retry the existing island policies with the original input.
"""
import numpy as np

from . import compact_quad_charts as compact
from . import fixed_rim_quad_repair as repair
from . import island_quad_charts as islands
from .conforming_boundary_refinement import refine_steps
from .hole_banded_chart import build_banded_hole_steps
from .hole_rim_refinement import grade_hole_mesh_steps
from .local_quad_grading import _bad, _collars, _fixed_rim
from .longitudinal_cuts import even_sided_partition
from .mesh import Mesh
from .partition import CompoundChartResult, CompoundPartitioner
from .physical_hole_cuts import PhysicalHoleCuts
from .source_strip_containment import StripProofCache, certify_steps
from .updates import numerical_time_slices


# The three-ring pass uses the same diagonal blocks as global redistribution.
# The coupled least-squares fit needs a smaller active set per iteration.
_MAX_DISTRIBUTION = 8192
_MAX_FIT = 4096
_MAX_SPLITS = 512
_CORNERS = {(0., 0.): 0, (1., 0.): 1, (1., 1.): 2, (0., 1.): 3}


def _incident_patch(faces, free, limit):
    # Every affected face participates, even one touching a movable vertex
    # only at a diagonal. All vertices shared with omitted faces stay fixed.
    touched = free[faces].any(axis=1)
    if not 0 < np.count_nonzero(touched) <= limit:
        raise ValueError('Island fit needs a nonempty bounded local patch')
    ids, inverse = np.unique(faces[touched], return_inverse=True)
    return ids, inverse.reshape(-1, 4), np.flatnonzero(~free[ids])


def _fit_steps(mesh, limit, repair_budget, *, retry_ring=False, rounding=False):
    fixed = _fixed_rim(mesh, limit)
    faces = mesh.quads
    conflicts = repair._conflicting_nodes(mesh)
    marked = np.flatnonzero(np.isin(faces, conflicts).any(axis=1))
    if len(marked) > repair_budget.remaining or len(faces) + 4*len(marked) > limit:
        raise ValueError('Island rim needs too many local collars')
    xy = mesh.xyz[:, :2]
    if len(marked):
        repair_budget.remaining -= len(marked)
        xy, faces = _collars(xy, faces, marked)
    bad = _bad(xy, faces, ratio=7.85, sine=.045)
    free = np.zeros(len(xy), bool)
    free[faces[bad]] = True
    free[fixed] = False
    first = None
    for attempt in range(1 + int(retry_ring)):
        if attempt:
            # Restart from the post-collar seed. Charge the collars only once.
            free[faces[free[faces].any(axis=1)]] = True
            free[fixed] = False
            if free.sum() == first['free']:
                break
            yield
        result, details = yield from _fit_free_steps(mesh, xy, faces, free, len(marked), bad)
        if not np.array_equal(result.xyz[fixed], mesh.xyz[fixed]):
            raise ValueError('Local fit moved a fixed boundary')
        checks = islands._shape(result)
        if rounding and islands._qualified(checks[:1]) and not islands._qualified(checks):
            from .mesh import publication_coordinates
            stored = result.with_positions(publication_coordinates(result.xyz, 1., physical=True))
            try:
                candidate, physical, published = yield from repair.correct_publication_rounding(result, stored, limit)
            except ValueError:
                pass
            else:
                if not np.array_equal(candidate.xyz[fixed], mesh.xyz[fixed]):
                    raise ValueError('Storage correction moved an island boundary')
                result, checks = candidate, (physical, published)
                details['corrected_publication_rounding'] = True
        if islands._qualified(checks):
            if first is not None:
                details['narrow_attempt'] = first
            return result, details
        first = details
    raise ValueError('Local island fit failed the fixed boundary or shape checks')


def _fit_free_steps(mesh, xy, faces, free, collars, bad):
    details = dict(collars=collars, marked=int(bad.sum()), free=int(free.sum()),
                   patch_faces=0, iterations=0)
    xyz = np.column_stack((xy, np.full(len(xy), mesh.xyz[0, 2])))
    if free.any():
        ids, local, pins = _incident_patch(faces, free, _MAX_FIT)
        fit, steps = yield from numerical_time_slices(repair.fit_patch_steps(xy[ids], local, pins))
        xyz[ids, :2] = fit
        details.update(patch_faces=len(local), iterations=steps)
    result = Mesh(xyz, faces, mesh.material, dict(mesh.seams))
    return result, details


def _node_key(q, face, index, u, v):
    if v == 0.:
        side, t = 0, u
    elif u == 1.:
        side, t = 1, v
    elif v == 1.:
        side, t = 2, 1. - u
    elif u == 0.:
        side, t = 3, 1. - v
    else:
        return face, index
    a, b = q[side], q[(side+1) % 4]
    # The only nontrivial edge template has exactly two inner points.
    return min(a, b), max(a, b), round(3 * (t if a < b else 1.-t))


def _split_steps(mesh, patterns, spacing, limit):
    """Split only long interior edges. Retain all source vertex and seam IDs."""
    fixed = _fixed_rim(mesh, limit)
    faces = mesh.quads
    following = np.roll(faces, -1, axis=1)
    edges = np.stack((faces, following), axis=2)
    long = np.linalg.norm(mesh.xyz[faces, :2]-mesh.xyz[following, :2], axis=2) > 2.*spacing
    keys = np.sort(edges[long], axis=1)
    unique, counts = np.unique(keys, axis=0, return_counts=True)
    selected = unique[counts == 2]
    if not len(selected):
        return mesh, dict(split_edges=0)
    if len(selected) > _MAX_SPLITS:
        raise ValueError('Too many long internal island edges')
    split = set(map(tuple, selected))
    changed, patches = [], []
    total = len(faces)
    for at, i in enumerate(np.flatnonzero(long.any(axis=1))):
        if at % 64 == 0:
            yield
        sides = tuple(3 if (min(a, b), max(a, b)) in split else 1 for a, b in edges[i])
        if 3 not in sides:
            continue
        pattern = patterns.quad(*sides)
        total += len(pattern.quads) - 1
        if total > limit:
            raise ValueError('Long-edge templates exceed the island cell budget')
        changed.append(i)
        patches.append(pattern)

    lookup, points, quads = {}, [], []
    for at, (i, pattern) in enumerate(zip(changed, patches)):
        if at % 32 == 0:
            yield
        q = faces[i]
        p = mesh.xyz[q]
        mapping = []
        for j, (u, v) in enumerate(pattern.uv):
            if (u, v) in _CORNERS:
                mapping.append(q[_CORNERS[u, v]])
                continue
            key = _node_key(q, i, j, u, v)
            if key not in lookup:
                lookup[key] = len(mesh.xyz) + len(points)
                points.append((1.-u)*(1.-v)*p[0] + u*(1.-v)*p[1] + u*v*p[2] + (1.-u)*v*p[3])
            mapping.append(lookup[key])
        quads.extend(np.asarray(mapping)[pattern.quads])
    result = Mesh(np.vstack((mesh.xyz, points)), np.vstack((np.delete(faces, changed, axis=0), quads)),
                  mesh.material, dict(mesh.seams))
    result.validate()
    free = np.arange(len(result.xyz)) >= len(mesh.xyz)
    for _ in range(3):
        free[result.quads[free[result.quads].any(axis=1)]] = True
        free[fixed] = False
    ids, local, pins = _incident_patch(result.quads, free, _MAX_DISTRIBUTION)
    patch = Mesh(result.xyz[ids], local, mesh.material, {0: pins})
    moved, steps = yield from compact._distribute_steps(patch, spacing)
    result.xyz[ids] = moved.xyz
    return result, dict(split_edges=len(split), changed_faces=len(changed), patch_faces=len(local),
                        steps=steps, added_quads=total-len(faces))


def _pavement_steps(seed, boundaries, parent, limit, repair_budget):
    mesh = seed
    passes = []
    for _ in range(6):
        mesh, steps = yield from compact._distribute_steps(mesh, parent.spacing)
        mesh, rotations = compact._rotate_pairs(mesh)
        passes.append(dict(steps=steps, rotations=rotations))
        yield
    mesh, fit = yield from _fit_steps(mesh, limit, repair_budget)
    mesh, split = yield from _split_steps(mesh, parent.patterns, parent.spacing, limit)
    if not islands._qualified(islands._shape(mesh)):
        mesh, split['fit'] = yield from _fit_steps(mesh, limit, repair_budget)
    compact._check_region(mesh, boundaries, limit)
    return mesh, dict(seed_quads=len(seed.quads), passes=passes, fit=fit, split=split)


def _attach_steps(mesh, refs, group, parent, limit):
    """Add only samples of the existing island chords and share them exactly."""
    mesh, refs, grading, _ = yield from grade_hole_mesh_steps(
        mesh, refs, group, parent.patterns, max_cells=limit)
    rim = mesh.xyz[mesh.seams[1][::-1], :2]
    available = min(parent.max_cells - len(mesh.quads), 8192)
    if available < max(4, len(rim)//2 - 1):
        raise ValueError('Insufficient cell budget for the island')
    disk = yield from build_banded_hole_steps(parent.patterns, rim, parent.spacing, available,
                                              min(100, parent.quality_iterations))
    refinement = None
    prescribed = disk.mesh.xyz[disk.mesh.seams[0], :2]
    if disk.metadata['added_boundary_samples']:
        mesh, refs, _, refinement = yield from refine_steps(
            mesh, refs, group, parent.patterns, {1: prescribed},
            max_cells=min(limit, parent.max_cells-len(disk.mesh.quads)))
    expected = mesh.xyz[mesh.seams[1][::-1], :2]
    starts = np.flatnonzero(np.all(prescribed == expected[0], axis=1))
    if len(starts) != 1:
        raise ValueError('Banded island lost its shared seam')
    ids = np.roll(disk.mesh.seams[0], -int(starts[0]))
    if (not np.array_equal(disk.mesh.xyz[ids, :2], expected)
            or set(refs) != set(np.concatenate(list(mesh.seams.values())))):
        raise ValueError('Banded island lost its shared vertices or boundary references')
    disk.mesh.seams[0] = ids
    return mesh, refs, disk, grading, refinement


def compact_island_steps(parent, group, context, previous, *, repair_budget):
    """One bounded attempt. Ordinary profile, height and publication checks follow."""
    if not PhysicalHoleCuts.eligible(group):
        raise ValueError('Compact island requires a physical hole')
    sampled = yield from islands.sampled_island_steps(parent, group, context)
    sources = {claim.section_id for claim in group.claims}
    cache = StripProofCache()
    original = yield from certify_steps(context, group, sources, proof_cache=cache)
    policy = PhysicalHoleCuts(spacing=parent.spacing, source_corridors=True, existing_vertices=True)
    cuts = yield from policy.cuts_steps(sampled, context)
    partitioner = CompoundPartitioner(policy=policy, require_visibility=False)
    part = yield from partitioner.build_steps(sampled, context, prepared_cuts=cuts)
    part = even_sided_partition(part, max_nodes=partitioner.max_nodes)
    if len(part.blocks) > islands._MAX_BLOCKS:
        raise ValueError('Too many direct island blocks')
    limit = min(islands._MAX_PAVEMENT, parent.max_cells)
    seed, samples, refs, boundaries, reports = yield from compact._assemble_steps(
        parent, part, limit, radial_only=True)
    if len(boundaries) != 2:
        raise ValueError('Compact island partition changed its physical loops')
    mesh, layout = yield from _pavement_steps(seed, boundaries, parent, limit, repair_budget)
    mesh, refs, disk, grading, refinement = yield from _attach_steps(mesh, refs, part.group, parent, limit)
    # The band audit and conforming refinement check each new island chord.
    # Check the final union against the original exterior and shared island.
    compact._check_region(mesh, (boundaries[0], disk.mesh.xyz[disk.mesh.seams[0][::-1], :2]), limit)
    checks = islands._shape(mesh)
    total = len(mesh.quads) + len(disk.mesh.quads)
    if not islands._qualified(checks) or total > parent.max_cells:
        raise ValueError('Compact island fails final quality or cell budget')
    proof = yield from certify_steps(context, part.group, sources, proof_cache=cache)
    return CompoundChartResult(mesh, {1: disk}, part, samples, refs, dict(
        planar_only=True, members=[k.text() for k in group.members], blocks=reports,
        quality=checks[0], stored_quality=checks[1], total_quads=total, holes=1,
        area_error=part.area_error, chart_policy='CompactSingleIsland', physical_hole_partition=True,
        source_corridors=True, existing_cut_vertices=True, initial_chart_failures=previous,
        source_width_visibility=proof, original_width_proof=original, compact_layout=layout,
        separator_rim_refinement=grading, prescribed_hole_refinement=refinement,
        construction='Fixed source rims, radial layers, local quad repair and banded grass'))
