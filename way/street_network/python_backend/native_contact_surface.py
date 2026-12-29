"""Mesh a reentrant contact between two complete low curbs in a certified road pool."""
from dataclasses import replace

import numpy as np

from .bank_tip_rings import refine
from .compound_surfaces import CompoundSurface
from .conditions import BoundaryConditions
from .cycle_dimensional_retry import certify_layout_steps
from .drainage import BoundaryDrainage
from .entrance_height_recovery import entrance_slabs
from .entrance_row_alignment import repair
from .junction_bank_transitions import certify_body_domains
from .longitudinal_cuts import even_sided_partition
from .mesh import publication_coordinates
from .native_bank_contact import contact
from .partition import CompoundPartitioner
from .sampling import AnalyticalBoundarySampler
from .slope_projection import SlopeProjection, corner_matrices
from .source_body_heights import prepare_steps
from .source_body_references import BodyGuideLimits
from .source_curb_conditions import SourceAnchorConflict, SourceCurbConditions
from .source_curb_sectors import CoreDeferral, build_steps as sector_steps, check_mesh_steps
from .source_reflex_atlas import SourceReflexCuts
from .surface_fields import BoundaryJetField


def solve_steps(mesh, body, boundary, tip, stencil, limit, join, budget):
    mesh = body.seed.with_positions(body.seed.xyz.copy())
    rim = body.physical_fixed
    fixed = rim.copy()
    fixed[body.core_nodes] = True
    height = mesh.xyz[tip, 2]
    if np.any(mesh.xyz[stencil[fixed[stencil]], 2] != height):
        raise ValueError('Contact tangent would displace an original source height')
    mesh.xyz[stencil, 2] = height
    fixed[stencil] = True
    original = mesh.xyz[fixed, 2].copy()
    slabs = entrance_slabs(mesh, rim, [boundary], .95 * join)
    low = np.full(len(mesh.xyz), boundary.datum)
    high = np.full(len(mesh.xyz), boundary.ceiling)
    for row, weights in zip(slabs.vertices, slabs.coefficients):
        free = ~fixed[row] & (weights != 0.)
        value = weights[~free] @ mesh.xyz[row[~free], 2]
        if free.sum() == 1:
            node, = row[free]
            weight, = weights[free]
            a, b = sorted(((-.95*join-value)/weight, (.95*join-value)/weight))
            low[node], high[node] = max(low[node], a), min(high[node], b)
        elif not np.any(free) and abs(value) > join:
            raise ValueError('Fixed entrance exceeds the longitudinal slope limit')
    if np.any(low > high):
        raise ValueError('Adjacent entrance planes have incompatible height bounds')
    mesh.xyz[~fixed, 2] = np.clip(mesh.xyz[~fixed, 2], low[~fixed], high[~fixed])
    drain = BoundaryDrainage()
    floors = np.full(len(mesh.xyz), boundary.datum)
    projector = SlopeProjection(max_cells=budget)
    for _ in range(8):
        mesh, _ = yield from projector.solve_steps(mesh, fixed, datum=boundary.datum,
            ceiling=boundary.ceiling, maximum_slope=.957*limit, feasibility_slope=limit,
            minimum_heights=floors, height_slabs=slabs)
        filled, report = drain.fill(mesh, rim)
        if report['maximum_fill'] <= 1e-6:
            break
        z = mesh.xyz[:, 2].copy()
        if np.any(filled[fixed] > z[fixed] + 1e-8):
            filled, _ = drain.fill_preserving(mesh, rim, fixed)
            mesh.xyz[:, 2] = filled
        raised = ~fixed & (filled > z + 1e-10)
        floors[raised] = np.maximum(floors[raised], filled[raised])
    else:
        raise ValueError('Contact pavement drainage exceeds the iteration budget')
    if not np.array_equal(mesh.xyz[fixed, 2], original):
        raise ValueError('Contact height fitting displaced a fixed source height')
    return mesh


def build_steps(builder, group, context):
    """Return None while the ordinary construction still applies."""
    if len(group.loops) != 1 or group.loops[0].hole:
        return None
    settings = context.network.settings
    sampler = AnalyticalBoundarySampler(tolerance=settings.curve_tolerance, spacing=settings.spacing)
    group = sampler.build(group)
    loop, = group.loops
    raw = BoundaryConditions().build(group, loop, {p.region.owner:p.layout for p in group.footprints})
    incoming = max(float(np.linalg.norm(raw.gradients[list(p.vertices)], axis=1).max()) for p in raw.ports)
    retained = builder.retained_crossfall(group, context)
    limit = max(builder.maximum_slope, builder.slope_margin * max(incoming, retained))
    resolver = SourceCurbConditions(context, group, maximum_slope=limit)
    try:
        yield from resolver.apply_steps(loop, raw)
    except SourceAnchorConflict as error:
        if getattr(error, 'join', None) is None:
            return None
        try:
            updates, tip = contact(resolver, loop.spans, loop.xy, raw.rules, error)
        except ValueError:
            return None
    else:
        return None
    resolver.cache.update(updates)
    resolver.transitions.extend(dict(policy='COMMON_TANGENT_AT_NATIVE_BANK_TIP', **a) for a in tip['arms'])
    boundary = yield from resolver.apply_steps(loop, raw)
    group.physical_layout.source_cycle_full_width_proof = yield from certify_layout_steps(
        context, group, {claim.section_id for claim in group.claims})
    partitioner = CompoundPartitioner(policy=SourceReflexCuts(spacing=settings.spacing,
        source_corridors=True, allow_filled=True), require_visibility=False)
    partition = even_sided_partition(partitioner.build(group, context), max_nodes=partitioner.max_nodes)
    return (yield from _contact_chart_steps(builder, context, group, partition, boundary, tip,
                                             incoming, retained, limit))


def _contact_chart_steps(builder, context, group, partition, boundary, tip, incoming, retained, limit):
    trial = CoreDeferral()
    try:
        return (yield from _finish_steps(builder, context, group, partition, boundary, tip,
                                         incoming, retained, limit, trial))
    except ValueError:
        if not trial.count:
            raise
    # Exit the exception handler before allocating a second mesh. Repeat
    # the complete original search once, even for late height failures.
    yield
    return (yield from _finish_steps(builder, context, group, partition, boundary, tip,
                                     incoming, retained, limit, None))


def _finish_steps(builder, context, group, partition, boundary, tip, incoming, retained, limit, trial):
    settings = context.network.settings
    loop, = group.loops
    budget = min(50000, builder.max_cells)
    chart = yield from sector_steps(context, partition, budget, trial=trial)
    if trial is not None and trial.count:
        chart.metadata['deferred_cores'] = trial.count
    mesh, alignment = repair(chart.mesh, boundary, builder.maximum_join_slope)
    node, = np.flatnonzero(np.all(mesh.xyz[:, :2] == tip['xy'], axis=1))
    radius = .5 * min(a['curb_length'] for a in tip['arms'])
    mesh, refs, stencil, rings = refine(mesh, node, radius, chart.boundary_refs, loop)
    if len(mesh.quads) > budget:
        raise ValueError('Contact refinement exceeds the pavement budget')
    chart = replace(chart, mesh=mesh, boundary_refs=refs)
    mesh = mesh.with_positions(mesh.xyz.copy())
    field = yield from BoundaryJetField.build_steps([boundary])
    mesh.xyz[:, 2] = yield from field.evaluate_steps(mesh.xyz[:, :2])
    for i, ref in refs.items():
        mesh.xyz[i, 2] = boundary.edge_samples(ref.edge, ref.fraction)[1]
    body = yield from prepare_steps(context, group, mesh, refs, limits=BodyGuideLimits(maximum_mesh_cells=budget))
    certify_body_domains(body, [boundary])
    mesh = yield from solve_steps(mesh, body, boundary, node, np.asarray(stencil), limit, builder.maximum_join_slope, budget)
    query = body.physical_field(mesh, datum=field.datum, ceiling=field.ceiling)
    query.metadata = dict(field.metadata, **query.metadata)
    _, checks = yield from check_mesh_steps(mesh)
    touch = np.flatnonzero(np.any(mesh.quads==node, axis=1))
    corners = np.argmax(mesh.quads[touch]==node, axis=1)
    for xyz in (mesh.xyz, publication_coordinates(mesh.xyz, 1., physical=True)):
        yield
        final = mesh.with_positions(xyz)
        gradients = np.einsum('fij,fj->fi',corner_matrices(final)[touch,corners],xyz[mesh.quads[touch],2])
        _, drainage = BoundaryDrainage().fill(final, body.physical_fixed)
        if (np.linalg.norm(gradients,axis=1).max() > 1e-12 or drainage['maximum_fill'] > 1e-6
                or final.quad_slopes().max() > limit+1e-8):
            raise ValueError('Contact failed its final tangent, drainage or surface slope check')
        mapped = replace(boundary, xy=boundary.xy if xyz is mesh.xyz else publication_coordinates(boundary.xy,1.,physical=True))
        for at_corners in (True,False):
            slabs = entrance_slabs(final, body.physical_fixed, [mapped], builder.maximum_join_slope, at_corners=at_corners)
            if slabs.violation(xyz[:,2]) > 1e-10:
                raise ValueError('Contact surface exceeds the original entrance grade')
    output = mesh
    if settings.exaggeration != 1.:
        output = mesh.with_positions(mesh.xyz.copy())
        output.xyz[:,2] = field.datum + settings.exaggeration*(mesh.xyz[:,2]-field.datum)
        output.validate()
    metadata = dict(construction='certified native curb contact', quality=checks[0],
        planar_chart=chart.metadata, physical_slopes=mesh.slope_statistics(), measured_slope_limit=limit,
        datum=field.datum, ceiling=field.ceiling, maximum_incoming_slope=incoming,
        maximum_retained_crossfall=retained, source_height_conditions=True, total_quads=len(mesh.quads),
        source_bank_transitions=list(boundary.source_transitions), source_body_heights=dict(preparation=body.ledger),
        entrance_alignment=alignment, contact_rings=rings, publication_roundoff=checks[1])
    return CompoundSurface(output, {}, chart, query, refs, metadata, mesh, {}, {}, (boundary,))
