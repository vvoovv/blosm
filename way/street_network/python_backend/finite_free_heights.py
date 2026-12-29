"""Physical height reconciliation only for a new typed finite free closure."""
from dataclasses import replace
import numpy as np

from .fixed_grass_heights import boundary_mask, reconcile as _reconcile


def reconcile(mesh, *, datum, ceiling, exaggeration=1., physical_mesh=None,
              max_cells=50000):
    return _reconcile(mesh, datum=datum, ceiling=ceiling, exaggeration=exaggeration,
        physical_mesh=physical_mesh, max_cells=max_cells,
        policy='fixed_boundary_finite_free_grass')


def physical_separator(context, plan):
    """Rebuild the same finite plan in a temporary original-physical view."""
    from .bundle_partial_caps import dependencies
    from .bundle_merged_plan import physical_context
    from .bundle_caps import finite_plan
    sections = set(plan.bundle.sections) | dependencies(context.network, plan.bundle)
    sites = tuple(site.key for site in context.network.intersections
                  if any(end.section_id in sections for end in site.ends))
    physical = physical_context(context, required_owners=sites)
    candidate = finite_plan(physical, plan.bundle)
    if (candidate is None or type(candidate) is not type(plan)
            or candidate.margin_factor != plan.margin_factor):
        raise ValueError('Finite free physical reconstruction changed its accepted finite plan')
    part = candidate.separator(physical)
    if 'finite_free_reconciliation' not in part.metadata:
        raise ValueError('Finite free physical reconstruction lost its typed closure')
    return part.mesh


def _on_physical_chart(display, physical, datum, scale):
    """Retain the actual display curb even if a flat view chose another interior grid."""
    from .fixed_grass_heights import boundary_edges
    if np.array_equal(display.quads, physical.quads) and np.array_equal(display.xyz[:, :2], physical.xyz[:, :2]):
        return display
    def topology(mesh):
        edges = boundary_edges(mesh)
        xyz = mesh.xyz
        boundary = {tuple(sorted((tuple(a[:2]), tuple(b[:2])))) for a, b in xyz[edges]}
        if len(boundary) != len(edges):
            raise ValueError('Finite separator has ambiguous coincident exterior edges')
        return boundary, np.unique(edges)
    display_edges, original = topology(display)
    physical_edges, fixed = topology(physical)
    if physical_edges != display_edges:
        raise ValueError('Physical finite separator changed a whole published boundary edge')
    heights = {}
    for x, y, z in display.xyz[original]:
        if heights.setdefault((x, y), z) != z:
            raise ValueError('Coincident finite separator boundary vertices disagree in height')
    xyz = physical.xyz.copy()
    xyz[:, 2] = datum + scale * (xyz[:, 2] - datum)
    xyz[fixed, 2] = [heights[tuple(p)] for p in xyz[fixed, :2]]
    return physical.with_positions(xyz)


def reconcile_separated(context, bundle, part, shared_caps):
    """Apply the same physical slope and drainage contract to junction-owned runs."""
    from .adjoining_separators import candidates, prepare
    from .bundle_compounds import CompoundBundleBuilder
    from .bundle_merged_plan import physical_context
    from .bundle_regions import continuation_sections
    from .model import Key
    scale = context.network.settings.exaggeration
    profile = context[Key('profile', bundle.sections[0])]
    original, physical = part.mesh, None
    metadata = part.metadata
    if scale != 1.:
        sections = set(bundle.sections) | continuation_sections(context.network, bundle)
        sites = {j.key for j in context.network.intersections if any(e.section_id in sections for e in j.ends)}
        source = physical_context(context, required_owners=sites)
        caps = {}
        if shared_caps:
            for a, b in candidates(context.network):
                if bundle.id in (a.bundle.id, b.bundle.id):
                    caps.update(prepare(source, a, b))
            if caps.keys() != shared_caps.keys():
                raise ValueError('Physical reconstruction changed the adjoining median ownership')
        rebuilt = CompoundBundleBuilder.raw_surface(source, bundle, shared_caps=caps)
        if rebuilt is None or rebuilt.metadata.get('cap_continuations') != part.metadata['cap_continuations']:
            raise ValueError('Physical finite separator changed its source curb continuations')
        physical = rebuilt.mesh
        original = _on_physical_chart(original, physical, profile.datum, scale)
        metadata = rebuilt.metadata
    mesh, query, physical, report = reconcile(original, datum=profile.datum, ceiling=profile.datum + profile.rise,
                                               exaggeration=scale, physical_mesh=physical)
    key = Key('bundle_plan', bundle.id)
    # Preparation works on a shallow copy of accepted products. Replace the
    # plan in this update so a later failure cannot mutate the accepted query.
    context.products[key] = replace(context[key], _finite_free_query=query, _finite_free_physical=physical)
    return replace(part, mesh=mesh, metadata=dict(metadata, quality=mesh.validate(),
        physical_slopes=physical.slope_statistics(), finite_free_reconciliation=report))
