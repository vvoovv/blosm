"""Physical heights and exact shared edges for long medians with rounded ends."""
import numpy as np

from .bundles import BundleProvider, Member, _join
from .drainage import BoundaryDrainage
from .fixed_grass_heights import boundary_mask, reconcile
from .median_terminals import graded_body_panels, terminal_panels
from .mesh import Assembler, Mesh
from .model import Key
from .profiles import plateau_extension
from .providers import Part
from .publication_slopes import PublicationSlopeGuard
from .separator_panels import body_sections, certify_panels


def has_large_terminal_jump(members, caps, spacing):
    if not all(cap is not None and cap.attached for cap in caps):
        return False
    bank = members[0].rim
    if not 64*spacing < np.linalg.norm(bank[-1,:2]-bank[0,:2]) <= 8192*spacing:
        return False
    for cap in caps:
        edges = np.linalg.norm(np.diff(cap.rim[:,:2], axis=0), axis=1)
        if np.any(np.maximum(edges[1:], edges[:-1]) > 64*np.minimum(edges[1:], edges[:-1])):
            return True
    return False


def physical_inputs(context, bundle, members, caps, compound):
    """Re-read original road and junction profiles, retaining the same source run."""
    from .adjoining_separators import candidates, prepare
    from .bundle_compounds import CompoundBundleBuilder
    from .bundle_merged_plan import physical_context
    from .bundle_regions import continuation_sections
    sections = set(bundle.sections) | continuation_sections(context.network, bundle)
    sites = {site.key for site in context.network.intersections
             if any(end.section_id in sections for end in site.ends)}
    source = physical_context(context, required_owners=sites)
    shared = {}
    if any(cap.continuation and 'adjacent_bundle' in cap.continuation for cap in caps):
        for first, second in candidates(context.network):
            if bundle.id in (first.bundle.id, second.bundle.id):
                shared.update(prepare(source, first, second))
    if compound:
        runs = [CompoundBundleBuilder.runs(source, member, role)
                for role, member in enumerate(bundle.members)]
        def matches(run, role):
            return (run.member.ends == members[role].ends
                    and np.array_equal(run.member.rim[:, :2], members[role].rim[:, :2]))
        direct = [[r for r in rows if matches(r, role)] for role, rows in enumerate(runs)]
        if all(len(rows) == 1 for rows in direct):
            originals = [rows[0] for rows in direct]
        else:
            # One side may continue along a declared transverse Street.
            pairs, _ = CompoundBundleBuilder.regions(source, bundle, runs)
            matching = [pair for pair in pairs if all(matches(r, role) for role, r in enumerate(pair))]
            if len(matching) != 1:
                raise ValueError('Rounded median needs one matching original physical region')
            originals = matching[0]
        source_caps = CompoundBundleBuilder.caps(source, *originals, shared, bundle=bundle)
        source_members = [r.member for r in originals]
    else:
        source_members = [Member.build(source, member, role) for role, member in enumerate(bundle.members)]
        source_caps = [shared.get(tuple(m.ends[end] for m in source_members)) or
                       BundleProvider.cap(source, *source_members, end) for end in (0, 1)]
    for displayed, original in zip((*members, *caps), (*source_members, *source_caps)):
        if original is None or not np.array_equal(displayed.rim[:, :2], original.rim[:, :2]):
            raise ValueError('Physical median reconstruction changed an original boundary edge')
    return source, source_members, source_caps


def rounded_heights(mesh, boundary, display_boundary, datum, rise, scale):
    from .updates import drain_steps
    return drain_steps(height_steps(mesh, boundary, display_boundary, datum, rise, scale))


def height_steps(mesh, boundary, display_boundary, datum, rise, scale, *, prepare=None):
    fixed = boundary_mask(mesh)
    crown = datum + rise
    heights = {tuple(p[:2]): p[2] for p in boundary}
    mesh.xyz[:, 2], _ = plateau_extension(mesh.xyz[:, :2], boundary, datum, rise)
    mesh.xyz[fixed, 2] = [heights[tuple(p)] for p in mesh.xyz[fixed, :2]]
    # Reconcile only the varying terminal regions and two rings of surrounding
    # faces. Their complete artificial outlets must already lie at the crown.
    active = (mesh.xyz[mesh.quads, 2] < crown-1e-12).any(axis=1)
    for _ in range(2):
        touched = np.zeros(len(mesh.xyz), dtype=bool)
        touched[mesh.quads[active]] = True
        active = touched[mesh.quads].any(axis=1)
    if np.any(active):
        vertices, faces = np.unique(mesh.quads[active], return_inverse=True)
        local = Mesh(mesh.xyz[vertices].copy(), faces.reshape(-1, 4), 'grass')
        artificial = boundary_mask(local) & ~fixed[vertices]
        if np.any(abs(local.xyz[artificial, 2]-crown) > 1e-12):
            raise ValueError('Median height reconciliation requires a level interior cut')
        if prepare is not None:
            local = yield from prepare(local, datum, crown)
        displayed = local.xyz.copy()
        displayed[:, 2] = datum + scale*(displayed[:, 2]-datum)
        _, _, physical, _ = reconcile(local.with_positions(displayed), datum=datum, ceiling=crown,
                                       exaggeration=scale, physical_mesh=local)
        mesh.xyz[vertices, 2] = physical.xyz[:, 2]
    drainage = BoundaryDrainage().fill(mesh, fixed)[1]
    if drainage['maximum_fill'] > 1e-6:
        raise ValueError('Rounded median retains an interior drainage depression')
    original = np.array([heights[tuple(p)] for p in mesh.xyz[fixed, :2]])
    if not np.array_equal(original, mesh.xyz[fixed, 2]):
        raise ValueError('Median reconciliation changed a physical curb height')
    xyz = mesh.xyz.copy()
    xyz[:, 2] = datum + scale*(xyz[:, 2]-datum)
    rim = {tuple(p[:2]): p[2] for p in display_boundary}
    displayed_z = np.array([rim[tuple(p)] for p in xyz[fixed, :2]])
    if not np.allclose(xyz[fixed, 2], displayed_z, atol=1e-10, rtol=0.):
        raise ValueError('Physical median profile disagrees with the published curb')
    xyz[fixed, 2] = displayed_z
    stored = mesh.xyz if scale == 0. else xyz
    stored = stored.astype(np.float32).astype(float)
    stored[:, 2] = datum + (stored[:, 2]-datum)/(scale or 1.)
    maximum = float(mesh.with_positions(stored).quad_slopes().max())
    if max(maximum, float(mesh.quad_slopes().max())) > .1 + PublicationSlopeGuard.tolerance:
        raise ValueError('Rounded median exceeds its physical or published slope limit')
    return mesh.with_positions(xyz), dict(physical_slopes=mesh.slope_statistics(),
        maximum_stored_physical_slope=maximum, drainage=drainage, varying_quads=int(active.sum()))


def build_rounded(context, bundle, members, caps, proof_checks, *, compound=False):
    from .updates import drain_steps
    return drain_steps(rounded_steps(context, bundle, members, caps, proof_checks, compound=compound))


def rounded_steps(context, bundle, members, caps, proof_checks, *, compound=False):
    if not all(cap is not None and cap.attached for cap in caps):
        return None
    settings = context.network.settings
    spacing = settings.spacing
    left, right = (m.rim for m in members)
    length = np.linalg.norm(left[-1, :2] - left[0, :2])
    if not 64*spacing < length <= 8192*spacing:
        return None
    display_boundary = _join(left, caps[1].rim, right[::-1], caps[0].rim[::-1])[:-1]
    if settings.exaggeration and np.ptp(display_boundary[:, 2]) <= 1e-12:
        return None
    source = context
    if settings.exaggeration != 1.:
        source, members, caps = physical_inputs(context, bundle, members, caps, compound)
        left, right = (m.rim for m in members)
    profile = source[Key('profile', bundle.members[0].path[0].section_id)]
    datum, rise = profile.datum, profile.rise
    if any(np.any(abs(bank[:, 2]-(datum+rise)) > 1e-12) for bank in (left, right)):
        return None
    boundary = _join(left, caps[1].rim, right[::-1], caps[0].rim[::-1])[:-1]
    if np.ptp(boundary[:, 2]) <= 1e-12:
        return None
    sections = body_sections(left, right, caps, spacing)
    if sections is None:
        return None
    splits, marks, length = sections
    middle = splits[1:-1]
    heights = {tuple(p[:2]): p[2] for p in boundary}
    if len(heights) != len(boundary):
        raise ValueError('Rounded median requires a simple physical rim')
    assembly = Assembler()
    count = 0

    def add(front, back, mesh):
        nonlocal count
        if len(assembly.quads) + len(mesh.quads) > 50000:
            raise ValueError('Rounded median exceeds the separator cell budget')
        keys = {tuple(p[:2]): (number, i) for number, rim in ((count, front), (count+1, back))
                for i, p in enumerate(rim)}
        xyz = mesh.xyz.copy()
        xyz[:, 2] = datum
        assembly.add(xyz, mesh.quads, [keys.get(tuple(p[:2])) for p in xyz])
        count += 1

    from .separator_surfaces import SeparatorChartUnavailable
    for panel in terminal_panels(left, right, caps[0].rim, (marks[0], middle[0][2].rim),
                                 source.patterns, spacing, heights, datum):
        add(*panel)
        yield None
    for (i, j, front), (k, l, back) in zip(middle, middle[1:]):
        rows = (Member((), left[i:k+1], ()), Member((), right[j:l+1], ()))
        try:
            part = yield from BundleProvider._region_steps(
                source, bundle, rows, [front, back], 0, correct_positive=True)
        except SeparatorChartUnavailable:
            for panel in graded_body_panels((left, right), (i,j), (k,l), front.rim,
                                            back.rim, source.patterns, spacing):
                add(*panel)
                yield None
        else:
            add(front.rim, back.rim, part.mesh)
            yield None
    last = terminal_panels(left[::-1], right[::-1], caps[1].rim,
                           (length-marks[-1], middle[-1][2].rim),
                           source.patterns, spacing, heights, datum)
    for front, back, mesh in reversed(last):
        add(back, front, mesh)
        yield None
    physical = assembly.mesh('grass')
    display, report = rounded_heights(physical, boundary, display_boundary, datum, rise, settings.exaggeration)
    quality, stored = certify_panels(display, display_boundary, bundle.key, spacing)
    return Part(bundle.key, display, dict(report, construction='rounded station-partitioned median',
        panels=count, quality=quality, stored_quality=stored, centerline_proof_checks=proof_checks,
        crown_ceiling=rise, attached_caps=[cap.attached for cap in caps],
        cap_continuations=[cap.continuation for cap in caps if cap.continuation is not None]))
