"""Rebuild a certified junction pool when an adjacent ordinary street needs its mouth.

Every expansion starts with the original junctions, Section paths and profiles.
Bundle resources and coupled owners are derived again from the resulting partition.
"""
from .compound_preparation import DeferredCompoundPlanner
from .compound_ports import CompoundPortPlanner
from .coupled_source_owners import _close_steps, _owners, prepare_steps as couple_steps
from .cycle_dimensional_retry import certify_layout_steps
from .ordinary_mouth_clearance import PreparedOwnerClearanceRequired, _family, _owner_mouths, finalize_steps
from .source_companions import prepare as prepare_companions


def _same_hole(first, second):
    import numpy as np
    if first.shape != second.shape:
        return False
    for start in np.flatnonzero(np.all(second == first[0], axis=1)):
        if np.array_equal(first, np.roll(second, -int(start), axis=0)):
            return True
    return False


def _retain_owners(context, previous, group):
    claims = {claim.section_id: claim for claim in group.claims}
    mouths = _owner_mouths(context, group).mouths
    holes = [loop.xy for loop in group.loops if loop.hole]
    for old in previous:
        if any(claims.get(claim.section_id) != claim for claim in old.claims):
            raise ValueError('Ordinary source-pool closure changed an existing original Section claim')
        for end, original in _owner_mouths(context, old).mouths.items():
            current = mouths.get(end)
            if current is None:
                raise ValueError('Ordinary source-pool closure lost an original endpoint')
            direction = 1 if end[1] == 0 else -1
            if direction * (current.station - original.station) < -1e-9:
                raise ValueError('Ordinary source-pool closure lost a previously owned original street prefix')
        for loop in old.loops:
            if loop.hole and not any(_same_hole(loop.xy, other) for other in holes):
                raise ValueError('Ordinary source-pool closure changed a previously certified hole')
    return set(claims)


def rebuild_steps(context, junctions, layouts, groups, request, protected_sites):
    from .original_circle_entry import certify_entries_steps
    owners = _owners(request.prepared_groups or groups)
    # finalize_steps can discover a source singleton during its own pass. Retain
    # that owner's full inventory too, and refuse ambiguous representations.
    found = owners.get(request.owner_members[0])
    if found is None:
        owners = _owners((*groups, request.group))
    elif found.members != request.owner_members:
        raise request
    external = set(request.sites).difference(request.owner_members)
    if request.family != 'certified_source_pool' or not external:
        raise request
    def admit(members):
        if protected_sites.intersection(members) or any(
                site in owners and _family(owners[site]) != 'certified_source_pool'
                for site in members):
            raise request
    planner = DeferredCompoundPlanner(context, junctions, layouts)
    group, history = yield from _close_steps(planner, external.union(request.owner_members), owners, admit=admit)
    covered = set(group.members)
    previous = {owners[site].members: owners[site] for site in sorted(covered) if site in owners}
    if any(not covered.issuperset(members) for members in previous) or not external <= covered:
        raise ValueError('Ordinary source-pool closure must preserve every participating owner')
    group = yield from certify_entries_steps(context, group)
    consumed = _retain_owners(context, previous.values(), group)
    if CompoundPortPlanner.incomplete_ports(group):
        raise ValueError('Ordinary source-pool closure clipped a complete original entrance')
    proof = yield from certify_layout_steps(context, group, consumed)
    layout = group.physical_layout
    layout.source_cycle_full_width_proof = proof
    deps = {section for old in previous.values()
            for section in getattr(old.physical_layout, 'coupled_source_dependencies', ())}
    if deps:
        layout.coupled_source_dependencies = tuple(sorted(deps))
        layout.coupled_source_owner_proofs = tuple(record for old in previous.values()
            for record in getattr(old.physical_layout, 'coupled_source_owner_proofs', ()))
    inherited = tuple(record for old in previous.values()
        for record in getattr(old.physical_layout, 'ordinary_source_pool_closures', ()))
    layout.ordinary_source_pool_closures = (*inherited, dict(
        requesting_sites=tuple(site.text() for site in sorted(external)),
        original_pool=tuple(site.text() for site in request.owner_members),
        final_members=tuple(site.text() for site in group.members), source_expansions=history))
    return group


def finish_steps(context, junctions, layouts, base_groups, *, protected_sites, prepared_bundle_ids):
    base_groups = tuple(base_groups)
    while True:
        groups, bundles = prepare_companions(context, base_groups, prepared_bundle_ids=prepared_bundle_ids)
        groups = yield from couple_steps(context, junctions, layouts, groups,
            excluded_bundle_ids=(*bundles, *prepared_bundle_ids))
        yield
        try:
            finished = yield from finalize_steps(context, junctions, layouts, groups)
        except PreparedOwnerClearanceRequired as request:
            if request.family != 'certified_source_pool':
                raise
            protected = set(protected_sites)
            for spec in bundles.values():
                protected.update(spec.group.members)
                for side in spec.paired_sources:
                    protected.update(side.group.members)
            rebuilt = yield from rebuild_steps(context, junctions, layouts, groups, request, protected)
            covered = set(rebuilt.members)
            absorbed = [group for group in base_groups if covered.intersection(group.members)]
            if (any(not covered.issuperset(group.members) for group in absorbed)
                    or len(covered)-1 <= sum(len(group.members)-1 for group in absorbed)):
                raise ValueError('Ordinary source-pool closure must reduce the number of original owners') from request
            base_groups = tuple(group for group in base_groups if covered.isdisjoint(group.members)) + (rebuilt,)
        else:
            return finished, bundles
