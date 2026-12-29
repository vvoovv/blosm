"""One grass surface when two divided roads enclose the same traffic island."""
from collections import defaultdict
import hashlib

import numpy as np

from .model import End, Key
from .regions import signed_area


def owners(network):
    """Find different pairs of opposite sides of the same four source junctions."""
    sites = {end: site.key for site in network.intersections if len(site.ends) > 2
             for end in site.ends}
    groups = defaultdict(list)
    for bundle in network.bundles:
        if (bundle.interior_section_ids or len(bundle.members) != 2 or
                any(not m.complete or len(m.path) != 1 for m in bundle.members)):
            continue
        sides = [frozenset(sites.get(End(sid, end)) for end in (0, 1)) for sid in bundle.sections]
        corners = sides[0] | sides[1]
        if None not in corners and len(corners) == 4:
            groups[corners].append((bundle.id, frozenset(sides)))
    result = {}
    for claims in groups.values():
        if len(claims) == 2 and claims[0][1].isdisjoint(claims[1][1]):
            a, b = sorted(claim[0] for claim in claims)
            result[a] = result[b] = a
    return result


def _loop(members, caps):
    from .bundles import _join
    return _join(members[0].rim, caps[1].rim, members[1].rim[::-1], caps[0].rim[::-1])[:-1]


def _digest(loop):
    # Match the same whole edges in either traversal direction and from any corner.
    if signed_area(loop[:, :2]) < 0.:
        loop = loop[::-1]
    start = np.lexsort((loop[:, 1], loop[:, 0]))[0]
    ordered = np.roll(loop, -start, axis=0).astype('<f8', copy=False)
    ordered[ordered == 0.] = 0.  # Give positive and negative zero the same encoding.
    return hashlib.sha256(ordered.tobytes()).hexdigest()


def _flat(points, level):
    return bool(np.all(abs(points[:, 2] - level) <= 1e-12))


def boundary_claim(context, bundle, members, caps):
    """Certify a constant physical crown, including when display heights are zero."""
    from .bundles import BundleProvider, Member
    from .bundle_merged_plan import physical_context
    from .separator_ports import PORTS
    ports = [context[PORTS].resolve(end) for member in members for end in member.ends]
    if any(port is None for port in ports) or any(cap is None or not cap.attached for cap in caps):
        return None
    display = _loop(members, caps)
    profile = context[Key('profile', bundle.sections[0])]
    settings = context.network.settings
    display_level = profile.datum + settings.exaggeration * profile.rise
    if len(set(map(tuple, display[:, :2]))) != len(display) or not _flat(display, display_level):
        return None
    physical = display
    if settings.exaggeration != 1.:
        # Read the four original physical curbs and re-evaluate the road banks.
        # A flat display is insufficient evidence of a physically flat island.
        view = physical_context(context, required_owners={port.site.key for port in ports})
        banks = tuple(Member.build(view, m, i) for i, m in enumerate(bundle.members))
        physical = _loop(banks, [BundleProvider.cap(view, *banks, end) for end in (0, 1)])
        if not np.array_equal(physical[:, :2], display[:, :2]):
            return None
    if not _flat(physical, profile.datum + profile.rise):
        return None
    return display, display_level, dict(physical=_digest(physical), display=_digest(display))


def covers_boundary(mesh, loop, level):
    """Only a full, flat grass disk can fulfill the second Bundle's claim."""
    if mesh.material != 'grass' or not _flat(mesh.xyz, level):
        return False
    edges = np.stack((mesh.quads, np.roll(mesh.quads, -1, axis=1)), axis=-1).reshape(-1, 2)
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    exterior = unique[counts == 1]
    if (counts.max() > 2 or len(mesh.xyz) - len(unique) + len(mesh.quads) != 1
            or len(exterior) != len(loop)):
        return False
    def edge(a, b):
        return tuple(sorted((tuple(a), tuple(b))))
    boundary = {edge(a, b) for a, b in zip(loop, np.roll(loop, -1, axis=0))}
    return boundary == {edge(a, b) for a, b in mesh.xyz[exterior]}
