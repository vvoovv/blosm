"""Split a continuous median between two authored Bundles at their shared end."""
from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from .bundle_ends import member_ends
from .bundle_regions import endpoint_sites
from .bundles import Cap, _road_rim
from .model import End, Key
from .ownership import PLAN, SURFACES_READY, CompoundProduct, CurbChainUnavailable, surface_key
from .separator_ports import PORTS
from .transitions import product_key, required, separator_range
from .updates import Task


@dataclass(frozen=True)
class BundleEnd:
    bundle: object
    end: int
    sites: tuple

    def key(self):
        return Key(('separator_join_start', 'separator_join_end')[self.end], self.bundle.id)


def candidates(network):
    """Both source members must terminate at the same two distinct junctions."""
    sites = endpoint_sites(network)
    pairs = defaultdict(list)
    for bundle in network.bundles:
        if len(bundle.members) != 2 or not all(member.complete for member in bundle.members):
            continue
        ends = [member_ends(member) for member in bundle.members]
        for end in (0, 1):
            attached = [sites.get(member[end]) for member in ends]
            if any(site is None or len(site.ends) < 3 for site in attached):
                continue
            keys = tuple(site.key for site in attached)
            if keys[0] != keys[1]:
                pairs[tuple(sorted(keys))].append(BundleEnd(bundle, end, keys))
    for group in pairs.values():
        if len(group) == 2 and group[0].bundle.id != group[1].bundle.id:
            yield tuple(sorted(group, key=lambda item: item.bundle.id))


def tasks(network, joins):
    sites = endpoint_sites(network)
    for first, second in candidates(network):
        key = first.key()
        deps = {PLAN, SURFACES_READY, PORTS}
        for item in (first, second):
            joins[item.bundle.id].append(key)
            deps.update((item.bundle.key, Key('bundle_plan', item.bundle.id)))
            for member in item.bundle.members:
                for traversal in member.path:
                    deps.update(Key(kind, traversal.section_id) for kind in ('road', 'profile', 'path'))
                    for end in (0, 1):
                        seam = sites.get(End(traversal.section_id, end))
                        if seam is not None and len(seam.ends) == 2 and required(network, seam):
                            deps.add(product_key(seam.key))
        yield Task(key, tuple(sorted(deps)), lambda ctx, a=first, b=second: prepare(ctx, a, b))


def _bank(context, item, role):
    """Follow only fully consumed source Sections to the first actual road bank."""
    member = item.bundle.members[role]
    site = item.sites[role]
    plan = context[PLAN]
    owner = plan.owner(site) or site
    for visit in (reversed(member.path) if item.end else member.path):
        sid = visit.section_id
        road = context[Key('road', sid)]
        path = context[Key('path', sid)]
        start, finish = separator_range(path, road.metadata)
        if finish <= start + 1e-7:
            spans = (*road.metadata.get('compound_spans', ()), *road.metadata.get('junction_spans', ()))
            if {span['owner'] for span in spans} != {owner.text()}:
                return None
            continue
        end = item.end if visit.forward else 1-item.end
        endpoint = End(sid, end)
        port = context[PORTS].resolve(endpoint)
        if port is None or (plan.owner(port.site.key) or port.site.key) != owner:
            return None
        side = (1 if role == 0 else -1) * (1 if visit.forward else -1)
        u = .5*(1 + side*(1 if end == 0 else -1))
        point = _road_rim(context, sid, side)[0 if end == 0 else -1]
        return owner, (sid, end), u, point


def prepare(context, first, second):
    if any(context[Key('bundle_plan', item.bundle.id)].mode != 'separated' for item in (first, second)):
        return {}
    curves, forward_ends, reverse_ends = [], [], [None, None]
    owners = set()
    for role, site in enumerate(first.sites):
        other_role = second.sites.index(site)
        a, b = _bank(context, first, role), _bank(context, second, other_role)
        if a is None or b is None or a[0] != b[0] or a[0] in owners:
            return {}
        owners.add(a[0])
        product = context[surface_key(a[0])]
        if isinstance(product, CompoundProduct) and any(
                (*bank[1], bank[2]) not in product.port_points for bank in (a,b)):
            return {}
        try:
            curve = product.edge_cap(a[1], b[1], a[2], b[2])
        except CurbChainUnavailable:
            return {}  # A transverse carriageway interrupts the median here.
        if max(np.linalg.norm(curve[0]-a[3]), np.linalg.norm(curve[-1]-b[3])) > 1e-7:
            raise ValueError('Adjacent Bundle banks do not meet their published junction curbs')
        curves.append(curve)
        forward_ends.append(End(*a[1]))
        reverse_ends[other_role] = End(*b[1])

    direct, reverse = split_caps(*curves, context.network.settings.spacing,
                                 swapped=first.sites != second.sites)
    for cap, neighbor in ((direct, second), (reverse, first)):
        cap.continuation = dict(construction='shared median between adjoining Bundles',
                                adjacent_bundle=neighbor.bundle.id, adjacent_end=neighbor.end,
                                shared_edges=len(cap.middle)-1)
    return {tuple(forward_ends): direct, tuple(reverse_ends): reverse}


def split_caps(left, right, spacing, *, swapped):
    """Use original curb vertices and construct the grass-to-grass seam once."""
    # The closest pair minimizes the length of the new internal grass edge.
    # Work one row at a time, without a quadratic distance matrix.
    best = None
    for i, point in enumerate(left):
        delta = right[:, :2]-point[:2]
        distance2 = np.einsum('ij,ij->i', delta, delta)
        j = int(np.argmin(distance2))
        choice = (distance2[j], i, j)
        if best is None or choice < best:
            best = choice
    distance2, i, j = best
    if distance2 <= 1e-14:
        raise ValueError('Touching curb chains do not define a positive shared separator cut')
    count = max(4, 2*math.ceil(math.sqrt(distance2)/(2*spacing)))
    seam = np.linspace(left[i], right[j], count+1)
    first = Cap(left[:i+1], seam, right[:j+1][::-1], True)
    if swapped:
        second = Cap(right[j:][::-1], seam[::-1], left[i:], True)
    else:
        second = Cap(left[i:][::-1], seam, right[j:], True)
    return first, second
