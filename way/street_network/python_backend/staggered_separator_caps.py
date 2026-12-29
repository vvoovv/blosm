"""Close an authored Bundle end at the opposite carriageway's profile plane."""
import math
from dataclasses import replace

import numpy as np

from .bundle_regions import endpoint_sites
from .bundles import Cap
from .finite_free_closure import inside_vertex
from .model import Key
from .ownership import PLAN
from .transitions import separator_range


class StaggeredCap(Cap):
    def refine_connector(self):
        # The connector is grass-only. Keep all published pavement samples.
        return replace(self, middle=np.linspace(self.middle[0], self.middle[-1], len(self.middle) + 1))


def paired_members(members, caps):
    """Restrict only the computational grass rim, retaining source paths and ends."""
    result = list(members)
    for end, cap in enumerate(caps):
        cut = cap.continuation.get('paired_cut') if cap and cap.continuation else None
        if cut is None:
            continue
        role, index = cut['role'], cut['index']
        member = members[role]
        if result[role] is not member:
            raise ValueError('Two opposing median cuts on the same bank are ambiguous')
        rim = member.rim[:index+1] if end else member.rim[index:]
        result[role] = replace(member, rim=rim)
    return tuple(result)


def paired_cut(banks, end, role, center, inward, spacing):
    """Cut the uninterrupted opposite bank at the last full short-road row."""
    from .mesh import cross
    step = 1 if end else -1
    short, bank = banks[role][::step], banks[1-role][::step]
    point = short[-1]
    if np.any((short[:-1, :2]-center) @ inward <= 1e-8):
        return None
    try:
        index, proof = inside_vertex(bank, center, inward)
    except ValueError:
        return None
    if not 0 < index < len(bank)-1:
        return None
    across = bank[index, :2]-point[:2]
    if across @ (point[:2]-center) <= 1e-10:
        return None
    # In source order, the median is right of member zero and left of one.
    direction = (1-2*role)*step
    if any(direction*cross(d, across) >= -1e-10 for d in
           (short[-1, :2]-short[-2, :2], *np.diff(bank[index-1:index+2, :2], axis=0))):
        return None
    count = max(4, math.ceil(float(np.linalg.norm(across))/spacing))
    if count >= 50000:
        return None
    a, b = (point, bank[index]) if role == 0 else (bank[index], point)
    return StaggeredCap(a[None], np.linspace(a, b, count+1), b[None], True, dict(
        construction='paired extent at the shorter published mouth',
        paired_cut=dict(role=1-role, index=index if end else len(bank)-1-index, crossing=proof)))


def build(context, terminals, ends, curves, expected, *, paired=None):
    """Stop on one published curb before its next mouth, without inferring a road."""
    if terminals[0].owner == terminals[1].owner:
        return None
    sites = endpoint_sites(context.network)
    plan = context[PLAN]
    for terminal in terminals:
        endpoint = terminal.endpoint
        site = sites.get(endpoint)
        section = context.network.section_index[endpoint.section_id]
        if (site is None or (plan.owner(site.key) or site.key) != terminal.owner
                or endpoint.end in (*section.scope_ends, *section.selection_ends)):
            return None
    if any(not np.array_equal(curve[0], point) for (curve, _, _), point in zip(curves, expected)):
        return None

    candidates, cuts = [], []
    spacing = context.network.settings.spacing
    for role, (section_id, end) in enumerate(ends):
        path = context[Key('path', section_id)]
        road = context[Key('road', section_id)]
        station = separator_range(path, road.metadata)[end]
        center, tangent, _ = path.frame(station)
        inward = tangent if end == 0 else -tangent
        point = expected[role]
        if abs((point[:2] - center) @ inward) > 1e-7:
            continue
        if paired is not None:
            banks, bundle_end = paired
            cut = paired_cut(banks, bundle_end, role, center, inward, spacing)
            if cut is not None:
                cut.continuation['mouth'] = list(ends[role])
                cuts.append(cut)
        curve = curves[1 - role][0]
        try:
            index, proof = inside_vertex(curve, center, inward)
        except ValueError:
            continue
        if not 0 < index < len(curve) - 1:
            continue
        curb = curve[:index + 1]
        across = curb[-1, :2] - point[:2]
        mouth_side = point[:2] - center
        if across @ mouth_side <= 1e-10:
            continue  # The grass connector must point away from the carriageway.
        count = max(4, math.ceil(float(np.linalg.norm(across)) / spacing))
        if count >= 50000:
            continue
        first, last = (point[None, :], curb) if role == 0 else (curb, point[None, :])
        connector = np.linspace(first[-1], last[-1], count + 1)
        candidates.append(StaggeredCap(first, connector, last[::-1], True, dict(
            construction='published curb bounded by the opposite original mouth plane',
            mouth=list(ends[role]), curb_origin=list(ends[1 - role]), crossing=proof)))
    choices = candidates or cuts
    return choices[0] if len(choices) == 1 else None
