"""Admit unmerged ordinary junction mouths to an overlapping angular Bundle."""
import numpy as np

from .junction_bank_transitions import original_corner
from .model import End, Key
from .ordinary_mouth_clearance import ORDINARY_MOUTH_POLICY, _eligible
from .ownership import PLAN, CompoundProduct
from .separator_ports import PORTS, VisiblePort, bind_physical_port
from .source_curb_conditions import SourceCurbConditions


def _whole_profile(context, binding, endpoint, mouth):
    sid, end = endpoint.section_id, endpoint.end
    product = binding.product
    arm = binding.layout.approaches[binding.approach_index]
    path = context[Key('path', sid)]
    if (arm.source.id != sid or arm.end != end or len(arm.path.pieces) != 1
            or arm.path.pieces[0].path is not path or arm.path.pieces[0].forward != (end == 0)
            or binding.alias.station != mouth.station or not product.physical_rims):
        return False
    rim = product.physical_rims[0]
    count = mouth.transverse_intervals
    if not 1 <= count < len(rim):
        return False
    u = np.linspace(0., 1., count+1)
    records = [product.port_points.get((sid, end, round(float(x), 12))) for x in u]
    if any(not row or row[0] != 0 or row[2] != mouth.station for row in records):
        return False
    nodes = np.array([row[1] for row in records])
    if (np.any((np.diff(nodes)+1) % len(rim)) or np.any(nodes < 0) or np.any(nodes >= len(rim))
            or any(product.kinds[0][i] != 'mouth' for i in nodes[1:])):
        return False
    q = (2.*u-1.)*(1 if end == 0 else -1)
    xy = path.point(mouth.station, path.section.offset+.5*path.section.width*q)
    profile = context[Key('profile', sid)]
    return np.allclose(rim[nodes], np.c_[xy, profile.datum+profile.value(q)], atol=1e-8, rtol=0.)


def ordinary_ports(context, bundle, owners):
    if (PORTS not in context.products or len(bundle.members) != 2 or bundle.interior_section_ids
            or any(not member.complete or len(member.path) != 1 for member in bundle.members)):
        return False
    plan = context[PLAN]
    seen = set()
    for member in bundle.members:
        for end in (0, 1):
            endpoint = End(member.path[0].section_id, end)
            visible = context[PORTS].resolve(endpoint)
            if (type(visible) is not VisiblePort or len(visible.site.ends) < 3
                    or endpoint not in visible.site.ends or visible.site.key in seen):
                return False
            owner = visible.site.key
            seen.add(owner)
            binding = bind_physical_port(context, visible, endpoint)
            if (binding.owner != owner or binding.approach_index != visible.approach_index
                    or len(binding.aliases) != 1 or not binding.alias.original_incidence):
                return False
            if owner not in owners:
                continue
            group = plan.by_site.get(owner)
            if (group is None or group.members != (owner,) or group.claims or group.physical_layout is None
                    or len(group.footprints) != 1 or len(group.loops) != 1 or group.loops[0].hole
                    or not isinstance(binding.product, CompoundProduct)):
                return False
            source = group.footprints[0]
            layout = source.layout
            record = getattr(layout, 'ordinary_complete_mouth_clearance', None)
            if (source.region.owner != owner or source.region.boundary_only or not record
                    or record.get('policy') != ORDINARY_MOUTH_POLICY
                    or record.get('original_site') != owner.text() or not record.get('complete_source_width')
                    or not record.get('original_corners_contacts_radii_preserved')
                    or len(layout.approaches) != len(visible.site.ends)
                    or {End(a.source.id, a.end) for a in layout.approaches} != set(visible.site.ends)
                    or not _eligible(context, layout)):
                return False
            resolver = SourceCurbConditions(context, group)
            if not all(original_corner(resolver, visible.site, c) for c in layout.corners):
                return False
            mouth = context[visible.site.layout_key].mouths.get((endpoint.section_id, end))
            if mouth is None or not _whole_profile(context, binding, endpoint, mouth):
                return False
    return set(owners) <= seen


def visible_overlap(domain):
    """Require separated ends and a strictly negative interior gap."""
    a, b = domain.head, domain.tail
    if not a < b:
        return False
    upper, lower = domain.rays[1:3]

    def gap(at):
        return domain.frame.local(upper(at))[:, 1]-domain.frame.local(lower(at))[:, 1]

    if not np.all(gap(np.array([a, b])) > 1e-8):
        return False
    for ray in (upper, lower):
        lo, hi = np.searchsorted(ray.stations, [a, b])
        for start in range(lo, hi, 256):
            if np.any(gap(ray.stations[start:min(hi, start+256)]) < -1e-8):
                return True
    return False
