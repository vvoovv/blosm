"""Local width fitting for independent roads with inferred edge positions."""
from collections import defaultdict

import numpy as np

from .model import Key
from .profiles import memberships


def clearance_neighbors(network, attachments):
    """Find potential neighbors from a conservative envelope of the source controls."""
    if not any(section.width_inferred for section in network.sections):
        return {}
    bundles = memberships(network)
    entries = []
    for section in network.sections:
        points = np.asarray(section.points)[:, :2]
        envelope = max(section.width, 4. * network.settings.curve_tolerance,
                       *(network.section_index[end.section_id].width
                         for junction, _ in attachments[section.id] if len(junction.ends) == 2
                         for end in junction.ends))
        reach = abs(section.offset) + .5 * section.width + envelope + 2. * network.settings.curve_tolerance
        entries.append((section, points.min(0) - reach, points.max(0) + reach))
    sites = {sid: {junction.key for junction, _ in joins} for sid, joins in attachments.items()}
    result = defaultdict(list)
    active = []
    for section, low, high in sorted(entries, key=lambda row: (row[1][0], row[0].id)):
        active = [row for row in active if row[2][0] >= low[0]]
        for neighbor, neighbor_low, neighbor_high in active:
            if (not (section.width_inferred or neighbor.width_inferred)
                    or section.street_id == neighbor.street_id
                    or sites[section.id] & sites[neighbor.id]
                    or neighbor_low[1] > high[1] or neighbor_high[1] < low[1]
                    or (section.id in bundles and neighbor.id in bundles
                        and bundles[section.id][0].id == bundles[neighbor.id][0].id)):
                continue
            result[section.id].append(neighbor.id)
            result[neighbor.id].append(section.id)
        active.append((section, low, high))
    return {sid: tuple(sorted(neighbors)) for sid, neighbors in result.items()}


def dependencies(network, neighbors, attachments, membership):
    return {key for sid in neighbors for key in (
        Key('section', sid), Key('path', sid), Key('profile', sid),
        *(junction.layout_key for junction, _ in attachments[sid]),
        *((Key('bundle_plan', membership[sid][0].id),) if sid in membership else ()),
    )}


def _required_insets(center, tangent, normal, other, width, peer_width, inferred, peer_inferred,
                     half_profile, peer_half_profile, margin):
    result = np.zeros((len(center), 2))
    delta = np.diff(other, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if not len(length) or np.any(length <= 1e-10):
        return None
    unit = delta / length[:, None]
    reach = .5 * (width + peer_width) + margin
    low, high = other.min(0) - reach, other.max(0) + reach
    candidates = np.flatnonzero(np.all((center >= low) & (center <= high), axis=1))
    for start in range(0, len(candidates), 32):
        indices = candidates[start:start + 32]
        points = center[indices]
        near = (np.minimum(other[:-1], other[1:]) <= points.max(0) + reach).all(axis=1)
        near &= (np.maximum(other[:-1], other[1:]) >= points.min(0) - reach).all(axis=1)
        segments = np.flatnonzero(near)
        if not len(segments):
            continue
        local_unit = unit[segments]
        diff = points[:, None, :] - other[segments][None, :, :]
        along = np.clip(np.einsum('ijk,jk->ij', diff, local_unit), 0., length[segments])
        toward = local_unit[None, :, :] * along[..., None] - diff
        distances = np.linalg.norm(toward, axis=2)
        nearest = distances.argmin(axis=1)
        rows = np.arange(len(indices))
        distance = distances[rows, nearest]
        hit = distance < reach
        if not hit.any():
            continue
        toward = toward[rows, nearest][hit]
        indices, distance = indices[hit], distance[hit]
        other_tangent = local_unit[nearest[hit]]
        # Only a lateral encounter can fit. Crossings and end-facing
        # encounters still reach the normal overlap validation.
        own_lateral = np.einsum('ij,ij->i', toward, normal[indices])
        peer_lateral = toward[:, 0] * -other_tangent[:, 1] + toward[:, 1] * other_tangent[:, 0]
        if (np.any(abs(np.einsum('ij,ij->i', tangent[indices], other_tangent)) < .866)
                or np.any(np.minimum(abs(own_lateral), abs(peer_lateral)) < .75 * distance)
                or np.any(distance <= margin)):
            return None
        own_sign, peer_sign = np.sign(own_lateral), np.sign(peer_lateral)
        own_can_fit = inferred & (own_sign != half_profile)
        peer_can_fit = peer_inferred & (peer_sign != peer_half_profile)
        available = distance - margin
        if np.any(~own_can_fit & ~peer_can_fit):
            return None
        allowance = np.where(peer_can_fit, available * width / (width + peer_width),
                             available - peer_width / 2.)
        result[indices, (own_sign > 0).astype(int)] = np.where(
            own_can_fit, np.maximum(0., width / 2. - allowance), 0.)
    return result


def _grade(stations, insets, width):
    """Majorize the required insets and retain the two profile planes exactly."""
    if np.any(insets >= width / 2.):
        return False
    rows = np.flatnonzero(np.any(insets > 0., axis=1))
    if not len(rows):
        return True
    if np.any(insets > .08 * np.minimum(stations - stations[0], stations[-1] - stations)[:, None]):
        return False
    hops = .08 * np.diff(stations)
    for i, step in enumerate(hops):
        insets[i + 1] = np.maximum(insets[i + 1], insets[i] - step)
    for i in range(len(hops) - 1, -1, -1):
        insets[i] = np.maximum(insets[i], insets[i + 1] - hops[i])
    insets[[0, -1]] = 0.
    return True


def fit(context, section, stations, neighbors, attachments, membership):
    from .providers import CarriagewayProvider, RoadSampling
    path = context[Key('path', section.id)]
    center, tangent, normal = path.frame(stations)
    center = center + section.offset * normal
    own = center, tangent, normal
    profile = context[Key('profile', section.id)]
    settings = context.network.settings
    combined = np.zeros((len(stations), 2))
    for sid in neighbors:
        peer = context.network.section_index[sid]
        member = membership.get(sid)
        if member is not None and context[Key('bundle_plan', member[0].id)].mode == 'union':
            continue
        span = CarriagewayProvider.span_metadata(context, peer, attachments[sid])
        if span['end'] <= span['start'] + 1e-7:
            continue
        peer_path = context[Key('path', sid)]
        peer_stations = RoadSampling.from_metadata(span).samples(peer_path, settings)
        peer_center, peer_tangent, peer_normal = peer_path.frame(peer_stations)
        peer_center += peer.offset * peer_normal
        peer_half = context[Key('profile', sid)].half
        pair = (section.width_inferred, peer.width_inferred, profile.half, peer_half)
        margin = 2. * settings.curve_tolerance
        trial = _required_insets(*own, peer_center, section.width, peer.width, *pair, margin)
        if trial is None or not trial.any() or not _grade(stations, trial, section.width):
            continue
        converse = _required_insets(peer_center, peer_tangent, peer_normal, center,
                                    peer.width, section.width, pair[1], pair[0], pair[3], pair[2], margin)
        if converse is not None and _grade(peer_stations, converse, peer.width):
            np.maximum(combined, trial, out=combined)
    return combined
