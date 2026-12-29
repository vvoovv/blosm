"""Coordinate bounded source intervals for nearby original OSM junctions."""
from collections import defaultdict
import math


def recovery_groups(measured):
    """Junctions sharing source legs or one Bundle end must be installed together."""
    neighbors = {node: set() for node in measured}
    bundle_ends = defaultdict(set)
    for node, data in measured.items():
        for arm in data['arms']:
            other = arm['leg']['other_node_id']
            if other in measured:
                neighbors[node].add(other)
                neighbors[other].add(node)
            if arm.get('anchor'):
                bid, side, _ = arm['anchor']
                bundle_ends[bid, side].add(node)
    for members in bundle_ends.values():
        first = min(members)
        for node in members:
            neighbors[node].add(first)
            neighbors[first].add(node)
    seen = set()
    for node in sorted(neighbors):
        if node in seen:
            continue
        group, pending = set(), [node]
        while pending:
            current = pending.pop()
            if current not in group:
                group.add(current)
                pending.extend(neighbors[current] - group)
        seen.update(group)
        yield sorted(group)


def shared_support(node, arm, measured):
    """Return the usable source interval and whether it reaches the adjacent junction."""
    leg, length, reach = arm['leg'], arm['length'], arm['support']
    other = measured.get(leg['other_node_id'])
    if other is None:
        if reach >= length - 1e-4:
            raise ValueError('Outside leg needs more source context than its retained adjacent segment')
        return length, False
    # Identity, original direction, dimensions and positions must be reciprocal.
    # XY coincidence alone cannot establish ownership of a shared interval.
    peers = [a for a in other['arms'] if a['leg']['source_way_id'] == leg['source_way_id']
             and a['leg']['other_node_id'] == node]
    if len(peers) != 1:
        raise ValueError('Outside junctions lack reciprocal original source incidence')
    peer, = peers
    other_leg = peer['leg']
    if (peer['end'] is not None or tuple(leg['source_nodes']) != tuple(other_leg['source_nodes'])
            or leg['source_end'] != 1 - other_leg['source_end']
            or leg['category'] != other_leg['category'] or leg['tags'] != other_leg['tags']
            or not math.isclose(arm['width'], peer['width'], abs_tol=1e-7)
            or not math.isclose(arm['offset'], -peer['offset'], abs_tol=1e-7)
            or math.dist(leg['other_position'], other['position'][:2]) > 1e-5
            or math.dist(other_leg['other_position'], measured[node]['position'][:2]) > 1e-5):
        raise ValueError('Neighboring junctions disagree on their shared source leg')
    if reach + peer['support'] >= length - 1e-6:
        return length, True
    # Retain half the unused interval as straight, explicitly trimmed context
    # on each side. Emitted road ends are at the requested support distances.
    return .5 * (length + reach - peer['support']), False
