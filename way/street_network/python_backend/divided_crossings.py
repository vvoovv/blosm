"""Identify the through carriageways of an ordinary divided crossing.

A logical junction is a hint. Every port must bind to a physical incidence,
every internal route must have two owners and the current carriageways must
demonstrate the continuation. A directed loop alone proves none of these.
"""
from dataclasses import dataclass, replace
import math
from .model import CrossingOrigin, End, Key
from .routes import RouteTopology


class UnprovenCrossing(ValueError):
    """Keep the ordinary physical ownership and island policy."""


def _require(test, reason):
    if not test:
        raise UnprovenCrossing(reason)


def _terminal_pair(bundle, side):
    ends = set()
    for member in bundle.members:
        visit = member.path[0 if side == 0 else -1]
        ends.add(End(visit.section_id, side if visit.forward else 1-side))
    return ends


def _direction(record):
    tags = record.get('tags') or {}
    _require(not tags.get('junction') and tags.get('bridge', 'no') == 'no'
             and tags.get('tunnel', 'no') == 'no' and str(tags.get('layer', '0')) == '0'
             and tags.get('area', 'no') != 'yes'
             and tags.get('highway') not in ('mini_roundabout', 'turning_circle', 'turning_loop'),
             'Protected or grade-separated source')
    return {'yes': 1, 'true': 1, '1': 1, '-1': -1}.get(str(tags.get('oneway')).lower(), 0)


class _OriginIndex:
    def __init__(self, network, origins, originals):
        self.originals = originals
        self.logical = {item['junction']['junction_id']: item for item in origins.get('logical', ())}
        self.sites = {j.id: j for j in network.intersections}
        self.bundles = {b.id: b for b in network.bundles}
        self.owner = {sid: b for b in network.bundles for sid in b.sections}
        self.topology = RouteTopology(network)

    def ports(self, description, active):
        found = {}
        for record in description['endpoints']:
            x = record['endpoint']
            _require(record['status'] == 'EXACT' and x['terminal_kind'] == 'Section',
                     'Non-exact terminal')
            end = End(x['terminal_id'], x['end'])
            # Non-motor approaches can share an OSM node without participating
            # in the ground carriageway solve. Missing vehicle arms are a veto.
            if (end not in active and self.originals.get(end.section_id, {}).get('category')
                    in ('cycleway', 'footway', 'path', 'pedestrian')):
                continue
            _require(active.get(end) == record['physical_junction_id'] and end in active,
                     'Terminal is missing or attached to a different physical site')
            found.setdefault(record['logical_connector_id'], []).append(end)
        ports = []
        for connector in description['junction']['ring']:
            ends = tuple(sorted(found.pop(connector['connector_id'], ())))
            if not ends:
                continue
            if connector['item_kind'] == 'Bundle':
                b = self.bundles.get(connector['item_id'])
                _require(b and len(ends) == len(b.members) == 2 and all(m.complete for m in b.members)
                         and b.source_bundle_id is None and active[ends[0]] != active[ends[1]]
                         and any(set(ends) == _terminal_pair(b, side) for side in (0, 1)),
                         'A divided arm needs both members at the same complete terminal')
                ports.append((b.id, ends))
            else:
                _require(connector['item_kind'] == 'Street' and len(ends) == 1
                         and ends[0].section_id not in self.owner, 'Ambiguous side street')
                ports.append((None, ends))
        _require(not found, 'Unmatched logical connector')
        return tuple(sorted(ports, key=lambda item: item[1]))

    def read(self, group):
        sites = tuple(sorted(group['physical_junction_ids']))
        _require(len(sites) > 1 and len(group['logical_junction_ids']) == 1
                 and not group.get('shared_physical_junction_ids') and not group.get('unresolved')
                 and group['status'] == 'MAPPED' and all(j in self.sites for j in sites),
                 'Unresolved or shared sites')
        logical, = group['logical_junction_ids']
        active = {end: j for j in sites for end in self.sites[j].ends}
        ports = self.ports(self.logical[logical], active)
        exterior = {e for _, pair in ports for e in pair}
        _require(len(exterior) == sum(len(pair) for _, pair in ports)
                 and len({bid for bid, _ in ports if bid is not None}) >= 4,
                 'Need at least two independent pairs of divided arms')
        interior = set(active) - exterior
        owned, opposite = set(), {}
        for end in active:
            route = self.topology.trace(end)
            if end in exterior:
                _require(route.terminal_site is None or route.terminal_site.id not in sites,
                         'An exterior returns into this group')
                continue
            last = route.traversals[-1]
            other = End(last.section_id, int(last.forward))
            _require(other in interior and active[other] != active[end]
                     and route.terminal_site == Key('intersection', active[other])
                     and not route.terminal_scope and not route.terminal_selection, 'Open internal route')
            opposite[end] = other
            owned.update(v.section_id for v in route.traversals)
        _require(owned and all(opposite.get(v) == e for e, v in opposite.items()),
                 'Incomplete internal ownership')
        for sid in owned:
            bundle = self.owner.get(sid)
            _require(bundle is None or set(bundle.sections) <= owned, 'Partial interior Bundle')
        sections = owned | {e.section_id for e in exterior}
        directions = tuple((sid, _direction(self.originals[sid])) for sid in sorted(sections))
        return CrossingOrigin(logical, sites, ports, tuple(sorted(owned)), directions)


def with_crossing_origins(network, origins, originals):
    """Carry sparse immutable evidence through component splitting and scene saves."""
    index = _OriginIndex(network, origins, originals)
    records, shared = {}, set()
    for group in origins.get('components', ()):
        try:
            candidate = index.read(group)
        except (KeyError, UnprovenCrossing):
            continue
        for site in candidate.sites:
            if site in records:
                shared.add(site)
            records[site] = candidate
    def tag(junction):
        item = records.get(junction.id)
        if item and item.sites[0] == junction.id and shared.isdisjoint(item.sites):
            return replace(junction, crossing_origin=item)
        return junction
    if not records:
        return network
    return replace(network, intersections=tuple(map(tag, network.intersections)))


@dataclass(frozen=True)
class Crossing:
    origin: CrossingOrigin
    medians: tuple
    through: tuple
    widths: tuple

    def report(self):
        return dict(logical_id=self.origin.logical_id,
                    medians=[[a.section_id, b.section_id] for a, b in self.medians],
                    through=[[a.section_id, b.section_id] for a, b in self.through],
                    clearance_widths=list(self.widths))


def _facing(arms, pair, chains):
    walks = [p for p in (pair, pair[::-1]) if p in chains and len(chains[p]) >= 2]
    _require(len(walks) == 1, 'Missing or ambiguous facing curb')
    u, v = walks[0]
    a, b = arms[u], arms[v]
    dx, dy = b.origin - a.origin
    gap = math.hypot(dx, dy)
    # Reject divergent, severely staggered and block-scale pairs even if the
    # upstream logical grouping spans them. All size checks use current widths.
    _require(a.direction @ b.direction > math.cos(math.radians(35.))
             and all(c.direction[0]*dy-c.direction[1]*dx > .5*gap for c in (a, b))
             and gap <= 2.*(a.width+b.width), 'Unconfirmed divided arm')
    return u, v


def _family(section):
    return section.category.removesuffix('_link')


def classify(planner, origin, sections):
    """Re-establish unique, reciprocal through routes on the current geometry."""
    members = tuple(Key('intersection', j) for j in origin.sites)
    arms = {End(a.source.id, a.end): a for j in members for a in planner.layouts[j].approaches}
    outer = {e: bid for bid, pair in origin.ports for e in pair}
    _require(outer.keys() <= arms.keys() and all(abs(a.offset) <= 1e-8 for a in arms.values()),
             'The exterior or its offset has changed')
    _, chains, cycles = planner.exterior_order(members, arms.keys()-outer.keys(),
                                               include_chains=True, include_cycles=True)
    _require(len(cycles) == 1, 'Only one proven enclosed face can become pavement')
    pairs = {bid: pair for bid, pair in origin.ports if bid is not None}
    _require(len(pairs) >= 4 and len(pairs) == sum(bid is not None for bid, _ in origin.ports),
             'Divided arms must be distinct')
    medians = tuple(_facing(arms, pair, chains) for _, pair in sorted(pairs.items()))
    directions = dict(origin.directions)
    opposite = {}
    limit = math.cos(math.radians(32.))
    for j in members:
        ends = planner.sites[j].ends
        for end in ends:
            options = [e for e in ends if e != end and arms[e].direction @ arms[end].direction < -limit]
            if len(options) == 1:
                opposite[end] = options[0]

    through, widths = {}, {}
    for start in sorted(outer):
        if start in through or outer[start] is None:
            continue
        incoming = directions[start.section_id] * (1 if start.end else -1)
        _require(incoming, 'Unknown traffic direction')
        first, current = arms[start], start
        path = set()
        while True:
            end = opposite.get(current)
            _require(end and opposite.get(end) == current, 'Ambiguous or missing continuation')
            _require(_family(arms[end].source) == _family(first.source)
                     and arms[end].direction @ first.direction < -limit, 'Turning route')
            if end in outer:
                _require(end not in through and outer[end] is not None and outer[end] != outer[start]
                         and directions[end.section_id]*(1-2*end.end) == incoming, 'Incompatible exit')
                break
            route = planner.topology.trace(end)
            for visit in route.traversals:
                sid = visit.section_id
                _require(sid in origin.internal and sid not in path and sid not in widths,
                         'Repeated or stale internal route')
                _require(directions[sid]*(1 if visit.forward else -1) == incoming, 'Circulating traffic')
                s = sections[sid]
                _require(_family(s) == _family(first.source) and abs(s.offset) < 1e-8, 'Different source')
                points = s.points if visit.forward else s.points[::-1]
                for a, b in zip(points, points[1:]):
                    dx, dy = b[0]-a[0], b[1]-a[1]
                    _require(dx*first.direction[0] + dy*first.direction[1] < -limit*math.hypot(dx, dy),
                             'A through link turns away from the straight corridor')
                path.add(sid)
            last = route.traversals[-1]
            current = End(last.section_id, int(last.forward))
        _require(path, 'A through route must cross the interior')
        through[start], through[end] = end, start
        width = max(first.width, arms[end].width)
        for sid in path:
            s = sections[sid]
            _require(s.width_inferred or s.width >= width-1e-6, 'Explicit narrowing')
            widths[sid] = max(s.width, width)
    _require(set(widths) == set(origin.internal), 'Incomplete through coverage')
    for a, b in pairs.values():
        _require(outer[through[a]] == outer[through[b]]
                 and directions[a.section_id]*(1-2*a.end) != directions[b.section_id]*(1-2*b.end),
                 'The two members must continue to one opposing Bundle in opposite directions')
    return Crossing(origin, medians, tuple((a, b) for a, b in sorted(through.items()) if a < b),
                    tuple(sorted(widths.items())))
