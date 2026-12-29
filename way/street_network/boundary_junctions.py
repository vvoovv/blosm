"""Restore complete near-boundary OSM junctions in the prepared input layer.

Original source incidence establishes connectivity. Existing Street/Section IDs,
controls and dimensions survive; additions get ordinary network IDs and explicit
OSM provenance. No fillets, mesh samples or surface geometry are calculated here.
The shared native constructor remains responsible for geometric acceptance.
"""
from copy import copy, deepcopy
from dataclasses import dataclass
import math

from .physical_ports import GroundSurfacePolicy
from .boundary_spans import recovery_groups, shared_support


class BoundaryContextError(ValueError):
    pass


@dataclass(frozen=True)
class BoundarySupportPolicy:
    """Conservative straight-ray support, followed by native construction guards.

    Adjacent offset curb rays give a tangent-distance estimate. A dimensional
    margin leaves room beyond it for the full approach profile. Reflex and
    exactly opposing pairs use the dimensional baseline; unequal opposing
    streets still require the native transition constructor. This is a bounded
    source-support heuristic, not proof of a feasible corner or terrain fit.
    """
    clearance: float = 1.4

    def lengths(self, arms):
        if not math.isfinite(self.clearance) or self.clearance <= 0:
            raise BoundaryContextError('Boundary support clearance must be positive and finite')
        result = [a['width']+2*a['radius']+self.clearance for a in arms]
        order = sorted(range(len(arms)), key=lambda i:arms[i]['angle'])
        for ia, ib in zip(order, order[1:]+order[:1]):
            a,b = arms[ia],arms[ib]
            gap = (b['angle']-a['angle']) % math.tau
            if min(gap, math.tau-gap) < 1e-6:
                raise BoundaryContextError('Outside junction has coincident source directions')
            if gap >= math.pi-1e-6:
                continue
            ha = a['width']*.5+abs(a['offset'])
            hb = b['width']*.5+abs(b['offset'])
            radius = max(a['radius'],b['radius'])
            sa = (hb+radius+math.cos(gap)*(ha+radius))/math.sin(gap)
            sb = (ha+radius+math.cos(gap)*(hb+radius))/math.sin(gap)
            result[ia] = max(result[ia],sa+self.clearance)
            result[ib] = max(result[ib],sb+self.clearance)
        if any(not math.isfinite(v) or v <= 0 for v in result):
            raise BoundaryContextError('Outside junction needs unsupported source support')
        return result


class BoundaryJunctionAdapter:
    """Augment a snapshot atomically for each connected group of outside OSM nodes.

    The first implementation needs each missing leg's dimensions to be proven
    by a retained Section of the same OSM way, category and tags. It never
    guesses a new way's width, detaches a Bundle terminal, or treats a
    grade-separated crossing as a ground junction. Insufficient adjacent source
    support is diagnosed rather than extrapolated or truncated to fit.
    """
    policy = 'COMPLETE_ORIGINAL_BOUNDARY_JUNCTIONS_V2'

    def __init__(self, design, category_properties, *, support=None, ground_passages=False):
        self.design = design
        self.categories = set(design.categories)
        self.properties = category_properties
        self.support = support or BoundarySupportPolicy()
        self.ground_passages = ground_passages

    @staticmethod
    def _all_streets(snapshot):
        return {**snapshot.streets, **snapshot.retained_physical_streets}

    @staticmethod
    def _sections(street):
        return [s for s in street['items'] if s['kind']=='Section']

    @classmethod
    def _next_ids(cls, snapshot):
        streets = cls._all_streets(snapshot)
        sections = [s['id'] for street in streets.values() for s in cls._sections(street)]
        origins = snapshot.junction_origins
        sites = set(snapshot.intersections) | set(snapshot.junctions)
        sites.update(i['id'] for s in streets.values() for i in s['items'] if i['kind']=='Intersection')
        sites.update(r['junction_id'] for r in origins.get('physical', ()))
        sites.update(r['junction_id'] for r in origins.get('seams', ()))
        sites.update(r['junction']['junction_id'] for r in origins.get('logical', ()))
        connectors = [r['connector_id'] for site in origins.get('physical', ()) for r in site['ring']]
        connectors.extend(c.source_id for j in snapshot.junctions.values() for c in j.connectors)
        connectors.extend(a['connector_id'] for s in streets.values() for i in s['items']
                          for a in i.get('attachments', ()))
        connectors.extend(c['connector_id'] for r in origins.get('logical', ()) for c in r['junction']['ring'])
        return dict(street=max(streets,default=-1)+1, section=max(sections,default=-1)+1,
                    junction=max(sites,default=-1)+1, connector=max(connectors,default=-1)+1)

    def _dimensions(self, snapshot, leg):
        matches = []
        for street in self._all_streets(snapshot).values():
            for section in self._sections(street):
                if (section['category'] != leg['category'] or section.get('tags',{}) != leg['tags']
                        or leg['source_way_id'] not in map(str,section.get('source_way_ids',()))):
                    continue
                signs = {1 if r[4]>r[3] else -1 for r in section.get('source_segments',())
                         if str(r[0]) == leg['source_way_id']}
                if len(signs) != 1:
                    continue
                sign, = signs
                matches.append((float(section['width']),float(section.get('offset') or 0.)*sign))
        if not matches or len(set(matches)) != 1:
            raise BoundaryContextError('Outside leg lacks unambiguous retained dimensions for its original OSM way')
        width,offset = matches[0]
        if not math.isfinite(width) or width<=0 or not math.isfinite(offset):
            raise BoundaryContextError('Outside leg has invalid physical dimensions')
        # A newly added source runs outward from the junction. Its offset must
        # follow that direction, regardless of the original OSM way direction.
        return width,offset*(1 if leg['source_end']==0 else -1)

    @staticmethod
    def _bundle_anchor(snapshot, street, section, end):
        bid = street.get('bundle_id')
        if bid is None:
            return None
        bundle = snapshot.bundles.get(bid, {})
        topology = bundle.get('topology', {})
        members = [m for m in topology.get('members', ()) if m['street_id'] == street['id']]
        if topology.get('status') != 'MAPPED' or len(members) != 1 or not members[0]['complete']:
            raise BoundaryContextError('Outside recovery needs unbundled Streets or a mapped complete Bundle member')
        member, = members
        side = 'head' if bool(member['forward']) == (end == 0) else 'tail'
        ordinal = member[side + '_order']
        point = section['points'][0 if end == 0 else -1][:2]
        free = [r for r in snapshot.junction_origins.get('free_endpoints', ()) if
                r['endpoint'] == dict(street_id=street['id'], terminal_id=section['id'],
                                      terminal_kind='Section', end=end)]
        if (not 0 <= ordinal < len(bundle[side]) or bundle[side][ordinal] != street['id']
                or math.dist(point, bundle[side + '_locations'][ordinal][:2]) > 1e-5
                or len(free) != 1 or math.dist(point, free[0]['location'][:2]) > 1e-5):
            raise BoundaryContextError('Bundle extent does not own the original clipped terminal')
        return bid, side, ordinal

    def _measure(self, snapshot, node):
        if node['topology_kind'] != 'JUNCTION' or not node.get('open_ends'):
            return None
        ends = node['open_ends']
        if any(e['owner_scope'] != 'ACTIVE' for e in ends):
            raise BoundaryContextError('Outside junction includes retained physical ownership needing a shared recovery plan')
        if len({e['street_id'] for e in ends}) != len(ends):
            raise BoundaryContextError('Outside recovery would close a Street and needs a cyclic path provider')
        keys = [(r['source_way_id'],r['other_node_id']) for r in node['legs']]
        if len(keys)!=len(set(keys)) or len(keys)<3:
            raise BoundaryContextError('Outside junction needs at least three unique original incidences')
        position = tuple(node['position'])+(0.,)
        cut_by_leg = {}
        for end in ends:
            first,last = end['source_nodes']
            if str(node['osm_node_id']) not in (first,last):
                raise BoundaryContextError('Outside node does not belong to its source incidence')
            key = end['source_way_id'],last if first==str(node['osm_node_id']) else first
            if key in cut_by_leg:
                raise BoundaryContextError('An outside incidence has multiple prepared endpoint owners')
            cut_by_leg[key] = end
        if set(cut_by_leg)-set(keys):
            raise BoundaryContextError('Prepared cut has no original outside leg')
        if len(cut_by_leg) != len(node['incidences']):
            raise BoundaryContextError('A clipped source leg lacks its original physical endpoint owner')
        arms = []
        for key,leg in zip(keys,node['legs']):
            if (leg['category'] not in self.categories or GroundSurfacePolicy.reason(
                    leg['tags'],building_passages=self.ground_passages)
                    or str(leg['tags'].get('level','0')) not in ('0','0.0')):
                raise BoundaryContextError('Outside junction includes a category or elevation needing another feature provider')
            if leg.get('source_end') not in (0,1) or len(leg.get('source_nodes',()))!=2:
                raise BoundaryContextError('Outside source support lacks original direction provenance')
            if (str(leg['source_nodes'][leg['source_end']]) != str(node['osm_node_id'])
                    or str(leg['source_nodes'][1-leg['source_end']]) != str(leg['other_node_id'])):
                raise BoundaryContextError('Outside source direction differs from its original node incidence')
            delta = tuple(leg['other_position'][i]-position[i] for i in range(2))
            length = math.hypot(*delta)
            if length <= 1e-6:
                raise BoundaryContextError('Outside source leg has zero length')
            end = cut_by_leg.get(key)
            anchor = None
            if end is not None:
                street = snapshot.streets[end['street_id']]
                if street['status'] != 'SUPPORTED':
                    raise BoundaryContextError('Outside junction needs supported ground Streets')
                section = self._sections(street)[0 if end['end']==0 else -1]
                anchor = self._bundle_anchor(snapshot, street, section, end['end'])
                if section['id']!=end['section_id'] or (anchor is None and street['endpoints'][end['end']] is not None):
                    raise BoundaryContextError('Outside endpoint no longer has its recorded terminal ownership')
                if section.get('clip_start' if end['end']==0 else 'clip_end',0.):
                    raise BoundaryContextError('Outside recovery conflicts with an explicit selection trim')
                record = section['source_segments'][0 if end['end']==0 else -1]
                point = section['points'][0 if end['end']==0 else -1]
                cuts = [c for c in node['incidences'] if
                        (c['source_way_id'],*c['source_nodes'],c['parameter']) ==
                        (end['source_way_id'],*end['source_nodes'],end['parameter'])]
                if (tuple(map(str,record[:3])) != (end['source_way_id'],*end['source_nodes'])
                        or tuple(end['source_nodes']) != tuple(leg['source_nodes'])
                        or record[3 if end['end']==0 else 4] != end['parameter']
                        or len(cuts)!=1 or math.dist(point[:2],cuts[0]['clipped_point'])>.001):
                    raise BoundaryContextError('Outside incidence differs from the retained source interval')
                width,offset = float(section['width']),float(section.get('offset') or 0.)
            else:
                width,offset = self._dimensions(snapshot,leg)
            radius = float(self.properties[leg['category']]['radius'])
            if not all(math.isfinite(v) for v in (width,offset,radius)) or min(width,radius)<=0:
                raise BoundaryContextError('Outside junction has invalid width or corner radius')
            arms.append(dict(leg=leg,end=end,anchor=anchor,width=width,offset=offset,radius=radius,
                             angle=math.atan2(delta[1],delta[0])%math.tau,length=length))
        support = self.support.lengths(arms)
        # Only recover a node within its dimensional influence region. Distant
        # outside intersections do not cause an unbounded import expansion.
        influence = max(s+a['width']*.5+abs(a['offset']) for a,s in zip(arms,support))
        if node['boundary_distance_m'] > influence:
            return dict(status='OUTSIDE_INFLUENCE',osm_node_id=node['osm_node_id'],influence_m=influence)
        for arm, distance in zip(arms, support):
            arm['support'] = distance
        return dict(status='ELIGIBLE', osm_node_id=node['osm_node_id'], arms=arms,
                    position=position, ends=ends, influence_m=influence)

    def _plan(self, snapshot, request, ids, measured, junction_ids, shared):
        node = request['osm_node_id']
        position = request['position']
        used = dict(ids)
        jid = junction_ids[node]
        changed = {}; added = {}; ring = []; source_extensions = []; anchors = []
        for arm in request['arms']:
            leg,end = arm['leg'],arm['end']
            if end is not None:
                sid = end['street_id']
                street = changed.setdefault(sid,deepcopy(snapshot.streets[sid]))
                section = self._sections(street)[0 if end['end']==0 else -1]
                points = list(section['points'])
                # Keep the old clipped control as an ordinary authored control.
                points.insert(0,position) if end['end']==0 else points.append(position)
                section['points'] = tuple(points)
                target = float(leg['source_end'])
                interval = (target,end['parameter']) if end['end']==0 else (end['parameter'],target)
                extension = (end['source_way_id'],*end['source_nodes'],*interval)
                records = list(section['source_segments'])
                records.insert(0,extension) if end['end']==0 else records.append(extension)
                section['source_segments'] = tuple(records)
                if arm['anchor']:
                    anchors.append(arm['anchor'])
                if street['endpoints'][end['end']] is None:
                    endpoints = list(street['endpoints'])
                    endpoints[end['end']] = jid
                    street['endpoints'] = tuple(endpoints)
                section_id = section['id']; terminal_end = end['end']
            else:
                span, through = shared_support(node, arm, measured)
                other = leg['other_node_id']
                key = leg['source_way_id'], *leg['source_nodes']
                if through and key in shared:
                    record = shared[key]
                    sid, section_id, terminal_end = record['street_id'], record['section_id'], 1
                else:
                    sid = used['street']; used['street'] += 1
                    section_id = used['section']; used['section'] += 1
                    distance = span if through else arm['support']
                    fraction = span / arm['length']
                    far = tuple(leg['other_position'])+(0.,)
                    if fraction != 1.:
                        far = tuple(a + fraction*(b-a) for a,b in zip(position,far))
                    start = float(leg['source_end'])
                    direction = 1. if start == 0. else -1.
                    stop = start + direction*fraction
                    trim = span-distance
                    section = dict(kind='Section',id=section_id,points=(position,far),category=leg['category'],
                        width=arm['width'],offset=arm['offset'],tags=deepcopy(leg['tags']),
                        source_way_ids=[leg['source_way_id']],
                        source_segments=((leg['source_way_id'],*leg['source_nodes'],start,stop),),
                        width_origin='Retained same-way dimensions for bounded outside support')
                    if trim:
                        section['clip_end'] = trim
                    added[sid] = dict(id=sid,items=[section],status='SUPPORTED',reason=None,
                        endpoints=(jid,junction_ids[other] if through else None),
                        bundle_id=None,source_role='BOUNDARY_SUPPORT')
                    terminal_end = 0
                    record = dict(street_id=sid,section_id=section_id,source_way_id=leg['source_way_id'],
                        source_nodes=leg['source_nodes'],source_interval=(start,stop),
                        output_source_interval=(start,start+direction*distance/arm['length']),
                        support_length_m=distance,trim_end_m=trim)
                    if through:
                        shared[key] = record
                source_extensions.append(record)
            cid = used['connector']; used['connector'] += 1
            ring.append((arm['angle'],dict(connector_id=cid,item_id=sid,item_kind='Street',
                leaving=terminal_end==0,endpoints=[dict(street_id=sid,end=terminal_end,
                terminal_id=section_id,terminal_kind='Section')])))
        if max(used.values()) >= 2**31:
            raise BoundaryContextError('Outside recovery exhausts network identity capacity')
        ring.sort(key=lambda row:row[0])
        return dict(status='RESTORED',osm_node_id=node,junction_id=jid,
                    position=position,changed=changed,added=added,ids=used,
                    ring=[r for _,r in ring],ends=request['ends'],extensions=source_extensions,
                    anchors=anchors,influence_m=request['influence_m'])

    def _junction(self, snapshot, plan):
        from .contracts import inputs
        sources,connectors,profiles = [],[],[]
        all_streets = {**snapshot.streets,**plan['changed'],**plan['added']}
        for rank,row in enumerate(plan['ring']):
            endpoint, = row['endpoints']
            street = all_streets[endpoint['street_id']]
            section = next(s for s in self._sections(street) if s['id']==endpoint['terminal_id'])
            end = endpoint['end']
            points = section['points'][:2] if end==0 else section['points'][-2:]
            # Full source paths remain in the snapshot. Only the local frame
            # uses these two exact neighboring controls, as in ordinary intake.
            sources.append(inputs.StreetInput(street['id'],(inputs.SectionInput(
                section['id'],points,section['width'],section.get('offset') or 0.,section['category']),)))
            profiles.append(inputs.ProfileInput(self.design.profile_rise,
                inputs.SMOOTH_CROWN if self.design.profile_rise else inputs.FLAT))
            connectors.append(inputs.ConnectorInput(row['connector_id'],
                (inputs.MemberInput(rank,end==0),),rank,
                radius=self.properties[section['category']]['radius'],radius_is_style=True))
        result = inputs.PreparedJunction(plan['junction_id'],plan['position'],tuple(sources),
                                        tuple(connectors),tuple(profiles),0.,self.design.cell_size)
        inputs.validate(result)
        return result

    def _install(self, snapshot, plan):
        from .contracts import inputs
        jid = plan['junction_id']
        junction = self._junction(snapshot, plan)
        # The physical constructor supports some angles beyond the local kernel.
        local_reason = None
        try:
            inputs.validate_initial_scope(junction)
        except ValueError as exc:
            local_reason = str(exc)
        origins = snapshot.junction_origins
        origins['physical'].append(dict(junction_id=jid,location=plan['position'],ring=plan['ring'],
            source_osm_node_id=plan['osm_node_id'],source_role='RECOVERED_ORIGINAL_OSM'))
        replaced = {(e['street_id'],e['section_id'],e['end']) for e in plan['ends']}
        origins['free_endpoints'] = [r for r in origins['free_endpoints'] if
            (r['endpoint']['street_id'],r['endpoint']['terminal_id'],r['endpoint']['end']) not in replaced]
        for street in plan['added'].values():
            section, = street['items']
            if 'clip_end' in section:
                origins['selection_boundaries'].append(dict(endpoint=dict(
                    street_id=street['id'],section_id=section['id'],end=1),trim_m=section['clip_end']))
        snapshot.streets.update(plan['changed'])
        snapshot.streets.update(plan['added'])
        if local_reason is None:
            snapshot.junctions[jid] = junction
        snapshot.intersections[jid] = dict(id=jid,location=plan['position'],order=len(plan['ring']),
            status='SUPPORTED' if local_reason is None else 'UNSUPPORTED',
            streets=tuple(r['item_id'] for r in plan['ring']),reason=local_reason,
            source_osm_node_id=plan['osm_node_id'],source_role='BOUNDARY_RECOVERY')
        for bid, side, ordinal in plan['anchors']:
            bundle = dict(snapshot.bundles[bid])
            locations = list(bundle[side + '_locations'])
            locations[ordinal] = plan['position'][:2]
            bundle[side + '_locations'] = tuple(locations)
            snapshot.bundles[bid] = bundle
        record = {k:plan[k] for k in ('status','osm_node_id','junction_id','influence_m','extensions')}
        record['local_kernel_scope_reason'] = local_reason
        return record

    def _recover_group(self, snapshot, group, measured, ids):
        # Stage only changed source records. Reciprocal outside legs and Bundle
        # locations become visible together after every junction has validated.
        staged = copy(snapshot)
        fields = ('streets', 'junctions', 'intersections', 'bundles', 'junction_origins')
        for field in fields:
            setattr(staged, field, dict(getattr(snapshot, field)))
        for field in ('physical', 'free_endpoints', 'selection_boundaries'):
            staged.junction_origins[field] = list(snapshot.junction_origins.get(field, ()))
        ids = dict(ids)
        junction_ids = {node: ids['junction']+i for i,node in enumerate(group)}
        ids['junction'] += len(group)
        shared, affected, records = {}, set(), []
        for node in group:
            plan = self._plan(staged, measured[node], ids, measured, junction_ids, shared)
            records.append(self._install(staged, plan))
            affected.update(bid for bid, _, _ in plan['anchors'])
            ids = plan['ids']
        if affected:
            from .bundle_topology import PreparedBundleTopology
            mapper = PreparedBundleTopology(self.categories)
            for bid in affected:
                bundle = staged.bundles[bid]
                previous = bundle['topology']
                current = mapper.read(bundle, self._all_streets(staged), origins=staged.junction_origins).report()
                def roles(topology):
                    return [(m['street_id'], m['forward'], m['complete'], m['head_order'], m['tail_order'])
                            for m in topology['members']]
                if (roles(current) != roles(previous) or
                        current.get('interior_streets') != previous.get('interior_streets')):
                    raise BoundaryContextError('Restoring an outside junction changed original Bundle membership')
                bundle['topology'] = current
        for field in fields:
            setattr(snapshot, field, getattr(staged, field))
        return ids, records

    def apply(self, snapshot):
        context = snapshot.clipped_source_context
        if not context:
            return
        if 'boundary_junction_recovery' in snapshot.preparation_audit:
            raise BoundaryContextError('Boundary junction recovery already ran on this snapshot')
        report = dict(policy=self.policy,output_extent='COMPLETE_JUNCTION_WITH_BOUNDED_OUTSIDE_SUPPORT',
                      nodes=[],geometry_qualified=False)
        snapshot.preparation_audit['boundary_junction_recovery'] = report
        if context.get('version')!=1 or context.get('issues'):
            report['status'] = 'UNRESOLVED_CONTEXT'
            snapshot.issue('BoundaryJunction',-1,'BOUNDARY_CONTEXT_UNRESOLVED',
                           'Outside source context needs unambiguous original incidence before recovery')
            return
        def unsupported(node, error):
            report['nodes'].append(dict(status='UNSUPPORTED',osm_node_id=node,reason=str(error)))
            snapshot.issue('BoundaryJunction',-1,'BOUNDARY_JUNCTION_UNSUPPORTED',str(node)+': '+str(error))

        measured = {}
        failed = set()
        for node in sorted(context['nodes'],key=lambda n:str(n['osm_node_id'])):
            try:
                request = self._measure(snapshot, node)
                if request is not None:
                    if request['status'] == 'ELIGIBLE':
                        measured[node['osm_node_id']] = request
                    else:
                        report['nodes'].append(request)
            except (KeyError, TypeError, ValueError) as exc:
                failed.add(node['osm_node_id'])
                unsupported(node['osm_node_id'], exc)
        ids = self._next_ids(snapshot)
        for group in recovery_groups(measured):
            try:
                if any(a['end'] is None and a['leg']['other_node_id'] in failed
                       for node in group for a in measured[node]['arms']):
                    raise BoundaryContextError('Neighboring outside junction has unresolved original source support')
                ids, records = self._recover_group(snapshot, group, measured, ids)
                report['nodes'].extend(records)
            except (KeyError, TypeError, ValueError) as exc:
                for node in group:
                    unsupported(node, exc)
        report['nodes'].sort(key=lambda row: str(row['osm_node_id']))
        report['status'] = 'PREPARED_WITH_UNSUPPORTED_CONTEXT' if any(
            n['status']=='UNSUPPORTED' for n in report['nodes']) else 'PREPARED'
        # Preserve previous attachment/remapping evidence while keeping the
        # authoritative Section inventory counts current after additions.
        if hasattr(snapshot,'ownership_audit'):
            sections = [s['id'] for street in snapshot.streets.values() for s in self._sections(street)]
            snapshot.ownership_audit.update(section_count=len(set(sections)),
                                            section_occurrence_count=len(sections))
