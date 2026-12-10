"""
This file is a part of Blosm addon for Blender.
Copyright (C) 2014-2018 Vladimir Elistratov
prokitektura+support@gmail.com

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

from os.path import getsize

from . import xml
from .node import Node
from .way import Way


def is_pbf(filepath):
    return str(filepath).lower().endswith('.pbf')


def source_records(paths, reader, progress):
    if not progress:
        for path in paths:
            yield from reader(path)
        return
    sizes = [getsize(path) for path in paths]
    total = sum(sizes)
    completed = 0

    def on_read(position):
        progress('Reading OSM', completed + position, total)

    on_read(0)
    for path, size in zip(paths, sizes):
        yield from reader(path, on_read)
        completed += size


def ordered_snapshots(paths):
    from .pbf import blobs

    snapshots = {}
    for path in paths:
        with open(path, 'rb') as stream:
            header, _, _ = next(blobs(stream))
            snapshots[path] = (header.osmosis_replication_timestamp
                               if header.HasField('osmosis_replication_timestamp') else None)

    # Unknown dates must match every overlapping copy. Read those first,
    # then newest first so the retained dated record is always the winner.
    def priority(path):
        stamp = snapshots[path]
        return (stamp is not None, -(stamp or 0), str(path))

    return {path: snapshots[path] for path in sorted(paths, key=priority)}


def snapshot_records(paths, progress):
    from .pbf import records
    snapshots = ordered_snapshots(paths)

    def read(path, on_read=None):
        yield 'snapshot', path, snapshots[path], None
        yield from records(path, on_read)

    yield from source_records(snapshots, read, progress)


class Osm:
    """
    Representation of data in an OSM file
    """
    
    # OSM data type
    node = 1
    way = 2
    relation = 3
    # <types> is set in the constructor
    types = None
    
    # <relationTypes> is set in the constructor
    relationTypes = None
    
    # roles of members of an OSM relation
    outer = 4
    inner = 5
    outline = 6
    part = 7
    # <roles> is set in the constructor
    roles = None
    
    def __init__(self, app):
        self.app = app
        
        self.projection = None
        
        if not Osm.types:
            # initialize dictionaries
            Osm.types = {'node':Osm.node, 'way':Osm.way, 'relation':Osm.relation}
            Osm.relationTypes = {'multipolygon': Multipolygon, 'building': Building, 'boundary': Multipolygon}
            Osm.roles = {'outer':Osm.outer, 'inner':Osm.inner, 'outline':Osm.outline, 'part':Osm.part}
        
        self.nodes = {}
        self.ways = {}
        self.relations = {}
        
        # the following Python list contains OSM nodes to be rendered
        self.rNodes = []
        
        self.conditions = []
        # use separate conditions for nodes to get some performance gain
        self.nodeConditions = []
        
        # The variable below is used for the bounds calculation
        # Have we encountered the first point in the bounds calculations?
        self.firstPoint = True
        
        self.minLat = 0.
        self.maxLat = 0.
        self.minLon = 0.
        self.maxLon = 0.
    
    def addCondition(self, condition, layerId=None, manager=None, renderer=None):
        self.conditions.append(
            (condition, manager, renderer, layerId)
        )
    
    def addNodeCondition(self, condition, layerId=None, manager=None, renderer=None):
        self.nodeConditions.append(
            (condition, manager, renderer, layerId)
        )
    
    _elements = staticmethod(xml.elements)

    def parse(self, filepath, **kwargs):
        for _ in self.parse_steps(filepath, **kwargs):
            pass

    def parse_steps(self, filepath, **kwargs):
        forceExtentCalculation = kwargs.get("forceExtentCalculation")
        
        # <self.projection> could be set during a previous call of <self.parse(..)>
        if not self.projection:
            self.projection = self.app.projection
        
        relations = self.relations
        
        bounds = kwargs.get("bounds")
        binary = is_pbf(filepath)
        if binary:
            from .pbf import records as read_records
        else:
            read_records = xml.records
        paths = kwargs.get("extract_paths")
        progress = kwargs.get("progress")
        source = source_records(paths or (filepath,), read_records, progress)
        multiple = bool(paths and len(paths) > 1)
        if binary and multiple:
            source = snapshot_records(paths, progress)
        if binary and bounds is not None:
            try:
                from .pbf.filtered import filtered_records
                if multiple:
                    from .pbf.regional import regional_records
            except ModuleNotFoundError as exc:
                if exc.name != 'numpy':
                    raise
            else:
                if multiple:
                    source = regional_records(paths, bounds, progress)
                else:
                    source = filtered_records(paths[0] if paths else filepath, bounds, progress)
        if binary or bounds is not None:
            from .selection import ordered_records
            self.app.loadMissingMembers = False
            records = ordered_records(source, bounds, merge=multiple, progress=progress)
        else:
            records = ((*record, True) if record is not None else None for record in source)
        for record in records:
            if record is None:
                yield None
                continue
            kind, identity, data, tags, selected = record
            _id = str(identity)
            if kind == "node":
                lon, lat = data
                node = Node(lat, lon, tags)
                if tags and selected:
                    condition = self.checkNodeConditions(tags, node)
                    if condition:
                        self.processCondition(condition, node, _id, self.parseNode)
                        # set <node> for rendering by appending it to <self.rNodes>
                        self.rNodes.append(node)
                        if not self.projection or forceExtentCalculation:
                            self.updateNodeBounds(node)
                self.nodes[_id] = node
            elif kind == "way":
                way = Way([str(ref) for ref in data], tags, self)
                if way.valid:
                    # do we need to skip the OSM <way> from storing in <self.ways>
                    skip = False
                    if tags and selected:
                        tags["id"] = _id
                        condition = self.checkConditions(tags, way)
                        if condition:
                            skip = self.processCondition(condition, way, _id, self.parseWay)
                            if (not self.projection or forceExtentCalculation) and way.valid:
                                self.updateBounds(way)
                    if not skip:
                        self.ways[_id] = way
            elif kind == "relation":
                relation = Osm.relationTypes.get(tags.get("type")) if tags else None
                members = [(Osm.types[t], str(ref), Osm.roles.get(role))
                           for t, ref, role in data if t in Osm.types and ref is not None]
                # skip the relation without tags
                if relation and tags:
                    tags["id"] = _id
                    createdBefore = _id in relations
                    if createdBefore:
                        # The empty OSM relation was created before,
                        # since it's referenced by another OSM relation
                        relation = relations[_id]
                    else:
                        relation = relation(self)
                    if relation.valid:
                        condition = self.checkConditions(tags, relation)
                        if condition:
                            complete = relation.process(members, tags, self)
                            if complete:
                                if relation.valid:
                                    skip = self.processCondition(condition, relation, _id, self.parseRelation)
                                    if not createdBefore and not skip:
                                        relations[_id] = relation
                            else:
                                self.app.incompleteRelations.append((relation, _id, members, tags, condition))
            elif kind == "bounds" and (bounds is not None or not self.projection or forceExtentCalculation):
                self.minLon, self.minLat, self.maxLon, self.maxLat = data
                if not self.projection:
                    self.setProjection((self.minLat + self.maxLat)/2., (self.minLon + self.maxLon)/2.)
                forceExtentCalculation = False
        # The condition <self.firstPoint> means that the method <updateBounds(..)> was never called
        # and there was no OSM way with tags that satisfy <self.conditions>. There were
        # only incomplete relations available that satisfy <self.conditions>.
        # So <self.projection> will be set in blosm/__init__.py after
        # the call to <app.processIncompleteRelations(..)>
        if not self.projection and not self.firstPoint:
            # set projection using the calculated bounds (self.minLat, self.maxLat, self.minLon, self.maxLon)
            lat = (self.minLat + self.maxLat)/2.
            lon = (self.minLon + self.maxLon)/2.
            self.setProjection(lat, lon)
    
    def checkConditions(self, tags, element):
        for c in self.conditions:
            if c[0](tags, element):
                # setting manager
                element.m = c[1]
                return c

    def checkNodeConditions(self, tags, element):
        for c in self.nodeConditions:
            if c[0](tags, element):
                # setting manager
                element.m = c[1]
                return c
    
    def processCondition(self, condition, element, elementId, parseElement):
        # do we need to skip the OSM <element> from storing in <self.ways> or <self.relations>
        skip = False
        # always set <layer>
        # layer = condition[3]
        element.l = condition[3]
        # check if we have a special manager for the element
        manager = condition[1]
        if manager:
            parseElement(manager, element, elementId)
        # check if wee need to set a special renderer
        if condition[2]:
            # renderer = condition[2]
            element.rr = condition[2]
        return skip
    
    @staticmethod
    def parseNode(manager, element, elementId):
        return manager.parseNode(element, elementId)
    
    @staticmethod
    def parseWay(manager, element, elementId):
        return manager.parseWay(element, elementId)
    
    @staticmethod
    def parseRelation(manager, element, elementId):
        return manager.parseRelation(element, elementId)
    
    def updateBounds(self, way):
        # <way> has been already used for bounds calculation
        if way.used:
            return
        for i in range(way.n):
            node = self.nodes[way.nodes[i]]
            lat = node.lat
            lon = node.lon
            if self.firstPoint:
                self.minLat = self.maxLat = lat
                self.minLon = self.maxLon = lon
                self.firstPoint = False
            else:
                if lat < self.minLat:
                    self.minLat = lat
                elif lat > self.maxLat:
                    self.maxLat = lat
                if lon < self.minLon:
                    self.minLon = lon
                elif lon > self.maxLon:
                    self.maxLon = lon
        # mark <way> as used for bounds calculation
        way.used = True

    def updateNodeBounds(self, node):
        # Tagged point-only extracts need a projection/extent too; no way may
        # exist from which updateBounds can infer it.
        if self.firstPoint:
            self.minLat = self.maxLat = node.lat
            self.minLon = self.maxLon = node.lon
            self.firstPoint = False
        else:
            self.minLat, self.maxLat = min(self.minLat, node.lat), max(self.maxLat, node.lat)
            self.minLon, self.maxLon = min(self.minLon, node.lon), max(self.maxLon, node.lon)

    def getRelation(self, _id, relationClass):
        """
        Returns a relation with <_id> if it has been already encountered in the OSM file or
        creates a relation of <relationClass> with no parameters and sets it to <selfs.relations[_id]>
        """
        relations = self.relations
        relation = relations.get(_id)
        if not relation:
            relation = relationClass()
            relations[_id] = relation
        return relation
    
    def setProjection(self, lat, lon):
        self.lat = lat
        self.lon = lon
        self.app.setProjection(lat, lon)
        self.projection = self.app.projection
    
    def haveSamePosition(self, nodeId1, nodeId2):
        node1 = self.nodes[nodeId1]
        node2 = self.nodes[nodeId2]
        return node1.lat == node2.lat and node1.lon == node2.lon


from .relation.multipolygon import Multipolygon
from .relation.building import Building
