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

from .. import parse
from ..material import colors


class Manager:

    def cleanup(self):
        """Release manager-specific state after rendering, if any."""
        pass
    
    # <hexdigits> are used to check validity of colors in the hex form
    hexdigits = set("0123456789abcdef")
    
    def __init__(self, data):
        # no manager <id> by default
        self.id = None
        self.data = data
        self.osm = data
        # don't accept broken multipolygons
        self.acceptBroken = False
        # the variable below is needed for the condition in <app.createLayers(..)>
        self.layerClass = True
    
    def setRenderer(self, renderer):
        self.renderer = renderer
    
    def setNodeRenderer(self, nodeRenderer):
        self.nodeRenderer = nodeRenderer
        
    def process(self):
        pass
    
    def renderExtra(self):
        """
        Do additional rendering after <Renderer.end(..)> in <App.render(..)>
        """
        pass

    def parseRelation(self, element, elementId):
        # render <element> in <BaseManager.render(..)>
        element.r = True
        
    def createLayer(self, layerId, app, **kwargs):
        return app.createLayer(layerId, app.polygonLayer, **kwargs)

    def createNodeLayer(self, layerId, app, **kwargs):
        return app.createLayer(layerId, app.nodeLayer, **kwargs)
    
    @staticmethod
    def getColor(color):
        """
        Returns Python tuple of 3 float values between 0. and 1. from a string,
        which can be either a hex or a CSS color
        """
        return colors[color] if color in colors else Manager.getColorFromHex(color)
    
    @staticmethod
    def normalizeColor(color):
        """
        Check the validity of the Python string <color> for a color and
        returns the string in the lower case if it's valid or None otherwise.
        If the string is hex color, the resulting string is composed of exactly 6 character
        without leading character like <#>.
        """
        if color is None:
            return None
        color = color.lower()
        if not color in colors:
            numCharacters = len(color)
            if numCharacters == 7:
                color = color[1:]
            elif numCharacters in (3,4):
                # <color> has the form like <fff> or <#fff>
                color = "".join( 2*letter for letter in (color[-3:] if numCharacters==4 else color) )
            elif numCharacters != 6:
                # invalid
                return None
            # check that all characters in <color> are valid for a hex string
            if not all(c in Manager.hexdigits for c in color):
                # invalid
                return None
        return color
    
    @staticmethod
    def getColorFromHex(color):
        return tuple( c/255. for c in bytes.fromhex(color) )


class Linestring(Manager):
    
    def parseWay(self, element, elementId):
        if element.tags.get("area")=="yes":
            if element.closed:
                element.t = parse.polygon
                # render it in <BaseManager.render(..)>
                element.r = True
            else:
                element.valid = False
        else:
            element.t = parse.linestring
            # render it in <BaseManager.render(..)>
            element.r = True


class WayManager(Manager):
    
    def __init__(self, data, renderer):
        super().__init__(data)
        self.id = "ways"
        # the special renderer
        self.renderer = renderer
        # the variable below is needed for the condition in <app.createLayers(..)>
        self.layerClass = True

    def parseWay(self, element, elementId):
        if element.tags.get("area")=="yes":
            if element.closed:
                element.t = parse.polygon
                # render it in <BaseManager.render(..)>
                element.r = True
                # <element> should go to a polygon layer
                element.l = self.getPolygonLayer(element)
            else:
                element.valid = False
        else:
            element.t = parse.linestring
            # set the special renderer
            element.rr = self.renderer
            # render it in <BaseManager.render(..)>
            element.r = True
    
    def parseRelation(self, element, elementId):
        if element.t in (parse.polygon, parse.multipolygon):
            # render <element> in <BaseManager.render(..)>
            element.r = True
            # <element> should go to a polygon layer
            element.l = self.getPolygonLayer(element)
        else:
            element.valid = False

    def createLayer(self, layerId, app, **kwargs):
        return app.createLayer(layerId, app.wayLayer, **kwargs)
    
    def getPolygonLayer(self, element):
        layerId = element.l.id
        # the index of the underscore character in <layerId>
        _index = layerId.rfind('_')
        # If the underscore character isn't present in <layerId>,
        # i.e. <_index == -1>, then <_index+1 == 0>,
        # that means take the whole string for <layerId>
        # Set the new <layerId>
        layerId = "areas_%s" % layerId[_index+1:]
        app = self.renderer.app
        return app.getLayer(layerId) if layerId in app.layerIndices else app.createLayer(layerId, app.polygonLayer)


class Polygon(Manager):
    
    def parseWay(self, element, elementId):
        if element.closed:
            element.t = parse.polygon
            # render it in <BaseManager.render(..)>
            element.r = True
        else:
            element.valid = False


class PolygonAcceptBroken(Polygon):
    """
    Marks an OSM relation of the type 'multipolygon' that it accepts broken multipolygons
    """
    
    def __init__(self, osm):
        super().__init__(osm)
        # accept broken multipolygons
        self.acceptBroken = True


class BaseManager(Manager):
    
    def __init__(self, data):
        super().__init__(data)
    
    def render(self):
        for _ in self.render_steps():
            pass

    def begin_feature_progress(self, session, label):
        osm = self.osm
        features = sum(1 for elements in (osm.relations.values(), osm.ways.values())
                       for element in elements if element.valid and element.r)
        nodes = sum(1 for node in osm.rNodes if node not in session.rendered_nodes)
        session.begin_render_progress(label, features + nodes)

    def render_steps(self, session=None):
        osm = self.osm
        if session and not session.effective_single:
            self.begin_feature_progress(session, 'Creating OSM objects')
        
        for rel in osm.relations:
            rel = osm.relations[rel]
            if rel.valid and rel.r:
                yield from self._render_unit(rel, osm, session)

        for way in osm.ways.values():
            if way.valid and way.r:
                yield from self._render_unit(way, osm, session)

        for node in osm.rNodes:
            render = lambda node=node: (node.rr or self.nodeRenderer).renderNode(node, osm)
            if session:
                yield from session.node_unit(node, render)
            else:
                render()
                yield None

    def _render_unit(self, rel, osm, session):
        def render():
            renderer = rel.rr or self.renderer
            renderer.preRender(rel)
            if rel.t is parse.polygon:
                renderer.renderPolygon(rel, osm)
            elif rel.t is parse.multipolygon:
                renderer.renderMultiPolygon(rel, osm)
            elif rel.t is parse.linestring:
                renderer.renderLineString(rel, osm)
            else:
                renderer.renderMultiLineString(rel, osm)
            renderer.postRender(rel)

        if session:
            yield from session.unit(render)
        else:
            render()
            yield None
