"""
This file is a part of Blosm addon for Blender.
Copyright (C) 2014-2020 Vladimir Elistratov, Alain (al1brn)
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
import sys
from . import BaseApp, AppType
from .asset_store import AssetStore
from ..util.polygon import PolygonOLD

if "bpy" in sys.modules:
    import os, json, math, gzip, struct
    import bpy
    from mathutils import Vector
    
    from .. import defs
    from ..renderer.layer import Layer
    from ..renderer.layer import MeshLayer
    from ..renderer.node_layer import NodeLayer
    from ..renderer.curve_layer import CurveLayer
    from ..renderer import Renderer
    from ..terrain import Terrain
    from ..util.blender import makeActive, appendNodeGroupFromFile, addGeometryNodesModifier


_setAssetsDirStr = "Please set a directory with assets (building_materials.blend, vegetation.blend) in the addon preferences!"


class BlenderApp(BaseApp):
    
    #layerIds = ["buildings", "highways", "railways", "water", "forests", "vegetation"]
    
    layerIds = [
        "building", "highway", "railway",
        "water", "forest",
        "grass", "meadow", "grassland", "farmland"
        "scrub", "heath",
        "marsh", "reedbed", "bog", "swamp",
        "glacier",
        "bare_rock",
        "scree", "shingle",
        "sand",
        "beach" # sand, gravel, pebbles
    ]
    
    osmServers = {
        "overpass-api.de": "https://overpass-api.de",
        "vk maps": "https://maps.mail.ru/osm/tools/overpass",
        "private.coffee": "https://overpass.private.coffee"
    }
    
    devOsmServer = "overpass-api.de"
    
    terrainUrl = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/%s/%s"
    
    osmDir = "osm"
    
    terrainSubDir = "terrain"
    
    overlaySubDir = "overlay"
    
    baseAssetPath = "assets/base.blend"
    
    bldgMaterialsFileName = "building_materials.blend"
    
    vegetationFileName = "vegetation.blend"
    
    layerOffsets = {
        "buildings": 0.2,
        "water": 0.2,
        "forest": 0.1,
        "vegetation": 0.
    }
    
    # default color (asphalt)
    defaultColor = (0.0865, 0.090842, 0.088656)
    
    # diffuse colors for some layers
    colors = {
        "buildings": (0.309, 0.013, 0.012),
        "water": (0.009, 0.002, 0.8),
        "forest": (0.02, 0.208, 0.007),
        "vegetation": (0.007, 0.558, 0.005),
        
        "roads_track": (0.564712, 0.332452, 0.066626),
        
        "railways": (0.2, 0.2, 0.2)
    }
    
    # Default value for <offset> parameter of the SHRINKWRAP modifier;
    # it's used to project flat meshes onto a terrain
    swOffset = 0.05
    
    # default z-coordinate of Blender objects (curves) representing OSM ways
    wayZ = 0.3
    
    # Default value for <offset> parameter of the SHRINKWRAP modifier;
    # it's used to project OSM ways represented as Blender curves onto a terrain
    swWayOffset = 0.3
    
    # Value for <offset> parameter of the SHRINKWRAP modifier in the realistic mode
    # to ensure correct results for dynamic paint. <dp> stands for dynamic paint.
    swOffsetDp = 50.
    
    voidValue = -32768
    voidSubstitution = 0
    
    def __init__(self):
        self.type = AppType.blender
        super().__init__()
        
        # path to the top directory of the addon
        self.basePath = os.path.realpath(os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            os.pardir
        ))
        self.baseAssetPath = os.path.realpath(os.path.join(self.basePath, BlenderApp.baseAssetPath))
        
        # a cache for the license keys
        self._keys = {}
        # fill in the cache <self._keys> for the license keys
        for licenseKey in (getattr(defs.Keys, attr) for attr in dir(defs.Keys) if not attr.startswith("__")):
            self.has(licenseKey)
        
        self.version = None
        self.isPro = False
        
        # default layer class used in <self.createLayer(..)>
        self.layerClass = Layer
        # default node layer class used in <self.createLayer(..)>
        self.nodeLayerClass = NodeLayer
        
        # the constructors for the layers
        self.polygonLayer = MeshLayer
        self.nodeLayer = NodeLayer
        self.wayLayer = CurveLayer
        
        # If <True>: render a building immediately after extruding its volume.
        # If <False>: first extrude all buildings and only then render them
        self.renderAfterExtrude = False
        
        self.preferableResult = defs.Result.FootprintWithGn
        self.preferMesh = True
    
    def getAssetsDir(self, context, settings=None, preferences=None):
        addonName = self.addonName
        prefs = preferences if preferences is not None else context.preferences.addons
        # first try the <assetsDir> from the addon GUI
        assetsDir = (settings if settings is not None else context.scene.blosm).assetsDir
        if not assetsDir:
            # second try the <assetsDir> from the addon preferences
            assetsDir = prefs[addonName].preferences.assetsDir if addonName in prefs else None
        if assetsDir:
            assetsDir = os.path.realpath(bpy.path.abspath(assetsDir))
        return assetsDir
    
    def validateAssetsDir(self, assetsDir):
        if not assetsDir:
            raise Exception(_setAssetsDirStr)
        if not os.path.isdir(assetsDir):
            raise Exception(
                "The directory with assets %s doesn't exist. " % assetsDir +
                _setAssetsDirStr
            )
    
    def validateOsmDirectories(self, context, settings=None, preferences=None):
        """Check required directories without allocating Blender data."""
        addonName = self.addonName
        addon = settings if settings is not None else context.scene.blosm
        prefs = preferences if preferences is not None else context.preferences.addons
        
        self.setDataDir(context, self.basePath, addonName, required=True, preferences=prefs)

        if app.has(defs.Keys.mode3d) and addon.mode != "2D":
            self.mode = BaseApp.realistic\
                if app.has(defs.Keys.mode3dRealistic) and addon.mode == "3Drealistic"\
                else BaseApp.simple
        else:
            self.mode = BaseApp.twoD

        experimental = prefs[addonName].preferences.enableExperimentalFeatures if addonName in prefs else True
        self.bundledStreetsOnly = (experimental and self.mode is BaseApp.realistic
                                  and addon.highways and not addon.buildings
                                  and not addon.forests and not addon.aviation)
        if self.mode is BaseApp.realistic and not self.bundledStreetsOnly:
            return self.validateAssetsDirContent(context, settings=settings, preferences=prefs)

    def initOsm(self, op, context, defer_download=False, settings=None, preferences=None):
        # Empty extents and cancellations can reach cleanup before setTerrain.
        self.terrain = None
        super().initOsm()

        addonName = self.addonName
        addon = settings if settings is not None else context.scene.blosm
        prefs = preferences if preferences is not None else context.preferences.addons
        assetsDir = self.validateOsmDirectories(context, settings=settings, preferences=prefs)
        bundled_streets_only = self.bundledStreetsOnly

        PolygonOLD.straightAngleTan = math.tan(math.radians(abs(180.-self.straightAngleThreshold)))
        if self.mode is BaseApp.simple and self.buildings:
            if getattr(self, 'buildingBackend', 'geometry_nodes') == 'geometry_nodes' and bpy.app.version < (5, 2, 0):
                raise Exception('Geometry Nodes buildings require Blender 5.2 or later')
            from ..building.padl_integration.assets import BuildingProgramLibrary
            BuildingProgramLibrary(os.path.join(self.basePath, 'assets'), app=self).program('simple_3d')
        # Native streets use bundled numeric styles, not a stale legacy PML.
        experimental = prefs[addonName].preferences.enableExperimentalFeatures if addonName in prefs else True
        if experimental and self.mode is BaseApp.realistic:
            self.pmlFilepathStreet = None
        if bundled_streets_only:
            self.assetsDir = ''
        
        basePath = self.basePath
        self.op = op
        self.assetPath = os.path.join(basePath, "assets")
        # create a sub-directory under <self.dataDir> for OSM files
        osmDir = os.path.join(self.dataDir, self.osmDir)
        if not os.path.exists(osmDir):
            os.makedirs(osmDir)
        
        # a Python dict to cache Blender meshes loaded from Blender files serving as an asset library
        self.meshes = {}
        
        self.layerIndices = {}
        self.layers = []
        
        self.osmServer = self.osmServers[
            prefs[addonName].preferences.osmServer if addonName in prefs else self.devOsmServer
        ]
        
        if addon.osmSource == "server" and not defer_download:
            self.downloadOsmFile(osmDir, self.minLon, self.minLat, self.maxLon, self.maxLat)
        elif addon.osmSource == "file":
            self.osmFilepath = os.path.realpath(bpy.path.abspath(self.osmFilepath))

        # dealing with export to the popular 3D formats
        if self.mode is BaseApp.realistic:
            self.enableExperimentalFeatures = prefs[addonName].preferences.enableExperimentalFeatures if addonName in prefs else True
        else:
            self.enableExperimentalFeatures = False
        
        if self.enableExperimentalFeatures and self.mode is BaseApp.realistic and not bundled_streets_only:
            # Check the version of the assets. It must be equal or greater than <self.minAssetsVersion>
            try:
                with open(os.path.join(assetsDir, "version.txt"), 'r') as _file:
                    assetsVersion = BlenderApp.getAssetsVersionFromString( _file.readline().strip() )
                if assetsVersion < self.minAssetsVersion:
                    raise Exception()
            except Exception as _:
                raise Exception(
                    "Your version of assets is out of date. " +\
                    "Please download the latest version of assets.zip " +\
                    "using the download link in your purchase confirmation email."
                )
            
            self.setAssetPackagePaths()

            if self.buildings:
                self.assetStore = AssetStore(self.assetInfoFilepath)
            
                if self.preferMesh and not self.assetStore.hasMesh:
                    self.preferMesh = False
        
        if self.mode == BaseApp.twoD and self.gnSetup2d != '-':
            filepath = os.path.realpath(
                bpy.path.abspath(self.gnBlendFile2d)
            )
            try:
                with bpy.data.libraries.load(filepath) as (data_from, data_to):
                    data_to.node_groups = [self.gnSetup2d]
            except Exception as _:
                raise Exception(
                    "Unable to load the Geometry Nodes setup with tha name \"" + self.gnSetup2d + "\"" +\
                    "from the file " + filepath
                )
            # A Geometry Nodes setup with name <self.gnSetup2d> may alredy exist.
            # That's why following line
            self.gnSetup2d = data_to.node_groups[0].name 
    
    def validateAssetsDirContent(self, context, settings=None, preferences=None):
        assetsDir = self.getAssetsDir(context, settings=settings, preferences=preferences)
        self.validateAssetsDir(assetsDir)
        self.assetsDir = assetsDir
        # Additional validation. The execution couldn't come here
        # if there were an exception in <self.validateAssetsDir(..)>
        bldgMaterialsFilepath = os.path.join(assetsDir, self.bldgMaterialsFileName)
        if not os.path.isfile(bldgMaterialsFilepath):
            raise Exception(
                "The directory with assets %s doesn't contain the file %s. " % (assetsDir, self.bldgMaterialsFileName) +
                _setAssetsDirStr
            )
        self.bldgMaterialsFilepath = bldgMaterialsFilepath
        if (settings if settings is not None else self).forests:
            vegetationFilepath = os.path.join(assetsDir, self.vegetationFileName)
            if not os.path.isfile(vegetationFilepath):
                raise Exception(
                    "The directory with assets %s doesn't contain the file %s. " % (assetsDir, self.vegetationFileName) +
                    _setAssetsDirStr
                )
            self.vegetationFilepath = vegetationFilepath
        return assetsDir
    
    def setTerrain(self, context, createFlatTerrain=True, createBvhTree=False, settings=None):
        addon = settings if settings is not None else context.scene.blosm
        
        terrainObjectName =\
            addon.terrainObject\
            if context.scene.objects.get(addon.terrainObject.strip()) else\
            (
                Terrain.createFlatTerrain(
                    self.minLon, self.minLat, self.maxLon, self.maxLat,
                    self.projection,
                    context
                )
                if createFlatTerrain else None
            )
        
        # check if have a terrain Blender object set
        terrain = Terrain(terrainObjectName, context)
        self.terrain = terrain if terrain.terrain else None
        if self.terrain:
            terrain.init(createBvhTree)
    
    def initTerrain(self, context):
        addonName = self.addonName
        self.setDataDir(context, self.basePath, addonName)
        # create a sub-directory under <self.dataDir> for OSM files
        terrainDir = os.path.join(self.dataDir, self.terrainSubDir)
        self.terrainDir = terrainDir
        if not os.path.exists(terrainDir):
            os.makedirs(terrainDir)
        
        self.terrainSize = 3600//int(self.terrainResolution)
        
        # we are going from top to down, that's why we call reversed()
        self.latIntervals = tuple(reversed(Terrain.getHgtIntervals(self.minLat, self.maxLat)))
        self.lonIntervals = Terrain.getHgtIntervals(self.minLon, self.maxLon)

        missingHgtFiles = self.getMissingHgtFiles()
        # download missing .hgt files
        for missingPath in missingHgtFiles:
            missingFile = os.path.basename(missingPath)
            self.download(
                self.terrainUrl % (missingFile[:3], missingFile),
                missingPath
            )
    
    def initOverlay(self, context):
        addonName = self.addonName
        from ..overlay import Overlay, overlayTypeData
        addon = context.scene.blosm
        data = overlayTypeData[addon.overlayType]
        
        # <addonName> can be used by some classes derived from <Overlay>
        # to access addon settings
        overlay = data[0](
            addon.overlayUrl if addon.overlayType == "custom" else data[1],
            data[2],
            addonName
        )
        self.overlay = overlay
        
        self.setDataDir(context, self.basePath, addonName)
        # create a sub-directory under <self.dataDir> for overlay tiles
        j = os.path.join
        overlayDir = j( j(self.dataDir, self.overlaySubDir), overlay.getOverlaySubDir() )
        if not os.path.exists(overlayDir):
            os.makedirs(overlayDir)
        overlay.overlayDir = overlayDir
        
        self.setTerrain(context, createFlatTerrain=True, createBvhTree=False)
    
    def init3dTiles(self, context, manager):
        addon = context.scene.blosm
        addonName = self.addonName
        
        manager.setGeometricError(
            manager.geometricErrors.get(self.lodOf3dTiles)\
            if addon.threedTilesSource == "google" else\
            addon.geometricError
        )
        
        if not "io_scene_gltf2" in context.preferences.addons:
            raise Exception("Enable Blender's built-in glTF addon. It's used by the Blosm addon.")
        
        if addon.threedTilesSource == "google":
            if addon.google3dTilesAccessVia == 'cesium_ion':
                preferences = context.preferences.addons.get(addonName)
                token = preferences.preferences.cesiumIonAccessToken.strip() if preferences else ''
                if not token:
                    raise Exception("A Cesium ion access token is not set in the addon preferences")
                manager.setToken(token)
                return
            prefs = bpy.context.preferences.addons
            if addonName in prefs:
                googleMapsApiKey = prefs[addonName].preferences.googleMapsApiKey
                if not googleMapsApiKey:
                    raise Exception("A Google 3D Tiles Key isn't set in the addon preferences")
            else:
                with open(os.path.realpath(os.path.join( __file__, os.pardir, os.pardir, "threed_tiles", "google_maps_api_key.txt" )), 'r') as file:
                    googleMapsApiKey = file.read()
            
            manager.rootUri = manager.rootUri + "?key=" + googleMapsApiKey
            manager.constantUriQuery = "key=" + googleMapsApiKey
        else: # addon.threedTilesSource == "google"
            if not addon.threedTilesUrl:
                raise Exception("A URL of the root tile was not entered")
    
    def initGpx(self, context, addonName):
        gpxFilepath = os.path.realpath(bpy.path.abspath(self.gpxFilepath))
        if not os.path.isfile(gpxFilepath):
            raise Exception("A valid GPX file isn't set")
        self.gpxFilepath = gpxFilepath
    
    def setAttributes(self, context):
        """
        Copies properties from <context.scene.blosm>
        """
        addon = context.scene.blosm
        for p in dir(addon):
            # don't know why <int> started to appear in <dir(addon)>
            if not (p.startswith("__") or p in ("bl_rna", "rna_type", "int", "string")):
                setattr(self, p, getattr(addon, p))
    
    def setDataDir(self, context, basePath, addonName, required=False, preferences=None):
        """
        Sets <self.dataDir>, i.e. path to data
        """
        prefs = preferences if preferences is not None else context.preferences.addons
        if required and (addonName not in prefs or not prefs[addonName].preferences.dataDir.strip()):
            raise Exception("A valid directory for data in the addon preferences isn't set")
        if addonName in prefs:
            dataDir = prefs[addonName].preferences.dataDir
            if not dataDir:
                dataDir = bpy.utils.extension_path_user(addonName, create=True)
            dataDir = os.path.realpath(bpy.path.abspath(dataDir))
            if not os.path.isdir(dataDir):
                raise Exception("The directory for data in the addon preferences doesn't exist")
            self.dataDir = dataDir
        else:
            # set <self.dataDir> to basePath/../../../data (development version)
            self.dataDir = os.path.realpath(os.path.join(
                basePath, os.pardir, os.pardir, os.pardir, "data"
            ))
    
    def render(self):
        logger = self.logger
        if logger: logger.renderStart()

        Renderer.begin(self)
        
        for r in self.renderers:
            r.prepare()
        
        for m in self.managers:
            m.render()
        
        Renderer.end(self)
        
        for m in self.managers:
            m.renderExtra()

        # finalize layers
        if self.singleObject:
            for layer in self.layers:
                layer.finalize()
        # finalize renderers
        for r in self.renderers:
            r.finalize()
        
        for r in self.renderers:
            r.cleanup()

        for m in self.managers:
            m.cleanup()
        
        if logger: logger.renderEnd()
    
    def createLayers(self, osm):
        self.layerKwargs = dict(swOffset=self.swOffsetDp) if self.mode is BaseApp.realistic else {}
        super().createLayers(osm)
    
    def clean(self):
        self.meshes = None
        self.managers = None
        self.renderers = None
    
    def has(self, key):
        has = self._keys.get(key)
        if has is None:
            if key == "mode3d":
                has = True
            elif key == "mode3dRealistic":
                has = os.path.isdir(os.path.join(self.basePath, "realistic"))
            elif key == "overlay":
                has = os.path.isdir(os.path.join(self.basePath, "overlay"))
            self._keys[key] = has
            
        return has

    def getMissingHgtFiles(self):
        """
        Returns the list of missing .hgt files
        """
        latIntervals = self.latIntervals
        lonIntervals = self.lonIntervals
        missingFiles = []
        for latInterval in latIntervals:
            # latitude of the lower-left corner of the .hgt tile
            _lat = math.floor(latInterval[0])
            for lonInterval in lonIntervals:
                # longitude of the lower-left corner of the .hgt tile
                _lon = math.floor(lonInterval[0])
                hgtFileName = os.path.join(self.terrainDir, Terrain.getHgtFileName(_lat, _lon))
                # check if the .hgt file exists
                if not os.path.isfile(hgtFileName):
                    missingFiles.append(hgtFileName)
        return missingFiles
    
    def importTerrain(self, context):
        verts = []
        indices = []
        
        try:
            heightOffset = Terrain(context).terrain["height_offset"]
        except Exception:
            heightOffset = None
        
        minHeight = self.buildTerrain(verts, indices, heightOffset)
        
        # apply the offset along z-axis
        for v in verts:
            v[2] -= minHeight
        
        # create a mesh object in Blender
        mesh = bpy.data.meshes.new("Terrain")
        mesh.from_pydata(verts, [], indices)
        mesh.update()
        obj = bpy.data.objects.new("Terrain", mesh)
        obj["height_offset"] = minHeight
        context.scene.collection.objects.link(obj)
        context.scene.blosm.terrainObject = obj.name
        
        makeActive(obj, context)
        
        # Load a Geometry Nodes setup with the name <"Blosm Terrrain Base">
        nodeGroupName = "Blosm Terrain Base"
        if not nodeGroupName in bpy.data.node_groups:
            appendNodeGroupFromFile(self.baseAssetPath, nodeGroupName)
        addGeometryNodesModifier(obj, bpy.data.node_groups[nodeGroupName], "Terrain Base")
        
        # force smooth shading
        bpy.ops.object.shade_smooth()

    def buildTerrain(self, verts, indices, heightOffset):
        """
        The method fills verts and indices lists with values
        verts is a list of vertices
        indices is a list of tuples; each tuple is composed of 3 indices of verts that define a triangle
        
        Returns the minimal height
        """
        latIntervals = self.latIntervals
        lonIntervals = self.lonIntervals
        size = self.terrainSize
        makeQuads = (self.terrainPrimitiveType == "quad")
        
        # Number of vertex reduction
        # The reduction algorithm uses a reduction ratio which is a divider of terrainSize ie of 1200 and 3600
        decimate  = int(self.terrainReductionRatio)
        hard_size = size   # size of the file records
        size //= decimate  # size used in the loop computations
        
        minHeight = 32767
        
        vertsCounter = 0
        
        # we have an extra row for the first latitude interval
        firstLatInterval = 1
        
        # initialize the array of vertCounter values
        lonIntervalVertsCounterValues = []
        for lonInterval in lonIntervals:
            lonIntervalVertsCounterValues.append(None)
        
        for latInterval in latIntervals:
            # latitude of the lower-left corner of the .hgt tile
            _lat = math.floor(latInterval[0])
            # vertical indices that limit the active .hgt tile area
            y1 = math.floor( size * (latInterval[0] - _lat) )
            y2 = math.ceil( size * (latInterval[1] - _lat) ) + firstLatInterval - 1
            
            # we have an extra column for the first longitude interval
            firstLonInterval = 1
            
            for lonIntervalIndex,lonInterval in enumerate(lonIntervals):
                # longitude of the lower-left corner of the .hgt tile
                _lon = math.floor(lonInterval[0])
                # horizontal indices that limit the active .hgt tile area
                x1 = math.floor( size * (lonInterval[0] - _lon) ) + 1 - firstLonInterval 
                x2 = math.ceil( size * (lonInterval[1] - _lon) )
                xSize = x2-x1
                
                filepath = os.path.join(self.terrainDir, Terrain.getHgtFileName(_lat, _lon))
                
                with gzip.open(filepath, "rb") as f:
                    for y in range(y2, y1-1, -1):
                        # set the file object position at y, x1
                        # f.seek( 2*((size-y)*(size+1) + x1) )
                        # Vertex reduction: use hard_size and decimate divider
                        f.seek( 2*((hard_size-y*decimate)*(hard_size+1) + x1*decimate) )
                        
                        for x in range(x1, x2+1):
                            lat = _lat + y/size
                            lon = _lon + x/size
                            xy = self.projection.fromGeographic(lat, lon)
                            # read two bytes and convert them
                            buf = f.read(2)
                            # Vertex reduction : read more bytes for next loop
                            if decimate > 1:
                                _nothing = f.read(2*decimate-2)
                            # ">h" is a signed two byte integer
                            z = struct.unpack('>h', buf)[0]
                            if z==self.voidValue:
                                z = self.voidSubstitution
                            if heightOffset is None and z<minHeight:
                                minHeight = z
                            # add a new vertex to the verts array
                            verts.append([xy[0], xy[1], z])
                            if not firstLatInterval and y==y2:
                                topNeighborIndex = lonIntervalVertsCounterValues[lonIntervalIndex] + x - x1
                                if x!=x1:
                                    if makeQuads:
                                        indices.append((vertsCounter, topNeighborIndex, topNeighborIndex-1, vertsCounter-1))
                                    else: # self.primitiveType == "triangle"
                                        indices.append((vertsCounter-1, topNeighborIndex, topNeighborIndex-1))
                                        indices.append((vertsCounter, topNeighborIndex, vertsCounter-1))
                                elif not firstLonInterval:
                                    leftNeighborIndex = prevLonIntervalVertsCounter - (y2-y1)*(prevXsize+1)
                                    leftTopNeighborIndex = topNeighborIndex-prevYsize*(x2-x1+1)-1
                                    if makeQuads:
                                        indices.append((vertsCounter, topNeighborIndex, leftTopNeighborIndex, leftNeighborIndex))
                                    else: # self.primitiveType == "triangle"
                                        indices.append((leftNeighborIndex, topNeighborIndex, leftTopNeighborIndex))
                                        indices.append((vertsCounter, topNeighborIndex, leftNeighborIndex))
                            elif not firstLonInterval and x==x1:
                                if y!=y2:
                                    leftNeighborIndex = prevLonIntervalVertsCounter - (y-y1)*(prevXsize+1)
                                    topNeighborIndex = vertsCounter-xSize-1
                                    leftTopNeighborIndex = leftNeighborIndex-prevXsize-1
                                    if makeQuads:
                                        indices.append((vertsCounter, topNeighborIndex, leftTopNeighborIndex, leftNeighborIndex))
                                    else: # self.primitiveType == "triangle"
                                        indices.append((leftNeighborIndex, topNeighborIndex, leftTopNeighborIndex))
                                        indices.append((vertsCounter, topNeighborIndex, leftNeighborIndex))
                            elif x>x1 and y<y2:
                                topNeighborIndex = vertsCounter-xSize-1
                                leftTopNeighborIndex = vertsCounter-xSize-2
                                if makeQuads:
                                    indices.append((vertsCounter, topNeighborIndex, leftTopNeighborIndex, vertsCounter-1))
                                else: # self.primitiveType == "triangle"
                                    indices.append((vertsCounter-1, topNeighborIndex, leftTopNeighborIndex))
                                    indices.append((vertsCounter, topNeighborIndex, vertsCounter-1))
                            vertsCounter += 1
                
                if firstLonInterval:
                    # we don't have an extra column anymore
                    firstLonInterval = 0
                # remembering vertsCounter value
                prevLonIntervalVertsCounter = vertsCounter - 1
                lonIntervalVertsCounterValues[lonIntervalIndex] = prevLonIntervalVertsCounter - xSize
                # remembering xSize
                prevXsize = xSize
            if firstLatInterval:
                firstLatInterval = 0
            # remembering ySize
            prevYsize = y2-y
        
        return minHeight if heightOffset is None else heightOffset
    
    def print(self, value):
        self.stateMessage = value
        if self.area:
            self.area.tag_redraw()
    
    def getExtentFromObject(self, obj, context):
        """
        Returns a tuple minLon, minLat, maxLon, maxLat
        """
        # transform <obj.bound_box> to the world system of coordinates
        bound_box = tuple(obj.matrix_world @ Vector(v) for v in obj.bound_box)
        bbox = []
        for i in (0,1):
            for f in (min, max):
                bbox.append(
                    f( bound_box, key=lambda v: v[i] )[i]
                )
        bbox = (
            self.projection.toGeographic(bbox[0], bbox[2]),
            self.projection.toGeographic(bbox[1], bbox[3])
        )
        # minLon, minLat, maxLon, maxLat
        return bbox[0][1], bbox[0][0], bbox[1][1], bbox[1][0]

    def loadExtensions(self, context):
        """
        Currently not used. Might be revisited later when a true extension appears
        """
        numExtensions = 0
        import sys
        # check if <bpyproj> is activated and is available in sys.modules
        self.bpyproj = "bpyproj" in context.preferences.addons and sys.modules.get("bpyproj")
        if self.bpyproj:
            numExtensions += 1
        return numExtensions
    
    def setProjection(self, lat, lon):
        import sys
        
        projection = None
        # check if <bpyproj> is activated and is available in sys.modules
        bpyproj = "bpyproj" in bpy.context.preferences.addons and sys.modules.get("bpyproj")
        if bpyproj:
            projection = bpyproj.getProjection(lat, lon)
        if not projection:
            from ..util.transverse_mercator import TransverseMercator
            # fall back to the Transverse Mercator
            projection = TransverseMercator(lat=lat, lon=lon)
        self.projection = projection
    
    def setMinAssetsVersion(self, strVersion):
        self.minAssetsVersion = BlenderApp.getAssetsVersionFromString(strVersion)
    
    @staticmethod
    def getAssetsVersionFromString(strVersion):
        from datetime import date
        version = strVersion.split('.')
        return date( int(version[0]), int(version[1]), int(version[2]) )
    
    @staticmethod
    def getAssetPackageList(assetsDir):
        with open(os.path.join(assetsDir, "asset_packages.json"), 'r') as jsonFile:
            apListJson = json.load(jsonFile)
        return apListJson["assetPackages"]


if "bpy" in sys.modules:
    app = BlenderApp()
