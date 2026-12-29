from collections import defaultdict
from itertools import tee, islice, cycle
from mathutils import Vector
from statistics import median

from ...defs.way_cluster_params import minNeighborLength, searchDist

from ..bundle_continuations import bundle_merge_pairs as _bundleMergePairs
from .item import Item
from .street import Street
from .section import Section
from .intersection import Intersection
from .connectors import IntConnector
from ...lib.CompGeom.chains import find_paths
from ...lib.CompGeom.PolyLine import PolyLine
from ...lib.CompGeom.LinePolygonClipper import LinePolygonClipper


# helper functions -----------------------------------------------
def cyclePairs(iterable):
    prevs, nexts = tee(iterable)
    prevs = islice(cycle(prevs), len(iterable) - 1, None)
    return zip(prevs,nexts)

def pairs(iterable):
    # iterable -> (p0,p1), (p1,p2), (p2, p3), ...
    p1, p2 = tee(iterable)
    next(p2, None)
    return zip(p1,p2)

def byPairs(iterable):
    "s -> (s0, s1), (s2, s3), (s4, s5), ..."
    a = iter(iterable)
    return zip(a,a)    

def pseudoangle(d):
    p = d[0]/(abs(d[0])+abs(d[1])) # -1 .. 1 increasing with x
    return 3 + p if d[1] < 0 else 1 - p 
# ----------------------------------------------------------------


class Bundle(Item):

    ID = 1  # Must not start with zero to get unambiguous connector indices!

    def __init__(self):
        super().__init__()
        self.id = Bundle.ID
        Bundle.ID += 1

        self._pred = None
        self._succ = None

        # References to bundle streets at arbitrary start (head) and end (tail) of the bundle.
        # These are ordered from left to right, relative to this direction of the bundle.
        self.streetsHead = []
        self.streetsTail = []

        # References to locations of street intersections at the head and the tail of the bundle.
        # The same order as for the streets above is used.
        self.headLocs = []
        self.tailLocs = []

    @property
    def pred(self):
        return self._pred

    @property
    def succ(self):
        return self._succ

    @pred.setter
    def pred(self,val):
        self._pred = val

    @succ.setter
    def succ(self,val):
        self._succ = val

    def debugInfo(self):
        hStreets = " ".join( [street.debugInfo()[:-2] for street in self.streetsHead] )
        if hStreets:
            hStreets = "H{{{0}}}".format(hStreets)
        tStreets = " ".join( [street.debugInfo()[:-2] for street in self.streetsTail] )
        if tStreets:
            tStreets = "T{{{0}}}".format(tStreets)
        return "B({0}){1}{2}".format(self.id, hStreets, tStreets)

    def plot(self, streetGenerator, doEnd = True):
        from ..debug import plt, plotEnd
        from .item import Section, SideLane, SymLane
        for iH,street in enumerate(self.streetsHead):
            p = street.head.polyline[0]
            plt.text(p[0],p[1]+1.5,'   S'+str(street.id)+' H '+str(iH),fontsize=10,color='green',ha='right', va='bottom')
            for item in street.iterItems():
                if isinstance(item,Section):
                    vertices = []
                    section = item
                    if section.valid:
                        section.polyline.plotWithArrows('k',1,0.5,'solid',False,950)
                        vertices.extend(section.centerline)
                        p = section.src
                        # plt.text(p[0],p[1]+1.3,' sect'+str(section.id),fontsize=10,color='k')
                if isinstance(item,SideLane):
                    p = item.location
                    plt.plot(p[0],p[1],'rs',markersize=8,zorder=999,markeredgecolor='green', markerfacecolor='cyan')
                    if self.debug:
                        plt.text(p[0]+2,p[1]-2,'Side '+str(item.id),color='green',fontsize=10,zorder=130,ha='left', va='top', clip_on=True)

                if isinstance(item,SymLane):
                    p = item.location
                    plt.plot(p[0],p[1],'rP',markersize=8,zorder=999,markeredgecolor='green', markerfacecolor='cyan')
                    if self.debug:
                        plt.text(p[0]+2,p[1]-2,'Sym '+str(item.id),color='green',fontsize=10,zorder=130,ha='left', va='top', clip_on=True)

        for iT,street in enumerate(self.streetsTail):
            if street in self.streetsHead:
                continue# already drawn
            p = street.head.polyline[0]
            plt.text(p[0],p[1]+1.5,'   S'+str(street.id)+' T '+str(iT),fontsize=10,color='green',ha='right', va='bottom')
            for item in street.iterItems():
                if isinstance(item,Section):
                    section = item
                    if section.valid:
                        section.polyline.plotWithArrows('k',1,0.5,'solid',False,950)
                        vertices.extend(section.centerline)
                        p = section.src
                        # plt.text(p[0],p[1]+1.3,' sect'+str(section.id),fontsize=10,color='k')

                if isinstance(item,SideLane):
                    p = item.location
                    plt.plot(p[0],p[1],'rs',markersize=8,zorder=999,markeredgecolor='green', markerfacecolor='cyan')
                    if self.debug:
                        plt.text(p[0]+2,p[1]-2,'Side '+str(item.id),color='green',fontsize=10,zorder=130,ha='left', va='top', clip_on=True)

                if isinstance(item,SymLane):
                    p = item.location
                    plt.plot(p[0],p[1],'rP',markersize=8,zorder=999,markeredgecolor='green', markerfacecolor='cyan')
                    if self.debug:
                        plt.text(p[0]+2,p[1]-2,'Sym '+str(item.id),color='green',fontsize=10,zorder=130,ha='left', va='top', clip_on=True)

        for iH,loc in enumerate(self.headLocs):
            plt.plot(loc[0],loc[1],'ro')
            plt.text(loc[0]+1,loc[1]-1, str(iH)+'H')
        for iT,loc in enumerate(self.tailLocs):
            plt.plot(loc[0],loc[1],'ro')
            plt.text(loc[0]+1,loc[1]-1, str(iT)+'T')

        for id,street in streetGenerator.streets.items():
            if street.bundle and street.bundle == self:
                for item in street.iterItems():
                    if street not in self.streetsHead and street not in self.streetsTail:
                        if isinstance(item,Section):
                            section = item
                            if section.valid:
                                section.polyline.plotWithArrows('r',1,0.5,'solid',False,950)
                                vertices.extend(section.centerline)
                                p = section.src
                                plt.text(p[0],p[1]+1.3,' sect'+str(section.id),fontsize=10,color='r')
 
        if doEnd:
            plotEnd()



def makePseudoMinor(streetGenerator, intersection, arriving, leaving):
    intersection.isMinor = True
    if intersection.location in streetGenerator.majorIntersections:
        del streetGenerator.majorIntersections[intersection.location]
    streetGenerator.minorIntersections[intersection.location] = intersection

    # Find a leaving major street (by connector <conn>)
    for conn in IntConnector.iterate_from(intersection.startConnector):
        if conn.item == leaving:
            break

    intersection.leaving = leaving

    # The circular list of connectors of this intersection is
    # ordered counter-clockwise. When we start with a leaving street,
    # the first streets are to the left.
    for conn in IntConnector.iterate_from(conn.succ):
        if conn.item != arriving:
            intersection.insertLeftConnector(conn)
        else:
            break # We found the arriving street

    intersection.arriving = arriving

    # Then, the streets to the right are collected
    for conn in IntConnector.iterate_from(conn.succ):
        if conn.item != leaving:
            intersection.insertRightConnector(conn)
        else:
            break # We found leaving street again

# Utilities ===================================================================
class StreetGroup():
    ID = 1
    def __init__(self,group):
        self.id = StreetGroup.ID
        StreetGroup.ID += 1

        self.group = group
        self.inner = []

    def __iter__(self):
        return iter(self.group)
    
    def __getitem__(self, key):
        return self.group[key]
    
    def remove(self,street):
        return self.group.remove(street)
    
    def append(self,street):
        return self.group.append(street)
    
    def extend(self,streetList):
        return self.group.extend(streetList)
    
    def sort(self):
        self.group = sorted(self.group, key=lambda x: x.length(), reverse=True)
    
    def __len__(self):
        return len(self.group)
    
    def __bool__(self):
        return len(self.group)>0
    
    def plot(self,color='blue',width=1,doEnd=False):
        from ..debug import plt, plotEnd
        for street in self.group:
            allVertices = []
            for item in street.iterItems():
                if isinstance(item, Section):
                    item.polyline.plotWithArrows(color,width,0.5,'solid',False,950)
                    allVertices.extend(item.centerline)
                if isinstance(item, Intersection):
                    p = item.location
                    if item.isMinor:
                        plt.plot(p[0],p[1],'bv',markersize=5,zorder=999,markeredgecolor='blue', markerfacecolor='blue')
                        plt.text(p[0],p[1],'  '+str(item.id),color='b',fontsize=8,zorder=960,ha='left', va='top', clip_on=True)
                    else:
                        plt.plot(p[0],p[1],'ro',markersize=5,zorder=999,markeredgecolor='red', markerfacecolor='orange')
                        plt.text(p[0],p[1],' '+str(item.id),color='r',fontsize=10,zorder=960,ha='left', va='top', clip_on=True)

            if len(allVertices):
                c = sum(allVertices,Vector((0,0))) / len(allVertices)
                plt.text(c[0],c[1],'S '+str(street.id),color='magenta',fontsize=12,zorder=130,ha='left', va='top', clip_on=True)
        if doEnd:
            plotEnd()

    def innerPlot(self,color='blue',width=1,doEnd=False):
        from ..debug import plt, plotEnd
        for street in self.inner:
            allVertices = []
            for item in street.iterItems():
                if isinstance(item, Section):
                    item.polyline.plotWithArrows(color,width,0.5,'dotted',False,950)
                    allVertices.extend(item.centerline)
            if len(allVertices):
                c = sum(allVertices,Vector((0,0))) / len(allVertices)
                plt.text(c[0],c[1],'S '+str(street.id),color='k',fontsize=10,zorder=130,ha='left', va='top', clip_on=True)
        if doEnd:
            plotEnd()

def bundleCenterline(street):
    """Return an open, non-revisiting candidate, or None for a cyclic path.

    The current Bundle preparation orders members between two distinct ends.
    Closed loops and paths returning to a previous control need another
    treatment; converting them to open paths by global deduplication invents
    parallel membership. Explicit roundabout/circular arcs are also parts of
    a ring, even when source junctions split it into individually open Sections.
    Pairing opposite arcs would incorrectly turn the traffic island into a
    divided-road median. This eligibility check does not remove the Street.
    Segment crossings are handled separately; this is not a simplicity proof.
    """
    if any(isinstance(item, Section) and item.tags.get('junction') in ('roundabout', 'circular')
           for item in street.iterItems()):
        return None
    vertices = list(street.iterCenterlineVertices())
    locations = {tuple(vertex[:2]) for vertex in vertices}
    if len(vertices) < 2 or len(locations) != len(vertices):
        return None
    return PolyLine(vertices)


def parallelToSample(sampleStreet, neighborStreet, clipper=None):

    def categoryOfStreet(street):
        for item in street.iterItems():
            if isinstance(item, Section):
                break
        return item.category


    sampleCenterline = bundleCenterline(sampleStreet)
    neighCenterline = bundleCenterline(neighborStreet)
    if sampleCenterline is None or neighCenterline is None:
        return False
    sampleCategory = categoryOfStreet(sampleStreet)
    # Create buffer polygon around the sample street with a width according
    # to the category of the sample street.
    bufferWidth = searchDist[sampleCategory]
    if clipper is None:
        # Create a line clipper using this polygon.
        bufferPoly = sampleCenterline.buffer(bufferWidth,bufferWidth)
        clipper = LinePolygonClipper(bufferPoly.verts)

    # If the centerline of this neighbor is longer than a minimal length, ...
    if neighCenterline.length() > minNeighborLength:
        # ... then clip it with the buffer polygon
        inLine, inLineLength, nrOfON = clipper.clipLine(neighCenterline[:])

        if inLineLength/neighCenterline.length() < 0.1:
            return False # discard short inside lines. At least 10% must be inside.

        # To check the quality of parallelism, some kind of "slope" relative
        # to the template's line is evaluated.
        p1, d1 = sampleCenterline.distTo(inLine[0][0])     # distance to start of inLine
        p2, d2 = sampleCenterline.distTo(inLine[-1][-1])   # distance to end of inLine
        slope = abs(d1-d2)/inLineLength if inLineLength else 1.

        # Conditions for acceptable inside line.
        # plotPureNetwork(self.sectionNetwork)
        if slope < 0.15 and min(d1,d2) <= bufferWidth and nrOfON <= 2:
            # Accept this pair as parallel.
            return True
    return False

# The order is given first by the x-coordinate of the location and then by the
# y-coordinate, if the difference in x-direction is larger than in y-direction
# and reversed, if not.
def forwardOrder(p0,p1):
    d = p1-p0
    if abs(d[0]) > abs(d[1]):   # compare x first
        return (p0[0],p0[1]) < (p1[0],p1[1])
    else:                       # compare y first
        return (p0[1],p0[0]) < (p1[1],p1[0])

def isHairpinBend(arriving, leaving):
    v0 = arriving.tail.centerline[-1] - arriving.tail.centerline[-2]
    v0 /= v0.length
    v1 = leaving.head.centerline[1] - leaving.head.centerline[0]
    v1 /= v1.length
    return v0.dot(v1) < -0.5

def locationsInGroup(streetGroup):
    streetEnds = defaultdict(list)  # Holds lists of streets at locations of their ends
    intersections = dict()                 # Holds intersection for locations
    hairpins = dict()
    for street in streetGroup:
        streetEnds[street.src].append(street)
        streetEnds[street.dst].append(street)
        intersections[street.src] = street.pred.intersection if street.pred else None
        intersections[street.dst] = street.succ.intersection if street.succ else None

    for p, streets in streetEnds.items():
        hairpins[p] = len(streets) == 2 and isHairpinBend(streets[0],streets[1])

    return streetEnds, intersections, hairpins

# see https://github.com/prochitecture/blosm/issues/104#issuecomment-2322836476
# Concatenates streets of a group of parallel streets into longer streets using
# minor intersections where possible. A valid patlong street consists of streets
# where each intersection is visited exactly twice, once as an source (src) and
# once as a destination (dst). Long streets stop at branching intersections
# (intersections with more than one incoming or outgoing street belonging to the
# streetGroup), at intersections in <groupIntersections>, that are common to other
# street groups, or at endpoints.
# 
# Major intersections along a long street are converted to minor intersections.
# 
def mergePseudoMinors(streetGenerator, streetGroup, groupIntersections):
    # Prepare a list of streets belonging to the street group as edges
    # of a graph, which are tuples of the form (src, dst, street).
    streets = []
    for street in streetGroup:
        streets.append( (street.src,street.dst,street) )


    # Propose initial chains of streets to be concatenated to long streets
    initial_chains = find_paths(streets)


    # Use only chains with more than one street. Split these chains at hairpins
    # and at intersections with other street groups, stored in <groupIntersections>.
    # 
    # Hairpinss arrive at ends of streets in street groups, if two streets create
    # a peak with a small angle, like this:
    #           ----------<----------
    #          /
    #         o  <-- Hairpin
    #          \
    #           ---------->---------
    chains = []
    for initial_chain in initial_chains:
        chain = []
        if len(initial_chain) > 1:
            for i, (edge0,edge1) in enumerate(pairs(initial_chain)):
                chain.append(edge0)
                intersectsWithOtherGroup = set(groupIntersections[edge0[1]]) - set([streetGroup.id])
                if isHairpinBend(edge0[2], edge1[2]) or intersectsWithOtherGroup :
                    chains.append(chain)
                    chain = []
            chain.append(edge1)
            chains.append(chain)


    #  Streets in chains are now concatenated. Eventual major intersections between these streete
    # are converted to minor ones.
    replacedStreets = set() # Streets that have been replaced by a longer street.
    modifiedIsects = set()  # Major intersections, that have been transformed to pseudo minor ones.
    newLongStreets = []     # Merged long streets.
    # find_paths visits an unordered set of start nodes. Allocate the derived
    # Street IDs in source-ID order while retaining each path's direction.
    for chain in sorted(chains, key=lambda path: tuple(edge[2].id for edge in path)):
        if len(chain) > 1:
            # Create a long street for the concatenation
            longStreet = Street(None,None)
            for i, (edge0,edge1) in enumerate(pairs(chain)):
                # Extract pairs of arriving and leaving streets from chain
                arriving = edge0[2]
                leaving = edge1[2]
                
                # If the arriving street has not yet been processed
                if arriving not in replacedStreets:
                    # Only the first member supplies the outer start connector.
                    # Later predecessors belong to junctions inside the chain;
                    # using one here also turns a genuine free start into a link.
                    if longStreet.head is None:
                        longStreet.pred = arriving.pred
                    # Insert it at the end of the long street
                    longStreet.insertStreetEnd(arriving)
                    replacedStreets.add(arriving)

                    # If there is an intersection at the end of the arriving street,
                    # make it minor if it is major and insert it at the end of the
                    # long street.
                    if arriving.succ:
                        intersection = arriving.succ.intersection
                        if not intersection.isMinor:
                            makePseudoMinor(streetGenerator, intersection, arriving, leaving)

                        # Adapt this intersection and insert it at the end of the long street.                             
                        modifiedIsects.add(intersection)
                        intersection.street = longStreet
                        longStreet.insertEnd(intersection)

                        # If the last pair of streets is reached, the leaving street is inserted.
                        if i >= len(chain) - 2:
                            longStreet.insertStreetEnd(leaving)
                            replacedStreets.add(leaving)
                            break
                    else:
                        break

            # Add this long street to the list of long streets for bookkeeping.
            newLongStreets.append(longStreet)

    # Some bookkeeping, adapt the street group in <streetGroup>.
    for street in replacedStreets:
        del streetGenerator.streets[street.id]
        streetGroup.remove(street)

    for longStreet in newLongStreets:
        # adjust connectors of adjacent major intersections
        if longStreet.pred:
            longStreet.pred.item = longStreet
        if longStreet.succ:
            longStreet.succ.item = longStreet
        streetGenerator.streets[longStreet.id] = longStreet
        streetGroup.append(longStreet)

    for isect in modifiedIsects:
        if isect.id in streetGenerator.majorIntersections:
            del streetGenerator.majorIntersections[isect.location]
        streetGenerator.minorIntersections[isect.location] = isect

def _longitudinalGroupLink(street, group):
    """An original forward continuation is not a transverse Bundle splitter.

    Overlapping *candidate* groups can mark both ends of a short carriageway
    segment as crossings of another group. Removing that segment cuts one
    lateral chain in half and can leave a one-member pseudo-Bundle. Prove a
    unique, nearly straight, directed continuation at the original endpoint;
    nearby endpoints and ambiguous forks are deliberately insufficient.
    This does not infer a new connection or combine the original Streets.
    """
    if street.src == street.dst:
        return False
    found = False
    for point, end in ((street.src, 0), (street.dst, 1)):
        neighbors = [s for s in group if s is not street and point in (s.src, s.dst)]
        if not neighbors:
            continue
        aligned = [s for s in neighbors
                   if (s.dst == point if end == 0 else s.src == point)
                   and street.endUnitVecAt(point).dot(s.endUnitVecAt(point)) <= -0.9396926207859084]
        if len(aligned) != 1:
            return False
        found = True
    return found


def removeSplittingStreets(streetGenerator,gIndex, streetGroup, groupIntersections):
    # <groupIntersections> holds intersections between streets 
    # of different groups. The dictionary key is the location
    # of the intersection and its  lists contain the indices
    # of the groups that intersect there.
    
    # Sometimes, createParallelStreets() is not stopped by intersections with
    # other bundles and delivers streets, that pass these intersections. In
    # such a situation, its  proposed group has to be split into two groups, while
    # the splitting streets at the intersection have to be removed.
    #
    # Splitting streets can be identified as streets, that cross the same
    # common bundle at both ends src and dst.
    splittingStreets = StreetGroup([])
    streetEnds, _, hairpins = locationsInGroup(streetGroup)
    for street in streetGroup:
        if street.src in groupIntersections and street.dst in groupIntersections:
            # Set of group indices of external group intersections at src of street
            srcSet = {indx for indx in groupIntersections[street.src] if indx != gIndex}
            # Set of group indices of external group intersections at dst of street
            dstSet = {indx for indx in groupIntersections[street.dst] if indx != gIndex}
            # Common group indices for both ends
            commonSet = srcSet.intersection(dstSet)
            if commonSet and not _longitudinalGroupLink(street, streetGroup):
                splittingStreets.append(street)

    # Two new groups <srcGroup> and <dstGroup> are created.
    srcGroup = StreetGroup([])
    dstGroup = StreetGroup([])
    wasSplit = False
    # Do not remove the complete group, only part of it
    if splittingStreets and len(splittingStreets) < len(streetGroup):
        wasSplit = True
        for street in splittingStreets:
            fwd = forwardOrder(street.src,street.dst)
            h, t = (street.src, street.dst) if fwd else (street.dst, street.src)
            srcGroup.extend([s for s in streetGroup if s not in splittingStreets and h in [s.src, s.dst]])
            dstGroup.extend([s for s in streetGroup if s not in splittingStreets and t in [s.src, s.dst]])

    # Remove any duplicates
    srcGroup = StreetGroup(list(set(srcGroup)))
    dstGroup = StreetGroup(list(set(dstGroup)))

    # # Sometimes (often at the scene border), short tails remain between the
    # # last intersection and the border. These ends are removed from the group.
    # for group in ([srcGroup, dstGroup] if wasSplit else [streetGroup]):
    #     # Check if intermediate intersections exist
    #     streetEnds, _, hairpins = locationsInGroup(group)
    #     hasIntermediates = any(len(end)>1 for end in streetEnds.values())

    #     while hasIntermediates:
    #         hasIntermediates = False
    #         for p,streets in streetEnds.items():
    #             if len(streets)==2 and not hairpins[p]:
    #                 smallestStreet = min(streets, key = lambda x: x.length())
    #                 if smallestStreet in group:
    #                     group.remove(smallestStreet)
    #                 # print('Street ', smallestStreet.id, ' of length ', smallestStreet.length(), ' removed')
    #                 streetEnds, _, hairpins = locationsInGroup(group)
    #                 hasIntermediates = any(len(end)>1 for end in streetEnds.values())
    #                 break

    # There may be streets, that are not part of srcGroup or dstGroup and neither
    # of splittingStreets. These may become "inner" streets, marked later by an 
    # attribute <bundle> of Street, which references the bundle they belong to.

    remainingStreets = set()
    if wasSplit:
        # Find the streets and their ends of streetGroup, that are not in srcGroup, 
        # dstGroup or splittingStreets.
        remainingStreets = set(streetGroup).difference(srcGroup).difference(dstGroup).difference(splittingStreets)
        remainingStreetsEnds =  {p for s in remainingStreets for p in [s.src,s.dst]}

        # Find streets in remainingStreets, that are connected to streets in the srcGroup.
        # These are potential inner streets of this group.
        srcStreetEnds = {p for s in srcGroup for p in [s.src,s.dst]}
        srcCommonEnds = srcStreetEnds.intersection(remainingStreetsEnds)
        innerStreets = [s for s in remainingStreets if s.src in srcCommonEnds or s.dst in srcCommonEnds]
        for iS in innerStreets:
            if iS.src in srcCommonEnds:
                iS.pred = None
            if iS.dst in srcCommonEnds:
                iS.succ = None

        # They can only be accepted, when they point to the inner side of the group.
        # The angle between the outer streets (those that belong to the srcGroup) 
        # and the inner streets must be less than 45° (cos(45°)~=0.707)
        outerStreets = [s for s in streetGroup if (s.src in srcCommonEnds or s.dst in srcCommonEnds) and s not in innerStreets]
        for common in srcCommonEnds:
            vec0 = [(s.endUnitVecAt(common),s) for s in innerStreets if common in [s.src,s.dst]][0]
            vec1 = [(s.endUnitVecAt(common),s) for s in outerStreets if common in [s.src,s.dst]][0]
            if vec0[0].dot(vec1[0]) > 0.707:    # dot product of unit vectors is cosine of angle
                srcGroup.inner.append(vec0[1])

        # Eliminate processed ends
        remainingStreetsEnds = remainingStreetsEnds.difference(srcCommonEnds)

        # Sometimes, there are more inner streets, that are connected to the
        # inner streets which we have just found.   
        innerStreetEnds = {p for s in srcGroup.inner for p in [s.src,s.dst]}
        innerCommonEnds = innerStreetEnds.intersection(remainingStreetsEnds)
        extendedEnds = [s for s in remainingStreets if (s.src in innerCommonEnds or 
                        s.dst in innerCommonEnds) and s not in srcGroup.inner]
        srcGroup.inner.extend(extendedEnds)
        # Eliminate processed ends
        remainingStreetsEnds = remainingStreetsEnds.difference(extendedEnds)

        # Find streets in remainingStreets, that are connected to streets in the dstGroup.
        # These are potential inner streets of this group.
        dstStreetEnds = {p for s in dstGroup for p in [s.src,s.dst]}
        dstCommonEnds = dstStreetEnds.intersection(remainingStreetsEnds)
        innerStreets = [s for s in remainingStreets if s.src in dstCommonEnds or s.dst in dstCommonEnds]
        for iS in innerStreets:
            if iS.src in dstCommonEnds:
                iS.pred = None
            if iS.dst in dstCommonEnds:
                iS.succ = None

        # They can only be accepted, when they point to the inner side of the group.
        # The angle between the outer streets (those that belong to the srcGroup) 
        # and the inner streets must be less than 45° (cos(45°)~=0.707)
        outerStreets = [s for s in streetGroup if (s.src in dstCommonEnds or s.dst in dstCommonEnds) and s not in innerStreets]
        for common in dstCommonEnds:
            vec0 = [(s.endUnitVecAt(common),s) for s in innerStreets if common in [s.src,s.dst]][0]
            vec1 = [(s.endUnitVecAt(common),s) for s in outerStreets if common in [s.src,s.dst]][0]
            if vec0[0].dot(vec1[0]) > 0.707:    # dot product of unit vectors is cosine of angle
                dstGroup.inner.append(vec0[1])

        # Eliminate processed ends
        remainingStreetsEnds = remainingStreetsEnds.difference(dstCommonEnds)

        # Sometimes, there are more inner streets, that are connected to the
        # inner streets which we have just found.   
        innerStreetEnds = {p for s in dstGroup.inner for p in [s.src,s.dst]}
        innerCommonEnds = innerStreetEnds.intersection(remainingStreetsEnds)
        extendedEnds = [s for s in remainingStreets if (s.src in innerCommonEnds or 
                                s.dst in innerCommonEnds) and s not in dstGroup.inner]
        dstGroup.inner.extend(extendedEnds)



    # If split, access all remaining streets, that are connected to the streets in the groups
    if wasSplit:
        remaining = set(streetGroup).difference(srcGroup).difference(dstGroup).difference(splittingStreets)
        remaining = remaining.difference(srcGroup.inner).difference(dstGroup.inner)

        connected = []
        for street in srcGroup:
            connected.extend([s for s in remaining if s.src in [street.src, street.dst]])
            connected.extend([s for s in remaining if s.dst in [street.src, street.dst]])
        srcGroup.extend(connected)

        remaining = remaining.difference(srcGroup)
        connected = []
        for street in dstGroup:
            connected.extend([s for s in remaining if s.src in [street.src, street.dst]])
            connected.extend([s for s in remaining if s.dst in [street.src, street.dst]])
        dstGroup.extend(connected)


    return wasSplit, [srcGroup, dstGroup], splittingStreets

def _bundleContinuationLocations(streetGroup):
    """Identify internal directed joins, not additional lateral members.

    A Street can stop at another Bundle's junction while its carriageway
    continues through this group. The original major intersection must remain,
    but it is neither end of this Bundle. Use exact source incidences, never
    nearby coordinates. Branches, hairpins, changes of the existing Bundle
    direction and cyclic components keep their existing terminal treatment.
    """
    incident = defaultdict(list)
    for street in streetGroup:
        incident[street.src].append((street, True))
        incident[street.dst].append((street, False))
    candidates = set()
    for point, ends in incident.items():
        if len(ends) != 2 or ends[0][0] is ends[1][0] or ends[0][1] == ends[1][1]:
            continue
        arriving = next(street for street, leaving in ends if not leaving)
        leaving = next(street for street, leaving in ends if leaving)
        if (not isHairpinBend(arriving, leaving) and
                forwardOrder(arriving.src, arriving.dst) == forwardOrder(leaving.src, leaving.dst)):
            candidates.add(point)
    # A closed component has no distinct Bundle terminals. Do not manufacture
    # an arbitrary cut in it or let the head/tail sorter receive empty lists.
    unseen = set(incident)
    while unseen:
        todo = [next(iter(unseen))]; component = set(); component_streets = set()
        while todo:
            point = todo.pop()
            if point in component:
                continue
            component.add(point)
            for street, _ in incident[point]:
                component_streets.add(street)
                todo.extend(p for p in (street.src, street.dst) if p not in component)
        unseen.difference_update(component)
        if len(component_streets) >= len(component):
            candidates.difference_update(component)
    return candidates


def orderHeadTail(streetGroup):
    streetEnds, _, hairpins = locationsInGroup(streetGroup)
    continuations = _bundleContinuationLocations(streetGroup)

    def removeOutliers(firstEnds):
        if len(firstEnds) < 2:
            return firstEnds, []
        locations =  [e['firstVert'] for e in firstEnds]
        medLocation = Vector(( median([x[0] for x in locations]),median([y[1] for y in locations]) ))
        medDistances = [(loc-medLocation).length for loc in locations]
        medDistance = median(medDistances)
        if medDistance==0.0:
            return firstEnds, []
        score = [abs(distance/medDistance) for distance in medDistances]
        inliers = [firstEnds[i] for i,s in enumerate(score) if s < 15.]
        # outlierLocations = [locations[i] for i,s in enumerate(score) if s >= 2.]
        outliers = [firstEnds[i] for i,s in enumerate(score) if s >= 15.]
        return inliers, outliers

    # Try to find starts and ends of the streets relative to the bundle. This 
    # 'forwardOrder' determines also the direction of the bundle. See this
    # function above.
    head = []
    tail = []
    for street in streetGroup:
        fwd = forwardOrder(street.src,street.dst)
        h, t = (street.src, street.dst) if fwd else (street.dst, street.src)
        if h not in continuations and (len(streetEnds[h])<3 or hairpins[h]):
                head.append({'street':street, 'firstVert':h, 'lastVert':t, 'fwd':fwd})
        if t not in continuations and (len(streetEnds[t])<3 or hairpins[t]):
                tail.append({'street':street, 'firstVert':t, 'lastVert':h, 'fwd':fwd})
    # print('head',[h['street'].id for h in head])
    # print('tail',[h['street'].id for h in tail])

    # Endpoints as future heads or tails of a bundle may be too far from their group
    # and need to be removed as outliers.
    newHead, outliersH = removeOutliers(head)
    newTail, outliersT = removeOutliers(tail)
    if len(head) > 2:
        # If an outlier at one end is connected to a head or tail at the other end of the group,
        # this other end and the whole street have to be removed.
        for endH in outliersH:
            removeInTail = []
            for startT in tail:
                if endH['lastVert'] == startT['firstVert']:
                    # More than one tail may share this location. Remove the
                    # outlying Street once while processing all affected ends.
                    if endH['street'] in streetGroup.group:
                        streetGroup.group.remove(endH['street'])
                    removeInTail.append(startT)
            for startT in removeInTail:
                if startT in newTail:
                    newTail.remove(startT)
        head = newHead

    if len(tail) > 2:
        # If an outlier at one end is connected to a head or tail at the other end of the group,
        # this other end and the whole street have to be removed.
        for endT in outliersT:
            removeInHead = []
            for startH in head:
                if endT['lastVert'] == startH['firstVert']:
                    if endT['street'] in streetGroup.group:
                        streetGroup.group.remove(endT['street'])
                    removeInHead.append(startH)
            for startH in removeInHead:
                if startH in newHead:
                    newHead.remove(startH)
        tail = newTail

    # print('head',[h['street'].id for h in head])
    # print('tail',[h['street'].id for h in tail])

    # The streets in head and tail have to be ordered from left to right.
    # The vector of the first segment of an arbitrary street is turned 
    # perpendicularly to the right and all points at this end of the bundle
    # are projected onto this vector, delivering some kind of a line parameter t.
    # The lines are then sorted by increasing values of this parameter, which
    # orders them from left to right, seen in the direction of the bundle.

    # Process head (start) of the future bundle
    arbStreet = head[0]['street']   # arbitrary street at the bundle's head
    # forwardVector points from the head into the bundle.
    fwd = forwardOrder(arbStreet.src,arbStreet.dst)
    srcVec, dstVec = arbStreet.endVectors()
    forwardVector = srcVec if fwd else dstVec
    
    # the origin of this vector
    p0 = arbStreet.src if fwd else arbStreet.dst

    # perp is perpendicular to the forwardVector, turned to the right
    perp = Vector((forwardVector[1],-forwardVector[0])) 

    # sort streets along perp from left to right
    sortedIndices = sorted( (i for i in range(len(head))),  key=lambda i: ( head[i]['firstVert'] - p0).dot(perp) )
    head = [head[i] for i in sortedIndices]

    # Process tail (end) of the bundle
    # take an aribtrary street
    arbStreet = tail[0]['street']   # arbitrary street at the bundle's tail

    # forwardVector point from tail out of the bundle
    fwd = forwardOrder(arbStreet.src,arbStreet.dst)
    srcVec, dstVec = arbStreet.endVectors()
    forwardVector = -dstVec if fwd else -srcVec
    
    # the origin of this vector
    p0 = arbStreet.dst if fwd else arbStreet.src

    # perp is perpendicular to forwardVector, turned to the right
    perp = Vector((forwardVector[1],-forwardVector[0])) 

    # Tail records store the local endpoint in firstVert. Projecting lastVert
    # would sort the remote heads in this tail frame; a curved Bundle can then
    # acquire a false change of lateral order despite non-crossing members.
    sortedIndices = sorted( (i for i in range(len(tail))),  key=lambda i: ( tail[i]['firstVert'] - p0).dot(perp) )
    tail = [tail[i] for i in sortedIndices]

    return head, tail

def findInnerStreets(streetGroup,leftHandTraffic):
    def innerNodes(street):
        nodeIDs = set()
        for item in street.iterItems():
            if isinstance(item,Intersection):
                nodeIDs.add(item.id)
        return nodeIDs

    def lastIsectSeenFrom(node, street):
        if node.location == street.src:
            if street.succ:
                return street.succ.intersection
            else:
                return None
        else:
            if street.pred:
                return street.pred.intersection
            else:
                return None
        
    # Find all intersections that lead to inner streets
    innerIsects = dict()
    for street in streetGroup:
            for item in street.iterItems():
                if isinstance(item,Intersection):
                        if not item.isMinor:
                            print('!!!!!!')
                        # Inner streets leave to the left if lefthand traffic, else to the right
                        iterator = IntConnector.iterate_from(item.leftHead) if leftHandTraffic else \
                                   IntConnector.iterate_from(item.rightHead)
                        for intConn in iterator:
                            innerIsects[intConn.intersection] = intConn.item

    innerStreets = set()
    bundleIsects = set()
    for intersection, innerStreet in innerIsects.items():
        innerStreets.add(innerStreet)
        # Maybe this inner street has inner (minor) intersections
        # bundleIsects.union( innerNodes(innerStreet) )
        lastIsect = lastIsectSeenFrom(intConn.intersection,innerStreet)
        if lastIsect and lastIsect not in innerIsects:
            bundleIsects.add(lastIsect)

    additionalStreets = set()
    for item in bundleIsects:
        if item.isMinor:
            for intConn in IntConnector.iterate_from(item.leftHead):
                if intConn.item not in innerStreets:
                    innerStreets.add(intConn.item)
                    additionalStreets.add(intConn.item)
            for intConn in IntConnector.iterate_from(item.rightHead):
                if intConn.item not in innerStreets:
                    innerStreets.add(intConn.item)
                    additionalStreets.add(intConn.item)
            if item.street not in innerStreets:
                innerStreets.add(item.street)
                additionalStreets.add(item.arriving)
        else:
            for intConn in item:
                if intConn.item not in innerStreets:
                    innerStreets.add(intConn.item)
                    additionalStreets.add(intConn.item)

    for street in streetGroup.inner:
        innerStreets.add(street)

    return innerStreets

def canBeMerged(streetGenerator, involvedBundles):
    # When two bundles meet, they can be merged, if there are
    # no inner streets between them at the intersection area.
    pairs = _bundleMergePairs(involvedBundles)
    if pairs is None:
        return False

    # Find the end-points of both streets (see below) and the street
    # at the left border of bundle 0.
    a, arriving, leaving = pairs[0]
    c = pairs[1][0]

    # Check, if the inner streets would be on the left or the right of street0.
    #
    #     checkLeft: True                             checkLeft: False
    #  ============c============  street1          ============a===b========> street0
    #  bundle0     |     bundle1             or    bundle0     |      bundle1 
    #  ============a===b========> street0          ============c============  street1

    b = leaving.head.polyline[1]
    checkLeft = (b[0] - a[0])*(c[1] - a[1]) - (b[1] - a[1])*(c[0] - a[0]) > 0.

    # if a in streetGenerator.majorIntersections:
    intersection = streetGenerator.majorIntersections[a]
    # elif a in streetGenerator.minorIntersections:
    #     intersection = streetGenerator.minorIntersections[a]

    initialStreet, followStreet = (leaving, arriving) if checkLeft else (arriving, leaving)

    # Find the initial street
    for conn in IntConnector.iterate_from(intersection.startConnector):
        if conn.item == initialStreet:
            break

    # The circular list of connectors of this intersection is
    # ordered counter-clockwise. When we start with the initial street,
    # all the streets, that are not the followStreet street, inner streets.
    isMergable = True
    for conn in IntConnector.iterate_from(conn.succ):
        if conn.item == followStreet:
            break
        isMergable = False
        break

    return isMergable

def joinBundles(streetGenerator, arrivingBundle, leavingBundle, forward):
    # Join the arrivingBundle and the leavingBundle. The direction of leavingBundle is given
    # is given by <forward>.

    # The locations at the end of the arrivingBundle are the same as those
    # at the start of the leavingBundle to be joined. Remove duplicates.
    locations = set(arrivingBundle.tailLocs)

    # Find the leaving streets of bundle1
    nearStreets, farStreets = (leavingBundle.streetsHead, leavingBundle.streetsTail) if forward \
                               else (leavingBundle.streetsTail, leavingBundle.streetsHead)

    # Check every location for streets 
    mergedStreets = []
    for location in locations:

        srcStreets = [s for s in arrivingBundle.streetsTail if s.src==location or s.dst==location]
        dstStreets = [s for s in nearStreets if s.src==location or s.dst==location]

        if len(srcStreets)>1 or len(dstStreets)>1:
            # Multiple streets are at the same location. The intersection remains
            # as it is. Do nothing.
            pass
        else:
            # The arriving street of the incoming bundle is continued by a leaving street
            # of the leaving bundle. They can be merged to one longer street by concatenation
            # of the leaving street to the end of the arrivng street.
            arrivingStreet = srcStreets[0]
            leavingStreet = dstStreets[0]
            if location in streetGenerator.majorIntersections:
                intersection = streetGenerator.majorIntersections[location]
                makePseudoMinor(streetGenerator, intersection, arrivingStreet, leavingStreet)
            else:
                intersection = streetGenerator.minorIntersections[location]
            arrivingStreet.insertEnd(intersection)
            arrivingStreet.insertStreetEnd(leavingStreet)
            if arrivingStreet.succ:
                arrivingStreet.succ.item = leavingStreet

            # In the case of the leaving street ending at the far end of the leaving bundle,
            # its attribute in either <streetsHead> or <streetsTail> of the bundle has to be updated.
            # The attributes <headLocs> or <tailLocs> remain unchanged.        
            if leavingStreet in farStreets:
                if forward:
                    leavingBundle.streetsTail = [arrivingStreet if x == leavingStreet else x for x in leavingBundle.streetsTail]
                else:
                    leavingBundle.streetsHead = [arrivingStreet if x == leavingStreet else x for x in leavingBundle.streetsHead]

            # The linkt to the bundle of leavingStreet has to be set to the concatenated
            # bundle <arrivingBundle>.
            leavingStreet.bundle = arrivingBundle

    # the end attributes of the leaving bundle have to be copied to the the concatenated bundle,
    # and the leaving bundle has to be removed.
    arrivingBundle.streetsTail = farStreets
    arrivingBundle.tailLocs = leavingBundle.tailLocs if forward else leavingBundle.headLocs
    if leavingBundle.id in streetGenerator.bundles:
            del streetGenerator.bundles[leavingBundle.id]
    for id,street in streetGenerator.streets.items():
        if street.bundle == leavingBundle:
            street.bundle = arrivingBundle
    # arrivingBundle.plot(streetGenerator)
    return arrivingBundle
 


def mergeBundles(streetGenerator,involvedBundles):
    # TODO: bundle attribute of inner streets

    # data for bundle 0 from left to right, relative to bundle
    bundleList = list(involvedBundles.items())
    (bundle0, streetData0), (bundle1, streetData1) = bundleList

    pairs = _bundleMergePairs(involvedBundles)
    if pairs is None:
        raise ValueError('Bundle merge requires two unambiguous original continuations')
    end0left, arriving0, leaving0 = pairs[0]
    intersection0 = streetGenerator.majorIntersections[end0left]
    end0right, arriving1, leaving1 = pairs[1]
    intersection1 = streetGenerator.majorIntersections[end0right]

    # merge these adajacent streets by pseudo minors
    mergedStreets = []

    longStreet = Street(arriving0.src,arriving0.dst)
    longStreet.insertStreetEnd(arriving0)
    longStreet.pred = arriving0.pred
    if longStreet.pred:
        longStreet.pred.item = longStreet
    makePseudoMinor(streetGenerator, intersection0, arriving0, leaving0)
    longStreet.insertEnd(intersection0)
    longStreet.insertStreetEnd(leaving0)
    if longStreet.succ:
        longStreet.succ.item = longStreet
    mergedStreets.append(longStreet)

    longStreet = Street(arriving1.src,arriving1.dst)
    longStreet.insertStreetEnd(arriving1)
    longStreet.pred = arriving1.pred
    if longStreet.pred:
        longStreet.pred.item = longStreet
    makePseudoMinor(streetGenerator, intersection1, arriving1, leaving1)
    longStreet.insertEnd(intersection1)
    longStreet.insertStreetEnd(leaving1)
    if longStreet.succ:
        longStreet.succ.item = longStreet
    mergedStreets.append(longStreet)

    if arriving0.id in streetGenerator.streets:
        del streetGenerator.streets[arriving0.id]
    if arriving1.id in streetGenerator.streets:
        del streetGenerator.streets[arriving1.id]
    if leaving0.id in streetGenerator.streets:
        del streetGenerator.streets[leaving0.id]
    if leaving1.id in streetGenerator.streets:
        del streetGenerator.streets[leaving1.id]

    head, tail = orderHeadTail(mergedStreets)

    mergedBundle = Bundle()
    for item in head:
        street = item['street']
        street.bundle = mergedBundle
        mergedBundle.streetsHead.append(street)
        mergedBundle.headLocs.append(item['firstVert'])
    for item in tail:
        street = item['street']
        street.bundle = mergedBundle
        mergedBundle.streetsTail.append(street)
        mergedBundle.tailLocs.append(item['firstVert'])

    streetGenerator.bundles[mergedBundle.id] = mergedBundle
    for street in mergedStreets:
        if street.id not in streetGenerator.streets:
            streetGenerator.streets[street.id] = street

    # Bookkeeping:
    # remove old bundles
    for bundle,_ in involvedBundles.items():
        if bundle.id in streetGenerator.bundles:
            del streetGenerator.bundles[bundle.id]
    # Redirect inner streets, if any
    for _,street in streetGenerator.streets.items():
        if street.bundle in [bundle0, bundle1]:
            street.bundle = mergedBundle

def intersectBundles(streetGenerator,involvedBundles):
    if len(involvedBundles) == 2:
        twoBundleIntersection(streetGenerator,involvedBundles)
    elif len(involvedBundles) > 2:
        multiBundleIntersection(streetGenerator,involvedBundles)
    else:
        return

def twoBundleIntersection(streetGenerator,involvedBundles):
    bundleStreets = set()
    ends = set()
    for _,data in involvedBundles.items():
        bundleStreets = bundleStreets.union( set(item['street'] for item in data) )
        ends = ends.union( set(item['end'] for item in data) )

    # find streets, that do not belong to the bundle
    externalStreets = set()
    for end in ends:
        if end in streetGenerator.majorIntersections:
            intersection = streetGenerator.majorIntersections[end]
            for intSec in intersection:
                if intSec.item not in bundleStreets:
                    externalStreets.add(intSec.item)

    # Now, we have to find, which external streets are between the
    # outer borders of the bundles. These must be removed.
    bundleList = list(involvedBundles.items())
    (bundle0, data0), (bundle1, data1) = bundleList

    # Find the border streets and their end points for the first bundle.
    type = data0[0]['type']
    leftStreet = data0[0]['street'] if type=='head' else data0[-1]['street']
    leftEnd = data0[0]['end'] if type=='head' else data0[-1]['end']
    leftFirst = leftStreet.head.polyline[1] if leftStreet.src==leftEnd else leftStreet.tail.polyline[-2]
    rightStreet = data0[-1]['street'] if type=='head' else data0[0]['street']
    rightEnd = data0[-1]['end'] if type=='head' else data0[0]['end']
    rightFirst = rightStreet.head.polyline[1] if rightStreet.src==rightEnd else rightStreet.tail.polyline[-2]

    # Now, we are able to determine, if a point <o> is between the border streets. 
    # It must be right of a-b and left of c-d, if
    # a: leftEnd, b: leftFirst, c: rightEnd, d: rightFirst
    #
    #  ============a===b========  leftStreet          ============a============> leftStreet
    #              |                                              |         
    #              |         bundle            and                |        bundle
    #              |     o                                        |     o 
    #  ============c============> rightStreet         ============c===d======== rightStreet
    #                    o_isRightOfLeft                                o_isLeftOfRight

    # Let's check that for the endpoints of the external Streets.
    a = leftEnd
    b = leftFirst
    c = rightEnd
    d = rightFirst
    epsilon = 1.e-5
    streetsLeftOfBundle = []
    streetsRightOfBundle = []
    for street in externalStreets:
        o = street.src if street.dst in ends else street.dst
        o_isRightOfLeft = (b[0] - a[0])*(o[1] - a[1]) - (b[1] - a[1])*(o[0] - a[0]) <=  epsilon
        o_isLeftOfRight = (d[0] - c[0])*(o[1] - c[1]) - (d[1] - c[1])*(o[0] - c[0]) >= -epsilon
        # print( o_isRightOfLeft, o_isLeftOfRight)
        # from ..debug import plt, plotQualifiedNetwork, randomColor, plotEnd
        # plt.close()
        # plt.plot([a[0],b[0]],[a[1],b[1]],'g',linewidth=4,zorder=950)
        # plt.plot([c[0],d[0]],[c[1],d[1]],'r',linewidth=4,zorder=950)
        # plt.plot(a[0],a[1],'go',zorder=950)
        # plt.plot(c[0],c[1],'ro',zorder=950)
        # plt.plot(o[0],o[1],'kX',markersize=12,zorder=950)
        # plotEnd()
        if o_isRightOfLeft and o_isLeftOfRight:
            # The street is inside the bundle, remove it
            if street.id in streetGenerator.streets:
                del streetGenerator.streets[street.id]
        elif o_isLeftOfRight:
            # The street is left of the bundle
            streetsLeftOfBundle.append(street)
        elif o_isRightOfLeft:
            # The street is right of the bundle
            streetsRightOfBundle.append(street)

    # Now, we are able to construct the intersection
    location = sum(ends,Vector((0,0)))/len(ends)
    intersection = Intersection(location)
    intersection.connectsBundles = True

    # The bundle0 makes the start "upwards"
    connector = IntConnector(intersection)
    connector.item = bundle0
    connector.leaving = type=='head'
    if connector.leaving:
        bundle0.pred = connector
        for street,p in zip(bundle0.streetsHead,bundle0.headLocs):
            if street.src==p:
                street.pred = connector
            else:
                street.succ = connector
    else:
        bundle0.succ = connector
        for street,p in zip(bundle0.streetsTail,bundle0.tailLocs):
            if street.src==p:
                street.pred = connector
            else:
                street.succ = connector
    intersection.insertConnector(connector)

    # To be counter-clockwise, we insert now the left streets.
    # TODO: This works currently only for one street. If more
    # streets, they will have to be sorted counter-clockwise.
    if streetsLeftOfBundle:
        # if len(streetsLeftOfBundle)>1:
            # # Sort streetsLeftOfBundle counter-clockwise
            # p = intersection.location
            # vectors = []
            # for street in streetsLeftOfBundle:
            #     firstVertex = street.head.centerline[1] if street.src==p else street.tail.centerline[-2]
            #     vectors.append(firstVertex-p)
            # sorted(zip(vectors,streetsLeftOfBundle), key=lambda x: _pseudoangle(x[0]))
            # from ..debug import plt, plotQualifiedNetwork, plotStreetGroup, randomColor, plotEnd
            # plotQualifiedNetwork(streetGenerator.sectionNetwork)
            # print('sorted', [s.id for s in streetsLeftOfBundle] )
            # plotStreetGroup(streetsLeftOfBundle,'red',True)
            # test=1

        for street in streetsLeftOfBundle:
            connector = IntConnector(intersection)
            connector.item = street
            connector.leaving = street.src in ends
            if connector.leaving:
                street.pred = connector
            else:
                street.succ = connector
            intersection.insertConnector(connector)

    # The bundle1 looks now "downwards"
    connector = IntConnector(intersection)
    connector.item = bundle1
    type = data1[0]['type']
    connector.leaving = type=='head'
    if connector.leaving:
        bundle1.pred = connector
        for street,p in zip(bundle1.streetsHead,bundle1.headLocs):
            if street.src==p:
                street.pred = connector
            else:
                street.succ = connector
    else:
        bundle1.succ = connector
        for street,p in zip(bundle1.streetsTail,bundle1.tailLocs):
            if street.src==p:
                street.pred = connector
            else:
                street.succ = connector
    intersection.insertConnector(connector)


    # Finally, we insert the right streets.
    # TODO: This works currently only for one street. If more
    # streets, they will have to be sorted counter-clockwise.
    if streetsRightOfBundle:
        if len(streetsRightOfBundle)>1:
            # Sort streetsRightOfBundle counter-clockwise
            p = intersection.location
            vectors = []
            for street in streetsRightOfBundle:
                firstVertex = street.head.centerline[1] if street.src==p else street.tail.centerline[-2]
                vectors.append(firstVertex-p)
            sorted(zip(vectors,streetsRightOfBundle), key=lambda x: pseudoangle(x[0]))
        for street in streetsRightOfBundle:
            connector = IntConnector(intersection)
            connector.item = street
            connector.leaving = street.src in ends
            if connector.leaving:
                street.pred = connector
            else:
                street.succ = connector
            intersection.insertConnector(connector)

    streetGenerator.majorIntersections[intersection.location] = intersection

    # Remove intersections???
    for end in ends:
        if end in streetGenerator.majorIntersections:
            del streetGenerator.majorIntersections[end]

def multiBundleIntersection(streetGenerator,involvedBundles):
    # Preprocessing of involved bundles. Those where head and tail 
    # are completely in this intersection need to be removed.
    # Collect valid ends.
    allEnds = set()     # All ends of all involved bundles. Required to remove these intersections.
    ends = set()        # The outer ends (left and right) of the bundles at this intersection.
    intersectingBundles = dict()    # Keeps bundle data for each bundle.
    bundleStreets = []  # Keeps outer streets (left and right) of the bundles.

    # The following dictionary keeps tuples of the form (end, vec, street, bundle)
    # for every street of the intersection. The meanings of the tuple items are:
    # 
    # end:    The location at which the street or bundle leaves the intersection.
    # vec:    A unit vector that points from the intersection into the street.
    # street: Reference of the street
    # bundle: Reference of the involved bundle or None, if it is a simple street
    intersectionStreets = defaultdict(list) 

    # Preprocess the data, eliminate bundles that are completely within the intersection.
    # item['type'] can be either 'head' or 'tail'
    for bundle,data in involvedBundles.items():
        types = set(item['type'] for item in data)

        # The heads and tails of this bundle are completely inside
        # the intersection. Remove it, including its streets.
        if len(types)>1:    
            for street in bundle.streetsHead:
                if street.id in streetGenerator.streets:
                    del streetGenerator.streets[street.id]
            for street in bundle.streetsTail:
                if street.id in streetGenerator.streets:
                    del streetGenerator.streets[street.id]
            if bundle.id in streetGenerator.bundles:
                del streetGenerator.bundles[bundle.id]

        # This bundle leaves the intersection and will become a part of it.
        else:
            allEnds = allEnds.union( set(item['end'] for item in data) )
            # All locations of left and right outer ends of this bundle
            bundleOuterEnds = [bundle.headLocs[0],bundle.headLocs[-1],bundle.tailLocs[0],bundle.tailLocs[-1]]
            for item in data:
                end = item['end']
                if end in bundleOuterEnds:
                    street = item['street']
                    vec = street.endUnitVecAt(item['end'])
                    intersectionStreets[end].append( (end, vec, street, bundle) )
                    bundleStreets.append(street)
                    ends.add(end)
            intersectingBundles[bundle] = data

    if len(intersectingBundles) < 2:
        return
    # Add street data of streets, that do not belong to the bundle, if any. Derived from
    # the intersection at the ends. Excluded are:
    # - Streets that are in the bundles
    # - Streets classified as "inner" streets, where the attribute <bundle> references their bundle.
    # - Streets that have been removed when long parallel streets have been split in bundles.
    for end in ends:
        if end in streetGenerator.majorIntersections:
            intersection = streetGenerator.majorIntersections[end]
            for intSec in intersection:
                street = intSec.item
                if street not in bundleStreets and not street.bundle and street not in streetGenerator.allSplittingStreets:
                    vec = street.endUnitVecAt(end)
                    intersectionStreets[end].append( (end, vec, street, None) )

    if not ends:
        return

    # The location of the new intersection is set at the center of gravity of the ends.
    location = sum(ends,Vector((0,0)))/len(ends)
    location.freeze()

    # Create the intersection
    intersection = Intersection(location)
    intersection.connectsBundles = True
    processedBundles = set()    # Avoid to insert a bundle multiple times.

    # Now, the intersection streets need to be ordered counter-clockwise.
    # First by the angle of their end relative to <location>
    sortedEnds = ends
    if len(ends) > 1:
        sortedEnds = sorted(ends, key=lambda x: (pseudoangle(x-location)) )

    

    # The order at the ends is more complicated. It must start right of the
    # vector <locVec> from <location> to <end>. From there, the vectors of the streets
    # are ordered counter-clockwise.
    for end in sortedEnds:
        # Get the streets at this end
        streets = intersectionStreets[end]

        # Compute the unit vector from location to end
        locVec = (location-end)
        locVec /= locVec.length

        # Append a tuple with this vector to <streets> and sort all
        # vectors counter-clockwise.
        streets.append( (end,locVec,None,None) )
        sortedStreets = sorted(streets, key=lambda x: pseudoangle(x[1]) )

        # Find the position of the location vector <locVec> in the sorted 
        # streets and rotate the list so that <locVec> is at index 0.
        locIndx = [idx for idx, val in enumerate(sortedStreets) if val[1] == locVec][0]
        sortedStreets = sortedStreets[locIndx:] + sortedStreets[0:locIndx]

        # Finally, insert bundles and streets in the given order to the
        # intersection. The first index has to be skipped, it is at <locVec>.
        for streetItem in sortedStreets[1:]:
            end = streetItem[0]
            street = streetItem[2]
            bundle = streetItem[3]

            if not bundle:   # Simple street that does not belong to a bundle.
                connector = IntConnector(intersection)
                connector.item = street
                connector.leaving = street.src==end
                if connector.leaving:
                    street.pred = connector
                else:
                    street.succ = connector
                intersection.insertConnector(connector)

            elif bundle not in processedBundles:
                # This is a bundle
                type = intersectingBundles[bundle][0]['type']
                connector = IntConnector(intersection)
                connector.item = bundle
                connector.leaving = type=='head'

                if connector.leaving:
                    bundle.pred = connector
                    for street,p in zip(bundle.streetsHead,bundle.headLocs):
                        if street.src==p:
                            street.pred = connector
                        else:
                            street.succ = connector
                else:
                    bundle.succ = connector
                    for street,p in zip(bundle.streetsTail,bundle.tailLocs):
                        if street.src==p:
                            street.pred = connector
                        else:
                            street.succ = connector

                intersection.insertConnector(connector)
                processedBundles.add(bundle)

    streetGenerator.majorIntersections[intersection.location] = intersection

    # All ends, that have been intersections before, are removed 
    for end in allEnds:
        if end in streetGenerator.majorIntersections:
            del streetGenerator.majorIntersections[end]
        elif end in streetGenerator.minorIntersections:
            del streetGenerator.minorIntersections[end]

def _bundleEndConnectors(intersection, member, location):
    """Walk the original ring from this member, independent of its start node.

    Concatenating several circular lists requires a common reference: the
    Bundle incidence, not each Intersection's arbitrary startConnector. Keep
    both incidences of a returning Street and leave the original ring intact.
    If the member no longer has one exact incidence, retain the existing order;
    the provenance adapter must still report that unresolved connection.
    """
    ring = tuple(intersection)
    ends = [leaving for leaving, point in ((True, member.src), (False, member.dst))
            if point == location]
    anchors = [i for i, connector in enumerate(ring)
               if connector.item is member and connector.leaving in ends]
    if len(ends) != 1 or len(anchors) != 1:
        return ring
    start = anchors[0] + 1
    return ring[start:] + ring[:start]


def endBundleIntersection(streetGenerator, bundle):
    if not bundle.pred:
        externalStreets = set()
        for end in bundle.headLocs:
            if end not in streetGenerator.majorIntersections:
                pass
            else:
                intersection = streetGenerator.majorIntersections[end]
                for intSec in intersection:
                    if intSec.item not in bundle.streetsHead:
                        externalStreets.add(intSec.item)
        if not externalStreets:
            bundle.pred = None  # Void end of bundle
        else:
            # We have an end-intersection at the head of this bundle
            location = sum(bundle.headLocs,Vector((0,0)))/len(bundle.headLocs)
            location.freeze()
            intersection = Intersection(location)
            intersection.connectsBundles = True

            # The bundle makes the start "upwards"
            connector = IntConnector(intersection)
            connector.item = bundle
            connector.leaving = True

            bundle.pred = connector
            for street,p in zip(bundle.streetsHead,bundle.headLocs):
                if street.src==p:
                    street.pred = connector
                else:
                    street.succ = connector
            intersection.insertConnector(connector)

            # A counter-clockwise rotation of the intersections starts
            # with the leftmost end in the bundle.
            inserted = set()
            for end, member in zip(bundle.headLocs, bundle.streetsHead):
                if end in streetGenerator.majorIntersections:
                    endIsect = streetGenerator.majorIntersections[end]
                    for intSec in _bundleEndConnectors(endIsect, member, end):
                        if not isinstance(intSec.item,Street):
                            continue
                        if intSec.item not in bundle.streetsHead and not intSec.item.bundle:
                            # Two members may reference the same original
                            # endpoint Intersection. Copy its Street incidence
                            # once; opposite ends of a looping Street remain
                            # separate incidences even at one logical junction.
                            key = (intSec.item, intSec.leaving)
                            if key in inserted:
                                continue
                            inserted.add(key)
                            connector = IntConnector(intersection)
                            connector.item = intSec.item
                            connector.leaving = intSec.leaving
                            if connector.leaving:
                                intSec.item.pred = connector
                            else:
                                intSec.item.succ = connector
                            intersection.insertConnector(connector)

            # Remove intersections???
            for end in bundle.headLocs:
                if end in streetGenerator.majorIntersections:
                    del streetGenerator.majorIntersections[end]

            streetGenerator.majorIntersections[intersection.location] = intersection


    if not bundle.succ:
        externalStreets = set()
        for end in bundle.tailLocs:
            if end not in streetGenerator.majorIntersections:
                pass
            else:
                intersection = streetGenerator.majorIntersections[end]
                for intSec in intersection:
                    if intSec.item not in bundle.streetsTail:
                        externalStreets.add(intSec.item)
        if not externalStreets:
            bundle.succ = None  # Void end of bundle
            for street,p in zip(bundle.streetsTail,bundle.tailLocs):
                if street.src==p:
                    street.pred = None
                else:
                    street.succ = None
        else:
            # We have an end-intersection at the head of this bundle
            location = sum(bundle.tailLocs,Vector((0,0)))/len(bundle.tailLocs)
            location.freeze()
            intersection = Intersection(location)
            intersection.connectsBundles = True

            # The bundle makes the start "upwards"
            connector = IntConnector(intersection)
            connector.item = bundle
            connector.leaving = False

            bundle.succ = connector
            for street,p in zip(bundle.streetsTail,bundle.tailLocs):
                if street.src==p:
                    street.pred = connector
                else:
                    street.succ = connector

            intersection.insertConnector(connector)

            # A counter-clockwise rotation of the intersections starts
            # with the leftmost end in the bundle. Because this is a 
            # bundle tail, this is the rightmost in the bundle.
            # Therefore reverse the locations.
            inserted = set()
            for end, member in zip(bundle.tailLocs[::-1], bundle.streetsTail[::-1]):
                if end in streetGenerator.majorIntersections:
                    endIsect = streetGenerator.majorIntersections[end]
                    for intSec in _bundleEndConnectors(endIsect, member, end):
                        if not isinstance(intSec.item, Street):
                            continue
                        if intSec.item not in bundle.streetsTail and not intSec.item.bundle:
                            key = (intSec.item, intSec.leaving)
                            if key in inserted:
                                continue
                            inserted.add(key)
                            connector = IntConnector(intersection)
                            connector.item = intSec.item
                            connector.leaving = intSec.leaving
                            if connector.leaving:
                                intSec.item.pred = connector
                            else:
                                intSec.item.succ = connector
                            intersection.insertConnector(connector)

            # Remove intersections???
            for end in bundle.tailLocs:
                if end in streetGenerator.majorIntersections:
                    del streetGenerator.majorIntersections[end]

            streetGenerator.majorIntersections[intersection.location] = intersection
