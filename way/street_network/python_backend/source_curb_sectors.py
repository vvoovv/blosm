"""Conforming direct-quad patches around short chains of source curb edges."""
from collections import defaultdict
from dataclasses import dataclass
import math
import numpy as np
from .compounds import rim_label
from .four_side_charts import FourSidedQuadChart, quality
from .quad_charts import LayeredQuadChart, QuadChartQualityError
from .finite_scope_charts import fixed_rim_chart_steps
from .fixed_rim_bands import BandedSeparatorChart
from .mesh import Mesh, publication_coordinates
from .regions import signed_area
from .model import Key
from .validation import validate_overlaps_steps
from .source_normal_energy import EnergySourceNormalChart
from .partition import BoundaryRef


def key(a, b):
    return (int(a), int(b)) if a < b else (int(b), int(a))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def direction(v):
    return v / np.linalg.norm(v)


def angle_between(first,last):
    return math.atan2(first[0]*last[1]-first[1]*last[0],first@last) % math.tau


def turn(vec, radians):
    x,y = vec
    return np.array((x*math.cos(radians)-y*math.sin(radians), x*math.sin(radians)+y*math.cos(radians)))


def inspect_graph(pt, samples, spacing):
    xy = samples.xy
    adjacent = defaultdict(set)
    for rim in samples.rims:
        for a,b in zip(rim,(*rim[1:],rim[0])):
            adjacent[a].add(b)
            adjacent[b].add(a)
    short = {key(a,b) for a,peers in adjacent.items() for b in peers
             if np.linalg.norm(xy[a]-xy[b]) < spacing/512.}
    remaining = set(short)
    clusters = []
    while remaining:
        a,b = min(remaining)
        nodes = {a,b}
        while True:
            taken = {e for e in remaining if nodes.intersection(e)}
            if not taken:
                break
            nodes.update(v for e in taken for v in e)
            remaining.difference_update(taken)
        outside = [(a,b) for a in sorted(nodes) for b in sorted(adjacent[a]-nodes)]
        require(outside, 'Short curb chain covers the whole component')
        sections = {}
        for i,rim in enumerate(samples.rims):
            interior = [j for j,v in enumerate(rim) if v in nodes and rim[j-1] not in nodes]
            if not interior:
                continue
            require(len(interior) == 1, 'Source sector topology or source-boundary correspondence is invalid')
            j = start = interior[0]
            while rim[(j+1)%len(rim)] in nodes:
                j = (j+1)%len(rim)
            ids = [rim[k%len(rim)] for k in range(start,(j if j>=start else j+len(rim))+1)]
            prev,after = rim[(start-1)%len(rim)],rim[(j+1)%len(rim)]
            sections[i] = (prev,tuple(ids),after)
        scale = max(np.linalg.norm(xy[a]-xy[b]) for a,b in short if a in nodes)
        reach = min(np.linalg.norm(xy[a]-xy[b]) for a,b in outside)
        sources = {source.region.owner:source for source in pt.group.footprints}
        outer = {key(e.first,e.last):e.boundary for e in pt.edges if e.boundary}
        for edge in outside:
            ref = outer.get(key(*edge))
            if ref:
                require(rim_label(pt.group.loops[ref.loop].spans[ref.edge],sources).kind == 'curb', 'Source sector topology or source-boundary correspondence is invalid')
        clusters.append(dict(nodes=nodes,spokes=outside,visits=sections,scale=scale,reach=reach))
    return clusters


def corner_angles(xy,visit):
    prev,ids,after = visit
    pts = xy[list(ids)]
    left = direction(xy[prev]-pts[0]);right = direction(xy[after]-pts[-1])
    if len(ids)==1:
        return [np.degrees(angle_between(right,left))]
    return [np.degrees(angle_between(direction(pts[1]-pts[0]),left)),
            np.degrees(angle_between(right,direction(pts[-2]-pts[-1])))]


def quad_quality(positions,faces):
    p = np.array(positions)
    mesh = Mesh(np.column_stack((p,np.zeros(len(p)))), np.asarray(faces))
    metrics = []
    for item in (mesh,mesh.with_positions(publication_coordinates(mesh.xyz,1.,physical=True))):
        q = item.xyz[item.quads,:2]
        d = np.roll(q,-1,axis=1)-q
        lengths = np.linalg.norm(d,axis=2)
        det = d[:,:,0]*np.roll(d,-1,axis=1)[:,:,1] - d[:,:,1]*np.roll(d,-1,axis=1)[:,:,0]
        sine = det/np.maximum(lengths*np.roll(lengths,-1,axis=1),1e-100)
        ratios = lengths.max(1)/np.maximum(lengths.min(1),1e-100)
        metrics.append(dict(min_det=float(np.min(det)),minimum_corner_sine=float(np.min(sine)),
                            maximum_edge_ratio=float(np.max(ratios)),worst_face=int(np.unravel_index(np.argmin(sine),sine.shape)[0])))
    good = all(r['min_det']>1e-10 and r['minimum_corner_sine']>=.03 and r['maximum_edge_ratio']<=8. for r in metrics)
    if good:
        quality(mesh)
        quality(mesh.with_positions(publication_coordinates(mesh.xyz,1.,physical=True)))
    return good,metrics,mesh


def local_sector(xy,visit,radii,cap_angle=110., cap_shape=1.22, strip_angle=90.):
    prev,ids,after = visit
    original = xy[list(ids)]
    positions = list(original); faces = []
    def add(p):
        positions.append(p)
        return len(positions)-1
    def fan(center,v1,v2,theta,count,first=None,last=None):
        seq = []
        for j in range(2*count+1):
            if j==0 and first is not None:
                v = first
            elif j==2*count and last is not None:
                v = last
            else:
                unit = v1 if j==0 else v2 if j==2*count else turn(v1,-theta*j/(2*count))
                distance = radii[0]*(cap_shape if j%2 else 1.)
                v = add(positions[center]+distance*unit)
            seq.append(v)
        for i in range(0,len(seq)-1,2):
            faces.append((center,seq[i+2],seq[i+1],seq[i]))
        return seq
    u = direction(xy[prev]-original[0]); v = direction(xy[after]-original[-1])
    t = radii[0]
    if len(ids)==1:
        theta = angle_between(v,u)
        count = max(1,math.ceil(theta/math.radians(cap_angle)))
        front = fan(0,u,v,theta,count)
    else:
        angles = np.radians(corner_angles(xy,visit))
        dirs = [None]*len(ids)
        first_fan,last_fan = [],[]
        for j,side,angle,outgoing,adj in ((0,1,angles[0],direction(original[1]-original[0]),u),
                (len(ids)-1,-1,angles[1],direction(original[-2]-original[-1]),v)):
            use = angle if np.degrees(angle)<=cap_angle else min(math.radians(strip_angle),angle*.6)
            dirs[j] = adj if use==angle else turn(outgoing,side*use)
        for i in range(1,len(ids)-1):
            tangent = direction(original[i+1]-original[i-1])
            dirs[i] = np.array((-tangent[1],tangent[0]))
        strip = [add(p+t*vec) for p,vec in zip(original,dirs)]
        for j in range(len(ids)-1):
            faces.append((j,j+1,strip[j+1],strip[j]))
        if np.degrees(angles[0])>cap_angle:
            theta = angle_between(dirs[0],u)
            first_fan = fan(0,u,dirs[0],theta,max(1,math.ceil(theta/math.radians(cap_angle))),last=strip[0])[:-1]
        if np.degrees(angles[1])>cap_angle:
            theta = angle_between(v,dirs[-1])
            last_fan = fan(len(ids)-1,dirs[-1],v,theta,max(1,math.ceil(theta/math.radians(cap_angle))),first=strip[-1])[1:]
        front = first_fan+strip+last_fan
    left_boundary,right_boundary = [front[0]],[front[-1]]
    center = .5*(original[0]+original[-1])
    arch = np.asarray(positions)[front]-center
    args = np.unwrap(np.arctan2(arch[:,1],arch[:,0]))
    if np.any(np.diff(args)>=-1e-8):
        raise ValueError('Seed front is not strictly angular around the original short chain')
    fractions = (args[0]-args)/(args[0]-args[-1])
    for level,t in enumerate(radii[1:],1):
        left,right = original[0]+t*u, original[-1]+t*v
        a,b = left-center,right-center
        sweep = angle_between(b,a)
        if sweep<1e-8:
            raise ValueError('Degenerate outer opening of a sector')
        even = np.linspace(0,1,len(front))
        phase = min(1.,level/3)
        weights = fractions*(1.-phase)+even*phase
        angles = math.atan2(a[1],a[0])-sweep*weights
        distance = np.linalg.norm(a)*(1.-weights)+np.linalg.norm(b)*weights
        ring = center + distance[:,None]*np.column_stack((np.cos(angles),np.sin(angles)))
        ring[0],ring[-1] = left,right
        upcoming = [add(p) for p in ring]
        faces.extend((front[j],front[j+1],upcoming[j+1],upcoming[j]) for j in range(len(front)-1))
        front = upcoming
        left_boundary.append(front[0]);right_boundary.append(front[-1])
    good,metrics,mesh = quad_quality(positions,faces)
    return dict(ok=good,metrics=metrics,mesh=mesh,front=tuple(front),left=left_boundary,right=right_boundary)


def candidates(cluster):
    for first_factor in (2.,3.,1.5,2.5,4.):
        for reach_factor in (.60,.42):
            a,b = first_factor*cluster['scale'],reach_factor*cluster['reach']
            for step in (1.85,2.15,2.5):
                n = max(1,round(math.log(b/a)/math.log(step)))
                if not 1<=n<=32 or b<=a:continue
                yield np.geomspace(a,b,n+1)


def select_patches_steps(clusters,xy):
    selected = []
    witnesses = []
    for ci,c in enumerate(clusters):
        history = []
        for radii in candidates(c):
            yield
            pending = {}
            for i,visit in c['visits'].items():
                failures = []
                for ca,shape,sa in ((110.,1.22,90.),(105.,1.32,83.),(120.,1.14,96.),
                                    (92.,1.4,78.),(129.,1.28,100.)):
                    try:
                        patch = local_sector(xy,visit,radii,ca,shape,sa)
                        if patch['ok']:break
                        failures.append(patch['metrics'])
                    except ValueError as error: failures.append(str(error))
                else:
                    history.append(dict(block=i,cap=float(radii[0]),layers=len(radii),failures=failures))
                    break
                pending[i] = patch
            else:
                selected.append(pending)
                witnesses.append(dict(cluster=ci,radii=radii.tolist(),quads={i:len(p['mesh'].quads) for i,p in pending.items()},
                    quality={i:p['metrics'] for i,p in pending.items()},attempts=len(history)+1))
                break
        else:
            selected.append(None)
            witnesses.append(dict(cluster=ci,failed=history))
    return selected,witnesses


def remap_sectors(xy, rims, clusters, patches):
    positions = list(xy)
    spoke_nodes = {}
    spoke_edges = defaultdict(dict)
    replacements = defaultdict(dict)
    removed = defaultdict(set)
    face_groups = defaultdict(list)
    for c,parts in zip(clusters,patches):
        for bi,patch in parts.items():
            prev,chain,after = c['visits'][bi]
            mesh = patch['mesh']
            local = {i:v for i,v in enumerate(chain)}
            for side,first,last in (('left',chain[0],prev),('right',chain[-1],after)):
                length = np.linalg.norm(xy[last]-xy[first])
                for j,pi in enumerate(patch[side]):
                    token = first,last,j
                    coord = mesh.xyz[pi,:2]
                    gi = spoke_nodes.get(token)
                    if gi is None:
                        gi=spoke_nodes[token]=len(positions)
                        positions.append(coord)
                    if not np.array_equal(positions[gi],coord):
                        raise ValueError('Neighboring blocks disagree on the coordinates of a shared seam sample')
                    local[pi]=gi
                    fraction=np.linalg.norm(coord-xy[first])/length
                    require(0.<fraction<1., 'Source sector topology or source-boundary correspondence is invalid')
                    spoke_edges[key(first,last)][gi] = fraction if first<last else 1.-fraction
            for pi,coord in enumerate(mesh.xyz[:,:2]):
                if pi not in local:
                    local[pi] = len(positions)
                    positions.append(coord)
            face_groups[bi].extend(tuple(local[i] for i in quad) for quad in mesh.quads)
            replacements[bi][chain[0]]=tuple(local[i] for i in patch['front'])
            removed[bi].update(chain[1:])
    def expanded(rim):
        result = []
        for a,b in zip(rim,(*rim[1:],rim[0])):
            result.append(a)
            split = spoke_edges.get(key(a,b),{})
            result.extend(sorted(split,key=split.get,reverse=a>b))
        return tuple(result)
    cores,enlarged={},{}
    pos=np.asarray(positions)
    for bi,rim in enumerate(rims):
        core=[]
        for node in rim:
            if node in removed[bi]:continue
            core.extend(replacements[bi].get(node,(node,)))
        require(len(core)%2==0 and len(core)==len(set(core)), 'Source sector topology or source-boundary correspondence is invalid')
        cores[bi]=tuple(core)
        enlarged[bi]=expanded(rim)
        require(len(enlarged[bi])%2==0, 'Source sector topology or source-boundary correspondence is invalid')
        shell = np.asarray(face_groups[bi],dtype=int)
        shell_area = sum(signed_area(pos[q]) for q in shell)
        error=signed_area(pos[list(core)])+shell_area-signed_area(xy[list(rim)])
        if abs(error)>1e-7:
            raise ValueError(f'Sectors and remaining block do not preserve its original area: {bi} {error}')
    return positions,cores,enlarged,face_groups,expanded


@dataclass
class CoreDeferral:
    """Track provisional cores for one reversible assembly attempt."""
    count: int = 0

    def try_defer(self, ring, spacing, candidate):
        # A tiny edge beside a much longer one can pin an artificial cut.
        # Assembly frees that cut. Keep small cores on the local search,
        # where a good banded chart is cheap enough to try first.
        if candidate is None or len(candidate.quads) <= 100:
            return False
        lengths = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1)
        previous = np.roll(lengths, 1)
        short = np.minimum(lengths, previous)
        if not np.any((short < spacing / 32.) & (np.maximum(lengths, previous) > 8.0**1.5 * short)):
            return False
        self.count += 1
        return True


def build_core_steps(ring,ctx,max_cells,*,sector=False,trial=None):
    attempts=[]
    positive=None
    spacing=ctx.network.settings.spacing
    layered=('layered',LayeredQuadChart(ctx.patterns,spacing=spacing,max_cells=max_cells).build_steps)
    four=('four',FourSidedQuadChart(ctx.patterns,max_cells=max_cells,quality_iterations=100).build_steps)
    fixed=('fixed',lambda r:fixed_rim_chart_steps(r,ctx.patterns,max_cells=max_cells))
    bands=[('bands-'+str(n),BandedSeparatorChart(ctx.patterns,spacing=spacing,bands=n,max_cells=max_cells).build_steps)
           for n in (24,8,16,48)]
    constructors=(layered,*bands,four,fixed) if sector else (four,layered,*bands,fixed)
    for name,ctor in constructors:
        yield
        if (trial is not None and not sector and name == bands[0][0]
                and trial.try_defer(ring, spacing, positive)):
            return positive, dict(failed=attempts, requires_assembled_correction=True)
        try:
            mesh = (yield from ctor(ring)).mesh
            if not np.array_equal(ring,mesh.xyz[:len(ring),:2]):
                raise ValueError('Central chart moved the prescribed boundary')
            q = quality(mesh)
            s = quality(mesh.with_positions(publication_coordinates(mesh.xyz,1.,physical=True)))
            if max(q['maximum_edge_ratio'],s['maximum_edge_ratio'])>8. or min(q['minimum_corner_sine'],s['minimum_corner_sine'])<.03:
                raise ValueError(f'Core needs further grading: {q}, {s}')
            return mesh,dict(method=name,quads=len(mesh.quads),physical=q,stored=s,previous=attempts)
        except QuadChartQualityError as error:
            candidate=error.result.mesh
            if np.array_equal(candidate.xyz[:len(ring),:2],ring):
                candidate.validate()
                positive=candidate
            attempts.append(dict(method=name,reason=str(error)))
        except ValueError as error:
            attempts.append(dict(method=name,reason=str(error)))
    return positive,dict(failed=attempts,requires_assembled_correction=positive is not None)


def disk_mesh(pos,faces,boundary):
    from collections import Counter
    ids=list(dict.fromkeys((*boundary,*(i for q in faces for i in q))))
    new_ids={v:i for i,v in enumerate(ids)}
    q=np.array([[new_ids[i] for i in face] for face in faces],dtype=int)
    mesh=Mesh(np.column_stack((np.asarray(pos)[ids],np.zeros(len(ids)))),q,seams={0:np.arange(len(boundary),dtype=np.int32)})
    counts=Counter(key(a,b) for face in q for a,b in zip(face,np.roll(face,-1)))
    expected={key(i,(i+1)%len(boundary)) for i in range(len(boundary))}
    if {k for k,n in counts.items() if n==1}!=expected or max(counts.values())>2:
        raise ValueError('Sector assembly has an unmatched edge or T-junction')
    if len(ids)-len(counts)+len(q)!=1:
        raise ValueError('Sector assembly is not a topological disk')
    return mesh


def check_mesh_steps(mesh):
    boundary=mesh.seams[0]
    records=[]
    for output in (mesh,mesh.with_positions(publication_coordinates(mesh.xyz,1.,physical=True))):
        report=quality(output)
        if report['maximum_edge_ratio']>8. or report['minimum_corner_sine']<.03:
            raise ValueError('Sector assembly fails complete published quad grading')
        area=float(sum(signed_area(output.xyz[face,:2]) for face in mesh.quads))
        expected_area=float(signed_area(output.xyz[boundary,:2]))
        if abs(area-expected_area)>max(1e-7,1e-9*abs(expected_area)):
            raise ValueError('Sector assembly area differs from its exact physical rim')
        report['area']=area
        report['overlap']=yield from validate_overlaps_steps({Key('source_sector',0):output},cell_size=.7)
        records.append(report)
    return mesh,records


def source_refs(partition,samples,external,pos):
    base=samples.boundary_loops[0]
    starts={int(node):j for j,node in enumerate(external)}
    physical_edges={key(e.first,e.last):e for e in partition.edges if e.boundary}
    sources={src.region.owner:src for src in partition.group.footprints}
    refs={}
    for i,a in enumerate(base):
        b=base[(i+1)%len(base)]
        refs[a]=samples.boundary_refs[a]
        edge=physical_edges[key(a,b)]
        boundary=edge.boundary
        step=pos[b]-pos[a]
        count=(starts[b]-starts[a])%len(external)
        for j in range(1,count):
            node=external[(starts[a]+j)%len(external)]
            t=(pos[node]-pos[a])@step/(step@step)
            require(0.<t<1. and np.linalg.norm(pos[a]+t*step-pos[node])<1e-9, 'Source sector topology or source-boundary correspondence is invalid')
            require(rim_label(partition.group.loops[boundary.loop].spans[boundary.edge],sources).kind=='curb', 'Source sector topology or source-boundary correspondence is invalid')
            f=t if a==edge.first else 1.-t
            refs[node]=BoundaryRef(boundary.loop,boundary.edge,boundary.first+f*(boundary.last-boundary.first))
    require(len(refs)==len(external), 'Source sector topology or source-boundary correspondence is invalid')
    return [refs[node] for node in external]


def build_steps(context, partition, max_cells, *, trial=None):
    from .partition import CompoundChartResult

    samples = partition.sample(context.network.settings.spacing)
    clusters = inspect_graph(partition, samples, context.network.settings.spacing)
    require(clusters, 'The partition has no short source curb chain')
    patches, _ = yield from select_patches_steps(clusters, samples.xy)
    require(all(p is not None for p in patches), 'No conforming sector fits this source curb chain')
    positions, cores, rims, faces, expanded = remap_sectors(samples.xy, samples.rims, clusters, patches)
    affected = [i for i in cores if faces[i]]
    count = sum(map(len, faces.values()))
    correct = False
    for i in affected + sorted(set(cores).difference(affected)):
        yield
        rim = cores[i]
        require(count < max_cells, 'Compound sectors exceed the mesh budget')
        core, details = yield from build_core_steps(np.asarray(positions)[list(rim)], context,
            max_cells-count, sector=i in affected, trial=trial)
        require(core is not None, 'No positive direct-quad chart fits the remaining block')
        mapping = list(rim) + list(range(len(positions),len(positions)+len(core.xyz)-len(rim)))
        positions.extend(core.xyz[len(rim):,:2])
        faces[i].extend(tuple(mapping[j] for j in q) for q in core.quads)
        count += len(core.quads)
        require(count <= max_cells, 'Compound sectors exceed the mesh budget')
        block = disk_mesh(positions, faces[i], rims[i])
        block.validate()
        if details.get('requires_assembled_correction'):
            correct = True
        else:
            yield from check_mesh_steps(block)
    outer = expanded(samples.boundary_loops[0])
    refs = source_refs(partition, samples, outer, np.asarray(positions))
    mesh = disk_mesh(positions, [q for i in range(len(cores)) for q in faces[i]], outer)
    if correct:
        fixed = mesh.xyz[mesh.seams[0]].copy()
        chart = EnergySourceNormalChart(context.patterns, spacing=context.network.settings.spacing,
            max_cells=max_cells, quality_iterations=100, four_sided=True)
        mesh, _ = yield from chart._correct_steps(mesh, retry_rotations=True)
        require(np.array_equal(fixed,mesh.xyz[mesh.seams[0]]), 'Sector correction moved a curb')
    yield from check_mesh_steps(mesh)
    return CompoundChartResult(mesh, {}, partition, samples, dict(zip(mesh.seams[0], refs)),
        dict(construction='conforming quad sectors at short source curb chains', blocks=len(cores)))
