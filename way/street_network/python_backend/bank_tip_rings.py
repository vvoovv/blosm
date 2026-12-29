"""Conforming radial quad rows localize the common tangent of two terminating banks."""
import math
import numpy as np
from .mesh import Mesh, publication_coordinates
from .four_side_charts import quality
from .partition import BoundaryRef


def contact_star(mesh,tip):
    faces=mesh.quads
    rows=np.flatnonzero(np.any(faces==tip,axis=1))
    star=[]
    for i in rows:
        q=faces[i]
        pos=int(np.flatnonzero(q==tip)[0])
        star.append(tuple(np.roll(q,-pos)))
    return rows,star


def fit_layers(mesh,star,vertices):
    """Fit shared spoke stations on the unchanged exterior, including the two curb rays."""
    tip=star[0][0];rel=mesh.xyz[vertices,:2]-mesh.xyz[tip,:2]
    ids={v:i for i,v in enumerate(vertices)}
    abc=np.asarray([[ids[v] for v in q[1:]] for q in star],dtype=int)
    a,b,c=abc.T
    left=np.r_[a,b];right=np.r_[b,c]
    def loss(vector):
        g=math.exp(vector[0]);scales=np.exp(vector[1:])
        if not 1.3<=g<=6. or scales.min()<.15 or max(scales)/g>.90:
            return 1e6,None
        outer=rel;mid=rel*(scales/g)[:,None];inner=mid/g
        faces=[np.stack((np.zeros_like(mid[a]),mid[a],mid[b],mid[c]),axis=1)]
        for near,far in ((inner,mid),(mid,outer)):
            faces.append(np.stack((near[left],far[left],far[right],near[right]),axis=1))
        q=np.concatenate(faces)
        edges=np.roll(q,-1,axis=1)-q;length=np.linalg.norm(edges,axis=2)
        nxt=np.roll(edges,-1,axis=1)
        sine=(edges[:,:,0]*nxt[:,:,1]-edges[:,:,1]*nxt[:,:,0])/(length*np.roll(length,-1,axis=1))
        ratio=length.max(1)/length.min(1)
        cost=float(np.sum(np.maximum(0.,ratio-7.15)**2)+1600.*np.sum(np.maximum(0.,.07-sine)**2))
        return cost,(float(ratio.max()),float(sine.min()))
    candidates=[]
    for g in (2.8,3.2,3.8,4.4):
        x=np.r_[math.log(g),np.zeros(len(vertices))]
        score,report=loss(x)
        for step in (.15,.08,.04,.02,.01,.005):
            for _ in range(36):
                if score<1e-10:break
                best=score,None,report
                for j in range(len(x)):
                    for sign in (-1,1):
                        guess=x.copy();guess[j]+=sign*step
                        value,metrics=loss(guess)
                        if value<best[0]-1e-12:best=value,guess,metrics
                if best[1] is None:break
                score,x,report=best
        candidates.append((score,x,report))
        if score<1e-10:break
    score,x,report=min(candidates,key=lambda row:row[0])
    if report[1]<.03:raise ValueError('Radial source cells lack a positive opening')
    return math.exp(x[0]),dict(zip(vertices,np.exp(x[1:]))),report[0]


def source_edge(boundary,refs,a,b):
    # The source references on a knot may designate either of its two edges.
    count=len(boundary.xy)
    def edges(ref):
        result={ref.edge:ref.fraction}
        if ref.fraction==0.: result[(ref.edge-1)%count]=1.
        if ref.fraction==1.: result[(ref.edge+1)%count]=0.
        return result
    x,y=edges(refs[a]),edges(refs[b])
    common=x.keys() & y.keys()
    if len(common)!=1:raise ValueError('Radial rim split straddles original source chords')
    i,=common
    return i,x[i],y[i]


def refine(mesh,tip,radius,refs,loop):
    p=tip;xyz=mesh.xyz;center=xyz[p]
    rows,star=contact_star(mesh,p)
    vertices=sorted({v for quad in star for v in quad[1:]})
    rays=sorted({v for _,a,b,c in star for v in (a,c)})
    longest=max(np.linalg.norm(xyz[i,:2]-center[:2]) for i in rays)
    if not 0.<radius<longest:raise ValueError('Invalid local tangent radius')
    growth,scales,score=fit_layers(mesh,star,vertices)
    support=max(scales[v]*np.linalg.norm(xyz[v,:2]-center[:2]) for v in rays)
    count=math.ceil(math.log(support/radius)/math.log(growth))
    if not 1<=count<=32:raise ValueError('Radial refinement exceeds its nesting budget')
    extra=[];shell=[];layers={}
    for level,t in enumerate(growth**np.arange(-count,1,dtype=float)):
        ring={}
        for v in vertices:
            if level==count:
                ring[v]=v
            else:
                ring[v]=len(xyz)+len(extra)
                extra.append(center+t*scales[v]*(xyz[v]-center))
        layers[level]=ring
        for _,a,b,c in star:
            if not level:
                shell.append((p,ring[a],ring[b],ring[c]))
            else:
                last=layers[level-1]
                for u,v in ((a,b),(b,c)):
                    shell.append((last[u],ring[u],ring[v],last[v]))
    outer=mesh.seams[0]
    rim=[];newrefs=dict(refs)
    for a,b in zip(outer,np.roll(outer,-1)):
        rim.append(int(a))
        if p not in (a,b):continue
        v=b if p==a else a
        i,first,last=source_edge(loop,refs,p,v)
        indices=[]
        for k in range(count):
            t=scales[v]*growth**(k-count);node=layers[k][v]
            indices.append(node);newrefs[node]=BoundaryRef(refs[p].loop,i,first+(last-first)*t)
        rim.extend(indices if p==a else reversed(indices))
    points=np.vstack((xyz,extra))
    if score>8.:
        from .quality_correction import QuadShapeCorrection
        shell=np.asarray(shell)
        ids,reverse=np.unique(shell,return_inverse=True)
        patch=Mesh(points[ids].copy(),reverse.reshape(shell.shape))
        patch.xyz[:,2]=0.
        corrected,report=QuadShapeCorrection(maximum_ratio=7.5,target_ratio=7.25).improve(
            patch,fixed_vertices=np.flatnonzero(ids<len(xyz)))
        if not report['qualified']:raise ValueError('Local source-tip quad correction failed: '+str(report['final']))
        movable=(ids>=len(xyz)) & ~np.isin(ids,rim)
        points[ids[movable],:2]=corrected.xyz[movable,:2]
    final=Mesh(points,np.vstack((np.delete(mesh.quads,rows,axis=0),shell)),mesh.material,
               seams={0:np.asarray(rim,dtype=np.int32)})
    reports={}
    for tag,candidate in (('physical',final),('stored',final.with_positions(publication_coordinates(final.xyz,1.,physical=True)))):
        q=quality(candidate);reports[tag]=q
        if q['maximum_edge_ratio']>8. or q['minimum_corner_sine']<.03:
            raise ValueError(f'{tag} common tangent patch violates existing cell quality: {q}')
    stencil=[layers[0][v] for v in rays]
    reach=float(np.max(np.linalg.norm(final.xyz[stencil,:2]-xyz[tip,:2],axis=1)))
    if reach>radius:raise ValueError('Local correction exceeded the finite tangent radius: '+str(reach))
    return final,newrefs,stencil,dict(layers=count,growth=growth,old_faces=len(rows),new_faces=len(shell),
        maximum_tangent_support_m=reach,seed_ratio=score,quality=reports)
