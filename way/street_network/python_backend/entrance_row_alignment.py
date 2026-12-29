"""Resolve inconsistent corner-plane bounds on the first quad row of a straight entrance."""
import numpy as np
from .mesh import publication_coordinates
from .four_side_charts import quality


def repair(mesh, boundary, maximum_join_slope):
    rim=set(map(int,mesh.seams[0]))
    lookup={tuple(mesh.xyz[n,:2]): n for n in rim}
    neighbors={}
    for face in mesh.quads:
        for j,a in enumerate(face):
            b=face[(j+1)%4]
            if a in rim and b in rim:
                neighbors[int(a),int(b)]=(int(face[(j-1)%4]),int(face[(j+2)%4]))
                neighbors[int(b),int(a)]=(int(face[(j+2)%4]),int(face[(j-1)%4]))
    xyz=mesh.xyz.copy()
    reports=[];moved=set()
    for port in boundary.ports:
        profile=list(port.vertices)
        nodes=[lookup[tuple(boundary.xy[j])] for j in profile]
        for j in range(1,len(nodes)-1):
            a,p,b=nodes[j-1:j+2]
            x=neighbors[a,p][1]
            if x!=neighbors[p,b][0] or x in rim:
                continue
            left=xyz[p,:2]-xyz[a,:2];right=xyz[b,:2]-xyz[p,:2]
            ln,rn=np.linalg.norm(left),np.linalg.norm(right)
            t=left/ln
            if np.linalg.norm(t-right/rn)>1e-9:
                continue
            normal=np.array((-t[1],t[0]))
            delta=xyz[x,:2]-xyz[p,:2]
            u,v=float(delta@t),float(delta@normal)
            if v<0.:v=-v;normal=-normal
            if v<=1e-12:
                raise ValueError('Entrance neighbor has no positive inward depth')
            za,zp,zb=boundary.heights[profile[j-1:j+2]]
            difference=abs((zp-za)/ln-(zb-zp)/rn)
            lower_bound=abs(u)*difference/(2.*v)
            if lower_bound<=.95*maximum_join_slope:
                continue
            if x in moved:
                raise ValueError('One interior node is constrained by distinct original profile stencils')
            k=2.*.90*maximum_join_slope/difference
            inward=(abs(u)-k*v)/(1.+k*k)*(np.sign(u)*t-k*normal)
            xyz[x,:2]-=inward
            change=xyz[x,:2]-xyz[p,:2]
            after=abs(change@t)*difference/(2.*(change@normal))
            if not after<.95*maximum_join_slope:
                raise ValueError('The repaired entrance cannot meet its original slope bound')
            moved.add(x)
            reports.append(dict(section=port.section_id,mouth_node=p,inner_node=x,before=lower_bound,
                after=float(after),displacement_m=float(np.linalg.norm(inward))))
    result=mesh.with_positions(xyz)
    if not np.array_equal(xyz[list(rim)],mesh.xyz[list(rim)]):
        raise ValueError('An original boundary vertex moved')
    ledger={}
    for name,m in (('physical',result),('stored',result.with_positions(publication_coordinates(xyz,1.,physical=True)))):
        metrics=quality(m)
        if metrics['maximum_edge_ratio']>8. or metrics['minimum_corner_sine']<.03:
            raise ValueError('Entrance alignment exceeds planar shape limits')
        ledger[name]=metrics
    return result,dict(repairs=reports,quality=ledger)
