"""Local quadrilateral charts for a long, monotone, constant-height median."""
import math
import numpy as np
from .bundles import BundleProvider, Cap, Member, _join
from .mesh import Assembler
from .model import Key
from .providers import Part
from .validation import validate_overlaps


def body_sections(left, right, caps, spacing):
    axis = left[-1, :2] - left[0, :2]
    length = np.linalg.norm(axis)
    count = math.ceil(length/(32*spacing))
    if not 2 <= count <= 256:
        return None
    axis /= length
    stations = [(bank[:, :2]-left[0, :2])@axis for bank in (left,right)]
    if any(np.any(np.diff(s) <= 1e-8) for s in stations):
        return None
    start = max(s[0] for s in stations)
    end = min(s[-1] for s in stations)
    if end <= start:
        return None
    splits = [(0,0,caps[0])]
    internal = np.linspace(start,end,count+1)[1:-1]
    for station in internal:
        i,j = (int(np.argmin(abs(s-station))) for s in stations)
        # Each cut stays in a disjoint station interval; the final mesh
        # incidence and overlap checks certify the actual polygon coverage.
        if (min(stations[0][i],stations[1][j]) <=
                max(stations[0][splits[-1][0]],stations[1][splits[-1][1]]) or
                i == len(left)-1 or j == len(right)-1):
            return None
        n = max(4,math.ceil(np.linalg.norm(left[i,:2]-right[j,:2])/spacing))
        n += (i+j+len(caps[0].rim)-1-n)%2
        splits.append((i,j,Cap.free(left[i],right[j],n)))
    splits.append((len(left)-1,len(right)-1,caps[1]))
    return splits, internal, length


def build_plateau(context, bundle, members, caps, proof_checks):
    settings = context.network.settings
    spacing = settings.spacing
    left, right = (member.rim for member in members)
    boundary = _join(left, caps[1].rim, right[::-1], caps[0].rim[::-1])[:-1]
    profile = context[Key('profile', bundle.members[0].path[0].section_id)]
    if np.max(abs(boundary[:, 2] - (profile.datum + settings.exaggeration*profile.rise))) > 1e-12:
        return None
    sections = body_sections(left, right, caps, spacing)
    if sections is None:
        return None
    splits = sections[0]
    count = len(splits)-1
    assembly = Assembler()
    for panel, ((i,j,head),(k,l,tail)) in enumerate(zip(splits,splits[1:])):
        rows = (Member((),left[i:k+1],()),Member((),right[j:l+1],()))
        part = BundleProvider._region(context,bundle,rows,[head,tail],0,correct_positive=True)
        mesh = part.mesh
        if len(assembly.quads) + len(mesh.quads) > 50000:
            raise ValueError('Partitioned median exceeds its separator cell budget')
        keys = {}
        for seam,cap in ((panel,head),(panel+1,tail)):
            if 0 < seam < count:
                keys.update((tuple(point),(seam,n)) for n,point in enumerate(cap.rim))
        assembly.add(mesh.xyz,mesh.quads,[keys.get(tuple(point)) for point in mesh.xyz])
    mesh = assembly.mesh('grass')
    quality, stored = certify_panels(mesh, boundary, bundle.key, spacing)
    return Part(bundle.key,mesh,dict(construction='station-partitioned constant median',panels=count,
        quality=quality,stored_quality=stored,centerline_proof_checks=proof_checks,
        crown_ceiling=profile.rise,attached_caps=[cap.attached for cap in caps],
        cap_continuations=[cap.continuation for cap in caps if cap.continuation is not None],
        physical_slopes=mesh.slope_statistics(settings.exaggeration) if settings.exaggeration else
        dict(maximum=0.,percentile_99=0.,samples_per_quad=9)))


def certify_panels(mesh, boundary, key, spacing):
    quality = mesh.validate()
    stored = mesh.with_positions(mesh.xyz.astype(np.float32)).validate()
    if max(quality['maximum_edge_ratio'],stored['maximum_edge_ratio']) > 8.:
        raise ValueError('Partitioned median exceeds its physical or stored grading limit')
    edges = np.sort(np.stack((mesh.quads,np.roll(mesh.quads,-1,axis=1)),axis=-1).reshape(-1,2),axis=1)
    unique, counts = np.unique(edges,axis=0,return_counts=True)
    if np.any(counts > 2) or len(mesh.xyz)-len(unique)+len(mesh.quads) != 1:
        raise ValueError('Partitioned median must be a conforming disk')
    # Every exterior edge must be an unchanged whole edge of the original loop.
    def edge_keys(pairs):
        return {tuple(sorted((tuple(a),tuple(b)))) for a,b in pairs}
    outer = mesh.xyz[unique[counts == 1]]
    if (len(outer) != len(boundary) or
            edge_keys(outer) != edge_keys(zip(boundary,np.roll(boundary,-1,axis=0)))):
        raise ValueError('Partitioned median lost a whole boundary edge or has an open panel seam')
    validate_overlaps({key:mesh},cell_size=max(1.,2*spacing))
    return quality, stored
