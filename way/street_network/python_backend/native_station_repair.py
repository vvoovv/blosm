"""Move generated interior crown samples within their certified source intervals."""
import numpy as np

from .native_stencil_alignment import _grade_penalty
from .local_quad_grading import _objective, _minimize
from .four_side_charts import quality
from .mesh import publication_coordinates
from .source_body_heights import prepare_steps
from .source_body_references import BodyGuideLimits


class StationRepairUnavailable(ValueError):
    """The failed patch has no qualified common original source."""


def recover_steps(builder, context, group, refs, conditions, field, body, fixed, limit, max_cells):
    from .entrance_height_recovery import recover_steps as solve_steps
    from .junction_bank_transitions import certify_body_domains
    from .native_body_stencil_refinement import _bad

    failed, _ = _bad(body.seed, body, fixed, limit)
    if not body.ledger["complete_supported_scope"] or body.ledger["unsupported"]:
        raise StationRepairUnavailable("Station repair requires complete source height coverage")
    yield
    candidate, details = resample(body, fixed, limit, failed)
    candidate.validate()
    planar = candidate.xyz.copy()
    planar[:, 2] = 0.
    for xyz in (planar, publication_coordinates(planar, 1., physical=True)):
        shape = quality(candidate.with_positions(xyz))
        if (shape["minimum_corner"] <= 1e-10 or shape["maximum_edge_ratio"] > 8.
                or shape["minimum_corner_sine"] < .03):
            raise StationRepairUnavailable("Station repair exceeds the quad shape limits")
    rebuilt = yield from prepare_steps(context, group, candidate, refs,
        limits=BodyGuideLimits(maximum_mesh_cells=min(50000, max_cells)))
    certify_body_domains(rebuilt, conditions)
    if (not np.array_equal(rebuilt.core_nodes, body.core_nodes)
            or not np.allclose(rebuilt.core_targets, body.core_targets, atol=1e-10, rtol=0.)
            or not np.array_equal(candidate.xyz[fixed], body.seed.xyz[fixed])):
        raise StationRepairUnavailable("Station repair changed the original profile constraints")
    remaining, _ = _bad(rebuilt.seed, rebuilt, fixed, limit)
    if len(remaining):
        raise StationRepairUnavailable("Station repair leaves a locally infeasible profile constraint")
    solved, reconciliation = yield from solve_steps(builder, rebuilt.seed, field, fixed, conditions, limit,
        max_cells, at_corners=False, additional_slabs=rebuilt.height_slabs, body_guides=rebuilt)
    return solved, rebuilt, dict(reconciliation, station_repair=details)


def resample(body, fixed, limit, bad):
    """Keep curbs and prescribed heights fixed while varying longitudinal stations."""
    mesh = body.seed
    if not 1 <= len(bad) <= 512 or fixed[mesh.quads[bad]].any():
        raise StationRepairUnavailable("Station repair requires a bounded interior conflict")
    hard = np.zeros(len(mesh.xyz), bool)
    hard[body.core_nodes] = True
    mobile_ids = np.unique(mesh.quads[bad])
    mobile_ids = np.unique(mesh.quads[np.isin(mesh.quads,mobile_ids).any(axis=1)])
    mobile_ids = mobile_ids[hard[mobile_ids] & ~fixed[mobile_ids]]
    from .terrain.corridor import boundary_vertices
    if np.isin(mobile_ids, boundary_vertices(mesh.quads)).any():
        raise StationRepairUnavailable("Local station repair cannot move boundary vertices")
    involved = mesh.quads[np.isin(mesh.quads, mobile_ids).any(axis=1)]
    vertices, idx = np.unique(involved, return_inverse=True)
    if len(involved) > 2048 or not 1 <= len(mobile_ids) <= 512:
        raise StationRepairUnavailable("Local station repair exceeds its patch budget")
    faces = idx.reshape(-1,4)
    mobile = np.flatnonzero(np.isin(vertices, mobile_ids))
    xy=mesh.xyz[vertices,:2].copy()
    z=mesh.xyz[vertices,2].copy()
    candidates = []
    for reference in body.references:
        if reference.path.exact or reference.profile.half:
            continue
        stations, q_trial, valid, _ = reference.inverse(xy[mobile])
        if not valid.all():
            continue
        if np.max(abs(reference.profile.datum + reference.profile.value(q_trial) - z[mobile])) > 1e-8:
            continue
        rows = (row["core_ranges"] for row in body.ledger["source_influence"]
                if row["section"] == reference.section_id and tuple(row["owned"]) == (reference.first, reference.last))
        ranges = next(rows, ())
        if all(any(lo <= at <= hi for lo, hi in ranges) for at in stations):
            candidates.append(reference)
    if len(candidates) != 1:
        raise StationRepairUnavailable("Local samples require one certified full-crown profile")
    src, = candidates
    s,q,valid,_ = src.inverse(xy[mobile])

    scale=np.full(len(mobile),np.median(np.linalg.norm(np.roll(xy[faces],-1,axis=1)-xy[faces],axis=2)))
    cores=next(r["core_ranges"] for r in body.ledger["source_influence"] if r["section"]==src.section_id and tuple(r["owned"]) == (src.first, src.last))
    intervals=np.array([next((lo,hi) for lo,hi in cores if lo<=at<=hi) for at in s])

    def slide(step):
        reach=np.where(step<0,s-intervals[:,0],intervals[:,1]-s)*.995
        phase=np.tanh(step*scale/np.maximum(reach,1e-12))
        return reach*phase,1.-phase**2
    unknown = np.flatnonzero(~(hard|fixed)[vertices])

    def joint_score(trial, heights):
        p = trial[faces]
        za = np.roll(heights[faces],-1,axis=1)-heights[faces]
        zb = np.roll(heights[faces],1,axis=1)-heights[faces]
        a = np.roll(p,-1,axis=1)-p
        b = np.roll(p,1,axis=1)-p
        det = a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0]
        if np.min(det)<=1e-12:
            return 1e6,np.zeros_like(trial),np.zeros_like(heights)
        gx=(za*b[:,:,1]-zb*a[:,:,1])/det
        gy=(zb*a[:,:,0]-za*b[:,:,0])/det
        norm=np.maximum(np.hypot(gx,gy),1e-14)
        factor=2*np.maximum(norm/limit-.94,0)/(limit*norm)
        wa=factor*(gx*b[:,:,1]-gy*b[:,:,0])/det
        wb=factor*(gy*a[:,:,0]-gx*a[:,:,1])/det
        gz=np.bincount(faces.ravel(),weights=(np.roll(wa,1,axis=1)+np.roll(wb,-1,axis=1)-wa-wb).ravel(),minlength=len(trial))
        val,grad=_grade_penalty(trial,heights,np.zeros_like(trial),faces,limit)
        return val,grad,gz

    def evaluate(step):
        delta_s,rate=slide(step[:len(s)])
        at=s+delta_s
        if np.any(at<=src.first+1e-5) or np.any(at>=src.last-1e-5):
            return 1e15, np.zeros_like(step)
        lateral=src.path.section.offset+.5*src.path.section.width*q
        pts=src.path.point(at,lateral)
        trial=xy.copy()
        trial[mobile]=pts
        delta=((pts-xy[mobile])/scale[:,None]).ravel()
        val,grad=_objective(xy,faces,mobile,scale,delta,.065)
        heights=z.copy()
        heights[unknown]+=.05*step[len(s):]
        cost,g,gz=joint_score(trial,heights)
        # Sample derivative of the actual offset path at constant transverse position.
        direction=(src.path.point(at+1e-5,lateral)-src.path.point(at-1e-5,lateral))/2e-5
        derivative=((grad.reshape(-1,2)+g[mobile]*scale[:,None])*direction).sum(axis=1)
        return val+cost,np.r_[derivative*rate,.05*gz[unknown]]
    step,it=_minimize(evaluate,len(mobile)+len(unknown))
    shift, _ = slide(step[:len(s)])
    xyz=mesh.xyz.copy()
    xyz[vertices[mobile],:2]=src.path.point(s+shift,src.path.section.offset+.5*src.path.section.width*q)

    return mesh.with_positions(xyz), dict(source_section=src.section_id,
        moved_vertices=int(np.count_nonzero(abs(shift) > 1e-8)), iterations=it,
        maximum_station_shift=float(max(abs(shift))))
