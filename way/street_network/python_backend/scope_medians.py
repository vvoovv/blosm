"""Median around an unbundled road leading out of the ground network."""
from dataclasses import dataclass
import math
import numpy as np

from .bundles import BundleProvider, Cap, Member, _join
from .mesh import Assembler
from .model import Key
from .ownership import PLAN, CurbChainUnavailable
from .providers import Part


def scope_roads(network):
    """Potential dependencies before physical junction ownership is known."""
    bundled = {sid for bundle in network.bundles for sid in bundle.sections}
    sections = network.section_index
    return {Key('road', e.section_id): site.key
            for site in network.intersections for e in site.ends
            if e.section_id not in bundled and sections[e.section_id].scope_ends == (1-e.end,)}


def opening(banks, count):
    a, b = (bank[-1] for bank in banks)
    d = .5*(b[:2]-a[:2])
    normal = np.array((-d[1], d[0]))
    travel = sum(bank[-1,:2]-bank[-2,:2] for bank in banks)
    if normal @ travel < 0:
        normal *= -1
    if normal @ travel <= 1e-10 or abs(a[2]-b[2]) > 1e-10 or not 4 <= count <= 8192:
        raise CurbChainUnavailable('Open handoff needs a regular level pair of edge endpoints')
    t = np.linspace(0., np.pi, count+1)[:,None]
    arc = np.column_stack((a[:2]+d-np.cos(t)*d+np.sin(t)*normal, np.full(count+1, a[2])))
    arc[[0,-1]] = a, b
    return arc


@dataclass
class ScopeCap(Cap):
    banks: tuple = ()
    arc: np.ndarray = None

    @classmethod
    def make(cls, first, last, banks, count, record):
        arc = opening(banks, count)
        return cls(first, _join(banks[0], arc, banks[1][::-1]), last, True,
                   dict(record, opening_intervals=count), banks, arc)

    def refine_connector(self):
        return self.make(self.first, self.last, self.banks, len(self.arc), self.continuation)


def open_cap(context, owner, curves, expected):
    (first, (sid, end), u), (last, other, v) = curves
    network = context.network
    key = Key('road', sid)
    site = scope_roads(network).get(key)
    if (other != (sid, end) or u not in (0., 1.) or v != 1.-u or site is None
            or network.section_index[sid].scope_ends != (1-end,)
            or context[PLAN].owner(site) != owner):
        raise CurbChainUnavailable('The exposed banks do not bound an open ground handoff')
    road = context[key]
    meta = road.metadata
    path = context[Key('path', sid)]
    src = network.section_index[sid]
    profile = context[Key('profile', sid)]
    stations = np.asarray(meta.get('terrain_stations', ()))
    if (len(stations) < 2 or meta.get('transition_spans') or meta.get('computational_source_interval')
            or [span['owner'] for span in meta.get('compound_spans', ())] != [owner.text()]
            or abs(stations[0 if end else -1] - (0. if end else path.length)) > 1e-7
            or profile.half != 0.):
        raise CurbChainUnavailable('Scope handoff requires an uninterrupted two-bank road')

    # Hydrate exact pavement rows even after the mesh has been released.
    xy, _, normal = path.frame(stations)
    clearance = meta.get('facing_edge_clearance')
    banks = []
    for q in (u, v):
        side = (2*int(q)-1)*(1-2*end)
        half = .5*src.width
        if clearance:
            inset = np.asarray(clearance['insets'])[:,int(side > 0)]
            half -= np.interp(stations, clearance['stations'], inset, left=0., right=0.)
        points = xy + (src.offset+side*np.asarray(half))[...,None]*normal
        bank = np.column_stack((points, np.full(len(points), profile.datum)))
        banks.append(bank[::-1] if end else bank)
    width = np.linalg.norm(banks[0][-1,:2]-banks[1][-1,:2])
    count = max(12, math.ceil(.5*math.pi*width/network.settings.spacing))
    cap = ScopeCap.make(first, last[::-1], tuple(banks), count,
        dict(construction='open ground handoff', owner=owner.text(), section=sid, end=1-end))
    if max(np.linalg.norm(cap.rim[i]-p) for i,p in zip((0,-1), expected)) > 1e-7:
        raise CurbChainUnavailable('Open handoff lost a member bank')
    return cap


def arm(front, bank, patterns, spacing, heights, datum):
    from .median_terminals import graded_cut, terminal_panels
    # The cut normal gives both final samples the same station.
    delta = front[-1,:2]-bank[-1,:2]
    length = np.linalg.norm(delta)
    if length <= 1e-8:
        raise ValueError('Open median arm collapsed at its scope cut')
    axis = np.array([-delta[1],delta[0]]) / length
    if (bank[-1,:2]-bank[0,:2]) @ axis < 0:
        axis *= -1
    outline = _join(front[::-1], bank)
    stations = (outline[:,:2]-front[-1,:2]) @ axis
    tip = int(np.argmin(stations))
    if tip in (0, len(outline)-1):
        raise ValueError('Open median arm has no interior extremum')
    rows = outline[tip::-1], outline[tip:]
    cut = graded_cut(rows, (tip, len(outline)-1-tip), spacing)
    return terminal_panels(*rows, rows[0][:1], (-stations[tip],cut), patterns,
                           spacing, heights, datum, axis=axis)


def assemble_steps(context, bundle, left, right, head, tail, boundary, datum, rise):
    from .median_terminals import terminal_panels
    from .regions import signed_area
    from .separator_panels import body_sections
    from .separator_surfaces import FixedRimSeparator
    spacing = context.network.settings.spacing
    sections = body_sections(left, right, (head, tail), spacing)
    if sections is None:
        raise ValueError('Open median needs ordered body sections')
    splits, marks, length = sections
    heights = {tuple(p[:2]):p[2] for p in boundary}
    if len(heights) != len(boundary):
        raise ValueError('Open median must have a simple physical rim')
    indices = [int(np.argmin(np.linalg.norm(row[:,:2]-bank[-1,:2], axis=1)))
               for row, bank in zip((left,right), head.banks)]
    axis = (left[-1,:2]-left[0,:2])/length
    after = np.max((head.arc[:,:2]-left[0,:2]) @ axis)
    k = next((i for i,(a,b,_) in enumerate(splits[1:-1],1)
              if a > indices[0] and b > indices[1]
              and min((pt[:2]-left[0,:2]) @ axis for pt in (left[a],right[b])) > after), None)
    if k is None:
        raise ValueError('Open median has no complete cross-section beyond the entrance')
    assembly = Assembler()
    def add(mesh, keys):
        if len(assembly.quads)+len(mesh.quads) > 50000:
            raise ValueError('Open median exceeds the separator cell budget')
        xyz = mesh.xyz.copy()
        xyz[:,2] = datum
        assembly.add(xyz, mesh.quads, [keys.get(tuple(p[:2])) for p in xyz])

    def seam(prefix, row):
        return {tuple(p[:2]):(prefix,i) for i,p in enumerate(row)}

    cuts, links = [], {}
    for number,(row, index, curb, bank) in enumerate(zip(
            (left,right), indices, (head.first[::-1],head.last), head.banks)):
        yield None
        panels = arm(_join(curb,row[:index+1]), bank, context.patterns, spacing, heights, datum)
        for i,(front,back,mesh) in enumerate(panels):
            add(mesh, {**seam((number,i),front), **seam((number,i+1),back)})
        cuts.append(back)
        links.update(seam((number,len(panels)),back))

    a,b,stop = splits[k]
    front = _join(cuts[0],head.arc,cuts[1][::-1])
    rim = _join(left[indices[0]:a+1],stop.rim,right[indices[1]:b+1][::-1],front[::-1])[:-1]
    if signed_area(rim[:,:2]) < 0:
        rim = rim[::-1]
    chart = FixedRimSeparator(context.patterns, spacing=spacing)
    center = yield from chart.build_steps(rim, datum=datum, height=rise, exaggeration=1.)
    add(center.mesh, {**links, **seam(k,stop.rim)})
    for (a,b,front),(c,d,back) in zip(splits[k:-2],splits[k+1:-1]):
        rows = (Member((),left[a:c+1],()),Member((),right[b:d+1],()))
        panel = yield from BundleProvider._region_steps(context, bundle, rows, [front,back], 0,
                                                       correct_positive=True)
        add(panel.mesh, {**seam(k,front.rim), **seam(k+1,back.rim)})
        k += 1
    yield None
    last = terminal_panels(left[::-1],right[::-1],tail.rim,(length-marks[-1],splits[-2][2].rim),
                           context.patterns,spacing,heights,datum)
    for back,front,mesh in reversed(last):
        add(mesh, {**seam(k,front), **seam(k+1,back)})
        k += 1
    return assembly.mesh('grass')


def seed_steps(mesh, datum, crown):
    """Accelerated squared distance to the allowable corner-gradient disks.

    Only seed the existing grass certifier. Locked vertices include the
    artificial plateau edges. The diagonal bounds G.T G by Cauchy-Schwarz.
    """
    from .drainage import BoundaryDrainage
    from .fixed_grass_heights import boundary_mask
    from .publication_slopes import PublicationSlopeGuard
    from .slope_projection import corner_matrices
    faces = mesh.quads
    if len(faces) > 50000 or len(mesh.xyz) > 100002:
        raise ValueError('Open median exceeds the height workspace budget')
    fixed = boundary_mask(mesh)
    floor = PublicationSlopeGuard.fixed_gradient_floor(mesh, fixed, datum)
    if floor >= .0999:
        return mesh
    limit = max(.094, floor + .2*(.1-floor))
    matrices = corner_matrices(mesh)
    norm = np.linalg.norm(matrices, axis=2)*(~fixed[faces])[:,None,:]
    scale = norm.sum(axis=2)
    weight = np.divide(1., scale**2, out=np.zeros_like(scale), where=scale > 0.)
    diagonal = np.bincount(faces.ravel(), np.einsum('fci,fc->fi',norm,weight*scale).ravel(),
                           minlength=len(fixed))
    gain = np.divide(1., diagonal, out=np.zeros_like(diagonal), where=diagonal>0.)
    z = mesh.xyz[:,2].copy()
    y = z.copy()
    lo = np.where(fixed, z, datum)
    hi = np.where(fixed, z, crown)
    for k in range(128):
        if k % 4 == 0:
            yield None
        gradient = np.einsum('fcij,fj->fci', matrices, y[faces]-datum)
        slopes = np.linalg.norm(gradient, axis=2)
        if slopes.max() <= .0999:
            trial = mesh.with_positions(mesh.xyz.copy())
            trial.xyz[:,2] = y
            trial.xyz[:,2] = BoundaryDrainage().fill(trial,fixed)[0]
            return trial
        i,j = np.where(slopes>limit)
        force = gradient[i,j]*(weight[i,j]*(1.-limit/slopes[i,j]))[:,None]
        step = np.bincount(faces[i].ravel(), np.einsum('nij,ni->nj',matrices[i,j],force).ravel(),
                           minlength=len(z))
        x = np.clip(y-step*gain, lo, hi)
        y = np.clip(x+((k-1)/(k+2))*(x-z), lo, hi)
        z = x
    return mesh


def build_steps(context, bundle, members, caps, proof_checks):
    from .rounded_medians import height_steps, physical_inputs
    from .separator_panels import certify_panels
    if sum(isinstance(c, ScopeCap) for c in caps) != 1 or not all(c and c.attached for c in caps):
        raise ValueError('An open median needs one handoff and a closed opposite terminal')
    scale = context.network.settings.exaggeration
    reverse = isinstance(caps[1], ScopeCap)

    def oriented(rows, ends):
        left,right = (row.rim[::-1] if reverse else row.rim for row in rows)
        head,tail = ends[::-1] if reverse else ends
        rim = _join(left,tail.rim,right[::-1],head.rim[::-1])[:-1][::-1]
        return left,right,head,tail,rim

    source = context
    displayed = oriented(members, caps)[-1]
    if scale != 1.:
        source,members,caps = physical_inputs(context,bundle,members,caps,True)
    left,right,head,tail,boundary = oriented(members,caps)
    profile = source[Key('profile',bundle.members[0].path[0].section_id)]
    datum,rise = profile.datum,profile.rise
    if any(np.any(abs(row[:,2]-(datum+rise)) > 1e-12) for row in (left,right)):
        raise ValueError('Open median needs level outer banks')
    mesh = yield from assemble_steps(source,bundle,left,right,head,tail,boundary,datum,rise)
    yield None
    display,report = yield from height_steps(mesh,boundary,displayed,datum,rise,scale,prepare=seed_steps)
    quality,stored = certify_panels(display,displayed,bundle.key,source.network.settings.spacing)
    from .drainage import BoundaryDrainage
    from .fixed_grass_heights import boundary_mask
    published = (display if scale else mesh).xyz.astype(np.float32).astype(float)
    published[:,2] = datum + (published[:,2]-datum)/(scale or 1.)
    stored_mesh = mesh.with_positions(published)
    drainage = BoundaryDrainage().fill(stored_mesh,boundary_mask(stored_mesh))[1]
    if drainage['maximum_fill'] > 1e-6:
        raise ValueError('Stored open median has an interior drainage depression')
    report['stored_drainage'] = drainage
    return Part(bundle.key, display, dict(report, construction='two grass arms at an open ground handoff',
        quality=quality, stored_quality=stored, centerline_proof_checks=proof_checks, crown_ceiling=rise,
        attached_caps=[True,True], cap_continuations=[c.continuation for c in caps if c.continuation]))
