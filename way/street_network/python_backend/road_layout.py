"""Direct quad transitions between full mouths and compact road interiors.

Keep both curb chains intact. See Phase 150 of the junction study for
the geometric error bounds and the six-quad transition pattern.
"""
import numpy as np

from .mesh import Mesh
from .uv import RoadMapping, apply_mapping


# A B C D E, P Q R, M N O. The same template works along either axis.
TILE = np.array([[0, 1, 5, 8], [1, 2, 6, 5], [2, 3, 7, 6],
                 [3, 4, 10, 7], [8, 5, 6, 9], [9, 6, 7, 10]])
ADDR = np.array([0, 1, 3, 5, 6, 8, 10, 11, 13, 15, 16])
CUTS = np.array([0., 1.2, 2.9, 4.6, 6.3, 8., 9.7, 11.4, 13.1, 14.8, 16.])
TAPER = np.tile([.53, .41, .53], 3)
PANEL = np.array([.50, .35, .50])


def row_layout(samples, metadata):
    """Recover vertex stations and the two banks without a saved mesh or UVs."""
    samples = np.asarray(samples)
    desc = metadata.get('compact_rows_v1')
    if not desc:
        size = metadata['transverse_intervals'] + 1
        left = np.arange(len(samples)) * size
        return np.repeat(samples, size), left, left + size - 1
    # Unversioned recipes in existing scenes used twelve intervals.
    version = desc.get('version', 1)
    if version not in (1, 2):
        raise ValueError('Unknown compact road layout')
    fractions = TAPER if version == 2 else np.full(6, .4)
    bands = np.asarray(desc['bands'], dtype=int)
    sizes = np.full(len(samples), 17)
    for start, end in bands:
        sizes[start+1:end] = len(CUTS) if version == 2 else 13
    dense = sizes == 17
    extra = []
    for end in (0, 1):
        orig = bands[:, end]
        dst = orig + 1 - 2*end
        extra.append((samples[orig, None] + fractions*(samples[dst]-samples[orig])[:, None]).ravel())
    for j, roots in desc['panels']:
        roots = np.asarray(roots, dtype=int)
        sizes[roots[:, None] + [1, 3]] = 2*(j+1)
        extra.append(np.tile(samples[roots[:, None] + [1, 2, 3]].ravel(), 2))
    order = np.r_[np.flatnonzero(dense), np.flatnonzero(~dense)]
    left = np.empty_like(sizes)
    left[order] = sizes[order].cumsum() - sizes[order]
    stations = np.concatenate([np.repeat(samples[order], sizes[order]), *extra])
    return stations, left, left + sizes - 1


def _bands(width, normal, steps, curvature):
    # Combined interpolation error on either display diagonal. Reserve
    # 0.75 mm for coordinate and UV rounding.
    turn = np.linalg.norm(np.diff(normal, axis=0), axis=1)
    valid = .675 * (width/16) * turn <= .00425
    # The taper's maximum station derivative is below 2*curvature/step.
    valid &= steps >= max(.8*width/16, 100.*curvature)
    valid[[0, -1]] = False
    runs = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    return runs[runs[:, 1] - runs[:, 0] >= 10]


def build(section, crown, settings, stations, centers, normal):
    """Return a compact mesh and its row recipe or decline to the regular grid."""
    w = section.width
    if (len(stations) < 13 or section.interpolation != 3 or settings.resolution != 1
            or settings.curve_tolerance < .005
            or crown.rise * (1.7/(16*(1+abs(crown.half))))**2 > .000904):
        return None
    curvature = crown.rise / (64.*(1+abs(crown.half))**2)
    steps = np.diff(stations)
    bands = _bands(w, normal, steps, curvature)
    if not 0 < len(bands) <= 64:
        return None
    cols = CUTS
    n = len(stations)-1
    panels = []

    def rows(ids, cuts):
        q = cuts/8.-1.
        offsets = section.offset + .5*w*q
        out = np.empty((len(ids), len(cuts), 5))
        out[:, :, :2] = centers[ids, None] + offsets[None, :, None]*normal[ids, None]
        out[:, :, 2] = crown.datum + crown.value(q)
        out[:, :, 3] = stations[ids, None]
        out[:, :, 4] = offsets
        return out

    banks = rows(np.arange(n+1), np.array([0., 16.]))
    # Half an ulp per coordinate, for both grids. Interpolation in station
    # can amplify U rounding by the fastest curb speed.
    speed = np.max(np.linalg.norm(np.diff(banks[:, :, :2], axis=0), axis=2)/steps[:, None])
    ulp = np.spacing(np.abs(banks).max(axis=(0, 1)).astype(np.float32)).astype(float)
    if np.hypot(*ulp[:2]) + speed*ulp[3] + ulp[4] > .00075:
        return None
    reduced = np.zeros(n+1, bool)
    candidates = []
    for a, b in bands:
        reduced[a+1:b] = True
        candidates.extend(range(a+1, b-4, 4))
    full = ~reduced
    data = [rows(np.flatnonzero(full), np.arange(17)).reshape(-1, 5)]
    index = np.full((n+1, 17), -1, dtype=np.int32)
    count = len(data[0])
    index[full] = np.arange(count).reshape(-1, 17)
    m = np.flatnonzero(reduced)
    y = rows(m, cols)
    # Compensate for chord error near the curbs. Keep both banks and the
    # midpoint exact. The shift is below the existing 0.7225 K error bound.
    y[:, 1:5, 2] += .64*curvature
    y[:, 6:10, 2] += .64*curvature
    index[m, :11] = np.arange(count, count+len(m)*11).reshape(-1, 11)
    data.append(y.reshape(-1, 5))
    count += len(data[-1])
    faces = []

    def pair(r, k):
        f = np.stack((index[r, k+1], index[r+1, k+1], index[r+1, k], index[r, k]), axis=-1)
        faces.append(f.reshape(-1, 4))

    pair(np.flatnonzero(full[:-1] & full[1:])[:, None], np.arange(16))
    # Three four-to-two blocks and four one-to-one cells per transition.
    gap = np.array([1, 6, 11])[:, None]
    other = np.array([0, 5, 10, 15])
    to = np.searchsorted(ADDR, other)
    t = np.array([2., 2.9, 3.8, 7.1, 8., 8.9, 12.2, 13.1, 14.])
    for end in (0, 1):
        orig = bands[:, end]
        dst = orig + 1 - 2*end
        extra = np.arange(count, count+len(orig)*9).reshape(-1, 3, 3)
        count += extra.size
        u, v = rows(orig, t), rows(dst, t)
        data.append((u + TAPER[None, :, None]*(v-u)).reshape(-1, 5))
        lo, hi = index[orig], index[dst]
        link = np.concatenate((lo[:, gap+np.arange(5)], extra,
                               hi[:, np.searchsorted(ADDR, gap)+np.arange(3)]), axis=2)
        q = link[:, :, TILE].reshape(-1, 4)
        more = np.stack((lo[:, other], lo[:, other+1], hi[:, to+1], hi[:, to]), axis=2).reshape(-1, 4)
        faces.extend([q[:, ::-1], more[:, ::-1]] if end else [q, more])

    # Rotate the tile only within affine strips. Each new point lies on
    # the existing planar face, including its linearly interpolated height.
    straight = np.zeros(n, bool)
    if candidates:
        i = np.asarray(candidates)
        g = banks[i[:, None]+np.arange(5)]
        expected = g[:, :1] + (g[:, -1:]-g[:, :1])*(np.arange(5)[None, :, None, None]/4.)
        flat = np.max(abs(g-expected), axis=(1, 2, 3)) <= 1.e-10
        step = (g[:, 4, 0, 3] - g[:, 0, 0, 3])/4.
        for j in range(2):
            pitch = w/16*(cols[j+1]-cols[j])
            use = flat & (step <= .75*pitch) & (pitch <= 2.4*step)
            if not np.any(use):
                continue
            flat[use] = False
            roots = i[use]
            panels.append((j, roots.tolist()))
            straight[roots[:, None]+np.arange(4)] = True
            if j:
                pair((roots[:, None]+np.arange(4)).reshape(-1, 1), np.r_[0:j, 10-j:10])
            panel = index[roots[:, None]+[0, 2, 4], j+1:10-j]
            faces.append(np.stack((panel[:, :-1, 1:], panel[:, 1:, 1:],
                                   panel[:, 1:, :-1], panel[:, :-1, :-1]), axis=-1).reshape(-1, 4))
            mid = np.searchsorted(m, roots[:, None]+np.arange(1, 4))
            for reverse in (False, True):
                side = 10-j if reverse else j
                inside = side-1 if reverse else side+1
                top = index[roots[:, None]+np.arange(5), side]
                bottom = index[roots[:, None]+[0, 2, 4], inside]
                a, b = y[mid, side], y[mid, inside]
                data.append((a+PANEL[None, :, None]*(b-a)).reshape(-1, 5))
                aux = np.arange(count, count+3*len(top)).reshape(-1, 3)
                count += aux.size
                q = np.column_stack((top, aux, bottom))[:, TILE].reshape(-1, 4)
                faces.append(q if reverse else q[:, ::-1])
    pair(np.flatnonzero(reduced[:-1] & reduced[1:] & ~straight)[:, None], np.arange(10))
    points, quads = np.vstack(data), np.vstack(faces)
    live = np.zeros(len(points), bool)
    live[quads] = True
    remap = live.cumsum()-1
    points, quads = points[live], remap[quads]
    limit = max(.10, 4.*crown.rise/(w*(1.+abs(crown.half))))
    if not _valid(points, quads, limit, settings.exaggeration, crown.datum):
        return None
    xyz = points[:, :3].copy()
    xyz[:, 2] = crown.datum + (xyz[:, 2]-crown.datum)*settings.exaggeration
    # Retain exact arithmetic at both mouths even for a nonzero datum.
    seams = {end: remap[index[-end]] for end in (0, 1)}
    for ids in seams.values():
        xyz[ids, 2] = crown.datum + crown.value(np.linspace(-1., 1., 17))*settings.exaggeration
    mesh = Mesh(xyz, quads, seams=seams)
    mesh = apply_mapping(mesh, RoadMapping(points[:, 3], points[:, 4]))
    return mesh, dict(version=2, bands=bands.tolist(), panels=panels)


def _valid(points, quads, limit, exaggeration, datum):
    """Check all four tangent planes and both coordinate precisions in batches."""
    for stored in (False, True):
        data = points
        if stored:
            data = points.astype(np.float32).astype(float)
            if exaggeration:
                z = datum + exaggeration*(points[:, 2]-datum)
                data[:, 2] = datum + (z.astype(np.float32).astype(float)-datum)/exaggeration
        for start in range(0, len(quads), 8192):
            p = data[quads[start:start+8192]]
            e = np.roll(p, -1, axis=1)-p
            t = np.roll(e, -1, axis=1)
            if np.any(e[:, :, 3]*t[:, :, 4] >= e[:, :, 4]*t[:, :, 3]):
                return False
            g = np.cross(e[:, :, :3], t[:, :, :3])
            length = np.hypot(e[:, :, 0], e[:, :, 1])
            area = g[:, :, 2]
            if (np.any(area <= 1.e-10) or np.any(length.max(1) > 8.*length.min(1))
                    or np.any(area < .1*length*np.roll(length, -1, axis=1))
                    or np.any(np.hypot(g[:, :, 0], g[:, :, 1]) > (limit+1.e-8)*area)):
                return False
    return True
