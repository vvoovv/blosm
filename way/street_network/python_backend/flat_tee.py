"""Experimental flat T cores. Keep the approved dense chart as the fallback.

A cached T contains dimensionless displacements and direct quad connectivity.
Only straight-through, equal-crown candidates on the original plane are eligible.
"""
import numpy as np
from .intersections import IntersectionProvider
from .mesh import Assembler, Mesh, cross, publication_coordinates
from .patterns import Grid
from .providers import Part
from .quality_correction import QuadShapeCorrection


_UNIT = np.array(((1., 0.), (0., 1.), (-1., 0.)))


def _cells(h):
    """Logical cell corners. Two fine rows, alternating transitions, stride-two interior."""
    faces = []

    def box(i, j, d):
        faces.append(((i,j), (i+d,j), (i+d,j+d), (i,j+d)))

    for i in range(h):
        for j in range(h if i < 2 else (4 if i < 4 else 2)):
            box(i, j, 1)
    tiles = (((0,0), (1,0), (1,1), (0,1)),
             ((1,0), (2,0), (2,2), (1,1)),
             ((0,1), (1,1), (2,2), (0,2)))
    for i in range(4, h, 2):
        for j in range(4, h, 2):
            box(i, j, 2)
        for points in tiles:
            if i % 4:
                points = [(2-x, y) for x,y in reversed(points)]
            faces.append([(i+x, 2+y) for x,y in points])
            faces.append([(2+y, i+x) for x,y in reversed(points)])
    return np.asarray(faces, dtype=np.int32)


def _guide(side, t):
    u = np.asarray(t)[..., None]
    v = 1. - u
    a, b = _UNIT[side], _UNIT[(side+1) % 3]
    return .25*(v*a+u*b) + .75*(v**3*a + .9*v**2*u*a + .9*v*u**2*b + u**3*b)


def _pattern_steps(library, h):
    key = ('flat_tee_v1', h)
    cached = library._lookup(key)
    if cached is not None:
        return cached
    cells = _cells(h)
    logical = cells[..., 0]*(h+1) + cells[..., 1]
    # Order the unit mesh by first occurrence, independent of the import.
    nodes = np.array(list(dict.fromkeys(logical.ravel())))
    lookup = np.full((h+1)**2, -1, dtype=np.int32)
    lookup[nodes] = np.arange(len(nodes))
    coords = np.column_stack(np.divmod(nodes, h+1))
    u, v = np.linspace(0., 1., h+1)[coords].T
    center = np.mean([_guide(k, .5) for k in range(3)], axis=0)
    assembly = Assembler()
    for k in range(3):
        yield
        bottom, left = _guide(k, u*.5), _guide(k-1, 1.-v*.5)
        s, t = u[:, None], v[:, None]
        xy = (1-t)*bottom + (1-s)*left - (1-s)*(1-t)*_UNIT[k] + s*t*center
        keys = []
        for i,j in coords:
            if i == j == h:
                keys.append(('center',))
            elif i == h or j == h:
                keys.append(('spoke', k if i == h else (k-1)%3, min(i,j)))
            else:
                keys.append(('core', k, i, j))
        assembly.add(np.column_stack((xy, np.zeros(len(xy)))), lookup[logical], keys)

    unit = assembly.mesh()
    faces = unit.quads.reshape(3, -1, 4)
    # Omit the first row and fix the new perimeter. The published first
    # row and every vertex shared with a band remain exactly as supplied.
    inner = faces[:, cells.min(axis=(1,2)) > 0].reshape(-1,4)
    ids, local = np.unique(inner.ravel(), return_inverse=True)
    correction = QuadShapeCorrection(max_iterations=20, target_ratio=2., maximum_ratio=2.2,
                                     minimum_sine=.22, target_sine=.42)
    fit, _ = yield from correction.improve_steps(Mesh(unit.xyz[ids], local.reshape(-1,4)))
    shift = np.zeros_like(unit.xyz[:, :2])
    shift[ids] = fit.xyz[:, :2] - unit.xyz[ids, :2]
    # Store one occurrence per shared vertex. Grid.uv holds the two
    # parameter-space displacement components for each logical node.
    delta = np.zeros((3, (h+1)**2, 2))
    unique, first = np.unique(faces.ravel(), return_index=True)
    delta[first // logical.size, logical.ravel()[first % logical.size]] = shift[unique]
    return library._remember(key, Grid(delta, logical, h, h))


def _measures(mesh):
    quality = mesh.validate()
    points = mesh.xyz[mesh.quads, :2]
    e = np.roll(points, -1, axis=1) - points
    length = np.linalg.norm(e, axis=2)
    sine = cross(e, np.roll(e, -1, axis=1)) / (length*np.roll(length, -1, axis=1))
    area = .5*cross(e[:,0]+e[:,1], e[:,1]+e[:,2])
    return (quality['maximum_edge_ratio'], sine.min(), np.quantile(length.max(axis=1)/length.min(axis=1), .95),
            length.max(), np.quantile(length, .95), area.std()/area.mean(), area.sum())


def _qualified(original, candidate, settings):
    for stored in (False, True):
        def at_precision(mesh):
            if not stored:
                return mesh
            return Mesh(publication_coordinates(mesh.xyz, 1., physical=True), mesh.quads)
        a, b = map(at_precision, (original, candidate))
        before, after = _measures(a), _measures(b)
        if (after[0] > min(8., 1.05*before[0]) or after[1] < max(.03, .9*before[1])
                or after[2] > 1.05*before[2] or after[3] > max(settings.spacing, before[3])
                or after[4] > 1.1*before[4] or after[5] > before[5]
                or not np.isclose(after[6], before[6], atol=1e-9, rtol=1e-11)
                or b.quad_slopes(settings.exaggeration).max() > a.quad_slopes(settings.exaggeration).max()):
            return False
    return True


def compact_steps(context, layout, part):
    """Opt-in for a planar UV, unit-scale, terrain-free standalone surface."""
    arms = layout.approaches
    h = layout.rows // 2
    old = part.mesh
    if (len(arms) != 3 or layout.mesh_strategy != 'bands' or layout.rows != 2*h
            or h % 2 or not 8 <= h <= 32 or old.uv_layers or old.seams
            or any(w != .75 for w in layout.guide_weights)
            or len({(a.profile.datum, a.profile.rise) for a in arms}) != 1
            or any(abs(a.profile.peak) == 1. for a in arms)):
        return part
    angles = np.arctan2(*np.array([a.direction for a in arms]).T[::-1])
    gaps = (np.roll(angles, -1)-angles) % (2*np.pi)
    start = (np.argmax(gaps)+1) % 3
    if np.max(abs(np.roll(gaps, -start) - np.array([.5, .5, 1.])*np.pi)) > np.pi/6:
        return part
    try:
        pattern = yield from _pattern_steps(context.patterns, h)
        anchors = np.array([IntersectionProvider.guide(layout, (k+start)%3, 0.) for k in range(3)])
        x, y = _UNIT-_UNIT.mean(axis=0), anchors-anchors.mean(axis=0)
        a, b = np.sum(x*y)/np.sum(x*x), np.sum(cross(x,y))/np.sum(x*x)
        transform = np.array(((a,b),(-b,a)))
        xyz, faces, offset = old.xyz.copy(), [], 0
        for side in range(3):
            yield
            count = len(IntersectionProvider.pattern(context, layout, side).quads)
            faces.append(old.quads[offset:offset+count])
            offset += count
            block = old.quads[offset:offset+h*h].reshape(h,h,4)
            offset += h*h
            grid = np.empty((h+1,h+1), dtype=np.int32)
            grid[:-1,:-1] = block[:,:,0]
            grid[-1,:-1] = block[-1,:,1]
            grid[:-1,-1] = block[:,-1,3]
            grid[-1,-1] = block[-1,-1,2]
            if np.ptp(old.xyz[grid, 2]) > 1e-12:
                return part
            delta = pattern.uv[(side-start)%3]
            moved = np.flatnonzero(np.any(delta != 0., axis=1))
            xyz[grid.ravel()[moved], :2] += delta[moved] @ transform
            faces.append(grid.ravel()[pattern.quads])
        if offset != len(old.quads):
            return part
        ids, remap = np.unique(np.concatenate(faces).ravel(), return_inverse=True)
        mesh = Mesh(xyz[ids], remap.reshape(-1,4), old.material)
        settings = context.network.settings
        yield
        if not _qualified(old, mesh, settings):
            return part
        return Part(part.owner, mesh, dict(part.metadata, quality=mesh.validate(),
            physical_slopes=mesh.slope_statistics(settings.exaggeration),
            construction='corner bands and direct 2:1 flat T core'))
    except ValueError:
        return part
