"""Admission and exact straight-lead sampling for divided junction disks."""
import numpy as np

from .mesh import cross
from .regions import signed_area


def select(builder, group):
    from .intersections import Approach, JunctionLayout
    from .partition import BoundaryOwnershipCuts
    from .profiles import Crown
    if (builder.four_sided or builder.repair_budget is not None or builder.local_rows
            or builder.piecewise_sampling or type(builder.partitioner.policy) is not BoundaryOwnershipCuts
            or group.physical_layout is not None or len(group.loops) > 2 or len(group.footprints) > 8):
        return None
    halves = set()
    for source in group.footprints:
        if type(source.layout) is not JunctionLayout:
            return None
        for approach in source.layout.approaches:
            if type(approach) is not Approach or {'point', 'frame'}.intersection(vars(approach)):
                return None
            profile = approach.profile
            if (type(profile) is not Crown
                    or 1.1 * (2. if profile.half else 4.) * profile.rise > .1 * approach.width):
                return None
            halves.add(bool(profile.half))
    if len(group.footprints) == len(group.loops) == 1 and len(halves) == 2:
        mode, minimum = 'mixed', .64
    elif halves == {True} and len(group.footprints) > 1:
        mode, minimum = 'half', .4
    else:
        return None
    outer = [loop.xy for loop in group.loops if not loop.hole]
    if len(outer) != 1:
        return None
    xy = outer[0]
    perimeter = np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1).sum()
    return mode if 4.*np.pi*signed_area(xy) >= minimum*perimeter**2 else None


def _ordered(points, origin, chord, length):
    delta = points - origin
    return (np.isfinite(delta).all() and np.max(abs(cross(delta, chord))) <= 1e-9*length
            and np.all(np.diff(delta @ chord) > 0.))


def thin_leads(curve, parameters, points, spacing):
    """Keep both ends of each run, the arc, transition chords and parity."""
    from .intersections import BoundaryCurve, Approach
    from .profiles import Crown
    from .routes import Route
    if (type(curve) is not BoundaryCurve or hasattr(curve, 'certified_parameters')
            or curve.continuation is not None or curve.corner.center is None or len(parameters) < 10):
        return parameters
    stations = parameters * curve.length
    result = parameters.copy()
    keep = np.ones(len(parameters), bool)
    for index, (lo, hi) in enumerate(((0., curve.lengths[1]), (curve.lengths[2], curve.length))):
        if hi - lo < 8 * spacing:
            continue
        approach = curve.leads[index][0]
        if (type(approach) is not Approach or type(approach.profile) is not Crown
                or {'point', 'frame'}.intersection(vars(approach))):
            continue
        path = approach.path
        if type(path) is Route:
            if len(path.pieces) != 1 or {'point', 'frame', 'jet', 'parameter'}.intersection(vars(path)):
                continue
            path = path.pieces[0].path
        from .boundary_jet_batch import _affine_normal
        if _affine_normal(path) is None:
            continue
        run = np.flatnonzero((stations >= lo) & (stations <= hi))
        if len(run) < 10:
            continue
        i, j = run[0], run[-1]
        chord = points[j] - points[i]
        length = np.linalg.norm(chord)
        if not np.isfinite(length) or length < 1e-6:
            continue
        count = int(np.ceil(length / (.70 * spacing)))
        remove = 2 * ((j-i-count) // 2)
        if remove < 8 or not _ordered(points[i:j+1], points[i], chord, length):
            continue
        stop = j - remove
        values = np.linspace(parameters[i], parameters[j], stop-i+1)
        new = curve(values)
        steps = np.linalg.norm(np.diff(new, axis=0), axis=1)
        if (not _ordered(new, points[i], chord, length)
                or steps.max() > spacing + 1e-10 or steps.min() <= 1e-7):
            continue
        keep[stop:j] = False
        result[i:stop] = values[:-1]
    return parameters if keep.all() else result[keep]


def downhill_and_joins(flood, mesh, fixed, conditions, limit):
    """Prove zero spill and acceptable joins, otherwise request the full checks."""
    from .drainage import BoundaryDrainage
    from .mesh import Mesh
    if type(flood) is not BoundaryDrainage or type(mesh) is not Mesh:
        return False
    n = len(mesh.xyz)
    if (len(mesh.quads) > min(8000, flood.max_cells) or n > 32000
            or (n + len(mesh.quads))*256 > flood.memory_bytes
            or fixed.dtype != np.bool_ or fixed.shape != (n,) or not np.any(fixed)
            or mesh.xyz.dtype != np.float64 or mesh.quads.dtype.kind != 'i'):
        return False
    mesh.validate()
    # A finite chain of strictly downhill edges can end only at a fixed outlet.
    a = mesh.quads.ravel()
    b = mesh.quads[:, [1, 2, 3, 0]].ravel()
    z = mesh.xyz[:, 2]
    outlets = fixed.copy()
    outlets[a[z[a] > z[b]]] = True
    outlets[b[z[b] > z[a]]] = True
    if not outlets.all():
        return False

    nodes = np.flatnonzero(fixed)
    if len(nodes) > 2048:
        return False
    lookup = {tuple(mesh.xyz[node, :2]): int(node) for node in nodes}
    if len(lookup) != len(nodes):
        return False
    first, last = [], []
    for boundary in conditions:
        for port in boundary.ports:
            if len(first) + len(port.vertices) > 2048:
                return False
            ids = [lookup.get(tuple(boundary.xy[v])) for v in port.vertices]
            if None in ids:
                return False
            first.extend(ids[:-1])
            last.extend(ids[1:])
    if not first:
        return True

    def code(x, y):
        return np.minimum(x, y).astype(np.int64)*n + np.maximum(x, y)

    first, last = np.array(first), np.array(last)
    sides = np.flatnonzero(fixed[a] & fixed[b])
    keys = code(a[sides], b[sides])
    order = np.argsort(keys)
    ordered = keys[order]
    target = code(first, last)
    at = ordered.searchsorted(target)
    if not np.all(ordered.searchsorted(target, side='right') == at + 1):
        return False

    # Same bilinear midpoint derivatives as projection_checks, in face order.
    face, side = np.divmod(sides[order[at]], 4)
    q = mesh.xyz[mesh.quads[face]]
    u, v = np.array([[.5, 0.], [1., .5], [.5, 1.], [0., .5]])[side].T[:, :, None]
    p = (1.-v)*(q[:, 1]-q[:, 0]) + v*(q[:, 2]-q[:, 3])
    w = (1.-u)*(q[:, 3]-q[:, 0]) + u*(q[:, 2]-q[:, 1])
    det = cross(p[:, :2], w[:, :2])
    tangent = mesh.xyz[last, :2] - mesh.xyz[first, :2]
    lengths = np.linalg.norm(tangent, axis=1)
    if not np.all(det > 1e-10) or not np.all(lengths > 1e-8):
        return False
    gx = (p[:, 2]*w[:, 1]-w[:, 2]*p[:, 1])/det
    gy = (p[:, 0]*w[:, 2]-w[:, 0]*p[:, 2])/det
    norm = tangent/lengths[:, None]
    slopes = np.abs(gx*norm[:, 1]-gy*norm[:, 0])
    return bool(np.all(np.maximum(abs(gx), abs(gy)) <= 1.) and np.all(slopes < limit-1e-10))
