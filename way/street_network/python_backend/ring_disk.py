"""Direct quad rings for ordinary disks at risk of a lengthy radial fit."""
from dataclasses import dataclass
import numpy as np

from .mesh import Mesh, cross, publication_coordinates
from .regions import signed_area


@dataclass(frozen=True)
class RingPattern:
    uv: np.ndarray
    quads: np.ndarray
    extra: np.ndarray

    @property
    def nbytes(self):
        return self.uv.nbytes + self.quads.nbytes + self.extra.nbytes


def _counts(n, depth):
    """Test the exact transition schedule before allocating a pattern."""
    if n % 2 or not 32 <= n <= 256 or not 4 <= depth <= 20:
        raise ValueError('Unsupported disk dimensions')
    counts = [n]
    gradual = 4 * round(7 * (depth - 1) / 2) < n
    for d in range(depth - 1, 0, -1):
        m = counts[-1]
        minimum = 2 * ((5*m + 17)//18 if gradual else (m + 5)//6)
        counts.append(min(m, max(8, 2 * round(7*d/2), minimum)))
    return counts


def compact_depth(n, radius_steps):
    for depth in range(max(4, int(np.ceil(.75 * radius_steps))), 21):
        if _counts(n, depth)[-1] == 8:
            return depth
    raise ValueError('Compact disk exceeds the ring budget')


def pattern(n, depth):
    """Build unit parameters and indexed 1:1 and 3:1 transitions."""
    counts = _counts(n, depth)
    if counts[-1] != 8:
        raise ValueError('Disk needs more depth for an octagonal core')
    quads, extras, params = [], [], []
    start = 0
    t = np.arange(n) / n
    for level, m in enumerate(counts):
        r = (depth - level) / depth
        params.append(np.column_stack((t, np.full(m, r + .2*r*(1.-r)))))
        if level == depth - 1:
            break
        size = counts[level+1]
        j = np.arange(size+1)
        # Parity-preserving nearest outer index, including the wrap.
        outer = j + 2 * ((j*(m-size) + size)//(2*size))
        wide = np.diff(outer) == 3
        a, b = start + outer[:-1], start + outer[1:] % m
        start += m
        c, d = start + j[:-1], start + j[1:] % size
        quads.append(np.stack((a, b, d, c), 1)[~wide])
        if wide.any():
            u = a[wide]
            extras.append(np.stack((u, u+1, u+2, b[wide], c[wide], d[wide]), 1))
        base = j[:-1] / size
        t = base + .25 * (t[outer[:-1]] - base)
    center = start + 8
    v = np.arange(0, 8, 2)
    quads.append(np.stack((start+v, start+v+1, start+(v+2)%8, np.full(4, center)), 1))
    extra = np.vstack(extras)
    a, u, v, b, c, d = extra.T
    i = center + 1 + 2*np.arange(len(extra))
    quads.extend((np.stack((a, u, i, c), 1), np.stack((u, v, i+1, i), 1),
                  np.stack((v, b, d, i+1), 1), np.stack((i, i+1, d, c), 1)))
    extra.flags.writeable = False
    return RingPattern(np.vstack(params), np.vstack(quads), extra)


def place(rim, template):
    """Smooth the periodic piecewise linear boundary over expanding windows."""
    n = len(rim)
    xy = rim - rim[0]
    edge = np.roll(xy, -1, 0) - xy
    step = 1. / n
    integral = np.vstack(([0., 0.], np.cumsum((xy + .5*edge)*step, axis=0)))
    center = integral[-1]

    def primitive(z):
        turns = np.floor(z)
        phase = (z - turns)*n
        i = np.minimum(n-1, phase.astype(np.intp))
        f = (phase - i)[:, None]
        return integral[i] + step*f*(xy[i] + .5*f*edge[i]) + turns[:, None]*center

    t, r = template.uv[n:].T
    width = .11*(1.-r)
    mean = (primitive(t+width) - primitive(t-width))/(2*width[:, None])
    pts = np.vstack((xy, center + r[:, None]*(mean-center)))
    _, u, v, _, c, d = template.extra.T
    first = .57*pts[u] + .43*(2.*pts[c]+pts[d])/3.
    last = .57*pts[v] + .43*(pts[c]+2.*pts[d])/3.
    result = np.vstack((pts, center, np.stack((first, last), 1).reshape(-1, 2))) + rim[0]
    result[:n] = rim
    return result


def eligible(builder, group, samples):
    from .partition import BoundaryOwnershipCuts
    from .profiles import Crown
    from .intersections import JunctionLayout
    if (builder.four_sided or builder.repair_budget is not None or builder.local_rows
            or type(builder.partitioner.policy) is not BoundaryOwnershipCuts
            or group.physical_layout is not None or len(group.loops) != 1
            or len(samples.rims) != 1 or not 32 <= len(samples.rims[0]) <= 256):
        return False
    for source in group.footprints:
        if type(source.layout) is not JunctionLayout:
            return False
        for approach in source.layout.approaches:
            p = approach.profile
            if type(p) is not Crown or 1.1*(2. if p.half else 4.)*p.rise > .10*approach.width:
                return False
    return True


def difficult(relative, spacing):
    edge = np.roll(relative, -1, 0) - relative
    length = np.linalg.norm(edge, axis=1)
    radius = np.linalg.norm(relative, axis=1)
    return (length.min()*8 <= spacing or
            np.any(cross(relative, edge) <= .2*length*np.maximum(radius, np.roll(radius, -1))))


def build_steps(chart, rim):
    from .quad_charts import ChartResult, FixedRimQuality
    from .scaled_rim import _bounded_steps
    from .four_side_charts import quality
    n = len(rim)
    mode = getattr(chart, 'compact_mode', None)
    radius_steps = np.sqrt(signed_area(rim)/np.pi)/chart.spacing
    depth = compact_depth(n, radius_steps) if mode else int(np.ceil(radius_steps))
    template = chart.patterns.ring_disk(n, depth)
    if len(template.quads) > min(3000, chart.max_cells):
        raise ValueError('Ring disk exceeds the cell budget')
    yield
    xy = place(rim, template)
    mesh = Mesh(np.column_stack((xy, np.zeros(len(xy)))), template.quads.copy(),
                seams={0: np.arange(n)})
    initial = mesh.validate()
    improvement = None
    if mode != 'half':
        result = yield from _bounded_steps(FixedRimQuality(target_ratio=1.), mesh, 10,
                                           spacing=chart.spacing)
        if result is None:
            raise ValueError('Invalid disk seed')
        mesh, improvement = result
    report = quality(mesh)
    stored = quality(mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True)))
    if (max(report['maximum_edge_ratio'], stored['maximum_edge_ratio']) > 7.5
            or min(report['minimum_corner_sine'], stored['minimum_corner_sine']) < .10
            or not np.array_equal(mesh.xyz[:n, :2], rim)):
        raise ValueError('Ring disk failed fixed boundary or shape checks')
    return ChartResult(mesh, dict(layers=depth, coarsened=(n-8)//2, initial=initial,
        quality=report, improvement=improvement, edge_rotations=None, construction='ring_disk'))


def verify_steps(builder, result, field, exaggeration):
    from .updates import numerical_time_slices
    mesh = result.physical_mesh
    if result.metadata.get('source_body_heights') or result.metadata['refinements']:
        raise ValueError('Ring disk requires additional source constraints')
    yield from numerical_time_slices(builder._check_band_steps(result, exaggeration))
    # Both possible Blender diagonals must reproduce the original jet field.
    worst = 0.
    for start in range(0, len(mesh.quads), 256):
        yield
        p = mesh.xyz[mesh.quads[start:start+256]]
        u, v, w = p[:, 2]-p[:, 0], p[:, 3]-p[:, 1], p[:, 1]-p[:, 0]
        det = cross(u, v)
        if np.any(det <= 0.):
            raise ValueError('Invalid disk diagonal')
        x = p[:, 0] + u*(cross(w, v)/det)[:, None]
        y = p[:, 1] + v*(cross(w, u)/det)[:, None]
        z = yield from field.evaluate_steps(x[:, :2])
        loss = np.maximum(abs(x[:, 2]-z), abs(y[:, 2]-z))
        if not np.all(loss <= .005):
            raise ValueError('Ring disk missed the physical profile')
        worst = max(worst, float(loss.max()))
    result.metadata['ring_disk'] = dict(maximum_diagonal_error=worst)
