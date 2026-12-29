"""Conforming quad strips and local patches at rounded median ends."""
import math
import numpy as np

from .bundles import _join
from .fixed_rim_bands import _correct, _qualified
from .publication_slopes import PublicationSlopeGuard
from .quad_charts import LayeredQuadChart
from .regions import signed_area


def bank_spacing(bank, index):
    lengths = np.linalg.norm(np.diff(bank[max(0, index-2):index+3, :2], axis=0), axis=1)
    adjacent = np.linalg.norm(np.diff(bank[index-1:index+2, :2], axis=0), axis=1)
    if len(adjacent) == 2 and adjacent.max() > 3 * adjacent.min():
        return math.sqrt(adjacent.prod())
    return float(np.median(lengths))


def graded_cut(banks, indices, spacing, *, parity=0):
    a, b = (bank[i] for bank, i in zip(banks, indices))
    width = np.linalg.norm(b[:2] - a[:2])
    steps = [bank_spacing(bank, i) for bank, i in zip(banks, indices)]
    if min(width, *steps) <= 0.:
        raise ValueError('Median cross-section has a collapsed edge')
    distance = np.linspace(0., width, 1025)
    local = np.minimum(spacing, np.minimum(steps[0] + .3*distance, steps[1] + .3*(width-distance)))
    measure = np.r_[0., np.cumsum(np.diff(distance) * .5 * (1/local[1:] + 1/local[:-1]))]
    intervals = max(4, math.ceil(measure[-1]))
    intervals += (sum(indices) + parity - intervals) % 2
    if intervals > 8192:
        raise ValueError('Median cross-section exceeds its sampling budget')
    u = np.interp(np.linspace(0., measure[-1], intervals+1), measure, distance) / width
    row = a + u[:, None] * (b-a)
    row[0], row[-1] = a, b
    return row


def graded_body_panels(banks, start, stop, front, back, patterns, spacing):
    """Split a failed body chart at existing samples on both monotone banks."""
    left, right = banks
    axis = left[-1, :2] - left[0, :2]
    axis /= np.linalg.norm(axis)
    stations = [(bank[:, :2]-left[0, :2]) @ axis for bank in banks]
    coarse = int(stop[0]-start[0] > stop[1]-start[1])
    fine = 1-coarse
    if not 3 < stop[coarse]-start[coarse] <= 3*256:
        raise ValueError('Median subdivision outside panel budget')
    parity = (len(front)-1 + sum(start)) % 2
    cuts = [(start, front)]
    previous = max(s[i] for s,i in zip(stations, start))
    final = min(s[i] for s,i in zip(stations, stop))
    for i in range(start[coarse]+3, stop[coarse], 3):
        x = stations[coarse][i]
        row = stations[fine]
        p = int(np.searchsorted(row, x))
        if not 0 < p < len(row):
            continue
        j = p-1 if x-row[p-1] <= row[p]-x else p
        if min(x,row[j]) <= previous or max(x,row[j]) >= final:
            continue
        indices = (j,i) if coarse else (i,j)
        cuts.append((indices, graded_cut(banks, indices, spacing, parity=parity)))
        previous = max(x,row[j])
    if len(cuts) == 1:
        raise ValueError('No disjoint median subdivision available')
    cuts.append((stop, back))
    chart = LayeredQuadChart(patterns, spacing=spacing, max_cells=50000, quality_iterations=100)
    for ((i,j), a), ((u,v), b) in zip(cuts, cuts[1:]):
        rim = _join(left[i:u+1], b, right[j:v+1][::-1], a[::-1])[:-1, :2]
        area = signed_area(rim)
        if len(rim) % 2 or len(rim) > 8192 or not abs(area) > 1e-10:
            raise ValueError('Invalid graded median rim')
        mesh = chart.build(rim if area > 0 else rim[::-1], require_quality=False).mesh
        if not _qualified(mesh):
            mesh, _ = _correct(mesh, 50000)
        if not _qualified(mesh):
            raise ValueError('Median subdivision exceeds grading limits')
        yield a, b, mesh


def _fixed_slope_floor(mesh, heights, datum):
    fixed = np.array([tuple(p) in heights for p in mesh.xyz[:, :2]])
    mesh.xyz[:, 2] = datum
    mesh.xyz[fixed, 2] = [heights[tuple(p)] for p in mesh.xyz[fixed, :2]]
    return PublicationSlopeGuard.fixed_gradient_floor(mesh, fixed, datum)


def _terminal_patch(left, right, cap, cut, patterns, spacing, heights, datum):
    """Keep the original end and first body cut when axial strips turn back."""
    def prefix(row, endpoint):
        hits = np.flatnonzero(np.all(row == endpoint, axis=1))
        if len(hits) != 1:
            raise ValueError('Terminal patch needs one exact cut endpoint per bank')
        return row[:hits[0]+1]

    a, b = prefix(left, cut[0]), prefix(right, cut[-1])
    ring = _join(a, cut, b[::-1], cap[::-1])[:-1, :2]
    area = signed_area(ring)
    if not abs(area) > 1e-10 or len(ring) > 8192 or len(ring) % 2:
        raise ValueError('Terminal patch needs a bounded even rim with positive area')
    if area < 0.:
        ring = ring[::-1]
    # LayeredQuadChart checks simplicity and visibility before creating faces.
    chart = LayeredQuadChart(patterns, spacing=spacing, max_cells=50000, quality_iterations=100)
    mesh = chart.build(ring).mesh
    if not _qualified(mesh):
        raise ValueError('Terminal patch exceeds the physical or stored grading limit')
    if _fixed_slope_floor(mesh, heights, datum) > .1 + PublicationSlopeGuard.tolerance:
        raise ValueError('Terminal patch cannot preserve the fixed grass slopes')
    # Only the cut is shared. Its interior heights are solved after assembly.
    return [(cap[:1], cut, mesh)]


def terminal_panels(left, right, cap, last_cut, patterns, spacing, heights, datum, *, axis=None):
    """Split at the axial extremum and at otherwise unbridgeable curb-spacing jumps."""
    ordinary = axis is None
    axis = left[-1, :2] - left[0, :2] if ordinary else axis.copy()
    axis /= np.linalg.norm(axis)
    origin = left[0, :2]
    tip = int(np.argmin((cap[:, :2] - origin) @ axis))
    banks = (_join(cap[tip::-1], left), _join(cap[tip:], right))
    stations = [(bank[:, :2] - origin) @ axis for bank in banks]
    if any(np.any(np.diff(s) <= 1e-8) for s in stations):
        if ordinary:
            return _terminal_patch(left, right, cap, last_cut[1], patterns, spacing, heights, datum)
        raise ValueError('Rounded median end is not monotone along both banks')
    end_station, final_rim = last_cut
    start = stations[0][0]
    intervals = math.ceil((end_station-start)/spacing)
    if not 1 <= intervals <= 512:
        raise ValueError('Rounded median end exceeds its station budget')
    anchors = set()
    for bank, s in zip(banks, stations):
        lengths = np.linalg.norm(np.diff(bank[:, :2], axis=0), axis=1)
        ratio = np.maximum(lengths[1:], lengths[:-1])/np.minimum(lengths[1:], lengths[:-1])
        # With only one inward edge, two adjacent boundary quads can
        # accommodate at most the square of the allowed edge ratio.
        anchors.update(float(v) for v in s[1:-1][ratio > 8.**2] if start < v < end_station)
    cuts = [(0, 0)]
    required = set()
    for station in sorted(set(np.linspace(start, end_station, intervals+1)[1:]) | anchors):
        i, j = (int(np.argmin(abs(s-station))) for s in stations)
        if min(i, j) == 0:
            if station in anchors:
                raise ValueError('Required median cut touches the tip')
            continue
        if (i, j) != cuts[-1]:
            cuts.append((i, j))
        if station in anchors:
            required.add(len(cuts)-1)
    i, j = cuts[-1]
    if (not np.array_equal(final_rim[[0,-1]], [banks[0][i], banks[1][j]])
            or (i+j+len(final_rim)-1) % 2):
        raise ValueError('Median end does not meet its body section')
    limits = [(min(stations[0][i], stations[1][j]), max(stations[0][i], stations[1][j])) for i,j in cuts]
    centers = [sum(lim)*.5 for lim in limits]
    chart = LayeredQuadChart(patterns, spacing=spacing, quality_iterations=100)
    attempts = 0
    rejected = set()

    def build_from(at, front, remaining):
        nonlocal attempts
        if at == len(cuts)-1:
            return []
        if (at, remaining) in rejected:
            return None
        i, j = cuts[at]
        width = np.linalg.norm(front[0,:2] - front[-1,:2])
        desired = max(1.5*spacing, min(10*spacing, .5*width))
        stop = min((v for v in required if v > at), default=len(cuts)-1)
        choices = [k for k in range(at+1, stop+1) if limits[k][0] > limits[at][1]
                   and centers[k]-centers[at] <= max(2.4*desired, 5*spacing)]
        choices.sort(key=lambda k: (k != len(cuts)-1 or centers[k]-centers[at] > 1.6*desired,
                                    abs(centers[k]-centers[at]-desired)))
        for k in choices:
            attempts += 1
            if attempts > 220:
                raise ValueError('Rounded median end exhausted its chart budget')
            m, n = cuts[k]
            try:
                back = final_rim if k == len(cuts)-1 else graded_cut(banks, (m, n), spacing)
                rim = _join(banks[0][i:m+1], back, banks[1][j:n+1][::-1], front[::-1])[:-1,:2]
                if signed_area(rim) < 0.:
                    rim = rim[::-1]
                mesh = chart.build(rim, require_quality=False).mesh
                if len(mesh.quads) > remaining:
                    continue
                if not _qualified(mesh):
                    mesh, _ = _correct(mesh, remaining)
                if not _qualified(mesh):
                    continue
                floor = _fixed_slope_floor(mesh, heights, datum)
                if floor > .1 + PublicationSlopeGuard.tolerance:
                    continue
            except ValueError:
                continue
            rest = build_from(k, back, remaining - len(mesh.quads))
            if rest is not None:
                return [(front, back, mesh)] + rest
        rejected.add((at, remaining))
        return None

    result = build_from(0, banks[0][:1], 50000)
    if result is None:
        raise ValueError('No conforming strip layout for the rounded median end')
    return result
