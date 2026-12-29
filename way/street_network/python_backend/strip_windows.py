"""Bounded certificates for complete-width road strips.

Only a proof or a separately confirmed endpoint replaces ordered checks. See
the window bounds and rounding analysis in docs/STREETS_DIRECT_LAYOUT_DESIGN.md.
"""
import numpy as np
from .finite_containment import _within_capsules
from .mesh import cross

_MAX_PAIRS = 32768
_MARGIN = 1e-7


class _Decline(Exception):
    """Continue with the original proof, including its failure diagnostics."""


class _Outside(_Decline):
    """A candidate endpoint for independent verification against the full rim."""


def _pairs(start, end):
    """Expand half-open index ranges without constructing a Cartesian grid."""
    sizes = end - start
    count = int(sizes.sum())
    if count > _MAX_PAIRS:
        raise _Decline
    rows = np.repeat(np.arange(len(sizes)), sizes)
    return rows, (start + sizes - np.cumsum(sizes))[rows] + np.arange(count)


class _Loop:
    def __init__(self, xy):
        if (xy.dtype != np.float64 or not 3 <= len(xy) <= 20000
                or not np.max(np.abs(xy)) <= 1e6):
            raise _Decline
        self.xy = xy
        last = np.roll(xy, -1, axis=0)
        self.edge = last - xy
        self.length = np.linalg.norm(self.edge, axis=1)
        if self.length.min() <= 1e-8:
            raise _Decline
        self.squared = np.sum(self.edge * self.edge, axis=1)
        self.low = np.minimum(xy, last)
        self.high = np.maximum(xy, last)
        # Loose boxes retain nearly parallel hits at the determinant cutoff.
        # This padding never enters the distance or intersection predicates.
        pad = np.abs(self.edge).max(axis=1, keepdims=True)/16 + _MARGIN
        self.lo, self.hi = self.low - pad, self.high + pad

    def parity(self, points):
        """Use the whole polygon, including distant edges to the right."""
        y = points[:, 1]
        order = np.argsort(y)
        sy = y[order]
        ids = np.flatnonzero((self.low[:, 1] <= sy[-1]) & (self.high[:, 1] > sy[0]))
        if not len(ids):
            return np.zeros(len(y), bool)
        j, i = _pairs(sy.searchsorted(self.low[ids, 1]), sy.searchsorted(self.high[ids, 1]))
        j, i = ids[j], order[i]
        x = self.xy[j, 0] + (points[i, 1] - self.xy[j, 1])*self.edge[j, 0]/self.edge[j, 1]
        return np.bincount(i[points[i, 0] < x], minlength=len(points)) % 2 == 1

    def distance2(self, points, j):
        offset, edge = points - self.xy[j], self.edge[j]
        t = np.clip(np.sum(offset*edge, axis=1)/self.squared[j], 0., 1.)
        return np.sum((offset - t[:, None]*edge)**2, axis=1)


def _stations(a, d, loop, rows, cols):
    """Pack the same oriented intervals as finite_containment._batch_stations."""
    offset = loop.xy[cols] - a[rows]
    edge = loop.edge[cols]
    det = cross(d[rows], edge)
    norms = np.sqrt(d[:, 0]*d[:, 0] + d[:, 1]*d[:, 1])
    limit = 1e-12*norms[rows]*loop.length[cols]
    close = np.abs(abs(det) - limit) <= 1e-12*limit
    if np.any(close):
        # Match the scalar dot reduction where its last bit could matter.
        ids = np.unique(rows[close])
        norms[ids] = [np.linalg.norm(d[i]) for i in ids]
        limit = 1e-12*norms[rows]*loop.length[cols]
    valid = abs(det) > limit
    t = np.divide(cross(offset, edge), det, out=np.zeros_like(det), where=valid)
    u = np.divide(cross(offset, d[rows]), det, out=np.zeros_like(det), where=valid)
    hit = valid & (t > 0.) & (t < 1.) & (u >= -1e-10) & (u <= 1.+1e-10)
    hits, rows = t[hit], rows[hit]
    counts = np.bincount(rows, minlength=len(a)) + 1
    offsets = np.r_[0, np.cumsum(counts)]
    low = np.zeros(offsets[-1]+1)
    low[rows+1+np.arange(len(rows))] = hits[np.lexsort((hits, rows))]
    high = low[1:].copy()
    high[offsets[1:]-1] = 1.
    return offsets, low[:-1], high


def _cover(a, d, loop, rows, cols, owner, low, high, mid, bad, tolerance):
    segments = owner[bad]
    i, k = _pairs(rows.searchsorted(segments), rows.searchsorted(segments, side='right'))
    j, seg, which = cols[k], segments[i], bad[i]
    covered = np.zeros(len(bad), bool)
    band = (tolerance - _MARGIN)**2
    near = loop.distance2(mid[which], j) <= 1e-10**2
    # One convex capsule containing both ends covers the whole interval.
    left = loop.distance2(a[seg] + low[which, None]*d[seg], j) <= band
    right = loop.distance2(a[seg] + high[which, None]*d[seg], j) <= band
    covered[i[near | (left & right)]] = True
    if not covered.all():
        # Consecutive edges carrying opposite ends can join inside their
        # shared vertex disk. Require both witnesses on the same interval.
        joins = np.flatnonzero((i[1:] == i[:-1]) & (j[1:] == j[:-1]+1) & ~covered[i[1:]]
                              & ((left[1:] & right[:-1]) | (left[:-1] & right[1:]))) + 1
        if len(joins):
            q, s = seg[joins], which[joins]
            offset, v = loop.xy[j[joins]] - a[q], d[q]
            fraction = np.clip(np.sum(offset*v, axis=1)/np.sum(v*v, axis=1), low[s], high[s])
            reached = np.sum((offset - fraction[:, None]*v)**2, axis=1) <= band
            covered[i[joins[reached]]] = True
    if np.count_nonzero(~covered) > 8:
        # A run of convex capsules covers a connected interval if each
        # adjacent pair shares a point on this very interval. Break the
        # run at missing edges, failed disk tests or a change of interval.
        links = np.flatnonzero((i[1:] == i[:-1]) & (j[1:] == j[:-1]+1)
                               & ~covered[i[1:]]) + 1
        if len(links):
            q, s = seg[links], which[links]
            offset, v = loop.xy[j[links]] - a[q], d[q]
            fraction = np.clip(np.sum(offset*v, axis=1)/np.sum(v*v, axis=1), low[s], high[s])
            reached = np.sum((offset - fraction[:, None]*v)**2, axis=1) <= band
            cuts = np.ones(len(i), bool)
            cuts[links[reached]] = False
            starts = np.flatnonzero(cuts)
            both = np.logical_or.reduceat(left, starts) & np.logical_or.reduceat(right, starts)
            covered[i[starts[both]]] = True
    if np.count_nonzero(~covered) > 8:
        raise _Decline
    for w in bad[~covered]:
        q = owner[w]
        if not _within_capsules(a[q], d[q], loop.xy, tolerance, (low[w], high[w]), (0,)):
            raise _Decline


def _edges(a, d, lo, hi, loop, ids, inside, tolerance, *, last=None):
    rows, k = np.nonzero((lo[:, 0, None] <= loop.hi[ids, 0]) & (hi[:, 0, None] >= loop.lo[ids, 0])
                         & (lo[:, 1, None] <= loop.hi[ids, 1]) & (hi[:, 1, None] >= loop.lo[ids, 1]))
    cols = ids[k]
    offsets, low, high = _stations(a, d, loop, rows, cols)
    owner = np.repeat(np.arange(len(a)), np.diff(offsets))
    mid = a[owner] + (.5*(low+high))[:, None]*d[owner]
    # Cell edges are cyclic. An open source chain needs its final endpoint too.
    endpoints = (a,) if last is None else (a, last)
    wrong = loop.parity(np.concatenate((*endpoints, mid))) != inside
    for k, points in enumerate(endpoints):
        far = wrong[k*len(a):(k+1)*len(a)]
        if far.any():
            selected = far[rows]
            i, j = rows[selected], cols[selected]
            far[i[loop.distance2(points[i], j) <= tolerance**2]] = False
            if far.any():
                raise _Outside(points[np.flatnonzero(far)[0]])
    bad = np.flatnonzero(wrong[len(endpoints)*len(a):])
    if len(bad):
        if tolerance < 1e-6:
            # Only exact boundary witnesses can skip the ordered capsule test.
            q = owner[bad]
            i, k = _pairs(rows.searchsorted(q), rows.searchsorted(q, side='right'))
            covered = np.zeros(len(q), bool)
            covered[i[loop.distance2(mid[bad[i]], cols[k]) <= 1e-10**2]] = True
            if not covered.all():
                raise _Decline
            return
        _cover(a, d, loop, rows, cols, owner, low, high, mid, bad, tolerance)


class ChainProof:
    """Positive certificates for one unchanged set of pavement loops."""

    def __init__(self):
        self._loops = {}
        self._edges_cached = 0

    def covered(self, points, loops, tolerance):
        return all(self.accepts(points[:-1][i:i+128], points[1:][i:i+128],
                                loop.xy, not loop.hole, tolerance)
                   for loop in loops for i in range(0, len(points)-1, 128))

    def accepts(self, a, b, polygon, inside, tolerance):
        if (not 1e-7 <= tolerance <= .002 or not 1 <= len(a) <= 128
                or any(not isinstance(x, np.ndarray) or x.dtype != np.float64
                       or x.ndim != 2 or x.shape[1] != 2 for x in (a, b, polygon))
                or a.shape != b.shape or not np.max(abs(a)) <= 1e6 or not np.max(abs(b)) <= 1e6):
            return False
        d = b-a
        span = np.abs(d).max(axis=1, keepdims=True)
        if np.any(span < 1e-8):
            return False
        try:
            loop = self._loops.get(id(polygon))
            if loop is None:
                loop = _Loop(polygon)
                if self._edges_cached + len(polygon) <= 32768 and len(self._loops) < 128:
                    self._loops[id(polygon)] = loop
                    self._edges_cached += len(polygon)
            pad = span/16 + tolerance
            lo, hi = np.minimum(a, b)-pad, np.maximum(a, b)+pad
            x0, y0 = lo.min(0)
            x1, y1 = hi.max(0)
            ids = np.flatnonzero((loop.hi[:, 0] >= x0) & (loop.lo[:, 0] <= x1)
                                 & (loop.hi[:, 1] >= y0) & (loop.lo[:, 1] <= y1))
            if not len(ids):
                return bool(loop.parity(a[:1])[0] == inside)
            if len(a)*len(ids) > _MAX_PAIRS:
                return False
            _edges(a, d, lo, hi, loop, ids, inside, tolerance, last=b)
            return True
        except _Decline:
            return False

def _interior(cells, loop, ids, error, occupied):
    """Check loop vertices inside cells, including holes between cross-sections."""
    x, y = loop.xy[ids].T
    lo, hi = cells.min(1)-1e-9, cells.max(1)+1e-9
    i, j = np.nonzero((x >= lo[:, 0, None]) & (x <= hi[:, 0, None])
                      & (y >= lo[:, 1, None]) & (y <= hi[:, 1, None]))
    if not len(i):
        return
    if len(i)*4 > _MAX_PAIRS:
        raise _Decline
    j = ids[j]
    points, a = loop.xy[j], cells[i]
    b = np.roll(a, -1, axis=1)
    edge, offset = b-a, points[:, None, :]-a
    t = np.clip(np.sum(offset*edge, axis=2)/np.sum(edge*edge, axis=2), 0., 1.)
    dist2 = np.sum((offset - t[..., None]*edge)**2, axis=2)
    crosses = (a[:, :, 1] > points[:, 1, None]) != (b[:, :, 1] > points[:, 1, None])
    dx = np.divide(offset[:, :, 1]*edge[:, :, 0], edge[:, :, 1], out=np.zeros_like(t), where=crosses)
    inside = np.count_nonzero(crosses & (points[:, 0, None] < a[:, :, 0]+dx), axis=1) % 2 == 1
    # Only the two longitudinal banks can discharge the depth test here.
    needs_depth = np.minimum(dist2[:, 0], dist2[:, 2]) > (error-_MARGIN)**2
    occupied[j[(inside | (dist2.min(1) <= 1e-18)) & needs_depth]] = True


def _loop_steps(cells, loop, inside, error, tolerance):
    occupied = np.zeros(len(loop.xy), bool)
    start = 0
    while start < len(cells):
        yield
        size = min(64, len(cells)-start)
        while True:
            batch = cells[start:start+size]
            a = batch.reshape(-1, 2)
            b = np.roll(batch, -1, axis=1).reshape(-1, 2)
            d = b-a
            span = np.abs(d).max(axis=1, keepdims=True)
            if np.any(span < 1e-8):
                raise _Decline
            pad = span/16 + tolerance
            lo, hi = np.minimum(a, b)-pad, np.maximum(a, b)+pad
            x0, y0 = lo.min(0)
            x1, y1 = hi.max(0)
            ids = np.flatnonzero((loop.hi[:, 0] >= x0) & (loop.lo[:, 0] <= x1)
                                 & (loop.hi[:, 1] >= y0) & (loop.lo[:, 1] <= y1))
            if len(a)*len(ids) <= _MAX_PAIRS:
                break
            if size == 1:
                raise _Decline
            size //= 2
        if not len(ids):
            # No boundary enters this whole rectangle. Parity is constant.
            if loop.parity(a[:1])[0] != inside:
                raise _Decline
        else:
            _edges(a, d, lo, hi, loop, ids, inside, tolerance)
            _interior(batch, loop, ids, error, occupied)
        start += size
    if occupied.sum() > 128:
        raise _Decline
    return loop.xy[occupied]


def prove_steps(cells, high, low, exterior, holes, error, tolerance, distance, *, outside=None):
    """Return False on uncertainty so the original ordered proof runs."""
    if (cells.dtype != np.float64 or not 1 <= len(cells) <= 8192
            or not 1e-6 <= tolerance <= error <= .002 or not np.max(np.abs(cells)) <= 1e6):
        return False
    sides = None
    try:
        for index, xy in enumerate((exterior, *holes)):
            deep = yield from _loop_steps(cells, _Loop(xy), index == 0, error, tolerance)
            if len(deep):
                if sides is None:
                    sides = np.concatenate((np.stack((high[:-1], high[1:]), axis=1),
                                            np.stack((low[:-1], low[1:]), axis=1)))
                    caps = np.array(((high[0], low[0]), (high[-1], low[-1])))
                for i in range(0, len(deep), 16):
                    yield
                    points = deep[i:i+16]
                    if np.any((distance(points, sides) > error) & (distance(points, caps) > error)):
                        return False
    except _Outside as miss:
        if outside is not None and not holes:
            outside.append(miss.args[0])
        return False
    except _Decline:
        return False
    return True
