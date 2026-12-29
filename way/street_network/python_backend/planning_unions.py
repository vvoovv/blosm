"""Bounded reuse of physical unions within one ownership plan."""
from collections import OrderedDict
import numpy as np
from .model import Key
from .regions import Region, BoundaryLoop, SourceSpan, signed_area, _coincident_interval


class UnionMemo:
    max_charge = 8 * 1024**2
    max_entries = 64

    def __init__(self):
        self.entries = OrderedDict()
        self.charge = 0
        self.previous = None

    def attempt(self, solver, regions):
        if not (1 <= len(regions) <= 64 and 12 <= sum(len(r.xy) for r in regions) <= 20000
                and all(type(r) is Region and type(r.owner) is Key and type(r.owner.kind) is str
                        and not r.xy.flags.writeable for r in regions)):
            return None
        key = (solver.max_segments, solver.max_pair_tests, solver.epsilon,
               tuple((r.owner, r.xy.tobytes()) for r in regions))
        return Attempt(self, key)

    def store(self, key, loops):
        charge = (1024 + sum(len(xy) + 512 for _, xy in key[-1])
                  + sum(512 + 320 * len(loop.spans) for loop in loops))
        if charge > self.max_charge // 2 or key in self.entries:
            return
        while len(self.entries) >= self.max_entries or self.charge + charge > self.max_charge:
            _, (_, released) = self.entries.popitem(last=False)
            self.charge -= released
        self.entries[key] = loops, charge
        self.charge += charge


class Attempt:
    """Publish only after a successful weld, including on cooperative retries."""

    def __init__(self, memo, key):
        self.memo, self.key = memo, key
        self.proposal = None

    def run(self, work):
        if self.key in self.memo.entries:
            loops, _ = self.memo.entries[self.key]
            self.memo.entries.move_to_end(self.key)
            yield
            return loops
        result = yield from work
        if result is not None:
            self.memo.store(self.key, result)
            if self.proposal is not None:
                self.memo.previous = self.proposal
        return result

    def select(self, group, ids, fractions):
        if len(ids) < 192:
            return
        yield
        vectors = group.edge[ids]
        middle = group.a[ids] + fractions.mean(axis=1)[:, None] * vectors
        ends = group.a[ids, None] + fractions[..., None] * vectors[:, None]
        reusable = len(ids) >= 384 and len(group.regions) >= 3
        partial = None
        if reusable and self.memo.previous is not None:
            partial = _reuse(self.memo.previous, self.key, group, ids, fractions, middle)
        if partial is None:
            pending, keep = np.arange(len(ids)), np.empty(len(ids), bool)
        else:
            pending, keep = partial
        size = min(8192, 131072 // len(group.regions))
        at = 0
        for start in range(0, len(pending), size):
            rows = pending[start:start + size]
            for piece in group.select_steps(ids[rows], fractions[rows], _coincident_interval):
                if piece is None:
                    yield
                    continue
                if piece[-1] is None:
                    return  # Restart the original dispatch for a scalar leaf.
                n = len(piece[0])
                keep[pending[at:at+n]] = piece[-1]
                at += n
        if reusable:
            self.proposal = self.key, group.bounds, group.offsets, ids, fractions, keep
        return ends, keep


def _reuse(previous, key, group, ids, fractions, middle):
    old_key, old_bounds, offsets, old_ids, old_fractions, old_keep = previous
    if key[:3] != old_key[:3] or len(key[-1]) != len(old_key[-1]):
        return
    changed = []
    for i, ((owner, xy), (prior, before)) in enumerate(zip(key[-1], old_key[-1])):
        if owner != prior:
            return
        if xy != before:
            changed.append(i)
    if len(changed) > 4 or len(changed) == len(group.regions):
        return
    # Global indices may change even for an untouched region.
    first = np.searchsorted(ids, group.offsets)
    prior = np.searchsorted(old_ids, offsets)
    safe = np.zeros(len(ids), bool)
    keep = np.empty(len(ids), bool)
    for k in range(len(group.regions)):
        if k in changed or first[k+1]-first[k] != prior[k+1]-prior[k]:
            continue
        row = slice(first[k], first[k+1])
        old = slice(prior[k], prior[k+1])
        safe[row] = ((ids[row]-group.offsets[k] == old_ids[old]-offsets[k])
                     & (fractions[row].view(np.uint64) == old_fractions[old].view(np.uint64)).all(axis=1))
        keep[row] = old_keep[old]
    # Match classify_rows exactly. A retreat can expose formerly hidden rows.
    for bounds in (old_bounds[changed], group.bounds[changed]):
        margin = 32 * np.finfo(float).eps * np.maximum(1., np.max(abs(bounds), axis=1))
        for lo, hi in zip(bounds[:, 0]-group.epsilon-margin, bounds[:, 1]+group.epsilon+margin):
            safe &= ((middle[:, 0] < lo[0]) | (middle[:, 0] > hi[0])
                     | (middle[:, 1] < lo[1]) | (middle[:, 1] > hi[1]))
    if safe.sum() >= len(ids) // 5 and _vector_limit(group, middle):
        return np.flatnonzero(~safe), keep


def _vector_limit(group, middle):
    """Bound even the original 64-row leaves to 65,536 Y candidates."""
    if not np.max(abs(middle)) <= 1.e12 or np.any(np.max(abs(group.edge), axis=1) < 1.e-12):
        return False
    if len(group.a) <= 1024:
        return True
    scale = max(1., np.max(abs(group.a)), np.max(abs(middle)), np.max(abs(group.edge)))
    reach = group.epsilon + 512 * np.finfo(float).eps * scale
    lo = np.minimum(group.a[:, 1], group.b[:, 1]) - reach
    hi = np.maximum(group.a[:, 1], group.b[:, 1]) + reach
    bins = np.linspace(lo.min(), hi.max(), 257)
    starts = np.bincount(np.searchsorted(bins, lo), minlength=259)
    stops = np.bincount(1 + np.searchsorted(bins, hi), minlength=259)
    return (starts - stops).cumsum().max() <= 1024


def paired_loops(group, ids, fractions, ends, keep):
    """Construct cycles only with unique, unambiguous endpoint partners."""
    n = np.count_nonzero(keep)
    if not 24 <= n <= 8192:
        return
    eps = group.epsilon
    edge = ends[keep]
    if not np.max(abs(edge)) <= eps * 2**40:
        return
    cell = np.floor(edge / (1024. * eps)).astype(np.int64)
    keys = cell[:, :, 0] * 2**32 + cell[:, :, 1]
    ix, iy = keys[:, 0].argsort(), keys[:, 1].argsort()
    if not np.array_equal(keys[ix, 0], keys[iy, 1]) or np.any(ix == iy):
        return
    if not np.all(abs(edge[ix, 0] - edge[iy, 1]) <= eps / 2.):
        return
    if np.unique(keys[:, 0, None] + np.array([0, 1, 2**32, 2**32+1])).size != 4*n:
        return
    following = np.empty(n, np.intp)
    following[iy] = ix
    # Match the first point inserted by the ordered welder.
    xy = edge[:, 0].copy()
    earlier = iy < ix
    xy[ix[earlier]] = edge[iy[earlier], 1]
    owners = group.owner[ids[keep]]
    local = ids[keep] - group.offsets[owners]
    spans = [SourceSpan(group.regions[r].owner, i, u, v)
             for r, i, (u, v) in zip(owners.tolist(), local.tolist(), fractions[keep].tolist())]
    seen, loops = bytearray(n), []
    following = following.tolist()
    for i in range(n):
        if seen[i]:
            continue
        row = []
        while not seen[i]:
            row.append(i)
            seen[i] = 1
            i = following[i]
        points = xy[row]
        start = int(np.lexsort((points[:, 1], points[:, 0]))[0])
        points = np.roll(points, -start, 0)
        if not abs(signed_area(points)) > eps**2:
            return
        points.flags.writeable = False
        loops.append(BoundaryLoop(points, tuple(spans[j] for j in row[start:] + row[:start])))
    return tuple(sorted(loops, key=lambda loop: (loop.hole, tuple(loop.xy[0]))))
