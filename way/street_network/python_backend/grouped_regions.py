"""Bounded grouped operations for multi-polygon physical footprints."""
import numpy as np
from .mesh import cross
from .region_rows import classify_rows, expand_ranges


class GroupedRegions:
    def __init__(self, regions, offsets, bounds, epsilon):
        self.regions, self.offsets, self.epsilon = regions, offsets, epsilon
        self.bounds = np.asarray(bounds)
        self.a = np.concatenate([r.xy for r in regions])
        self.b = np.roll(self.a, -1, axis=0)
        self.b[offsets[1:] - 1] = self.a[offsets[:-1]]
        self.edge = self.b - self.a
        self.owner = np.repeat(np.arange(len(regions)), np.diff(offsets))

    def _pair_steps(self, low, high):
        """Sweep the cheaper axis in bounded rows, before any cut is made."""
        starts = np.arange(1, len(low) + 1)
        preferred = np.argmin(np.sum(high - low, axis=0) /
                              np.maximum(np.ptp(self.a, axis=0), self.epsilon))
        best = None
        for axis in (preferred, 1 - preferred):
            yield
            order = np.argsort(low[:, axis], kind='stable')
            stop = np.searchsorted(low[order, axis], high[order, axis], side='right')
            size = int((stop - starts).sum())
            if best is None or size < best[0]:
                best = size, order, stop, axis
            if size <= 65536:
                break
        size, order, stop, axis = best
        if size > 524288:
            return None
        other = 1 - axis
        cumulative = np.r_[0, np.cumsum(stop - starts)] if size > 65536 else None
        left, right = [], []
        at = kept = 0
        while at < len(low):
            end = len(low)
            if cumulative is not None:
                yield
                end = np.searchsorted(cumulative, cumulative[at] + 65536, side='right') - 1
                if end <= at:
                    return None
            pairs = expand_ranges(starts[at:end], stop[at:end], 65536)
            if pairs is None:
                return None
            i, j = order[pairs[0] + at], order[pairs[1]]
            keep = (high[i, other] >= low[j, other]) & (high[j, other] >= low[i, other])
            i, j = i[keep], j[keep]
            if cumulative is None:
                return i, j
            kept += len(i)
            if kept > 32768:
                return None
            left.append(i)
            right.append(j)
            at = end
        return np.concatenate(left), np.concatenate(right)

    def split_steps(self, cuts, *, probe_region=None, reject_intervals=None):
        """False requests scalar splitting. None rejects a speculative union."""
        a, edge, eps = self.a, self.edge, self.epsilon
        end = a + edge
        low, high = np.minimum(a, end), np.maximum(a, end) + eps
        pair = yield from self._pair_steps(low, high)
        if pair is None:
            return False
        i, j = pair
        u, v = np.minimum(i, j), np.maximum(i, j)
        left, right = self.owner[u], self.owner[v]
        same = left == right
        adjacent = (v == u + 1) | ((u == self.offsets[left]) & (v + 1 == self.offsets[left + 1]))
        overlap = np.all(self.bounds[:, None, 1] + eps >= self.bounds[None, :, 0], axis=2)
        keep = np.where(same, ~adjacent, (overlap & overlap.T)[left, right])
        u, v, same = u[keep], v[keep], same[keep]
        if len(u) > 8192:
            return False
        yield
        length = np.linalg.norm(edge, axis=1)
        d, e = edge[u], edge[v]
        delta = a[v] - a[u]
        det = cross(d, e)
        parallel = abs(det) <= 1e-12 * length[u] * length[v]
        ta = np.divide(cross(delta, e), det, out=np.zeros_like(det), where=~parallel)
        tb = np.divide(cross(delta, d), det, out=np.zeros_like(det), where=~parallel)
        valid = (~parallel & (ta >= -eps / length[u]) & (ta <= 1. + eps / length[u])
                 & (tb >= -eps / length[v]) & (tb <= 1. + eps / length[v]))
        collinear = parallel & (abs(cross(delta, d)) <= eps * length[u])
        # Preserve the original ordering of invalid-input diagnostics.
        if np.any((valid | collinear) & same) or collinear.sum() > 1024:
            return False
        # A curb witness reads only one owner's intervals. Never bypass
        # scalar validation or the full arrangement's interval budget.
        if (probe_region is not None and reject_intervals is not None
                and len(a) + 2*valid.sum() + 4*collinear.sum() <= 20000):
            owner = next((i for i, r in enumerate(self.regions) if r is probe_region), None)
            if owner is not None:
                lo, hi = self.offsets[owner:owner+2]
                local = [[0., 1.] for _ in range(hi-lo)]
                incident = collinear & ((self.owner[u] == owner) | (self.owner[v] == owner))
                yield from self._append_steps(local, u, v, ta, tb, valid, incident,
                                              end, length, lo, hi)
                partial = self.intervals(local, offset=lo)
                yield
                if partial is not None and reject_intervals(self, partial):
                    return None
        yield from self._append_steps(cuts, u, v, ta, tb, valid, collinear, end, length)
        return True

    def _append_steps(self, cuts, u, v, ta, tb, valid, collinear, end, length, lo=0, hi=None):
        a, edge, eps = self.a, self.edge, self.epsilon
        for indices, values in ((u, ta), (v, tb)):
            take = valid if hi is None else valid & (indices >= lo) & (indices < hi)
            for k, t in zip((indices[take]-lo).tolist(), np.clip(values[take], 0., 1.).tolist()):
                cuts[k].append(t)
        for index, (i, j) in enumerate(zip(u[collinear], v[collinear])):
            if index % 64 == 0:
                yield
            for x, y in ((i, j), (j, i)):
                if hi is not None and not lo <= x < hi:
                    continue
                for p in (a[y], end[y]):
                    t = float((p - a[x]) @ edge[x] / length[x]**2)
                    if -eps / length[x] <= t <= 1. + eps / length[x]:
                        cuts[x-lo].append(float(np.clip(t, 0., 1.)))

    def intervals(self, cuts, *, offset=0):
        # Limit the worst case before expanding even one heavily split edge.
        if sum(len(row) - 1 for row in cuts) > 20000:
            return None
        edge = self.edge[offset:offset+len(cuts)]
        short = np.max(abs(edge), axis=1) <= 2 * self.epsilon
        count = np.ones(len(cuts), dtype=np.int32)
        partial = []
        changed = short.copy()
        for k, values in enumerate(cuts):
            if len(values) == 2 and not short[k]:
                continue
            changed[k] = True
            length = np.linalg.norm(edge[k])
            start, count[k] = 0., 0
            for t in sorted(values)[1:]:
                if (t - start) * length > self.epsilon:
                    partial.append((start, t))
                    count[k] += 1
                    start = t
        indices = np.repeat(np.arange(len(cuts)), count)
        fractions = np.empty((len(indices), 2))
        fractions[:] = (0., 1.)
        if partial:
            fractions[changed[indices]] = partial
        if offset:
            indices += offset
        return indices, fractions

    def select_steps(self, indices, fractions, coincident):
        """Emit retained spans in source order. A declined leaf requests scalar classification."""
        yield
        vectors = self.edge[indices]
        middle = self.a[indices] + fractions.mean(axis=1)[:, None] * vectors
        ends = self.a[indices, None] + fractions[..., None] * vectors[:, None]
        src = self.owner[indices]
        result = classify_rows(middle, self.a, self.b, self.epsilon,
                               owners=self.owner, sources=src, bounds=self.bounds)
        if result is None:
            if len(indices) <= 64:
                yield indices, fractions, middle, ends, None
                return
            half = len(indices) // 2
            yield from self.select_steps(indices[:half], fractions[:half], coincident)
            yield from self.select_steps(indices[half:], fractions[half:], coincident)
            return
        inside, boundary = result
        width = len(self.regions)
        hits = np.flatnonzero(boundary >= 0)
        if len(hits):
            rows, q = hits // width, boundary[hits]
            e = self.edge[q]
            delta = ends[rows] - self.a[q, None]
            frac = np.clip(np.sum(delta * e[:, None], axis=-1) / np.sum(e * e, axis=-1)[:, None], 0., 1.)
            distance = np.sum((delta - frac[..., None] * e[:, None])**2, axis=-1)
            for k, slot in enumerate(hits):
                if k % 128 == 0:
                    yield
                row, target = rows[k], self.owner[q[k]]
                if np.any(distance[k] > self.epsilon**2):
                    yield
                    if not coincident(*ends[row], self.regions[target].xy, self.epsilon):
                        continue
                alignment = e[k] @ vectors[row]
                inside[slot] = alignment < 0 or (alignment > 0 and target < src[row])
        keep = ~inside.reshape(-1, width).any(axis=1)
        yield indices, fractions, middle, ends, keep
