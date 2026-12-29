"""Bounded planar union of sampled physical footprints, without face meshes.

This is preparation for compound junction construction. It returns oriented
boundary loops and their original curve-segment provenance, never triangles or
an accepted pavement surface. Input loops must be simple and counterclockwise.
"""
from dataclasses import dataclass
import math
import numpy as np
from .mesh import cross
from .updates import drain_steps
from .region_pairs import PairBudget, SegmentPairIndex
from .region_rows import classify_rows


class BoundaryIncidenceError(ValueError):
    """A retained boundary vertex does not have one incoming and one outgoing edge."""


def signed_area(points):
    local = points - points[0]
    return float(np.sum(cross(local, np.roll(local, -1, axis=0))) * .5)


@dataclass(frozen=True)
class Region:
    owner: object
    xy: np.ndarray
    # A consolidated curve lookup may describe only an exterior while the
    # physical source union also has holes. It is never an area operand.
    boundary_only: bool = False

    def __post_init__(self):
        xy = np.array(self.xy, dtype=float, copy=True)
        if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3
                or not np.all(np.isfinite(xy)) or signed_area(xy) <= 1e-12
                or np.min(np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)) <= 1e-8):
            raise ValueError('A region requires a finite, simple, CCW boundary with distinct vertices')
        edge = np.roll(xy, -1, axis=0) - xy
        previous = np.roll(edge, 1, axis=0)
        if np.any((np.sum(edge * previous, axis=1) < 0.)
                  & (abs(cross(edge, previous)) <= 1e-12 * np.linalg.norm(edge, axis=1) * np.linalg.norm(previous, axis=1))):
            raise ValueError('A physical footprint boundary backtracks over itself')
        xy.flags.writeable = False
        object.__setattr__(self, 'xy', xy)


@dataclass(frozen=True)
class SourceSpan:
    owner: object
    segment: int
    first: float
    last: float


@dataclass(frozen=True)
class BoundaryLoop:
    xy: np.ndarray
    spans: tuple

    @property
    def area(self):
        return signed_area(self.xy)

    @property
    def hole(self):
        return self.area < 0.


def _classify(points, polygon, epsilon):
    """Even/odd interior plus nearest coincident boundary edge, in batches."""
    return _classify_edges(points, polygon, np.roll(polygon, -1, axis=0), epsilon)


def _classify_edges(points, a, b, epsilon):
    """Ray parity and closest boundary index for a supplied set of original edges."""
    if (2 <= len(points) <= 20000 and len(a) <= 20000 and len(a) * len(points) >= 2048
            and 1e-12 <= epsilon <= 1. and all(isinstance(v, np.ndarray) and v.dtype == np.float64
                                                for v in (points, a, b))):
        answer = classify_rows(points, a, b, epsilon)
        if answer is not None:
            return answer
    return _exhaustive_edges(points, a, b, epsilon)


def _exhaustive_edges(points, a, b, epsilon):
    edge = b - a
    length2 = np.sum(edge * edge, axis=1)
    inside, boundary = np.empty(len(points), bool), np.full(len(points), -1, np.int32)
    # Indexing can decline unusually large polygons. Bound the largest
    # (point, edge, coordinate) temporary in that exhaustive path as well.
    batch = max(1, min(128, 32768 // max(1, len(a))))
    for start in range(0, len(points), batch):
        p = points[start:start + batch]
        delta = p[:, None] - a
        fraction = np.clip(np.sum(delta * edge, axis=-1) / length2, 0., 1.)
        distance2 = np.sum((delta - fraction[..., None] * edge) ** 2, axis=-1)
        nearest = np.argmin(distance2, axis=1)
        hit = distance2[np.arange(len(p)), nearest] <= epsilon ** 2
        boundary[start:start + len(p)] = np.where(hit, nearest, -1)
        crosses = (a[:, 1] > p[:, None, 1]) != (b[:, 1] > p[:, None, 1])
        offset = np.divide((p[:, None, 1] - a[:, 1]) * edge[:, 0], edge[:, 1],
                           out=np.zeros_like(distance2), where=crosses)
        intersections = a[:, 0] + offset
        inside[start:start + len(p)] = np.count_nonzero(crosses & (p[:, None, 0] < intersections), axis=1) % 2 == 1
    return inside, boundary


def _coincident_interval(first, last, polygon, epsilon):
    """Certify a whole segment inside the existing boundary welding tubes.

    Each finite polygon edge contributes its exact strip and endpoint disks.
    Their intervals along the source segment must cover it without a gap.
    This also covers unequal sampling across several almost-collinear chords.
    """
    vector=last-first
    length=float(np.linalg.norm(vector))
    along=vector/length
    a,b=polygon,np.roll(polygon,-1,axis=0)
    edge=b-a
    lengths=np.linalg.norm(edge,axis=1)
    direction=edge/lengths[:,None]
    delta=first-a
    slope=cross(along,direction)
    distance=cross(delta,direction)
    projection=np.sum(delta*direction,axis=1)
    speed=direction@along
    # Intersect the interval with both finite strip constraints per edge.
    # A constant coordinate either excludes the strip or leaves it unchanged.
    low, high = np.zeros_like(lengths), np.full_like(lengths, length)
    for value, change, minimum, maximum in ((distance, slope, -epsilon, epsilon),
                                            (projection, speed, 0., lengths)):
        moving = change != 0.
        high[~moving & ((value < minimum) | (value > maximum))] = -1.
        p = np.divide(minimum - value, change, out=np.full_like(change, -np.inf), where=moving)
        q = np.divide(maximum - value, change, out=np.full_like(change, np.inf), where=moving)
        low = np.maximum(low, np.minimum(p, q))
        high = np.minimum(high, np.maximum(p, q))
    active = low <= high
    intervals = list(zip(low[active], high[active]))
    # A shared vertex disk is identical for both adjacent finite edges.
    centers=-(delta@along)
    perpendicular=cross(delta,along)
    for i in np.flatnonzero(abs(perpendicular) <= epsilon):
        radius = math.sqrt(max(0., epsilon**2 - perpendicular[i]**2))
        left, right = max(0., centers[i] - radius), min(length, centers[i] + radius)
        if left <= right:
            intervals.append((left, right))
    covered=0.
    for low,high in sorted(intervals):
        if low>covered:
            return False
        covered=max(covered,high)
        if covered>=length:
            return True
    return False


class _Nodes:
    def __init__(self, epsilon):
        self.epsilon, self.points, self.buckets = epsilon, [], {}

    def add_ordered(self, points):
        cells = np.floor(points / self.epsilon)
        if not np.all(abs(cells) < 2**62):
            return [self.add(point) for point in points]
        result = []
        last = None
        for point, (x, y) in zip(points, cells.astype(np.int64)):
            # Only an exact consecutive repeat has no intervening insertion.
            if last is not None and point[0] == last[0] and point[1] == last[1]:
                result.append(result[-1])
            else:
                result.append(self.add(point, (int(x), int(y))))
            last = point
        return result

    def add(self, point, cell=None):
        if cell is None:
            cell = tuple(np.floor(point / self.epsilon).astype(np.int64))
        for x in range(cell[0] - 1, cell[0] + 2):
            for y in range(cell[1] - 1, cell[1] + 2):
                for index in self.buckets.get((x, y), ()):
                    if np.linalg.norm(self.points[index] - point) <= self.epsilon:
                        return index
        index = len(self.points)
        self.points.append(point.copy())
        self.buckets.setdefault(cell, []).append(index)
        return index


def _separated_points(xy, epsilon):
    """Prove that no two vertices can compete for an epsilon weld."""
    if not 1e-12 <= epsilon <= 1. or not np.max(abs(xy)) <= epsilon * 2**40:
        return False
    # Near vertices share a grid corner. Signed coordinates fit in 31 bits.
    cell = np.floor(xy/(1024.*epsilon)).astype(np.int64)
    keys = cell[:, 0]*2**32 + cell[:, 1]
    return np.unique(keys[:, None] + np.array([0, 1, 2**32, 2**32+1])).size == 4*len(xy)


def _isolated_loop(region, epsilon):
    """Reproduce the ordered welder when only consecutive endpoints can meet."""
    xy = region.xy
    n = len(xy)
    if type(region) is not Region or not 12 <= n <= 8192 or not _separated_points(xy, epsilon):
        return None
    following = np.roll(xy, -1, axis=0)
    edge = following - xy
    ends = xy + edge
    if np.max(abs(ends-following)) > epsilon/8:
        return None
    vertices = np.roll(ends, 1, axis=0)
    vertices[0] = xy[0] + 0.*edge[0]
    start = int(np.lexsort((vertices[:, 1], vertices[:, 0]))[0])
    vertices = np.roll(vertices, -start, axis=0)
    if not abs(signed_area(vertices)) > epsilon**2:
        return None
    vertices.flags.writeable = False
    spans = tuple(SourceSpan(region.owner, (start+i) % n, 0., 1.) for i in range(n))
    return BoundaryLoop(vertices, spans)


def _simple_rim(region, epsilon):
    """Prove there are no nonadjacent candidate pairs before allocating cuts."""
    xy = region.xy
    n = len(xy)
    # Use the splitter's exact reconstructed endpoints and inclusive boxes.
    ends = xy + (np.roll(xy, -1, 0) - xy)
    low = np.minimum(xy, ends)
    high = np.maximum(xy, ends) + epsilon
    axis = int(np.argmin(np.sum(high - low, axis=0) / np.maximum(np.ptp(xy, axis=0), epsilon)))
    order = low[:, axis].argsort()
    index = np.arange(n)
    count = np.searchsorted(low[order, axis], high[order, axis], side='right') - index - 1
    total = count.sum()
    if total > 12*n or count.min() < 0:
        return None
    rows = np.repeat(index, count)
    following = rows + np.arange(total) + 1 - np.repeat(np.cumsum(count) - count, count)
    a, b = order[rows], order[following]
    gap = abs(a - b)
    other = 1 - axis
    if np.any((gap > 1) & (gap < n-1) & (low[a, other] <= high[b, other])
              & (low[b, other] <= high[a, other])):
        return None
    return _isolated_loop(region, epsilon)


class RegionUnion:
    """Segment arrangement with bounded NumPy scratch and explicit provenance.

    epsilon is a numerical welding distance, not visual curve tolerance. The
    caller samples the intended curves independently before invoking this step.
    Point-only contacts need a dedicated contact pattern and are diagnosed.
    """
    def __init__(self, *, epsilon=1e-7, max_segments=8192, max_pair_tests=8_000_000):
        if (not math.isfinite(epsilon) or epsilon <= 0. or type(max_segments) is not int or max_segments < 3
                or type(max_pair_tests) is not int or max_pair_tests < 1):
            raise ValueError('Invalid region union budget')
        self.epsilon = epsilon
        self.max_segments, self.max_pair_tests = max_segments, max_pair_tests

    def _classification_candidates(self, points, bounds):
        minimum, maximum = bounds
        # This is only a broad phase. Preserve narrow-phase cancellation at
        # large coordinate ranges by conservatively overselecting its finite
        # arithmetic error; the actual classification epsilon stays unchanged.
        rounding=32.*np.finfo(float).eps*np.maximum(1.,np.maximum(abs(minimum),abs(maximum)))
        return np.all(points >= minimum-self.epsilon-rounding, axis=1) & np.all(points <= maximum+self.epsilon+rounding, axis=1)

    def _classify_batch(self, middle, endpoints, source_edges, vectors, region, regions, owner_bounds, classifier):
        keep=np.ones(len(middle),bool)
        for other in regions:
            if other.owner==region.owner:continue
            possible=np.flatnonzero(keep & self._classification_candidates(middle,owner_bounds[other.owner]))
            if not len(possible):continue
            classify = classifier if len(other.xy) >= 128 else _classify
            inside,boundary=classify(middle[possible],other.xy,self.epsilon)
            # A midpoint can be close to a shallow transverse crossing even
            # though the retained interval leaves the welding neighbourhood.
            # Owner ties describe whole coincident intervals. Use the exact
            # interior result if the interval leaves the boundary tubes;
            # otherwise two crossing exterior pieces can both survive.
            hits=np.flatnonzero(boundary>=0)
            if len(hits):
                first=other.xy[boundary[hits]]
                direction=other.xy[(boundary[hits]+1)%len(other.xy)]-first
                delta=endpoints[possible[hits]]-first[:,None,:]
                fraction=np.clip(np.sum(delta*direction[:,None,:],axis=-1)
                    /np.sum(direction*direction,axis=-1)[:,None],0.,1.)
                distance2=np.sum((delta-fraction[...,None]*direction[:,None,:])**2,axis=-1)
                for index in np.flatnonzero(np.any(distance2>self.epsilon**2,axis=1)):
                    at=hits[index]
                    if not _coincident_interval(*endpoints[possible[at]],other.xy,self.epsilon):
                        boundary[at]=-1
            keep[possible]&=~(inside & (boundary<0))
            for index in np.flatnonzero(boundary>=0):
                edge=boundary[index]
                direction=other.xy[(edge+1)%len(other.xy)]-other.xy[edge]
                at=possible[index]
                # Keep the original two-vector dot arithmetic and lower-owner
                # tie. Batching must not alter coincident span provenance.
                alignment=direction@vectors[source_edges[at]]
                if alignment<0. or (alignment>0. and other.owner<region.owner):keep[at]=False
        return keep

    def _split_pair(self, first, second, offsets, cuts, *, same=False):
        self._split_candidates(first, second, offsets, cuts, None, same=same)

    def _split_pair_indexed(self, first, second, offsets, cuts, budget, *, same=False):
        self._split_candidates(first, second, offsets, cuts, budget, same=same)

    def _overlapping_bounds(self, amin, amax, bmin, bmax, *, same):
        """Return ordered pairs of overlapping boxes from the bounded exhaustive pass."""
        tolerance = self.epsilon
        batch = max(1, min(128, 32768 // len(bmin)))
        upper_b = bmax + tolerance
        columns = np.arange(len(bmin)) if same else None
        for start in range(0, len(amin), batch):
            low = amin[start:start + batch]
            high = amax[start:start + batch] + tolerance
            nearby = high[:, None, 0] >= bmin[:, 0]
            nearby &= high[:, None, 1] >= bmin[:, 1]
            nearby &= upper_b[:, 0] >= low[:, None, 0]
            nearby &= upper_b[:, 1] >= low[:, None, 1]
            if same:
                rows = np.arange(start, start + len(low))[:, None]
                nearby &= columns > rows + 1
                nearby &= ~((rows == 0) & (columns == len(bmin) - 1))
            rows, hits = np.nonzero(nearby)
            if len(rows):
                yield start + rows, hits

    def _split_candidates(self, first, second, offsets, cuts, budget, *, same):
        epsilon = self.epsilon
        aa, bb = first.xy, second.xy
        da, db = np.roll(aa, -1, axis=0) - aa, np.roll(bb, -1, axis=0) - bb
        la, lb = np.linalg.norm(da, axis=1), np.linalg.norm(db, axis=1)
        amin, amax = np.minimum(aa, aa + da), np.maximum(aa, aa + da)
        bmin, bmax = np.minimum(bb, bb + db), np.maximum(bb, bb + db)
        if budget is None:
            pairs = self._overlapping_bounds(amin, amax, bmin, bmax, same=same)
        else:
            index = SegmentPairIndex(bmin, bmax, epsilon)
            pairs = index.batches(amin, amax, budget, same=same)
        for row, column in pairs:
            a, d, b, e = aa[row], da[row], bb[column], db[column]
            delta = b - a
            determinant = cross(d, e)
            parallel = abs(determinant) <= 1e-12 * la[row] * lb[column]
            ta = np.divide(cross(delta, e), determinant, out=np.zeros_like(determinant), where=~parallel)
            tb = np.divide(cross(delta, d), determinant, out=np.zeros_like(determinant), where=~parallel)
            valid = ~parallel
            valid &= (ta >= -epsilon / la[row]) & (ta <= 1. + epsilon / la[row])
            valid &= (tb >= -epsilon / lb[column]) & (tb <= 1. + epsilon / lb[column])
            if same and np.any(valid):
                raise ValueError('A physical footprint boundary intersects or touches itself')
            for hit in np.flatnonzero(valid):
                cuts[offsets[0] + row[hit]].append(float(np.clip(ta[hit], 0., 1.)))
                cuts[offsets[1] + column[hit]].append(float(np.clip(tb[hit], 0., 1.)))
            collinear = parallel & (abs(cross(delta, d)) <= epsilon * la[row])
            if same and np.any(collinear):
                raise ValueError('A physical footprint boundary overlaps or touches itself')
            for hit in np.flatnonzero(collinear):
                i, j = row[hit], column[hit]
                for point in (bb[j], bb[j] + db[j]):
                    t = float((point - aa[i]) @ da[i] / la[i] ** 2)
                    if -epsilon / la[i] <= t <= 1. + epsilon / la[i]:
                        cuts[offsets[0] + i].append(float(np.clip(t, 0., 1.)))
                for point in (aa[i], aa[i] + da[i]):
                    t = float((point - bb[j]) @ db[j] / lb[j] ** 2)
                    if -epsilon / lb[j] <= t <= 1. + epsilon / lb[j]:
                        cuts[offsets[1] + j].append(float(np.clip(t, 0., 1.)))

    def build(self, regions):
        return drain_steps(self.build_steps(regions))

    def build_steps(self, regions):
        return (yield from self._build_steps(regions))

    def _build_steps(self, regions, reject_intervals=None, *, probe_region=None):
        """A speculative caller may decline a split arrangement before welding."""
        regions = tuple(sorted(regions, key=lambda r: r.owner))
        if any(getattr(region, 'boundary_only', False) for region in regions):
            raise ValueError('A boundary-only region cannot be a physical union operand')
        if not regions:
            return ()
        if len({r.owner for r in regions}) != len(regions):
            raise ValueError('Union region owners must be distinct')
        attempt = None
        if type(self) is RegionUnion and reject_intervals is None and probe_region is None:
            from .paths import _planning_frames
            frames = _planning_frames.get()
            if frames is not None:
                attempt = frames.unions.attempt(self, regions)
        work = self._assemble_steps(regions, reject_intervals, probe_region, attempt)
        if attempt is not None:
            return (yield from attempt.run(work))
        return (yield from work)

    def _assemble_steps(self, regions, reject_intervals, probe_region, attempt):
        counts = [len(r.xy) for r in regions]
        if sum(counts) > self.max_segments:
            raise ValueError('Compound boundary exceeds its segment budget')
        if (len(regions)==1 and type(self) is RegionUnion and type(regions[0]) is Region
                and self.max_pair_tests==8_000_000 and 24<=counts[0]<=1024
                and reject_intervals is None and probe_region is None and 1e-12<=self.epsilon<=1.):
            yield
            loop = _simple_rim(regions[0], self.epsilon)
            if loop is not None:
                return (loop,)
        offsets = np.r_[0, np.cumsum(counts)]
        cuts = [[0., 1.] for _ in range(int(offsets[-1]))]
        tested = sum(count * (count - 1) // 2 for count in counts)
        bounds = [(region.xy.min(axis=0), region.xy.max(axis=0)) for region in regions]
        owner_bounds = {region.owner: bound for region,bound in zip(regions,bounds)}
        estimate = tested
        for i in range(len(regions)):
            if estimate > self.max_pair_tests:
                break
            for j in range(i + 1, len(regions)):
                if not (np.any(bounds[i][1] + self.epsilon < bounds[j][0])
                        or np.any(bounds[j][1] + self.epsilon < bounds[i][0])):
                    estimate += counts[i] * counts[j]
                    if estimate > self.max_pair_tests:
                        break
        # Preserve the original arithmetic and dispatch for every previously
        # accepted input. Only over-budget arrangements use spatial pruning.
        budget = PairBudget(self.max_pair_tests) if estimate > self.max_pair_tests else None
        grouped = None
        if (type(self) is RegionUnion and 2 <= len(regions) <= 64 and sum(counts) <= 20000
                and 1e-12 <= self.epsilon <= 1. and np.max(np.abs(bounds)) <= 1e12):
            from .grouped_regions import GroupedRegions
            grouped = GroupedRegions(regions, offsets, bounds, self.epsilon)
        split = False
        # A sweep visits at most 20,000 rows and 524,288 box pairs.
        # It can therefore replace the grid under the default budget.
        # Keep custom indexed limits and the original selection dispatch.
        splitter = grouped
        if (splitter is None and type(self) is RegionUnion and self.max_pair_tests == 8_000_000
                and len(regions) <= 256 and 256 <= sum(counts) <= 20000
                and 1e-12 <= self.epsilon <= 1. and np.max(np.abs(bounds)) <= 1e12):
            from .grouped_regions import GroupedRegions
            splitter = GroupedRegions(regions, offsets, bounds, self.epsilon)
        if splitter is not None and (budget is None or self.max_pair_tests == 8_000_000):
            if splitter is grouped and probe_region is not None and reject_intervals is not None:
                split = yield from splitter.split_steps(cuts, probe_region=probe_region,
                                                        reject_intervals=reject_intervals)
                if split is None:
                    return None
            else:
                split = yield from splitter.split_steps(cuts)
        del splitter
        if not split:
            yield from self._split_steps(regions, offsets, cuts, budget)
        if (len(regions) == 1 and type(self) is RegionUnion and reject_intervals is None
                and all(len(row) == 2 for row in cuts)):
            yield
            loop = _isolated_loop(regions[0], self.epsilon)
            if loop is not None:
                return (loop,)
        intervals = grouped.intervals(cuts) if grouped is not None else None
        if reject_intervals is not None and intervals is not None:
            yield
            if reject_intervals(grouped, intervals):
                return None
        # These immutable polygons can be queried by many other operands.
        # Keep the spatial index local to this one union, including cancellation.
        from .prepared_source_classifier import SourceProofClassifier
        classifier = SourceProofClassifier()
        nodes, retained = _Nodes(self.epsilon), {}
        if intervals is None:
            yield from self._ordinary_steps(regions, offsets, cuts, owner_bounds, classifier, nodes, retained)
        else:
            if attempt is not None:
                selected = yield from attempt.select(grouped, *intervals)
                if selected is not None:
                    from .planning_unions import paired_loops
                    yield
                    loops = paired_loops(grouped, *intervals, *selected)
                    if loops is not None:
                        return loops
                    ends, keep = selected
                    indices, fractions = intervals
                    for start in range(0, len(indices), 8192):
                        yield
                        row = slice(start, start + 8192)
                        self._retain(grouped, indices[row], fractions[row], ends[row], keep[row], nodes, retained)
                    return self._loops(nodes, retained)
            yield from self._grouped_steps(grouped, intervals, owner_bounds, classifier, nodes, retained)
        return self._loops(nodes, retained)

    def _grouped_steps(self, group, intervals, owner_bounds, classifier, nodes, retained):
        indices, fractions = intervals
        size = min(8192, 131072 // len(group.regions))
        for start in range(0, len(indices), size):
            batch = slice(start, start + size)
            for item in group.select_steps(indices[batch], fractions[batch], _coincident_interval):
                if item is None:
                    yield
                    continue
                ids, fr, middle, ends, keep = item
                owners = group.owner[ids]
                local = ids - group.offsets[owners]
                if keep is None:
                    # Only this small leaf declined. Reuse the already paid-for cuts.
                    keep = np.empty(len(ids), bool)
                    for owner in np.unique(owners):
                        yield
                        selected = owners == owner
                        seg = slice(group.offsets[owner], group.offsets[owner + 1])
                        keep[selected] = self._classify_batch(
                            middle[selected], ends[selected], local[selected], group.edge[seg],
                            group.regions[owner], group.regions, owner_bounds, classifier)
                self._retain(group, ids, fr, ends, keep, nodes, retained)

    @staticmethod
    def _retain(group, ids, fr, ends, keep, nodes, retained):
        owners = group.owner[ids]
        local = ids - group.offsets[owners]
        welded = nodes.add_ordered(ends[keep].reshape(-1, 2))
        for i, u, v in zip(np.flatnonzero(keep), welded[::2], welded[1::2]):
            if u != v:
                owner = group.regions[owners[i]].owner
                retained.setdefault((u, v), SourceSpan(owner, int(local[i]), *fr[i].tolist()))

    def _split_steps(self, regions, offsets, cuts, budget):
        for i, region in enumerate(regions):
            yield
            if budget is None:
                self._split_pair(region, region, (offsets[i], offsets[i]), cuts, same=True)
            else:
                self._split_pair_indexed(region, region, (offsets[i], offsets[i]), cuts, budget, same=True)
        for i, first in enumerate(regions):
            for j in range(i + 1, len(regions)):
                second = regions[j]
                if (np.any(first.xy.max(axis=0) + self.epsilon < second.xy.min(axis=0))
                        or np.any(second.xy.max(axis=0) + self.epsilon < first.xy.min(axis=0))):
                    continue
                yield
                if budget is None:
                    self._split_pair(first, second, (offsets[i], offsets[j]), cuts)
                else:
                    self._split_pair_indexed(first, second, (offsets[i], offsets[j]), cuts, budget)

    def _ordinary_steps(self, regions, offsets, cuts, owner_bounds, classifier, nodes, retained):
        for ri, region in enumerate(regions):
            yield
            vectors=np.roll(region.xy,-1,axis=0)-region.xy
            edges, intervals = [], []

            def flush():
                if not edges:
                    return
                indices = np.asarray(edges, dtype=np.intp)
                fractions = np.asarray(intervals)
                a, delta = region.xy[indices], vectors[indices]
                middle = a + fractions.mean(axis=1)[:, None] * delta
                endpoints = a[:, None, :] + fractions[..., None] * delta[:, None, :]
                keep = self._classify_batch(middle, endpoints, indices, vectors,
                                            region, regions, owner_bounds, classifier)
                selected = np.flatnonzero(keep)
                ids = nodes.add_ordered(endpoints[selected].reshape(-1, 2))
                for i, u, v in zip(selected, ids[::2], ids[1::2]):
                    if u != v:
                        retained.setdefault((u, v), SourceSpan(region.owner, edges[i], *intervals[i]))
                edges.clear()
                intervals.clear()

            # An uncut edge safely longer than epsilon has exactly one interval.
            # Keep scalar length arithmetic for all split and borderline edges.
            long_edges = np.max(abs(vectors), axis=1) > 2. * self.epsilon
            for si, values in enumerate(cuts[offsets[ri]:offsets[ri+1]]):
                if len(values) == 2 and long_edges[si]:
                    if len(edges) == 8192:
                        yield
                        flush()
                    edges.append(si)
                    intervals.append((0., 1.))
                    continue
                length = np.linalg.norm(vectors[si])
                unique = [0.]
                for t in sorted(values)[1:]:
                    if (t - unique[-1]) * length > self.epsilon:
                        unique.append(t)
                for start in range(0, len(unique)-1, 8192):
                    part = list(zip(unique[start:start+8192], unique[start+1:start+8193]))
                    if len(edges) + len(part) > 8192:
                        yield
                        flush()
                    edges.extend([si] * len(part))
                    intervals.extend(part)
            flush()

    def _loops(self, nodes, retained):
        outgoing, incoming = {}, {}
        for u, v in retained:
            outgoing.setdefault(u, []).append(v)
            incoming.setdefault(v, []).append(u)
        if any(len(outgoing.get(i, ())) != 1 or len(incoming.get(i, ())) != 1 for i in outgoing.keys() | incoming.keys()):
            raise BoundaryIncidenceError('Compound boundary has a point-only contact or unresolved numerical incidence')
        pending, loops = set(retained), []
        while pending:
            first = min(pending)
            edge, ids, spans = first, [], []
            while True:
                if edge not in pending:
                    raise ValueError('Compound boundary does not close into disjoint loops')
                pending.remove(edge)
                ids.append(edge[0])
                spans.append(retained[edge])
                edge = (edge[1], outgoing[edge[1]][0])
                if edge == first:
                    break
            xy = np.array([nodes.points[i] for i in ids])
            start = min(range(len(xy)), key=lambda i: tuple(xy[i]))
            xy = np.roll(xy, -start, axis=0)
            xy.flags.writeable = False
            spans = tuple(spans[start:] + spans[:start])
            if abs(signed_area(xy)) <= self.epsilon ** 2:
                raise ValueError('Compound boundary encloses no physical area')
            loops.append(BoundaryLoop(xy, spans))
        return tuple(sorted(loops, key=lambda loop: (loop.hole, tuple(loop.xy[0]))))
