"""Bounded visibility cuts for an indented simple boundary, without triangles."""
import math
import numpy as np
from .updates import drain_steps
from .mesh import cross
from .quad_charts import visibility_center
from .regions import _classify, _exhaustive_edges, signed_area


class VisibilityCutFamilyError(ValueError):
    """The bounded existing-vertex cut family found no compatible option."""


def _empty_kernel(polygon):
    """Only reject if a subset of outward-relaxed planes excludes the box.

    Every surviving vertex suggests its worst offending half-plane. Using
    fewer constraints enlarges the feasible region. A nonempty or uncertain
    result still needs the ordered reference clips for the actual score.
    """
    if not 44 <= len(polygon) <= 8192 or polygon.dtype != np.float64:
        return False
    x, y = (polygon - polygon[0]).T
    dx, dy = np.roll(x, -1) - x, np.roll(y, -1) - y
    lengths = np.hypot(dx, dy)
    if lengths.min() <= 1.e-10 or not np.isfinite(lengths).all():
        return False
    nx, ny = -dy / lengths, dx / lengths
    left, right = float(x.min()), float(x.max())
    bottom, top = float(y.min()), float(y.max())
    slack = 3.e-9 + 5.e-13 * max(right - left, top - bottom)
    bounds = nx*x + ny*y - slack
    hull = [(left, bottom), (right, bottom), (right, top), (left, top)]
    for _ in range(10):
        if len(hull) < 3 or len(hull) > 72 or len(hull)*len(polygon) > 65536:
            return False
        vertices = np.asarray(hull)
        distance = vertices[:, :1]*nx + vertices[:, 1:]*ny - bounds
        worst = distance.argmin(axis=1)
        active = worst[distance[np.arange(len(hull)), worst] < -slack]
        if not len(active):
            return False
        for i in dict.fromkeys(active):
            u, v, b = float(nx[i]), float(ny[i]), float(bounds[i])
            previous = hull[-1]
            d = u*previous[0] + v*previous[1] - b
            clipped = []
            for point in hull:
                e = u*point[0] + v*point[1] - b
                if (d >= 0.) != (e >= 0.):
                    fraction = d / (d - e)
                    clipped.append((previous[0] + fraction*(point[0] - previous[0]),
                                    previous[1] + fraction*(point[1] - previous[1])))
                if e >= 0.:
                    clipped.append(point)
                previous, d = point, e
            if not clipped:
                return True
            hull = clipped
    return False


class VisibilitySplitter:
    def __init__(self, *, epsilon=1e-7, max_candidates=768, max_cuts=16, minimum_clearance_ratio=0.):
        if (not math.isfinite(epsilon) or epsilon <= 0. or type(max_candidates) is not int
                or max_candidates < 1 or type(max_cuts) is not int or max_cuts < 1
                or not math.isfinite(minimum_clearance_ratio) or not 0. <= minimum_clearance_ratio < .5):
            raise ValueError('Invalid visibility decomposition budgets')
        self.epsilon, self.max_candidates, self.max_cuts = epsilon, max_candidates, max_cuts
        self.minimum_clearance_ratio = minimum_clearance_ratio

    def visible(self, polygon, first, last):
        a, b = polygon[first], polygon[last]
        d = b - a
        length = np.linalg.norm(d)
        if length <= self.epsilon:
            return False
        edge = np.roll(polygon, -1, axis=0) - polygon
        lengths = np.linalg.norm(edge, axis=1)
        determinant = cross(d, edge)
        valid = abs(determinant) > 1e-12 * length * lengths
        t = np.divide(cross(polygon - a, edge), determinant, out=np.zeros(len(edge)), where=valid)
        u = np.divide(cross(polygon - a, d), determinant, out=np.zeros(len(edge)), where=valid)
        internal = (t * length > self.epsilon) & ((1. - t) * length > self.epsilon)
        if np.any(valid & internal & (u * lengths >= -self.epsilon) & ((1. - u) * lengths >= -self.epsilon)):
            return False
        for at in np.flatnonzero(~valid & (abs(cross(polygon - a, d)) <= self.epsilon * length)):
            ends = np.sort(np.array(((polygon[at] - a) @ d, (polygon[at] + edge[at] - a) @ d)) / (d @ d))
            if min(1., ends[-1]) - max(0., ends[0]) > self.epsilon / length:
                return False
        hit, boundary = _classify(np.array(((a + b) * .5,)), polygon, self.epsilon * .1)
        return bool(hit[0] and boundary[0] < 0)

    def _visible_row(self, polygon, edge, i, candidates, budget):
        """Bound temporary chord/edge pairs and keep scalar collinear tests."""
        n, eps = len(polygon), self.epsilon
        if type(self) is not VisibilitySplitter or n > 8192 or budget < 3 or polygon.dtype != np.float64:
            return None
        ends = [int(j) for j in candidates if min((int(j)-i) % n, (i-int(j)) % n) >= 3][:budget]
        if len(ends) < 3:
            return None
        visible = set()
        lengths = np.linalg.norm(edge, axis=1)
        a = polygon[i]
        offset = polygon - a
        numerator = cross(offset, edge)
        block = min(48, 32768 // n)
        for start in range(0, len(ends), block):
            ids = np.asarray(ends[start:start+block])
            d = polygon[ids] - a
            length = np.fromiter((np.linalg.norm(v) for v in d), float, len(d))[:, None]
            det = cross(d[:, None], edge)
            valid = abs(det) > 1.e-12 * length * lengths
            t = np.divide(numerator, det, out=np.zeros_like(det), where=valid)
            other = cross(offset, d[:, None])
            u = np.divide(other, det, out=np.zeros_like(det), where=valid)
            internal = (t * length > eps) & ((1. - t) * length > eps)
            hit = internal & valid & (u * lengths >= -eps) & ((1. - u) * lengths >= -eps)
            clear = ~np.any(hit, axis=1) & (length[:, 0] > eps)
            collinear = np.any(~valid & (abs(other) <= eps * length), axis=1)
            for j in ids[clear & collinear]:
                if self.visible(polygon, i, int(j)):
                    visible.add(int(j))
            at = ids[clear & ~collinear]
            if len(at):
                inside, near = _exhaustive_edges((a + polygon[at]) * .5, polygon,
                                                 np.roll(polygon, -1, axis=0), eps * .1)
                visible.update(at[inside & (near < 0)].tolist())
        return visible

    @staticmethod
    def cut_angle(polygon, first, last):
        angles = []
        for at, other in ((first, last), (last, first)):
            following = polygon[(at + 1) % len(polygon)] - polygon[at]
            previous = polygon[at - 1] - polygon[at]
            chord = polygon[other] - polygon[at]
            angles.extend((math.atan2(float(cross(following, chord)), float(following @ chord)) % math.tau,
                           math.atan2(float(cross(chord, previous)), float(chord @ previous)) % math.tau))
        return min(angles)

    def split(self, boundary, *, preferred=(), endpoints=None, semantic_endpoints=()):
        return drain_steps(self.split_steps(boundary, preferred=preferred, endpoints=endpoints, semantic_endpoints=semantic_endpoints))

    def split_steps(self, boundary, *, preferred=(), endpoints=None, semantic_endpoints=()):
        """Return noncrossing diagonals between existing boundary vertices.

        A cut separates complete polygonal blocks. Stop as soon as each block
        has a strict visibility kernel; neither triangle faces nor a triangular
        intermediate mesh are created. Every split keeps both boundary chains.
        """
        boundary = np.asarray(boundary, dtype=float)
        if (boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 4
                or not np.all(np.isfinite(boundary)) or signed_area(boundary) <= 0.):
            raise ValueError('Visibility splitting needs a finite CCW boundary')
        endpoints = None if endpoints is None else frozenset(endpoints)
        semantic_endpoints=frozenset(semantic_endpoints)
        if (len(semantic_endpoints)>256 or any(type(i) is not int or not 0<=i<len(boundary)
                or (endpoints is not None and i not in endpoints) for i in semantic_endpoints)):
            raise ValueError('Visibility semantic endpoints need at most 256 allowed original vertex IDs')
        cache = {}

        def kernel(indices):
            indices = tuple(indices)
            if indices not in cache:
                try:
                    polygon = boundary[list(indices)]
                    center = visibility_center(polygon)
                    edge = np.roll(polygon, -1, axis=0) - polygon
                    clearance = float(np.min(cross(edge, center - polygon) / np.linalg.norm(edge, axis=1)))
                    cache[indices] = (None if self.minimum_clearance_ratio
                        and clearance < self.minimum_clearance_ratio*math.sqrt(signed_area(polygon)) else clearance)
                except ValueError:
                    cache[indices] = None
            return cache[indices]

        pending = [tuple(range(len(boundary)))]
        cuts, attempts = [], 0
        while pending:
            yield None
            indices = pending.pop()
            if kernel(indices) is not None:
                continue
            if len(cuts) >= self.max_cuts:
                raise ValueError('Visibility decomposition exceeded its cut budget')
            polygon = boundary[list(indices)]
            edge = np.roll(polygon, -1, axis=0) - polygon
            turning = cross(np.roll(edge, 1, axis=0), edge)
            reflex = np.flatnonzero(turning < -self.epsilon ** 2)
            if not len(reflex):
                raise ValueError('Nonvisible boundary has no usable reflex cut')
            usable = reflex if endpoints is None else [i for i in reflex if indices[i] in endpoints]
            priority = [i for i in usable if indices[i] in preferred]
            ordered = sorted(usable, key=lambda i: (turning[i] / (np.linalg.norm(edge[i]) * np.linalg.norm(edge[i - 1])), int(i)))
            starts = list(dict.fromkeys((*priority, *ordered[:16])))
            available = np.arange(len(indices)) if endpoints is None else np.array(
                [i for i in range(len(indices)) if indices[i] in endpoints], dtype=int)
            ends = np.unique(np.r_[available[np.linspace(0, len(available)-1, min(32, len(available)), dtype=int)], starts])
            if semantic_endpoints:
                ends=np.unique(np.r_[ends,np.array([i for i in available if indices[i] in semantic_endpoints],dtype=int)])
            best, partial, qualified = None, None, 0
            area = signed_area(polygon)
            for i in starts:
                candidates = sorted(ends, key=lambda j: (np.linalg.norm(polygon[i] - polygon[j]), int(j)))
                visible = self._visible_row(polygon, edge, int(i), candidates, self.max_candidates - attempts)
                for j in candidates:
                    # Retain real blocks on both sides, avoiding a succession
                    # of tiny ears beside a densely sampled curved boundary.
                    distance = (int(j) - int(i)) % len(indices)
                    if min(distance, len(indices) - distance) < 3:
                        continue
                    attempts += 1
                    if attempts > self.max_candidates:
                        break
                    if not (self.visible(polygon, int(i), int(j)) if visible is None else int(j) in visible):
                        continue
                    angle = self.cut_angle(polygon, int(i), int(j))
                    if angle < math.radians(5.):
                        continue
                    first = tuple(indices[(int(i) + k) % len(indices)] for k in range(distance + 1))
                    second = tuple(indices[(int(j) + k) % len(indices)] for k in range(len(indices) - distance + 1))
                    a, b = signed_area(boundary[list(first)]), signed_area(boundary[list(second)])
                    if min(a, b) <= self.epsilon ** 2:
                        continue
                    chord = float(np.linalg.norm(polygon[i] - polygon[j]))
                    # Check the larger side first. Once either side is empty,
                    # a partial cut can only win on area and chord length.
                    # Skip its opposite kernel if it cannot improve the best
                    # partial cut. All fully scored cuts use original centres.
                    left, right = (first, second) if len(first) >= len(second) else (second, first)
                    for side in (left, right):
                        yield None
                        if side not in cache and len(side) >= 44 and _empty_kernel(boundary[list(side)]):
                            cache[side] = None
                        if side in cache and cache[side] is None:
                            break
                    else:
                        side = None
                    if side is not None:
                        remaining = b if side is first else a
                        upper = remaining / area - .01 * chord / math.sqrt(area)
                        if best is not None or (partial is not None and upper <= partial[0]):
                            continue
                    ka = kernel(first)
                    yield None
                    kb = kernel(second)
                    if ka is not None and kb is not None:
                        score = (min(ka, kb) / math.sqrt(area) + .25 * math.sin(min(math.pi * .5, angle))
                                 + .2 * min(a, b) / area - .01 * chord / math.sqrt(area))
                        option = score, (indices[int(i)], indices[int(j)]), first, second
                        if best is None or option[0] > best[0]:
                            best = option
                        qualified += 1
                        if qualified >= 8:
                            break
                    elif ka is not None or kb is not None:
                        score = (a if ka is not None else b) / area - .01 * chord / math.sqrt(area)
                        if partial is None or score > partial[0]:
                            partial = score, (indices[int(i)], indices[int(j)]), first, second
                if qualified >= 8 or attempts > self.max_candidates:
                    break
            option = best if best is not None else partial
            if option is None:
                raise VisibilityCutFamilyError('Visibility decomposition needs another compatible cut family')
            _, cut, first, second = option
            cuts.append(cut)
            pending.extend((first, second))
        return tuple(cuts)
