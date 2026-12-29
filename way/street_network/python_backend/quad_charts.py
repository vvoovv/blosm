"""Direct quad layers for visibility-star-shaped planar blocks.

This is a mesh chart building block, not a compound surface provider. A fixed
physical rim feeds positive radial cells and cached 3:1 transition topology.
Bounded local quality improvement moves only internal vertices. Heights and
compound decomposition are separate, mandatory construction stages.
"""
from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np
from .mesh import Mesh, cross
from .model import Key
from .updates import drain_steps, numerical_time_slices
from .quad_workspace import QuadEnergy, QuadGradient
from .regions import Region, RegionUnion, signed_area


class QuadChartCellBudgetError(ValueError):
    """A valid physical rim needs another bounded computational partition."""


class QuadChartLayerBudgetError(ValueError):
    """A positive chart exhausted its finite radial-layer construction."""


class VisibilityKernelError(ValueError):
    """A valid boundary needs computational subdivision before radial charting."""


def _quality(points):
    edge = np.roll(points, -1, axis=-2) - points
    jac = cross(edge, np.roll(edge, -1, axis=-2))
    lengths = np.linalg.norm(edge, axis=-1)
    return jac, lengths.max(axis=-1) / lengths.min(axis=-1)


def visibility_center(polygon, epsilon=1e-10):
    """Centroid of the strict visibility kernel, from bounded half-plane clips."""
    origin = polygon[0]
    local = polygon - origin
    lo, hi = local.min(axis=0), local.max(axis=0)
    result = [(float(lo[0]), float(lo[1])), (float(hi[0]), float(lo[1])),
              (float(hi[0]), float(hi[1])), (float(lo[0]), float(hi[1]))]
    edges = np.roll(local, -1, axis=0) - local
    regular = min(hi-lo) > epsilon
    lens = np.sqrt(np.vecdot(edges, edges)).tolist() if local.dtype == np.float64 and hasattr(np, 'vecdot') else [None]*len(edges)
    for (ax, ay), (ex, ey), edge, length in zip(local.tolist(), edges.tolist(), edges, lens):
        if len(result) < 3:
            raise VisibilityKernelError('Block has no visibility kernel; decompose it into local charts')
        if length is None:
            length = math.sqrt(float(edge @ edge)) if local.dtype == np.float64 else float(np.linalg.norm(edge))
        if length == 0.:
            raise ValueError('Block has no visibility kernel; decompose it into local charts')
        # The clipped kernel is usually tiny even for a densely sampled rim.
        # Plain double arithmetic avoids allocating/dispatching NumPy arrays
        # for each of its points. Preserve every operation and output order.
        distance = [(ex * (y - ay) - ey * (x - ax)) / length for x, y in result]
        if min(distance) >= -epsilon and len(result) >= 3 and regular:
            continue
        points = []
        for i, p in enumerate(result):
            following = (i + 1) % len(result)
            q, first, last = result[following], distance[i], distance[following]
            inside, next_inside = first >= -epsilon, last >= -epsilon
            if inside:
                points.append(p)
            if inside != next_inside:
                fraction = min(1., max(0., first / (first - last)))
                points.append((p[0] + fraction * (q[0] - p[0]),
                               p[1] + fraction * (q[1] - p[1])))
        if not points:
            raise VisibilityKernelError('Block has no visibility kernel; decompose it into local charts')
        result = []
        previous = points[-1]
        for p in points:
            dx, dy = p[0] - previous[0], p[1] - previous[1]
            if math.sqrt(dx * dx + dy * dy) > epsilon:
                result.append(p)
            previous = p
        regular = len(points) == len(result)
    result = np.asarray(result)
    if len(result) < 3 or abs(signed_area(result)) <= epsilon ** 2:
        raise VisibilityKernelError('Block has no strict visibility kernel')
    weights = cross(result, np.roll(result, -1, axis=0))
    center = np.sum((result + np.roll(result, -1, axis=0)) * weights[:, None], axis=0) / (3. * np.sum(weights))
    edge = np.roll(local, -1, axis=0) - local
    if np.min(cross(edge, center - local) / np.linalg.norm(edge, axis=1)) <= epsilon:
        raise VisibilityKernelError('Block visibility kernel has insufficient numerical clearance')
    return center + origin


class RadialTransition:
    """Place the existing eight-vertex, four-quad 3:1 template in physical XY.

    The two internal points lie on the two intermediate rays and on a line
    parallel to the coarse inner edge. This gives three positive radial quads
    and one positive trapezoid, including along concave exterior curb samples.
    """
    def __init__(self, patterns):
        self.pattern = patterns.strip(1, 3, 1)
        self.fine = patterns.boundary(self.pattern, 3)
        self.coarse = patterns.boundary(self.pattern, 1)
        inside = np.flatnonzero((self.pattern.uv[:, 0] > 0.) & (self.pattern.uv[:, 0] < 1.))
        self.inside = inside[np.argsort(self.pattern.uv[inside, 1])]
        self.quads = self.pattern.quads[:, ::-1]

    def _parameters(self, outer, inner):
        """Keep scalar dot products for the visibility and near-parallel tests."""
        edge = inner[1] - inner[0]
        length = np.linalg.norm(edge)
        if length <= 1e-10:
            return ()
        normal = np.array((edge[1], -edge[0])) / length
        lower, upper = float(normal @ inner[0]), float(np.min(outer[1:3] @ normal))
        if lower <= 0. or upper <= lower + 1e-8:
            return ()
        direction = outer[1:3] / np.linalg.norm(outer[1:3], axis=1)[:, None]
        denominator = direction @ normal
        if np.min(denominator) <= 1e-12:
            return ()
        return lower, upper, direction, denominator

    def candidates(self, outer, inner):
        """Coordinates are relative to the chart's visibility centre."""
        params = self._parameters(outer, inner)
        if not params:
            return ()
        lower, upper, direction, denominator = params
        result = []
        for fraction in (.25, .5, .75):
            points = np.empty((8, 2))
            points[self.fine], points[self.coarse] = outer, inner
            points[self.inside] = (lower + fraction * (upper - lower)) * direction / denominator[:, None]
            jac, ratio = _quality(points[self.quads])
            if np.min(jac) > 1e-10:
                result.append((float(ratio.max()), points))
        return tuple(result)

    def _parameter_batch(self, outer, inner):
        """Use the scalar path for borderline visibility and custom transitions."""
        if (len(outer) < 6 or not hasattr(np, 'vecdot') or type(self) is not RadialTransition
                or '_parameters' in vars(self) or outer.dtype != np.float64 or inner.dtype != np.float64
                or not np.max(abs(outer)) <= 1e6 or not np.max(abs(inner)) <= 1e6):
            return None
        edge = inner[:, 1] - inner[:, 0]
        length = np.sqrt(np.vecdot(edge, edge))
        if np.any(length <= 1.01e-10):
            return None
        normal = np.stack((edge[:, 1], -edge[:, 0]), axis=1)/length[:, None]
        lower = np.vecdot(normal, inner[:, 0])
        upper = np.min(outer[:, 1:3] @ normal[..., None], axis=(1, 2))
        guard = 64.*np.finfo(float).eps*max(1., np.max(abs(outer)), np.max(abs(inner)))
        if np.any((abs(lower) <= guard) | (abs(upper-(lower+1e-8)) <= guard)):
            return None
        take = np.flatnonzero((lower > 0.) & (upper > lower+1e-8))
        direction = outer[take, 1:3]
        direction = direction/np.linalg.norm(direction, axis=2)[..., None]
        denominator = (direction @ normal[take, ..., None])[..., 0]
        minimum = denominator.min(axis=1)
        if np.any(abs(minimum-1e-12) <= 1e-14):
            return None
        ok = minimum > 1e-12
        indices = take[ok]
        return indices, lower[indices], upper[indices], direction[ok], denominator[ok]

    def best_batch(self, outer, inner):
        """Evaluate up to 64 consecutive windows with the same three insets."""
        if len(outer) != len(inner) or len(outer) > 64:
            raise ValueError('Radial transition batch exceeds its window budget')
        batch = self._parameter_batch(outer, inner)
        if batch is None:
            indices, params = [], []
            for i, (a, b) in enumerate(zip(outer, inner)):
                row = self._parameters(a, b)
                if row:
                    indices.append(i)
                    params.append(row)
            if not indices:
                return
            lower, upper, direction, denominator = map(np.asarray, zip(*params))
        else:
            indices, lower, upper, direction, denominator = batch
        if not len(indices):
            return
        heights = lower[:, None] + np.array([.25, .5, .75]) * (upper-lower)[:, None]
        # Keep the window axis contiguous while scoring the three insets.
        points = np.empty((8, 2, 3, len(indices))).transpose(3, 2, 0, 1)
        points[:, :, self.fine] = outer[indices, None]
        points[:, :, self.coarse] = inner[indices, None]
        points[:, :, self.inside] = (heights[:, :, None, None] * direction[:, None]
                                     / denominator[:, None, :, None])
        faces = points.transpose(2, 3, 1, 0)[self.quads.T]
        edges = faces[[1, 2, 3, 0]] - faces
        dx, dy = edges[:, :, 0], edges[:, :, 1]
        lengths = np.sqrt(dx**2 + dy**2)
        jac = dx*dy[[1, 2, 3, 0]]-dy*dx[[1, 2, 3, 0]]
        ratios = lengths.max(axis=0)/lengths.min(axis=0)
        valid = (jac.min(axis=(0, 1)) > 1.e-10).T
        worst = ratios.max(axis=0).T
        # Preserve Python rounding and the first inset on tied scores.
        for row, (index, use, scores) in enumerate(zip(indices, valid.tolist(), worst.tolist())):
            pick = None
            for k in range(3):
                if use[k] and (pick is None or round(scores[k], 7) < round(scores[pick], 7)):
                    pick = k
            if pick is not None:
                yield index, scores[pick], points[row, pick].copy()


class FixedRimQuality:
    """Bounded local shape-energy descent; every accepted step stays positive."""
    def __init__(self, *, iterations=300, target_ratio=7.5, power=1):
        if (type(iterations) is not int or iterations < 0 or not math.isfinite(target_ratio)
                or target_ratio < 1. or type(power) is not int or power not in (1, 2)):
            raise ValueError('Invalid local quad-quality settings')
        self.iterations, self.target_ratio = iterations, target_ratio
        self.power = power

    def improve(self, mesh):
        return drain_steps(self._iterations(mesh))

    def improve_steps(self, mesh):
        return numerical_time_slices(self._iterations(mesh))

    def _iterations(self, mesh):
        from .fixed_rim_descent import fit_steps
        return fit_steps(self, mesh)

    def _reference_iterations(self, mesh):
        xy, faces = mesh.xyz[:, :2].copy(), mesh.quads
        edge_ids = np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1)
        unique, counts = np.unique(edge_ids, axis=0, return_counts=True)
        fixed = np.zeros(len(xy), bool)
        fixed[unique[counts == 1].ravel()] = True
        src, dst = np.r_[unique[:, 0], unique[:, 1]], np.r_[unique[:, 1], unique[:, 0]]
        degree = np.bincount(dst, minlength=len(xy))

        # A rejected proposal must not overwrite the accepted state's buffers.
        # Workspaces are bounded by this chart and released after this call.
        current, trial = QuadEnergy(faces, self.power), QuadEnergy(faces, self.power)
        scatter = QuadGradient(faces, len(xy))
        value = current.evaluate(xy)
        if not np.isfinite(value):
            raise ValueError('Quality improvement requires a positive initial mesh')
        accepted_steps = 0
        for iteration in range(self.iterations):
            edge, jac = current.edge, current.jac
            lengths = np.linalg.norm(edge, axis=-1)
            sine = jac / (lengths * np.roll(lengths, -1, axis=1))
            if np.max(lengths.max(axis=1) / lengths.min(axis=1)) <= self.target_ratio and sine.min() >= .1:
                break
            yield
            gradient = scatter.evaluate(current)
            length2 = np.sum((xy[src] - xy[dst]) ** 2, axis=1)
            mean2 = np.bincount(dst, weights=length2, minlength=len(xy)) / degree
            move = -gradient * mean2[:, None] / degree[:, None]
            move[fixed] = 0.
            norm = np.linalg.norm(move, axis=1)
            cap = .2 * np.sqrt(mean2)
            move *= np.minimum(1., np.divide(cap, norm, out=np.ones_like(norm), where=norm > 0.))[:, None]
            for power in range(16):
                if power:
                    yield
                proposal = xy + (2. ** -power) * move
                proposed = trial.evaluate(proposal)
                if proposed < value * (1. - 1e-12):
                    xy, value = proposal, proposed
                    current, trial = trial, current
                    accepted_steps += 1
                    break
            else:
                break
        result = Mesh(np.column_stack((xy, mesh.xyz[:, 2])), faces, mesh.material, dict(mesh.seams))
        return result, dict(steps=accepted_steps, energy=value,
            boundary_error=float(np.max(np.linalg.norm(xy[fixed] - mesh.xyz[fixed, :2], axis=1))))


@dataclass
class ChartResult:
    mesh: Mesh
    metadata: dict


class QuadChartQualityError(ValueError):
    """A positive, bounded chart that failed its final shape-quality guard."""
    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


class QuadChartCoreError(ValueError):
    """The radial construction cannot close its final positive quad core."""


class RadialProbe:
    """Single-use fits for one partition probe and its immediate retry."""
    byte_limit = 4 * 1024 * 1024
    entry_limit = 64

    def __init__(self, patterns):
        self.patterns = patterns
        self.entries = {}
        self.used = 0

    def build_steps(self, chart, boundary, *, require_quality):
        if (type(chart) is not LayeredQuadChart or chart.patterns is not self.patterns
                or type(chart.quality) is not FixedRimQuality or chart.median_inset is not None
                or boundary.nbytes > self.byte_limit):
            return (yield from chart.build_steps(boundary, require_quality=require_quality))
        solver = chart.quality
        key = (chart.spacing, chart.max_cells, chart.max_layers, chart.maximum_ratio,
               solver.iterations, solver.target_ratio, solver.power,
               boundary.dtype.str, boundary.shape, boundary.strides, boundary.tobytes())
        if require_quality:
            saved = self.entries.pop(key, None)
            if saved is None:
                return (yield from chart.build_steps(boundary, require_quality=True))
            yield
            meta = saved.metadata
            return (yield from numerical_time_slices(chart._finish_steps(
                saved.mesh, meta['layers'], meta['coarsened'], meta['initial'],
                meta['improvement'], require_quality=True)))

        result = yield from chart.build_steps(boundary, require_quality=False)
        mesh = result.mesh
        # Fixed-size scalar reports, Python containers and array headers.
        size = (8192 + boundary.nbytes + mesh.xyz.nbytes + mesh.quads.nbytes
                + sum(a.nbytes for a in mesh.seams.values()))
        if (self.used + size <= self.byte_limit and len(self.entries) < self.entry_limit
                and key not in self.entries):
            # Hole assembly changes the returned material. Own all saved buffers.
            self.entries[key] = deepcopy(result)
            self.used += size
        return result


class LayeredQuadChart:
    disk_trial = None
    fit_probe = None
    local_rows = False

    def __init__(self, patterns, *, spacing=.7, max_cells=50000, max_layers=256,
                 quality_iterations=300, maximum_ratio=8., median_inset=None):
        if (not math.isfinite(spacing) or spacing <= 0. or type(max_cells) is not int or max_cells < 4
                or type(max_layers) is not int or max_layers < 1 or type(quality_iterations) is not int
                or quality_iterations < 0 or not math.isfinite(maximum_ratio) or maximum_ratio < 1.):
            raise ValueError('Invalid direct-quad chart settings')
        self.patterns, self.spacing = patterns, spacing
        self.max_cells, self.max_layers = max_cells, max_layers
        self.quality = FixedRimQuality(iterations=quality_iterations, target_ratio=min(7.5, maximum_ratio))
        self.maximum_ratio = maximum_ratio
        self.median_inset = median_inset

    def build(self, boundary, *, require_quality=True):
        return drain_steps(self.build_steps(boundary, require_quality=require_quality))

    def build_steps(self, boundary, *, require_quality=True):
        return numerical_time_slices(self._layers(boundary, require_quality=require_quality))

    def _layers(self, boundary, *, require_quality):
        boundary = np.asarray(boundary, dtype=float)
        RegionUnion().build((Region(Key('chart', 0), boundary),))
        if len(boundary) % 2 or len(boundary) < 4:
            raise ValueError('Direct quad chart needs an even physical rim; refine an owned curb edge')
        if len(boundary) // 2 - 1 > self.max_cells:
            raise ValueError('Direct quad chart rim exceeds its cell budget')
        center = visibility_center(boundary)
        relative = boundary - center
        if getattr(self, 'compact_mode', None):
            from .ring_disk import build_steps
            return (yield from build_steps(self, boundary))
        if self.disk_trial is not None:
            from .ring_disk import difficult, build_steps
            self.disk_trial.disk_attempted = True
            if difficult(relative, self.spacing):
                try:
                    candidate = yield from build_steps(self, boundary)
                except ValueError:
                    yield  # Continue with the already validated original rim.
                else:
                    self.disk_trial.disk_used = True
                    return candidate
        points, faces = list(relative.copy()), []
        reference = None
        if self.local_rows:
            from .local_prefix import needs_local_rows, inset
            if needs_local_rows(relative, self.spacing):
                reference = relative
        front = list(range(len(points)))
        transition = RadialTransition(self.patterns)
        coarsened, layers = 0, 0
        for _ in range(self.max_layers):
            yield
            n = len(front)
            a = np.asarray([points[i] for i in front])
            radii = np.sqrt(a[:, 0]*a[:, 0]+a[:, 1]*a[:, 1])
            direction = a / radii[:, None]
            following = np.arange(1, n+1)
            following[-1] = 0
            neighbor = direction[following]
            gap = np.arctan2(cross(direction, neighbor), direction[:, 0]*neighbor[:, 0]+direction[:, 1]*neighbor[:, 1])
            if np.min(gap) <= 1e-10:
                raise ValueError('Block rays cross or touch the physical boundary more than once')
            delta = a[following]-a
            edge_lengths = np.sqrt(delta[:, 0]**2+delta[:, 1]**2)
            local = np.minimum(edge_lengths, edge_lengths[np.arange(n)-1])
            if self.median_inset is not None:
                typical = min(self.spacing, float(np.median(local)))
                fraction = min(.30, self.median_inset * typical / radii.max())
            else:
                fraction = max(1e-4, min(.30, self.spacing / radii.max(),
                                          float(np.min(3. * local / radii))))
            b = (1. - fraction) * a
            final = n <= 6 and radii.max() <= self.spacing
            if final:
                b = .45 * radii.min() * direction
            elif reference is not None:
                b = inset(a, reference, radii, local, self.spacing, layers)
            candidates = []
            if n > 6:
                for start in range(0, n, 64):
                    if start:
                        yield
                    windows = (np.arange(start, min(start+64, n))[:, None] + np.arange(4)) % n
                    spans = windows[:, :3]
                    keep = ((gap[spans].sum(1) < math.pi - .01)
                            & (edge_lengths[spans].max(1) < 1.05 * self.spacing))
                    windows = windows[keep]
                    inner = b[windows[:, (0, 3)]]
                    if not len(inner):
                        continue
                    if hasattr(np, 'vecdot') and inner.dtype == np.float64:
                        delta = inner[:, 1] - inner[:, 0]
                        lengths = np.sqrt(np.vecdot(delta, delta))
                        for at in np.flatnonzero(abs(lengths - 2.*self.spacing) <= 1e-12*self.spacing):
                            lengths[at] = np.linalg.norm(delta[at])
                    else:
                        lengths = np.fromiter((np.linalg.norm(q-p) for p, q in inner), float, count=len(inner))
                    keep = lengths <= 2. * self.spacing
                    windows, lengths = windows[keep], lengths[keep]
                    for row, ratio, nodes in transition.best_batch(a[windows], inner[keep]):
                        i, length = int(windows[row, 0]), float(lengths[row])
                        score = (length / self.spacing - 1.) ** 2 + .2 * ratio
                        candidates.append((score, i, nodes))
            selected, occupied = {}, bytearray(n)
            for score, i, nodes in sorted(candidates, key=lambda candidate: (round(candidate[0], 7), candidate[1])):
                if n - 2 * (len(selected) + 1) < 6:
                    break
                j, k = (i+1) % n, (i+2) % n
                if not (occupied[i] or occupied[j] or occupied[k]):
                    selected[i] = nodes
                    occupied[i] = occupied[j] = occupied[k] = 1
            start = min(selected) if selected else 0
            groups, consumed, index = [], 0, start
            while consumed < n:
                count = 3 if index in selected else 1
                groups.append((index, count))
                consumed += count
                index = (index + count) % n
            if consumed != n:
                raise ValueError('Cyclic transition selection does not partition the front')
            if len(faces) + sum(4 if count == 3 else 1 for i, count in groups) + 2 > self.max_cells:
                raise QuadChartCellBudgetError('Direct quad chart exceeds its cell budget')
            new_ids = {}
            for i in sorted(i for i, count in groups):
                new_ids[i] = len(points)
                points.append(b[i])
            for i, count in groups:
                end = (i + count) % n
                if count == 1:
                    faces.append((front[i], front[end], new_ids[end], new_ids[i]))
                else:
                    nodes = selected[i]
                    ids = np.empty(8, dtype=np.int32)
                    ids[transition.fine] = [front[(i + k) % n] for k in range(4)]
                    ids[transition.coarse] = (new_ids[i], new_ids[end])
                    ids[transition.inside] = (len(points), len(points) + 1)
                    points.extend(nodes[transition.inside])
                    faces.extend(ids[transition.quads])
                    coarsened += 1
            front = [new_ids[i] for i, count in groups]
            if reference is not None:
                reference = reference[[i for i, count in groups]]
            layers += 1
            if len(faces) > self.max_cells:
                raise ValueError('Direct quad chart exceeds its cell budget')
            if final:
                break
        else:
            raise QuadChartLayerBudgetError('Direct quad chart exceeds its layer budget')
        if len(front) == 4:
            faces.append(tuple(front))
        elif len(front) == 6:
            variants = []
            ring = np.asarray(front)
            pairs = ring[(np.arange(6)[:, None, None]+np.array([[0, 1, 2, 3], [0, 3, 4, 5]]))%6]
            jac, ratio = _quality(np.asarray(points)[pairs])
            for i in np.flatnonzero(jac.min(axis=(1, 2)) > 1.e-10):
                variants.append((float(ratio[i].max()), int(i), pairs[i]))
            if not variants:
                raise QuadChartCoreError('No positive six-vertex direct quad core')
            faces.extend(min(variants, key=lambda variant: (round(variant[0], 7), variant[1]))[2])
        else:
            raise ValueError('Direct quad core has unsupported parity')
        mesh = Mesh(np.column_stack((np.asarray(points) + center, np.zeros(len(points)))), np.asarray(faces))
        # The local numerical frame must not introduce even a rounding change
        # at a shared source rim. These coordinates remain authoritative.
        mesh.xyz[:len(boundary), :2] = boundary
        mesh.seams = {0: np.arange(len(boundary))}
        initial = mesh.validate()
        if self.fit_probe is not None and self.fit_probe.costly(mesh):
            yield self.fit_probe
        mesh, improvement = yield from self.quality.improve_steps(mesh)
        return (yield from self._finish_steps(mesh, layers, coarsened, initial, improvement,
                                              require_quality=require_quality))

    def _finish_steps(self, mesh, layers, coarsened, initial, improvement, *, require_quality):
        quality = mesh.validate()
        rotations = None
        if require_quality and self.maximum_ratio < quality['maximum_edge_ratio'] <= 2. * self.maximum_ratio:
            from .quad_rotations import QuadEdgeRotations
            mesh, rotations = yield from QuadEdgeRotations(maximum_ratio=self.maximum_ratio,
                max_cells=self.max_cells).improve_steps(mesh,
                    FixedRimQuality(iterations=min(100, self.quality.iterations)))
            quality = mesh.validate()
        x = mesh.xyz[:, 0][mesh.quads.T]
        y = mesh.xyz[:, 1][mesh.quads.T]
        following = [1, 2, 3, 0]
        ux = x[following]-x
        uy = y[following]-y
        lengths = np.sqrt(ux*ux+uy*uy)
        quality['minimum_corner_sine'] = float(np.min((ux*uy[following]-uy*ux[following])/(lengths*lengths[following])))
        result = ChartResult(mesh, dict(layers=layers, coarsened=coarsened, initial=initial,
            quality=quality, improvement=improvement, edge_rotations=rotations,
            construction='direct radial layers with cached 3:1 quad blocks'))
        if require_quality and quality['maximum_edge_ratio'] > self.maximum_ratio:
            raise QuadChartQualityError(
                f'Direct quad chart needs better grading: edge ratio {quality["maximum_edge_ratio"]:.3f}', result)
        return result
