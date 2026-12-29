"""Bounded NumPy projections of fixed-chart heights onto slope constraints.

XY geometry, quad connectivity and all boundary heights stay fixed. The four
corner gradients bound the whole bilinear quad. Dykstra corrections combine
small local Euclidean projections with the common-datum/crown height box.
"""
import math
import numpy as np
from .mesh import Mesh, cross
from .updates import drain_steps


def corner_matrices(mesh):
    xy = mesh.xyz[mesh.quads, :2]
    xy = xy - xy[:, :1]
    matrices = []
    for u, v in ((0., 0.), (1., 0.), (1., 1.), (0., 1.)):
        du = np.array((v - 1., 1. - v, v, -v))
        dv = np.array((u - 1., -u, u, 1. - u))
        a, b = np.einsum('fij,i->fj', xy, du), np.einsum('fij,i->fj', xy, dv)
        determinant = cross(a, b)
        if np.min(determinant) <= 1e-12:
            raise ValueError('Slope projection needs positive quad Jacobians')
        gx = (b[:, 1, None] * du - a[:, 1, None] * dv) / determinant[:, None]
        gy = (-b[:, 0, None] * du + a[:, 0, None] * dv) / determinant[:, None]
        matrices.append(np.stack((gx, gy), axis=1))
    return np.stack(matrices, axis=1)


def face_colors(faces, fixed, maximum):
    used = [0] * len(fixed)
    groups = []
    for index, face in enumerate(faces):
        free = [int(v) for v in face if not fixed[v]]
        mask = 0
        for vertex in free:
            mask |= used[vertex]
        bit = (mask + 1) & ~mask
        color = bit.bit_length() - 1
        if color >= maximum:
            raise ValueError('Slope projection exceeds its face-color budget')
        while len(groups) <= color:
            groups.append([])
        groups[color].append(index)
        for vertex in free:
            used[vertex] |= bit
    return tuple(np.asarray(group, dtype=np.int32) for group in groups)


class ProjectionIterationBudgetError(ValueError):
    """A bounded solve stopped; its last candidate is not accepted implicitly."""
    def __init__(self,message,candidate,report):
        super().__init__(message)
        self.candidate,self.report=candidate,report


class SlopeProjection:
    def __init__(self, *, max_iterations=1000, max_cells=50000,
                 memory_bytes=96 * 1024 * 1024, max_colors=64,
                 height_tolerance=1e-10, slope_tolerance=1e-9):
        if (type(max_iterations) is not int or max_iterations < 0
                or type(max_cells) is not int or max_cells < 1
                or type(memory_bytes) is not int or memory_bytes < 4096
                or type(max_colors) is not int or max_colors < 1
                or not all(math.isfinite(v) and v > 0. for v in (height_tolerance, slope_tolerance))):
            raise ValueError('Invalid slope-projection budgets')
        self.max_iterations, self.max_cells = max_iterations, max_cells
        self.memory_bytes, self.max_colors = memory_bytes, max_colors
        self.height_tolerance, self.slope_tolerance = height_tolerance, slope_tolerance

    @staticmethod
    def project(x, coefficient, free_coefficient, eigenvalues, eigenvectors, limit):
        """Project independent four-height rows onto one gradient-norm ball."""
        gradient = np.einsum('nij,nj->ni', coefficient, x)
        selected = np.flatnonzero(np.linalg.norm(gradient, axis=1) > limit + max(1e-14, limit * 1e-12))
        result = x.copy()
        if not len(selected):
            return result
        a = free_coefficient[selected]
        values, vectors = eigenvalues[selected], eigenvectors[selected]
        g = np.einsum('nji,nj->ni', vectors, gradient[selected])
        largest = values[:, 1]
        rank_zero = largest <= 1e-20
        if np.any(rank_zero):
            raise ValueError('Fixed boundary heights make the quad slope limit infeasible')
        rank_one = values[:, 0] <= largest * 1e-12
        delta = np.zeros_like(g)
        if np.any(rank_one):
            rows = np.flatnonzero(rank_one)
            normal2 = g[rows, 0] ** 2
            if np.any(normal2 > limit ** 2 + 1e-12):
                raise ValueError('Fixed boundary gradient makes the slope limit infeasible')
            radius = np.sqrt(np.maximum(0., limit ** 2 - normal2))
            change = np.clip(g[rows, 1], -radius, radius) - g[rows, 1]
            delta[rows, 1] = change / largest[rows]
        if np.any(~rank_one):
            rows = np.flatnonzero(~rank_one)
            w, h = values[rows], g[rows]
            norm = np.linalg.norm(h, axis=1)
            lower = np.zeros(len(rows))
            upper = (norm / limit - 1.) / w[:, 0]
            mu = (norm / limit - 1.) / w[:, 1]
            for _ in range(40):
                denominator = 1. + mu[:, None] * w
                component = h / denominator
                residual = np.sum(component ** 2, axis=1) - limit ** 2
                done = abs(residual) <= max(1e-16, limit ** 2 * 1e-12)
                if np.all(done):
                    break
                lower = np.where((~done) & (residual > 0.), mu, lower)
                upper = np.where((~done) & (residual <= 0.), mu, upper)
                derivative = -2. * np.sum(w * h ** 2 / denominator ** 3, axis=1)
                trial = mu - residual / derivative
                inside = (trial > lower) & (trial < upper) & np.isfinite(trial)
                mu = np.where(done, mu, np.where(inside, trial, .5 * (lower + upper)))
            else:
                raise ValueError('Local slope projection exceeded its scalar-root budget')
            delta[rows] = -mu[:, None] * h / (1. + mu[:, None] * w)
        world = np.einsum('nij,nj->ni', vectors, delta)
        result[selected] += np.einsum('nij,ni->nj', a, world)
        return result

    def solve(self, mesh, fixed, *, datum, ceiling, maximum_slope, minimum_heights=None,
              feasibility_slope=None, height_slabs=None):
        return drain_steps(self.solve_steps(mesh, fixed, datum=datum, ceiling=ceiling,
            maximum_slope=maximum_slope, minimum_heights=minimum_heights,
            feasibility_slope=feasibility_slope, height_slabs=height_slabs))

    def solve_steps(self, mesh, fixed, *, datum, ceiling, maximum_slope, minimum_heights=None,
                    feasibility_slope=None, height_slabs=None, publication_check=None):
        """Project to a slope ball, optionally stopping at a certified feasible mesh.

        By default the displacement must converge as well as the constraints.
        A caller needing feasibility rather than the nearest height vector may
        supply a larger acceptance slope and project towards a stricter inner
        target. Fixed vertices and the height box still hold at every return;
        the caller must independently certify its physical surface constraints.
        """
        mesh.validate()
        fixed = np.asarray(fixed)
        if fixed.dtype != np.bool_ or fixed.shape != (len(mesh.xyz),):
            raise ValueError('Slope projection needs a Boolean fixed-vertex mask')
        if (not all(map(math.isfinite, (datum, ceiling, maximum_slope)))
                or ceiling < datum or maximum_slope <= 0.):
            raise ValueError('Invalid slope-projection envelope')
        if feasibility_slope is not None and (not math.isfinite(feasibility_slope)
                or feasibility_slope < maximum_slope):
            raise ValueError('Feasibility slope must be finite and at least the projection target')
        lower = datum
        if minimum_heights is not None:
            lower = np.asarray(minimum_heights, dtype=float)
            if (lower.shape != (len(mesh.xyz),) or not np.all(np.isfinite(lower))
                    or np.any(lower < datum) or np.any(lower > ceiling)):
                raise ValueError('Invalid per-vertex minimum heights')
            if np.any(mesh.xyz[fixed, 2] < lower[fixed] - 1e-10):
                raise ValueError('Fixed boundary heights violate minimum heights')
            lower = lower.copy()
            lower[fixed] = mesh.xyz[fixed, 2]
        slab_state=None
        if height_slabs is not None:
            from .height_slabs import HeightSlabs
            if not isinstance(height_slabs,HeightSlabs):
                raise ValueError('Directional height constraints require HeightSlabs')
        estimated = len(mesh.quads) * 2048 + len(mesh.xyz) * 96
        if height_slabs is not None:estimated+=height_slabs.estimated_bytes
        if len(mesh.quads) > self.max_cells or estimated > self.memory_bytes:
            raise ValueError('Slope projection exceeds its mesh/memory budget')
        if height_slabs is not None:slab_state=height_slabs.prepare(mesh,fixed,self.max_colors)
        initial = mesh.xyz[:, 2]
        if np.any(initial[fixed] < datum - 1e-10) or np.any(initial[fixed] > ceiling + 1e-10):
            raise ValueError('Fixed boundary heights exceed the crown envelope')
        coefficient = corner_matrices(mesh)
        faces = mesh.quads
        def gradients(z):
            return np.linalg.norm(np.einsum('fcij,fj->fci', coefficient, z[faces]), axis=-1)
        initial_slopes = gradients(initial)
        before = float(initial_slopes.max())
        if (before <= maximum_slope and np.all((initial >= lower) & (initial <= ceiling))
                and (height_slabs is None or height_slabs.violation(initial) <= self.slope_tolerance)):
            return mesh, dict(iterations=0, maximum=before, maximum_height_change=0., colors=0,
                              estimated_bytes=estimated, construction='fixed-chart height projection')
        groups = face_colors(faces, fixed, self.max_colors)

        def accepted(heights, iterations, maximum):
            xyz = mesh.xyz.copy()
            xyz[:, 2] = heights
            return Mesh(xyz, faces, mesh.material, dict(mesh.seams)), dict(iterations=iterations,
                initial_maximum=before, maximum=maximum,
                maximum_height_change=float(np.max(abs(heights - initial))),
                squared_displacement=float(np.sum((heights - initial) ** 2)),
                colors=len(groups), estimated_bytes=estimated,
                **({} if height_slabs is None else dict(directional_height_rows=len(height_slabs.vertices),
                    directional_violation=height_slabs.violation(heights))),
                **({} if feasibility_slope is None else dict(convergence='feasible_surface')),
                construction='fixed-chart height projection')

        def converged(maximum, movement, heights):
            slopes_ok = (maximum <= maximum_slope + self.slope_tolerance and movement <= self.height_tolerance
                         if feasibility_slope is None else maximum <= feasibility_slope)
            return slopes_ok and (height_slabs is None or height_slabs.violation(heights) <= self.slope_tolerance)

        def exhausted(heights, maximum, movement):
            xyz=mesh.xyz.copy();xyz[:,2]=heights
            raise ProjectionIterationBudgetError(
                f'Height projection did not converge within its iteration budget: slope {maximum:.6f}, step {movement:.3g}',
                mesh.with_positions(xyz),dict(iterations=self.max_iterations,initial_maximum=before,
                    maximum=maximum,maximum_height_change=float(np.max(abs(heights-initial))),
                    squared_displacement=float(np.sum((heights-initial)**2)),
                    colors=len(groups),estimated_bytes=estimated,
                    **(dict(publication_check_declined=64) if checked else {}),
                    construction='last candidate of bounded fixed-chart height projection'))

        checked = False
        # The trial keeps its own pending corrections. If it declines, the
        # original arrays and the prepared slab state are ready for a cold solve.
        from .sparse_projection import scratch_bytes, trial_steps
        slab_count = 0 if height_slabs is None else len(height_slabs.vertices)
        if (self.max_iterations and slab_count <= 1536 and
                estimated + scratch_bytes(len(faces), len(initial), slab_count) <= self.memory_bytes):
            trial = yield from trial_steps(self, faces, coefficient, groups, initial,
                initial_slopes, fixed, lower, ceiling, maximum_slope, feasibility_slope, slab_state)
            if trial is not None:
                heights, iterations, movement = trial
                maximum = float(gradients(heights).max())
                if (math.isfinite(maximum) and np.array_equal(heights[fixed], initial[fixed])
                        and np.all(heights >= lower - 1e-10) and np.all(heights <= ceiling + 1e-10)):
                    if converged(maximum, movement, heights):
                        return accepted(heights, iterations, maximum)
                    if iterations == self.max_iterations:
                        exhausted(heights, maximum, movement)
                del heights
            del trial
        del initial_slopes
        free = ~fixed[faces]
        movable = coefficient * free[:, None, None, :]
        gram = np.einsum('fcij,fckj->fcik', movable, movable)
        values, vectors = np.linalg.eigh(gram)
        values = np.maximum(values, 0.)
        corrections = np.zeros((len(faces), 4, 4))
        box_correction = np.zeros(len(initial))
        heights = initial.copy()
        aim = maximum_slope
        maximum, movement = before, float('inf')
        # Gather invariant color/corner coefficients once, with the same
        # contiguous layout as advanced indexing in the original loop. Keep
        # the old low-memory path when the extra workspace would exceed the
        # configured budget; no accepted input loses its previous fallback.
        cache_bytes = (coefficient.nbytes + movable.nbytes + values.nbytes +
                       vectors.nbytes + faces.nbytes + free.nbytes + len(faces) * 32)
        prepared_groups = None
        if estimated + cache_bytes <= self.memory_bytes:
            prepared_groups = []
            for group in groups:
                ids, available = faces[group], free[group]
                constant = initial[ids][~available]
                corners = tuple((coefficient[group, corner], movable[group, corner],
                    values[group, corner], vectors[group, corner]) for corner in range(4))
                prepared_groups.append((ids, available, constant, corners))
        # A dense publication solve may already meet the actual buffer contract
        # before converging to the more conservative internal target. Reserve
        # space for independent mesh, gradient and drainage checks while the
        # solver's correction history is live. Keep nearest-point callers exact.
        check = (publication_check is not None and self.max_iterations > 64
                 and estimated + (cache_bytes if prepared_groups is not None else 0)
                 + 1024 * len(faces) + 256 * len(initial) <= self.memory_bytes)
        for iteration in range(self.max_iterations):
            yield
            previous = heights.copy()
            for gi, group in enumerate(groups):
                if prepared_groups is None:
                    ids, available = faces[group], free[group]
                    constant = initial[ids][~available]
                else:
                    ids, available, constant, corners = prepared_groups[gi]
                for corner in range(4):
                    x = heights[ids] + corrections[group, corner]
                    data = ((coefficient[group, corner], movable[group, corner],
                             values[group, corner], vectors[group, corner]) if prepared_groups is None
                            else corners[corner])
                    projected = self.project(x, *data, aim)
                    projected[~available] = constant
                    corrections[group, corner] = (x - projected) * available
                    heights[ids] = projected
            if slab_state is not None:slab_state.sweep(heights)
            x = heights + box_correction
            heights = np.clip(x, lower, ceiling)
            heights[fixed] = initial[fixed]
            box_correction = x - heights
            box_correction[fixed] = 0.
            maximum = float(gradients(heights).max())
            movement = float(np.max(abs(heights - previous)))
            if converged(maximum, movement, heights):
                result, report = accepted(heights, iteration + 1, maximum)
                if checked:
                    report['publication_check_declined'] = 64
                return result, report
            if check and iteration == 63:
                checked = True
                candidate, report = accepted(heights, iteration + 1, maximum)
                if (yield from publication_check(candidate)):
                    report.update(convergence='independently_qualified_published_candidate',
                                  conservative_target_converged=False, publication_check=64)
                    return candidate, report
                del candidate, report
        exhausted(heights, maximum, movement)
