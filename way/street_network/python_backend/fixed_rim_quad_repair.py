"""Grade positive planar quads while preserving the ordered boundary."""
import numpy as np

from .four_side_charts import quality
from .local_quad_grading import _collars, _fixed_rim
from .mesh import Mesh, cross, publication_coordinates
from .quality_correction import correct_publication_rounding
from .quad_charts import LayeredQuadChart
from .updates import numerical_time_slices


_EDGE_PAIRS = np.triu_indices(4, 1)


def _conflicting_nodes(mesh):
    faces = mesh.quads
    sides = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges, inverse, counts = np.unique(
        np.sort(sides, axis=1), axis=0, return_inverse=True, return_counts=True)
    face_edges = inverse.reshape(-1, 4)
    boundary = counts == 1
    lengths = np.linalg.norm(mesh.xyz[edges[:, 1], :2] - mesh.xyz[edges[:, 0], :2], axis=1)
    bounds = np.where(boundary, lengths, 0.)
    # Each edge in a face must be at least one eighth of each other edge.
    # Propagate lower bounds as far as they can imply a fixed-edge conflict.
    for _ in range(32):
        propagated = bounds[face_edges].max(axis=1) / 8.
        if propagated.max() <= lengths[boundary].min():
            break
        updated = bounds.copy()
        np.maximum.at(updated, face_edges.ravel(), np.repeat(propagated, 4))
        if np.array_equal(updated, bounds):
            break
        bounds = updated
    return np.unique(edges[boundary & (bounds > lengths * (1. + 1e-10))])


def _shape(xy, faces, linearize=False, *, ratio=7.7, angle=.08):
    points = xy[faces]
    edges = np.roll(points, -1, axis=1) - points
    following = np.roll(edges, -1, axis=1)
    turns = cross(edges, following)
    if turns.min() <= 1e-10:
        return np.inf, None
    squared = np.sum(edges * edges, axis=-1)
    sine = turns / np.sqrt(squared * np.roll(squared, -1, axis=1))
    angle_loss = np.minimum(0., np.log(sine / angle))
    logs = .5 * np.log(squared)
    first, last = _EDGE_PAIRS
    differences = logs[:, first] - logs[:, last]
    limit = np.log(ratio)
    ratio_loss = differences - np.clip(differences, -limit, limit)
    value = float(np.sum(ratio_loss ** 2) + np.sum(angle_loss ** 2))
    if not linearize:
        return value, None

    # The terms just inside each limit remain in the linear system to
    # discourage moving a nearly failing face outside its target.
    face, pair = np.nonzero(abs(differences) > limit - .025)
    ratio_gradient = np.zeros((len(face), 4, 2))
    rows = np.arange(len(face))
    a, b = first[pair], last[pair]
    edge_gradient = edges / squared[..., None]
    ratio_gradient[rows, a] -= edge_gradient[face, a]
    ratio_gradient[rows, (a + 1) % 4] += edge_gradient[face, a]
    ratio_gradient[rows, b] += edge_gradient[face, b]
    ratio_gradient[rows, (b + 1) % 4] -= edge_gradient[face, b]

    corner_face, corner = np.nonzero(sine < 1.25 * angle)
    rows = np.arange(len(corner_face))
    next_corner = (corner + 1) % 4
    angular = np.stack((-edge_gradient[..., 1], edge_gradient[..., 0]), axis=-1)
    before, after = angular[corner_face, corner], angular[corner_face, next_corner]
    angle_gradient = np.zeros((len(corner_face), 4, 2))
    angle_gradient[rows, corner] = before
    angle_gradient[rows, next_corner] = -before - after
    angle_gradient[rows, (corner + 2) % 4] = after
    # d log(sin(theta)) = cot(theta) d theta.
    a = edges[corner_face, corner]
    b = following[corner_face, corner]
    cotangent = np.sum(a * b, axis=1) / turns[corner_face, corner]
    angle_gradient *= cotangent[:, None, None]
    return value, (np.r_[face, corner_face], np.concatenate((ratio_gradient, angle_gradient)),
                   np.r_[ratio_loss[face, pair], angle_loss[corner_face, corner]], squared)


def _motion(faces, fixed, count, system, damping, *, iterations=100):
    rows, gradients, residuals, squared = system
    active_faces = faces[rows]
    movable = np.setdiff1d(active_faces, fixed)
    if not len(movable):
        return movable, np.empty((0, 2))
    # All fixed nodes share a dummy variable with a zero Jacobian.
    index = np.full(count, len(movable))
    index[movable] = np.arange(len(movable))
    variables = (2 * index[active_faces, None] + np.arange(2)).reshape(-1, 8)
    size = 2 * (len(movable) + 1)
    jacobian = np.where(variables < size - 2, gradients.reshape(-1, 8), 0.)
    slots = variables.ravel()

    def adjoint(values):
        return np.bincount(slots, weights=(jacobian * values[:, None]).ravel(), minlength=size)

    smallest = np.full(count, np.inf)
    np.minimum.at(smallest, faces, np.minimum(squared, np.roll(squared, 1, axis=1)))
    penalty = damping * np.repeat(np.r_[1. / smallest[movable], 1.], 2)
    diagonal = np.bincount(slots, weights=(jacobian ** 2).ravel(), minlength=size) + penalty
    residual = -adjoint(residuals)
    direction = residual / diagonal
    product = float(direction @ residual)
    threshold = max(1e-18, product * 1e-8)
    solution = np.zeros(size)
    for _ in range(iterations):
        if product < threshold:
            break
        yield
        projected = np.sum(jacobian * direction[variables], axis=1)
        normal = adjoint(projected) + penalty * direction
        step = product / float(direction @ normal)
        solution += step * direction
        residual -= step * normal
        scaled = residual / diagonal
        updated = float(scaled @ residual)
        direction = scaled + (updated / product) * direction
        product = updated
    return movable, solution[:-2].reshape(-1, 2)


def recover_steps(mesh, max_cells):
    return (yield from numerical_time_slices(_recover_steps(mesh, max_cells)))


def grass_disk_steps(patterns, rim, spacing, max_cells):
    lengths = np.linalg.norm(np.roll(rim, -1, axis=0) - rim, axis=1)
    # A two-cell run can accommodate at most 8 ** 2 change in edge length.
    # With a tiny rim edge, size the seed layers from typical rim spacing.
    extreme = np.median(lengths) > 8. ** 2 * lengths.min()
    factors = (1.5, 1.35, 1.65) if extreme else (None, 1.5)
    failures = []
    for factor in factors:
        chart = LayeredQuadChart(patterns, spacing=spacing, max_cells=max_cells,
                                 quality_iterations=20, median_inset=factor)
        try:
            disk = yield from chart.build_steps(rim, require_quality=False)
            disk.mesh.material = 'grass'
            disk.mesh, repair = yield from recover_steps(disk.mesh, max_cells)
        except ValueError as failure:
            failures.append(str(failure))
            continue
        if not np.array_equal(disk.mesh.xyz[disk.mesh.seams[0], :2], rim):
            raise ValueError('Repaired grass disk changed its ordered pavement seam')
        disk.metadata.update(quality=repair['physical_quality'], stored_quality=repair['stored_quality'],
                             fixed_rim_quad_repair=repair, median_inset=factor)
        return disk
    raise ValueError('No qualified fixed-rim grass disk: ' + '; '.join(failures))


def _descent_steps(xy, faces, fixed, value, system, damping):
    """One bounded step shared by the full and local fixed-rim fits."""
    movable, motion = yield from _motion(faces, fixed, len(xy), system, damping)
    if not len(movable):
        return xy, None
    for attempt in range(20):
        yield
        candidate = xy.copy()
        candidate[movable] += 2. ** -attempt * motion
        trial, _ = _shape(candidate, faces)
        if trial < value:
            damping = np.clip(damping * (.7 if attempt == 0 else 1.4 if attempt > 2 else 1.), .0001, 10.)
            return candidate, damping
    damping *= 4.
    return xy, damping if damping <= 100. else None


def fit_patch_steps(xy, faces, fixed):
    """Optimize only a compact set of incident faces. The caller checks the full chart."""
    damping = .02
    for iteration in range(32):
        yield
        value, system = _shape(xy, faces, linearize=True)
        if system is None:
            raise ValueError('Local patch needs a positive initial mesh')
        if value < .002:
            # A single ratio just above 8 costs only log(8/7.7)**2,
            # below the aggregate stopping threshold. Reuse squared lengths.
            squared = system[3]
            if np.all(squared.max(axis=1) <= 64. * squared.min(axis=1)):
                return xy, iteration
        xy, damping = yield from _descent_steps(xy, faces, fixed, value, system, damping)
        if damping is None:
            return xy, iteration + 1
    return xy, 32


def _recover_steps(mesh, max_cells):
    grass_disk = mesh.material == 'grass' and set(mesh.seams) == {0}
    if not grass_disk and (mesh.material != 'pavement' or len(mesh.seams) < 2):
        raise ValueError('Fixed rim repair requires a grass disk or pavement with a physical hole')
    fixed = _fixed_rim(mesh, max_cells)
    conflict = _conflicting_nodes(mesh)
    faces = mesh.quads
    selected = np.flatnonzero(np.isin(faces, conflict).any(axis=1))
    if (not grass_disk and not len(selected)) or len(selected) > 64 or len(faces) + 4 * len(selected) > max_cells:
        raise ValueError('Fixed rim repair needs a bounded set of incompatible boundary edges')
    xy = mesh.xyz[:, :2]
    if len(selected):
        xy, faces = _collars(xy, faces, selected)
    damping = .02
    rounding_candidate = None
    for iteration in range(150):
        yield
        value, system = _shape(xy, faces, linearize=True)
        if system is None:
            break
        if value < .002:
            fitted = Mesh(np.column_stack((xy, np.full(len(xy), mesh.xyz[0, 2]))),
                          faces, mesh.material, dict(mesh.seams))
            stored = fitted.with_positions(publication_coordinates(fitted.xyz, 1., physical=True))
            try:
                physical, published = quality(fitted), quality(stored)
            except ValueError:
                pass
            else:
                if physical['maximum_edge_ratio'] <= 8. and physical['minimum_corner_sine'] >= .03:
                    if not np.array_equal(fitted.xyz[fixed], mesh.xyz[fixed]):
                        raise ValueError('Fixed rim repair moved a physical boundary vertex')
                    if published['maximum_edge_ratio'] <= 8. and published['minimum_corner_sine'] >= .03:
                        return fitted, dict(collar_faces=len(selected), iterations=iteration,
                                            physical_quality=physical, stored_quality=published)
                    rounding_candidate = fitted, stored, iteration
        xy, damping = yield from _descent_steps(xy, faces, fixed, value, system, damping)
        if damping is None:
            break
    failure = ValueError('Fixed rim repair exhausted its finite shape fitting budget')
    if rounding_candidate is None:
        raise failure
    # A physically valid fit can fail on the float32 grid at publication.
    # Give the last such fit one bounded correction after the normal search.
    fitted, stored, iteration = rounding_candidate
    try:
        repaired, physical, published = yield from correct_publication_rounding(fitted, stored, max_cells)
    except ValueError as rejected:
        raise failure from rejected
    if not np.array_equal(repaired.xyz[fixed], mesh.xyz[fixed]):
        raise ValueError('Fixed rim repair moved a physical boundary vertex')
    return repaired, dict(collar_faces=len(selected), iterations=iteration,
                          physical_quality=physical, stored_quality=published,
                          corrected_publication_rounding=True)
