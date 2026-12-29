"""Bounded local Dykstra sweeps with a full-history check for omitted rows."""
import math
import numpy as np


_MAX_ROWS = 96
_WINDOW_ROWS = 1536
_MAX_AFFECTED = 4096
_CHUNK = 128


class _Decline(Exception):
    """Retry the original dense solve from its immutable inputs."""


def _project(row, heights, low, high, limit, cutoff, tolerance):
    """Scalar counterpart of SlopeProjection.project for a single corner."""
    ids, free, ax, ay, w0, w1, r, s, t, u, correction = row
    i, j, k, l = ids
    a, b = heights[i] + correction[0], heights[j] + correction[1]
    c, d = heights[k] + correction[2], heights[l] + correction[3]
    # Match the four-term einsum reduction on the reference NumPy build.
    x = (ax[0]*a + ax[2]*c) + (ax[1]*b + ax[3]*d)
    y = (ay[0]*a + ay[2]*c) + (ay[1]*b + ay[3]*d)
    if math.sqrt(x*x + y*y) <= cutoff:
        if not any(correction):
            return
        dx = dy = 0.
    else:
        gx, gy = r*x + t*y, s*x + u*y
        if w1 <= 1e-20:
            raise _Decline
        if w0 <= w1 * 1e-12:
            if gx*gx > limit**2 + 1e-12:
                raise _Decline
            radius = math.sqrt(max(0., limit**2 - gx*gx))
            dx = 0.
            dy = (max(-radius, min(radius, gy)) - gy) / w1
        else:
            ratio = math.sqrt(gx*gx + gy*gy) / limit - 1.
            left, right = 0., ratio / w0
            mu = ratio / w1
            for _ in range(40):
                v0, v1 = 1. + mu*w0, 1. + mu*w1
                m0, m1 = gx/v0, gy/v1
                residual = m0*m0 + m1*m1 - limit**2
                if abs(residual) <= tolerance:
                    break
                if residual > 0.:
                    left = mu
                else:
                    right = mu
                derivative = -2. * (w0*(gx*gx)/v0**3 + w1*(gy*gy)/v1**3)
                trial = mu - residual / derivative
                mu = trial if left < trial < right and math.isfinite(trial) else .5*(left+right)
            else:
                raise _Decline
            dx, dy = -mu*gx/v0, -mu*gy/v1
    wx, wy = r*dx + s*dy, t*dx + u*dy
    values = a, b, c, d
    for v in free:
        index = ids[v]
        new = values[v] + (ax[v]*wx + ay[v]*wy)
        if not math.isfinite(new):
            raise _Decline
        correction[v] = values[v] - new
        heights[index] = new
        if new < low[index]:
            low[index] = new
        if new > high[index]:
            high[index] = new


def project_roundoff(active, coefficients, faces, locked, heights, target, cutoff):
    """Prepare a bounded, deterministic sweep on just the near-limit corners.

    Unlike a full projection, this is a trial with no history between sweeps.
    Its caller must recheck the complete physical and stored grids.
    """
    if np.count_nonzero(active) > _MAX_ROWS:
        raise _Decline
    local, _, _, rows = _prepare(active, np.zeros(len(faces), dtype=int),
                                coefficients, faces, locked, np.empty(0, dtype=int), {}, {})
    tolerance = max(1e-16, target**2 * 1e-12)

    def sweep(current):
        source = current[local]
        values = source.tolist()
        scratch = values.copy()
        for row in rows:
            row[-1][:] = [0.] * 4
            _project(row, values, scratch, scratch, target, cutoff, tolerance)
        heights[local] += np.asarray(values) - source

    return sweep


def roller_steps(solver, mesh, fixed, datum, ceiling, limit):
    """Try a feasible first grade on a large, slab-free shared chart.

    No change to a caller's projection objective or spill floors. This seed
    has its own height buffer and the caller must still check the full
    published surface, including its body profiles, joins and drainage.
    """
    from .slope_projection import corner_matrices
    from .publication_slopes import PublicationSlopeGuard
    faces = mesh.quads
    initial = mesh.xyz[:, 2]
    target = limit - .001
    estimate = 2048 * len(faces) + 96 * len(initial) + scratch_bytes(len(faces), len(initial), 0)
    if (len(faces) > solver.max_cells or estimate > solver.memory_bytes
            or not 0. < target < limit or not np.isfinite(initial).all()
            or not np.all((initial[fixed] >= datum) & (initial[fixed] <= ceiling))):
        return None
    mesh.validate()
    slopes = mesh.quad_slopes()
    if not np.any(slopes > limit + 1e-8) or np.count_nonzero(slopes > limit) > 768:
        return None
    yield
    if not PublicationSlopeGuard.fixed_gradient_floor(mesh, fixed, datum) < target:
        return None
    yield
    co = corner_matrices(mesh)
    z = np.clip(initial, datum, ceiling)
    color = np.zeros(len(faces), dtype=np.int32)
    active = np.zeros((len(faces), 4), dtype=bool)
    sweeps = 0
    tolerance = max(1e-16, target**2 * 1e-12)
    for batch in range(13):
        yield
        gradients = np.linalg.norm(np.einsum('fcij,fj->fci', co, z[faces]), axis=-1)
        if not np.isfinite(gradients).all():
            return None
        if gradients.max() <= limit + 1e-10:
            xyz = mesh.xyz.copy()
            xyz[:, 2] = z
            result = mesh.with_positions(xyz)
            maximum = float(result.quad_slopes().max())
            if not maximum <= limit + solver.slope_tolerance or not np.array_equal(z[fixed], initial[fixed]):
                return None
            return result, dict(iterations=sweeps, active_corners=int(active.sum()), batches=batch,
                maximum=maximum, initial_maximum=float(slopes.max()), estimated_bytes=estimate,
                maximum_height_change=float(abs(z-initial).max()), convergence='feasible_surface',
                construction='local slope roller')
        # A newly corrected corner may reactivate an earlier one.
        active |= gradients > limit + 1e-10
        count = min(8 << batch, 64)
        if batch == 12 or active.sum() > 768 or sweeps + count > solver.max_iterations:
            return None
        try:
            local, _, _, rows = _prepare(active, color, co, faces, fixed, np.empty(0, int), {}, {})
            values = z[local].tolist()
            scratch = values.copy()
            for _ in range(count):
                yield
                for row in rows:
                    row[-1][:] = [0.] * 4
                    _project(row, values, scratch, scratch, target, limit, tolerance)
                z[local] = np.clip(values, datum, ceiling)
                values = z[local].tolist()
                sweeps += 1
        except (_Decline, ArithmeticError, np.linalg.LinAlgError):
            return None


def _uncertain(coefficients, low, high, limit):
    """Bound both gradient components over all intermediate vertex heights."""
    a = coefficients * low[:, None, None, :]
    b = coefficients * high[:, None, None, :]
    upper = np.maximum(abs(np.maximum(a, b).sum(-1)), abs(np.minimum(a, b).sum(-1)))
    magnitude = np.maximum(abs(a), abs(b)).sum(axis=(-1, -2))
    margin = 128. * np.finfo(float).eps * (magnitude + limit)
    return ~(np.linalg.norm(upper, axis=-1) + margin <= limit)


def _expand_steps(active, coefficients, faces, initial, local, low, high, limit):
    # An omitted row starts with zero correction. If it stays feasible at
    # every intermediate scatter, it is the identity throughout the solve.
    lower, upper = initial.copy(), initial.copy()
    lower[local], upper[local] = low, high
    touched = (lower != initial) | (upper != initial)
    affected = np.flatnonzero(np.any(touched[faces], axis=1))
    if len(affected) > _MAX_AFFECTED:
        raise _Decline
    required = np.zeros((len(affected), 4), bool)
    predicted = np.zeros_like(required)
    for start in range(0, len(affected), _CHUNK):
        yield
        chunk = slice(start, start + _CHUNK)
        ids = affected[chunk]
        vertices = faces[ids]
        co = coefficients[ids]
        a, b, z = lower[vertices], upper[vertices], initial[vertices]
        required[chunk] = _uncertain(co, a, b, limit) & ~active[ids]
        # Speculate only when selecting rows for the next trial.
        predicted[chunk] = _uncertain(co, a + .75*(a-z), b + .75*(b-z), limit) & ~active[ids]
    if not required.any():
        return False
    if np.count_nonzero(active) + np.count_nonzero(predicted | required) <= _MAX_ROWS:
        required |= predicted
    active[affected] |= required
    return True


def _prepare(active, color, coefficients, faces, fixed, outside, history, pending):
    fi, ci = np.nonzero(active)
    order = np.lexsort((fi, ci, color[fi]))
    fi, ci = fi[order], ci[order]
    ids = faces[fi]
    co = coefficients[fi, ci]
    movable = co * (~fixed[ids])[:, None, :]
    values, vectors = np.linalg.eigh(np.einsum('fij,fkj->fik', movable, movable))
    values = np.maximum(values, 0.)
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise _Decline
    local = np.unique(np.r_[ids.ravel(), outside])
    remap = np.searchsorted(local, ids)
    rows = []
    for j in range(len(co)):
        free = tuple(np.flatnonzero(~fixed[ids[j]]).tolist())
        key = 4 * int(fi[j]) + int(ci[j])
        correction = history[key].copy() if key in history else [0.] * 4
        pending[key] = correction
        rows.append((remap[j].tolist(), free, *co[j].tolist(), *values[j].tolist(),
                     *vectors[j].ravel().tolist(), correction))
    return local, remap, co, rows


def scratch_bytes(faces, vertices, slabs):
    """Conservative extra reservation beyond the solver's dense estimate."""
    # Masks, face scans and checkpoint arrays, including a 128-face interval
    # batch. Allow for Python row objects, two correction sets and up to four
    # local vertex slots per constraint in the temporary Python lists.
    rows = min(_row_limit(faces), 4 * faces)
    return (1024 * 1024 + 64 * faces + 80 * vertices + 5120 * rows
            + 2048 * slabs)


def _row_limit(faces):
    # Scalar sweeps stop paying off when much of a small mesh is active.
    return _MAX_ROWS if faces < 1024 else min(_WINDOW_ROWS, faces // 4)


def trial_steps(solver, faces, coefficients, groups, initial, slopes, fixed, lower,
                ceiling, limit, feasibility, slabs=None):
    """Certify successive groups of sweeps or leave dense recovery untouched."""
    limit = float(limit)
    active = slopes > limit
    outside = np.flatnonzero((initial < lower) | (initial > ceiling))
    cap = _row_limit(len(faces))
    if (len(outside) > cap or not np.isfinite(slopes).all() or not 1e-12 <= limit <= 1e6
            or np.count_nonzero(active) > cap):
        return None
    if slabs is not None:
        outside = np.unique(np.r_[outside, slabs.source.vertices.ravel()])
    cutoff = limit + max(1e-14, limit*1e-12)
    tolerance = max(1e-16, limit**2 * 1e-12)
    acceptance = limit + solver.slope_tolerance if feasibility is None else feasibility
    color = np.empty(len(faces), np.int32)
    for k, ids in enumerate(groups):
        color[ids] = k

    # Start each attempt from the last certified state. A newly included
    # corner had zero correction throughout all certified sweeps.
    heights = initial.copy()
    box = np.zeros_like(heights)
    history = {}
    slab_history = None if slabs is None else slabs.corrections
    start = 0
    count = solver.max_iterations if len(faces) < 1024 and slabs is None else 4
    remaining = 3 * solver.max_iterations
    try:
        for _ in range(32):
            if np.count_nonzero(active) > cap:
                return None
            yield
            pending = {}
            local, remap, co, rows = _prepare(active, color, coefficients, faces, fixed,
                                               outside, history, pending)
            if slabs is not None:
                slab_ids = np.searchsorted(local, slabs.source.vertices)
                corrections = slab_history.copy()
            original = initial[local]
            locked = fixed[local]
            floor = lower[local] if np.ndim(lower) else lower
            z, bias = heights[local], box[local]
            low, high = z.tolist(), z.tolist()
            converged = False
            for iteration in range(start, min(start + count, solver.max_iterations)):
                if not remaining:
                    return None
                remaining -= 1
                yield
                previous = z
                values = z.tolist()
                for index, row in enumerate(rows):
                    if index and index % 256 == 0:
                        yield
                    _project(row, values, low, high, limit, cutoff, tolerance)
                values = np.asarray(values)
                if slabs is not None:
                    bounds = np.asarray(low), np.asarray(high)
                    slabs.sweep(values, vertices=slab_ids, corrections=corrections, bounds=bounds)
                    low, high = (v.tolist() for v in bounds)
                x = values + bias
                z = np.clip(x, floor, ceiling)
                z[locked] = original[locked]
                bias = x - z
                bias[locked] = 0.
                if not np.array_equal(values, z):
                    low = np.minimum(low, z).tolist()
                    high = np.maximum(high, z).tolist()
                movement = float(np.max(abs(z-previous), initial=0.))
                if feasibility is None and movement > solver.height_tolerance:
                    continue
                gradient = np.einsum('fij,fj->fi', co, z[remap])
                if np.linalg.norm(gradient, axis=-1).max(initial=0.) > acceptance:
                    continue
                if slabs is not None:
                    source = slabs.source
                    residual = abs(np.einsum('ij,ij->i', source.coefficients, z[slab_ids]))
                    if (residual - source.limits).max() > solver.slope_tolerance:
                        continue
                converged = True
                break

            if not np.isfinite(z).all() or not math.isfinite(movement):
                return None
            if (yield from _expand_steps(active, coefficients, faces, heights, local, low, high, limit)):
                continue
            heights[local], box[local] = z, bias
            history = pending
            if slabs is not None:
                slab_history = corrections
            start = iteration + 1
            if converged or start == solver.max_iterations:
                return heights, start, movement
            count *= 4
    except (_Decline, ArithmeticError, np.linalg.LinAlgError):
        return None
    return None
