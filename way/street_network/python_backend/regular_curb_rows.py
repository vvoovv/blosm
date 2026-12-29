"""Two nested quad strips along an unusually steep straight curb."""
from dataclasses import replace

import numpy as np

from . import compact_quad_charts as compact, island_quad_charts as islands
from .fan_curvature import _outliers, _severe, steep_rim
from .mesh import Mesh, cross
from .region_smoothing import _mouth_mask
from .surface_fields import BoundaryJetField


def _select(mesh, field, spacing, limit, severe, mouth):
    rim = mesh.seams[0]
    xy = mesh.xyz[rim, :2]
    if not np.array_equal(field.origins, xy):
        return
    edges = np.roll(xy, -1, 0) - xy
    length = np.linalg.norm(edges, axis=1)
    if length.min() <= 1.e-10:
        return
    tangent = edges / length[:, None]
    slope = np.linalg.norm(field._start[:, 1:], axis=1)
    height = field.ceiling - field.datum
    if height <= 0 or slope.max() <= .10:
        return
    depth = min(.6 * spacing, .8 * height / slope.max())
    # Close short gaps across a crown, then leave room for the end caps.
    outer = slope * depth > .75 * height
    for _ in range(8):
        outer |= np.roll(outer, 1) | np.roll(outer, -1)
    for _ in range(8):
        outer &= np.roll(outer, 1) & np.roll(outer, -1)
    for _ in range(3):
        outer |= np.roll(outer, 1) | np.roll(outer, -1)
    starts = np.flatnonzero(outer & ~np.roll(outer, 1))
    if len(starts) != 1:
        return
    order = (starts[0] + np.arange(outer.sum())) % len(rim)
    turn = cross(np.roll(tangent, 1, 0), tangent)
    corners = np.flatnonzero(turn[order] > .5)
    if len(corners) != 2:
        return
    first, last = corners
    if not np.array_equal(np.flatnonzero(mouth[order]), np.arange(first, last + 1)):
        return

    flat = abs(mesh.xyz[rim, 2] - field.datum) < 1.e-8
    good = flat & np.roll(flat, 1) & np.roll(flat, -1) & (slope > .1) & outer
    good &= np.linalg.norm(tangent - np.roll(tangent, 1, 0), axis=1) < .005
    # Only the run containing the first severe contact can contain all of them.
    anchor = np.flatnonzero(severe)[0]
    if not good[anchor]:
        return
    offsets = np.arange(len(rim))
    left = np.argmin(good[anchor - offsets]) - 1
    right = np.argmin(good[(anchor + offsets) % len(rim)])
    run = (anchor + np.arange(-left, right)) % len(rim)
    if (len(run) < 24 or length[run].sum() < 8 * depth
            or np.linalg.norm(tangent[run] - tangent[run[0]], axis=1).max() > .03):
        return
    # Each active sample costs two new quads, including the end caps.
    count = min((limit - len(mesh.quads)) // 2 - int(outer.sum()), len(run) * 4 // 5)
    if count < 20 or 4 * count < 3 * len(run):
        return
    inner = np.zeros_like(outer)
    start = (len(run) - count) // 2
    inner[run[start:start + count]] = True
    if not np.any(severe & ~inner):
        return outer, inner, depth


def _offset(xy, active, depth):
    edges = np.roll(xy, -1, 0) - xy
    length = np.linalg.norm(edges, axis=1)
    if length.min() <= 1.e-10:
        raise ValueError('Collapsed curb strip edge')
    tangent = edges / length[:, None]
    prev = np.roll(tangent, 1, 0)
    turn = cross(prev, tangent)
    bisector = prev + tangent
    denom = (bisector * tangent).sum(1)
    if denom.min() <= 1.e-8:
        raise ValueError('Reversed curb strip edge')
    miter = np.c_[-bisector[:, 1], bisector[:, 0]] / denom[:, None]
    left = np.roll(length, 1)
    width = np.minimum(depth, 4.4 * np.minimum(length, left))
    start = active & ~np.roll(active, 1)
    end = active & ~np.roll(active, -1)
    width[start] = np.minimum(width[start], left[start] * .5)
    width[end] = np.minimum(width[end], length[end] * .5)
    for _ in range(12):
        width = np.minimum(width, np.minimum(np.roll(width, 1) + .27 * left,
                                             np.roll(width, -1) + .27 * length))
    width[~active] = 0.
    inside = width[:, None] * miter
    middle = inside * .5
    # Reduce the normal mismatch at the approach, including a wrapped mouth.
    corners = np.flatnonzero((turn > .5) & active)
    if len(corners) == 2:
        position = (np.arange(len(xy)) - np.flatnonzero(start)[0]) % len(xy)
        first, last = sorted(position[corners])
        distance = np.maximum(first - position, position - last)
        ramp = .5 + .5 * np.cos(np.clip(distance / 10, 0, 1) * np.pi)
        middle *= (1 - .5 * ramp)[:, None]
        inside *= (1 - .2 * ramp)[:, None]
    # Open the three otherwise collinear points of each terminal quad.
    for sign, where, edge in ((1, start, np.roll(edges, 1, 0)), (-1, end, edges)):
        inside[where] -= .14 * sign * edge[where]
        middle[where] += .065 * sign * edge[where]
    movable = active & ~(start | end | (turn > .5))
    rows = np.stack([middle, inside], axis=1)
    for _ in range(24):
        delta = .45 * (np.roll(rows, 1, 0) + np.roll(rows, -1, 0) - 2 * rows)
        along = (delta * tangent[:, None]).sum(2) * movable[:, None]
        rows += along[:, :, None] * tangent[:, None]
    return xy + rows[:, 0], xy + rows[:, 1], start, end


def _plane_steps(mesh, choice, spacing):
    outer, inner, depth = choice
    rim = mesh.seams[0]
    original = xy = mesh.xyz[rim, :2]
    ids = rim.copy()
    loops, points = [], []
    n = cursor = len(mesh.xyz)
    for active in (outer, inner):
        yield
        mid, xy, start, end = _offset(xy, active, depth)
        a, b = ids.copy(), ids.copy()
        count = int(active.sum())
        a[active] = np.arange(cursor, cursor + count)
        b[active] = a[active] + count
        i = np.flatnonzero(active & ~end)
        j = (i + 1) % len(rim)
        loops.extend([np.c_[ids[i], ids[j], a[j], a[i]], np.c_[a[i], a[j], b[j], b[i]],
                      np.c_[np.roll(ids, 1)[start], ids[start], a[start], b[start]],
                      np.c_[ids[end], np.roll(ids, -1)[end], b[end], a[end]]])
        cursor += 2 * count
        points.extend([mid[active], xy[active]])
        ids = b

    # Extend both rim displacements into the original core together.
    a = mesh.quads.ravel()
    b = np.roll(mesh.quads, -1, 1).ravel()
    inv = 1 / np.bincount(a)
    shift = np.zeros(n, dtype=complex)
    move = xy - original
    shift[rim] = boundary = move[:, 0] + 1j * move[:, 1]
    for k in range(24):
        if k % 4 == 0:
            yield
        v = shift[b]
        mean = (np.bincount(a, weights=v.real) + 1j * np.bincount(a, weights=v.imag)) * inv
        shift = mean if k == 0 else .7 * mean + .3 * shift
        shift[rim] = boundary
    core = mesh.xyz.copy()
    core[:, :2] += np.c_[shift.real, shift.imag]
    core[rim, :2] = xy
    core[:, 2] = 0.
    adj, steps = yield from compact._distribute_steps(mesh.with_positions(core), spacing)
    adj.xyz[rim, :2] = original
    added = np.vstack(points)
    lut = np.arange(n)
    lut[rim] = ids
    plane = Mesh(np.vstack((adj.xyz, np.c_[added, np.zeros(len(added))])),
                 np.vstack([lut[mesh.quads], *loops]), mesh.material, dict(mesh.seams))
    return plane, steps


def propose_steps(chart, mesh, field, spacing, max_cells):
    if (not isinstance(field, BoundaryJetField) or set(mesh.seams) != {0}
            or len(mesh.quads) >= min(8192, max_cells)):
        return
    twist, gap = _outliers(mesh)
    if not steep_rim(mesh, twist, gap):
        return
    rim = mesh.seams[0]
    severe = np.isin(rim, mesh.quads[(twist > .06) & (gap > .010)])
    mouth = _mouth_mask(mesh, chart.partition.group, chart.boundary_refs)[rim]
    limit = min(8192, max_cells, len(mesh.quads) * 4 // 3)
    choice = _select(mesh, field, spacing, limit, severe, mouth)
    if choice is None:
        return
    plane, steps = yield from _plane_steps(mesh, choice, spacing)
    compact._check_region(plane, (mesh.xyz[rim, :2],), limit)
    checks = islands._shape(plane)
    if not islands._qualified(checks):
        raise ValueError('Curb rows failed planar quality')
    xyz = plane.xyz.copy()
    changed = np.ones(len(xyz), bool)
    changed[:len(mesh.xyz)] = np.any(xyz[:len(mesh.xyz), :2] != mesh.xyz[:, :2], axis=1)
    xyz[:len(mesh.xyz), 2] = mesh.xyz[:, 2]
    xyz[changed, 2] = yield from field.evaluate_steps(xyz[changed, :2])
    trial = plane.with_positions(xyz)
    new_t, new_g = _outliers(trial)
    if (new_t.max() >= twist.max() or new_g.max() >= gap.max()
            or _severe(trial) > _severe(mesh)):
        raise ValueError('Curb rows failed to improve the seed')
    recovery = dict(chart.metadata['fixed_rim_compound_recovery'], stored_quality=checks[1])
    report = dict(original_faces=len(mesh.quads), outer=int(choice[0].sum()),
                  inner=int(choice[1].sum()), depth=choice[2], distribution_steps=steps,
                  resampled=int(changed.sum()))
    metadata = dict(chart.metadata, regular_curb_rows=report, total_quads=len(plane.quads),
                    quality=checks[0], fixed_rim_compound_recovery=recovery)
    return replace(chart, mesh=plane, metadata=metadata), trial
