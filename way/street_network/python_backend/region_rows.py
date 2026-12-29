"""Bounded candidate selection for point/edge tests on original polygons."""
import numpy as np


def expand_ranges(start, stop, limit):
    """Expand half-open ranges in input order only when the entire batch fits."""
    counts = stop - start
    size = int(counts.sum())
    if size > limit:
        return None
    ids = np.repeat(np.arange(len(counts)), counts)
    return ids, (stop - np.cumsum(counts))[ids] + np.arange(size)


def classify_rows(points, a, b, epsilon, *, owners=None, sources=None, bounds=None):
    """Return parity and nearest original edge per (row, owner), or decline.

    The caller limits each input to 20,000 finite float64 XY pairs. For a
    single polygon there is just one slot per query. Multiple polygons
    have separate ray counts, excluding the source of each interval.
    """
    many = owners is not None
    width = len(bounds) if many else 1
    slots = width * len(points)
    if not slots or slots > 131072:
        return None
    if not all(np.isfinite(v).all() for v in (points, a, b)):
        return None
    scale = max(1., np.max(abs(a)), np.max(abs(b)), np.max(abs(points)))
    if scale > 1e12:
        return None
    edge = b - a
    if np.any(np.max(abs(edge), axis=1) < 1e-12):
        return None
    # Extra margin affects candidate selection only. The exact epsilon
    # and projection formula below match the exhaustive predicate.
    reach = epsilon + 512 * np.finfo(float).eps * max(scale, np.max(abs(edge)))
    low, high = np.minimum(a, b) - reach, np.maximum(a, b) + reach
    order = np.argsort(points[:, 1], kind='stable')
    y = points[order, 1]
    pairs = expand_ranges(np.searchsorted(y, low[:, 1]),
                          np.searchsorted(y, high[:, 1], side='right'), 65536 if many else 32768)
    if pairs is None:
        return None
    sub, rank = pairs
    row = order[rank]
    if many:
        other = owners[sub]
        rounding = 32 * np.finfo(float).eps * np.maximum(1., np.max(abs(bounds), axis=1))
        lower, upper = bounds[:, 0] - epsilon - rounding, bounds[:, 1] + epsilon + rounding
        valid = ((sources[row] != other) & (points[row] >= lower[other]).all(axis=1)
                 & (points[row] <= upper[other]).all(axis=1))
        sub, row = sub[valid], row[valid]
        slot = row * width + other[valid]
    else:
        slot = row

    # An edge far to the right can still contribute a crossing.
    cy = points[row, 1]
    crossing = (a[sub, 1] > cy) != (b[sub, 1] > cy)
    q, r = sub[crossing], row[crossing]
    x = a[q, 0] + (points[r, 1] - a[q, 1]) * edge[q, 0] / edge[q, 1]
    inside = np.bincount(slot[crossing][points[r, 0] < x], minlength=slots) % 2 == 1
    boundary = np.full(slots, -1, np.int32)
    near = (points[row, 0] >= low[sub, 0]) & (points[row, 0] <= high[sub, 0])
    if near.any():
        q, r, keys = sub[near], row[near], slot[near]
        delta, e = points[r] - a[q], edge[q]
        fraction = np.clip(np.sum(delta * e, axis=1) / np.sum(e * e, axis=1), 0., 1.)
        distance = np.sum((delta - fraction[:, None] * e)**2, axis=1)
        hit = distance <= epsilon**2
        if hit.any():
            q, keys = q[hit], keys[hit]
            order = np.lexsort((q, distance[hit], keys))
            first = order[np.r_[True, np.diff(keys[order]) != 0]]
            boundary[keys[first]] = q[first]
    return inside, boundary
