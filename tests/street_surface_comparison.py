"""Compare *stored* physical quads at shared XY samples, independently of vertex order.

A sampling diagnostic. It reports misses and extreme differences and makes no
acceptance decisions. Normals and UVs are face-corner fields at cell centres,
where they are single-valued on the source. A target seam uses the first face
in storage order. Report both directions when layouts differ.
"""
import numpy as np
import _python_street_package
from tested_python_streets.drainage import BoundaryDrainage
from tested_python_streets.mesh import cross
from tested_python_streets.surface_query import QuadHeightField, _inverse_rows, inverse_quad


def _stats(values):
    if not len(values):
        return None
    return dict(zip(('median', 'p95', 'p99', 'max'),
                    map(float, np.percentile(values, (50, 95, 99, 100)))))


def _boundary(mesh):
    edges = np.stack((mesh.quads, np.roll(mesh.quads, -1, axis=1)), axis=2).reshape(-1, 2)
    _, ids, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    if counts.max() > 2:
        raise ValueError('Non-manifold edge in comparison mesh')
    return edges[ids[counts == 1]]


def shape(mesh, *, drainage):
    quality = mesh.validate()
    rim = _boundary(mesh)
    fixed = np.zeros(len(mesh.xyz), dtype=bool)
    fixed[rim] = True
    p = mesh.xyz[mesh.quads, :2]
    edges = np.roll(p, -1, axis=1) - p
    lengths = np.linalg.norm(edges, axis=-1)
    measures = dict(quads=len(p), boundary_edges=len(rim),
                    area=float(.5 * cross(p[:, 2]-p[:, 0], p[:, 3]-p[:, 1]).sum()),
                    ratio=_stats(lengths.max(1)/lengths.min(1)),
                    min_sine=float((cross(edges, np.roll(edges, -1, axis=1)) /
                                     (lengths * np.roll(lengths, -1, axis=1))).min()),
                    minimum_corner=quality['minimum_corner'], slope=_stats(mesh.quad_slopes()),
                    z_min=float(mesh.xyz[:, 2].min()), z_max=float(mesh.xyz[:, 2].max()))
    if drainage:
        _, fill = BoundaryDrainage().fill(mesh, fixed)
        measures['spill_mm'] = 1000. * float(fill['maximum_fill'])
    return measures


def _rim_distance(source, target):
    """Directed distances from every boundary vertex and edge midpoint to target segments."""
    p, q = (m.xyz[_boundary(m), :2] for m in (source, target))
    samples = np.vstack((p[:, 0], p.mean(1)))
    start = q[:, 0]
    vector = q[:, 1] - start
    length2 = np.sum(vector**2, axis=1)
    chunk = max(1, 65536 // len(q))
    result = []
    for i in range(0, len(samples), chunk):
        delta = samples[i:i+chunk, None] - start
        t = np.clip(np.sum(delta * vector, axis=-1) / length2, 0., 1.)
        nearest = np.sum((delta - t[..., None]*vector)**2, axis=-1).min(1)
        result.extend(np.sqrt(nearest)*1000.)
    return _stats(result)


def _locations(field, xy):
    """Return query indices, target face indices and bilinear weights in bounded batches."""
    local = xy - field.origin
    slots = np.floor(local/field.cell_size).astype(np.int64)
    for begin in range(0, len(xy), 128):
        cells = [field.cells.get(tuple(slot), ()) for slot in slots[begin:begin+128]]
        counts = [len(c) for c in cells]
        if not sum(counts):
            continue
        if sum(counts) > 262144:
            raise ValueError('Comparison exceeds the cell query budget')
        ids = np.concatenate(cells).astype(np.intp, copy=False)
        rows = np.repeat(np.arange(begin, begin+len(counts)), counts)
        valid = ((field.minimum[ids] <= local[rows]) & (field.maximum[ids] >= local[rows])).all(axis=1)
        ids, rows = ids[valid], rows[valid]
        points = field.xy[field.quads[ids]]
        edges = np.roll(points, -1, axis=1) - points
        hits = np.flatnonzero((cross(edges, local[rows, None]-points) >=
                               -field.tolerance*np.linalg.norm(edges, axis=-1)).all(axis=1))
        if not len(hits):
            continue
        ix = hits[np.r_[True, np.diff(rows[hits]) != 0]]
        at = rows[ix]
        params = _inverse_rows(points[ix], local[at], field.tolerance)
        if params is None:
            params = np.array([inverse_quad(p, q, field.tolerance)
                               for p, q in zip(points[ix], local[at])]).T
        u, v = params
        weights = np.stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v), axis=1)
        yield at, ids[ix], weights


def _unit(values):
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def directed(source, target, source_normals, target_normals):
    """Sample source vertices and cell centres. Coordinates and heights are in metres."""
    target_field = QuadHeightField(target, datum=float(target.xyz[:, 2].min()),
                                   ceiling=float(target.xyz[:, 2].max()))
    xyz = np.vstack((source.xyz[source.quads].mean(1), source.xyz))
    n = len(source.quads)
    heights = np.full(len(xyz), np.nan)
    angles = np.full(n, np.nan)
    uv = {name: np.full(n, np.nan) for name in sorted(source.uv_layers.keys() & target.uv_layers.keys())}
    for rows, faces, weights in _locations(target_field, xyz[:, :2]):
        heights[rows] = np.sum(weights * target.xyz[target.quads[faces], 2], axis=1)
        centres = rows < n
        if centres.any():
            r, f, w = rows[centres], faces[centres], weights[centres, :, None]
            actual = _unit(source_normals[r].mean(1))
            sampled = _unit(np.sum(target_normals[f]*w, axis=1))
            angles[r] = np.degrees(np.arccos(np.clip(np.sum(actual*sampled, axis=1), -1., 1.)))
            for key, errors in uv.items():
                delta = source.uv_layers[key][r].mean(1) - np.sum(target.uv_layers[key][f]*w, axis=1)
                errors[r] = np.linalg.norm(delta, axis=1)
    valid = np.isfinite(heights)
    differences = np.abs(heights-xyz[:, 2])*1000.
    return dict(samples=len(xyz), missed_vertices=int((~valid[n:]).sum()),
                missed_centres=int((~valid[:n]).sum()), height_mm=_stats(differences[valid]),
                largest_height_at=xyz[np.nanargmax(differences), :2].tolist() if valid.any() else None,
                above_5mm=int((differences > 5.).sum()), rim_mm=_rim_distance(source, target),
                normals_deg=_stats(angles[valid[:n]]),
                uv={key: _stats(v[valid[:n]]) for key, v in uv.items()})
