"""Open nearly tangent guide ends without changing the physical pavement rim.

The displacement is shared by the band and the central block. See Phase 148
of the junction construction study for the determinant bound.
"""
import numpy as np

from .mesh import Mesh, cross, publication_coordinates


def _edges(points):
    edges = np.roll(points, -1, axis=1) - points
    length = np.linalg.norm(edges, axis=2)
    return edges, length, cross(edges, np.roll(edges, -1, axis=1))


def _poor(points):
    _, length, det = _edges(points)
    return det < .03 * length * np.roll(length, -1, axis=1)


def _amplitude(points, weights, normal):
    """Smallest common shift meeting conservative bounds at weak corners."""
    edges, length, det = _edges(points)
    following = np.roll(length, -1, axis=1)
    target = .032
    deficit = target * length * following - det
    weak = deficit > 0.
    if not weak.any():
        return None

    # Every edge changes by h * dw * normal. Its determinant with the
    # next edge is affine in h because the two changes are parallel.
    dw = np.roll(weights, -1, axis=1) - weights
    next_dw = np.roll(dw, -1, axis=1)
    along = cross(edges, normal)
    gain = along * next_dw - dw * np.roll(along, -1, axis=1)
    linear = (gain - target * (length * abs(next_dw) + following * abs(dw)))[weak]
    quadratic = target * abs(dw[weak] * next_dw[weak])
    c = deficit[weak]
    disc = linear**2 - 4. * quadratic * c
    if np.any(linear <= 0.) or np.any(disc < 0.):
        return None
    h = np.max(2. * c / (linear + np.sqrt(disc)))
    if np.isfinite(h) and h <= .05 * length.min():
        return h
    return None


def _weights(pattern, mode):
    u, v = pattern.uv.T
    if mode == 'core':
        r = (u + v) * pattern.rows
        weight = np.divide(v - u, u + v, out=np.zeros_like(u), where=r > 0.)
    else:
        r = (1. - u if mode == 'last' else u) * pattern.rows
        weight = v
    taper = np.clip(np.minimum(r, .5 * (4. - r)), 0., 1.)
    taper[(r < 1.e-10) | (r > 4. - 1.e-10)] = 0.
    return weight * taper


def _adjust(mesh, start, pattern, mode, tip, exaggeration):
    a, _, c, d = mesh.xyz[tip, :2]
    normal = np.array([a[1] - c[1], c[0] - a[0]])
    length = np.linalg.norm(normal)
    if length <= 1.e-12:
        return
    normal *= np.sign((d - a) @ normal) / length

    # Recover the assembly's welded indices, including the guide samples.
    # Only the first four rows participate. No inlet or curb sample moves.
    indices = np.empty(len(pattern.uv), dtype=np.int32)
    indices[pattern.quads] = mesh.quads[start:start + len(pattern.quads)]
    tag = np.zeros(len(mesh.xyz))
    tag[indices] = _weights(pattern, mode)
    affected = mesh.quads[np.any(tag[mesh.quads] != 0., axis=1)]
    if not 0 < len(affected) <= 128:
        return
    ids, inverse = np.unique(affected, return_inverse=True)
    faces = inverse.reshape(affected.shape)
    old = mesh.xyz[ids]
    h = _amplitude(old[faces, :2], tag[affected], normal)
    if h is None:
        return
    new = old.copy()
    new[:, :2] += h * tag[ids, None] * normal
    old_peak = new_peak = 0.
    for stored in (False, True):
        before, after = old, new
        if stored:
            before = publication_coordinates(old, 1., physical=True)
            after = publication_coordinates(new, 1., physical=True)
        if _poor(after[faces, :2]).any():
            return
        candidate = Mesh(after, faces)
        if candidate.validate()['maximum_edge_ratio'] > 8.:
            return
        old_peak = max(old_peak, Mesh(before, faces).quad_slopes(exaggeration).max())
        new_peak = max(new_peak, candidate.quad_slopes(exaggeration).max())
    if new_peak <= max(.01, old_peak) + 1.e-10 and h * max(old_peak, new_peak) <= .0005:
        moved = tag[ids] != 0.
        mesh.xyz[ids[moved], :2] = new[moved, :2]


def open_tips(mesh, tips, exaggeration):
    """Apply qualified changes only to this fresh assembly, before UVs."""
    if not tips or len(mesh.quads) > 50000:
        return
    # The canonical cap starts with the tip cell. Its mirrored copy is
    # wound in reverse. A double cap starts its second half at the midpoint.
    faces = mesh.quads[[face for face, _, _, _ in tips]]
    xy = mesh.xyz[faces, :2]
    weak = _poor(xy) | _poor(xy.astype(np.float32).astype(float))
    for index in np.flatnonzero(weak.any(axis=1)):
        _, start, pattern, mode = tips[index]
        tip = faces[index, ::-1] if mode == 'last' else faces[index]
        try:
            _adjust(mesh, start, pattern, mode, tip, exaggeration)
        except ValueError:
            # A failed local publication or slope check leaves the original
            # patch intact. The ordinary full-mesh checks still apply.
            continue
