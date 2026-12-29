"""One bounded trial for a long, mixed-profile single junction.

An isolated short chord should slow the first rows near that chord, without
forcing every point on a radial front to move by the same tiny distance.
Only computational vertices can move during the assembled correction.
"""
import numpy as np

from .mesh import Mesh
from .shared_quad_blocks import _metrics, _qualified


def eligible(group):
    from .ordinary_source_prefix_atlas import native_eligible
    if (len(group.loops) != 1 or not 512 < len(group.loops[0].xy) <= 4096
            or group.loops[0].hole or group.claims or not native_eligible(group)
            or not any(not a.profile.half for a in group.physical_layout.approaches)):
        return False
    xy = group.loops[0].xy
    centered = xy - xy.mean(axis=0)
    axes = np.linalg.eigh(centered.T @ centered)[1]
    short, long = sorted(np.ptp(centered @ axes, axis=0))
    return bool(0. < 6. * short < long)


def local_prefix_steps(builder, group, context, previous, *, repair_budget):
    from .ordinary_source_prefix_atlas import _native_prefix_steps, _SplitTrial
    result = yield from _native_prefix_steps(builder, group, context, previous,
                                            trial=_SplitTrial(), local_rows=True)
    if result is None:
        raise ValueError('Long source disk has no authorized full-profile axis')
    # Long first rows can miss the rise near a curb even on a well-shaped
    # planar quad. Test real midpoints and refine both sides of marked edges.
    result.metadata['probe_band_heights'] = True
    return result


def needs_local_rows(relative, spacing):
    if len(relative) < 48:
        return False
    edges = np.linalg.norm(np.roll(relative, -1, 0) - relative, axis=1)
    return edges.min() < spacing / 20. and np.percentile(edges, 75) > .4 * spacing


def inset(front, reference, radii, local, spacing, layer):
    """Advance independently for three rows and reunite on the fourth."""
    if layer > 3:
        step = spacing / radii.max()
        fraction = min(.30, step, max(np.min(3. * local / radii), .75 * step))
        return (1. - fraction) * front
    original = np.linalg.norm(reference, axis=1)
    fraction = min(.30, spacing / original.max())
    scale = np.full(len(radii), (1. - fraction)**(layer + 1))
    if layer < 3:
        distance = np.minimum(np.minimum(4. * local, .45 * radii), 1.4 * spacing)
        scale = np.maximum(scale, (radii - distance) / original)
    if not np.all(scale * original < radii):
        raise ValueError('Local radial front cannot advance on every surviving ray')
    return scale[:, None] * reference


def _patch(mesh):
    faces = mesh.quads
    ratio, sine = _metrics(mesh.xyz[:, :2], faces)
    use = (ratio > 7.93) | (sine < .04)
    if not use.any():
        return None
    touched = np.zeros(len(mesh.xyz), bool)
    for _ in range(5):
        touched[faces[use]] = True
        use = touched[faces].any(axis=1)
    if use.sum() > min(4096, len(faces) // 3):
        raise ValueError('Grading defects are too widespread for a local fit')
    ids, inverse = np.unique(faces[use].ravel(), return_inverse=True)
    cells = inverse.reshape(-1, 4)
    edges = np.stack((cells, np.roll(cells, -1, 1)), axis=-1).reshape(-1, 2)
    unique, counts = np.unique(np.sort(edges, 1), axis=0, return_counts=True)
    loop = unique[counts == 1]
    rim, degree = np.unique(loop, return_counts=True)
    if not len(rim) or (degree != 2).any() or counts.max() > 2:
        raise ValueError('Local fit needs disjoint simple patch boundaries')
    # Several disjoint patches may share a solve. The seam here is only
    # the fixed index set. Check the oriented disk on the complete mesh.
    fixed = np.zeros(len(mesh.xyz), bool)
    fixed[faces[~use]] = True
    fixed[mesh.seams[0]] = True
    if not np.array_equal(np.flatnonzero(fixed[ids]), rim):
        raise ValueError('Local fit would move an exterior or shared vertex')
    return Mesh(mesh.xyz[ids], cells, mesh.material, {0: rim}), ids, use


def correct_steps(mesh, correct, limit):
    from .compact_quad_charts import _check_disk
    if len(mesh.seams) != 1 or mesh.uv_layers or len(mesh.quads) > min(30000, limit):
        raise ValueError('Local prefix fit needs one bounded planar disk')
    boundary = mesh.xyz[mesh.seams[0], :2]
    _check_disk(mesh, boundary, limit)
    yield
    patch = _patch(mesh)
    if patch is None:
        if not _qualified(mesh):
            raise ValueError('Stored local prefix needs a different fit')
        return mesh, dict(qualified=True, local_faces=0, iterations=0)
    part, ids, use = patch
    yield
    fitted, report = yield from correct(part, retry_rotations=True)
    rim = part.seams[0]
    if (len(fitted.xyz) != len(ids) or len(fitted.quads) != len(part.quads)
            or not np.array_equal(fitted.xyz[rim], mesh.xyz[ids[rim]])):
        raise ValueError('Local fit changed the patch interface or cell count')
    xyz, faces = mesh.xyz.copy(), mesh.quads.copy()
    xyz[ids] = fitted.xyz
    faces[use] = ids[fitted.quads]
    result = Mesh(xyz, faces, mesh.material, dict(mesh.seams))
    yield
    _check_disk(result, boundary, limit)
    if not _qualified(result):
        raise ValueError('Local fit failed the complete stored-coordinate check')
    return result, dict(qualified=True, local_faces=len(part.quads), fixed_nodes=len(rim),
                        total_faces=len(faces), local_correction=report)
