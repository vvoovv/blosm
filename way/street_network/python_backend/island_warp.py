"""Bound diagonal twist in a small neighborhood of a certified island mesh."""
import numpy as np

from .drainage import BoundaryDrainage
from .mesh import Mesh, cross
from .publication_slopes import PublicationSlopeGuard
from .slope_projection import corner_matrices


def _rows(xy, faces):
    """Signed diagonal gap scaled to the larger opposite gradient difference."""
    a, b, c, d = xy[faces].transpose(1, 0, 2)
    s, t = c-a, d-b
    det = cross(s, t)
    if np.any(det <= 0):
        return None
    u, v = cross(b-a, t)/det, cross(b-a, s)/det
    if np.any((u <= 0) | (u >= 1) | (v <= 0) | (v >= 1)):
        return None
    scale = np.maximum(np.linalg.norm(s, axis=1)/(v*(1-v)),
                       np.linalg.norm(t, axis=1)/(u*(1-u)))/det
    return np.stack((1-u, v-1, u, -v), axis=1)*scale[:, None], scale


def _bounds(mesh, stored, faces, free, field, limit):
    z = mesh.xyz[:, 2]
    caps = np.minimum(.005, np.maximum(0., [z-field.datum, field.ceiling-z]))
    caps[:, ~free] = 0.
    # Preserve the order on every edge, including ties. Both endpoints
    # together may consume at most 98 percent of the original drop.
    for direction in (-1, 1):
        dz = z[faces]-z[np.roll(faces, direction, axis=1)]
        for cap, drop in zip(caps, (dz, -dz)):
            np.minimum.at(cap, faces, np.where(drop >= 0., .49*drop, np.inf))
    for sample in (mesh, stored):
        if sample is None:
            continue
        matrix = corner_matrices(Mesh(sample.xyz, faces))
        grad = np.einsum('fijk,fk->fij', matrix, sample.xyz[faces, 2]-field.datum)
        slack = limit-np.linalg.norm(grad, axis=2)
        radius = np.maximum(0., slack/np.linalg.norm(matrix, axis=2).sum(2)).min(1)
        for cap in caps:
            np.minimum.at(cap, faces, .95*radius[:, None])
    return caps


def _fit(rows, faces, height, caps):
    # Work in local indices. D majorizes R.T @ R by weighted Cauchy-Schwarz.
    nodes, index = np.unique(faces.ravel(), return_inverse=True)
    index = index.reshape(faces.shape)
    def scatter(values):
        return np.bincount(index.ravel(), weights=values.ravel(), minlength=len(nodes))
    diagonal = scatter(abs(rows)*abs(rows).sum(1)[:, None])
    penalty = .01*diagonal
    denom = 16.*(diagonal+penalty)
    z = height[nodes]
    lower, upper = caps[:, nodes]
    original = abs((rows*z[index]).sum(1))
    soft = np.maximum(.03, original)
    last = delta = np.zeros_like(z)
    for iteration in range(48):
        residual = (rows*(z+delta)[index]).sum(1)
        loss = residual-np.clip(residual, -.03, .03)
        # Penalize transferring a crease into a neighboring face.
        loss += 15.*(residual-np.clip(residual, -soft, soft))
        step = (scatter(rows*loss[:, None])+penalty*delta)/denom
        trial = np.clip(delta-step, -lower, upper)
        delta = trial+(iteration/(iteration+3))*(trial-last)
        last = trial
    after = abs((rows*(z+last)[index]).sum(1))
    score = np.sum(np.maximum(after-.03, 0.)**2 + 15.*np.maximum(after-soft, 0.)**2)
    score += penalty @ (last*last)
    if (not score < np.sum(np.maximum(original-.03, 0.)**2)
            or after.max() > original.max()+1e-10
            or np.any((after > .06) & ((original <= .06) | (after > original+.001)))):
        return None
    return nodes, last


def refine_steps(mesh, field, fixed, guides, *, limit, exaggeration, max_cells):
    """Optional height-only correction. Never turn a valid product into a failure."""
    faces = mesh.quads
    if len(faces) > min(max_cells, 20000) or len(mesh.xyz) > 80000:
        return mesh, None
    result = _rows(mesh.xyz[:, :2], faces)
    if result is None:
        return mesh, None
    rows, scale = result
    height = mesh.xyz[:, 2]-field.datum
    warp = abs((rows*height[faces]).sum(1))
    seeds = (warp > .06) & (warp > .001*scale)
    if not seeds.any():
        return mesh, None
    free = np.zeros(len(height), bool)
    free[faces[seeds]] = True
    free[faces[free[faces].any(1)]] = True
    free[fixed] = False
    free[guides.core_nodes] = False
    # Freeze every entrance face, including its interior tangent samples.
    free[faces[fixed[faces].sum(1) >= 2]] = False
    active = free[faces].any(1)
    if not active.any() or active.sum() > 4096:
        return mesh, None
    yield
    guard = PublicationSlopeGuard()
    stored = guard.physical_buffer(mesh, field.datum, exaggeration) if exaggeration else None
    caps = _bounds(mesh, stored, faces[active], free, field, limit)
    active = (caps.max(0) > 0.)[faces].any(1)
    if not active.any():
        return mesh, None
    fit = _fit(rows[active], faces[active], height, caps)
    if fit is None:
        return mesh, None
    nodes, delta = fit
    xyz = mesh.xyz.copy()
    xyz[nodes, 2] += delta
    candidate = mesh.with_positions(xyz)
    yield
    if (not np.isfinite(xyz).all() or candidate.quad_slopes().max() > limit+guard.tolerance
            or (guides.height_slabs is not None and guides.height_slabs.violation(xyz[:, 2]) > 1e-8)):
        return mesh, None
    stored_max = None
    if exaggeration:
        rounded = guard.physical_buffer(candidate, field.datum, exaggeration)
        stored_max = float(rounded.quad_slopes().max())
        if not stored_max <= limit+guard.tolerance:
            return mesh, None
    yield
    _, drainage = BoundaryDrainage(max_cells=max_cells).fill(candidate, fixed)
    if drainage['maximum_fill'] > 1e-6:
        return mesh, None
    return candidate, dict(changed_vertices=int(np.count_nonzero(delta)),
        maximum_displacement=float(abs(delta).max()), stored_maximum_slope=stored_max,
        maximum_fill=drainage['maximum_fill'], affected_faces=int(active.sum()))
