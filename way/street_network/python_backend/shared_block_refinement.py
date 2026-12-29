"""Selective conforming thirds for source crowns and steep field transitions."""
import numpy as np
from .mesh import Mesh, cross
from . import source_body_heights as body


def _core_steps(mesh, group, context, a, b, count, *, contact_cache=None):
    """Estimate the missed midpoint rise of a parabolic source profile."""
    work = body.BodyWork(body.BodyGuideLimits())
    originals = body._owned_references(context, group, work)
    represented = {s.region.owner: body._represented(context, s) for s in group.area_footprints}
    core, _ = yield from body._influence_steps(context, group, originals, represented, work,
                                              contact_cache=contact_cache)
    xy = mesh.xyz[:, :2]
    u, v = xy[a], xy[b]
    h = context.network.settings.spacing
    chosen = np.zeros(len(a), bool)
    for source in originals:
        if not core[source] or source.profile.half:
            continue
        path = source.path
        w = path.section.width
        for first, last in core[source]:
            yield
            origin, tangent, normal = [item[0].copy() for item in path.frame(np.array([.5*(first+last)]))]
            normal /= np.linalg.norm(normal)
            tangent /= np.linalg.norm(tangent)
            mid = .5*(u+v)-origin
            dx = abs((v-u) @ normal)
            bound = source.profile.rise * (dx/w)**2
            active = ((abs(mid @ tangent) < .5*(last-first)+h) &
                      (abs(mid @ normal-path.section.offset) < .5*w+h))
            chosen |= active & (count == 2) & (bound > .00023)
    return chosen


def _pattern(patterns, marks, corners):
    pattern = patterns.quad(*(3 if v else 1 for v in marks))
    u, v = pattern.uv.T
    weights = np.stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v), axis=1)
    return pattern.quads, weights, weights @ corners


def _acceptable(quads, points):
    for xy in (points, points.astype(np.float32).astype(float)):
        p = xy[quads]
        edges = np.roll(p, -1, axis=1)-p
        lengths = np.linalg.norm(edges, axis=2)
        jac = cross(edges, np.roll(edges, -1, axis=1))
        if (jac.min() <= 1e-10 or np.any(lengths.max(1) > 7.95*lengths.min(1))
                or np.any(jac < .042*lengths*np.roll(lengths, -1, axis=1))):
            return False
    return True


def _disk_rim(mesh):
    faces = mesh.quads
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    edge, counts = np.unique(np.sort(edges, 1), axis=0, return_counts=True)
    if counts.max() > 2 or len(mesh.xyz)-len(edge)+len(faces) != 1:
        raise ValueError('Refined source blocks do not form one manifold disk')
    return edge[counts == 1]


def _edge_errors(xyz, field, a, b, count, length, jump, first_vertex=0):
    """Sample interior chords, prioritizing those spanning a steep rise.

    Edge endpoints are sorted, so b alone identifies edges incident to a
    vertex added during the preceding pass.
    """
    rise = field.ceiling-field.datum
    errors = np.zeros(len(a))
    ids = np.flatnonzero((count == 2) & (b >= first_vertex))
    if not len(ids) or rise <= 0.:
        return errors
    # Include long level chords too. They can straddle the profile peak.
    score = length[ids] * (1. + 8. * jump[ids] / rise)
    ids = ids[np.argsort(-score, kind='stable')[:4096]]
    q = .5*(xyz[a[ids]]+xyz[b[ids]])
    values = yield from field.evaluate_steps(q[:, :2])
    errors[ids] = np.abs(values - q[:, 2])
    return errors


def _band_marks(xyz, field, a, b, count, length, jump):
    """Look for missed rises on long and steep interior edges of a graded strip."""
    error = yield from _edge_errors(xyz, field, a, b, count, length, jump)
    # Avoid adding strips for ordinary sub-5 mm chord error. Once a
    # significant miss is found, refine the surrounding bends as well.
    if error.size and error.max() > .005:
        return error > min(.0015, .02*(field.ceiling-field.datum))
    return np.zeros(len(a), bool)


def _edges(mesh):
    faces, xyz = mesh.quads, mesh.xyz
    codes = np.sort(np.stack((faces, np.roll(faces, -1, 1)), 2), axis=-1).astype(np.int64)
    unique, idx, count = np.unique((codes[:, :, 0]*len(xyz)+codes[:, :, 1]).ravel(),
                                   return_inverse=True, return_counts=True)
    idx = idx.reshape(-1, 4)
    a, b = unique//len(xyz), unique % len(xyz)
    length = np.linalg.norm(xyz[a, :2]-xyz[b, :2], axis=1)
    jump = abs(xyz[a, 2]-xyz[b, 2])
    return idx, a, b, count, length, jump


def refine_steps(mesh, field, context, group, max_cells, *, band=False, contact_cache=None):
    faces, xyz = mesh.quads, mesh.xyz
    if mesh.uv_layers or len(faces) > min(max_cells, 30000) or len(mesh.seams) != 1:
        raise ValueError('Selective refinement requires one bounded disk before UV mapping')
    h = context.network.settings.spacing
    rise = field.ceiling-field.datum
    idx, a, b, count, length, jump = _edges(mesh)
    if band:
        marked = yield from _band_marks(xyz, field, a, b, count, length, jump)
    else:
        ids = np.flatnonzero((count == 2) & (length > h*1.1) & (jump > rise*.27))
        if len(ids) > 1800:
            ids = ids[np.argsort(-jump[ids]*length[ids], kind='stable')[:1800]]
        marked = yield from _core_steps(mesh, group, context, a, b, count, contact_cache=contact_cache)
        if len(ids):
            q = .5*(xyz[a[ids]]+xyz[b[ids]])
            values = yield from field.evaluate_steps(q[:, :2])
            marked[ids[np.abs(values-q[:, 2]) > .04*rise]] = True

    # Drop a mark on both sides if a local pattern would create poor quads.
    # Recheck affected neighbours before adding any vertices.
    for _ in range(12):
        cells = np.flatnonzero(np.any(marked[idx], 1))
        if len(cells) > 4096:
            raise ValueError('Selective thirds exceed the local refinement budget')
        if not len(cells):
            return mesh
        bad = []
        for j, cell in enumerate(cells):
            if j % 32 == 0:
                yield
            quads, _, positions = _pattern(context.patterns, marked[idx[cell]], xyz[faces[cell], :2])
            if not _acceptable(quads, positions):
                bad.append(cell)
        if not bad:
            break
        marked[idx[bad]] = False
    else:
        raise ValueError('No conforming selection of well-shaped thirds')

    return (yield from _replace_steps(mesh, field, context.patterns, max_cells, idx, marked, cells))


def _replace_steps(mesh, field, patterns, max_cells, idx, marked, cells):
    """Insert paired third points once for both incident faces."""
    faces, xyz = mesh.quads, mesh.xyz
    pool, more, replacements = {}, [], []
    total = len(faces)-len(cells)
    for j, cell in enumerate(cells):
        if j % 32 == 0:
            yield
        row = faces[cell]
        quads, weights, positions = _pattern(patterns, marked[idx[cell]], xyz[row, :2])
        total += len(quads)
        if total > max_cells:
            raise ValueError('Selective thirds exceed the junction cell budget')
        vertices = []
        for pt, w in zip(positions, weights):
            keep = np.flatnonzero(w > 1e-10)
            if len(keep) == 1:
                k = row[keep[0]]
            elif len(keep) == 2:
                # The nearer endpoint distinguishes the two thirds regardless
                # of the direction in which the adjacent face walks the edge.
                first, last = sorted(row[keep])
                key = first, last, row[np.argmax(w)]
                if key not in pool:
                    pool[key] = len(xyz)+len(more)
                    more.append(pt)
                k = pool[key]
            else:
                k = len(xyz)+len(more)
                more.append(pt)
            vertices.append(k)
        replacements.append(np.asarray(vertices)[quads])
    new_faces = np.vstack((np.delete(faces, cells, 0), *replacements))
    points = np.asarray(more)
    heights = yield from field.evaluate_steps(points)
    result = Mesh(np.vstack((xyz, np.column_stack((points, heights)))), new_faces,
                  mesh.material, dict(mesh.seams))
    result.validate()
    if not np.array_equal(_disk_rim(mesh), _disk_rim(result)):
        raise ValueError('Selective thirds changed the outer boundary')
    if not _acceptable(np.vstack(replacements), result.xyz[:, :2]):
        raise ValueError('Selective thirds lost quality after welding')
    return result
