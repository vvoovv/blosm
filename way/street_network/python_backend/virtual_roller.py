"""Experimental fixed-XY junction heights. Only called by numerical experiments.

No import provider selects this solver. A rejected trial leaves the reference
chart untouched. Physical heights are independent of display exaggeration.
"""
from dataclasses import dataclass
import heapq
import numpy as np

from .conditions import ProfileEdge
from .drainage import BoundaryDrainage
from .entrance_height_recovery import entrance_slabs
from .mesh import cross
from .profiles import Crown
from .publication_slopes import PublicationSlopeGuard
from .slope_projection import corner_matrices, face_colors


class RollerRejected(ValueError):
    """The experiment could not qualify this layout within its work limits."""


def crown_tensor(profile, width, transverse):
    """Three entries of minus the transverse Hessian in physical metres."""
    x, y = transverse
    k = 8. * profile.rise / (width * (1. + abs(profile.half))) ** 2
    return k * np.array([x*x, x*y, y*y])


def quadratic(delta, tensor):
    x, y = delta[..., 0], delta[..., 1]
    return (x*x*tensor[..., 0] + 2*x*y*tensor[..., 1] + y*y*tensor[..., 2])


class PavementGraph:
    """Only real pavement edges are neighbors, including at a hole."""

    def __init__(self, mesh, rim):
        self.xy = xy = mesh.xyz[:, :2]
        n = len(xy)
        q = mesh.quads
        i = q.ravel()
        j = np.roll(q, -1, axis=1).ravel()
        k = np.roll(q, 1, axis=1).ravel()
        a, b = xy[j]-xy[i], xy[k]-xy[i]
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        sine = cross(a, b)
        if np.any(sine <= 1e-12):
            raise RollerRejected('Nonpositive or singular quad corner')
        dot = (a*b).sum(axis=1)
        # Stable half angle even for nearly straight corners.
        half = np.where(dot >= 0., sine / (la*lb + abs(dot)), (la*lb - dot) / sine)
        # Accumulate the two corner contributions to each directed edge.
        keys, inverse, counts = np.unique(
            i.astype(np.int64).repeat(2)*n + np.column_stack((j,k)).ravel(),
            return_inverse=True, return_counts=True)
        self.src, self.dst = (keys//n).astype(np.int32), (keys%n).astype(np.int32)
        src, dst = self.src, self.dst
        boundary = np.bincount(src[counts == 1], minlength=n)
        if np.any(counts > 2) or not np.array_equal(boundary, 2*rim):
            raise RollerRejected('Physical rim and mesh incidence disagree')
        self.offset = np.r_[0, np.cumsum(np.bincount(src, minlength=n))]
        if np.any(np.diff(self.offset) == 0):
            raise RollerRejected('Unused pavement vertex')
        self.delta = xy[dst] - xy[src]
        self.length = np.linalg.norm(self.delta, axis=1)
        w = np.bincount(inverse, half.repeat(2)) / self.length
        self.p = w / np.bincount(src, w)[src]
        self.rim = rim
        moment = np.column_stack([self.reduce(d) for d in self.delta.T])
        if (not np.isfinite(self.p).all() or np.any(self.p <= 0.) or
                np.any(np.linalg.norm(moment[~rim], axis=1) > 1e-9)):
            raise RollerRejected('Invalid mean value coordinates')

    def reduce(self, edge_values):
        return np.bincount(self.src, self.p * edge_values, minlength=len(self.xy))

    def average(self, values):
        return self.reduce(values[self.dst])

    def lift(self, tensor):
        return .5 * self.reduce(quadratic(self.delta, tensor[self.src]))

    def nearest_steps(self, seeds):
        distance = np.full(len(self.xy), np.inf)
        owner = np.full(len(self.xy), -1, dtype=int)
        roots = np.flatnonzero(seeds)
        owner[roots], distance[roots] = roots, 0.
        queue = [(0., int(i), int(i)) for i in roots]
        popped = 0
        while queue:
            popped += 1
            if popped % 512 == 0:
                yield
            d, root, i = heapq.heappop(queue)
            if (d, root) != (distance[i], owner[i]):
                continue
            for edge in range(self.offset[i], self.offset[i+1]):
                j = self.dst[edge]
                trial = d + self.length[edge]
                if (trial, root) < (distance[j], owner[j]):
                    distance[j], owner[j] = trial, root
                    heapq.heappush(queue, (trial, root, int(j)))
        return distance, owner


def _guidance_steps(graph, mesh, refs, conditions):
    """Accumulate one-sided first-row estimates on incident pavement faces."""
    n = len(mesh.xyz)
    total, weight, reach = np.zeros((3, n))
    tensor = np.zeros((n, 3))
    q = mesh.quads
    for side in range(4):
        starts, ends = q[:, side], q[:, (side+1)%4]
        hits = np.flatnonzero(graph.rim[starts] & graph.rim[ends])
        for batch, face in enumerate(hits):
            if batch % 128 == 0:
                yield
            u, v = starts[face], ends[face]
            first, last = refs[u], refs[v]
            if first.loop != last.loop:
                continue
            boundary = conditions[first.loop]
            # Chart refs at knots may belong to either incident source edge.
            length = len(boundary.xy)
            start = (first.edge + first.fraction) % length
            end = (last.edge + last.fraction) % length
            span = (end - start) % length
            if span <= 0. or start % 1. + span > 1. + 1e-8:
                continue
            index = int(start)
            rule = boundary.rules[index]
            delta = graph.xy[v] - graph.xy[u]
            width = np.linalg.norm(delta)
            direction = delta / width
            curvature = np.zeros(3)
            if isinstance(rule, ProfileEdge) and isinstance(rule.approach.profile, Crown):
                w = rule.approach.width
                curvature = crown_tensor(rule.approach.profile, w, direction)
                for node in (u, v):
                    if w > reach[node]:
                        reach[node] = w
                        tensor[node] = curvature
            for node in q[face]:
                if graph.rim[node]:
                    continue
                t = np.clip((graph.xy[node]-graph.xy[u]) @ direction / width, 0., 1.)
                point, h, g = boundary.edge_samples(index, min(1., start % 1. + t*span))
                d = graph.xy[node] - point
                total[node] += width * (h + g @ d - .5 * quadratic(d, curvature))
                weight[node] += width
    seeds = reach > 0.
    if seeds.any():
        distances, owner = yield from graph.nearest_steps(seeds)
        valid = owner >= 0
        source = owner[valid]
        t = np.minimum(1., distances[valid]/reach[source])
        tensor[valid] = tensor[source] * (1.-t**3*(10.-15.*t+6.*t*t))[:, None]
        for _ in range(2):
            blended = np.column_stack([graph.average(values) for values in tensor.T])
            tensor[~seeds] = blended[~seeds]
    mask = weight > 0.
    total[mask] /= weight[mask]
    return total, mask, tensor

def _correct_steps(mesh, locked, rows, limit, low, high, sweeps):
    """Only project currently failing rows. Success requires a full rescan."""
    z = mesh.xyz[:, 2]
    faces = mesh.quads
    matrices = corner_matrices(mesh)
    for it in range(sweeps + 1):
        gradient = np.einsum('fcij,fj->fci', matrices, z[faces]-low)
        bad = np.argwhere(np.linalg.norm(gradient, axis=2) > limit + 1e-9)
        values = (z[rows.vertices]*rows.coefficients).sum(axis=1)
        wrong = np.flatnonzero(abs(values) > rows.limits + 1e-9)
        if not len(bad) and not len(wrong):
            return it
        if it == sweeps:
            raise RollerRejected(f'Correction budget reached with {len(bad)} corners and {len(wrong)} joins')
        if len(wrong):
            for batch in face_colors(rows.vertices[wrong], locked, 64):
                ids = wrong[batch]
                nodes = rows.vertices[ids]
                a = rows.coefficients[ids]
                free = ~locked[nodes]
                v = (z[nodes]*a).sum(axis=1)
                error = np.clip(v, -rows.limits[ids], rows.limits[ids])-v
                norm = (a*a*free).sum(axis=1)
                if np.any(norm <= 1e-24):
                    raise RollerRejected('Locked entrance row')
                change = a * (error/norm)[:, None]
                z[nodes[free]] += change[free]
        if len(bad):
            for batch in face_colors(faces[bad[:, 0]], locked, 64):
                fi, ci = bad[batch].T
                nodes = faces[fi]
                g = matrices[fi, ci]
                free = ~locked[nodes]
                a = g * free[:, None, :]
                gradient = np.einsum('nij,nj->ni', g, z[nodes]-low)
                inverse = np.linalg.pinv(a, rcond=1e-6)
                height = np.einsum('nij,nj->ni', inverse, gradient)
                movable = np.einsum('nij,nj->ni', a, height)
                radius2 = limit**2 - ((gradient-movable)**2).sum(axis=1)
                if np.any(radius2 < -1e-12):
                    raise RollerRejected('Locked slope exceeds physical limit')
                # Reserve some movable slope for neighboring corrections and
                # float32 storage. The fixed component cannot be reduced.
                ratio = .97*np.sqrt(np.maximum(radius2, 0.))/np.maximum(np.linalg.norm(movable, axis=1), 1e-20)
                change = height * np.minimum(0., ratio-1.)[:, None]
                z[nodes[free]] += change[free]
        z[~locked] = np.clip(z[~locked], low, high)
        yield


@dataclass
class RollerTrial:
    mesh: object
    corrections: int
    drainage_repairs: int


def trial_steps(builder, chart, context, *, sweeps=10):
    """Return a physical candidate for comparison only, never a published product."""
    if type(sweeps) is not int or not 1 <= sweeps <= 20:
        raise ValueError('Expected 1 to 20 smoothing sweeps')
    group = chart.partition.group
    refs = chart.boundary_refs
    cap = builder.max_cells - sum(len(h.mesh.quads) for h in chart.holes.values())
    if not 0 < len(chart.mesh.quads) <= cap:
        raise RollerRejected('Pavement exceeds the existing cell budget')
    mesh = chart.mesh.with_positions(chart.mesh.xyz.copy())
    mesh.validate()
    conditions, _, limit = yield from builder.boundary_condition_steps(group, context)
    low, high = conditions[0].datum, conditions[0].ceiling
    if any(abs(b.datum-low) > 1e-8 or abs(b.ceiling-high) > 1e-8 for b in conditions):
        raise RollerRejected('Inconsistent elevation envelope')
    rim = np.zeros(len(mesh.xyz), bool)
    gradients = np.zeros_like(mesh.xyz[:, :2])
    for index, (node, ref) in enumerate(refs.items()):
        if index % 128 == 0:
            yield
        xy, h, gradients[node] = conditions[ref.loop].edge_samples(ref.edge, ref.fraction)
        if np.linalg.norm(mesh.xyz[node, :2]-xy) > 1e-7:
            raise RollerRejected('Boundary sample does not match the layout')
        mesh.xyz[node, 2] = h
        rim[node] = True
    graph = PavementGraph(mesh, rim)
    guide, collar, tensor = yield from _guidance_steps(graph, mesh, refs, conditions)
    _, origin = yield from graph.nearest_steps(rim)
    if np.any(origin < 0):
        raise RollerRejected('Pavement component has no rim')
    z = mesh.xyz[:, 2]
    # A low curb can be the closest seed across an entire road. Continue
    # its inward slope rather than carrying zero out to the road center.
    h = z[origin]
    rise = np.einsum('ij,ij->i', gradients[origin], graph.xy-graph.xy[origin])
    room = np.where(rise >= 0., high-h, h-low)
    z[:] = h + room*np.tanh(np.divide(rise, room, out=np.zeros_like(h), where=room > 1e-14))
    guide = np.clip(guide, low, high)
    z[collar] = guide[collar]
    locked = rim.copy()
    body = None
    if builder.source_heights and getattr(group.physical_layout, 'source_cycle_full_width_proof', None) is not None:
        from .source_body_heights import prepare_steps
        from .source_body_references import BodyGuideLimits
        from .junction_bank_transitions import certify_body_domains
        body = yield from prepare_steps(context, group, mesh, refs,
                                      limits=BodyGuideLimits(maximum_mesh_cells=min(50000, cap)))
        certify_body_domains(body, conditions)
        z[:] = body.seed.xyz[:, 2]
        locked[body.core_nodes] = True
        z[body.core_nodes] = body.core_targets
    prescribed = z[locked].copy()
    lift = graph.lift(tensor)
    for _ in range(sweeps):
        target = graph.average(z) + lift
        target[collar] = .5 * (target[collar] + guide[collar])
        z[~locked] = np.clip(.3*z[~locked] + .7*target[~locked], low, high)
        yield
    rows = entrance_slabs(mesh, rim, conditions, builder.maximum_join_slope, at_corners=False)
    drain = BoundaryDrainage(max_cells=cap)
    corrections = 0
    for repairs in range(3):
        corrections += yield from _correct_steps(mesh, locked, rows, limit, low, high, 8-corrections)
        filled, report = drain.fill(mesh, rim)
        if report['maximum_fill'] <= 1e-6:
            break
        if repairs == 2:
            raise RollerRejected('Pavement still has trapped basins')
        if np.any(filled[locked] > z[locked]):
            filled, _ = drain.fill_preserving(mesh, rim, locked)
        z[~locked] = filled[~locked]
        yield
    if (not np.isfinite(z).all() or z.min() < low-1e-8 or z.max() > high+1e-8
            or not np.array_equal(z[locked], prescribed)):
        raise RollerRejected('Invalid height or displaced fixed sample')
    if body is not None:
        body.assert_unchanged(mesh)
        if body.height_slabs is not None and body.height_slabs.violation(z) > 1e-8:
            raise RollerRejected('Source body targets changed')
    joins = builder.projection_checks(mesh, rim, conditions)
    if joins['isolated_interior_minima'] or joins['maximum_entrance_longitudinal_slope'] > builder.maximum_join_slope:
        raise RollerRejected('Physical entrance or minimum check failed')
    if mesh.quad_slopes().max() > limit + 1e-8:
        raise RollerRejected('Physical slope check failed')
    ex = context.network.settings.exaggeration
    if ex:
        stored = PublicationSlopeGuard.physical_buffer(mesh, low, ex)
        stored.validate()
        if stored.quad_slopes().max() > limit + PublicationSlopeGuard.tolerance:
            raise RollerRejected('Stored slope check failed')
    return RollerTrial(mesh, corrections, repairs)
