"""Experimental compact direct quads for one certified compound exterior.

Only the planar construction is replaced. A returned chart is still input to
the surface builder, including source widths, profiles, projection, drainage,
publication and product checks. A rejected chart carries no feasibility claim.
"""
from dataclasses import replace
import numpy as np

from .compounds import rim_label
from .direct_quad_layout import _PATCH
from .four_side_charts import FourSidedQuadChart, quality
from .mesh import Assembler, Mesh, cross, publication_coordinates
from .partition import CompoundChartResult, CompoundPartitioner
from .quad_charts import LayeredQuadChart
from .quad_rotations import _metrics, _PAIRS
from .quality_correction import QuadShapeCorrection
from .reflex_cuts import ReflexCurbCuts
from .sampling import AnalyticalBoundarySampler, CertifiedCurbSampler


# Bounds for a speculative disk. The normal builder retains its own limits.
_MAX_CELLS = 8192
_MAX_LEAVES = 48
_MAX_RIM = 2048


class _StableIntervals(CertifiedCurbSampler):
    @staticmethod
    def parity_interval(points):
        # Resolve sub-nanometre length ties in source parameter order.
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return int(np.flatnonzero(lengths >= lengths.max() - 1.e-9)[0])


class _ReturnCuts(ReflexCurbCuts):
    def ray_indices(self, turns, spans):
        """Ignore one straight subdivision inside an otherwise concave run."""
        vertices = np.flatnonzero(turns < -1.e-6)
        if not len(vertices):
            return
        gap = np.diff(np.r_[vertices, vertices[0] + len(turns)])
        straight = abs(turns[(vertices + 1) % len(turns)]) <= 1.e-6
        joined = (gap == 1) | ((gap == 2) & straight)
        if joined[-1]:
            if joined.all():
                raise ValueError('No exterior break between concave curb runs')
            offset = -int(np.flatnonzero(~joined)[0]) - 1
            vertices, joined = np.roll(vertices, offset), np.roll(joined, offset)
        for run in np.split(vertices, np.flatnonzero(~joined[:-1]) + 1):
            accumulated = np.cumsum(-turns[run])
            total = accumulated[-1]
            if total < self.minimum_turn:
                continue
            # A return by a single physical owner gets two fans. Several
            # adjacent, individually modest bends share a single cut.
            by_owner = {}
            for i in run:
                key = spans[i].owner
                by_owner[key] = by_owner.get(key, 0.) - turns[i]
            count = 2 if max(by_owner.values()) >= 2. * self.minimum_turn else 1
            for j in range(count):
                target = (j + .5) * total / count
                yield int(run[np.searchsorted(accumulated, target - 1.e-9)])


def _anchor(group):
    """Choose a cyclic origin by source identity, and carry the spans with it."""
    loop, = group.loops
    sources = {p.region.owner: p for p in group.footprints}

    def key(i):
        span = loop.spans[i]
        label = rim_label(span, sources)
        return span.owner.text(), label.kind, label.index, label.first

    at = min(range(len(loop.spans)), key=key)
    if not at:
        return group
    xy = np.roll(loop.xy, -at, axis=0)
    xy.flags.writeable = False
    spans = loop.spans[at:] + loop.spans[:at]
    return replace(group, loops=(replace(loop, xy=xy, spans=spans),))


def _leaf_steps(parent, block, xy, remaining):
    """Try a few cached four-sided templates where radial rows would be long."""
    h = parent.spacing
    if remaining < max(4, len(xy)//2 - 1):
        raise ValueError('Compact block exceeds the remaining cell budget')
    if block.area >= 256. * h**2:
        chart = FourSidedQuadChart(parent.patterns, max_cells=remaining, max_candidates=5)
        options = yield from chart.corners_steps(xy)
        best = None
        for index, (_, corners) in enumerate(options[:chart.max_candidates]):
            yield
            try:
                mesh, sides = chart.map(xy, corners)
                report = quality(mesh)
            except ValueError:
                continue
            if (report['maximum_edge_ratio'] >= 40. or report['minimum_corner_sine'] <= .002
                    or len(mesh.quads) > max(1.6 * block.area / h**2, 2 * len(xy))):
                continue
            points = mesh.xyz[mesh.quads, :2]
            length2 = np.sum((np.roll(points, -1, axis=1) - points)**2, axis=2) / h**2
            # Avoid a large, under-sampled patch hidden by many tiny faces.
            score = round(float(np.sum(length2**2) / len(points)), 5)
            if best is None or score < best[0]:
                best = (score, mesh, dict(pattern='four_sided', sides=sides, candidate=index))
        if best is not None:
            return best[1], best[2]
    return (yield from _radial_steps(parent, block, xy, remaining))


def _radial_steps(parent, block, xy, remaining):
    h = parent.spacing
    if remaining < max(4, len(xy)//2 - 1):
        raise ValueError('Compact radial block exceeds the remaining cell budget')
    # The median affects only internal layer depth. The external samples and
    # every shared seam were sampled using the requested physical resolution.
    chart = LayeredQuadChart(parent.patterns, spacing=1.25*h, median_inset=4./3.,
                             max_layers=48, max_cells=remaining, quality_iterations=0)
    result = yield from chart.build_steps(xy, require_quality=False)
    return result.mesh, dict(pattern='radial', layers=result.metadata['layers'])


def _protect_rim(mesh, limit):
    """Give almost straight, fixed three-point corners an interior edge."""
    xy = mesh.xyz[mesh.quads, :2]
    edges = np.roll(xy, -1, axis=1) - xy
    lengths = np.linalg.norm(edges, axis=2)
    sine = cross(edges, np.roll(edges, -1, axis=1)) / (lengths * np.roll(lengths, -1, axis=1))
    fixed = np.zeros(len(mesh.xyz), dtype=bool)
    for rim in mesh.seams.values():
        fixed[rim] = True
    at = fixed[mesh.quads]
    triple = at & np.roll(at, -1, axis=1) & np.roll(at, -2, axis=1)
    ids = np.flatnonzero(((sine < .22) & triple).any(axis=1))
    if not len(ids):
        return mesh, 0
    if len(ids) > 16 or len(mesh.quads) + 4*len(ids) > limit:
        raise ValueError('Too many fixed exterior corners for local inset')
    parents = mesh.quads[ids]
    points = mesh.xyz[parents]
    # A homothetic inset about the centroid of each strictly convex parent
    # gives a positive core and four trapezoids without splitting any edge.
    interior = .5 * (points + points.mean(axis=1, keepdims=True))
    indices = np.arange(len(mesh.xyz), len(mesh.xyz)+4*len(ids), dtype=np.int32).reshape(-1, 4)
    patch = np.column_stack((parents, indices))[:, _PATCH]
    faces = np.vstack((np.delete(mesh.quads, ids, axis=0), patch.reshape(-1, 4)))
    result = Mesh(np.vstack((mesh.xyz, interior.reshape(-1, 3))), faces, mesh.material, dict(mesh.seams))
    result.validate()
    return result, len(ids)


def _distribute_steps(mesh, spacing):
    """Two-dimensional block Newton steps on planar shape and edge length.

    Complex numbers represent XY vectors. For a corner A,B,C let e=B-A,
    f=C-B, J=cross(e,f), N=|e|^2+|f|^2, q=N/J. Each corner contributes
    q^2/2 and each oriented edge contributes penalty*|e|^4/4. The diagonal
    Hessian blocks are 2x2 matrices. A symmetric block multiplying v is
    represented by t*v + d*conjugate(v), where t is half the trace and
    d=(Hxx-Hyy)/2+i*Hxy. Interior seams are free only after assembly.
    """
    faces = mesh.quads
    left = np.roll(faces, 1, axis=1).ravel().astype(np.intp)
    middle = faces.ravel().astype(np.intp)
    right = np.roll(faces, -1, axis=1).ravel().astype(np.intp)
    z = mesh.xyz[:, 0] + 1j * mesh.xyz[:, 1]
    penalty = 1.2 / spacing**4

    def scatter(ids, values):
        return np.bincount(ids, weights=values, minlength=len(z))

    def evaluate(points):
        center = points[middle]
        e, f = center - points[left], points[right] - center
        jac = (e.conj() * f).imag
        if jac.min() <= 1.e-10:
            return np.inf, None
        length2 = (e.conj() * e).real
        q = (length2 + (f.conj() * f).real) / jac
        value = .5 * np.sum(q*q) + .25 * penalty * np.sum(length2**2)
        return value, (e, f, jac, q, length2)

    value, data = evaluate(z)
    if not np.isfinite(value):
        raise ValueError('Compact layout requires a positive planar seed')
    previous, steps = 0., 0
    for _ in range(18):
        yield
        e, f, jac, q, length2 = data
        grad, trace, delta = np.zeros_like(z), np.zeros(len(z)), np.zeros_like(z)
        # J is affine in each vertex separately. Therefore
        # dq=(dN-q*dJ)/J and Hq=(k*I-dJ*dq.T-dq*dJ.T)/J.
        for ids, dj, dn, k in ((left, 1j*f, -2.*e, 2.),
                               (middle, -1j*(e+f), 2.*(e-f), 4.),
                               (right, 1j*e, 2.*f, 2.)):
            g = (dn - q*dj) / jac
            t = (k - (dj.conj()*g).real) / jac
            d = -(dj*g) / jac
            trace += scatter(ids, t*q + .5*(g.conj()*g).real)
            block = d*q + .5*g*g
            delta.real += scatter(ids, block.real)
            delta.imag += scatter(ids, block.imag)
            grad.real += scatter(ids, g.real*q)
            grad.imag += scatter(ids, g.imag*q)

        stretch, block = penalty*e*length2, penalty*e*e
        for ids, sign in ((left, -1.), (middle, 1.)):
            grad.real += sign*scatter(ids, stretch.real)
            grad.imag += sign*scatter(ids, stretch.imag)
            trace += scatter(ids, 2.*penalty*length2)
            delta.real += scatter(ids, block.real)
            delta.imag += scatter(ids, block.imag)
        determinant = trace**2 - (delta.conj()*delta).real
        if np.any(trace <= 0.) or not np.isfinite(determinant).all():
            raise ValueError('Invalid compact vertex curvature')
        direction = (delta*grad.conj() - trace*grad) / np.maximum(determinant, 1.e-8*trace**2)
        for rim in mesh.seams.values():
            direction[rim] = 0.
        for trial in range(10):
            if trial:
                yield
            proposal = z + (.86 * 2.**-trial)*direction
            if not trial:
                proposal += .8*previous
            cost, state = evaluate(proposal)
            if cost < value:
                previous = proposal - z if not trial else 0.
                z, value, data = proposal, cost, state
                steps += 1
                break
        else:
            break
    xyz = mesh.xyz.copy()
    xyz[:, 0], xyz[:, 1] = z.real, z.imag
    return mesh.with_positions(xyz), steps


def _rotate_pairs(mesh):
    """One simultaneous pass on disjoint pairs, preserving their six edges."""
    faces, xy = mesh.quads, mesh.xyz[:, :2]
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    keys = np.sort(edges, axis=1).astype(np.int64) @ np.array((len(xy), 1))
    order = np.argsort(keys, kind='stable')
    shared = keys[order[1:]] == keys[order[:-1]]
    first, last = order[:-1][shared], order[1:][shared]
    if np.any(shared[:-1] & shared[1:]) or not np.array_equal(edges[first], edges[last, ::-1]):
        raise ValueError('Invalid shared edges in compact layout')
    _, ratios, energy = _metrics(xy, faces)
    pairs = np.column_stack((first//4, last//4))
    active = energy[pairs].max(axis=1) > 15.
    first, last, pairs = first[active], last[active], pairs[active]
    if not len(first):
        return mesh, 0
    a = faces[first[:, None]//4, (first[:, None] + np.arange(4)) % 4]
    b = faces[last[:, None]//4, (last[:, None] + np.arange(4)) % 4]
    ring = np.column_stack((a[:, 0], b[:, 2], b[:, 3], a[:, 1], a[:, 2], a[:, 3]))
    distinct = np.all(np.diff(np.sort(ring, axis=1), axis=1) != 0, axis=1)
    alternatives = ring[:, _PAIRS]
    jac, shape, cost = _metrics(xy, alternatives)
    before, after = energy[pairs].sum(axis=1)[:, None], cost.sum(axis=2)
    cap = np.maximum(7., ratios[pairs].max(axis=1)[:, None] * 1.05)
    eligible = (distinct[:, None] & (jac.min(axis=2) > 1.e-10) &
                (after < before*.95) & (shape.max(axis=2) < cap))
    rows, choices = np.nonzero(eligible)
    rank = np.argsort(np.round(after[rows, choices] / before[rows, 0], 7), kind='stable')
    result, used = faces.copy(), set()
    for at in rank:
        row = rows[at]
        i, j = pairs[row]
        if i in used or j in used:
            continue
        result[[i, j]] = alternatives[row, choices[at]]
        used.update((i, j))
    return Mesh(mesh.xyz, result, mesh.material, dict(mesh.seams)), len(used)//2


def _check_disk(mesh, boundary, limit):
    _check_region(mesh, (boundary,), limit)


def _check_region(mesh, boundaries, limit):
    """Match the oriented edges, Euler characteristic and area of every loop."""
    n = len(mesh.xyz)
    if (len(mesh.quads) > limit or set(mesh.seams) != set(range(len(boundaries)))
            or any(not np.array_equal(mesh.xyz[mesh.seams[i], :2], xy)
                   for i, xy in enumerate(boundaries))):
        raise ValueError('Compact layout changed a physical vertex or exceeded its budget')
    # Exterior is CCW and holes are CW. Reverse each loop independently.
    faces = mesh.quads.astype(np.int64)
    rim = np.concatenate(list(mesh.seams.values()))
    reverse = np.concatenate([np.roll(ids, -1) for ids in mesh.seams.values()])
    start = np.r_[faces.ravel(), reverse]
    end = np.r_[np.roll(faces, -1, axis=1).ravel(), rim]
    keys = np.sort(n*start + end)
    chi = 2 - len(boundaries)
    if (len(keys) != 2*(n + len(faces) - chi) or np.any(keys[1:] == keys[:-1])
            or not np.array_equal(keys, np.sort(n*end + start))
            or len(np.unique(start)) != n or len(np.unique(rim)) != len(rim)):
        raise ValueError('Compact cells do not form a conforming region')
    from .regions import signed_area
    expected = sum(signed_area(xy) for xy in boundaries)
    p = mesh.xyz[faces, :2]
    actual = .5 * cross(p[:, 2]-p[:, 0], p[:, 3]-p[:, 1]).sum()
    if abs(expected - actual) > max(1.e-7, 1.e-10*expected):
        raise ValueError('Compact chart does not cover its physical area')


def _assemble_steps(parent, part, limit, *, radial_only=False, build_leaf=None):
    samples = part.sample(parent.spacing)
    if sum(len(rim)//2 - 1 for rim in samples.rims) > limit:
        raise ValueError('Compact rims exceed the cell budget')
    assembled, reports, total = Assembler(), [], 0
    if build_leaf is None:
        build_leaf = _radial_steps if radial_only else _leaf_steps
    for i, (block, rim) in enumerate(zip(part.blocks, samples.rims)):
        yield
        mesh, details = yield from build_leaf(parent, block, samples.xy[list(rim)], limit - total)
        total += len(mesh.quads)
        if total > limit:
            raise ValueError('Compact layout exceeds its cell budget')
        keys = [('partition', int(node)) for node in rim]
        keys.extend(('block', i, j) for j in range(len(rim), len(mesh.xyz)))
        assembled.add(mesh.xyz, mesh.quads, keys)
        reports.append(dict(details, quads=len(mesh.quads), owners=[k.text() for k in block.owners]))
    seed = assembled.mesh()
    seed.seams = {i: np.array([assembled.lookup['partition', int(node)] for node in loop],
                              dtype=np.int32) for i, loop in enumerate(samples.boundary_loops)}
    refs = {assembled.lookup['partition', int(node)]: ref for node, ref in samples.boundary_refs.items()}
    if set(refs) != set(np.concatenate(list(seed.seams.values()))):
        raise ValueError('Incomplete boundary references on compact chart')
    boundaries = tuple(samples.xy[list(loop)] for loop in samples.boundary_loops)
    yield
    seed.validate()
    _check_region(seed, boundaries, limit)
    return seed, samples, refs, boundaries, reports


def fan_eligible(group, spacing, *, reflex, dense_pair=False):
    """Cost filter for an already width-certified single exterior."""
    loop = group.loops[0]
    if not 4 <= len(loop.xy) <= _MAX_RIM:
        return False
    if loop.area < 256.*spacing**2:
        # A dense rim with abrupt changes can dominate the cost of grading
        # even when the enclosed area is modest.
        if not dense_pair or len(loop.xy) < 256 or loop.area <= 0.:
            return False
        reflex = True
    xy = np.asarray(loop.xy)
    lengths = np.linalg.norm(np.roll(xy, -1, axis=0)-xy, axis=1)
    # Sub-resolution contacts frequently collapse after Blender storage.
    if lengths.min() <= max(1e-12, 4.*np.max(abs(np.spacing(xy.astype(np.float32))))):
        return False
    if reflex:
        relative = lengths / np.roll(lengths, 1)
        return max(relative.max(), 1./relative.min()) > 16.
    return True


def compact_fan_steps(parent, group, context, previous, *, repair_budget, angular=False):
    """Join direct radial rows before fitting, freeing the partition seams."""
    from . import compact_island, island_quad_charts
    from .local_quad_grading import _bad

    h = parent.spacing
    limit = min(_MAX_CELLS, parent.max_cells)
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
                                        spacing=h, max_samples=_MAX_RIM)
    sampled = yield from sampler.build_steps(group)
    if angular:
        from .angular_fans import cuts_steps
        cuts = yield from cuts_steps(sampled, h)
        part = yield from parent.partitioner.build_steps(sampled, context, prepared_cuts=cuts)
        if group.claims:
            from .source_strip_containment import certify_steps
            proof = yield from certify_steps(context, part.group, {c.section_id for c in group.claims})
        else:
            from .cycle_dimensional_retry import certify_layout_steps
            proof = yield from certify_layout_steps(context, part.group, ())
    else:
        part = yield from parent.partitioner.build_steps(sampled, context)
    if len(part.blocks) > _MAX_LEAVES or len(sampled.loops) != 1:
        raise ValueError('Compact fan requires a bounded disk partition')
    mesh, samples, refs, rims, reports = yield from _assemble_steps(parent, part, limit, radial_only=True)
    passes = []
    for i in range(6):
        mesh, steps = yield from _distribute_steps(mesh, h)
        mesh, rotations = _rotate_pairs(mesh)
        bad = _bad(mesh.xyz[:, :2], mesh.quads, ratio=7.85, sine=.045)
        passes.append(dict(steps=steps, rotations=rotations, marked=int(bad.sum())))
        yield
        if not bad.any() or (i and bad.sum() <= 5):
            break
    mesh, fit = yield from compact_island._fit_steps(mesh, limit, repair_budget, retry_ring=True)
    mesh, split = yield from compact_island._split_steps(mesh, parent.patterns, h, limit)
    if not island_quad_charts._qualified(island_quad_charts._shape(mesh)):
        mesh, split['fit'] = yield from compact_island._fit_steps(mesh, limit, repair_budget, retry_ring=True)
    _check_region(mesh, rims, limit)
    physical, stored = island_quad_charts._shape(mesh)
    recovery = dict(policy='COMPACT_FAN', stored_quality=stored, cell_budget=limit,
                    previous_chart_failures=previous, all_direct_quads=True)
    metadata = dict(planar_only=True, members=[k.text() for k in group.members],
                    blocks=reports, quality=physical, total_quads=len(mesh.quads),
                    holes=0, area_error=part.area_error, initial_chart_failures=[],
                    chart_policy='CompactFan', fixed_rim_compound_recovery=recovery,
                    source_width_visibility=getattr(parent.partitioner.policy, 'visibility_source_proof', None),
                    compact_layout=dict(passes=passes, fit=fit, split=split))
    if angular:
        metadata.update(angular_cuts=len(cuts), source_width_visibility=proof)
    return CompoundChartResult(mesh, {}, part, samples, refs, metadata)


def eligible(group, spacing):
    """Only large, single-rim compounds already admitted by the reflex selector."""
    return (group.physical_layout is not None and bool(group.claims) and len(group.members) > 1
            and len(group.loops) == 1 and not group.loops[0].hole
            and 4 <= len(group.loops[0].xy) <= _MAX_RIM
            and group.loops[0].area >= 256. * spacing**2)


def compact_reflex_steps(parent, group, context, previous, *, repair_budget=None):
    """Numerical candidate with the same signature as the other policies."""
    if (group.physical_layout is None or not group.claims or len(group.members) < 2
            or len(group.loops) != 1 or group.loops[0].hole
            or not 4 <= len(group.loops[0].xy) <= _MAX_RIM
            or parent.max_cells < 4):
        raise ValueError('Compact layout requires a bounded, prepared single exterior')
    spacing = parent.spacing
    limit = min(_MAX_CELLS, parent.max_cells)
    tolerance = context.network.settings.curve_tolerance
    sampler = AnalyticalBoundarySampler(tolerance=tolerance, spacing=spacing, max_samples=_MAX_RIM)
    sampler.curves = _StableIntervals(tolerance, spacing, _MAX_RIM)
    sampled = _anchor((yield from sampler.build_steps(group)))
    yield
    partitioner = CompoundPartitioner(policy=_ReturnCuts(), require_visibility=False)
    part = yield from partitioner.build_steps(sampled, context)
    if len(part.blocks) > _MAX_LEAVES:
        raise ValueError('Compact layout exceeds the block budget')
    seed, samples, refs, (boundary,), reports = yield from _assemble_steps(parent, part, limit)
    seed, insets = _protect_rim(seed, limit)
    first, before = yield from _distribute_steps(seed, spacing)
    rotated, changes = _rotate_pairs(first)
    yield
    fitted, after = yield from _distribute_steps(rotated, spacing)
    # Aim well inside the production limits. Decline a poor chart early.
    adjust = QuadShapeCorrection(max_cells=limit, max_iterations=40, maximum_ratio=7.5,
                                 target_ratio=7., minimum_sine=.24, target_sine=.315)
    fitted, correction = yield from adjust.improve_steps(fitted)
    _check_disk(fitted, boundary, limit)
    physical = quality(fitted)
    stored = quality(fitted.with_positions(publication_coordinates(fitted.xyz, 1., physical=True)))
    if not all(adjust.qualified(q) for q in (physical, stored)):
        raise ValueError('Compact layout misses the physical or stored shape target')
    proposal = dict(previous_chart_failures=previous, policy='COMPACT_REFLEX',
                    source_claims=[claim.section_id for claim in group.claims],
                    stored_quality=stored, cell_budget=limit, all_direct_quads=True)
    metadata = dict(planar_only=True, members=[k.text() for k in group.members],
                    blocks=reports, quality=physical, total_quads=len(fitted.quads),
                    holes=0, area_error=part.area_error, initial_chart_failures=[],
                    chart_policy='CompactReflex', reflex_curb_partition=True,
                    fixed_rim_compound_recovery=proposal,
                    compact_layout=dict(fixed_corner_insets=insets, pair_rotations=changes,
                                        distribution_steps=[before, after], correction=correction),
                    construction='Direct four-sided grids and radial rows with shared interior seams')
    return CompoundChartResult(fitted, {}, part, samples, refs, metadata)
