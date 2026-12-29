"""Build narrow, closed separator strips before sampling the pavement cuts."""
from copy import copy
from dataclasses import replace

import numpy as np

from . import compact_region_islands as region, dense_island, island_quad_charts
from .cycle_dimensional_retry import certify_layout_steps
from .hole_banded_chart import audit
from .hole_fibre_chart import build_fibre_hole
from .partition import BoundaryRef
from .sampling import AnalyticalBoundarySampler
from .mesh import cross


def _taper(xy, spacing):
    if not 8 <= len(xy) <= 512 or not np.isfinite(xy).all() or not 0. < spacing < np.inf:
        return False
    tips = np.flatnonzero(abs(region._turns(xy)) > np.pi - .2)
    if len(tips) != 2:
        return False
    a, b = tips
    axis = xy[b] - xy[a]
    length = np.linalg.norm(axis)
    if length <= 1.e-8:
        return False
    axis /= length
    along = (xy - xy[a]) @ axis
    return (np.ptp(cross(axis, xy - xy[a])) <= min(2.*spacing, .125*length)
            and np.all(np.diff(along[a:b+1]) > 1.e-8)
            and np.all(np.diff(np.r_[along[b:], along[:a+1]]) < -1.e-8))


def eligible(group, spacing):
    return region.certified_multi_cycle(group) and all(
        _taper(loop.xy, spacing) for loop in group.loops[1:])


def _grade(rim):
    """Trisect on the original chords before bounded pairing of the two banks."""
    for step in range(9):
        following = np.roll(rim, -1, axis=0)
        lengths = np.linalg.norm(following-rim, axis=1)
        if not np.isfinite(lengths).all() or lengths.min() <= 1.e-8:
            raise ValueError('Unresolved separator chord')
        split = lengths > 4.*np.minimum(np.roll(lengths, 1), np.roll(lengths, -1))
        if len(rim) + 2*split.sum() > 1024:
            raise ValueError('Separator pairing exceeds its sample budget')
        if not split.any():
            return rim
        if step == 8:
            raise ValueError('Separator grading exceeds its pass budget')
        rim = np.vstack([np.linspace(a, b, 4)[:-1] if flag else a[None]
                         for a, b, flag in zip(rim, following, split)])


def _splice(part, disks, max_nodes):
    """Split only owned boundary edges. Let partition sampling resolve cut parity."""
    nodes = list(part.xy)
    refs = dict(part.boundary_refs)
    loops = list(part.boundary_loops)
    additions = {}
    for i, disk in disks.items():
        old = loops[i]
        mesh = disk.mesh
        rim = mesh.xyz[mesh.seams[0][::-1], :2]
        if len(nodes) + len(rim) - len(old) > max_nodes:
            raise ValueError('Tapered separator exceeds partition node budget')
        # A new sample on the closing chord can move the cyclic start.
        start = np.flatnonzero(np.all(rim == part.xy[old[0]], axis=1))
        if len(start) != 1:
            raise ValueError('Missing or duplicated separator seam start')
        mesh.seams[0] = np.roll(mesh.seams[0], int(start[0]))
        rim = np.roll(rim, -int(start[0]), axis=0)
        lookup = {tuple(x): k for k, x in enumerate(rim)}
        positions = [lookup.get(tuple(part.xy[k]), -1) for k in old] + [len(rim)]
        if len(lookup) != len(rim) or min(np.diff(positions)) <= 0:
            raise ValueError('Separator seam lost original vertex order')
        seq = []
        for a, b, node in zip(positions, positions[1:], old):
            seq.append(node)
            if b-a > 1:
                additions[node] = list(range(len(nodes), len(nodes)+b-a-1))
                seq.extend(additions[node])
                nodes.extend(rim[a+1:b])
        loops[i] = tuple(seq)

    mapping, edges = {}, []
    for k, edge in enumerate(part.edges):
        span = edge.boundary
        if span is None or edge.first not in additions:
            mapping[k] = [len(edges)]
            edges.append(edge)
            continue
        ids = [edge.first] + additions.pop(edge.first) + [edge.last]
        mapping[k] = list(range(len(edges), len(edges)+len(ids)-1))
        origin = part.xy[edge.first]
        direction = part.xy[edge.last]-origin
        first = span.first
        for a, b in zip(ids, ids[1:]):
            last = span.last
            if b != edge.last:
                t = (nodes[b]-origin) @ direction / (direction @ direction)
                last = span.first + (span.last-span.first)*t
                if not first < last < span.last or np.linalg.norm(nodes[b]-origin-t*direction) > 1.e-8:
                    raise ValueError('Inserted separator sample leaves its source chord')
                refs[b] = BoundaryRef(span.loop, span.edge, last)
            edges.append(replace(edge, first=a, last=b, boundary=replace(span, first=first, last=last)))
            first = last
    if additions:
        raise ValueError('Missing directed hole edges')
    blocks = []
    for block in part.blocks:
        new = tuple((index, forward) for k, forward in block.edges
                    for index in (mapping[k] if forward else mapping[k][::-1]))
        vertices = tuple(edges[i].first if forward else edges[i].last for i, forward in new)
        blocks.append(replace(block, edges=new, vertices=vertices))
    return replace(part, xy=np.asarray(nodes), edges=tuple(edges), blocks=tuple(blocks),
                   boundary_refs=refs, boundary_loops=tuple(loops))


def prepare_steps(parent, part, max_nodes):
    disks = {}
    remaining = parent.max_cells
    for i, ids in enumerate(part.boundary_loops[1:], 1):
        yield
        rim = part.xy[list(ids[::-1])]
        if not _taper(rim, parent.spacing) or remaining < 4:
            raise ValueError('Expected a bounded two-bank separator')
        disk = build_fibre_hole(parent.patterns, _grade(rim), parent.spacing, min(8192, remaining))
        yield
        disk.metadata.update(audit(disk.mesh, rim))
        remaining -= len(disk.mesh.quads)
        disks[i] = disk
    return _splice(part, disks, max_nodes), disks


def tapered_island_steps(parent, group, context, previous, *, repair_budget):
    if not eligible(group, parent.spacing):
        raise ValueError('Expected a certified cycle with tapered separators')
    private = replace(group, physical_layout=copy(group.physical_layout))
    sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
                                        spacing=parent.spacing, max_samples=island_quad_charts._MAX_RIM)
    base = yield from sampler.build_steps(private)
    sampled, report = yield from dense_island._reduce_steps(base, context, parent.spacing, exterior_only=True)
    report['width'] = yield from certify_layout_steps(context, sampled, {c.section_id for c in group.claims})
    result = yield from region._sampled_steps(parent, private, context, previous, repair_budget,
                                              sampled, (), dense=True, tapered=True)
    result.metadata['tapered_islands'] = report
    return result
