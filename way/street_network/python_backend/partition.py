"""Source-aware planar partitions of compound junctions, without triangulation.

Cuts join boundary ownership changes of neighboring source junctions. Derived
seams carry no prescribed carriageway profile: the compound height field must
be reconciled from its external conditions. Every original source ID remains.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
import math
import numpy as np
from .mesh import Assembler, Mesh, cross, publication_coordinates
from .model import Key
from .quad_charts import LayeredQuadChart, RadialProbe, visibility_center
from .regions import _Nodes, _classify, _separated_points, signed_area
from .compounds import rim_label
from .source_exterior_sampling import (chart_sampling_scope, chart_sampling_steps,
                                       recover_sampling_steps, try_primary_sampling_steps)
from .updates import drain_steps


@dataclass(frozen=True)
class BoundaryRef:
    loop: int
    edge: int
    fraction: float


@dataclass(frozen=True)
class JunctionCut:
    section_id: int | None
    first_owner: object
    last_owner: object
    first: BoundaryRef
    last: BoundaryRef
    section_ids: tuple = ()

    @property
    def source_sections(self):
        """All original Sections represented by one computational cut."""
        return self.section_ids or (() if self.section_id is None else (self.section_id,))


@dataclass(frozen=True)
class BoundarySpan:
    loop: int
    edge: int
    first: float
    last: float


@dataclass(frozen=True)
class CutSpan:
    cut: int
    first: float
    last: float


@dataclass(frozen=True)
class PartitionEdge:
    first: int
    last: int
    boundary: BoundarySpan | None = None
    cut: CutSpan | None = None


@dataclass(frozen=True)
class PartitionBlock:
    vertices: tuple
    edges: tuple
    owners: tuple
    center: tuple
    area: float


class CutPolicy(ABC):
    @abstractmethod
    def cuts(self, group, context):
        """Return source-linked cuts with endpoints on the original boundary."""


class BoundaryOwnershipCuts(CutPolicy):
    def cuts(self, group, context):
        self.visibility_source_proof = None
        try:
            candidates = tuple(self._cuts(group, context))
        except ValueError as failure:
            if (str(failure) != 'Neighboring junctions need another cut policy: no unique pair of boundary ownership changes'
                    or context is None or group.physical_layout is not None or not group.claims
                    or len(group.loops) != 1 or group.loops[0].hole):
                raise
            from .compound_ports import CompoundPortPlanner
            if CompoundPortPlanner.incomplete_ports(group):
                raise
            from .source_strip_containment import certify
            proof = certify(context, group, {claim.section_id for claim in group.claims})
            candidates = tuple(self._physical_cuts(group))
            self.visibility_source_proof = proof
        merged = {}
        for cut in candidates:
            refs = tuple(sorted(((cut.first.loop, cut.first.edge, cut.first.fraction),
                                 (cut.last.loop, cut.last.edge, cut.last.fraction))))
            token = tuple(sorted((cut.first_owner, cut.last_owner))), refs
            if token not in merged:
                merged[token] = cut
            else:
                previous = merged[token]
                aliases = tuple(sorted(set(previous.source_sections) | set(cut.source_sections)))
                merged[token] = replace(previous, section_ids=aliases)
        yield from merged.values()

    def _cuts(self, group, context):
        if group.physical_layout is not None or not group.claims:
            if group.physical_layout is not None and len(group.loops) > 1:
                from .physical_hole_cuts import PhysicalHoleCuts
                yield from PhysicalHoleCuts().cuts(group, context)
                return
            if (len(group.loops) != 1 or group.loops[0].hole
                    or (group.physical_layout is None and len(group.members) != 1)):
                raise ValueError('Non-source compound cuts need another region policy')
            yield from self._physical_cuts(group)
            return
        for claim in group.claims:
            owners = {claim.first_owner, claim.last_owner}
            switches = []
            for li, loop in enumerate(group.loops):
                for ei, span in enumerate(loop.spans):
                    previous = loop.spans[ei - 1]
                    if previous.owner != span.owner and {previous.owner, span.owner} == owners:
                        switches.append(BoundaryRef(li, ei, 0.))
            if len(switches) != 2:
                raise ValueError('Neighboring junctions need another cut policy: no unique pair of boundary ownership changes')
            path = context[Key('path', claim.section_id)]
            station = .5 * (claim.first_trim + claim.last_trim)
            normal = path.frame(station)[2]
            first, last = (group.loops[ref.loop].xy[ref.edge] for ref in switches)
            if (last - first) @ normal < 0.:
                switches.reverse()
            yield JunctionCut(claim.section_id, claim.first_owner, claim.last_owner, *switches)

    @staticmethod
    def _physical_cuts(group):
        from .decomposition import VisibilitySplitter
        loop = group.loops[0]
        sources = {p.region.owner: p for p in group.footprints}
        representative = {}
        for i, span in enumerate(loop.spans):
            label = rim_label(span, sources)
            if label.kind == 'curb':
                token = span.owner, label.index
                distance = abs(.5*(label.first+label.last)-.5)
                if token not in representative or distance < representative[token][0]:
                    representative[token] = distance, i
        preferred = [i for distance, i in representative.values()]
        try:
            diagonals = VisibilitySplitter().split(loop.xy, preferred=preferred)
        except ValueError as failure:
            if str(failure) != 'Visibility decomposition needs another compatible cut family':
                raise
            diagonals = VisibilitySplitter(max_candidates=3072).split(loop.xy, preferred=preferred)
        for first, last in diagonals:
            yield JunctionCut(None, group.members[0], group.members[0],
                              BoundaryRef(0, first, 0.), BoundaryRef(0, last, 0.))


@dataclass
class SampledPartition:
    xy: np.ndarray
    rims: tuple
    boundary_refs: dict
    boundary_loops: tuple
    cut_intervals: dict


@dataclass
class CompoundPartition:
    group: object
    xy: np.ndarray
    edges: tuple
    blocks: tuple
    cuts: tuple
    boundary_refs: dict
    boundary_loops: tuple
    area_error: float

    @staticmethod
    def _graded_fractions(length, spacing, count, first, last, budget):
        """Taper a computational seam towards short rim edges, keeping its parity."""
        if min(first, last) <= 0. or length <= 0.:
            raise ValueError('Graded cuts need positive edge lengths')
        # Keep the original spacing as a hard upper bound. Add whole pairs
        # only when the two end caps leave too little room for the interior.
        for size in range(count, count + 17, 2):
            if size > budget:
                raise ValueError('Compound seam sampling exceeds its point budget')
            growth = 2.4 ** np.minimum(np.arange(size), 32)
            caps = np.minimum(3. * first * growth, 3. * last * growth[::-1])
            if np.minimum(caps, spacing).sum() >= length:
                break
        else:
            raise ValueError('Graded cut needs more than sixteen extra intervals')
        # Equalise the uncapped intervals, without stretching either end.
        lo, hi = 0., spacing
        for _ in range(45):
            mid = (lo + hi) * .5
            if np.minimum(caps, mid).sum() >= length:
                hi = mid
            else:
                lo = mid
        fractions = np.cumsum(np.minimum(caps, hi))[:-1] / length
        if np.any(np.diff(np.r_[0., fractions, 1.]) <= 0.):
            raise ValueError('Graded cut intervals collapse at this scale')
        return fractions

    def sample(self, spacing, *, grade_cuts=False):
        """Choose shared seam intervals with compatible quad-boundary parity."""
        if not math.isfinite(spacing) or spacing <= 0.:
            raise ValueError('Partition seam spacing must be finite and positive')
        incidence = {}
        parity = []
        for bi, block in enumerate(self.blocks):
            parity.append(sum(self.edges[ei].boundary is not None for ei, forward in block.edges) % 2)
            for ei, forward in block.edges:
                if self.edges[ei].cut is not None:
                    incidence.setdefault(ei, []).append(bi)
        adjacent = {i: [] for i in range(len(self.blocks))}
        for ei, owners in incidence.items():
            if len(owners) != 2 or owners[0] == owners[1]:
                raise ValueError('An internal compound seam needs two distinct pavement blocks')
            a, b = owners
            adjacent[a].append((b, ei))
            adjacent[b].append((a, ei))
        parent, order = {0: (None, None)}, [0]
        for node in order:
            for child, edge in sorted(adjacent[node]):
                if child not in parent:
                    parent[child] = (node, edge)
                    order.append(child)
        if len(parent) != len(self.blocks):
            raise ValueError('Compound block adjacency is disconnected')
        desired = {ei: 0 for ei in incidence}
        for child in order[:0:-1]:
            ancestor, ei = parent[child]
            desired[ei] = parity[child]
            parity[ancestor] ^= parity[child]
            parity[child] = 0
        if parity[0]:
            raise ValueError('Compound external boundaries have incompatible quad parity')
        points = list(self.xy.copy())
        sequences, intervals = {}, {}
        graded = False
        if grade_cuts:
            scale = np.full(len(self.xy), np.inf)
            for loop in self.boundary_loops:
                ids = np.asarray(loop)
                lengths = np.linalg.norm(self.xy[ids] - self.xy[np.roll(ids, -1)], axis=1)
                scale[ids] = np.minimum(lengths, np.roll(lengths, 1))
        for ei, edge in enumerate(self.edges):
            count = 1
            fractions = None
            if edge.cut is not None:
                length = np.linalg.norm(self.xy[edge.last] - self.xy[edge.first])
                count = max(1, int(math.ceil(length / spacing)))
                count += (count % 2) != desired[ei]
                if count > 16384 or len(points) + count > 100000:
                    raise ValueError('Compound seam sampling exceeds its point budget')
                if grade_cuts and 3. * min(scale[edge.first], scale[edge.last]) < length / count:
                    fractions = self._graded_fractions(length, spacing, count,
                        scale[edge.first], scale[edge.last], min(16384, 100000 - len(points)))
                    count = len(fractions) + 1
                    graded = True
                intervals[ei] = count
            ids = [edge.first]
            for j in range(1, count):
                ids.append(len(points))
                t = j / count if fractions is None else fractions[j - 1]
                points.append((1. - t) * self.xy[edge.first] + t * self.xy[edge.last])
            ids.append(edge.last)
            sequences[ei] = tuple(ids)
        if grade_cuts and not graded:
            raise ValueError('No short rim edges require a graded cut')
        rims = []
        for block in self.blocks:
            rim = []
            for ei, forward in block.edges:
                sequence = sequences[ei] if forward else sequences[ei][::-1]
                rim.extend(sequence[:-1])
            if len(rim) % 2:
                raise ValueError('Shared seam sampling did not produce an even block rim')
            rims.append(tuple(rim))
        xy = np.asarray(points)
        xy.flags.writeable = False
        return SampledPartition(xy, tuple(rims), dict(self.boundary_refs), self.boundary_loops, intervals)


def longitudinal_eligible(group, spacing):
    """Keep the ordinary aspect check independent of the strip builder."""
    if len(group.loops) != 1 or group.loops[0].hole:
        return False
    points = np.asarray(group.loops[0].xy, dtype=float)
    local = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(local.T @ local)
    width, length = map(float, np.ptp(local @ vectors, axis=0))
    return width > 1e-7 and length >= max(6.*width, 8.*spacing)


def _seed_separated_rims(loops, cuts, registry):
    """Seed ordinary weld buckets only for intact, unambiguous even rims."""
    if (not 12 <= sum(map(len, loops)) <= 4096
            or any(len(loop) < 4 or len(loop) % 2 or loop.dtype != np.float64 for loop in loops)
            or any(ref.fraction not in (0., 1.) for cut in cuts for ref in (cut.first, cut.last))):
        return False
    xy = np.concatenate(loops)
    if not _separated_points(xy, registry.epsilon):
        return False
    # The ordered welder visits each original point before reconstructed
    # endpoints. Check the latter against their own loop, including holes.
    for loop in loops:
        end = np.roll(loop, -1, axis=0)
        if np.max(abs(loop + (end-loop) - end)) > registry.epsilon / 8:
            return False
    cells = np.floor(xy / registry.epsilon).astype(np.int64)
    registry.points = list(xy)
    registry.buckets = {tuple(cell): [i] for i, cell in enumerate(cells.tolist())}
    return True


class CompoundPartitioner:
    def __init__(self, policy=None, *, epsilon=1e-7, max_nodes=16384, max_cuts=256, require_visibility=True):
        if (not math.isfinite(epsilon) or epsilon <= 0. or type(max_nodes) is not int or max_nodes < 4
                or type(max_cuts) is not int or max_cuts < 1):
            raise ValueError('Invalid compound partition limits')
        self.policy = BoundaryOwnershipCuts() if policy is None else policy
        self.require_visibility = bool(require_visibility)
        self.epsilon, self.max_nodes, self.max_cuts = epsilon, max_nodes, max_cuts

    def build(self, group, context, *, prepared_cuts=None):
        return drain_steps(self.build_steps(group, context, prepared_cuts=prepared_cuts))

    def build_steps(self, group, context, *, prepared_cuts=None):
        epsilon = self.epsilon
        cuts = tuple(self.policy.cuts(group, context)) if prepared_cuts is None else tuple(prepared_cuts)
        if len(cuts) > self.max_cuts:
            raise ValueError('Compound partition exceeds its cut budget')
        source_sections = [sid for cut in cuts for sid in cut.source_sections]
        if len(set(source_sections)) != len(source_sections):
            raise ValueError('Several compound cuts claim the same source Section')
        registry = _Nodes(epsilon)
        refs = {}
        loops = [loop.xy for loop in group.loops]
        if sum(map(len, loops)) > self.max_nodes:
            raise ValueError('Compound partition exceeds its graph-node budget')
        intact = _seed_separated_rims(loops, cuts, registry)
        for li, loop in enumerate(loops):
            for ei, point in enumerate(loop):
                if ei % 128 == 0:
                    yield
                node = len(refs) if intact else registry.add(point)
                refs[node] = BoundaryRef(li, ei, 0.)
        fractions = [[[0., 1.] for point in loop] for loop in loops]
        sources = {p.region.owner: p for p in group.footprints}
        # Each physical loop is made even on an owned curb, never by adding a
        # new sample to an incoming profile shared with an independent road.
        for li, loop in enumerate(group.loops):
            if len(loop.xy) % 2:
                candidates = [i for i, span in enumerate(loop.spans)
                    if rim_label(span, sources).kind == 'curb'
                    and np.linalg.norm(loop.xy[(i + 1) % len(loop.xy)] - loop.xy[i]) > 4. * epsilon]
                if not candidates:
                    raise ValueError('No owned curb can resolve compound boundary parity')
                at = max(candidates, key=lambda i: np.linalg.norm(loop.xy[(i + 1) % len(loop.xy)] - loop.xy[i]))
                fractions[li][at].append(.5)

        def filled(point):
            total = 0
            for loop in group.loops:
                inside, boundary = _classify(np.asarray(point)[None], loop.xy, epsilon * .1)
                if boundary[0] >= 0:
                    return None
                total += (-1 if loop.hole else 1) * int(inside[0])
            return total > 0

        def position(ref):
            loop = loops[ref.loop]
            return (1. - ref.fraction) * loop[ref.edge] + ref.fraction * loop[(ref.edge + 1) % len(loop)]

        coordinates, parameters = [], []
        for cut in cuts:
            yield
            a, b = position(cut.first), position(cut.last)
            d = b - a
            if np.linalg.norm(d) <= epsilon or not filled(.5 * (a + b)):
                raise ValueError('A compound source cut does not pass through pavement')
            for loop in loops:
                x, e = loop, np.roll(loop, -1, axis=0) - loop
                determinant = cross(d, e)
                valid = abs(determinant) > 1e-12 * np.linalg.norm(d) * np.linalg.norm(e, axis=1)
                t = np.divide(cross(x - a, e), determinant, out=np.zeros(len(loop)), where=valid)
                u = np.divide(cross(x - a, d), determinant, out=np.zeros(len(loop)), where=valid)
                interior = (t * np.linalg.norm(d) > epsilon) & ((1. - t) * np.linalg.norm(d) > epsilon)
                if np.any(valid & interior & (u >= -1e-9) & (u <= 1. + 1e-9)):
                    raise ValueError('A compound source cut crosses or touches a physical boundary internally')
                for at in np.flatnonzero(~valid & (abs(cross(x - a, d)) <= epsilon * np.linalg.norm(d))):
                    projected = np.sort(np.array(((x[at] - a) @ d, (x[at] + e[at] - a) @ d)) / (d @ d))
                    if min(1., projected[-1]) - max(0., projected[0]) > epsilon / np.linalg.norm(d):
                        raise ValueError('A compound source cut follows a physical boundary')
            coordinates.append(np.array((a, b)))
            parameters.append([0., 1.])
            fractions[cut.first.loop][cut.first.edge].append(cut.first.fraction)
            fractions[cut.last.loop][cut.last.edge].append(cut.last.fraction)
        for i, first in enumerate(coordinates):
            if i % 8 == 0:
                yield
            a, d = first[0], first[1] - first[0]
            for j in range(i + 1, len(coordinates)):
                b, e = coordinates[j][0], coordinates[j][1] - coordinates[j][0]
                determinant = cross(d, e)
                if abs(determinant) <= 1e-12 * np.linalg.norm(d) * np.linalg.norm(e):
                    if abs(cross(b - a, d)) / np.linalg.norm(d) <= epsilon:
                        projected = np.sort(np.array(((b - a) @ d, (b + e - a) @ d)) / (d @ d))
                        if min(1., projected[-1]) - max(0., projected[0]) > epsilon / np.linalg.norm(d):
                            raise ValueError('Overlapping source cuts need a combined seam policy')
                    continue
                t, u = cross(b - a, e) / determinant, cross(b - a, d) / determinant
                if -1e-9 <= t <= 1. + 1e-9 and -1e-9 <= u <= 1. + 1e-9:
                    parameters[i].append(float(np.clip(t, 0., 1.)))
                    parameters[j].append(float(np.clip(u, 0., 1.)))
        # Fractional cut endpoints can change the external loop parity.
        # Resolve this after every cut is known, on an owned curb only.
        for li, loop in enumerate(loops):
            if intact:
                break
            counts = [sum((hi-lo)*np.linalg.norm(loop[(ei+1)%len(loop)]-loop[ei]) > epsilon
                          for lo,hi in zip(sorted(set(values)), sorted(set(values))[1:]))
                      for ei,values in enumerate(fractions[li])]
            if sum(counts) % 2:
                candidates = [(np.linalg.norm(loop[(ei+1)%len(loop)]-loop[ei])*(hi-lo),ei,lo,hi)
                    for ei,values in enumerate(fractions[li])
                    if rim_label(group.loops[li].spans[ei], sources).kind == 'curb'
                    for lo,hi in zip(sorted(set(values)),sorted(set(values))[1:])]
                if not candidates or max(candidates)[0] <= 4.*epsilon:
                    raise ValueError('No owned curb can resolve cut-endpoint parity')
                _,ei,lo,hi=max(candidates)
                fractions[li][ei].append(.5*(lo+hi))
        edges, lookup, boundary_loops = [], {}, []

        def add_edge(first, last, boundary=None, cut=None):
            key = tuple(sorted((first, last)))
            if key in lookup or first == last:
                raise ValueError('Compound partition has duplicate or collapsed graph edges')
            lookup[key] = len(edges)
            edges.append(PartitionEdge(first, last, boundary, cut))

        base = 0
        for li, loop in enumerate(loops):
            if intact:
                for ei in range(len(loop)):
                    if ei % 128 == 0:
                        yield
                    add_edge(base + ei, base + (ei+1) % len(loop), BoundarySpan(li, ei, 0., 1.))
                boundary_loops.append(tuple(range(base, base + len(loop))))
                base += len(loop)
                continue
            rim = []
            for ei, (a, b) in enumerate(zip(loop, np.roll(loop, -1, axis=0))):
                if ei % 128 == 0:
                    yield
                ts = sorted(set(fractions[li][ei]))
                for lo, hi in zip(ts, ts[1:]):
                    if (hi - lo) * np.linalg.norm(b - a) <= epsilon:
                        continue
                    first, last = registry.add(a + lo * (b - a)), registry.add(a + hi * (b - a))
                    refs.setdefault(first, BoundaryRef(li, ei, float(lo)))
                    refs.setdefault(last, BoundaryRef(li, ei, float(hi)))
                    add_edge(first, last, BoundarySpan(li, ei, float(lo), float(hi)))
                    rim.append(first)
            if len(rim) % 2:
                raise ValueError('Compound physical-loop parity refinement failed')
            boundary_loops.append(tuple(rim))
        for ci, (a, b) in enumerate(coordinates):
            ts = sorted(set(parameters[ci]))
            for lo, hi in zip(ts, ts[1:]):
                if (hi - lo) * np.linalg.norm(b - a) <= epsilon:
                    continue
                first, last = registry.add(a + lo * (b - a)), registry.add(a + hi * (b - a))
                add_edge(first, last, cut=CutSpan(ci, float(lo), float(hi)))
        if len(registry.points) > self.max_nodes:
            raise ValueError('Compound partition exceeds its graph-node budget')
        adjacency, directed = {}, {}
        for ei, edge in enumerate(edges):
            if ei % 256 == 0:
                yield
            adjacency.setdefault(edge.first, set()).add(edge.last)
            adjacency.setdefault(edge.last, set()).add(edge.first)
            directed[(edge.first, edge.last)] = (ei, True)
            directed[(edge.last, edge.first)] = (ei, False)
        for node, neighbors in adjacency.items():
            # At degree two the predecessor is always the other neighbor.
            adjacency[node] = list(neighbors) if len(neighbors) == 2 else sorted(
                neighbors, key=lambda i: math.atan2(*(registry.points[i] - registry.points[node])[::-1]))
        pending, blocks = set(directed), []
        while pending:
            yield
            first = min(pending)
            current, vertices, labels = first, [], []
            while True:
                if current not in pending:
                    raise ValueError('Compound partition has an unresolved half-edge incidence')
                pending.remove(current)
                u, v = current
                vertices.append(u)
                labels.append(directed[current])
                neighbors = adjacency[v]
                current = (v, neighbors[(neighbors.index(u) - 1) % len(neighbors)])
                if current == first:
                    break
            xy = np.asarray([registry.points[i] for i in vertices])
            area = signed_area(xy)
            if area <= epsilon ** 2:
                continue
            vector = np.roll(xy, -1, axis=0) - xy
            lengths = np.linalg.norm(vector, axis=1)
            at = int(np.argmax(lengths))
            tangent = vector[at] / lengths[at]
            probe = .5 * (xy[at] + xy[(at + 1) % len(xy)]) + min(1e-5, .01 * lengths[at]) * np.array((-tangent[1], tangent[0]))
            if not filled(probe):
                continue
            if len(set(vertices)) != len(vertices):
                raise ValueError('Compound partition still has an uncut hole or boundary bridge')
            center = visibility_center(xy) if self.require_visibility else xy.mean(axis=0)
            owners = set()
            for ei, forward in labels:
                if edges[ei].cut is not None:
                    cut = cuts[edges[ei].cut.cut]
                    owners.add(cut.last_owner if forward else cut.first_owner)
            blocks.append(PartitionBlock(tuple(vertices), tuple(labels), tuple(sorted(owners)), tuple(center), area))
        expected = sum(loop.area for loop in group.loops)
        error = abs(sum(block.area for block in blocks) - expected)
        if not blocks or error > max(1e-7, expected * 1e-10):
            raise ValueError('Compound partition does not preserve its pavement area and holes')
        xy = np.asarray(registry.points)
        xy.flags.writeable = False
        return CompoundPartition(group, xy, tuple(edges), tuple(blocks), cuts, refs, tuple(boundary_loops), error)


@dataclass
class CompoundChartResult:
    mesh: object
    holes: dict
    partition: CompoundPartition
    samples: SampledPartition
    boundary_refs: dict
    metadata: dict


class QuadChartGradingError(ValueError):
    """A positive assembled chart exhausts the bounded shape correction."""
    def __init__(self, message, *, candidate=None, details=None):
        self.candidate, self.details = candidate, details
        super().__init__(message)


class GrassChartGradingError(QuadChartGradingError):
    """A qualified physical pavement family still has an ungraded grass disk."""
    def __init__(self, message, *, family=None, candidate=None, details=None):
        self.family = family
        super().__init__(message, candidate=candidate, details=details)


def _edge_counts(mesh):
    """Validated int32 vertex IDs fit in an injective int64 pair key."""
    start = mesh.quads.ravel()
    end = mesh.quads[:, [1, 2, 3, 0]].ravel()
    key = np.minimum(start, end).astype(np.int64) * len(mesh.xyz) + np.maximum(start, end)
    return np.unique(key, return_counts=True)


class CompoundQuadChart:
    """Conforming planar pavement and hole charts over shared source cuts.

    Output is preparation geometry at Z=0. External profile conditions and the
    compound height field must be applied before a surface provider publishes it.
    """
    def __init__(self, patterns, *, spacing=.7, partitioner=None, max_cells=50000,
                 quality_iterations=300, four_sided=False, piecewise_sampling=False, recover_grass=False,
                 source_height_admission=None, repair_budget=None, collar_budget=None, limited_collars=False,
                 rim_trial=None, pavement_trial=None):
        self.pavement_trial = pavement_trial
        self.rim_trial = rim_trial
        if source_height_admission is not None and not callable(source_height_admission):
            raise ValueError('Source-height chart admission requires an optional callable')
        self.patterns, self.spacing = patterns, spacing
        self.partitioner = CompoundPartitioner() if partitioner is None else partitioner
        self.max_cells, self.quality_iterations = max_cells, quality_iterations
        self.four_sided = bool(four_sided)
        self.piecewise_sampling = bool(piecewise_sampling)
        self.recover_grass = bool(recover_grass)
        self.source_height_admission = source_height_admission
        self.repair_budget = repair_budget
        self.collar_budget = collar_budget
        self.limited_collars = limited_collars

    def _fibre_hole(self,boundary,max_cells):
        from .hole_fibre_chart import build_fibre_hole
        return build_fibre_hole(self.patterns,boundary,self.spacing,max_cells)

    def _ordinary_source_prefix_steps(self,group,context,previous):
        """Last grading retry for an independently admitted original root union."""
        from .ordinary_source_prefix_atlas import eligible,native_eligible,build_steps
        if native_eligible(group) or eligible(group):
            return (yield from build_steps(self,group,context,previous))
        return None

    def _piecewise_ordinary(self, group, context, previous):
        """Retry a rejected ordinary rim on the same lead/arc error budget."""
        if (self.piecewise_sampling or self.four_sided or len(group.members) != 1
                or len(group.footprints) != 1 or len(group.loops) != 1
                or group.loops[0].hole or group.claims or group.physical_layout is not None):
            raise ValueError('Piecewise ordinary retry needs one unchanged local junction footprint')
        result = CompoundQuadChart(self.patterns, spacing=self.spacing, partitioner=self.partitioner,
            max_cells=self.max_cells, quality_iterations=self.quality_iterations,
            piecewise_sampling=True).build(group, context)
        result.metadata['piecewise_curb_sampling'] = dict(previous_chart_failure=previous,
            original_analytical_curves=True, incoming_profiles_unchanged=True,
            curve_tolerance=context.network.settings.curve_tolerance,
            cell_budget=self.max_cells)
        return result

    @staticmethod
    def _composed_scope(group):
        layout = group.physical_layout
        if layout is None or not getattr(layout, 'finite_scope_source_proof', None):
            return False
        from .finite_scope_compounds import ExpandedScopePort
        return any(isinstance(port, ExpandedScopePort) for port in getattr(layout, 'finite_scope_ports', ()))

    repair_individual_blocks = True
    fit_probe = None
    curb_probe = None
    local_rows = False

    def _repairable_leaf(self, group):
        if self._composed_scope(group):
            return True
        from .physical_hole_cuts import PhysicalHoleCuts
        policy = self.partitioner.policy
        return (isinstance(policy, PhysicalHoleCuts) and policy.allow_filled
                and policy.filled_eligible(group))

    def _filled_source(self, group, context, sampled_group, previous, *, source_corridors=True):
        return drain_steps(self._filled_source_steps(group,context,sampled_group,previous,source_corridors=source_corridors))

    def _filled_source_steps(self, group, context, sampled_group, previous, *, source_corridors=True,
                             collar_budget=None):
        """Build a four-sided atlas over the certified, filled source region."""
        from .physical_hole_cuts import PhysicalHoleCuts
        from .source_strip_containment import certify_steps
        if not PhysicalHoleCuts.filled_eligible(group) or not group.claims:
            raise ValueError('Filled-source cuts require a certified complete source union')
        proof = yield from certify_steps(context, sampled_group, {claim.section_id for claim in group.claims})
        result = yield from CompoundQuadChart(self.patterns, spacing=self.spacing,
            partitioner=CompoundPartitioner(policy=PhysicalHoleCuts(spacing=self.spacing,
                source_corridors=source_corridors, allow_filled=True), require_visibility=False),
            max_cells=self.max_cells, quality_iterations=min(100, self.quality_iterations),
            four_sided=True, collar_budget=collar_budget).build_steps(group, context, require_quality=True)
        from .four_side_charts import quality
        stored = quality(result.mesh.with_positions(publication_coordinates(result.mesh.xyz, 1., physical=True)))
        if stored['maximum_edge_ratio'] > 8. or stored['minimum_corner_sine'] < .03:
            raise ValueError('Filled-source pavement atlas fails stored-coordinate quality')
        result.metadata = dict(result.metadata, filled_source_partition=True,
            source_width_visibility=proof, stored_quality=stored, previous_chart_failure=previous)
        return result

    def _longitudinal(self, group, context, previous):
        return drain_steps(self._longitudinal_steps(group, context, previous))

    def _longitudinal_steps(self, group, context, previous, *, grade_cuts=False):
        from .longitudinal_cuts import LongitudinalCuts
        failures = []
        attempts = tuple(dict.fromkeys((min(20, self.quality_iterations), self.quality_iterations)))
        if grade_cuts:
            attempts = attempts[:1]
        for iterations in attempts:
            try:
                chart = CompoundQuadChart(self.patterns, spacing=self.spacing,
                    partitioner=CompoundPartitioner(policy=LongitudinalCuts(self.spacing), require_visibility=False),
                    max_cells=self.max_cells, quality_iterations=iterations,
                    four_sided=True, piecewise_sampling=self.piecewise_sampling)
                result = yield from chart._build_steps(group, context, require_quality=True, grade_cuts=grade_cuts)
            except ValueError as failure:
                if iterations == attempts[-1]:
                    raise
                failures.append(str(failure))
                continue
            if grade_cuts:
                result.metadata['graded_longitudinal_cuts'] = True
            result.metadata = dict(result.metadata, longitudinal_partition=True,
                previous_chart_failures=previous, previous_longitudinal_failures=failures,
                local_quality_iterations=iterations)
            return result

    def _reflex(self, group, context, previous):
        return drain_steps(self._reflex_steps(group, context, previous))

    def _reflex_steps(self, group, context, previous, *, max_samples=None):
        from .reflex_cuts import ReflexCurbCuts
        chart = CompoundQuadChart(self.patterns, spacing=self.spacing,
            partitioner=CompoundPartitioner(policy=ReflexCurbCuts(), require_visibility=False),
            max_cells=self.max_cells, quality_iterations=min(100, self.quality_iterations),
            four_sided=True, piecewise_sampling=self.piecewise_sampling)
        result = yield from chart._build_steps(group, context, require_quality=True, max_samples=max_samples)
        result.metadata = dict(result.metadata, reflex_curb_partition=True, previous_chart_failures=previous)
        return result

    @chart_sampling_scope
    def build(self, group, context, *, require_quality=True):
        return drain_steps(self.build_steps(group,context,require_quality=require_quality))

    @chart_sampling_steps
    def build_steps(self, group, context, *, require_quality=True):
        """Return control between footprint candidates, with the same ordering and checks."""
        trial = self.pavement_trial
        if require_quality and getattr(trial, 'allow_compact', False) and not trial.disk_attempted:
            from .compact_rings import select
            trial.compact_mode = select(self, group)
            if trial.compact_mode:
                # Do not let a failed speculative rim reach ordinary recovery.
                trial.disk_attempted = True
                return (yield from self._build_steps(group, context, require_quality=True))
        try:
            return (yield from self._build_with_recovery(group, context, require_quality=require_quality))
        except QuadChartGradingError as error:
            from .ordinary_half_charts import applicable, recover
            if self.four_sided or not require_quality or not applicable(group):
                raise
            yield
            return recover(self, group, context, error)

    def _build_with_recovery(self, group, context, *, require_quality):
        radial_probe = None
        from .physical_hole_cuts import PhysicalHoleCuts
        if require_quality and not self.four_sided:
            if getattr(group.physical_layout, 'native_original_circle_fillets', ()):
                from .bank_circle_preparation import corridor_chart_steps
                try:
                    result = yield from corridor_chart_steps(self, group, context)
                except QuadChartGradingError:
                    result = None
                if result is not None:
                    return result
            if getattr(group.physical_layout, 'extended_source_pool', None) is not None:
                from .source_pool_atlas import admission as pool_admission, build_steps as build_large_pool
                certificate = pool_admission(group, context)
                if certificate is not None:
                    return (yield from build_large_pool(self, group, context, certificate))
        if not self.four_sided and PhysicalHoleCuts.eligible(group):
            source_corridors = bool(getattr(group.physical_layout, 'source_cycle_proofs', None))
            previous = []
            grass_failure = None
            # A source corridor and the principal physical frame are bounded
            # computational alternatives over the same exact physical rims.
            alternatives = [(True, False, False), (False, False, False)] if source_corridors else [(False, False, False)]
            fragments = getattr(group.physical_layout, 'internal_profile_fragments', {})
            source_aggregate = (getattr(group.physical_layout, 'source_region_union', False)
                and isinstance(fragments, dict) and bool(fragments.get('complete_source_width')))
            if hasattr(group.physical_layout, 'source_cycle_proofs') or source_aggregate:
                alternatives.append((True, True, False))
            alternatives.append((False, False, True))
            if getattr(group.physical_layout, 'source_cycle_full_width_proof', None):
                alternatives.append((True, False, True))
            for attempt, (use_sources, hole_bridges, existing_vertices) in enumerate(alternatives):
                yield
                mark = len(self.rim_trial.events) if self.rim_trial is not None else 0
                try:
                    trial = CompoundQuadChart(self.patterns, spacing=self.spacing,
                        partitioner=CompoundPartitioner(policy=PhysicalHoleCuts(spacing=self.spacing,
                            source_corridors=use_sources, hole_bridges=hole_bridges,
                            existing_vertices=existing_vertices), require_visibility=False),
                        max_cells=self.max_cells, quality_iterations=min(100, self.quality_iterations),
                        four_sided=True, rim_trial=self.rim_trial, pavement_trial=self.pavement_trial)
                    result = yield from trial.build_steps(group, context, require_quality=require_quality)
                    if require_quality:
                        from .four_side_charts import quality as stored_quality
                        published = result.mesh.with_positions(publication_coordinates(result.mesh.xyz, 1., physical=True))
                        stored = stored_quality(published)
                        if stored['maximum_edge_ratio'] > 8. or stored['minimum_corner_sine'] < .03:
                            from .quality_correction import correct_publication_rounding
                            result.mesh, physical, stored = yield from correct_publication_rounding(
                                result.mesh, published, self.max_cells)
                            result.metadata = dict(result.metadata, quality=physical, corrected_publication_rounding=True)
                except ValueError as failure:
                    # Include publication rounding in the ordinary retry.
                    if self.rim_trial is not None and len(self.rim_trial.events) > mark:
                        raise
                    if isinstance(failure, GrassChartGradingError) and failure.family is not None:
                        grass_failure = failure
                    if attempt==0 and require_quality:
                        yield
                        sampled=yield from try_primary_sampling_steps(self,group,context,failure,'first physical-hole chart')
                        if sampled is not None:return sampled
                    if attempt == len(alternatives)-1:
                        yield
                        from .physical_hole_recovery import build_steps as recover_source_normals
                        try:
                            return (yield from recover_source_normals(self,group,context,
                                [*previous,dict(source_corridors=use_sources,hole_bridges=hole_bridges,
                                    existing_vertices=existing_vertices,reason=str(failure))]))
                        except ValueError as recovery_failure:
                            last_recovery_failure = recovery_failure
                            if isinstance(recovery_failure, GrassChartGradingError) and recovery_failure.family is not None:
                                grass_failure = recovery_failure
                            if grass_failure is not None and require_quality:
                                yield
                                from .hole_banded_chart import retry_failed_family
                                try:
                                    return retry_failed_family(self, group, context, grass_failure,
                                        [*previous, dict(source_corridors=use_sources, hole_bridges=hole_bridges,
                                            existing_vertices=existing_vertices, reason=str(failure))], recovery_failure)
                                except ValueError as grass_recovery_failure:
                                    last_recovery_failure = grass_recovery_failure
                            from .paired_interval_atlas import eligible as paired_eligible, build_steps as recover_paired_intervals
                            if paired_eligible(group):
                                yield
                                try:
                                    return (yield from recover_paired_intervals(self,group,context,
                                        [*previous,dict(reason=str(failure)),dict(reason=str(last_recovery_failure))]))
                                except ValueError as paired_failure:
                                    last_recovery_failure = paired_failure
                            from .source_cycle_atlas import eligible as cycle_eligible, build_steps as recover_original_corridors
                            if cycle_eligible(group,context):
                                yield
                                try:
                                    return (yield from recover_original_corridors(self,group,context,
                                        [*previous,dict(reason=str(failure)),dict(reason=str(last_recovery_failure))]))
                                except ValueError as cycle_failure:
                                    last_recovery_failure = cycle_failure
                            from .owned_bundle_normal_atlas import eligible as owned_normals_eligible,build as recover_owned_normals
                            if owned_normals_eligible(group,context):
                                yield
                                try:
                                    return recover_owned_normals(self,group,context,
                                        [*previous,dict(reason=str(failure)),dict(reason=str(last_recovery_failure))])
                                except ValueError as owned_normal_failure:
                                    last_recovery_failure=owned_normal_failure
                            if require_quality:
                                from .source_exterior_sampling import eligible as sampling_eligible
                                if sampling_eligible(group,context):
                                    return (yield from recover_sampling_steps(self,group,context,failure))
                            raise failure from last_recovery_failure
                    previous.append(dict(source_corridors=use_sources, hole_bridges=hole_bridges,
                                         existing_vertices=existing_vertices, reason=str(failure)))
                    continue
                result.metadata = dict(result.metadata, physical_hole_partition=True,
                    source_corridors=use_sources, source_hole_bridges=hole_bridges,
                    existing_cut_vertices=existing_vertices,
                    previous_physical_atlas_failures=previous)
                if require_quality:
                    result.metadata['stored_quality'] = stored
                return result
        if not self.four_sided and self._composed_scope(group):
            from .finite_scope_compounds import ScopePlaneCuts
            result = CompoundQuadChart(self.patterns, spacing=self.spacing,
                partitioner=CompoundPartitioner(policy=ScopePlaneCuts(), require_visibility=False),
                max_cells=self.max_cells, quality_iterations=self.quality_iterations,
                four_sided=True).build(group, context, require_quality=require_quality)
            result.metadata = dict(result.metadata, composed_scope_partition=True)
            return result
        if require_quality and not self.four_sided:
            longitudinal = reflex = False
            if len(group.loops) == 1 and not group.loops[0].hole:
                longitudinal = longitudinal_eligible(group, self.spacing)
                if group.physical_layout is not None or not group.claims and len(group.members) == 1:
                    from .reflex_cuts import ReflexCurbCuts
                    reflex = ReflexCurbCuts.eligible(group)
            if longitudinal or reflex:
                # Retain a radial result already qualified by local repair.
                # Final edge rotations and global repair can be avoided when
                # a direct partition qualifies the same physical boundary.
                try:
                    radial_probe = RadialProbe(self.patterns)
                    probe = yield from self._build_steps(group, context, require_quality=False,
                                                         radial_probe=radial_probe)
                    if probe.metadata['quality']['maximum_edge_ratio'] <= 8.:
                        return probe
                    previous = [dict(reason='Radial seed before final repair exceeds edge-ratio limit',
                                     quality=probe.metadata['quality'])]
                    del probe
                except ValueError as failure:
                    previous = [dict(reason=str(failure))]
                for eligible, construct in ((longitudinal, self._longitudinal), (reflex, self._reflex)):
                    if not eligible:
                        continue
                    try:
                        return construct(group, context, previous)
                    except ValueError:
                        pass  # The existing bounded construction remains available.
        from .quad_charts import QuadChartCellBudgetError,QuadChartLayerBudgetError,QuadChartCoreError,VisibilityKernelError
        from .decomposition import VisibilityCutFamilyError
        from .sampling import AnalyticalContactError
        trial = self.pavement_trial
        before = trial.accepted if trial is not None else 0
        try:
            result = yield from self._build_steps(group, context, require_quality=require_quality,
                                                  radial_probe=radial_probe)
            if self.four_sided and trial is not None and trial.accepted > before:
                trial.check_disks(result)
        except AnalyticalContactError as original:
            if self.four_sided or not require_quality:
                raise
            from .source_contact_recovery import recover
            try:
                return recover(self,group,context,original)
            except ValueError as recovery_failure:
                raise original from recovery_failure
        except VisibilityKernelError as original:
            if self.four_sided or not require_quality:
                raise
            from .visibility_recovery import recover_kernel_steps
            try:
                return (yield from recover_kernel_steps(self, group, context, original))
            except ValueError as recovery_failure:
                raise original from recovery_failure
        except VisibilityCutFamilyError as original:
            if self.four_sided or not require_quality:
                raise
            sampled=yield from try_primary_sampling_steps(self,group,context,original,'primary visibility partition')
            if sampled is not None:return sampled
            from .visibility_recovery import recover_splitter_steps
            try:
                return (yield from recover_splitter_steps(self,group,context,original))
            except ValueError as recovery_failure:
                if recovery_failure is original:raise
                raise original from recovery_failure
        except (QuadChartCellBudgetError,QuadChartLayerBudgetError,QuadChartCoreError) as original:
            if self.four_sided or not require_quality:
                raise
            if getattr(group.physical_layout,'original_lead_joins',()) and PhysicalHoleCuts.filled_eligible(group):
                # The short auxiliary lead can concentrate radial layers on
                # one side of a large compound. Try the principal-axis cuts
                # with the exact same source, seams and cell/quality limits.
                try:
                    return (yield from self._filled_source_steps(group,context,group,str(original),source_corridors=False))
                except ValueError:
                    pass
            sampled=yield from try_primary_sampling_steps(self,group,context,original,'primary chart budget')
            if sampled is not None:return sampled
            # A finite radial-layer budget is not a physical boundary defect.
            # The existing reflex cuts can also help ordinary multi-arm rims
            # below their cheap preselection threshold. Try that same bounded
            # construction after a typed layer failure, preserving every rim.
            try:
                result = yield from self._reflex_steps(group, context, [dict(reason=str(original))])
            except ValueError as alternative:
                from .compound_chart_recovery import recover
                try:
                    return recover(self,group,context,[dict(reason=str(original)),dict(reason=str(alternative))])
                except ValueError:
                    pass
                try:
                    return self._piecewise_ordinary(group, context, str(original)+'; reflex: '+str(alternative))
                except ValueError as sampling_failure:
                    from .source_exterior_sampling import eligible as sampling_eligible
                    if sampling_eligible(group,context):
                        return (yield from recover_sampling_steps(self,group,context,original))
                    from .ordinary_source_prefix_atlas import native_eligible
                    if native_eligible(group):
                        prefix = yield from self._ordinary_source_prefix_steps(group,context,str(original))
                        if prefix is not None:return prefix
                    # Exhaust the previous layouts first. A short physical edge
                    # can make even a long straight internal cut unmeshable
                    # with uniform samples. Try one bounded, graded partition.
                    if longitudinal and len(group.loops) == 1:
                        try:
                            return (yield from self._longitudinal_steps(group, context,
                                [dict(reason=str(original))], grade_cuts=True))
                        except ValueError:
                            pass
                    raise original from sampling_failure
            name=('budget_reflex_fallback' if isinstance(original,(QuadChartCellBudgetError,QuadChartLayerBudgetError))
                  else 'radial_core_reflex_fallback')
            result.metadata[name] = dict(radial_failure=str(original),
                physical_boundary_changed=False, cell_budget=self.max_cells)
            return result
        if not require_quality or not result.metadata.get('initial_chart_failures'):
            return result
        # Elongated forks need longitudinal charts rather than radial fans.
        # This bounded alternative is tried only after the original chart has
        # failed its quality contract; successful existing charts are unchanged.
        if not self.four_sided:
            try:
                return (yield from self._longitudinal_steps(group, context, result.metadata['initial_chart_failures']))
            except ValueError as failure:
                result.metadata['longitudinal_chart_failure'] = str(failure)
            try:
                return (yield from self._reflex_steps(group, context, result.metadata['initial_chart_failures']))
            except ValueError as failure:
                result.metadata['reflex_chart_failure'] = str(failure)
        # A partition cut is computational: after assembly its vertices are
        # interior degrees of freedom. Keeping that cut fixed during each
        # leaf's repair can prevent an otherwise valid global quad chart.
        # Reuse the first positive charts; do not repeat their construction or
        # proxy relaxation merely to suppress a final leaf quality exception.
        # Actual physical boundaries remain exact.
        try:
            mesh, details = yield from self._pavement_steps(result.mesh, retry_rotations=(self.four_sided
                and group.physical_layout is not None and len(group.loops) > 1))
        except QuadChartGradingError as original:
            if not self.four_sided:
                from .source_exterior_sampling import tiny_auxiliary_edges
                failed_cells = ((original.details or {}).get('final') or {}).get('cells_above_ratio_limit',0)
                from .finite_scope_charts import CollarTrial
                grader = CollarTrial.contact_grader(failed_cells)
                if (grader is not None and original.candidate is not None
                        and PhysicalHoleCuts.filled_eligible(group) and group.claims
                        and tiny_auxiliary_edges(group,context.network.settings)):
                    # A short generated contact can stall a global line search.
                    # Repair the existing positive chart before rebuilding its
                    # source-proven perimeter with a different sampling phase.
                    try:
                        mesh, repair = yield from grader(original.candidate, self.max_cells)
                    except ValueError as failure:
                        reason = 'independent_vertex_failure' if failed_cells > 256 else 'local_grading_failure'
                        original.details = dict(original.details, **{reason: str(failure)})
                    else:
                        result.mesh = mesh
                        result.metadata = dict(result.metadata, quality=mesh.validate(),
                            total_quads=len(mesh.quads), assembled_quality_correction=repair,
                            previous_chart_failure=str(original), block_metadata_phase='BEFORE_ASSEMBLED_CORRECTION')
                        return result
                sampled=yield from try_primary_sampling_steps(self,group,context,original,'primary assembled grading')
                if sampled is not None:return sampled
            if not self.four_sided and PhysicalHoleCuts.filled_eligible(group):
                try:
                    return (yield from self._filled_source_steps(group, context, result.partition.group, str(original)))
                except ValueError as failure:
                    original.details = dict(original.details or {}, filled_source_failure=str(failure))
            from .corner_seed import CornerBandSeed
            try:
                alternative = CornerBandSeed(self.patterns, max_cells=self.max_cells).build(group, context, self.partitioner)
            except ValueError as failure:
                try:
                    return self._piecewise_ordinary(group, context, str(original)+'; corner seed: '+str(failure))
                except ValueError as sampling_failure:
                    if not self.four_sided:
                        from .compound_chart_recovery import recover_longitudinal_steps
                        try:
                            return (yield from recover_longitudinal_steps(self,group,context,
                                [dict(reason=str(original)),dict(reason=str(failure)),
                                 dict(reason=str(sampling_failure))]))
                        except ValueError:
                            pass
                        from .compound_chart_recovery import recover_source_reflex_steps
                        try:
                            return (yield from recover_source_reflex_steps(self,group,context,
                                [dict(reason=str(original)),dict(reason=str(failure)),
                                 dict(reason=str(sampling_failure))]))
                        except ValueError:
                            pass
                        from .source_exterior_sampling import eligible as sampling_eligible
                        if sampling_eligible(group,context):
                            return (yield from recover_sampling_steps(self,group,context,original))
                    previous=f'{original}; corner seed: {failure}; piecewise sampling: {sampling_failure}'
                    try:
                        prefix = yield from self._ordinary_source_prefix_steps(group,context,previous)
                    except ValueError as prefix_failure:
                        raise QuadChartGradingError(previous+'; ordinary source prefix: '+str(prefix_failure)) from original
                    if prefix is not None:return prefix
                    raise QuadChartGradingError(previous) from original
            alternative.metadata = dict(alternative.metadata, previous_chart_failure=str(original))
            return alternative
        result.mesh = mesh
        for li, hole in tuple(result.holes.items()):
            if (self.four_sided and group.physical_layout is not None and len(group.loops) > 1
                    and hole.mesh.validate()['maximum_edge_ratio'] <= 8.):
                stored = hole.mesh.with_positions(publication_coordinates(hole.mesh.xyz, 1., physical=True)).validate()
                if stored['maximum_edge_ratio'] <= 8.:
                    hole.metadata = dict(hole.metadata, stored_quality=stored,
                        grass_quality_contract='positive corners and edge ratio <=8')
                    continue
            try:
                hole.mesh, correction = yield from self._correct_steps(hole.mesh, retry_rotations=(self.four_sided
                    and group.physical_layout is not None and len(group.loops) > 1))
            except QuadChartGradingError as original:
                if not (self.four_sided and group.physical_layout is not None and len(group.loops) > 1):
                    raise
                refinement = result.metadata.get('separator_rim_refinement') or {}
                if refinement.get('retained_qualified_rims') and original.candidate is not None:
                    from .local_quad_grading import grade_steps
                    remaining = self.max_cells - len(mesh.quads) - sum(len(other.mesh.quads)
                        for index, other in result.holes.items() if index != li)
                    for narrow in (False, True):
                        try:
                            disk, correction = yield from grade_steps(original.candidate, remaining, narrow_grass_disk=narrow)
                        except ValueError:
                            continue
                        hole.mesh = disk
                        hole.metadata = dict(hole.metadata, assembled_quality_correction=correction,
                                             quality=disk.validate())
                        break
                    else:
                        disk = None
                    if disk is not None:
                        result.metadata['total_quads'] = len(mesh.quads) + sum(len(h.mesh.quads) for h in result.holes.values())
                        continue
                if not getattr(self, 'recover_grass', False):
                    from .physical_hole_cuts import PhysicalHoleCuts
                    policy = self.partitioner.policy
                    family = ((policy.source_corridors, policy.hole_bridges, policy.existing_vertices)
                              if isinstance(policy, PhysicalHoleCuts) else None)
                    raise GrassChartGradingError(str(original), family=family,
                        candidate=original.candidate, details=original.details) from original
                from .hole_banded_chart import recover_failed_grass
                try:
                    mesh = recover_failed_grass(self, result, li, original)
                except ValueError as failure:
                    original.details = dict(original.details or {}, banded_grass_failure=str(failure))
                    raise original from failure
                continue
            hole.metadata = dict(hole.metadata, assembled_quality_correction=correction,
                                 quality=hole.mesh.validate())
        result.metadata = dict(result.metadata, quality=mesh.validate(),
            assembled_quality_correction=details,
            block_metadata_phase='BEFORE_ASSEMBLED_CORRECTION')
        if details.get('positive_assembled_repair'):
            result.metadata['positive_assembled_repair'] = details['positive_assembled_repair']
        return result

    def _correct(self, mesh, *, retry_rotations=False):
        return drain_steps(self._correct_steps(mesh, retry_rotations=retry_rotations))

    def _pavement_steps(self, mesh, *, retry_rotations):
        if self.rim_trial is None:
            return (yield from self._correct_steps(mesh, retry_rotations=retry_rotations))
        return (yield from self.rim_trial.retry_steps(lambda trial: self._correct_steps(
            mesh, retry_rotations=retry_rotations, rim_trial=trial)))

    def _correct_steps(self, mesh, *, retry_rotations=False, rim_trial=None):
        from .quad_rotations import QuadEdgeRotations
        from .quad_charts import FixedRimQuality
        from .quality_correction import QuadShapeCorrection
        correction = QuadShapeCorrection(max_cells=self.max_cells,
            max_iterations=64 if self.repair_budget is not None else 2500)
        _, initial, _ = correction.evaluate(mesh.xyz[:, :2], mesh.quads)
        if correction.qualified(initial):
            return mesh, dict(qualified=True, iterations=0, initial=initial, final=initial,
                              exact_fixed_rim=True, stop='already_qualified')
        if self.pavement_trial is not None and rim_trial is None:
            repaired = yield from self.pavement_trial.correct_steps(self, mesh)
            if repaired is not None:
                return repaired, dict(qualified=True, local_pavement=True, exact_fixed_rim=True)
        seed, rotations = yield from QuadEdgeRotations(max_passes=8, max_cells=self.max_cells).improve_steps(
            mesh, FixedRimQuality(iterations=self.quality_iterations, power=2), rim_trial=rim_trial)
        candidate, details = yield from correction.improve_steps(seed)
        if (retry_rotations and not details['qualified'] and details['final'] is not None
                and details['final']['cells_above_ratio_limit'] <= 8
                and details['final']['maximum_edge_ratio'] <= 10.):
            rotated, final_rotations = yield from QuadEdgeRotations(max_passes=4, max_cells=self.max_cells).improve_steps(
                candidate, FixedRimQuality(iterations=min(100, self.quality_iterations), power=2), rim_trial=rim_trial)
            improved, final_correction = yield from correction.improve_steps(rotated)
            if final_correction['qualified']:
                return improved, dict(final_correction, seed_rotations=rotations,
                    previous_correction=details, final_rotations=final_rotations)
        if not details['qualified']:
            try:
                repaired, repair = yield from self._repair_positive_candidate_steps(candidate)
            except ValueError as failure:
                details = dict(details, bounded_repair_failure=str(failure))
            else:
                return repaired, dict(qualified=True, previous_correction=details,
                    seed_rotations=rotations, positive_assembled_repair=repair, exact_fixed_rim=True)
            raise QuadChartGradingError('Assembled direct quad chart needs better grading: correction exhausted its finite budget',
                candidate=candidate, details=dict(details, seed_rotations=rotations))
        return candidate, dict(details, seed_rotations=rotations)

    def _cell_collars_steps(self, mesh):
        """Repair a small number of positive cells with all old vertices fixed."""
        if self.repair_budget is not None:
            from .finite_scope_charts import grade_fixed_cells_steps
            return (yield from grade_fixed_cells_steps(mesh, self.patterns,
                max_cells=self.max_cells, repair_budget=self.repair_budget))
        bad = np.zeros(len(mesh.quads), bool)
        for xy in (mesh.xyz[:, :2], publication_coordinates(mesh.xyz, 1., physical=True)[:, :2]):
            points = xy[mesh.quads]
            edge = np.roll(points, -1, axis=1)-points
            lengths = np.linalg.norm(edge, axis=-1)
            jac = cross(edge, np.roll(edge, -1, axis=1))
            denominator = lengths*np.roll(lengths, -1, axis=1)
            sine = np.divide(jac, denominator, out=np.zeros_like(jac), where=denominator > 0.)
            ratio = np.divide(lengths.max(axis=1), lengths.min(axis=1),
                out=np.full(len(lengths), np.inf), where=lengths.min(axis=1) > 0.)
            bad |= (ratio > 8.) | (jac.min(axis=1) <= 1e-10) | (sine.min(axis=1) < .03)
        if not 1 <= np.count_nonzero(bad) <= 64:
            raise ValueError('Fixed-cell collar repair exceeds its candidate budget')
        from .finite_scope_charts import grade_fixed_cells_steps
        return (yield from grade_fixed_cells_steps(mesh, self.patterns, max_cells=self.max_cells,
                                                 limited_collars=self.limited_collars))

    def _repair_positive_candidate(self, mesh):
        return drain_steps(self._repair_positive_candidate_steps(mesh))

    def _repair_positive_candidate_steps(self, mesh):
        try:
            candidate, mapping, details = yield from self._cell_collars_steps(mesh)
        except ValueError:
            if self.repair_budget is not None:
                raise
            from .interior_quad_refinement import InteriorQuadRefinement
            candidate, mapping, details = yield from InteriorQuadRefinement(self.patterns,
                max_cells=self.max_cells).improve_steps(mesh)
        if len(mapping) != len(mesh.xyz) or len(np.unique(mapping)) != len(mapping):
            raise ValueError('Positive chart repair lost original vertex identity')
        # Keep every pre-existing vertex ID so external profile aliases and
        # boundary references need no reinterpretation after topology repair.
        extra = np.flatnonzero(~np.isin(np.arange(len(candidate.xyz)), mapping))
        order = np.r_[mapping, extra]
        inverse = np.empty(len(order), dtype=np.int32)
        inverse[order] = np.arange(len(order), dtype=np.int32)
        result = Mesh(candidate.xyz[order], inverse[candidate.quads], candidate.material,
            {key: inverse[ids] for key, ids in candidate.seams.items()}, dict(candidate.uv_layers))
        from .four_side_charts import quality
        report = quality(result)
        stored = quality(result.with_positions(publication_coordinates(result.xyz, 1., physical=True)))
        if (max(report['maximum_edge_ratio'], stored['maximum_edge_ratio']) > 8.
                or min(report['minimum_corner_sine'], stored['minimum_corner_sine']) < .03):
            raise ValueError('Positive chart repair fails physical or stored quality')
        return result, dict(details, quality=report, stored_quality=stored,
                            original_vertex_ids_preserved=True)

    def _build(self, group, context, *, require_quality):
        return drain_steps(self._build_steps(group,context,require_quality=require_quality))

    def _block_steps(self, group, partition, samples, radial, require_quality):
        from .quad_charts import QuadChartQualityError
        assembly, reports, failures, total = Assembler(), [], [], 0
        for index, (block, rim) in enumerate(zip(partition.blocks, samples.rims)):
            yield
            chart = LayeredQuadChart(self.patterns, spacing=self.spacing,
                max_cells=self.max_cells - total, quality_iterations=self.quality_iterations)
            chart.fit_probe = self.fit_probe
            chart.local_rows = self.local_rows
            trial = self.pavement_trial
            if trial is not None and not trial.disk_attempted and not self.four_sided and len(samples.rims) == 1:
                from .ring_disk import eligible
                if eligible(self, group, samples):
                    chart.disk_trial = trial
            try:
                if self.four_sided:
                    from .four_side_charts import FourSidedQuadChart
                    try:
                        result = yield from FourSidedQuadChart(self.patterns,max_cells=self.max_cells-total,
                            quality_iterations=self.quality_iterations).build_steps(samples.xy[list(rim)])
                    except ValueError as four_failure:
                        result = None
                        if self.repair_individual_blocks and self._repairable_leaf(group):
                            try:
                                from .finite_scope_charts import fixed_rim_chart_steps
                                result = yield from fixed_rim_chart_steps(samples.xy[list(rim)], self.patterns,
                                    max_cells=self.max_cells-total, repair_budget=self.repair_budget,
                                    collar_budget=self.collar_budget, limited_collars=self.limited_collars)
                            except ValueError:
                                pass
                        if result is None:
                            try:
                                result = yield from chart.build_steps(samples.xy[list(rim)], require_quality=True)
                            except QuadChartQualityError as radial_failure:
                                if (not self._repairable_leaf(group)
                                        and (group.physical_layout is None or len(group.loops) == 1)):
                                    raise ValueError(f'No qualified direct leaf chart: {four_failure}; {radial_failure}') from radial_failure
                                # Computational cuts remain interior degrees
                                # of freedom after assembly. The full chart
                                # must still pass its final shape correction.
                                result = radial_failure.result
                                failures.append(dict(block=index, reason=f'{four_failure}; {radial_failure}'))
                else:
                    mode = getattr(trial, 'compact_mode', None)
                    if mode:
                        if (len(samples.rims) > 8 or not 32 <= len(rim) <= 256
                                or (mode == 'mixed' and len(samples.rims) != 1)):
                            raise ValueError('Unsupported compact ring dimensions')
                        chart.compact_mode = mode
                    result = yield from radial(chart, samples.xy[list(rim)])
            except QuadChartQualityError as exc:
                if not require_quality:
                    raise
                from .four_side_charts import FourSidedQuadChart
                try:
                    result = yield from FourSidedQuadChart(self.patterns, max_cells=self.max_cells - total,
                        quality_iterations=min(100, self.quality_iterations)).build_steps(samples.xy[list(rim)])
                except ValueError as alternative:
                    result = exc.result
                    failures.append(dict(block=index, reason=f'{exc}; {alternative}'))
            total += len(result.mesh.quads)
            keys = [('partition', int(node)) for node in rim]
            keys.extend(('block', index, i) for i in range(len(rim), len(result.mesh.xyz)))
            assembly.add(result.mesh.xyz, result.mesh.quads, keys)
            reports.append(dict(owners=[owner.text() for owner in block.owners], **result.metadata))
        mesh = assembly.mesh()
        mesh.seams = {li: np.array([assembly.lookup[('partition', int(node))] for node in loop], dtype=np.int32)
                      for li, loop in enumerate(samples.boundary_loops)}
        boundary_refs = {assembly.lookup[('partition', int(node))]: ref for node, ref in samples.boundary_refs.items()}
        return mesh, boundary_refs, reports, failures, total

    def _build_steps(self, group, context, *, require_quality, radial_probe=None, grade_cuts=False,
                     shared_blocks=False, max_samples=None):
        def radial(chart, boundary):
            if radial_probe is None:
                return chart.build_steps(boundary, require_quality=require_quality)
            return radial_probe.build_steps(chart, boundary, require_quality=require_quality)

        from .sampling import AnalyticalBoundarySampler
        from .quad_charts import QuadChartQualityError
        options = {} if max_samples is None else dict(max_samples=max_samples)
        sampler = AnalyticalBoundarySampler(tolerance=context.network.settings.curve_tolerance,
            spacing=self.spacing, piecewise=self.piecewise_sampling, **options)
        mode = getattr(self.pavement_trial, 'compact_mode', None)
        if mode == 'mixed':
            group = yield from sampler.build_steps(group, thin_straights=True)
            xy = group.loops[0].xy
            if (not 32 <= len(xy) <= 256 or len(xy) + sampler.removed_samples >= 1024
                    or np.min(np.linalg.norm(np.roll(xy, -1, 0) - xy, axis=1)) < self.spacing/8.):
                raise ValueError('Unsupported compact mixed rim')
        else:
            group = yield from sampler.build_steps(group)
        if not mode and self.curb_probe is not None and self.curb_probe.costly_rim(group):
            yield self.curb_probe
        yield
        policy = self.partitioner.policy
        from .physical_hole_cuts import PhysicalHoleCuts
        # A specialized cuts() override can support a different domain from
        # the inherited multi-rim generator. Honor it through the partitioner.
        if isinstance(policy, PhysicalHoleCuts) and type(policy).cuts is PhysicalHoleCuts.cuts:
            cuts = yield from policy.cuts_steps(group, context)
            yield
            partition = yield from self.partitioner.build_steps(group, context, prepared_cuts=cuts)
        else:
            partition = yield from self.partitioner.build_steps(group, context)
        if self.four_sided:
            from .longitudinal_cuts import even_sided_partition
            partition=even_sided_partition(partition, max_nodes=self.partitioner.max_nodes)
        samples = partition.sample(self.spacing, grade_cuts=grade_cuts)
        if shared_blocks:
            from .shared_quad_blocks import assemble_steps
            samples, mesh, boundary_refs, reports = yield from assemble_steps(self, partition, samples)
            failures, total = [], len(mesh.quads)
        else:
            mesh, boundary_refs, reports, failures, total = yield from self._block_steps(
                group, partition, samples, radial, require_quality)
        separator_refinement = None
        if self.four_sided and group.physical_layout is not None and len(group.loops) > 1:
            from .hole_rim_refinement import grade_hole_mesh_steps
            if require_quality:
                try:
                    yield
                    mesh, pavement_seed_correction = yield from self._pavement_steps(mesh, retry_rotations=True)
                except QuadChartGradingError as failure:
                    from .physical_hole_cuts import PhysicalHoleCuts
                    policy = self.partitioner.policy
                    if (failure.candidate is None or len(group.loops) < 3 or
                            not getattr(group.physical_layout, 'source_cycle_full_width_proof', None) or
                            not isinstance(policy, PhysicalHoleCuts)):
                        raise
                    if policy.source_corridors and policy.hole_bridges:
                        from .fixed_rim_quad_repair import recover_steps
                        try:
                            mesh, report = yield from recover_steps(failure.candidate, self.max_cells)
                        except ValueError as rejected:
                            raise failure from rejected
                        pavement_seed_correction = dict(fixed_rim_quad_repair=report)
                    elif not (policy.source_corridors or policy.existing_vertices or policy.hole_bridges):
                        from .local_quad_grading import grade_steps
                        mesh, pavement_seed_correction = yield from grade_steps(failure.candidate, self.max_cells)
                    else:
                        raise
            if require_quality and ('local_adjustments' in pavement_seed_correction
                                    or 'fixed_rim_quad_repair' in pavement_seed_correction):
                # This pavement already meets both precision contracts on its
                # original island rims. Let the disk builders consume those
                # rims directly. Any disk requesting more points must still go
                # through the shared conforming attachment and exact seam check.
                separator_refinement = dict(rounds=[], exact_polygon=True, retained_qualified_rims=True)
                fixed_guides = np.empty(0, dtype=np.int32)
            else:
                mesh, boundary_refs, separator_refinement, fixed_guides = yield from grade_hole_mesh_steps(mesh, boundary_refs, group,
                    self.patterns, max_cells=self.max_cells)
            if require_quality:
                from .quality_correction import QuadShapeCorrection
                mesh, local_correction = yield from QuadShapeCorrection(max_cells=self.max_cells).improve_steps(mesh,
                    fixed_vertices=fixed_guides)
                local_refinements = []
                attachment_recovery=getattr(self,'recover_separator_attachment_steps',None)
                attachment_seed=(mesh.with_positions(mesh.xyz.copy()),dict(boundary_refs),fixed_guides.copy()) if attachment_recovery is not None else None
                for _ in range(2):
                    if local_correction['qualified']:
                        break
                    points = mesh.xyz[mesh.quads, :2]
                    lengths = np.linalg.norm(np.roll(points, -1, axis=1)-points, axis=2)
                    selected = np.flatnonzero(lengths.max(axis=1)/lengths.min(axis=1) > 8.)
                    if not len(selected) or len(selected) > 64:
                        break
                    from .refinement import QuadRefiner
                    mesh, remap = yield from QuadRefiner(self.patterns, max_cells=self.max_cells).refine_steps(mesh, selected,
                        lambda xy: np.zeros(len(xy)))
                    boundary_refs = {int(remap[node]): ref for node, ref in boundary_refs.items()}
                    fixed_guides = remap[fixed_guides]
                    mesh, local_correction = yield from QuadShapeCorrection(max_cells=self.max_cells).improve_steps(mesh,
                        fixed_vertices=fixed_guides)
                    local_refinements.append(dict(selected=len(selected), quads=len(mesh.quads),
                        correction=local_correction))
                if not local_correction['qualified']:
                    if attachment_recovery is None:
                        raise ValueError('Separator-rim quad refinement needs better local grading')
                    mesh, boundary_refs, fixed_guides, local_correction = yield from attachment_recovery(
                        *attachment_seed,local_correction,local_refinements)
                separator_refinement = dict(separator_refinement, pavement_seed_correction=pavement_seed_correction,
                    local_correction=local_correction, local_refinements=local_refinements)
            total = len(mesh.quads)
        quality = mesh.validate()
        unique, counts = _edge_counts(mesh)
        if (len(mesh.xyz) - len(unique) + len(mesh.quads) != 2 - len(group.loops)
                or not set(counts).issubset({1, 2})
                or int(np.sum(counts == 1)) != sum(map(len, mesh.seams.values()))):
            raise ValueError('Compound quad charts do not form the required conforming pavement region')
        holes, prescribed_hole_rims = {}, {}
        for li, loop in enumerate(group.loops):
            if not loop.hole:
                continue
            rim = samples.boundary_loops[li][::-1]
            yield
            hole_boundary = mesh.xyz[mesh.seams[li], :2][::-1]
            chart = LayeredQuadChart(self.patterns, spacing=self.spacing,
                max_cells=self.max_cells - total, quality_iterations=self.quality_iterations)
            try:
                if self.four_sided and group.physical_layout is not None:
                    from .four_side_charts import FourSidedQuadChart
                    try:
                        result = yield from FourSidedQuadChart(self.patterns, max_cells=self.max_cells-total,
                            quality_iterations=self.quality_iterations).build_steps(hole_boundary)
                    except ValueError:
                        from .hole_disk_chart import build_hole_disk_steps
                        try:
                            result = yield from build_hole_disk_steps(self.patterns, hole_boundary, self.spacing,
                                self.max_cells-total, self.quality_iterations)
                        except ValueError:
                            if 'fixed_rim_quad_repair' in pavement_seed_correction:
                                from .fixed_rim_quad_repair import grass_disk_steps
                                try:
                                    result = yield from grass_disk_steps(self.patterns, hole_boundary,
                                                                         self.spacing, self.max_cells - total)
                                except ValueError:
                                    pass
                                else:
                                    total += len(result.mesh.quads)
                                    holes[li] = result
                                    continue
                            try:
                                result = self._fibre_hole(hole_boundary,self.max_cells-total)
                            except ValueError:
                                result = yield from chart.build_steps(hole_boundary, require_quality=require_quality)
                            else:
                                if result.metadata['added_boundary_samples']:
                                    prescribed_hole_rims[li] = result.mesh.xyz[result.mesh.seams[0], :2]
                else:
                    result = yield from radial(chart, hole_boundary)
            except QuadChartQualityError as exc:
                if not require_quality:
                    raise
                result = exc.result
                failures.append(dict(hole=li, reason=str(exc)))
            result.mesh.material = 'grass'
            total += len(result.mesh.quads)
            holes[li] = result
        prescribed_refinement = None
        if prescribed_hole_rims:
            from .conforming_boundary_refinement import refine
            grass_cells = sum(len(hole.mesh.quads) for hole in holes.values())
            mesh, boundary_refs, _, prescribed_refinement = refine(mesh, boundary_refs, group,
                self.patterns, prescribed_hole_rims, max_cells=self.max_cells-grass_cells)
            if require_quality:
                yield
                mesh, correction = yield from self._correct_steps(mesh, retry_rotations=True)
                prescribed_refinement = dict(prescribed_refinement, assembled_correction=correction)
            quality = mesh.validate()
            total = len(mesh.quads)+grass_cells
            unique, counts = _edge_counts(mesh)
            if (len(mesh.xyz)-len(unique)+len(mesh.quads) != 2-len(group.loops)
                    or not set(counts).issubset({1, 2})
                    or int(np.sum(counts == 1)) != sum(map(len, mesh.seams.values()))):
                raise ValueError('Prescribed separator refinement changed pavement topology')
            for li, hole in holes.items():
                expected = mesh.xyz[mesh.seams[li], :2][::-1]
                rim = hole.mesh.xyz[hole.mesh.seams[0], :2]
                starts = np.flatnonzero(np.all(rim == expected[0], axis=1))
                if len(starts) != 1:
                    raise ValueError('Prescribed separator chart lost its shared physical seam')
                ids = np.roll(hole.mesh.seams[0], -int(starts[0]))
                if not np.array_equal(hole.mesh.xyz[ids, :2], expected):
                    raise ValueError('Prescribed separator and pavement rims do not match exactly')
                hole.mesh.seams[0] = ids
        return CompoundChartResult(mesh, holes, partition, samples, boundary_refs,
            dict(planar_only=True, members=[key.text() for key in group.members], blocks=reports,
                 quality=quality, total_quads=total, holes=len(holes), area_error=partition.area_error,
                 initial_chart_failures=failures,
                 chart_policy=type(self.partitioner.policy).__name__,
                 source_width_visibility=getattr(self.partitioner.policy, 'visibility_source_proof', None),
                 separator_rim_refinement=separator_refinement,
                 prescribed_hole_refinement=prescribed_refinement,
                 **(dict(piecewise_curve_bounds=sampler.curve_reports) if self.piecewise_sampling else {}),
                 construction=('physical-rim cuts with direct four-sided and local radial quad charts' if self.four_sided
                               else 'source boundary ownership cuts with direct layered quad charts')))
