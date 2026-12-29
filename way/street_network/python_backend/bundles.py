"""Topology-owned Bundle regions sharing the actual pavement boundary samples.

The separated branch uses ruled members and four-sided direct quad patterns.
It never constructs a hand-drawn median outline or triangulates a polygon.
Intersection incidence selects the rounded caps; spatial proximity cannot
silently attach a separator to an unrelated road. More complex union branches
must explicitly replace this branch when pavement interiors overlap.
"""
from dataclasses import dataclass, replace
import math
import numpy as np
from .intersections import IntersectionProvider
from .mesh import Mesh, cross
from .model import End, Key
from .providers import Part, RoadSampling
from .profiles import plateau_extension
from .updates import CooperativeBuild, FeatureProvider, Task, drain_steps, numerical_time_slices


def _join(*parts):
    result = []
    for part in parts:
        part = np.asarray(part)
        if not len(part):
            continue
        if result:
            if np.linalg.norm(result[-1][-1] - part[0]) > 1e-7:
                raise ValueError('Explicit Bundle boundary incidences do not meet')
            part = part[1:]
        if len(part):
            result.append(part)
    return np.concatenate(result)


def _beziers(path):
    if isinstance(path, CenterlineRange):
        return path.curves
    if path.exact:
        return [np.linspace(a, b, 4) for a, b in zip(path.points, path.points[1:])]
    return [np.array((p, p + a / 3., p + (2. * a + b) / 3., p + a + b + c))
            for p, a, b, c in path.coefficients]


@dataclass(frozen=True)
class CenterlineRange:
    """Exact polynomial restrictions to the visible, junction-trimmed span."""
    curves: tuple

    @classmethod
    def build(cls, path, first, last):
        if first < -1e-8 or last > path.length + 1e-8 or last <= first + 1e-8:
            raise ValueError('Centerline separation needs a positive visible station span')
        a, b = float(path.parameter(first)), float(path.parameter(last))
        curves = []
        for i, (lo, hi) in enumerate(zip(path.knots, path.knots[1:])):
            start, end = max(a, lo), min(b, hi)
            if end <= start + 1e-12:
                continue
            u, v = (start - lo) / (hi - lo), (end - lo) / (hi - lo)
            if path.exact:
                p, q = path.jet(np.array((start, end)))[0]
                curves.append(np.linspace(p, q, 4))
            else:
                p, d, e, f = path.coefficients[i]
                point = lambda t: p + t * (d + t * (e + t * f))
                derivative = lambda t: d + t * (2. * e + 3. * t * f)
                curves.append(np.array((point(u), point(u) + (v - u) / 3. * derivative(u),
                    point(v) - (v - u) / 3. * derivative(v), point(v))))
        return cls(tuple(curves))


def _split(curve):
    a, b, c = .5 * (curve[:-1] + curve[1:])
    d, e = .5 * (a + b), .5 * (b + c)
    f = .5 * (d + e)
    return np.array((curve[0], a, d, f)), np.array((f, e, c, curve[-1]))


def _point_distance(points, a, b):
    delta = b - a
    length2 = float(delta @ delta)
    t = np.clip((points - a) @ delta / max(length2, 1e-30), 0., 1.)
    return np.linalg.norm(points - a - t[:, None] * delta, axis=1)


def _chord_distance(a, b):
    p, r, q, s = a[0], a[-1] - a[0], b[0], b[-1] - b[0]
    denominator = float(cross(r, s))
    if abs(denominator) > 1e-20:
        t, u = cross(q - p, s) / denominator, cross(q - p, r) / denominator
        if 0. <= t <= 1. and 0. <= u <= 1.:
            return 0.
    return min(float(_point_distance(a[[0, -1]], b[0], b[-1]).min()),
               float(_point_distance(b[[0, -1]], a[0], a[-1]).min()))


def certify_disjoint(first, second, tolerance=1e-5):
    """Conservative cubic-hull proof; never accept an unresolved contact.

    The convex hull is within the maximal control-to-chord distance of its
    chord. Chord distance minus both bounds therefore certifies separation.
    A bounded de Casteljau search resolves close curved cases independently
    of the much coarser visual mesh samples.
    """
    seeds = ((a, b, 0) for p in first for q in second for a in _beziers(p) for b in _beziers(q))
    pairs = []
    checks = 0
    while True:
        if not pairs:
            seed = next(seeds, None)
            if seed is None:
                break
            pairs.append(seed)
        a, b, depth = pairs.pop()
        checks += 1
        if checks > 200_000:
            raise ValueError('Bundle centerline separation exceeded its proof budget')
        gap = np.maximum(a.min(axis=0) - b.max(axis=0), b.min(axis=0) - a.max(axis=0))
        if np.any(gap > tolerance):
            continue
        error_a = float(_point_distance(a[1:-1], a[0], a[-1]).max())
        error_b = float(_point_distance(b[1:-1], b[0], b[-1]).max())
        distance = _chord_distance(a, b)
        if distance - error_a - error_b > tolerance:
            continue
        if distance + error_a + error_b <= tolerance:
            raise ValueError('Bundle centerlines cross or touch')
        if depth >= 28:
            raise ValueError('Bundle centerline contact cannot be safely resolved')
        if error_a >= error_b:
            pairs.extend((part, b, depth + 1) for part in _split(a))
        else:
            pairs.extend((a, part, depth + 1) for part in _split(b))
    return checks


def _road_rim(context, section_id, side):
    section = context.network.section_index[section_id]
    path, road = context[Key('path', section_id)], context[Key('road', section_id)]
    profile = context[Key('profile', section_id)]
    samples = RoadSampling.from_metadata(road.metadata).samples(path, context.network.settings)
    xy = path.point(samples, section.offset + side * .5 * section.width)
    z = np.full(len(samples), profile.datum + context.network.settings.exaggeration * float(profile.value(side)))
    from .transitions import extend_rim
    return extend_rim(context, section_id, side, np.column_stack((xy, z)))


@dataclass
class Member:
    path: tuple
    rim: np.ndarray
    ends: tuple

    @classmethod
    def build(cls, context, member, role):
        paths, rims = [], []
        previous = None
        for traversal in member.path:
            path = context[Key('path', traversal.section_id)]
            road = context[Key('road', traversal.section_id)]
            from .transitions import separator_range
            paths.append(CenterlineRange.build(path, *separator_range(path, road.metadata)))
            if previous is not None:
                a = previous.points[-1 if last_forward else 0]
                b = path.points[0 if traversal.forward else -1]
                if np.linalg.norm(a - b) > 1e-7:
                    raise ValueError('Consecutive Bundle Sections have inconsistent endpoint copies')
            side = (1 if role == 0 else -1) * (1 if traversal.forward else -1)
            rim = _road_rim(context, traversal.section_id, side)
            rims.append(rim if traversal.forward else rim[::-1])
            previous, last_forward = path, traversal.forward
        a, b = member.path[0], member.path[-1]
        ends = (End(a.section_id, 0 if a.forward else 1), End(b.section_id, 1 if b.forward else 0))
        return cls(tuple(paths), _join(*rims), ends)


@dataclass
class Cap:
    first: np.ndarray
    middle: np.ndarray
    last: np.ndarray
    attached: bool
    continuation: dict | None = None

    @classmethod
    def free(cls, a, b, count):
        return cls(a[None, :], np.linspace(a, b, count + 1), b[None, :], False)

    @classmethod
    def rounded(cls, curve):
        if len(curve) < 3:
            raise ValueError('A rounded Bundle cap needs an interior curve sample')
        middle = len(curve) // 2
        return cls(curve[:middle + 1], curve[middle:middle + 1], curve[middle:], True)

    @property
    def rim(self):
        return _join(self.first, self.middle, self.last)


class BundleProvider(FeatureProvider):
    source_kinds = frozenset(('bundle',))

    def tasks(self, network):
        from collections import defaultdict
        from .adjoining_separators import tasks as separator_join_tasks
        from .shared_traffic_islands import owners as island_owners
        from .ownership import PLAN, SURFACES_READY, has_junctions
        from .transitions import required, product_key
        from .separator_ports import PORTS, SeparatorPortIndex, PHYSICAL_PORT_BINDING_POLICY
        if network.bundles:
            port_deps = tuple(sorted({*(j.layout_key for j in network.intersections),
                                      *((PLAN, SURFACES_READY) if has_junctions(network) else ())}))
            yield Task(PORTS, port_deps, SeparatorPortIndex.build, version=PHYSICAL_PORT_BINDING_POLICY)
        from .bundle_merged_entrances import MergedEntrancePreparation, preparation_key
        merged_candidates = {candidate.id for candidate, crossing, runs in MergedEntrancePreparation.candidates(network)}
        joins = defaultdict(list)
        yield from separator_join_tasks(network, joins)
        islands = island_owners(network)
        # Compound ownership is resolved after task ordering. Make potential
        # open handoffs available, then project only local owners into Update.
        from .scope_medians import scope_roads
        handoffs = scope_roads(network) if network.bundles else {}
        for bundle in network.bundles:
            from .bundle_regions import continuation_sections
            boundary_sections = set(bundle.sections) | continuation_sections(network, bundle)
            attached = [j for j in (*network.intersections, *network.connections)
                        if any(e.section_id in boundary_sections for e in j.ends)]
            sections = boundary_sections.copy()
            sections.update(e.section_id for j in attached for e in j.ends)
            from .bundle_axis import plan, plan_steps
            from .bundle_ends import mouth_dependencies
            from .bundle_boundaries import dimensional_sites
            members = {t.section_id for m in bundle.members for t in m.path}
            ends = {End(visit.section_id, end) for member in bundle.members for visit in member.path for end in (0, 1)}
            full_ends = {end for junction in attached if len(junction.ends) > 2 for end in junction.ends}
            angular_ports = (len(bundle.members) == 2 and not bundle.interior_section_ids
                             and all(member.complete and len(member.path) == 1 for member in bundle.members)
                             and ends <= full_ends)
            internal_ports = (bool(bundle.interior_section_ids) and len(bundle.members) == 2
                              and all(member.complete for member in bundle.members))
            terminal_ports = (not bundle.interior_section_ids and len(bundle.members) == 2
                              and all(member.complete for member in bundle.members)
                              and any(len(member.path) > 1 for member in bundle.members))
            # Both the terminal prefix and the gapped body read original road
            # spans, including two-arm seams along each member and crossroad.
            prepares_spans = terminal_ports or internal_ports
            span_layouts = ()
            hydration_sections = sections.copy()
            if prepares_spans:
                from .routes import RouteTopology
                attachments = RouteTopology(network).attachments(network)
                span_sites = {site.key: site for sid in sections for site, end in attachments[sid]}
                span_layouts = tuple(site.layout_key for site in span_sites.values())
                hydration_sections.update(end.section_id for site in span_sites.values() for end in site.ends)
            local_plan_deps = {bundle.key,
                *(Key(kind, sid) for sid in members for kind in ('path', 'profile')),
                *(Key(kind, sid) for sid in sections for kind in ('path', 'profile') if prepares_spans),
                *mouth_dependencies(network, bundle),
                *(j.layout_key for j in dimensional_sites(network, bundle)),
                *(j.key for j in attached),
                *((PORTS,) if angular_ports or internal_ports or terminal_ports else ()),
                *((preparation_key(bundle),) if bundle.id in merged_candidates else ()),
                *((PLAN,) if has_junctions(network) else ())}
            hydration_deps = {*span_layouts,
                *(Key(kind, sid) for sid in hydration_sections for kind in ('path', 'profile') if prepares_spans)}
            plan_deps = tuple(sorted(local_plan_deps | hydration_deps))
            projected = tuple(sorted(hydration_deps - local_plan_deps))
            yield Task(Key('bundle_plan', bundle.id), plan_deps,
                CooperativeBuild(lambda context, source=bundle: plan(context, source),
                    lambda context, source=bundle: numerical_time_slices(plan_steps(context, source))),
                version=PHYSICAL_PORT_BINDING_POLICY+'-4-terminal-grass-slopes',
                signature=lambda context, source=bundle, dependencies=plan_deps,
                                 hydration=projected, local_sections=tuple(sorted(sections)):
                    self.plan_signature(context, source, dependencies,
                                        hydration_dependencies=hydration, local_sections=local_sections))
            yield Task(Key('bundle_pavement', bundle.id), (Key('bundle_plan', bundle.id),),
                lambda context, source=bundle: context[Key('bundle_plan', source.id)].pavement(context)
                    if context[Key('bundle_plan', source.id)].mode == 'union' else None)
            shared = tuple(joins[bundle.id])
            island = islands.get(bundle.id)
            prior = (Key('separator', island),) if island is not None and island != bundle.id else ()
            deps = tuple(sorted({bundle.key, PORTS, *shared, *prior, Key('bundle_plan', bundle.id), *(Key(kind, sid) for sid in sections
                for kind in ('path', 'profile', 'road')), *(j.layout_key for j in attached),
                *(product_key(j.key) for j in attached if required(network, j)),
                *((PLAN, SURFACES_READY) if has_junctions(network) else ())}))
            extra = handoffs.keys() - set(deps)
            yield Task(Key('separator', bundle.id), tuple(sorted((*deps, *extra))),
                CooperativeBuild(
                    lambda context, source=bundle, keys=shared, owner=island: self.build(context, source, keys, owner),
                    lambda context, source=bundle, keys=shared, owner=island:
                        numerical_time_slices(self.build_steps(context, source, keys, owner))),
                version='6-open-cap-shared-owner' if island == bundle.id else '6-open-cap-separator',
                signature=(lambda context, source=bundle, dependencies=deps, added=tuple(sorted(extra)):
                    self.signature(context, source, dependencies, added, handoffs)))

    @staticmethod
    def plan_signature(context, bundle, dependencies, *, hydration_dependencies=(), local_sections=()):
        from .ownership import PLAN, surface_key
        from .separator_ports import PORTS
        from .bundle_compounds import compound_owners
        # Finite strips must yield when a compound consumes their mouth. The
        # graph records that ownership dependency, while a distant compound
        # edit must not invalidate an unrelated Bundle plan.
        excluded = {PLAN, PORTS, *hydration_dependencies}
        # Hydration may need all sources at a potential far route attachment,
        # but those sources affect this Bundle only through a mouth reaching
        # its local Sections. Local Path/Profile records remain full inputs;
        # completed physical ports also retain their actual surface stamps.
        # Keep the broad graph edges for safe evaluation order, then project
        # the same actual mouth fields used by the carriageway consumer.
        mouths = []
        layouts = {key for key in hydration_dependencies if key.kind in ('mouths', 'seam_layout')}
        if layouts:
            from .providers import CarriagewayProvider
            from .routes import RouteTopology
            attachments = RouteTopology(context.network).attachments(context.network)
            for sid in local_sections:
                joins = tuple((site, end) for site, end in attachments[sid] if site.layout_key in layouts)
                if joins:
                    mouths.append((sid, CarriagewayProvider.signature(context, (), joins, sid)))
        physical = []
        if PORTS in dependencies:
            plan = context.products.get(PLAN)
            source_ids = set(local_sections or bundle.sections)
            owners = {((plan.owner(site.key) if plan is not None else None) or site.key)
                      for site in context.network.intersections
                      if any(end.section_id in source_ids for end in site.ends)}
            owners.update(compound_owners(context, bundle))
            physical = [(owner.text(), context.digest(surface_key(owner))) for owner in sorted(owners)]
        return ([(key.text(), context.digest(key)) for key in dependencies if key not in excluded],
                [owner.text() for owner in compound_owners(context, bundle)],
                context[PORTS].signature(local_sections or bundle.sections) if PORTS in dependencies else None,
                mouths, physical)

    @staticmethod
    def signature(context, bundle, dependencies, added=(), handoffs=None):
        from .ownership import PLAN, SURFACES_READY, surface_key
        from .bundle_compounds import compound_owners
        from .bundle_regions import continuation_sections
        from .separator_ports import PORTS
        continuations = continuation_sections(context.network, bundle)
        sections = set(bundle.sections) | continuations
        claims = sorted((other.id, [(m.complete, [(t.section_id, t.forward) for t in m.path])
                                    for m in other.members], other.interior_section_ids)
                        for other in context.network.bundles if continuations.intersection(other.sections))
        owners = compound_owners(context, bundle)
        if added and PLAN in context.products:
            plan = context[PLAN]
            # Include terminal ownership along derived continuations too.
            local = set(owners)
            for key in dependencies:
                if key.kind == 'road':
                    local.update(Key.parse(span['owner'])
                                 for span in context[key].metadata.get('compound_spans', ()))
            dependencies = (*dependencies, *(key for key in added if plan.owner(handoffs[key]) in local))
        signature = ([(key.text(), context.digest(key)) for key in dependencies
                      if key not in (PLAN, SURFACES_READY, PORTS)],
                     context[PORTS].signature(sections),
                     [(owner.text(), context.digest(surface_key(owner))) for owner in owners])
        return (*signature, claims) if claims else signature

    @staticmethod
    def cap(context, first, second, end, rim_coordinates=None, rim_source=None):
        from .separator_ports import PORTS
        ends = (first.ends[end], second.ends[end])
        ports = [context[PORTS].resolve(e) for e in ends]
        matches = [port.site if port is not None else None for port in ports]
        if not any(matches):
            if any(e in c.ends for c in (*context.network.intersections, *context.network.connections) for e in ends):
                raise ValueError('Attached Bundle endpoint has no visible pavement port; explicit continuation is required')
            return None
        if not all(matches):
            from .bundle_partial_caps import build
            return build(context, first, second, end, ports,
                         rim_coordinates=rim_coordinates, rim_source=rim_source)
        if matches[0].key == matches[1].key:
            junction = matches[0]
            layout = context[junction.layout_key]
            indices = [port.approach_index for port in ports]
            from .ownership import CompoundProduct, surface_key
            product = context.products.get(surface_key(junction.key))
            if isinstance(product, CompoundProduct):
                actual = [list(layout.approaches[i].path.trims(layout.outward_stations[i]).items())[-1][0]
                          for i in indices]
                return Cap.rounded(product.cap(*actual))
            for side, corner in enumerate(layout.corners):
                a, b = layout.approaches[indices[0]], layout.approaches[indices[1]]
                forward = corner.first is a and corner.second is b and a.profile.peak == -1. and b.profile.peak == 1.
                reverse = corner.first is b and corner.second is a and b.profile.peak == -1. and a.profile.peak == 1.
                if forward or reverse:
                    t = np.linspace(0., 1., layout.rows + 1)
                    xy, z = IntersectionProvider.band_surface(layout, side, t, np.zeros_like(t))
                    xyz = np.column_stack((xy, a.profile.datum + context.network.settings.exaggeration * z))
                    return Cap.rounded(xyz if forward else xyz[::-1])
            raise ValueError('A merge junction has no adjacent inner-profile curb cap')
        corners, others, coordinates = [], [], []
        for member_index, (endpoint, junction) in enumerate(zip(ends, matches)):
            layout = context[junction.layout_key]
            index = ports[member_index].approach_index
            approach = layout.approaches[index]
            outward_q = approach.profile.peak if rim_coordinates is None else rim_coordinates[member_index] * (1 if endpoint.end == 0 else -1)
            if outward_q not in (-1., 1.):
                raise ValueError('A Bundle cap must select an explicit physical carriageway side')
            preceding = outward_q == 1.
            side = (index - 1) % len(layout.approaches) if preceding else index
            corner = layout.corners[side]
            other = corner.first if preceding else corner.second
            def actual_end(index):
                a = layout.approaches[index]
                return list(a.path.trims(layout.outward_stations[index]).items())[-1][0]
            own_end = actual_end(index)
            other_end = actual_end(next(i for i, a in enumerate(layout.approaches) if a is other))
            from .ownership import CompoundProduct, surface_key
            product = context.products.get(surface_key(junction.key))
            if isinstance(product, CompoundProduct):
                corners.append(product.edge_cap(own_end, other_end, 1. if preceding else 0., 0. if preceding else 1.))
            else:
                t = np.linspace(0., 1., layout.rows + 1)
                xy, z = IntersectionProvider.band_surface(layout, side, t, np.zeros_like(t))
                ceiling = max(a.profile.rise for a in layout.approaches)
                xyz = np.column_stack((xy, approach.profile.datum + context.network.settings.exaggeration * np.clip(z, 0., ceiling)))
                # Orient both rims from the member peak to its crossroad.
                corners.append(xyz[::-1] if preceding else xyz)
            others.append(other_end)
            coordinates.append((-1 if preceding else 1) * (1 if other_end[1] == 0 else -1))
        if others[0][0] != others[1][0] or others[0][1] == others[1][1] or coordinates[0] != coordinates[1]:
            raise ValueError('Bundle end cap requires one explicit connecting crossroad Section')
        middle = (rim_source or _road_rim)(context, others[0][0], coordinates[0])
        if others[0][1] == 1:
            middle = middle[::-1]
        a, b = corners[0], corners[1][::-1]
        return Cap(a, middle, b, True)

    @classmethod
    def build(cls, context, bundle, join_keys=(), island_owner=None):
        return drain_steps(cls.build_steps(context, bundle, join_keys, island_owner))

    @classmethod
    def build_steps(cls, context, bundle, join_keys=(), island_owner=None):
        plan_key = Key('bundle_plan', bundle.id)
        plan = context[plan_key]
        if plan.mode == 'union':
            return plan.separator(context)
        if getattr(plan, '_finite_free_query', None) is not None:
            context.products[plan_key] = replace(plan, _finite_free_query=None, _finite_free_physical=None)
        if len(bundle.members) != 2 or not all(m.complete for m in bundle.members):
            raise ValueError('Separated Bundle branch requires two complete ordered members')
        shared_caps = {ends: cap for key in join_keys for ends, cap in context[key].items()}
        from .bundle_regions import interior_crossings
        interior_crossings(context.network, bundle)
        from .bundle_compounds import (CompoundBundleBuilder, compound_owners, has_internal_junction,
                                       has_consumed_sections)
        if has_consumed_sections(context, bundle) or compound_owners(context, bundle) or has_internal_junction(context.network, bundle):
            from .bundle_compounds import UnequalBundleVisibilityError
            try:
                if shared_caps:
                    return (yield from CompoundBundleBuilder.build_steps(context, bundle, shared_caps=shared_caps))
                return (yield from CompoundBundleBuilder.build_steps(context, bundle))
            except UnequalBundleVisibilityError as previous:
                from .wholly_owned_bundle import WhollyOwnedBundleSeparator,WhollyOwnedBundleUnavailable
                try:
                    return WhollyOwnedBundleSeparator.build(context,bundle)
                except WhollyOwnedBundleUnavailable:
                    raise previous
        members = tuple(Member.build(context, member, role) for role, member in enumerate(bundle.members))
        proof_checks = certify_disjoint(members[0].path, members[1].path)
        profiles = [context[Key('profile', t.section_id)] for m in bundle.members for t in m.path]
        if any(abs(p.datum - profiles[0].datum) > 1e-7 for p in profiles):
            raise ValueError('Bundle members require a common minimum height')
        caps = [shared_caps.get(tuple(m.ends[end] for m in members)) or cls.cap(context, *members, end)
                for end in (0, 1)]
        if island_owner is None or shared_caps:
            return (yield from cls.region_steps(context, bundle, members, caps, proof_checks))
        from .shared_traffic_islands import boundary_claim, covers_boundary
        claim = boundary_claim(context, bundle, members, caps)
        if claim is None:
            return (yield from cls.region_steps(context, bundle, members, caps, proof_checks))
        boundary, level, signature = claim
        if island_owner != bundle.id:
            owner = context[Key('separator', island_owner)]
            if owner is not None and owner.metadata.get('shared_island_boundary') == signature:
                return None  # The complete grass disk already has a scene owner.
        part = (yield from cls.region_steps(context, bundle, members, caps, proof_checks))
        if island_owner == bundle.id and covers_boundary(part.mesh, boundary, level):
            part.metadata['shared_island_boundary'] = signature
        return part

    @staticmethod
    def region(context, bundle, members, caps, proof_checks, *, correct_positive=False, compound=False):
        return drain_steps(BundleProvider.region_steps(context, bundle, members, caps, proof_checks,
                                                     correct_positive=correct_positive, compound=compound))

    @staticmethod
    def region_steps(context, bundle, members, caps, proof_checks, *, correct_positive=False, compound=False):
        from .scope_medians import ScopeCap, build_steps
        if any(isinstance(cap, ScopeCap) for cap in caps):
            return (yield from build_steps(context, bundle, members, caps, proof_checks))
        from .rounded_medians import rounded_steps, has_large_terminal_jump
        from .separator_surfaces import SeparatorChartUnavailable
        graded = has_large_terminal_jump(members, caps, context.network.settings.spacing)
        rounded_error = None
        if graded:
            try:
                result = yield from rounded_steps(context, bundle, members, caps, proof_checks, compound=compound)
            except ValueError as error:
                rounded_error = error
            else:
                if result is not None:
                    return result
        try:
            return (yield from BundleProvider._region_steps(context, bundle, members, caps, proof_checks,
                                          correct_positive=correct_positive))
        except SeparatorChartUnavailable:
            from .separator_panels import build_plateau
            if not graded:
                result = yield from rounded_steps(context, bundle, members, caps, proof_checks, compound=compound)
                if result is not None:
                    return result
            result = build_plateau(context, bundle, members, caps, proof_checks)
            if result is None:
                if rounded_error is not None:
                    raise rounded_error
                raise
            return result

    @staticmethod
    def _region(context, bundle, members, caps, proof_checks, *, correct_positive=False):
        return drain_steps(BundleProvider._region_steps(context, bundle, members, caps, proof_checks,
                                                      correct_positive=correct_positive))

    @staticmethod
    def _region_steps(context, bundle, members, caps, proof_checks, *, correct_positive=False):
        profiles = [context[Key('profile', t.section_id)] for m in bundle.members for t in m.path]
        open_ends = [i for i, cap in enumerate(caps) if cap is None]
        # A free end shares only its two endpoints with the pavement. The
        # quad disk needs compatible parity across the rim, not matching counts.
        member_intervals = sum(len(member.rim)-1 for member in members)
        for i in (0, 1):
            if caps[i] is None:
                end = 0 if i == 0 else -1
                first, last = (member.rim[end] for member in members)
                length = np.linalg.norm(last[:2]-first[:2])
                count = max(4, math.ceil(length/context.network.settings.spacing))
                other = caps[1-i]
                parity = (member_intervals + len(other.rim)-1) % 2 if other is not None else 0
                count += (parity-count) % 2
                caps[i] = Cap.free(first, last, count)
        if (sum(len(member.rim)-1 for member in members)+sum(len(cap.rim)-1 for cap in caps)) % 2:
            from .finite_free_closure import FiniteFreeCap
            editable = [i for i, cap in enumerate(caps) if isinstance(cap, FiniteFreeCap) and not cap.refined]
            if editable:
                # Only a new computational exterior grass edge is editable.
                # Every actual road/junction curb vertex remains authoritative.
                i = editable[0]
                caps[i] = caps[i].refine_exterior_connector()
        head, tail = caps

        def partition(cap, shift=0, last_shift=0):
            if not cap.attached:
                return cap.first, cap.rim, cap.last
            a, b = len(cap.first) // 2 + shift, len(cap.last) // 2 + last_shift
            if not 0 <= a < len(cap.first) or not 0 <= b < len(cap.last):
                return None
            # Atlas corners lie on existing curved samples. The physical curb
            # is unchanged; a 180-degree mouth vertex is not a grid corner.
            return cap.first[:a + 1], _join(cap.first[a:], cap.middle, cap.last[:b + 1]), cap.last[b:]

        def fixed_rim_result(rims, reason):
            from .separator_surfaces import FixedRimSeparator
            left, back, right, front = rims
            loop = _join(left, back, right[::-1], front[::-1])[:-1][::-1]
            surface = (yield from FixedRimSeparator(context.patterns, spacing=context.network.settings.spacing).build_steps(
                loop, datum=profiles[0].datum, height=profiles[0].rise * context.network.settings.exaggeration,
                exaggeration=context.network.settings.exaggeration))
            return Part(bundle.key, surface.mesh, dict(surface.metadata,
                initial_atlas_error=reason, centerline_proof_checks=proof_checks,
                rim_intervals=tuple(len(r)-1 for r in rims),
                cap_continuations=[cap.continuation for cap in caps if cap.continuation is not None],
                crown_ceiling=profiles[0].rise, attached_caps=[cap.attached for cap in caps]))

        corner_shifts = None
        # A partial junction cap can have its entire rounded side on the
        # second member. Either side can supply a neighboring atlas corner.
        for head_shift, tail_shift, head_last, tail_last in (
                (0, 0, 0, 0), (1, 0, 0, 0), (-1, 0, 0, 0),
                (0, 1, 0, 0), (0, -1, 0, 0), (0, 0, 1, 0),
                (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)):
            if ((head_shift or head_last) and not head.attached
                    or (tail_shift or tail_last) and not tail.attached):
                continue
            front_parts = partition(head, head_shift, head_last)
            back_parts = partition(tail, tail_shift, tail_last)
            if front_parts is None or back_parts is None:
                continue
            ha, front, hb = front_parts
            ta, back, tb = back_parts
            left = _join(ha[::-1], members[0].rim, ta)
            right = _join(hb, members[1].rim, tb[::-1])
            rims = (left, back, right, front)
            counts = tuple(len(r) - 1 for r in rims)
            if (counts[0] - counts[2]) % 2 == (counts[1] - counts[3]) % 2 == 0:
                corner_shifts = head_shift, tail_shift
                break
        if corner_shifts is None:
            primitive_counts = (len(members[0].rim) - 1, len(members[1].rim) - 1,
                                len(head.rim) - 1, len(tail.rim) - 1)
            if sum(primitive_counts) % 2 == 0:
                # A quad disk only needs an even perimeter. Opposite-side
                # parity is a restriction of the four-sided layout above.
                return (yield from fixed_rim_result((members[0].rim, tail.rim, members[1].rim, head.rim),
                                        'Opposite sides have incompatible interval parity'))
            raise ValueError(f'Bundle separator boundary parity needs coordinated curb sampling: '
                             f'members/head/tail={primitive_counts}, total={sum(primitive_counts)}')
        original_rims = None
        pattern = context.patterns.quad(*counts)
        try:
            xyz, positive_correction = BundleProvider._map_atlas(context.patterns, pattern, rims, correct_positive)
        except ValueError as error:
            # A genuine free edge shares only its endpoints with pavement. If
            # grading between unequal ends failed, try a regular grid with the
            # exact subdivision of the opposite edge. All shared edges stay fixed.
            if len(open_ends) != 1 or counts[0] != counts[2]:
                return (yield from fixed_rim_result(rims, str(error)))
            end = open_ends[0]
            free_side, opposite = (3, 1) if end == 0 else (1, 3)
            target = counts[opposite]
            free = rims[free_side]
            length = np.linalg.norm(free[-1, :2] - free[0, :2])
            if (not caps[1 - end].attached or target <= counts[free_side] or counts[0] * target > 50000
                    or length / target < .5 * context.network.settings.spacing):
                return (yield from fixed_rim_result(rims, str(error)))
            revised = list(rims)
            revised[free_side] = np.linspace(free[0], free[-1], target + 1)
            counts = tuple(len(rim) - 1 for rim in revised)
            pattern = context.patterns.quad(*counts)
            try:
                xyz, positive_correction = BundleProvider._map_atlas(context.patterns, pattern, revised, False)
                stored = Mesh(xyz.astype(np.float32), pattern.quads[:, ::-1], 'grass').validate()
                if stored['maximum_edge_ratio'] > 8.:
                    raise ValueError('Regular separator grid exceeds stored grading limit')
            except ValueError:
                return (yield from fixed_rim_result(rims, str(error)))
            original_rims, rims = rims, tuple(revised)
        boundary = np.concatenate(rims)
        xyz[:, 2], extension = plateau_extension(xyz[:, :2], boundary, profiles[0].datum,
            profiles[0].rise * context.network.settings.exaggeration)
        display_bound = extension.pop('continuous_slope_bound')
        extension['physical_continuous_slope_bound'] = (display_bound / context.network.settings.exaggeration
                                                       if context.network.settings.exaggeration else 0.)
        # Assign the saved boundary values exactly, including all corner keys.
        for side, rim in enumerate(rims):
            xyz[context.patterns.boundary(pattern, side)] = rim
        # Increasing longitudinal u then rightward v is clockwise in XY.
        mesh = Mesh(xyz, pattern.quads[:, ::-1], 'grass')
        mesh.seams = {side: context.patterns.boundary(pattern, side) for side in range(4)}
        quality = mesh.validate()
        slopes = mesh.slope_statistics(context.network.settings.exaggeration)
        if original_rims is not None and context.network.settings.exaggeration:
            from .publication_slopes import PublicationSlopeGuard
            stored = mesh.with_positions(mesh.xyz.astype(np.float32).astype(float))
            stored_slope = stored.quad_slopes(context.network.settings.exaggeration).max()
            if max(slopes['maximum'], stored_slope) > .1 + PublicationSlopeGuard.tolerance:
                return (yield from fixed_rim_result(original_rims, 'Regular free-end grid exceeds physical slope limit'))
        metadata = dict(quality=quality, construction='separated boundary quad atlas',
            centerline_proof_checks=proof_checks, rim_intervals=counts,
            crown_ceiling=profiles[0].rise, attached_caps=[cap.attached for cap in caps],
            cap_continuations=[cap.continuation for cap in caps if cap.continuation is not None],
            height_extension=extension,
            atlas_corner_shifts=corner_shifts,
            atlas_last_corner_shifts=(head_last, tail_last),
            physical_slopes=slopes)
        if positive_correction is not None:
            metadata['positive_fixed_rim_correction'] = positive_correction
        return Part(bundle.key, mesh, metadata)

    @staticmethod
    def _map_atlas(patterns, pattern, rims, correct_positive):
        _, back, _, front = rims
        # u follows the Bundle; v goes left -> right in the common direction.
        u, v = pattern.uv.T
        samples = []
        for side, rim in enumerate(rims):
            ids = patterns.boundary(pattern, side)
            parameter = pattern.uv[ids, 0 if side in (0, 2) else 1]
            query = u if side in (0, 2) else v
            samples.append(np.column_stack([np.interp(query, parameter, rim[:, c]) for c in range(3)]))
        L, B, R, F = samples
        a, b, c, d = front[0], front[-1], back[-1], back[0]
        bilinear = ((1. - u) * (1. - v))[:, None] * a + ((1. - u) * v)[:, None] * b
        bilinear += (u * v)[:, None] * c + (u * (1. - v))[:, None] * d
        xyz = (1. - v[:, None]) * L + v[:, None] * R + (1. - u[:, None]) * F + u[:, None] * B - bilinear
        for side, rim in enumerate(rims):
            xyz[patterns.boundary(pattern, side)] = rim
        mesh = Mesh(xyz, pattern.quads[:, ::-1], 'grass')
        positive_correction = None
        quality = mesh.validate()
        stored = mesh.with_positions(mesh.xyz.astype(np.float32).astype(float)).validate()
        maximum_ratio = max(quality['maximum_edge_ratio'], stored['maximum_edge_ratio'])
        if maximum_ratio > 8.:
            if not correct_positive:
                raise ValueError(f'Bundle quad edge ratio {maximum_ratio:.4g} exceeds 8')
            from .quality_correction import QuadShapeCorrection
            planar = mesh.with_positions(np.c_[mesh.xyz[:, :2], np.zeros(len(mesh.xyz))])
            candidate, details = QuadShapeCorrection(max_cells=50000).improve(planar)
            candidate.xyz[:, 2] = mesh.xyz[:, 2]
            measured = candidate.validate()
            published = Mesh(candidate.xyz.astype(np.float32), candidate.quads, 'grass').validate()
            if max(measured['maximum_edge_ratio'], published['maximum_edge_ratio']) > 8.:
                raise ValueError('Positive Bundle separator correction failed stored grading')
            xyz = candidate.xyz
            positive_correction = dict(details, stored_quality=published)
        return xyz, positive_correction
