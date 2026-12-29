"""Visible Bundle separator runs following accepted junction curb chains."""
from dataclasses import dataclass
import numpy as np
from .mesh import Assembler
from .model import End, Key
from .ownership import PLAN, surface_key, CurbChainUnavailable
from .providers import Part
from .updates import drain_steps


class UnequalBundleVisibilityError(ValueError):
    """An old run pairing has no complete opposite visible source run."""


class _UnpairedCrossing(ValueError):
    """The unmatched run does not have a unique crossing-to-free continuation."""


def compound_owners(context, bundle):
    plan = context.products.get(PLAN)
    if plan is None:
        return ()
    sections = set(bundle.sections)
    return tuple(group.members[0] for group in plan.groups if any(
        sid in sections for layout in ([group.physical_layout] if group.physical_layout is not None
                                       else [footprint.layout for footprint in group.footprints])
        for sid, end in layout.mouths))


def has_internal_junction(network, bundle):
    """A member's intermediate endpoint belongs to a multi-arm intersection."""
    internal = {End(t.section_id, 1 if t.forward else 0)
                for member in bundle.members for t in member.path[:-1]}
    return any(len(j.ends) > 2 and any(e in internal for e in j.ends) for j in network.intersections)


def has_consumed_sections(context, bundle):
    from .transitions import separator_range
    for member in bundle.members:
        for traversal in member.path:
            sid = traversal.section_id
            first, last = separator_range(context[Key('path', sid)], context[Key('road', sid)].metadata)
            if last <= first + 1e-7:
                return True
    return False


@dataclass(frozen=True)
class Terminal:
    endpoint: End
    owner: object
    attached: bool

    @property
    def token(self):
        return ('surface', self.owner.kind, self.owner.id) if self.owner is not None else ('attached' if self.attached else 'free',)


@dataclass
class Run:
    member: object
    terminals: tuple
    coordinates: tuple = ()


class CompoundBundleBuilder:
    @staticmethod
    def terminal(context, endpoint, station, metadata):
        covered = [span for span in (*metadata.get('compound_spans', ()), *metadata.get('junction_spans', ()))
                   if span['start'] - 1e-7 <= station <= span['end'] + 1e-7]
        owner = Key.parse(covered[0]['owner']) if covered else None
        attached = any(endpoint in j.ends for j in (*context.network.intersections, *context.network.connections))
        return Terminal(endpoint, owner, attached)

    @classmethod
    def runs(cls, context, member, role):
        from .bundles import Member, _join, _road_rim
        result, paths, rims, terminals, coordinates = [], [], [], [], []

        def finish():
            if paths:
                result.append(Run(Member(tuple(paths), _join(*rims),
                    (terminals[0].endpoint, terminals[-1].endpoint)), (terminals[0], terminals[-1]),
                    (coordinates[0], coordinates[-1])))
                paths.clear()
                rims.clear()
                terminals.clear()
                coordinates.clear()

        for traversal in member.path:
            sid = traversal.section_id
            path, road = context[Key('path', sid)], context[Key('road', sid)]
            from .transitions import separator_range
            a, b = separator_range(path, road.metadata)
            if b <= a + 1e-7:
                owners = {span['owner'] for span in (*road.metadata.get('compound_spans', ()),
                                                     *road.metadata.get('junction_spans', ()))}
                if not (terminals and terminals[-1].owner is not None and owners == {terminals[-1].owner.text()}):
                    finish()
                continue
            side = (1 if role == 0 else -1) * (1 if traversal.forward else -1)
            rim = _road_rim(context, sid, side)
            start, end = (a, b) if traversal.forward else (b, a)
            endpoints = (End(sid, 0 if traversal.forward else 1), End(sid, 1 if traversal.forward else 0))
            first = cls.terminal(context, endpoints[0], start, road.metadata)
            last = cls.terminal(context, endpoints[1], end, road.metadata)
            if not traversal.forward:
                rim = rim[::-1]
            if rims:
                previous = terminals[-1]
                connected = np.linalg.norm(rims[-1][-1] - rim[0]) <= 1e-7
                if previous.owner is not None or first.owner is not None:
                    connected = False
                    if previous.owner is not None and previous.owner == first.owner:
                        try:
                            bridge = context[surface_key(first.owner)].cap(
                                (previous.endpoint.section_id, previous.endpoint.end),
                                (first.endpoint.section_id, first.endpoint.end))
                        except CurbChainUnavailable:
                            pass  # Another mouth interrupts this median boundary.
                        else:
                            if max(np.linalg.norm(bridge[0] - rims[-1][-1]),
                                   np.linalg.norm(bridge[-1] - rim[0])) > 1e-7:
                                raise ValueError('Junction curb continuation does not meet its actual Bundle rims')
                            rims.append(bridge)
                            connected = True
                if not connected:
                    finish()
            from .bundles import CenterlineRange
            paths.append(CenterlineRange.build(path, a, b))
            rims.append(rim)
            if not terminals:
                terminals.append(first)
                coordinates.append(side)
            terminals.append(last)
            coordinates.append(side)
            # Defer an owned terminal until the next visible Section: the
            # accepted junction surface may supply an uninterrupted inner curb.
            if last.owner is None and ((b < path.length - 1e-7) if traversal.forward else (a > 1e-7)):
                finish()
        finish()
        return result

    @classmethod
    def regions(cls, context, bundle, runs):
        """Pair visible runs and retain an explicit crossing-to-free remainder."""
        if len(runs[0]) == len(runs[1]):
            return list(zip(*runs)), []
        from .bundle_regions import CrossingFreeContinuation, interior_crossings
        crossings = interior_crossings(context.network, bundle)
        longer = 0 if len(runs[0]) > len(runs[1]) else 1
        other = 1 - longer
        if len(runs[longer]) != len(runs[other]) + 1 or not runs[other]:
            raise UnequalBundleVisibilityError('Unequal Bundle visibility needs an explicit region partition')
        plan = context.products.get(PLAN)
        def owner(site):
            return (plan.owner(site) if plan is not None else None) or site
        candidates = []
        for end in (0, 1):
            extra = runs[longer][0 if end == 0 else -1]
            terminal = runs[other][0 if end == 0 else -1].terminals[end]
            free = extra.terminals[end]
            if free.attached or free.owner is not None:
                continue
            for crossing in crossings:
                if (extra.terminals[1 - end].owner == owner(crossing.sites[longer]) and
                        terminal.owner == owner(crossing.sites[other])):
                    candidates.append((end, extra, CrossingFreeContinuation.build(
                        context.network, bundle, crossing, other, end)))
        if len(candidates) != 1:
            raise _UnpairedCrossing('Unequal Bundle events need one topology-proven crossing-to-free continuation')
        end, extra, continuation = candidates[0]
        boundary = cls.runs(context, continuation.member, other)
        if len(boundary) != 1 or boundary[0].terminals[end].attached:
            raise ValueError('Crossing continuation needs one complete visible run to its free boundary')
        paired = [list(side) for side in runs]
        paired[other].insert(0 if end == 0 else len(paired[other]), boundary[0])
        return list(zip(*paired)), [continuation.record()]

    @staticmethod
    def transverse_cap(context, terminals, ends, outward, expected, *, allow_staggered=False, paired=None):
        from .bundle_regions import endpoint_sites
        from .bundles import Cap, _road_rim
        curves = [context[surface_key(terminal.owner)].next_curb_mouth(endpoint, u)
                  for terminal, endpoint, u in zip(terminals, ends, outward)]
        (first, (sid, end), u), (last, (other, opposite), v) = curves
        if sid == other and end == opposite and terminals[0].owner == terminals[1].owner:
            from .scope_medians import open_cap
            return open_cap(context, terminals[0].owner, curves, expected)
        if sid != other and allow_staggered:
            from .staggered_separator_caps import build
            cap = build(context, terminals, ends, curves, expected, paired=paired)
            if cap is not None:
                return cap
        if sid != other or opposite != 1 - end or v != 1. - u:
            raise CurbChainUnavailable('The exposed curbs do not reach one transverse Section bank')
        sites = endpoint_sites(context.network)
        plan = context[PLAN]
        direct = False
        for terminal, bank_end in zip(terminals, (end, opposite)):
            source = sites.get(End(sid, bank_end))
            if source is None or (plan.owner(source.key) or source.key) != terminal.owner:
                raise CurbChainUnavailable('Transverse Section ends belong to different physical junctions')
            direct = direct or sites.get(terminal.endpoint) == source
        # At least one original member incidence must declare this connecting
        # road among the separator task's dependencies, including after edits.
        if not direct:
            raise CurbChainUnavailable('The transverse bank has no direct original member incidence')
        coordinate = int(2 * u - 1) * (1 if end == 0 else -1)
        middle = _road_rim(context, sid, coordinate)
        cap = Cap(first, middle if end == 0 else middle[::-1], last[::-1], True)
        rim = cap.rim
        if max(np.linalg.norm(rim[i] - p) for i, p in zip((0, -1), expected)) > 1e-7:
            raise ValueError('Transverse cap lost the original member banks')
        cap.continuation = dict(construction='published curbs and transverse Section bank',
                                owners=[t.owner.text() for t in terminals], crossroad=sid, coordinate=coordinate)
        return cap

    @staticmethod
    def caps(context, first, second, shared_caps=None, *, bundle=None):
        from .bundles import BundleProvider, Cap
        from .ownership import CompoundProduct
        from .bundle_ends import member_ends
        from .staggered_separator_caps import StaggeredCap, paired_members
        authored = tuple(member_ends(m) for m in bundle.members) if bundle is not None else ()
        caps = []
        for end, (a, b) in enumerate(zip(first.terminals, second.terminals)):
            if shared_caps and (a.endpoint, b.endpoint) in shared_caps:
                caps.append(shared_caps[a.endpoint, b.endpoint])
                continue
            q = first.coordinates[end], second.coordinates[end]
            if a.owner is None or b.owner is None:
                caps.append(BundleProvider.cap(context, first.member, second.member, end, q))
                continue
            ends = ((a.endpoint.section_id, a.endpoint.end), (b.endpoint.section_id, b.endpoint.end))
            outward = tuple(.5 * (v * (1 if e[1] == 0 else -1) + 1.) for v, e in zip(q, ends))
            expected = (first.member.rim[0 if end == 0 else -1], second.member.rim[0 if end == 0 else -1])
            product = context[surface_key(a.owner)]
            if a.owner != b.owner:
                if isinstance(product, CompoundProduct) or isinstance(context[surface_key(b.owner)], CompoundProduct):
                    allow_staggered = (len(authored) == 2 and not bundle.interior_section_ids
                                       and all(m.complete for m in bundle.members)
                                       and (a.endpoint, b.endpoint) == tuple(e[end] for e in authored))
                    caps.append(CompoundBundleBuilder.transverse_cap(
                        context, (a, b), ends, outward, expected, allow_staggered=allow_staggered,
                        paired=((first.member.rim, second.member.rim), end)))
                else:
                    caps.append(BundleProvider.cap(context, first.member, second.member, end, q))
                continue
            try:
                curve = product.edge_cap(*ends, *outward)
            except CurbChainUnavailable:
                if not isinstance(product, CompoundProduct):
                    raise
                caps.append(CompoundBundleBuilder.transverse_cap(context, (a, b), ends, outward, expected))
                continue
            if max(np.linalg.norm(curve[i] - point) for i, point in ((0, expected[0]), (-1, expected[1]))) > 1e-7:
                raise ValueError('Compound Bundle cap does not meet its actual member rims')
            caps.append(Cap.rounded(curve))
        if all(cap is not None for cap in caps):
            banks = paired_members((first.member, second.member), caps)
            intervals = sum(len(m.rim) - 1 for m in banks)
            intervals += sum(len(cap.rim) - 1 for cap in caps)
            if intervals % 2:
                from .scope_medians import ScopeCap
                for i, cap in enumerate(caps):
                    if isinstance(cap, (StaggeredCap, ScopeCap)):
                        caps[i] = cap.refine_connector()
                        break
        return caps

    @staticmethod
    def interior_pocket(context, runs, profile):
        """Close a single unmatched inner bank with the intervening owner's actual curb."""
        from .regions import signed_area
        from .separator_surfaces import FixedRimSeparator
        longer = 0 if len(runs[0]) > len(runs[1]) else 1
        side, other = runs[longer], runs[1-longer]
        if len(side) != len(other)+1:
            return None
        candidates = []
        for i in range(1, len(side)-1):
            run = side[i]
            a, b = run.terminals
            owner = a.owner
            if owner is None or b.owner != owner or not (a.attached and b.attached):
                continue
            # The two neighboring regions terminate at this same physical
            # junction on both sides of the Bundle. Preserve their path order.
            neighbors = (side[i-1], other[i-1], side[i+1], other[i])
            if any(r.terminals[end].owner != owner for r, end in zip(neighbors, (1,1,0,0))):
                continue
            candidates.append((i, run, owner))
        if len(candidates) != 1:
            return None
        i, run, owner = candidates[0]
        ends = tuple((t.endpoint.section_id, t.endpoint.end) for t in run.terminals)
        if ends[0] == ends[1]:
            return None
        coords = tuple(.5*(q*(1 if end == 0 else -1)+1.) for q, (_,end) in zip(run.coordinates, ends))
        try:
            curb = context[surface_key(owner)].edge_cap(*ends, *coords)
        except CurbChainUnavailable:
            return None
        bank = run.member.rim
        if not np.array_equal(curb[[0,-1]], bank[[0,-1]]):
            raise ValueError('Interior separator pocket disagrees with its two original mouth vertices')
        boundary = np.vstack((bank[:-1],curb[:0:-1]))
        if longer == 0:
            boundary = boundary[::-1]
        if signed_area(boundary[:,:2]) <= 0.:
            raise ValueError('The junction curb does not enclose grass on the inner side of the member')
        settings = context.network.settings
        surface = FixedRimSeparator(context.patterns, spacing=settings.spacing).build(boundary,
            datum=profile.datum, height=profile.rise*settings.exaggeration, exaggeration=settings.exaggeration)
        paired = [list(arm) for arm in runs]
        del paired[longer][i]
        return list(zip(*paired)), surface, dict(construction='inner member bank closed by its junction curb',
            owner=owner.text(), ends=ends, member_role=longer, road_edges=len(bank)-1, curb_edges=len(curb)-1)

    @classmethod
    def build(cls, context, bundle, *, shared_caps=None):
        return drain_steps(cls.build_steps(context, bundle, shared_caps=shared_caps))

    @classmethod
    def build_steps(cls, context, bundle, *, shared_caps=None):
        part = (yield from cls.raw_surface_steps(context, bundle, shared_caps=shared_caps))
        if part is not None and any('finite_free_closure' in cap or 'paired_cut' in cap
                                    for cap in part.metadata.get('cap_continuations', ())):
            from .finite_free_heights import reconcile_separated
            return reconcile_separated(context, bundle, part, shared_caps)
        return part

    @classmethod
    def raw_surface(cls, context, bundle, *, shared_caps=None):
        return drain_steps(cls.raw_surface_steps(context, bundle, shared_caps=shared_caps))

    @classmethod
    def raw_surface_steps(cls, context, bundle, *, shared_caps=None):
        from .bundles import BundleProvider, CenterlineRange, certify_disjoint
        paths = []
        for member in bundle.members:
            visible = []
            for traversal in member.path:
                road = context[Key('road', traversal.section_id)]
                from .transitions import separator_range
                a, b = separator_range(context[Key('path', traversal.section_id)], road.metadata)
                if b > a + 1e-7:
                    visible.append(CenterlineRange.build(context[Key('path', traversal.section_id)], a, b))
            paths.append(tuple(visible))
        proof = certify_disjoint(paths[0], paths[1])
        profiles = [context[Key('profile', t.section_id)] for member in bundle.members for t in member.path]
        if any(abs(profile.datum - profiles[0].datum) > 1e-7 for profile in profiles):
            raise ValueError('Compound Bundle members require a common minimum height')
        runs = [cls.runs(context, member, role) for role, member in enumerate(bundle.members)]
        assembly, reports = Assembler(), []
        try:
            regions, continuations = cls.regions(context, bundle, runs)
        except _UnpairedCrossing:
            pocket = cls.interior_pocket(context, runs, profiles[0])
            if pocket is None:
                raise
            regions, surface, evidence = pocket
            continuations = []
            assembly.add(surface.mesh.xyz, surface.mesh.quads)
            reports.append(dict(surface.metadata, pocket=evidence))
        for first, second in regions:
            region_proof = certify_disjoint(first.member.path, second.member.path)
            datum = profiles[0].datum
            ceiling = datum + profiles[0].rise * context.network.settings.exaggeration
            if any(np.min(run.member.rim[:, 2]) < datum - 1e-7 or
                   np.max(run.member.rim[:, 2]) > ceiling + 1e-7 for run in (first, second)):
                raise ValueError('Separator continuation rim exceeds the original Bundle height envelope')
            caps = cls.caps(context, first, second, shared_caps, bundle=bundle)
            if any(cap and cap.continuation and 'paired_cut' in cap.continuation for cap in caps):
                from .staggered_separator_caps import paired_members
                from .bundles import _join
                from .regions import Region, RegionUnion
                from .scope_medians import ScopeCap
                if any(isinstance(cap, ScopeCap) for cap in caps):
                    raise ValueError('A paired cut cannot replace an open ground handoff')
                banks = paired_members((first.member, second.member), caps)
                left, right = (m.rim for m in banks)
                head, tail = (cap.rim if cap else np.array([left[i], right[i]])
                              for i, cap in zip((0, -1), caps))
                loop = _join(left, tail, right[::-1], head[::-1])[:-1][::-1]
                outlines = yield from RegionUnion().build_steps((Region(bundle.key, loop[:, :2]),))
                if len(outlines) != 1 or len(outlines[0].xy) != len(loop):
                    raise ValueError('Paired grass extent must have one simple unbroken rim')
                # The finite reconciliation above replays this restriction at physical scale.
                part = yield from BundleProvider._region_steps(context, bundle, banks, caps, proof + region_proof)
            else:
                part = yield from BundleProvider.region_steps(context, bundle, (first.member, second.member), caps,
                                                             proof + region_proof, compound=True)
            assembly.add(part.mesh.xyz, part.mesh.quads)
            reports.append(part.metadata)
        if not reports:
            return None  # Every member span belongs to the compound pavement.
        mesh = assembly.mesh('grass')
        if len(reports) == 1 and 'maximum_stored_physical_slope' in reports[0]:
            # A single reconciled run already measured the original, including
            # at zero display exaggeration where mesh Z cannot recover it.
            slopes = reports[0]['physical_slopes']
        else:
            slopes = mesh.slope_statistics(context.network.settings.exaggeration)
        return Part(bundle.key, mesh, dict(quality=mesh.validate(), construction='junction-capped Bundle separator runs',
            cap_continuations=[cap for run in reports for cap in run.get('cap_continuations', ())],
            runs=reports, derived_continuations=continuations,
            compound_owners=[owner.text() for owner in compound_owners(context, bundle)],
            physical_slopes=slopes))
