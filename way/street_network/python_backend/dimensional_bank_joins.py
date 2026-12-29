"""Round a failing native-bank to width-transition contact on its finite exposed rim."""
from dataclasses import dataclass
import math
from types import SimpleNamespace
import numpy as np

from .arc_lead_joins import failed_profile_join_steps, match_join, publish_join_steps
from .bank_circle_preparation import closure_steps
from .compound_dimensional_corners import DimensionalCompositeCurb, _CertifiedContinuation
from .continuations import WidthContinuation
from .corner_radii import CornerRadiusPolicy
from .exposed_bank_joins import BankJoin, _bank_arm, _sectors, refine_bank_contact
from .model import Key
from .retained_arc_fillets import CircularBoundaryGeometry
from .source_bank_reconciliation import NativeBankWitness, SourceBankDiscovery, visible_bank_stations
from .source_curb_conditions import SourceJetDirectionError, _SourceRule
from .source_parent_chain_fillets import ParentChainUnavailable, offset_solution
from .source_parent_chain_preparation import _refine_core
from .compounds import rim_label


@dataclass(frozen=True)
class TransitionContact:
    owner: object
    index: int
    parameter: float
    curve: object
    piece_index: int
    local_parameter: float

    def signature(self):
        return self.owner.text(), self.index, self.parameter, self.piece_index, self.local_parameter

    def check_curve(self, curve):
        if self.curve is not curve:
            raise ValueError("Rounded join lost its certified width transition")

    def profile_value(self, resolver):
        rule = resolver.source_rule(self.owner, self.index, self.parameter, 1.)
        if not isinstance(rule, _SourceRule) or rule.z0 != rule.z1:
            raise ValueError("Width-transition join requires a constant original edge height")
        level, gradient = rule.sample(0.)
        piece = self.curve.pieces[self.piece_index]
        tangent = piece.curve.continuation.derivative(self.local_parameter)
        inward = np.array((-tangent[1], tangent[0])) / np.linalg.norm(tangent)
        return float(level), inward * np.linalg.norm(gradient)


def reconcile_steps(planner, group):
    ctx = planner.context
    # A repair needs an incoming native strip and a width continuation.
    # This gate only avoids the speculative probe. Final checks still run.
    sources = {s.region.owner: s for s in group.footprints}
    targets = {s.owner for loop in group.loops for i, s in enumerate(loop.spans)
               if s.owner.kind == "cycle_corner" and loop.spans[i-1].owner.kind == "cycle_strip"}
    if not any(isinstance(c, DimensionalCompositeCurb)
               and any(isinstance(p, _CertifiedContinuation)
                       and isinstance(p.curve.continuation, WidthContinuation) for p in c.pieces)
               for owner in targets for c in sources[owner].layout.boundaries):
        return group
    failure = yield from failed_profile_join_steps(ctx, group, SourceJetDirectionError)
    if failure is None:
        return group
    discovery = SourceBankDiscovery(ctx, group)
    for li, loop in enumerate(group.loops):
        spans = loop.spans
        for i, entry in enumerate(spans):
            if not match_join(failure, loop, i, 1e-8) or entry.owner.kind != "cycle_corner":
                continue
            source = discovery.sources[entry.owner]
            label = rim_label(entry, discovery.sources)
            curve = source.layout.boundaries[label.index]
            if label.kind != "curb" or not isinstance(curve, DimensionalCompositeCurb):
                continue
            end = i
            while spans[end].owner == entry.owner:
                other = rim_label(spans[end], discovery.sources)
                if (other.kind,other.index) != (label.kind,label.index):
                    return group
                end = (end+1) % len(spans)
                if end == i:
                    return group
            banks = discovery.describe(spans[i-1], True), discovery.describe(spans[end], False)
            if not all(isinstance(b, NativeBankWitness) for b in banks):
                continue
            sectors = _sectors(discovery, banks)
            if not sectors or curve.corner.radius_mode != "STYLE" or curve.corner.radius < min(s[2] for s in sectors):
                continue
            bank = banks[0]
            if bank.owner.kind != "cycle_strip":
                continue
            domain = visible_bank_stations(discovery, SimpleNamespace(loop=li,vertex=i,first=bank,last=bank),incoming=True)
            frame = _bank_arm(ctx,bank,domain) if domain else None
            if frame is None:
                continue
            arm, outward, curvature = frame
            tail = rim_label(spans[end-1], discovery.sources)
            for n,piece in enumerate(curve.pieces):
                if not isinstance(piece,_CertifiedContinuation) or not isinstance(piece.curve.continuation, WidthContinuation):
                    continue
                poly = piece.curve.continuation
                base = curve.lengths[n]
                bounds = max(0.,(label.first*curve.length-base)/piece.length), min(1.,(tail.last*curve.length-base)/piece.length)
                if bounds[0] >= bounds[1]:
                    continue
                for radius in CornerRadiusPolicy.candidates(min(s[2] for s in sectors),"STYLE"):
                    if max(radius*poly.curvature_bound,(abs(arm.offset+.5*arm.width)+radius)*curvature)>=1.-1e-10:
                        continue
                    try:
                        fit = offset_solution(poly,bounds,arm,outward,radius,bank_first=True)
                    except ParentChainUnavailable:
                        continue
                    station = fit["bank_outward_contact"]
                    if bank.side == -1:
                        station = bank.path.length-station
                    strip_source = discovery.sources[bank.owner]
                    grid = np.unique(np.concatenate([
                        boundary.source_coordinates.stations for boundary in strip_source.layout.boundaries
                    ]))
                    index = int(np.searchsorted(grid, station))
                    if not 0 < index < len(grid):
                        continue
                    intervals = (station - grid[index - 1], grid[index] - station)
                    # Existing samples stay fixed. A new subinterval must grade
                    # against its neighbor before this style radius is admitted.
                    if min(intervals) > 1e-10 and max(intervals) > 8. * min(intervals):
                        continue
                    strip,a,first = refine_bank_contact(discovery.sources[bank.owner],bank,domain,station)
                    local = fit["poly_contact"]
                    t = (base+local*piece.length)/curve.length
                    core,refined,b = _refine_core(source,label.index,t)
                    last = TransitionContact(entry.owner,label.index,t,refined,n,local)
                    updated = {bank.owner:strip, entry.owner:core}
                    areas = tuple(updated.get(s.region.owner,s) for s in group.footprints)
                    closure,_ = yield from closure_steps(areas,(bank.owner,first.index,first.parameter,a),(entry.owner,label.index,t,b))
                    circle = CircularBoundaryGeometry(fit["center"],radius,fit["start_angle"],fit["sweep"])
                    tol = min(.00025,.05*ctx.network.settings.curve_tolerance)
                    count = max(2,math.ceil(radius*abs(circle.sweep)/min(.2,ctx.network.settings.spacing,math.sqrt(8*tol*radius))))
                    number = len(getattr(group.physical_layout,"original_bank_joins",()))
                    if number >= 16:
                        raise ValueError("Rounded bank joins exceed the finite junction contact budget")
                    original, = source.layout.corners
                    if (original.first is not curve.corner.first or original.second is not curve.corner.second
                            or original.radius != curve.corner.radius or original.radius_mode != curve.corner.radius_mode):
                        raise ValueError("Prepared width transition changed its original approaches or radius")
                    record = BankJoin(Key("original_bank_join",number),circle,tuple(a),tuple(b),(first,last),
                                      entry.owner,original,sectors,tuple(np.linspace(0.,1.,count+1)),tol)
                    return (yield from publish_join_steps(planner,group,areas,record,closure))
    return group
