"""Fit a rounded island tip where two authenticated native banks meet inside one compound."""
from dataclasses import dataclass
import math
from types import SimpleNamespace
import numpy as np
from .arc_lead_joins import failed_profile_join_steps, match_join, publish_join_steps
from .bank_circle_preparation import closure_steps
from .compound_cycles import _port_at_stations
from .corner_radii import CornerRadiusPolicy
from .exposed_bank_joins import BankContact, BankJoin, _sectors, refine_bank_contact
from .local_bank_contacts import fit
from .model import Key
from .retained_arc_fillets import CircularBoundaryGeometry
from .source_bank_reconciliation import SourceBankDiscovery, NativeBankWitness, visible_bank_stations
from .source_curb_conditions import SourceAnchorConflict, _SourceRule
from .source_parent_chain_conditions import endpoint_slopes
from .source_root_ports import OriginalRootPort


@dataclass(frozen=True)
class PortContact(BankContact):
    route: object

    def check_curve(self, curve):
        coordinates = curve.source_coordinates
        piece, = self.route.pieces
        station = self.station if piece.forward else piece.path.length-self.station
        side = self.bank.side if piece.forward else -self.bank.side
        if (coordinates.path is not self.route or piece.path is not self.bank.path
                or not np.any((coordinates.stations == station) & (coordinates.sides == side))):
            raise ValueError("Island contact lost its original port station")


class IslandJoin(BankJoin):
    def signature(self):
        sectors=tuple((s.text(),e.section_id,e.end,r) for s,e,r in self.sectors)
        return (self.owner.text(),tuple(c.signature() for c in self.contacts),sectors,
                self.corner.center,self.corner.radius,self.corner.sweep,self.source_reference_parameters)

    def height_rule(self,resolver,first,last):
        sites={s.key:s for s in resolver.context.network.intersections if s.key in resolver.group.members}
        if (not self.sectors or any(site not in sites or end not in sites[site].ends
                or sites[site].corner_radius(end)!=(radius,"STYLE") for site,end,radius in self.sectors)
                or self.corner.radius not in CornerRadiusPolicy.candidates(min(s[2] for s in self.sectors),"STYLE")):
            raise ValueError("Island join lost its source sectors")
        for c in self.contacts:
            self.contact(c.owner,c.index,resolver.sources[c.owner].layout.boundaries[c.index])
        levels,gradients=zip(*(c.profile_value(resolver) for c in self.contacts))
        if levels[0]!=levels[1]:
            banks = tuple(contact.bank for contact in self.contacts)
            discovery = SourceBankDiscovery(resolver.context, resolver.group)
            if _strip_sectors(discovery, banks) != self.sectors:
                raise ValueError("Graded island tip lost its original strip profile authority")
            limit = resolver.maximum_slope
            bound = math.hypot(1.875 * abs(levels[1] - levels[0]) / self.length,
                               max(float(np.linalg.norm(g)) for g in gradients))
            if limit is not None and bound > limit:
                raise ValueError("Graded island tip exceeds its physical slope limit")
        rule=_SourceRule(self,first,last,*levels,*endpoint_slopes(self,gradients),corner_fragment=True)
        rule.source_anchor=False
        return rule


def port_contact(ctx,source,bank,domain,station):
    arm,=source.layout.approaches
    ref=OriginalRootPort.build(ctx,source,arm)
    piece,=arm.path.pieces
    if piece.path is not bank.path:
        raise ValueError("The island port contact belongs to another original Section")
    at=station if piece.forward else piece.path.length-station
    ledger=source.layout.boundaries[0].source_coordinates
    grid=np.unique(np.r_[ledger.stations,at])
    refined=_port_at_stations(source.region.owner,arm,ref.station,source.layout.radial,ledger.maximum_chord_error,grid)
    if not set(map(tuple,source.region.xy))<=set(map(tuple,refined.region.xy)):
        raise ValueError("Inserting the contact moved an original port vertex")
    curve=refined.layout.boundaries[bank.index]
    knot,=np.flatnonzero(curve.source_coordinates.stations==at)
    c=PortContact(bank,station,tuple(sorted(domain)),bank.index,float(curve.stations[knot]/curve.length),arm.path)
    c.check_curve(curve)
    return refined,curve.points[knot],c


def _strip_sectors(discovery, banks):
    """Admit a crest-to-datum join entirely inside claimed original strips."""
    claimed = {claim.section_id for claim in discovery.group.claims}
    if (len({bank.path.section.id for bank in banks}) != 2 or
            any(bank.owner.kind != "cycle_strip" or bank.path.section.id not in claimed for bank in banks)):
        return ()
    profiles = [discovery.context[Key("profile", bank.path.section.id)] for bank in banks]
    if (profiles[0].datum != profiles[1].datum or
            sorted(bool(profile.half) for profile in profiles) != [False, True] or
            any(profile.half and (profile.rise <= 0. or profile.value(bank.side) != profile.rise)
                for bank, profile in zip(banks, profiles))):
        return ()
    return _sectors(discovery, banks, allow_half_profiles=True)


def reconcile_steps(planner,group):
    ctx=planner.context
    # Both supported repairs need a hole with a strip adjoining a port
    # or a second native strip. Leave path identity to the full proof.
    # Each cycle_strip is built from exactly one section in compound_cycles.
    if not any(s.owner != loop.spans[i-1].owner and
               {s.owner.kind, loop.spans[i-1].owner.kind} in
               ({"cycle_strip"}, {"cycle_strip", "cycle_port"})
               for loop in group.loops if loop.hole for i, s in enumerate(loop.spans)):
        return group
    failure=yield from failed_profile_join_steps(ctx,group,SourceAnchorConflict)
    if failure is None:return group
    discovery=SourceBankDiscovery(ctx,group)
    for li,loop in enumerate(group.loops):
        if not loop.hole:continue
        for i,s in enumerate(loop.spans):
            if not match_join(failure,loop,i,1e-8):continue
            banks=discovery.describe(loop.spans[i-1],True),discovery.describe(s,False)
            if not all(isinstance(b,NativeBankWitness) for b in banks):continue
            if {b.owner.kind for b in banks} == {"cycle_port","cycle_strip"}:
                sectors = _sectors(discovery,banks)
            else:
                sectors = _strip_sectors(discovery,banks)
            if not sectors:continue
            q=SimpleNamespace(loop=li,vertex=i,first=banks[0],last=banks[1],point=loop.xy[i],
                              radius=min(row[2] for row in sectors),mode="STYLE")
            solved=fit(ctx,group,q)
            corner=solved.corner
            cuts=[]; contacts=[]; updated={}
            for idx,(bank,arm) in enumerate(zip(banks,(corner.first,corner.second))):
                domain=visible_bank_stations(discovery,q,incoming=idx==0)
                station=corner.stations[idx] if arm.end==0 else bank.path.length-corner.stations[idx]
                src=discovery.sources[bank.owner]
                if bank.owner.kind=="cycle_port":
                    area,point,c=port_contact(ctx,src,bank,domain,station)
                else:
                    area,point,c=refine_bank_contact(src,bank,domain,station)
                cuts.append((c.owner,c.index,c.parameter,point))
                contacts.append(c)
                updated[c.owner]=area
            areas=tuple(updated.get(a.region.owner,a) for a in group.footprints)
            closure,_=yield from closure_steps(areas,*cuts)
            circle=CircularBoundaryGeometry(tuple(corner.center),corner.radius,corner.start_angle,corner.sweep)
            tol=min(.00025,.05*ctx.network.settings.curve_tolerance)
            n=max(2,math.ceil(circle.radius*abs(circle.sweep)/min(.2,ctx.network.settings.spacing,math.sqrt(8*tol*circle.radius))))
            number=len(getattr(group.physical_layout,"original_bank_joins",()))
            if number>=16:raise ValueError("Rounded bank joins exceed their finite allowance")
            record=IslandJoin(Key("original_bank_join",number),circle,tuple(cuts[0][-1]),tuple(cuts[1][-1]),
                              tuple(contacts),None,None,sectors,tuple(np.linspace(0.,1.,n+1)),tol)
            return (yield from publish_join_steps(planner,group,areas,record,closure))
    return group
