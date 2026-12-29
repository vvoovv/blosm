"""Native analytical boundary rules shared by direct and general curb resolution."""
from dataclasses import replace
from types import SimpleNamespace
import math
import numpy as np
from .compounds import rim_label
from .conditions import CurbEdge, native_profile_edge
from .model import Key
from .paths import right
from .updates import drain_steps


class SourceCurbConditionUnavailable(ValueError):
    """A physical curb lacks the explicit source provenance for this policy."""

def _needs_exact_station_ledger(path):
    paths = tuple(piece.path for piece in path.pieces) if hasattr(path, 'pieces') else (path,)
    return any(value.exact and np.max(abs(np.linalg.norm(value.normals, axis=1)-1.)) > 1e-10
               for value in paths)


def _corner_slopes(corner):
    return tuple(float(np.linalg.norm(approach.physical_gradient(max(0., station), q)))
                 for approach, station, q in zip((corner.first, corner.second), corner.stations, (-1., 1.)))


class _ValidatedChord:
    """A unit tangent from the same bounded batch of physical chords."""
    __slots__ = ('tangent',)

    def __init__(self, tangent):
        self.tangent = tangent


class _SourceRule:
    def __init__(self, curve, first, last, z0, z1, k0, k1, phase=(0., 1.), *, corner_fragment=False, points=None):
        self.first, self.last = float(first), float(last)
        self.z0, self.z1, self.k0, self.k1 = map(float, (z0, z1, k0, k1))
        self.phase = tuple(map(float, phase))
        self.corner_fragment = bool(corner_fragment)
        self.source_anchor = (not corner_fragment or last <= phase[0]+1e-10 or first >= phase[1]-1e-10
            or abs(z0-z1) <= 1e-10 and abs(k0-k1) <= 1e-10)
        if (not all(map(math.isfinite, (*phase, first, last, z0, z1, k0, k1)))
                or not 0. <= first < last <= 1.+1e-9
                or not 0. <= phase[0] < phase[1] <= 1.+1e-9 or min(k0, k1) < 0.):
            raise ValueError('Source curb condition has invalid finite height/jet parameters')
        self.length = float(curve.length)
        if type(points) is _ValidatedChord and self.length > 0.:
            self.tangent = points.tangent
            return
        if points is None:
            points = np.asarray(curve(np.asarray((first, last))))
        tangent = points[1]-points[0]
        magnitude = np.linalg.norm(tangent)
        if not self.length > 0. or not np.isfinite(points).all() or magnitude <= 1e-10:
            raise ValueError('Source curb condition lost its finite physical chord')
        self.tangent = tangent/magnitude

    def polynomial_breaks(self):
        # Clamping the quintic at the contacts creates a constant branch
        # on each lead, even when a source chord straddles the contact.
        return tuple((contact-self.first)/(self.last-self.first) for contact in self.phase
                     if self.first < contact < self.last)

    def sample(self, t):
        at = self.first+np.asarray(t)*(self.last-self.first)
        first, last = self.phase
        v = np.clip((at-first)/(last-first), 0., 1.)
        weight = v**3*(10.+v*(-15.+6.*v))
        height = self.z0+weight*(self.z1-self.z0)
        inward = self.k0+weight*(self.k1-self.k0)
        along = (self.z1-self.z0)*30.*v*v*(1.-v)**2/((last-first)*self.length)
        return height, along[..., None]*self.tangent-inward[..., None]*right(self.tangent)


def _native_gradient(path,profile,station,side,*,interval=None):
    """Exact native profile covector, with an explicit one-sided Exact domain.

    A Smooth offset has tangent parallel to its centreline and a unit normal.
    Exact normals interpolate the authored miter vectors; their derivative is
    constant on each original segment. A stencil across a control knot would
    mix different source Jacobians rather than evaluate either source piece.
    """
    at=np.asarray(station)
    normal=path.frame(at)[2]
    if not path.exact:
        return profile.derivative(side)*normal/(.5*path.section.width)
    if interval is None:
        index=np.clip(np.searchsorted(path.knots,at,side='right')-1,0,len(path.chords)-1)
    else:
        low,high=sorted(map(float,interval))
        index=int(np.clip(np.searchsorted(path.knots,.5*(low+high),side='right')-1,
                          0,len(path.chords)-1))
        tolerance=8.*np.spacing(max(1.,path.length))
        if low<path.knots[index]-tolerance or high>path.knots[index+1]+tolerance:
            raise SourceCurbConditionUnavailable('Exact native jet crosses an unretained original segment')
    offset=path.section.offset+.5*path.section.width*side
    velocity=(path.directions[index]+offset*(path.normals[index+1]-path.normals[index])/
              np.asarray(path.chords[index])[...,None])
    covector=right(velocity)
    denominator=np.sum(covector*(.5*path.section.width*normal),axis=-1)
    if np.any(abs(denominator)<=1e-10):
        raise ValueError('Original native bank has a singular physical profile frame')
    return profile.derivative(side)*covector/denominator[...,None]


class _NativeCoordinateRule:
    """Actual bank sides/stations from an explicit physical vertex ledger.

    A closed strip is split into convenient curve intervals. Either interval
    can include parts of both banks, so its curve index is not a bank identity.
    """
    corner_fragment=False
    source_anchor=True

    def __init__(self,context,curve,first,last,*,source_knots=None):
        from .source_curb_coordinates import CurbCoordinates
        coordinates=getattr(curve,'source_coordinates',None)
        if type(coordinates) is not CurbCoordinates:
            raise SourceCurbConditionUnavailable('Native curb needs its explicit original coordinate ledger')
        coordinates.validate(curve.points,context)
        self.first,self.last=float(first),float(last)
        if (not np.isfinite((first,last)).all() or not 0.<=first<last<=1.+1e-9):
            raise ValueError('Native curb needs one finite increasing boundary interval')
        self.curve=curve
        low,high=np.asarray((first,last))*curve.length
        begin=max(0,int(np.searchsorted(curve.stations,low,side='right')-1))
        end=min(len(curve.stations)-1,int(np.searchsorted(curve.stations,high,side='left')))
        records=[]
        for edge in range(begin,end):
            a,b=curve.stations[edge:edge+2]
            for piece in coordinates.edge_sources(edge):
                p0=a+piece.first_fraction*(b-a);p1=a+piece.last_fraction*(b-a)
                if min(high,p1)<=max(low,p0)+1e-12:continue
                side=piece.authored_side
                expected=piece.path.section.offset+.5*piece.path.section.width*(side or 0)
                if (side not in (-1,1) or abs(piece.first_offset-expected)>1e-8
                        or abs(piece.last_offset-expected)>1e-8):
                    raise SourceCurbConditionUnavailable('Physical curb interval crosses a source cap or non-bank offset')
                sid=piece.path.section.id
                if piece.path is not context[Key('path',sid)]:
                    raise ValueError('Native curb changed original Path identity')
                records.append((float(p0),float(p1),piece.path,context[Key('profile',sid)],
                                piece.first_station,piece.last_station,side))
        if not records or records[0][0]>low+1e-9 or records[-1][1]<high-1e-9:
            raise SourceCurbConditionUnavailable('Native curb interval has incomplete finite parameter coverage')
        if any(abs(a[1]-b[0])>1e-9 for a,b in zip(records,records[1:])):
            raise SourceCurbConditionUnavailable('Native curb interval skips a real source parameter range')
        levels=[profile.datum+float(profile.value(side)) for _,_,_,profile,_,_,side in records]
        if max(levels)-min(levels)>1e-10:
            raise SourceCurbConditionUnavailable('Adjacent native curb pieces have incompatible source heights')
        self.records=tuple(records)
        self.ends=np.array([record[1] for record in records])
        self.z0=self.z1=levels[0]
        cache={} if source_knots is None else source_knots
        breaks=[]
        # Multiplication by curve.length can recover a stored chord endpoint
        # a few ulps away. Only this representation roundoff is canonicalized;
        # no physical edge or original source control is removed or resampled.
        roundoff=8.*np.spacing(max(1.,curve.length))
        for p0,p1,path,_,s0,s1,_ in records:
            if s0==s1:
                raise SourceCurbConditionUnavailable('Native bank interval has no finite source progress')
            if path not in cache:
                knots=np.asarray(path.station(path.knots))
                knots.flags.writeable=False
                cache[path]=knots
            knots=cache[path]
            a,b=sorted((s0,s1))
            inside=knots[(knots>a)&(knots<b)]
            metric=p0+(inside-s0)*(p1-p0)/(s1-s0)
            for value in (*metric,p0,p1):
                if low+roundoff<value<high-roundoff:
                    breaks.append(float((value-low)/(high-low)))
        self._polynomial_breaks=tuple(sorted(set(breaks)))

    def polynomial_breaks(self):
        """Exact source-piece boundaries in this physical chord's local t."""
        return self._polynomial_breaks

    def sample_piece(self,t,first,last):
        """Sample one declared branch, including its one-sided endpoint jets."""
        boundaries=(0.,*self._polynomial_breaks,1.)
        if (first not in boundaries or last not in boundaries or not first<last
                or any(first<value<last for value in self._polynomial_breaks)):
            raise SourceCurbConditionUnavailable('Native polynomial branch must retain every declared source piece')
        t=np.asarray(t)
        if not np.isfinite(t).all() or np.any(t<0.) or np.any(t>1.):
            raise ValueError('Native polynomial samples need finite local branch parameters')
        metric=(self.first+(first+t*(last-first))*(self.last-self.first))*self.curve.length
        middle=(self.first+.5*(first+last)*(self.last-self.first))*self.curve.length
        index=int(np.clip(np.searchsorted(self.ends,middle,side='right'),0,len(self.records)-1))
        p0,p1,path,profile,s0,s1,side=self.records[index]
        tolerance=8.*np.spacing(max(1.,self.curve.length))
        if np.any(metric<p0-tolerance) or np.any(metric>p1+tolerance):
            raise SourceCurbConditionUnavailable('Native polynomial branch crosses an original Route seam')
        station=s0+np.clip((metric-p0)/(p1-p0),0.,1.)*(s1-s0)
        ends=(self.first+np.asarray((first,last))*(self.last-self.first))*self.curve.length
        interval=s0+np.clip((ends-p0)/(p1-p0),0.,1.)*(s1-s0)
        height=np.full(t.shape,profile.datum+profile.value(side))
        return height,_native_gradient(path,profile,station,side,interval=interval)

    def sample(self,t):
        if not self._polynomial_breaks:
            return self.sample_piece(t,0.,1.)
        shape=np.asarray(t).shape
        metric=(self.first+np.asarray(t)*(self.last-self.first)).reshape(-1)*self.curve.length
        indices=np.clip(np.searchsorted(self.ends,metric,side='right'),0,len(self.records)-1)
        heights=np.empty(len(metric));gradients=np.empty((len(metric),2))
        for i in np.unique(indices):
            selected=indices==i
            first,last,path,profile,s0,s1,side=self.records[int(i)]
            station=s0+np.clip((metric[selected]-first)/(last-first),0.,1.)*(s1-s0)
            heights[selected]=profile.datum+profile.value(side)
            gradients[selected]=_native_gradient(path,profile,station,side)
        return heights.reshape(shape),gradients.reshape(shape+(2,))


class NativeCurbRules:
    def __init__(self, context, group, *, maximum_slope=None):
        if maximum_slope is not None and (isinstance(maximum_slope, (bool, np.bool_))
                or not isinstance(maximum_slope, (int, float, np.integer, np.floating))
                or not math.isfinite(maximum_slope) or maximum_slope <= 0.):
            raise ValueError('Source curb transition needs its positive finite physical slope limit')
        self.context, self.group = context, group
        self.sources = {source.region.owner: source for source in group.footprints}
        self.cache, self.mapped, self.native_knots = {}, {}, {}
        self.one_sided_profiles = {}
        self.native_ends = {}
        self._corner_samples = {}
        self._profile_samples = {}
        self._curve_checks = {}
        self._lead_maps = {}
        self.maximum_slope, self.transitions = maximum_slope, []

    def _slopes(self, corner):
        # All fragments of the same prepared corner have the same contacts.
        key = id(corner)
        if key not in self._corner_samples:
            self._corner_samples[key] = corner, _corner_slopes(corner)
        return self._corner_samples[key][1]

    def _complete_curve(self, curve):
        # A proof concerns the entire curve in this assembly. Keep its identity
        # alive and never carry results into another group or Update.
        from .source_offset_rules import whole_original_curve
        key = id(curve)
        if key not in self._curve_checks:
            complete = whole_original_curve(self.context, self.group, self.sources, curve)
            self._curve_checks[key] = (curve, complete)
        return self._curve_checks[key][1]

    def _boundary_rule(self, curve, first, last, points=None):
        corner = curve.corner
        a, b = corner.first, corner.second
        key = id(curve)
        if key not in self._profile_samples:
            # _complete_curve retains the curve for this assembly.
            complete = self._complete_curve(curve)
            z0 = a.profile.datum + float(a.profile.value(-1.))
            z1 = b.profile.datum + float(b.profile.value(1.))
            k0, k1 = self._slopes(corner)
            phase = ((float(curve.lengths[1]/curve.length), float(curve.lengths[2]/curve.length))
                     if corner.center is not None else (0., 1.))
            self._profile_samples[key] = complete, z0, z1, k0, k1, phase
        complete, z0, z1, k0, k1, phase = self._profile_samples[key]
        if corner.center is not None:
            low, high = first*curve.length, last*curve.length
            for index, begin, end in ((0, 0., curve.lengths[1]),
                                       (1, curve.lengths[2], curve.lengths[3])):
                if end > begin and low >= begin-1e-10 and high <= end+1e-10:
                    approach, parameters, cumulative, offset = curve.leads[index]
                    lead = SimpleNamespace(approach=approach, parameters=parameters,
                        cumulative=cumulative, offset=offset, length=float(end-begin))
                    from .source_offset_rules import SourceOffsetRule
                    return SourceOffsetRule(self.context,lead, max(0., (low-begin)/lead.length),
                                            min(1., (high-begin)/lead.length), lead_maps=self._lead_maps)
            if (any(first+1e-10 < contact < last-1e-10 for contact in phase)
                    and (complete or any(hasattr(approach,'field') or _needs_exact_station_ledger(approach.path)
                                         for approach in (a,b)))):
                from .source_offset_rules import SourceCurvePieces,SourceOffsetRule
                bounds=(first,*(value for value in phase if first<value<last),last)
                pieces=[]
                for u,v in zip(bounds,bounds[1:]):
                    middle=.5*(u+v)
                    if phase[0]<middle<phase[1]:
                        rule=_SourceRule(curve,u,v,z0,z1,k0,k1,phase,corner_fragment=not complete)
                    else:
                        index=0 if middle<phase[0] else 1
                        begin,end=(0.,curve.lengths[1]) if index==0 else tuple(curve.lengths[2:4])
                        approach,parameters,cumulative,offset=curve.leads[index]
                        lead=SimpleNamespace(approach=approach,parameters=parameters,
                            cumulative=cumulative,offset=offset,length=float(end-begin))
                        rule=SourceOffsetRule(self.context,lead,
                            max(0.,(u*curve.length-begin)/lead.length),
                            min(1.,(v*curve.length-begin)/lead.length), lead_maps=self._lead_maps)
                    pieces.append((u,v,rule))
                return SourceCurvePieces(first,last,pieces)
        return _SourceRule(curve, first, last, z0, z1, k0, k1, phase, corner_fragment=not complete, points=points)

    def _native_chords(self, spans):
        """Use each curve's own parameters even where two sources meet."""
        from .intersections import BoundaryCurve, Approach
        batches, chords = {}, {}
        for span in spans:
            label = rim_label(span, self.sources)
            if label.kind != 'curb' or span.owner.kind != 'intersection':
                continue
            curve = self.sources[span.owner].layout.boundaries[label.index]
            if (type(curve) is not BoundaryCurve or curve.continuation is not None
                    or type(curve.corner.first) is not Approach or type(curve.corner.second) is not Approach):
                continue
            if curve.corner.center is not None and (
                    label.last * curve.length <= curve.lengths[1]+1.e-10 or label.first * curve.length >= curve.lengths[2]-1.e-10):
                continue
            batches.setdefault(curve, []).append((label.first, label.last))
        for curve, pairs in batches.items():
            if len(pairs) < 3:
                continue
            try:
                parameters = np.asarray(pairs).ravel()
                if curve.corner.center is not None:
                    st = parameters*curve.length
                    if np.sum(st <= curve.lengths[1]) > 1 or np.sum(st >= curve.lengths[2]) > 1:
                        continue
                values = curve(parameters).reshape(-1, 2, 2)
            except (ArithmeticError, ValueError, IndexError):
                continue  # Replay errors in original span order.
            # Keep two-component dot products in the scalar norm order.
            # Replay a suspect batch in span order to preserve diagnostics.
            delta = values[:, 1] - values[:, 0]
            mag = np.sqrt(delta[:, None, :] @ delta[:, :, None]).reshape(-1)
            if np.isfinite(values).all() and (mag > 1.e-10).all() and np.isfinite(mag).all():
                for (u, v), unit in zip(pairs, delta / mag[:, None]):
                    chords[id(curve), u, v] = _ValidatedChord(unit)
            else:
                for (u, v), row in zip(pairs, values):
                    chords[id(curve), u, v] = row
        return chords

from .source_offset_rules import SourceCurvePieces,SourceOffsetRule
from .conditions import ProfileEdge
from .intersections import Approach,BoundaryCurve

def attempt_steps(context, group, loop, data, limit, hidden=()):
    """Return None whenever resolving this loop may need a transition or derived source."""
    if (group.physical_layout is not None or not 8<=len(loop.spans)<=1024
            or any(f.region.owner.kind!='intersection' or f.region.boundary_only or
                any(getattr(f.layout,k,None) is not None for k in ('source_owned_connector_fillet','source_bank_fillet','generated_junction_area'))
                or getattr(f.layout,'terminal_merged_port',None) for f in group.footprints)):
        return
    try:
        return (yield from direct(NativeCurbRules(context,group,maximum_slope=limit), loop, data, hidden))
    except (ValueError, ArithmeticError, IndexError):
        return

def direct(res,loop,data,hidden=()):
    if hidden:
        from .consumed_profiles import generated_fragment
    from .boundary_jet_batch import _samples
    from .surface_fields import _RulePiece
    n=len(loop.spans)
    generated=np.zeros(n,bool)
    missing=np.zeros(n,bool)
    rules=[]
    # physical native curves with their own exact source parameters
    for i,span in enumerate(loop.spans):
        if i % 16 == 0:
            yield
        if i % 128 == 0:
            chords=res._native_chords(loop.spans[i:i+128])
        label=rim_label(span,res.sources)
        if label.kind=='mouth':
            r=data.rules[i]
            if not native_profile_edge(r):return
        elif label.kind=='curb':
            curve=res.sources[span.owner].layout.boundaries[label.index]
            if (type(curve) is not BoundaryCurve or type(curve.corner.first) is not Approach
                    or type(curve.corner.second) is not Approach or curve.continuation is not None
                    or any(any(k in vars(arm) for k in ('point', 'frame', 'jet', 'physical_gradient'))
                           for arm in (curve.corner.first, curve.corner.second))
                    or any(hasattr(curve,k) for k in ('free_cap_banks','one_sided_edges','source_spans'))):return
            key=id(curve),label.first,label.last
            r=res._boundary_rule(curve,label.first,label.last,chords.get(key))
            if type(r) is SourceOffsetRule and not r.native:return
            if type(r) is SourceCurvePieces and (r.corner_fragment or any(
                    type(part) is not _SourceRule and (type(part) is not SourceOffsetRule or not part.native)
                    for _, _, part, _, _ in r.records)):
                return
            generated[i]=r.corner_fragment
            missing[i] = ((r.corner_fragment and not r.source_anchor) or
                          (bool(hidden) and generated_fragment(r, curve, hidden)))
        else:return
        rules.append(r)
    if missing.all():
        return
    # Without a run start, only a fully anchored flat island is unambiguous.
    if generated.all() and (missing.any() or not loop.hole or data.ports or not all(
            type(r) is _SourceRule and r.z0 == r.z1 == rules[0].z0 and r.k0 == r.k1 == 0.
            for r in rules)):
        return
    values = np.empty((n, 2, 3))
    ready = np.zeros(n, bool)
    for port in data.ports:
        ids = list(port.vertices)
        ix = ids[:-1]
        # Check the arithmetic in ProfileEdge.sample, including roundoff at t=1.
        if all(rules[i].first_u == a and rules[i].first_u + (rules[i].last_u - rules[i].first_u) == b
               for i, a, b in zip(ix, port.outward_u, port.outward_u[1:])):
            ready[ix] = True
            values[ix, 0, 0] = data.heights[ix]
            values[ix, 0, 1:] = data.gradients[ix]
            values[ix, 1, 0] = data.heights[ids[1:]]
            values[ix, 1, 1:] = data.gradients[ids[1:]]
    # Gather native samples at matching endpoints in the same windows.
    ts=np.array([0.,1.])
    for start in range(0,n,64):
        yield
        pieces=[];gather=[];solo=[]
        for i in range(start,min(n,start+64)):
            if missing[i] or ready[i]:continue
            rule=rules[i]
            if type(rule) is ProfileEdge or (type(rule) is _SourceRule and rule.z0==rule.z1 and rule.k0==rule.k1):
                pieces.append(rule);gather.append((i,2))
            elif type(rule) is SourceOffsetRule:
                breaks=rule.polynomial_breaks()
                if not breaks:
                    pieces.append(rule);gather.append((i,2))
                elif 0.<breaks[0]<=breaks[-1]<1.:
                    pieces.extend((_RulePiece(rule,0.,breaks[0]),_RulePiece(rule,breaks[-1],1.)))
                    gather.extend(((i,0),(i,1)))
                else:return
            else:solo.append(i)
        if len(pieces)>=4:
            vals,ok,_=_samples(pieces,ts)
            if not ok.all():return
            for j,(i,k) in enumerate(gather):
                if k==2:values[i]=vals[j]
                else:values[i,k]=vals[j,k]
        else:
            solo.extend(i for i,k in gather if k!=1)
        for i in solo:
            for k in (0,1):
                z,g=rules[i].sample(float(k))
                values[i,k,0]=z;values[i,k,1:]=g
    # Only ordinary chains outside the transition policy.
    for i in np.flatnonzero(generated & ~np.roll(generated,1)):
        j=i
        while generated[j]:j=(j+1)%n
        a=rules[i-1].sample(1.)[0] if missing[i-1] else values[i-1,1,0]
        b=rules[j].sample(0.)[0] if missing[j] else values[j,0,0]
        if abs(float(a)-float(b))>1.e-10:return
    both=~(missing|np.roll(missing,1))
    idx=np.flatnonzero(both)
    a=values[idx-1,1];b=values[idx,0]
    if (np.any(abs(a[:,0]-b[:,0])>5.e-8)
            or np.any(abs(np.linalg.norm(a[:,1:],axis=1)-np.linalg.norm(b[:,1:],axis=1))>5.e-8)):
        return
    for start in np.flatnonzero(missing & ~np.roll(missing,1)):
        yield
        ids=[];i=int(start)
        while missing[i]:
            ids.append(i);i=(i+1)%n
        za,ga=values[start-1,1,0],values[start-1,1,1:]
        zb,gb=values[i,0,0],values[i,0,1:]
        vectors=loop.xy[(np.array(ids)+1)%n]-loop.xy[ids]
        lengths=np.linalg.norm(vectors,axis=1)
        if np.any(lengths <= 0.) or not np.isfinite(lengths).all():
            return
        units=vectors/lengths[:,None]
        if min(ga@-right(units[0]),gb@-right(units[-1]))<0.:return
        ka,kb=float(np.linalg.norm(ga)),float(np.linalg.norm(gb))
        if za!=zb or ka!=kb:return
        stations=np.r_[0.,np.cumsum(lengths)]
        if np.any(np.diff(stations) <= 0.):return
        for j,k in enumerate(ids):
            rules[k]=CurbEdge(float(za),float(zb),ka,kb,float(stations[-1]),float(stations[j]),float(stations[j+1]),tuple(units[j]))
            values[k,:,0]=za
            x,y=units[j]
            values[k,:,1]=0.*x-ka*y
            values[k,:,2]=0.*y-ka*(-x)
    heights=values[:,0,0].copy()
    gradients=values[:,0,1:].copy()
    endpoints=values[:,:,0].T.copy()
    if not np.isfinite(values).all() or np.max(abs(np.roll(endpoints[1],1)-endpoints[0]))>1.e-7:return
    for port in data.ports:
        indices=list(port.vertices)
        heights[indices]=data.heights[indices]
        gradients[indices]=data.gradients[indices]
    if heights.min()<data.datum-1e-8 or heights.max()>data.ceiling+1e-8:return
    heights.flags.writeable=gradients.flags.writeable=endpoints.flags.writeable=False
    rules=tuple(rules)
    return replace(data,heights=heights,gradients=gradients,rules=rules,_endpoint_table=(rules,endpoints))
