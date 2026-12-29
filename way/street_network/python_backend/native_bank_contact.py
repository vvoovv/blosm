"""Common tangent for two source-owned low edges ending at complete road profiles."""
from dataclasses import asdict
import math
import numpy as np
from .conditions import ProfileEdge
from .compounds import rim_label
from .model import Key
from .source_bank_reconciliation import NativeBankWitness, SourceBankDiscovery
from .source_curb_conditions import _NativeCoordinateRule
def require(test, description):
    if not test:
        raise ValueError(description)


class Taper:
    """Keep the native curb height and attenuate its inward derivative."""
    def __init__(self, native, start, stop):
        self.native, self.start, self.stop = native, start, stop

    def weight(self, t):
        u = self.start + np.asarray(t)*(self.stop-self.start)
        return u**3*(10.+u*(-15.+6.*u))

    def sample(self, t):
        z,g = self.native.sample(t)
        return z,g*self.weight(t)[...,None]

    def polynomial_breaks(self):
        return self.native.polynomial_breaks()

    def sample_piece(self, t, a, b):
        z,g = self.native.sample_piece(t,a,b)
        return z,g*self.weight(a+np.asarray(t)*(b-a))[...,None]


def source_station(rule, t):
    part = rule.records[0 if t == 0. else -1]
    p0,p1,path,profile,s0,s1,side = part
    at = (rule.first+t*(rule.last-rule.first))*rule.curve.length
    return s0+np.clip((at-p0)/(p1-p0),0.,1.)*(s1-s0)


def arm_at(resolver, spans, points, labels, original, join, direction):
    n = len(spans)
    j = (join-1 if direction==-1 else join) % n
    own, side = spans[j].owner, labels[j].index
    require(own.kind=='cycle_port', 'Contact needs a native port on each side')
    lengths = []
    items = []
    while spans[j].owner==own and labels[j].kind=='curb' and labels[j].index==side:
        label = labels[j]
        token = own,side,float(label.first),float(label.last)
        native = resolver.source_rule(*token)
        require(type(native) is _NativeCoordinateRule, 'Contact needs original bank coordinates')
        lengths.append(float(np.linalg.norm(points[(j+1)%n]-points[j])))
        items.append((j,token,native))
        j = (j+direction) % n
        require(len(items)<n,'Bank reaches no road mouth')
    require(spans[j].owner==own and labels[j].kind=='mouth' and isinstance(original[j],ProfileEdge),
            'Exposed native bank does not terminate at its own complete road mouth')
    mouth = original[j]
    require(len(resolver.sources[own].layout.approaches)==1 and
            resolver.sources[own].layout.approaches[0] is mouth.approach,'Foreign approach at the mouth')
    record = items[0][2].records[0]
    path,profile,sign = record[2],record[3],record[-1]
    sid = path.section.id
    require(all(r[2] is path and r[3] is profile and r[-1]==sign for _,_,rule in items for r in rule.records),
            'An exposed bank changes native path, profile or side')
    require(path is resolver.context[Key('path',sid)] and profile is resolver.context[Key('profile',sid)]
            and profile.value(sign)==0.,'Bank is not the original low edge')
    require(not path.exact and abs(float(profile.derivative(sign))) / (.5 * path.section.width)
            <= resolver.maximum_slope, 'Native bank slope exceeds the certified smooth-profile scope')
    tip_t,far_t = (1.,0.) if direction==-1 else (0.,1.)
    mouth_t = 1. if direction==-1 else 0.
    za,ga = items[-1][2].sample(far_t)
    zb,gb = mouth.sample(mouth_t)
    require(abs(za-zb)<1e-10 and np.linalg.norm(ga-gb)<1e-7, 'Native bank fails to meet its own mouth plane')
    stations = [source_station(items[0][2],tip_t)]
    for _,_,rule in items:
        require(abs(source_station(rule,tip_t)-stations[-1])<1e-8, 'Native longitudinal bank stations are discontinuous')
        stations.append(source_station(rule,far_t))
    require(np.all(np.diff(stations)>0.) or np.all(np.diff(stations)<0.), 'Native stations reverse')
    lengths = np.asarray(lengths)
    progress = np.r_[0.,np.cumsum(lengths)]
    progress /= progress[-1]
    result = {}
    for k,(_,token,rule) in enumerate(items):
        a,b = progress[k:k+2]
        result[token] = Taper(rule,b,a) if direction==-1 else Taper(rule,a,b)
    tip_z,tip_g = items[0][2].sample(tip_t)
    tip_station, mouth_station = stations[0],stations[-1]
    xyz = path.point(tip_station,path.section.offset+.5*path.section.width*sign)
    native=items[0][2]
    prepared=native.curve(native.first+tip_t*(native.last-native.first))
    source_error=float(np.linalg.norm(points[join]-xyz))
    prepared_error=float(np.linalg.norm(points[join]-prepared))
    declared=native.curve.source_coordinates.maximum_chord_error
    require(prepared_error<1e-8,'The two prepared source banks do not meet at the specified contact')
    require(source_error<=1e-8 or (declared is not None and source_error<=declared),
            f'Native contact displacement {source_error} exceeds its original chord budget {declared} for {own.text()}')
    return result,dict(owner=own.text(),section=sid,side=sign,width=path.section.width,
        end=mouth.approach.end,profile=asdict(profile),exact=path.exact,
        native_interval=tuple(sorted((float(tip_station),float(mouth_station)))),
        tip_station=float(tip_station), mouth_station=float(mouth_station), mouth_route_station=mouth.station,
        tip_height=float(tip_z),tip_gradient=tip_g.tolist(),mouth_gradient=gb.tolist(),
        curb_length=float(lengths.sum()),spans=len(items),source_error_m=source_error,
        prepared_error_m=prepared_error,declared_chord_error=declared)


def contact(resolver, spans, points, original, error):
    a,b,xy = error.join
    exact = [i for i,span in enumerate(spans) if span.owner==b and spans[i-1].owner==a and tuple(points[i])==xy]
    require(len(exact)==1 and a!=b,'Missing unique native bank intersection')
    i, = exact
    v,w = points[i]-points[i-1], points[(i+1)%len(points)]-points[i]
    v,w = v/np.linalg.norm(v),w/np.linalg.norm(w)
    cross = v[0]*w[1]-v[1]*w[0]
    require(cross < -1e-6, 'Contact is not a noncollinear reentrant exterior')
    turn = math.atan2(cross, v@w)
    labels = [rim_label(s,resolver.sources) for s in spans]
    new_rules = {}
    domains = []
    discovery = SourceBankDiscovery(resolver.context,resolver.group)
    for d in (-1,1):
        rules,arm = arm_at(resolver,spans,points,labels,original,i,d)
        require(new_rules.keys().isdisjoint(rules), 'Two taper domains share a bank')
        new_rules.update(rules)
        domains.append(arm)
        bank = discovery.describe(spans[(i-1 if d==-1 else i)],d==-1)
        require(isinstance(bank,NativeBankWitness) and bank.token==(arm['section'],arm['side'])
            and any(lo<=arm['native_interval'][0] and hi>=arm['native_interval'][1] for lo,hi in bank.intervals),
            'Contact lost its source-owned interval')
        arm['origins']=[str(origin) for origin in bank.origins]
    require(domains[0]['section']!=domains[1]['section'] and domains[0]['tip_height']==domains[1]['tip_height'],
            'Need distinct original roads with a common edge level')
    return new_rules,dict(xy=xy,interior_angle=180.-math.degrees(turn),arms=domains)
