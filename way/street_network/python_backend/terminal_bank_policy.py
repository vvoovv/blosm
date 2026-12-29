"""A bounded height-only retry on a certified original terminal bank."""
import math
import numpy as np
from numpy.polynomial import Polynomial

from .conditions import CurbEdge
from .junction_bank_transitions import (
    JunctionBankTransitionUnavailable, OriginalJunctionBankDomain, _bank_span,
)
from .paths import right


PEAK = 45. / 32.
_ANTIDERIVATIVE = Polynomial((0., 1., 0., 0., 0., -2./5., 0., 0., 0., 1./9.))


class TerminalCurbEdge(CurbEdge):
    def polynomial(self):
        x = Polynomial((2.*self.first_station/self.length-1.,
                        2.*(self.last_station-self.first_station)/self.length))
        weight = .5 + .5*PEAK*_ANTIDERIVATIVE(x)
        speed = PEAK*(1.-x**4)**2
        change = self.last_height-self.first_height
        tangent = np.asarray(self.tangent)
        normal = right(tangent)
        polys = [self.first_height+change*weight]
        for axis in range(2):
            polys.append((change/self.length*tangent[axis])*speed
                         -normal[axis]*(self.first_slope+(self.last_slope-self.first_slope)*weight))
        result = np.zeros((10, 3))
        for index, polynomial in enumerate(polys):
            result[:len(polynomial.coef), index] = polynomial.coef
        return result

    def sample(self, t):
        fraction = (self.first_station + np.asarray(t)*(self.last_station-self.first_station))/self.length
        x = 2.*fraction-1.
        weight = np.clip(.5+.5*PEAK*_ANTIDERIVATIVE(x), 0., 1.)
        change = self.last_height-self.first_height
        along = change/self.length*PEAK*(1.-x**4)**2
        inward = self.first_slope+(self.last_slope-self.first_slope)*weight
        tangent = np.asarray(self.tangent)
        return self.first_height+change*weight, along[..., None]*tangent-inward[..., None]*right(tangent)

    def gradient_bound(self):
        return math.hypot(abs(self.last_height-self.first_height)*PEAK/self.length,
                          max(abs(self.first_slope), abs(self.last_slope)))


def terminal_domain(cls, resolver, junction, approach, side, native, forward,
                    mouths, opposite, same_side):
    if (len(mouths) != 1 or len(opposite) != 1 or len(same_side) != 1
            or not opposite[0][0] < 0. < same_side[0][0] < mouths[0] <= native.length):
        raise JunctionBankTransitionUnavailable('Terminal bank lacks two signed original contacts and a fixed mouth')
    return cls(junction, approach, side, mouths[0], mouths[0], opposite[0][1],
               native, forward, opposite_station=opposite[0][0], terminal_contact=same_side[0][0])


def terminal_extension(resolver, spans, labels, rules, points, junction, direction,
                       anchor, length, required):
    from .source_body_heights import _influence_steps, _owned_references, _represented
    from .source_body_references import BodyGuideLimits, BodyWork, SourceBodyUnavailable
    from .source_curb_coordinates import CurbCoordinates

    curve = resolver.sources[spans[anchor].owner].layout.boundaries[labels[anchor].index]
    coordinates = getattr(curve, 'source_coordinates', None)
    if (spans[anchor].owner.kind != 'cycle_port' or type(coordinates) is not CurbCoordinates
            or coordinates.approach is None or len(set(coordinates.sides)) != 1):
        return None
    try:
        domain = OriginalJunctionBankDomain.build(resolver, junction, coordinates.approach,
                                                   int(coordinates.sides[0]), terminal=True)
    except JunctionBankTransitionUnavailable:
        return None
    count = len(spans)
    added, high = [], domain.terminal_contact
    index = anchor
    for _ in range(count):
        if spans[index].owner != spans[anchor].owner or labels[index].kind != 'curb':
            return None
        try:
            _, interval, knots = _bank_span(resolver, spans[index], labels[index], rules[index],
                                           junction, terminal_domain=domain)
        except JunctionBankTransitionUnavailable:
            return None
        # Walk outward in native station order from the original contact.
        first, last = map(float, interval[::direction])
        if abs(first-high) > 1e-8 or last <= first:
            return None
        added.append(index)
        high = last
        length += float(np.linalg.norm(points[(index+1)%count]-points[index]))
        if abs(high-domain.mouth_station) <= 1e-8:
            break
        index = (index+direction)%count
    else:
        return None
    next_index = (index+direction)%count
    # This candidate must reach its own original fixed mouth on the same bank.
    if (spans[next_index].owner != spans[anchor].owner or labels[next_index].kind != 'mouth'
            or length < required or not knots[0 if direction == -1 else 1]):
        return None
    group, context = resolver.group, resolver.context
    low = domain.terminal_contact
    first, last = domain.native_interval(low, high)
    work = BodyWork(BodyGuideLimits())
    try:
        refs = [ref for ref in _owned_references(context, group, work)
                if ref.path is domain.native_path and ref.first <= first <= last <= ref.last]
        if len(refs) != 1:
            return None
        representations = {p.region.owner: _represented(context,p) for p in group.area_footprints}
        cores, _ = yield from _influence_steps(context, group, refs, representations, work)
    except SourceBodyUnavailable:
        return None
    if any(min(last, b) > max(first, a) for a, b in cores[refs[0]]):
        return None
    return added, length, domain, low, high
