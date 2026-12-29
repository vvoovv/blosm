"""Finite equal-radius S bends for an exposed width step at a junction."""
from dataclasses import replace
import math
import numpy as np

from .compound_curbs import CircularCurb, CompositeCurb
from .intersections import Approach
from .local_width_continuation import LocalBank
from .mesh import cross
from .paths import right
from .source_strip_containment import SourceStripContainmentError


class BankArcPair:
    """One crossfall interpolation domain with a mandatory tangent join."""

    def __init__(self, corner, arcs):
        self.corner = corner
        self.chain = CompositeCurb(corner, arcs)
        self.length = self.chain.length

    def __call__(self, t):
        return self.chain(t)

    def sample(self, sampler, first, last):
        return self.chain.certified_parameters(sampler, first, last)


def _pair_steps(corner, mouths, failing_section):
    arms = corner.first, corner.second
    wide = int(arms[1].width > arms[0].width)
    narrow = 1-wide
    if (corner.center is None or corner.sweep <= 0. or corner.median_cap
            or corner.radius_mode != 'STRICT' or corner.radius != corner.requested_radius
            or arms[wide].source.id != failing_section
            or arms[wide].width <= arms[narrow].width + 1e-6
            or not corner.stations[narrow] < 0. <= corner.stations[wide]
            or arms[0].direction @ arms[1].direction >= 0.
            or arms[0].profile.datum != arms[1].profile.datum
            or any(type(a) is not Approach or a.offset or a.profile.half
                   or len(a.path.pieces) != 1 or a.path.pieces[0].path.exact for a in arms)):
        return None
    r = corner.radius
    offsets = -.5*arms[0].width, .5*arms[1].width

    def frame(i, station):
        # A regular Smooth offset has the tangent of its parent path.
        origin, direction, normal = arms[i].frame(station)
        point = origin + offsets[i]*normal
        tangent = -direction if i == 0 else direction
        center = point + (r if i == narrow else -r)*right(tangent)
        return point, tangent, center

    fixed = frame(wide, 0.)

    def residual(s):
        delta = frame(narrow, s)[2] - fixed[2]
        return delta @ delta - 4*r*r

    # Opposite turns have a common tangent at the midpoint of the
    # centers exactly when their separation is twice the radius.
    lo, hi = 0., mouths[narrow]
    if not residual(lo) < 0. < residual(hi):
        return None
    for step in range(48):
        if step % 8 == 0:
            yield
        mid = .5*(lo+hi)
        if residual(mid) > 0.:
            hi = mid
        else:
            lo = mid
    stations = [0., 0.]
    stations[narrow] = .5*(lo+hi)
    if any(m-s <= 1e-8 for m, s in zip(mouths, stations)):
        return None
    frames = [fixed, fixed]
    frames[narrow] = frame(narrow, stations[narrow])
    if abs(np.linalg.norm(frames[0][2]-frames[1][2])-2*r) > 1e-9:
        return None
    join = .5*(frames[0][2]+frames[1][2])
    proxy = replace(corner, center=None, start_angle=0., sweep=0.,
                    stations=tuple(stations), fit_policy='STRICT_TANGENT_ARC_PAIR')
    arcs = []
    for i, (point, tangent, center) in enumerate(frames):
        start, stop = (point, join) if i == 0 else (join, point)
        a, b = start-center, stop-center
        sweep = math.atan2(cross(a, b), a @ b)
        sign = 1 if i == wide else -1
        if not 1e-6 < sign*sweep < .5*math.pi:
            return None
        if np.linalg.norm(-sign*right(point-center)/r-tangent) > 1e-8:
            return None
        arcs.append(CircularCurb(replace(proxy, center=center,
            start_angle=math.atan2(a[1], a[0]), sweep=sweep)))
    curve = CompositeCurb(proxy, (
        LocalBank(arms[0], mouths[0], stations[0], offsets[0]),
        BankArcPair(proxy, arcs),
        LocalBank(arms[1], stations[1], mouths[1], offsets[1])))
    record = dict(policy=proxy.fit_policy, radius=r, curvature_bound=1./r,
                  replaced_circle_stations=list(corner.stations), contacts=stations,
                  sections=[a.source.id for a in arms], original_mouth_planes_preserved=True,
                  centers=[center.tolist() for _, _, center in frames], join=join.tolist(),
                  sweeps=[arc.corner.sweep for arc in arcs])
    return proxy, curve, record


def fit_steps(context, site, layout, failing_section, certify_steps):
    """Last resort after an ordinary source union exposes an internal seam."""
    tested = 0
    for i, corner in enumerate(layout.corners):
        mouths = layout.outward_stations[i], layout.outward_stations[(i+1) % len(layout.corners)]
        result = yield from _pair_steps(corner, mouths, failing_section)
        if result is None:
            continue
        tested += 1
        proxy, curve, record = result
        corners, curves = list(layout.corners), list(layout.boundaries)
        corners[i], curves[i] = proxy, curve
        candidate = replace(layout, corners=tuple(corners), boundaries=tuple(curves))
        try:
            prepared, proof = yield from certify_steps(context, site, candidate)
        except SourceStripContainmentError:
            continue
        record.update(corner=i, candidates_tested=tested)
        return prepared, proof, record
    return None
