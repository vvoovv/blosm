"""One-sided prediction domains for smooth, junction-owned dimensional changes."""
from dataclasses import dataclass
import numpy as np
from .model import Key
from .paths import Path
from .routes import Route
from .source_identity import matches_current_section


@dataclass(frozen=True)
class TransitionJetDomain:
    approach: object

    @classmethod
    def create(cls, context, approach):
        from .intersections import Approach
        route = approach.path
        if (type(approach) is not Approach or type(route) is not Route
                or hasattr(approach, 'field') or not getattr(route, 'absorbed_sites', ())
                or any(type(p.path) is not Path or p.path.exact for p in route.pieces)):
            return None
        # JunctionTransitions._extend certified the terminal offset reach on
        # every piece. Require those same resources and terminal dimensions.
        terminal = route.pieces[-1]
        sign = 1 if terminal.forward else -1
        profile = context[Key('profile', terminal.section.id)].oriented(int(not terminal.forward))
        if (len(route.pieces) < 2 or getattr(route, 'mouth_piece', None) is not terminal
                or approach.source is not route.pieces[0].section
                or approach.end != int(not route.pieces[0].forward)
                or approach.width != terminal.section.width
                or approach.offset != sign * terminal.section.offset
                or approach.profile != profile or route.mouth_profile != profile
                or not np.array_equal(route.stations, np.r_[0., np.cumsum(
                    [p.path.length for p in route.pieces])])
                or route.stations[-1] != approach.length or route.length != approach.length
                or any(p.path is not context[Key('path', p.section.id)]
                       or not matches_current_section(context, p.section) for p in route.pieces)):
            raise ValueError('Smooth transition lost its original route or terminal profile')
        return cls(approach)

    def outward_knots(self):
        route = self.approach.path
        yield from route.stations
        for start, piece in zip(route.stations, route.pieces):
            path = piece.path
            if len(path.knots) > 2:
                at = path.station(path.knots[1:-1])
                yield from start + (at if piece.forward else path.length - at)

    def gradient(self, station, q, interval):
        a = self.approach
        route = a.path
        at = np.asarray(station, dtype=float).reshape(-1)
        low, high = sorted(interval)
        margin = 128. * np.finfo(float).eps * max(1., a.length)
        if (not low < high or not np.isfinite((low, high, q)).all()
                or not np.isfinite(at).all() or np.any(at < low - margin)
                or np.any(at > high + margin)):
            raise ValueError('Invalid smooth transition prediction interval')
        if high <= 0.:
            normal = np.broadcast_to(a.frame(0.)[2], (len(at), 2))
        else:
            index = int(np.searchsorted(route.stations, .5 * (low + high), side='right')) - 1
            if (index < 0 or index >= len(route.pieces) or low < route.stations[index] - margin
                    or high > route.stations[index + 1] + margin):
                raise ValueError('Smooth transition crosses a route seam')
            piece = route.pieces[index]
            normal = piece.frame(np.clip(at - route.stations[index], 0., piece.path.length))[2]
        # Smooth offset tangents stay parallel to the centreline. The whole
        # lead uses the mouth profile, including the absorbed inner Section.
        return a.profile.derivative(q) * normal / (.5 * a.width)
