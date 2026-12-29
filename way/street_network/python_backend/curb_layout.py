"""Finite source leads at selection cuts and changes in carriageway width.

Circular fillets retain their contacts. Only an inconclusive/failed width
continuation may request longer leads; no source point, profile or radius moves.
The ownership planner still has to reconcile any newly overlapping footprints.
"""
from .continuations import ContinuationReachError


def _selection_mouth(arm, previous, following, station, settings):
    """Share a straight lead with an otherwise unmeshable selection tail."""
    from .routes import Route
    route = arm.path
    if type(route) is not Route or len(route.pieces) != 1:
        return station
    piece = route.pieces[0]
    section = piece.section
    if (1 if piece.forward else 0) not in section.selection_ends:
        return station
    path = piece.path
    if (arm.profile.half or previous.continuation or following.continuation
            or len(path.points) != 2 or (not path.exact and path.curvature_bound > 1e-12)):
        return station

    from .intersections import half_intervals
    intervals = 2 * half_intervals(settings)
    pitch = section.width / intervals
    # Two equal longitudinal cells give ratio 2*pitch/gap. Aim for 7
    # rather than rounding directly onto the float32 publication limit of 8.
    if not 1e-6 < arm.length - station < pitch / 4.:
        return station
    tail = 2. * pitch / 7.
    candidate = arm.length - tail
    contact = max(0., previous.stations[1], following.stations[0])
    if (tail > 2. * settings.spacing or candidate <= contact
            or candidate < getattr(route, 'minimum_mouth', 0.)):
        return station

    import numpy as np
    from .road_grading import valid_road_grid
    first, last = (candidate, path.length) if piece.forward else (0., path.length - candidate)
    offsets = section.offset + section.width * np.linspace(-.5, .5, intervals + 1)
    if valid_road_grid(path, np.linspace(first, last, 3), offsets):
        return candidate
    return station


def finite_boundaries(junction, approaches, corners, stations, settings, *, maximum_steps=16):
    from .intersections import BoundaryCurve, IntersectionProvider, ApproachExtentError
    stations = [_selection_mouth(arm, corners[i-1], corners[i], stations[i], settings)
                for i, arm in enumerate(approaches)]
    count = len(stations)
    for step in range(maximum_steps + 1):
        boundaries, failed = [], []
        for i, corner in enumerate(corners):
            try:
                boundaries.append(BoundaryCurve(corner,
                    (stations[i], stations[(i + 1) % count]), settings.curve_tolerance))
            except ContinuationReachError:
                if not corner.continuation:
                    raise
                failed.append(i)
        if not failed:
            return stations, boundaries
        if step == maximum_steps:
            raise ContinuationReachError('Width continuation exhausts its bounded source-lead budget')
        increments = {}
        for i in failed:
            corner = corners[i]
            reach = max(corner.radius, .5*max(corner.first.width, corner.second.width))
            increment = max(.125, reach/8.)
            for index in (i, (i + 1) % count):
                increments[index] = max(increments.get(index, 0.), increment)
        exhausted = []
        for index, increment in increments.items():
            approach = approaches[index]
            candidate = IntersectionProvider.mouth_station(approach, stations[index] + increment, settings)
            if not IntersectionProvider.mouth_fits(approach, candidate):
                exhausted.append((approach, candidate))
            else:
                stations[index] = candidate
        if exhausted:
            # The caller may form a source-owned compound, but may never
            # extrapolate a real neighboring site or known scope boundary.
            raise ApproachExtentError(junction, exhausted)
