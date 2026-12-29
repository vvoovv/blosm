"""Plan a paved crossing and set median noses back from its through lanes."""
from copy import copy
from dataclasses import replace
import math
import numpy as np
from .corner_radii import CornerContactError, CornerRadiusPolicy
from .divided_crossings import classify, UnprovenCrossing
from .model import End, Key


def _fit_pair(planner, chain, arms, widths):
    """Fit the two facing shoulders together or decline the entire cap.

    Only the transient offset used for contact sees the through width. Keep
    source objects, incoming profiles, trim coordinates and radius owners.
    """
    if len(chain) != 2:
        raise UnprovenCrossing('Median needs one complete crossing route')
    contacts = []
    for first, last in chain:
        site = planner.topology.incidents[first]
        if site != planner.topology.incidents[last]:
            raise UnprovenCrossing('Missing physical corner')
        a, b = arms[first], arms[last]
        if first.section_id in widths:
            a = copy(a)
            a.width = widths[first.section_id]
        if last.section_id in widths:
            b = copy(b)
            b.width = widths[last.section_id]
        radius, mode = planner.sites[site].corner_radius(first)
        contacts.append((a, b, mode, tuple(CornerRadiusPolicy.candidates(radius, mode))))
    settings = planner.context.network.settings
    for attempt in range(max(len(item[-1]) for item in contacts)):
        yield
        corners = []
        for a, b, mode, choices in contacts:
            index = min(attempt, len(choices)-1)
            try:
                c = yield from CornerRadiusPolicy.solve_steps(
                    a, b, choices[index], 'STRICT', math.radians(settings.continuation_angle_degrees))
            except CornerContactError:
                break
            if c.center is None:
                break
            corners.append(replace(c, requested_radius=choices[0], radius_mode=mode,
                                   radius_attempts=choices[:index+1], fit_policy='DIVIDED_MEDIAN_CLEARANCE'))
        if len(corners) == 2:
            left, right = corners
            # Keep space for a resolved straight bank between the shoulders.
            free = left.second.length - left.stations[1] - right.stations[0]
            if free >= .5*settings.cell_size:
                return tuple(corners)
    raise UnprovenCrossing('No disjoint pair of permitted shoulder radii')


def median_caps(planner, specification, chains, crossing):
    if set(specification.median_pairs) != set(crossing.medians):
        raise UnprovenCrossing('Outer Bundle profiles do not face their median')
    arms = {End(a.source.id, a.end): a for j in crossing.origin.sites
            for a in planner.layouts[Key('intersection', j)].approaches}
    widths = dict(crossing.widths)
    result = {}
    for pair in crossing.medians:
        result[pair] = yield from _fit_pair(planner, chains[pair], arms, widths)
    return result


def certify_clearance(context, boundary, crossing):
    """Prove that no boundary edge enters any finite straight through strip.

    The caller has already proved one simple rim and interior centerlines.
    Clip each rim segment to the longitudinal slab of the through link. Its
    transverse coordinate is linear, so its extreme values occur at the
    clipped endpoints. This includes chords with both vertices outside.
    """
    for sid, width in crossing.widths:
        path = context[Key('path', sid)]
        a, b = path.points[[0, -1]]
        length = np.linalg.norm(b-a)
        if length < 1e-7 or abs(path.length-length) > 1e-7 or (
                not path.exact and path.curvature_bound > 1e-10):
            raise UnprovenCrossing('A curved interior needs a curved clearance proof')
        axis = (b-a)/length
        p = boundary-a
        x = p @ axis
        y = p @ np.array((-axis[1], axis[0]))
        x1 = np.roll(x, -1)
        use = (np.maximum(x, x1) >= 0.) & (np.minimum(x, x1) <= length)
        y1 = np.roll(y, -1)
        rate = np.divide(y1-y, x1-x, out=np.zeros_like(y), where=abs(x1-x) > 1e-12)
        lo = y + rate*(np.clip(x, 0., length)-x)
        hi = y1 + rate*(np.clip(x1, 0., length)-x1)
        half = .5*width - 1e-7
        if np.any(use & (np.minimum(lo, hi) < half) & (np.maximum(lo, hi) > -half)):
            raise UnprovenCrossing('The median or exterior obstructs an incoming carriageway')


def crossing_steps(planner, groups):
    """Replace only whole, unprotected groups. Retain the old plan on rejection."""
    origins = [j.crossing_origin for j in planner.sites.values() if j.crossing_origin is not None]
    if not origins:
        return groups
    sections = planner.context.network.section_index
    occupied = set()
    for origin in sorted(origins, key=lambda x: x.logical_id):
        yield
        members = tuple(Key('intersection', j) for j in origin.sites)
        sites = set(members)
        if (not sites <= planner.layouts.keys() or not sites.isdisjoint(occupied)
                or len(sites) > planner.maximum_members
                or any(not sites.isdisjoint(g.members) and not sites.issuperset(g.members) for g in groups)):
            continue
        try:
            crossing = classify(planner, origin, sections)
            group = yield from planner.exterior_steps(members, crossing=crossing)
        except ValueError:
            # This is an optional replacement of already resolved ownership.
            # No partial trims, invented links or disconnected caps survive.
            continue
        groups = tuple(g for g in groups if sites.isdisjoint(g.members)) + (group,)
        occupied.update(sites)
    return groups
