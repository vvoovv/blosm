"""Certify that two original carriageways cannot share a radial fibre."""
import math
import numpy as np

from .bundle_angular_curves import AngularCoordinates
from .bundle_axis import AxialChartUnavailable
from .bundles import _beziers
from .mesh import cross
from .model import Key


def _separation_margin(controls, center, inward, reach):
    projected = (controls-center) @ inward
    scale = max(1., reach, float(np.max(np.abs(controls))), float(np.max(np.abs(center))))
    return float(projected.min())-reach-128.*np.finfo(float).eps*scale


def separated_body_proof(context, bundle, owned):
    """Keep the original single-carriageway profiles on disjoint source regions."""
    if (not any(item is bundle for item in context.network.bundles)
            or len(bundle.members) != 2 or len(owned) != 2
            or any(len(member.path) != 1 for member in bundle.members)):
        return None

    visits = tuple(member.path[0] for member in bundle.members)
    if visits[0].section_id == visits[1].section_id:
        return None
    paths = tuple(context[Key('path', visit.section_id)] for visit in visits)
    profiles = tuple(context[Key('profile', visit.section_id)] for visit in visits)
    reaches = tuple(abs(path.section.offset)+.5*path.section.width for path in paths)
    for role, (visit, path, profile, reach, sources) in enumerate(zip(visits, paths, profiles, reaches, owned)):
        if (path.exact or not sources or reach*path.curvature_bound >= 1.
                or profile.oriented(int(not visit.forward)).half != (1 if role == 0 else -1)
                or any(item.path is not path or item.profile != profile
                       or not 0. <= item.first < item.last <= path.length for item in sources)):
            return None

    frame = AngularCoordinates.__new__(AngularCoordinates)
    middle = tuple(path.frame(.5*path.length) for path in paths)
    first, last = (item[0] for item in middle)
    between = last-first
    distance = float(np.linalg.norm(between))
    if not math.isfinite(distance) or distance <= 1e-8:
        return None
    normal = between/distance
    frame.center = first+.5*between
    frame.scale = .5*distance
    frame.angle = math.atan2(normal[0], -normal[1])
    margins = tuple(_separation_margin(np.asarray(_beziers(path)), frame.center, sign*normal, reach)
                    for path, sign, reach in zip(paths, (-1., 1.), reaches))
    if any(not math.isfinite(margin) or margin <= 1e-8 for margin in margins):
        return None

    # The branch cut lies on the separating line. Each full-width strip
    # therefore stays on one continuous angular branch, away from the pole.
    direction = cross(first-frame.center, middle[0][1])
    frame.direction = float(np.sign(direction))*(1. if visits[0].forward else -1.)
    try:
        progress = tuple(frame.certify(path, forward=visit.forward) for path, visit in zip(paths, visits))
    except AxialChartUnavailable:
        return None
    if any(not math.isfinite(bound) or bound <= 1e-8 for bound in progress):
        return None
    return dict(sections=tuple(visit.section_id for visit in visits),
                center=tuple(map(float, frame.center)), halfplane_margins=margins,
                angular_progress=progress)
