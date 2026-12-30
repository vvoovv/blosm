"""Keep a third carriageway inside the outer curb of a skew crossing.

At a shallow fork a wide arm can project beyond the corner of its two
neighbours. Its largest intrusion can occur several metres from the node.
Only propose a new curve here. The ordinary width proof still decides.
"""
from dataclasses import replace
import math
import numpy as np

from .compound_dimensional_corners import DimensionalCompositeCurb
from .continuations import ContinuationReachError, WidthContinuation
from .free_pads import EnvelopeBoundary
from .local_width_continuation import LocalBank, LocalTransition
from .model import End
from .paths import right
from .source_root_curves import NativeCurvatureCore, bounded_bell
from .source_root_ports import OriginalRootPortUnavailable, native_bank_curvature
from .source_strip_containment import SourceStripContainmentError


def _amplitude(base, points, tolerance):
    """Project bank samples onto the monotone chord coordinate of the core.

    The degree-six displacement is normal to the chord. At a fixed projected
    coordinate, displacement per metre of amplitude is exactly 64 t³ (1-t)³.
    Ignore endpoint roundoff before division by the vanishing basis.
    """
    first, last = base.controls[[0, -1]]
    length = np.linalg.norm(last-first)
    axis = (last-first)/length
    target = (points-first) @ axis
    inside = (target > 0.) & (target < length)
    target = target[inside]
    low, high = np.zeros_like(target), np.ones_like(target)
    for _ in range(32):
        mid = .5*(low+high)
        before = (base(mid)-first) @ axis < target
        low[before] = mid[before]
        high[~before] = mid[~before]
    t = .5*(low+high)
    outward = right(axis)
    excess = (points[inside]-base(t)) @ outward
    # Sampling is only a search hint. The final candidate must contain all
    # continuous source cells, including the contact neighbourhoods.
    required = np.maximum(0., excess-.2*tolerance)/(64.*(t*(1.-t))**3)
    return outward, float(required.max(initial=0.)) + 3.*tolerance


def _transition(corner, mouths, contacts, points, limit, tolerance):
    a, b = corner.first, corner.second
    s, t = contacts
    first, va = a.jet(s, -.5*a.width)
    last, vb = b.jet(t, .5*b.width)
    radius = corner.radius
    curvatures = (native_bank_curvature(a, s, -1, reverse=True), native_bank_curvature(b, t, 1))
    base = NativeCurvatureCore(WidthContinuation(first, last, -va, vb, radius, refine_curvature=True),
                               curvatures, radius)
    outward, amplitude = _amplitude(base, points, tolerance)
    if amplitude > limit:
        return None
    curve = bounded_bell(base, outward, amplitude, radius, index=None, maximum_distance=limit)
    trial = replace(corner, center=None, start_angle=0., sweep=0., stations=contacts,
                    continuation=True, fit_policy='STYLE_SKEW_BANK_ENVELOPE')
    core = EnvelopeBoundary(trial, curve)
    core.mouths = contacts
    pieces = (LocalBank(a, mouths[0], s, -.5*a.width), LocalTransition(core),
              LocalBank(b, t, mouths[1], .5*b.width))
    return trial, DimensionalCompositeCurb(trial, pieces, tolerance), curve


def fit_steps(context, site, layout, failure, bounds, certify_steps):
    """Try a finite outer lead before decomposing a failed four-arm crossing."""
    if len(layout.corners) != 4:
        return None
    arms = layout.approaches
    failing = [a for a in arms if a.source.id == failure.section_id]
    if len(failing) != 1:
        return None
    arm, = failing
    limits = bounds.limits()
    tolerance = min(.001, context.network.settings.curve_tolerance)
    for i, corner in enumerate(layout.corners):
        a, b = corner.first, corner.second
        if (corner.center is None or corner.radius_mode != 'STYLE' or corner.median_cap
                or a.profile.half or b.profile.half or a.profile.datum != b.profile.datum
                or not math.pi/2 < corner.gap < math.pi or min(corner.stations) >= 0.
                or arm in (a, b) or any(p.path.exact for x in (a, b) for p in x.path.pieces)):
            continue
        # Both ends of this outer curb border acute forks. Preserve their
        # rounded noses, the opposite curb, and every original mouth plane.
        if max(layout.corners[i-1].gap, layout.corners[(i+1) % 4].gap) >= math.pi/2:
            continue
        width = min(a.width, b.width)
        if arm.width <= width:
            continue
        limit = max(.25*width, .5*(arm.width-width))
        mouths = layout.outward_stations[i], layout.outward_stations[(i+1) % 4]
        maximum = tuple(limits[End(x.source.id, x.end)] for x in (a, b))
        # Fixed-size probes cannot change the approved sampling of the mesh.
        points = np.vstack([x.point(np.linspace(0., m, 129), side*.5*x.width)
                            for x, m in zip(arms, layout.outward_stations) for side in (-1, 1)])
        attempts = 0
        for factor in (1.5, 1.25, 1.75, 1., 2., .75, .5):
            contacts = tuple(max(s, 0.) + factor*width for s in corner.stations)
            if any(s > maximum[k] or s >= x.path.pieces[0].path.length
                   for k, (x, s) in enumerate(zip((a, b), contacts))):
                continue
            yield
            attempts += 1
            try:
                result = _transition(corner, mouths, contacts, points, limit, tolerance)
            except (ContinuationReachError, OriginalRootPortUnavailable):
                continue
            if result is None:
                continue
            trial, boundary, curve = result
            corners, boundaries = list(layout.corners), list(layout.boundaries)
            corners[i], boundaries[i] = trial, boundary
            candidate = replace(layout, corners=tuple(corners), boundaries=tuple(boundaries))
            try:
                prepared, proof = yield from certify_steps(context, site, candidate)
            except SourceStripContainmentError:
                continue
            return prepared, proof, dict(policy=trial.fit_policy, corner=i, contacts=contacts,
                sections=[a.source.id, b.source.id], protected_section=arm.source.id,
                radius=trial.radius, curvature_bound=curve.curvature_bound,
                outward_offset=curve.envelope_distance, maximum_offset=limit,
                candidates_tested=attempts, original_mouth_planes_preserved=True)
    return None
