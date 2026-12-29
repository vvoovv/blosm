"""Grade road rows on the retained polynomial centerline and both offset curbs."""
import math

import numpy as np

from .mesh import cross, publication_coordinates
from .paths import Path


class SignedOffsetBounds:
    """Enclose positive and negative curvature separately on short cubic pieces."""

    def __init__(self, path):
        self.path = path
        count = max(32, path.certificate_intervals)
        a, b, c = (path.coefficients[:, None, i] for i in (1, 2, 3))
        u = np.arange(count)[None, :, None] / count

        def velocity(t):
            return a + t * (2.*b + 3.*t*c)

        v0, v2 = velocity(u), velocity(u + 1./count)
        a0, a1 = 2.*b + 6.*u*c, 2.*b + 6.*(u + 1./count)*c
        v1 = v0 + (.5/count)*a0
        middle = velocity(u + .5/count)
        axis = middle / np.linalg.norm(middle, axis=-1, keepdims=True)
        speed = np.minimum.reduce([np.sum(v * axis, axis=-1) for v in (v0, v1, v2)])
        # These are the Bernstein coefficients of cross(velocity, acceleration).
        # Their convex hull encloses the signed numerator everywhere in the bin.
        det = np.stack((cross(v0, a0), (2.*cross(v1, a0) + cross(v0, a1))/3.,
                        (cross(v2, a0) + 2.*cross(v1, a1))/3., cross(v2, a1)))
        scale = np.maximum(1., np.maximum.reduce([abs(v).max(axis=-1) for v in (v0, v1, v2)]))
        eps = 256.*np.finfo(float).eps
        speed -= eps*scale
        margin = eps*scale*np.maximum(1., np.maximum(abs(a0), abs(a1)).max(axis=-1))
        whole = path.piece_curvature_bounds[:, None]

        def upper(value):
            result = np.broadcast_to(whole, speed.shape).copy()
            good = speed > 0.
            result[good] = np.minimum(result[good], np.maximum(value[good] + margin[good], 0.) / speed[good]**3)
            return result.ravel()

        self.signed = upper(det.max(axis=0)), upper(-det.min(axis=0))
        parameters = (path.knots[:-1, None] + path.chords[:, None]*u[0, :, 0]).ravel()
        self.breaks = path.station(np.r_[parameters, path.knots[-1]])

    def __call__(self, first, last):
        return self.path._offset_chord_bound(first, last, self.signed, breaks=self.breaks)


def valid_road_grid(path, stations, offsets):
    """Check exactly the quad corners used by the road and by Blender's mesh storage."""
    for i in range(0, len(stations)-1, 256):
        center, _, normal = path.frame(stations[i:i+257])
        xy = center[:, None, :] + offsets[None, :, None]*normal[:, None, :]
        for points in (xy, publication_coordinates(xy, 1., physical=True)):
            # Match the winding of the directly generated pavement quads.
            along = np.diff(points, axis=0)
            across = np.diff(points, axis=1)
            sides = (along[:, 1:], -across[1:], -along[:, :-1], across[:-1])
            lengths = [np.linalg.norm(edge, axis=-1) for edge in sides]
            if (np.any(np.maximum.reduce(lengths) > 8.*np.minimum.reduce(lengths))
                    or any(np.any(cross(edge, sides[(j+1) % 4]) <= 1e-10) for j, edge in enumerate(sides))):
                return False
    return True


def graded_road_stations(path, original, settings):
    return graded_road_grid(path, original, settings)[0]


def graded_road_grid(path, original, settings, profile=None):
    from .intersections import half_intervals

    if not isinstance(path, Path):
        # A trimmed Bundle view evaluates the same source and reports local stations.
        from .bundle_ends import PathRange
        if isinstance(path, PathRange):
            return graded_road_stations(path.path, original + path.first, settings) - path.first, None
        return original, None
    across = 2*half_intervals(settings)
    pitch = path.section.width / across
    reach = abs(path.section.offset) + .5*path.section.width
    ds = np.diff(original)
    curvature = path.curvature_bound
    turn = curvature*float(ds.max())
    if turn < math.pi/2:
        # The offset's velocity is (1 + r*k) times the centerline tangent.
        # Project onto the endpoint tangent to bound each chord and corner.
        along_min = (1.-reach*curvature)*float(ds.min())*math.cos(turn)
        longest = max(pitch, (1.+reach*curvature)*float(ds.max()))
        shortest = min(pitch, along_min)
        rounding = 4.*np.finfo(np.float32).eps*max(1., float(abs(path.points[0]).max())+path.length+reach)
        if (shortest > rounding and longest+rounding < 8.*(shortest-rounding)
                and pitch*along_min > 1e-10 + (2.*longest+rounding)*rounding):
            return original, None
    offsets = path.section.offset + .5*path.section.width*np.linspace(-1., 1., across+1)
    if valid_road_grid(path, original, offsets):
        return original, None
    proof = SignedOffsetBounds(path)
    spacing = min(settings.spacing, 8.*pitch/(1.+reach*curvature))
    candidate = path._offset_samples(float(original[0]), float(original[-1]), spacing,
                                     path.tolerance, None, chord_bound=proof)
    if not valid_road_grid(path, candidate, offsets):
        if profile is not None and len(candidate) <= len(original):
            return graded_bend_grid(path, original, candidate, settings, profile)
        return original, None
    # A split on an already certified interval must pass the same tests. Where
    # possible retain the original parity for consumers of the shared curb.
    if len(candidate) > 2 and (len(candidate)-len(original)) % 2:
        for i in np.argsort(-np.diff(candidate), kind='stable'):
            a, b = candidate[i:i+2]
            mid = .5*(a+b)
            if (proof(a, mid) <= path.tolerance and proof(mid, b) <= path.tolerance
                    and valid_road_grid(path, np.array([a, mid, b]), offsets)):
                return np.insert(candidate, i+1, mid), None
    return candidate, None


def graded_bend_grid(path, stations, samples, settings, profile):
    """Redistribute interior transverse samples where offset chords get short."""
    from .four_side_charts import quality
    from .intersections import half_intervals
    from .mesh import Mesh

    count = 2 * half_intervals(settings)
    q = np.linspace(-1., 1., count + 1)
    width = path.section.width
    center_offset = path.section.offset
    half_width = .5 * width
    offsets = center_offset + half_width * q
    pitch = width / count
    center, _, normal = path.frame(samples)
    curb = center[:, None, :] + offsets[[0, -1]][None, :, None] * normal[:, None, :]
    lengths = np.linalg.norm(np.diff(curb, axis=0), axis=-1)
    fade = min(width, 8. * settings.spacing)
    distance_from_end = np.minimum(samples - samples[0], samples[-1] - samples)
    weights = np.zeros((len(samples), 2))
    for col in range(2):
        short = np.flatnonzero(lengths[:, col] < pitch / 7.8)
        if len(short):
            targets = samples[np.unique(np.r_[short, short + 1])]
            right = np.searchsorted(targets, samples)
            distance = np.minimum(abs(samples - targets[np.minimum(right, len(targets)-1)]),
                                  abs(samples - targets[np.maximum(right-1, 0)]))
            weights[:, col] = np.clip(1. - distance / fade, 0., 1.)
    transport = np.where(q < 0., weights[:, :1], weights[:, 1:]) * q * (1. - abs(q))
    ids = np.arange(len(samples) * (count + 1)).reshape(-1, count + 1)
    quads = np.stack((ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1], ids[:-1, :-1]), axis=-1).reshape(-1, 4)
    # Try the gentler transition first. A bend close to a mouth may require
    # the transverse spacing to adapt sooner while keeping the mouth row fixed.
    for ramp, amount in ((1., .6), (1., .8), (1., 1.),
                         (.5, .6), (.5, .8), (.5, 1.)):
        rim_weight = np.clip(distance_from_end / (ramp * fade), 0., 1.)
        transverse = q[None, :] + amount * rim_weight[:, None] * transport
        xy = center[:, None, :] + (center_offset + half_width * transverse)[:, :, None] * normal[:, None, :]
        xyz = np.dstack((xy, profile.datum + profile.value(transverse))).reshape(-1, 3)
        mesh = Mesh(xyz, quads)
        stored = mesh.with_positions(publication_coordinates(xyz, 1., physical=True))
        limit = max(.10, 4. * profile.rise / (width * (1. + abs(profile.half))))
        for candidate in (mesh, stored):
            shape = quality(candidate)
            if (shape['minimum_corner'] <= 1e-10 or shape['maximum_edge_ratio'] > 8.
                    or shape['minimum_corner_sine'] < .03 or candidate.quad_slopes().max() > limit + 1e-8):
                break
        else:
            return samples, transverse
    return stations, None
