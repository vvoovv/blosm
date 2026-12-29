"""Bounded degree-five prediction fits on declared physical boundary pieces."""
from collections import defaultdict
import numpy as np

from . import conditions as cond, intersections as intr
from . import native_curb_rules as sc, source_offset_rules as so
from .model import Key
from .profiles import Crown
from .paths import right
from .surface_fields import _RulePiece, _compile_rule

tests = np.linspace(0., 1., 17)
nodes = .5*(1.-np.cos(np.linspace(0., np.pi, 6)))
ts = np.r_[tests, nodes]
poly = np.polynomial.polynomial


def _lead_stations(entries, ts):
    """Interpolate matching native maps together within this prediction window."""
    groups = defaultdict(list)
    for j, r, lo, hi in entries:
        curve = r.curve
        groups[id(curve.cumulative), id(curve.parameters), curve.length].append((j, r, lo, hi))
    result = {}
    start, end = ts == 0., ts == 1.
    for rows in groups.values():
        if len(rows) == 1:
            j, r, lo, hi = rows[0]
            stations = [r._stations(lo + ts*(hi-lo))]
        else:
            low, span, first, step = np.asarray([
                (lo, hi-lo, r.first, r.last-r.first) for _, r, lo, hi in rows]).T[:, :, None]
            curve = rows[0][1].curve
            metric = (first + (low + ts*span)*step)*curve.length
            stations = np.interp(metric, curve.cumulative, curve.parameters)
        for (j, r, lo, hi), station in zip(rows, stations):
            station[start] = r._station_anchors[lo]
            station[end] = r._station_anchors[hi]
            result[j] = station
    return result


def _affine_normal(path):
    if (type(path) is not so.Path or path.exact or not 1 <= len(path.chords) <= 128
            or any(attr in vars(path) for attr in ('frame', '_frame', 'jet', 'parameter'))):
        return None
    # Positive affine pieces with identical physical velocities.
    coeff = path.coefficients
    if (np.any(coeff[:, 2:]) or np.any(path.chords <= 0.) or not np.isfinite(path.chords).all()
        or not np.isfinite(coeff).all() or not np.isfinite(path.length)): return None
    velocity = coeff[:, 1]/path.chords[:, None]
    if not np.all(velocity == velocity[0]): return None
    x, y = velocity[0]
    length = np.sqrt(x*x+y*y)
    if not np.isfinite(length) or length <= 1e-10: return None
    return np.array([y/length, -x/length])

def _samples(pieces, ts):
    """Sample values and physical jets, leaving unsupported rows for scalar replay."""
    collected = np.empty((len(pieces), len(ts), 3))
    ok = np.zeros(len(pieces), bool)
    byprofile = defaultdict(list)
    bypath = defaultdict(list)
    leads, banks, straight = [], {}, {}
    source, curbs = [], []
    for j, piece in enumerate(pieces):
        if type(piece) is _RulePiece:
            r, lo, hi = piece.rule, piece.first, piece.last
        else:
            r, lo, hi = piece, 0., 1.
        if type(r) is so.SourceCurvePieces:
            if len(r.records)>64:
                continue
            matches = [m for m in r.records if m[:2]==(lo, hi)]
            if len(matches)!=1:
                continue
            _, _, r, lo, hi = matches[0]
        if type(r) is cond.ProfileEdge and type(r.approach) is intr.Approach and type(r.approach.profile) is Crown and (lo, hi)==(0., 1.):
            byprofile[id(r.approach), r.station].append((j, r))
        elif type(r) is sc._SourceRule:
            source.append((j, r, lo, hi))
        elif type(r) is cond.CurbEdge and type(piece) is cond.CurbEdge:
            curbs.append((j, r))
        elif type(r) is so.SourceOffsetRule and r.native and type(r.curve.approach) is intr.Approach:
            interval = (r._station_anchors[lo], r._station_anchors[hi])
            if min(interval)<0.:
                continue
            ap = r.curve.approach
            path = ap.path
            shift = 0.
            if type(path) is so.Route:
                x = 0
                if len(path.pieces) > 1:
                    mid = .5 * sum(interval)
                    x = max(0, min(int(np.searchsorted(path.stations, mid, side='right')-1), len(path.pieces)-1))
                pp = path.pieces[x]
                shift = path.stations[x]
                path = pp.path
                forward = pp.forward
            else:
                forward = ap.end==0
            if type(path) is not so.Path or path.exact:
                continue
            profile = r.context[Key('profile', path.section.id)]
            if type(profile) is not Crown or type(ap.profile) is not Crown:
                continue
            side = r.q*(1. if forward else -1.)
            key = id(profile), side, id(ap), r.q
            if key not in banks:
                banks[key] = profile.derivative(side), ap.profile.datum + float(ap.profile.value(r.q))
            if id(path) not in straight:
                straight[id(path)] = _affine_normal(path)
            normal = straight[id(path)]
            if normal is not None and shift <= min(interval) <= max(interval) <= shift+path.length:
                derivative, z = banks[key]
                collected[j, :, 0] = z
                collected[j, :, 1:] = derivative*normal/(.5*path.section.width)
                ok[j] = True
                continue
            leads.append((j, r, lo, hi))
            bypath[id(path)].append((j, path, (shift, forward), *banks[key]))
        elif type(r) is sc._NativeCoordinateRule:
            mid = (r.first+.5*(lo+hi)*(r.last-r.first))*r.curve.length
            idx = min(int(np.searchsorted(r.ends, mid, side='right')), len(r.records)-1)
            p0, p1, path, profile, s0, s1, side = r.records[idx]
            if type(path) is not so.Path or path.exact or type(profile) is not Crown:
                continue
            metric = (r.first+(lo+ts*(hi-lo))*(r.last-r.first))*r.curve.length
            eps = 8.*np.spacing(max(1., r.curve.length))
            if metric.min()<p0-eps or metric.max()>p1+eps:
                continue
            station = s0+np.clip((metric-p0)/(p1-p0), 0., 1.)*(s1-s0)
            bypath[id(path)].append((j, path, station, profile.derivative(side), profile.datum+profile.value(side)))
    for entries in byprofile.values():
        idx, rules = zip(*entries)
        idx = list(idx)
        ap = rules[0].approach
        vals = np.array([(r.first_u, r.last_u-r.first_u) for r in rules])
        q = 2.*(vals[:, 0, None]+ts*vals[:, 1, None])-1.
        collected[idx, :, 0] = ap.profile.datum+ap.profile.value(q)
        collected[idx, :, 1:] = ap.physical_gradient(rules[0].station, q)
        ok[idx] = True
    # Only smooth native paths share this normal formula. Exact miters
    # require the incident segment's own Jacobian.
    stations = _lead_stations(leads, ts) if leads else {}
    for entries in bypath.values():
        idx, paths, ats, ders, zs = zip(*entries)
        path = paths[0]
        idx = list(idx)
        if stations:
            ats = list(ats)
            for i, j in enumerate(idx):
                if j in stations:
                    shift, forward = ats[i]
                    local = stations[j] - shift
                    ats[i] = local if forward else path.length - local
        normal = path.frame(np.array(ats).ravel())[2].reshape(len(idx), -1, 2)
        collected[idx, :, 0] = np.array(zs)[:, None]
        collected[idx, :, 1:] = np.array(ders)[:, None, None]*normal/(.5*path.section.width)
        ok[idx] = True
    if source:
        idx = [e[0] for e in source]
        # Constant jets still pass the ordinary polynomial fit and error checks.
        if all(r.z0 == r.z1 and r.k0 == r.k1 for _, r, _, _ in source):
            tangents = np.array([r.tangent for _, r, _, _ in source])
            slopes = np.asarray([r.k0 for _, r, _, _ in source])
            collected[idx, :, 0] = np.asarray([r.z0 for _, r, _, _ in source])[:, None]
            jets = 0. * tangents - slopes[:, None] * right(tangents)
            collected[idx, :, 1:] = jets[:, None, :]
            ok[idx] = True
            source = []
    if source:
        low, span, a, b, c, d, z, dz, k, dk, den = np.asarray([
            (lo, hi-lo, r.first, r.last-r.first, *r.phase, r.z0, r.z1-r.z0,
             r.k0, r.k1-r.k0, (r.phase[1]-r.phase[0])*r.length)
            for _, r, lo, hi in source]).T[:, :, None]
        tangent = np.array([r.tangent for _, r, _, _ in source])[:, None]
        at = a+(low+ts*span)*b
        v = np.clip((at-c)/(d-c), 0., 1.)
        w = v**3*(10.+v*(-15.+6.*v))
        s = dz*30.*v*v*(1.-v)**2/den
        collected[idx, :, 0] = z+w*dz
        collected[idx, :, 1:] = s[..., None]*tangent-(k+w*dk)[..., None]*right(tangent)
        ok[idx] = True
    supplied = {}
    if curbs:
        idx = [j for j, r in curbs]
        a, b, length, z, dz, k, dk = np.asarray([
            (r.first_station, r.last_station-r.first_station, r.length, r.first_height,
             r.last_height-r.first_height, r.first_slope, r.last_slope-r.first_slope)
            for j, r in curbs]).T[:, :, None]
        tangent = np.array([r.tangent for j, r in curbs])[:, None]
        t = (a+ts*b)/length
        w = cond._blend(t)
        along = dz*30.*t**2*(1.-t)**2/length
        collected[idx, :, 0] = z+w*dz
        collected[idx, :, 1:] = along[..., None]*tangent-(k+w*dk)[..., None]*right(tangent)
        ok[idx] = True
        for j, r in curbs:
            if (r.first_height == r.last_height and r.first_slope == r.last_slope
                    and 0. <= r.first_station < r.last_station <= r.length < np.inf):
                c = np.zeros((6, 3))
                c[0] = collected[j, 0]
                supplied[j] = c
            else:
                supplied[j] = r.polynomial()
    return collected, ok, supplied


def _fit(pieces):
    values, ok, supplied = _samples(pieces, ts)
    indices = np.flatnonzero(ok)
    c = np.empty((len(pieces), 6, 3))
    err = np.full(len(pieces), np.inf)
    slopes = np.zeros(len(pieces))
    if len(indices):
        fit = [j for j in indices if j not in supplied]
        if fit:
            # Keep each piece's height and two gradient columns consecutive.
            rhs = values[fit, 17:].transpose(1, 0, 2).reshape(6, -1)
            cc = poly.polyfit(nodes, rhs, 5)
            c[fit] = cc.reshape(6, -1, 3).transpose(1, 0, 2)
        for j, coeff in supplied.items():
            c[j] = coeff
        approx = poly.polyval(tests, c[indices].transpose(1, 0, 2)).transpose(0, 2, 1)
        err[indices] = abs(approx-values[indices, :17]).max(axis=(1, 2))
        slopes[indices] = np.linalg.norm(values[indices, :17, 1:], axis=-1).max(axis=1)
    return c, err, slopes


def _window_steps(pieces, tolerance):
    try:
        coefficients, errors, slopes = _fit(pieces)
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        # Replay in order. Only the original evaluator decides rejection.
        errors = [np.inf] * len(pieces)
    for index, piece in enumerate(pieces):
        yield
        if errors[index] <= tolerance:
            yield coefficients[index].copy(), float(errors[index]), float(slopes[index])
        else:
            yield _compile_rule(piece, tolerance)


def compile_steps(rules, intervals, tolerance, scratch_bytes):
    """Emit one result per branch. None marks a cooperative checkpoint."""
    limit = min(64, scratch_bytes // 16384)
    window = []
    for rule, bounds in zip(rules, intervals):
        eligible = limit >= 2 and type(rule) in (
            cond.ProfileEdge, cond.CurbEdge, sc._SourceRule, sc._NativeCoordinateRule,
            so.SourceOffsetRule, so.SourceCurvePieces)
        if not eligible and window:
            yield from _window_steps(window, tolerance)
            window.clear()
        for first, last in zip(bounds, bounds[1:]):
            piece = rule if len(bounds) == 2 else _RulePiece(rule, first, last)
            if not eligible:
                yield
                yield _compile_rule(piece, tolerance)
                continue
            window.append(piece)
            if len(window) == limit:
                yield from _window_steps(window, tolerance)
                window.clear()
    if window:
        yield from _window_steps(window, tolerance)
