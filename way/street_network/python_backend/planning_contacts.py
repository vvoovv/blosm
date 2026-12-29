"""Bounded numerical contact reuse within one immutable ownership pass."""
from collections import OrderedDict
import math
import struct
import sys
import weakref

import numpy as np

from .corner_radii import CornerContactError
from .model import Section
from .paths import Path
from .profiles import Crown
from .routes import Piece, Route


def _numbers(*values):
    # Scalar type can affect NumPy promotion. Keep both it and the exact bits,
    # including signed zero. Decline extended precision and arbitrary objects.
    if any(type(x) not in (int, float, np.float64) or
           (type(x) is int and abs(x) > 2**53) or not math.isfinite(x) for x in values):
        return None
    return tuple(map(type, values)), struct.pack(f'={len(values)}d', *values)


def _signature(a):
    from .intersections import Approach
    if (type(a) is not Approach or type(a.path) is not Route or type(a.profile) is not Crown
            or type(a.source) is not Section or a.source is not a.path.section
            or not 1 <= len(a.path.pieces) <= 32 or a.path.outward is not True
            or any(name in vars(a) for name in ('frame', 'jet', 'point'))
            or 'frame' in vars(a.path)):
        return None
    route = a.path
    refs = []
    for piece in route.pieces:
        if (type(piece) is not Piece or type(piece.path) is not Path
                or type(piece.forward) is not bool or 'frame' in vars(piece.path)):
            return None
        # Prepared paths stay immutable for the plan. Weak keys cannot keep
        # temporary extensions alive or alias a later path at a recycled id.
        refs.append((weakref.ref(piece.path), piece.forward))
    if (a.source is not route.pieces[0].section or
            any(type(v) is not np.ndarray or v.dtype != np.float64 or v.shape != (n,)
                for v, n in ((route.stations, len(refs)+1), (a.origin, 2), (a.direction, 2)))):
        return None
    dimensions = _numbers(a.end, a.width, a.offset, a.length, route.length,
                          a.profile.half, a.profile.rise, a.profile.datum,
                          a.source.id, a.source.interpolation, *a.source.points[-a.end][:2])
    if dimensions is None:
        return None
    return (tuple(refs), dimensions, route.stations.tobytes(), a.origin.tobytes(), a.direction.tobytes())


class ContactMemo:
    """Store only raw contact values. Every caller still applies its own policy."""
    max_entries = 2048
    max_bytes = 2 * 1024**2

    def __init__(self):
        self.entries = OrderedDict()
        self.size = 0

    def _store(self, key, value):
        # Account for variable-length buffers. Other tuple and dictionary
        # overhead is bounded by the entry and route-length limits.
        size = sum(len(a[1][1]) + len(a[2]) + len(a[3]) + len(a[4]) for a in key[:2])
        size += len(key[2][1]) + (4 * len(value) if isinstance(value, str) else 64)
        if size > self.max_bytes or key in self.entries:
            return
        while len(self.entries) >= self.max_entries or self.size + size > self.max_bytes:
            _, (_, released) = self.entries.popitem(last=False)
            self.size -= released
        self.entries[key] = value, size
        self.size += size

    def solve(self, work, first, second, radius, angle, side, cap):
        from .intersections import Corner
        a, b = _signature(first), _signature(second)
        params = _numbers(radius, angle) if side is None else _numbers(radius, angle, side)
        if a is None or b is None or params is None or type(cap) is not bool:
            return (yield from work)
        key = a, b, params, cap
        if key in self.entries:
            value, _ = self.entries[key]
            self.entries.move_to_end(key)
            yield
            if isinstance(value, str):
                raise CornerContactError(value)
            stations, center, start, sweep, gap, continuation, median = value
            return Corner(first, second, stations, None if center is None else center.copy(),
                          radius, start, sweep, gap, continuation=continuation, median_cap=median)
        # A retry inside an outer error handler inherits its exception.
        # Only the caller's context can be reproduced on a fresh replay.
        ambient = sys.exc_info()[1]
        try:
            result = yield from work
        except CornerContactError as error:
            if (type(error) is CornerContactError and error.__cause__ is None and
                    not error.__suppress_context__ and
                    (error.__context__ is None or error.__context__ is ambient) and
                    len(error.args) == 1 and type(error.args[0]) is str):
                self._store(key, error.args[0])
            raise
        finally:
            del ambient
        if (type(result) is Corner and result.first is first and result.second is second
                and result.fit_policy == 'ORDINARY' and result.requested_radius is None
                and result.radius_mode == 'STRICT' and not result.radius_attempts):
            center = None if result.center is None else result.center.copy()
            self._store(key, (result.stations, center, result.start_angle, result.sweep,
                              result.gap, result.continuation, result.median_cap))
        return result
