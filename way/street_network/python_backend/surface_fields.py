"""Bounded, batched boundary-jet fields for compound surface construction."""
import math
import numpy as np
from .updates import drain_steps


def _compile_rule(rule, fit_tolerance):
    """The existing residual-qualified polynomial branch, unchanged."""
    polynomial = getattr(rule, 'polynomial', None)
    supplied = polynomial() if polynomial is not None else None
    for degree in (5, 10, 20):
        test = np.linspace(0., 1., 2 * degree + 7)
        h, g = rule.sample(test)
        actual = np.column_stack((h, g))
        if supplied is not None:
            c = np.asarray(supplied, dtype=float)
            if (c.ndim == 2 and c.shape[1] == 3 and 1 <= len(c) <= degree + 1
                    and np.isfinite(c).all()):
                error = float(np.max(abs(np.polynomial.polynomial.polyval(test, c).T - actual)))
                if np.isfinite(error) and error <= fit_tolerance:
                    break
            supplied = None
        nodes = .5 * (1. - np.cos(np.linspace(0., np.pi, degree + 1)))
        height, gradient = rule.sample(nodes)
        c = np.polynomial.polynomial.polyfit(nodes, np.column_stack((height, gradient)), degree)
        approximate = np.polynomial.polynomial.polyval(test, c).T
        error = float(np.max(abs(approximate - actual)))
        if np.isfinite(error) and error <= fit_tolerance:
            break
    else:
        raise ValueError('Boundary jet polynomial needs a different approximation branch')
    return c, error, float(np.linalg.norm(g, axis=1).max())


class _RulePiece:
    def __init__(self, rule, first, last):
        self.rule, self.first, self.last = rule, first, last

    def sample(self, t):
        sample_piece = getattr(self.rule, 'sample_piece', None)
        if sample_piece is not None:
            return sample_piece(t, self.first, self.last)
        return self.rule.sample(self.first+np.asarray(t)*(self.last-self.first))


class BoundaryJetField:
    """Blend bounded local Taylor predictions, preserving boundary values/jets.

    The field is defined over its supplied pavement region. Closest-edge
    projection and bounded Taylor branches can introduce internal derivative
    seams: this is not a global C1 certificate. Publication must independently
    check the sampled mesh, incoming joins, elevation and physical slopes.
    """
    def __init__(self, boundaries, *, fit_tolerance=1e-8, scratch_bytes=8 * 1024 * 1024):
        drain_steps(self._initialize_steps(boundaries, fit_tolerance, scratch_bytes))

    @classmethod
    def build_steps(cls, boundaries, *, fit_tolerance=1e-8, scratch_bytes=8 * 1024 * 1024):
        field = cls.__new__(cls)
        yield from field._initialize_steps(boundaries, fit_tolerance, scratch_bytes)
        return field

    def _initialize_steps(self, boundaries, fit_tolerance, scratch_bytes):
        if (not boundaries or not math.isfinite(fit_tolerance) or fit_tolerance <= 0.
                or type(scratch_bytes) is not int or scratch_bytes < 4096):
            raise ValueError('Invalid boundary field settings')
        self.datum, self.ceiling = boundaries[0].datum, boundaries[0].ceiling
        if not all(map(math.isfinite, (self.datum, self.ceiling))) or self.ceiling < self.datum:
            raise ValueError('Boundary field has an invalid elevation envelope')
        if any(abs(b.datum - self.datum) > 1e-8 or abs(b.ceiling - self.ceiling) > 1e-8 for b in boundaries):
            raise ValueError('Boundary field needs one elevation envelope')
        self.origins = np.concatenate([b.xy for b in boundaries])
        self.edges = np.concatenate([np.roll(b.xy, -1, axis=0) - b.xy for b in boundaries])
        self.length2 = np.sum(self.edges ** 2, axis=1)
        if sum(len(b.rules) for b in boundaries) != len(self.edges):
            raise ValueError('Every boundary field edge needs one jet rule')
        if (len(self.edges) > 20000 or not np.all(np.isfinite(self.origins))
                or np.min(self.length2) <= 1e-16):
            raise ValueError('Boundary field has excessive, invalid or collapsed edges')
        self.batch_rows = max(1, min(128, scratch_bytes // (len(self.edges) * 160)))
        rules = tuple(rule for boundary in boundaries for rule in boundary.rules)
        intervals = []
        branches = 0
        for rule in rules:
            declared = getattr(rule, 'polynomial_breaks', None)
            if declared is not None and not callable(declared):
                raise ValueError('Boundary jet breaks require an optional explicit declaration')
            breaks = () if declared is None else declared()
            if (not isinstance(breaks, tuple) or len(breaks) > 19999
                    or any(not np.isfinite(value) or not 0. < value < 1. for value in breaks)
                    or any(first >= last for first, last in zip(breaks, breaks[1:]))):
                raise ValueError('Boundary jet pieces need finite ordered declared interior breaks')
            branches += len(breaks)+1
            if branches > 20000:
                raise ValueError('Boundary jet pieces exceed the existing prediction branch budget')
            intervals.append((0., *breaks, 1.))
        # Store each polynomial once. Consecutive columns for an edge are
        # its declared pieces, in order. The physical edge stays a single
        # projection and contributes a single weight even at a break.
        coefficients, maximum_error, maximum_slope = [], 0., 0.
        from .boundary_jet_batch import compile_steps
        offsets = [0]
        for bounds in intervals:
            offsets.append(offsets[-1] + len(bounds) - 1)
        for result in compile_steps(rules, intervals, fit_tolerance, scratch_bytes):
            if result is None:
                yield
                continue
            c, error, slope = result
            maximum_error = max(maximum_error, error)
            maximum_slope = max(maximum_slope, slope)
            coefficients.append(c)
        self.coefficients = np.zeros((max(map(len, coefficients)), branches, 3))
        for column, c in enumerate(coefficients):
            self.coefficients[:len(c), column] = c
        self.coefficients.flags.writeable = False
        self._offsets = np.asarray(offsets, dtype=np.intp)
        self._knots = np.empty((2, branches))
        pieces = []
        for edge, bounds in enumerate(intervals):
            first, last = offsets[edge:edge+2]
            self._knots[0, first:last] = bounds[:-1]
            self._knots[1, first:last] = bounds[1:]
            if last > first + 1:
                knots = np.asarray(bounds)
                knots.flags.writeable = False
                pieces.append((edge, knots, self.coefficients[:, first:last]))
        # Most projections land at one of the two ends. Precompute only
        # those jets, preserving Horner order and the incident branch.
        self._start = self.coefficients[0, self._offsets[:-1]]
        self._end = np.zeros_like(self._start)
        for c in self.coefficients[::-1]:
            self._end += c[self._offsets[1:] - 1]
        self.maximum_boundary_slope = maximum_slope
        self._pieces = tuple(pieces)
        self._at_most_two_branches = (max(b-a for a, b in zip(offsets, offsets[1:])) <= 2)
        self.metadata = dict(maximum_sampled_fit_error=maximum_error,
                             maximum_boundary_slope=maximum_slope, batch_rows=self.batch_rows)
        if pieces:
            self.metadata['declared_polynomial_pieces'] = dict(
                physical_edges=len(self.edges), prediction_branches=branches,
                split_edges=len(pieces), maximum_prediction_branches=20000,
                physical_projection_and_weights_unchanged=True)
        # Each component is read independently for every query row.
        if len(self.edges) <= 1024:
            self.origins=np.asfortranarray(self.origins)
            self.edges=np.asfortranarray(self.edges)
            self._start=np.asfortranarray(self._start)
            self._end=np.asfortranarray(self._end)
        for values in (self.origins, self.edges, self.length2, self._offsets,
                       self._knots, self._start, self._end):
            values.flags.writeable = False

    def _projected_jets(self, t):
        return np.stack(self._projected_components(t), axis=-1)

    def _projected_components(self, t):
        """Evaluate interior projections in bounded batches across edges."""
        # For small dense problems, a single pass avoids gather overhead.
        if not self._pieces and (t.shape[1] < 32 or len(self.coefficients) <= 2):
            jet = np.zeros(t.shape + (3,))
            for c in self.coefficients[::-1]:
                jet *= t[..., None]
                jet += c
            return jet[..., 0], jet[..., 1], jet[..., 2]

        # Most projections land at an endpoint. Keep each scalar plane
        # contiguous so height and slope arithmetic reads it in order.
        at_end = t >= 1.
        h, gx, gy = (np.where(at_end, b, a) for a, b in zip(self._start.T, self._end.T))
        # A ravelled write must update the original result, even for strided input.
        flat=t.flags.c_contiguous and h.flags.c_contiguous and gx.flags.c_contiguous and gy.flags.c_contiguous
        if flat:
            rows=np.flatnonzero((t > 0.) & (t < 1.))
            hp, xp, yp, tp = h.ravel(),gx.ravel(),gy.ravel(),t.ravel()
        else:
            rows, edges = np.nonzero((t > 0.) & (t < 1.))
        # Cap index and Horner work arrays even for a long parallel bank
        # with many interior projections. Keep the existing query batch.
        chunk = min(2048, max(1, t.size // 4))
        for at in range(0, len(rows), chunk):
            row = rows[at:at+chunk]
            if flat:
                edge=row%t.shape[1]
                local=tp[row]
            else:
                edge=edges[at:at+chunk]
                local=t[row,edge]
            branch = edge
            if self._pieces:
                if self._at_most_two_branches:
                    first = self._offsets[edge]
                    last = self._offsets[edge + 1] - 1
                    branch = np.where(self._knots[0, last] <= local, last, first)
                else:
                    # Batched searchsorted(..., side='right') on the original
                    # knots. Adding an edge ID to each knot would lose precision
                    # for very short intervals. Equality belongs to the right.
                    branch = self._offsets[edge]
                    stop = self._offsets[edge + 1]
                    while np.any(stop - branch > 1):
                        mid = (branch + stop) // 2
                        upper = self._knots[0, mid] <= local
                        branch = np.where(upper, mid, branch)
                        stop = np.where(upper, stop, mid)
                lower = self._knots[0, branch]
                local = (local - lower) / (self._knots[1, branch] - lower)
            value = np.zeros((3, len(row)))
            for c in self.coefficients[::-1]:
                value *= local
                value += c.take(branch, axis=0).T
            if flat:
                hp[row],xp[row],yp[row]=value
            else:
                h[row, edge], gx[row, edge], gy[row, edge] = value
        return h, gx, gy

    def __call__(self, xy):
        return drain_steps(self.evaluate_steps(xy))

    def evaluate_steps(self, xy):
        xy = np.asarray(xy, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.all(np.isfinite(xy)):
            raise ValueError('Boundary field queries need finite XY rows')
        result = np.empty(len(xy))
        batch = min(self.batch_rows, max(1, 24000 // len(self.edges)))
        lengths = np.sqrt(self.length2)
        ex, ey = self.edges.T
        ox, oy = self.origins.T
        for start in range(0, len(xy), batch):
            if start:
                yield
            query = xy[start:start + batch]
            # Keep each two-component dot product in its original order.
            x = query[:, 0, None] - ox
            y = query[:, 1, None] - oy
            t = x*ex
            t += y*ey
            t /= self.length2
            np.clip(t, 0., 1., out=t)
            x -= t * ex
            y -= t * ey
            distance2 = x*x
            distance2 += y*y
            height, gx, gy = self._projected_components(t)
            np.clip(height, self.datum, self.ceiling, out=height)
            gx *= x
            gy *= y
            gx += gy
            offset_z = gx
            room = np.where(offset_z >= 0., self.ceiling - height, height if self.datum==0. else height-self.datum)
            valid = room > 1e-14
            ratio = np.divide(offset_z, room, out=np.zeros_like(offset_z), where=valid)
            np.tanh(ratio, out=ratio, where=valid)
            room *= ratio
            height += room
            # Scale inverse-fourth-distance weights before division to avoid
            # overflow at boundary points; at least one weight stays nonzero.
            scale = np.maximum(distance2.min(axis=1), 1e-20)
            weights = np.maximum(distance2, 1e-20, out=distance2)
            np.divide(scale[:, None], weights, out=weights)
            weights **= 2
            weights *= lengths
            height *= weights
            result[start:start + len(query)] = np.sum(height, axis=1) / weights.sum(axis=1)
        return np.clip(result, self.datum, self.ceiling)
