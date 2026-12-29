"""Compare both accelerated frame paths against full per-node knot lookup."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets.model import Section
from tested_python_streets.paths import Path


def source(points, interpolation=3):
    return Section(1, 1, tuple((x, y, 0.) for x, y in points), width=5., interpolation=interpolation)


class FrameEvaluationTests(unittest.TestCase):
    def compare(self, path, station):
        for result, reference in zip(path.frame(station), path._general_frame(station)):
            self.assertEqual(result.shape, reference.shape)
            self.assertEqual(result.dtype, reference.dtype)
            self.assertEqual(result.tobytes(), reference.tobytes())

    def test_metric_joins_and_reversed_samples(self):
        for points in (((0., 0.), (10000., 0.)),
                       ((0., 0.), (20., 3.), (40., 0.)),
                       ((0., 0.), (0., -80.), (120., -80.), (120., 0.))):
            path = Path(source(points))
            knots = path.station(path.knots)
            sample = np.concatenate((knots, np.nextafter(knots, -np.inf),
                                     np.nextafter(knots, np.inf), [0., path.length]))
            for s in sample:
                self.compare(path, s)
            self.compare(path, sample[::-1])
            self.compare(path, np.repeat(path.stations, 2))
            for size in (1, 6, 8, 9, 17, 256):
                self.compare(path, np.linspace(path.length, 0., size))

    def test_regular_smooth_requests_skip_general_search(self):
        path = Path(source(((0., 0.), (20., 3.), (40., 0.))))
        with patch.object(path, '_general_frame', side_effect=AssertionError):
            for size in (1, 6, 9, 17):
                path.frame(np.linspace(1., 12., size))
            path.frame(3.2)

    def test_dispatch_and_bounds(self):
        class Derived(Path):
            pass

        for cls, mode in ((Path, 0), (Derived, 3), (Path, 3)):
            path = cls(source(((0., 0.), (20., 3.), (40., 0.)), mode))
            for s in (np.array([]), np.ones((3, 5)), np.float32(2.), 3, -1e-9,
                      np.zeros(9, dtype=np.float32), path.length + 1e-9, 5.):
                self.compare(path, s)
            for s in (-.01, np.full(9, path.length + .01), np.inf):
                with self.assertRaisesRegex(ValueError, 'outside the source path'):
                    path.frame(s)
