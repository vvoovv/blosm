"""Contract tests for pruning and reusing junction calculations."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import _python_street_package
from test_python_street_source_offset_auxiliary import fixture
from tested_python_streets import decomposition as dec
from tested_python_streets.corner_search import _nearest_indices
from tested_python_streets.source_curb_conditions import SourceCurbConditions
from tested_python_streets.source_offset_rules import SourceOffsetRule
from tested_python_streets.updates import drain_steps


def subdivide(points, count=8):
    a = np.array(points, float)
    edge = np.roll(a, -1, axis=0) - a
    return (a[:, None] + edge[:, None] * (np.arange(count) / count)[:, None]).reshape(-1, 2)


class JunctionSearchTests(unittest.TestCase):
    def test_stable_seed_order(self):
        for values in (np.ones(100), np.array([3., 1., 2., 2., 1., 2., 1.]),
                       np.arange(60., -1., -1.), np.array([0., np.inf, np.nan, 0.])):
            for count in range(5):
                np.testing.assert_array_equal(_nearest_indices(values, count),
                                              np.argsort(values, kind='stable')[:count])

    def test_visibility_certificate_and_exact_cut_order(self):
        u = subdivide([(0, 0), (12, 0), (12, 8), (9, 8), (9, 2), (3, 2), (3, 8), (0, 8)])
        for theta in (0., .372):
            c, s = np.cos(theta), np.sin(theta)
            p = u @ [[c, -s], [s, c]] + [1400., -830.]
            self.assertTrue(dec._empty_kernel(p))
            for ratio in (0., .01):
                solver = dec.VisibilitySplitter(minimum_clearance_ratio=ratio)
                with patch.object(dec, '_empty_kernel', return_value=False):
                    expected = solver.split(p)
                self.assertEqual(solver.split(p), expected)
                self.assertTrue(expected)

    def test_uncertain_kernel_falls_through(self):
        almost = [(0, 0), (12, 0), (12, 8), (6+1e-10, 8), (6+1e-10, 2),
                  (6, 2), (6, 8), (0, 8)]
        self.assertFalse(dec._empty_kernel(subdivide(almost)))
        rng = np.random.default_rng(42)
        angle = np.linspace(0., 2*np.pi, 96, endpoint=False)
        rays = np.column_stack((np.cos(angle), np.sin(angle)))
        for _ in range(15):
            visible = rays*rng.uniform(.25, 2., (len(rays), 1))
            self.assertFalse(dec._empty_kernel(visible))
            self.assertTrue(np.isfinite(dec.visibility_center(visible)).all())

    def test_lead_maps_and_one_sided_ends(self):
        for reverse in (False, True):
            for mode in (0, 3):
                first = fixture(reverse=reverse, interpolation=mode, shift=(1100., -78.))
                ctx, curve = first.context, first.curve
                resolver = SourceCurbConditions(ctx, SimpleNamespace(footprints=()))
                seam, = first.polynomial_breaks()
                rules = []
                for lo, hi in [(0., 1.), (0., seam), (seam, 1.), (.1, .95), (0., .1)]:
                    a = SourceOffsetRule(ctx, curve, lo, hi)
                    b = SourceOffsetRule(ctx, curve, lo, hi, lead_maps=resolver._lead_maps)
                    self.assertEqual(a.polynomial_breaks(), b.polynomial_breaks())
                    self.assertEqual(a._station_anchors, b._station_anchors)
                    rules.append(b)
                self.assertEqual(len(resolver._lead_maps), 1)
                drain_steps(resolver._prefill_steps(rules))
                self.assertEqual(bool(resolver.native_ends), mode == 3)
                for rule in rules:
                    for end in (0., 1.):
                        z, grad = resolver._endpoint(rule, end)
                        height, expected = rule.sample(end)
                        self.assertEqual(float(z), float(height))
                        np.testing.assert_array_equal(grad, expected)
                curve.parameters[1] = curve.parameters[0]
                with self.assertRaisesRegex(ValueError, 'strictly monotone'):
                    SourceOffsetRule(ctx, curve, 0., 1., lead_maps=resolver._lead_maps)


if __name__ == '__main__':
    unittest.main()
