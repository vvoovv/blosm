"""One mildly stretched quad can violate the hard limit at low total loss."""
import unittest
import numpy as np
import _python_street_package
from tested_python_streets.fixed_rim_quad_repair import _shape, fit_patch_steps
from tested_python_streets.updates import drain_steps


class PatchConvergenceTests(unittest.TestCase):
    def fit(self, width):
        xy = np.array([[0., 0.], [width, 0.], [4., 3.], [0., 1.]])
        faces = np.array([[0, 1, 2, 3]])
        fixed = np.array([0, 1, 2])
        loss, _ = _shape(xy, faces)
        self.assertGreater(loss, 0.)
        self.assertLess(loss, .002)
        result, steps = drain_steps(fit_patch_steps(xy.copy(), faces, fixed))
        np.testing.assert_array_equal(result[fixed], xy[fixed])
        lengths = np.linalg.norm(np.roll(result, -1, axis=0) - result, axis=1)
        self.assertLessEqual(lengths.max(), 8. * lengths.min())
        return steps

    def test_isolated_violation_requires_descent(self):
        self.assertGreater(self.fit(8.01), 0)

    def test_qualified_patch_can_stop_immediately(self):
        for width in (7.95, 8.):
            self.assertEqual(self.fit(width), 0)
