"""Height-only island warp correction on skewed, draining pavement."""
from types import SimpleNamespace
import unittest

import numpy as np
import _python_street_package
from tested_python_streets.island_warp import _rows, refine_steps
from tested_python_streets.mesh import Mesh
from tested_python_streets.slope_projection import corner_matrices
from tested_python_streets.updates import drain_steps


class IslandWarp(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((9, 9)).reshape(2, -1)
        self.fixed = (x == 0) | (x == 8) | (y == 0) | (y == 8)
        f = np.flatnonzero((x < 8) & (y < 8))[:, None]+[0, 1, 10, 9]
        xyz = np.column_stack((.3*x+.01*x*y, .3*y, 8.+.009*x+.006*y))
        self.mesh = Mesh(xyz, f).with_uv_layer('UVMap', xyz[f, :2])
        self.guides = SimpleNamespace(core_nodes=np.array([41]), height_slabs=None)
        self.field = SimpleNamespace(datum=8., ceiling=8.15)

    def refine(self, exaggeration=1., budget=100):
        return drain_steps(refine_steps(self.mesh, self.field, self.fixed, self.guides,
            limit=.15, exaggeration=exaggeration, max_cells=budget))

    def test_planar_and_over_budget_are_noops(self):
        self.assertIs(self.refine()[0], self.mesh)
        self.mesh.xyz[40, 2] += .018
        self.assertIs(self.refine(budget=50)[0], self.mesh)

    def test_warp_equals_opposite_gradient_difference(self):
        self.mesh.xyz[40, 2] += .018
        rows, _ = _rows(self.mesh.xyz[:, :2], self.mesh.quads)
        z = self.mesh.xyz[self.mesh.quads, 2]-8.
        gradients = np.einsum('fijk,fk->fij', corner_matrices(self.mesh), z)
        expected = np.linalg.norm(gradients-np.roll(gradients, 2, axis=1), axis=2).max(1)
        np.testing.assert_allclose(abs((rows*z).sum(1)), expected, atol=1e-12)

    def test_preserves_profiles_uv_and_every_drainage_direction(self):
        self.mesh.xyz[40, 2] += .018
        f = self.mesh.quads
        pin = self.fixed.copy()
        pin[f[self.fixed[f].sum(1) >= 2]] = True
        pin[self.guides.core_nodes] = True
        original = self.mesh.xyz.copy()
        for scale in (0., 1., 10.):
            result, report = self.refine(scale)
            self.assertIsNotNone(report)
            self.assertLessEqual(report['maximum_displacement'], .005)
            self.assertEqual(report['maximum_fill'], 0.)
            self.assertLess(result.xyz[40, 2], original[40, 2])
            np.testing.assert_array_equal(result.xyz[pin], original[pin])
            np.testing.assert_array_equal(result.xyz[:, :2], original[:, :2])
            np.testing.assert_array_equal(result.quads, f)
            self.assertIs(result.uv_layers['UVMap'], self.mesh.uv_layers['UVMap'])
            def directions(xyz):
                z = xyz[f, 2]
                return np.sign(z-np.roll(z, 1, axis=1))
            np.testing.assert_array_equal(directions(result.xyz), directions(original))
        np.testing.assert_array_equal(self.mesh.xyz, original)

    def test_rejects_lost_body_constraint(self):
        self.mesh.xyz[40, 2] += .018
        self.guides.height_slabs = SimpleNamespace(violation=lambda z: 1.)
        self.assertIs(self.refine()[0], self.mesh)
