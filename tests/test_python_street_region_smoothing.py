"""Height fairing and immutable planar query reuse on compact region islands."""
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import region_smoothing as smooth
from tested_python_streets.mesh import Mesh
from tested_python_streets.surface_query import QuadHeightField
from tested_python_streets.updates import drain_steps


class RegionSmoothing(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((9, 9)).reshape(2, -1)
        self.fixed = (x == 0) | (x == 8) | (y == 0) | (y == 8)
        self.mouth = x == 0
        faces = np.flatnonzero((x < 8) & (y < 8))[:, None]+[0, 1, 10, 9]
        xyz = np.column_stack((.3*x+.01*x*y, .3*y, 8.+.009*x+.006*y))
        self.mesh = Mesh(xyz, faces).with_uv_layer('UVMap', xyz[faces, :2])
        self.field = QuadHeightField(self.mesh, datum=8., ceiling=8.15, metadata={'test': True})

    def refine(self, budget=100, limit=.15):
        with patch.object(smooth, '_mouth_mask', return_value=self.mouth):
            return drain_steps(smooth.refine_steps(self.mesh, self.field, self.fixed, None, None,
                limit=limit, exaggeration=10., max_cells=budget))

    def test_linear_gradient_has_no_jumps(self):
        ids, rows = smooth._joint_rows(self.mesh.xyz[:, :2], self.mesh.quads)
        self.assertEqual(len(ids), 4*2*7*8)
        height = self.mesh.xyz[:, :2] @ np.array([-.05, .07])
        np.testing.assert_allclose((rows*height[ids]).sum(1), 0., atol=1e-12)

    def test_rejection_preserves_both_inputs(self):
        self.assertIsNone(self.refine()[2])
        self.mesh.xyz[40, 2] += .018
        for mesh, query, report in (self.refine(budget=50), self.refine(limit=.001)):
            self.assertIs(mesh, self.mesh)
            self.assertIs(query, self.field)
            self.assertIsNone(report)

    def test_keeps_mouth_boundary_and_uv(self):
        self.mesh.xyz[40, 2] += .018
        original = self.mesh.xyz.copy()
        mesh, query, report = self.refine()
        self.assertIsNotNone(report)
        self.assertLess(report['twist']['after'], report['twist']['before'])
        self.assertLessEqual(report['maximum_displacement'], .005)
        fixed = self.fixed.copy()
        f = mesh.quads
        fixed[f[self.mouth[f].any(1)]] = True
        np.testing.assert_array_equal(mesh.xyz[fixed], original[fixed])
        np.testing.assert_array_equal(self.mesh.xyz, original)
        np.testing.assert_array_equal(mesh.xyz[:, :2], original[:, :2])
        self.assertIs(mesh.uv_layers['UVMap'], self.mesh.uv_layers['UVMap'])
        self.assertIs(query.cells, self.field.cells)
        self.assertTrue(query.metadata['test'])
        self.assertFalse(query.heights.flags.writeable)
        np.testing.assert_allclose(query(mesh.xyz[:, :2]), mesh.xyz[:, 2], atol=1e-12)
        self.assertNotEqual(query.heights[40], self.field.heights[40])

    def test_lookup_rejects_mismatched_xy_faces_and_heights(self):
        for axis, value in ((0, .1), (2, 9.), (2, np.nan)):
            moved = self.mesh.xyz.copy()
            moved[40, axis] = value
            with self.assertRaises(ValueError):
                self.field.with_heights(self.mesh.with_positions(moved))
        with self.assertRaises(ValueError):
            self.field.with_heights(Mesh(self.mesh.xyz, self.mesh.quads[::-1]))

    def test_preserve_tied_outlet_and_steepest_descent(self):
        z = np.array([.04, .04, .08, .05])
        fixed = np.array([False, True, False, False])
        caps = smooth._bounds(z, .10, np.array([[0, 1, 2, 3]]), fixed, ~fixed)
        np.testing.assert_array_equal(caps[:, :2], 0.)
        self.assertGreater(z[3]-caps[0, 3], z[0]+caps[1, 0])

    def test_no_transfer_to_a_new_severe_row(self):
        with self.assertRaises(ValueError):
            smooth._quality(np.array([.10, .02]), np.array([.04, .07]))
