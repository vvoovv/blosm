"""Exact batched projection and chart-local reuse on Python junctions."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets.compound_surfaces import _ChartSample
from tested_python_streets.surface_fields import BoundaryJetField
from tested_python_streets.surface_query import QuadHeightField
from tested_python_streets.updates import drain_steps
from test_python_street_height_projection import peak_grid


class SurfaceBatchTests(unittest.TestCase):
    def setUp(self):
        mesh, _ = peak_grid()
        mesh.xyz[4, :2] += (.14, -.19)
        self.mesh = mesh
        self.field = QuadHeightField(mesh, datum=0., ceiling=.08)

    def test_vertices_edges_and_interiors_match_ordered_bits(self):
        xy = self.mesh.xyz[:, :2]
        faces = xy[self.mesh.quads]
        mid = ((faces + np.roll(faces, 1, axis=1)) / 2.).reshape(-1, 2)
        points = np.vstack((xy, mid, np.random.default_rng(42).uniform(0., 2., (71, 2))))
        with patch.object(self.field, '_batch', return_value=None):
            reference = self.field(points)
        with patch.object(self.field, '_ordered_steps', side_effect=AssertionError):
            steps = self.field.evaluate_steps(points)
            for _ in range((len(points) - 1) // 32):
                next(steps)
            self.assertEqual(drain_steps(steps).tobytes(), reference.tobytes())

    def test_mixed_default_and_outside_errors(self):
        points = np.tile([[1., 1.], [1e200, -1e200]], (19, 1))
        with np.errstate(all='raise'):
            values = self.field.evaluate(points, default=-3.)
        self.assertTrue(np.all(values[1::2] == -3.))
        with self.assertRaisesRegex(ValueError, 'outside pavement'):
            self.field(points)

    def test_candidate_budget_and_overfull_rows(self):
        f = self.field
        rows = np.zeros((8, 2))
        lower, upper = f.minimum.min(axis=0), f.maximum.max(axis=0)
        args = (rows, np.empty(8), lower, upper, None)
        used = f._batch(*args, 4096)
        self.assertGreater(used, 0)
        self.assertIsNone(f._batch(*args, used - 1))
        self.assertEqual(f._batch(*args, used), used)
        with self.assertRaisesRegex(ValueError, 'work budget'):
            drain_steps(f._ordered_steps(*args, 5_000_001 - used))
        f.cells[(0, 0)] = np.zeros(513, dtype=np.int32)
        self.assertIsNone(f._batch(*args, 4096))
        np.testing.assert_array_equal(f(rows), np.zeros(8))

    def test_masked_sample_requires_every_omitted_vertex_to_stay_fixed(self):
        field = object.__new__(BoundaryJetField)
        xyz = np.arange(360., dtype=float).reshape(-1, 3)
        fixed = np.arange(len(xyz)) % 3 == 0
        refs = dict.fromkeys(np.flatnonzero(fixed))
        def evaluate(xy):
            yield
            return xy[:, 1].copy()
        with patch.object(field, 'evaluate_steps', side_effect=evaluate) as calls:
            sample = drain_steps(_ChartSample.sample_steps(field, xyz, refs))
            np.testing.assert_array_equal(calls.call_args.args[0], xyz[~fixed, :2])
        xyz[:, 2] = -1.
        np.testing.assert_array_equal(sample.heights[~fixed], xyz[~fixed, 1])
        self.assertFalse(sample.matches(field, xyz[:, :2]))
        self.assertTrue(sample.matches(field, xyz[:, :2], fixed))
        fixed[1] = True
        self.assertTrue(sample.matches(field, xyz[:, :2], fixed))
        fixed[3] = False
        self.assertFalse(sample.matches(field, xyz[:, :2], fixed))
        all_fixed = dict.fromkeys(range(len(xyz)))
        with patch.object(field, 'evaluate_steps', side_effect=evaluate):
            sample = drain_steps(_ChartSample.sample_steps(field, xyz, all_fixed))
        self.assertTrue(sample.matches(field, xyz[:, :2], np.ones(len(xyz), bool)))

    def test_masked_sample_counts_mask_toward_limit(self):
        field = object.__new__(BoundaryJetField)
        xy, z = np.zeros((85000, 2)), np.zeros(85000)
        self.assertIsNotNone(_ChartSample.capture(field, xy, z))
        self.assertIsNone(_ChartSample.capture(field, xy, z, np.zeros(len(z), bool)))

    def test_sample_is_owned_and_requires_identical_field_and_xy_bits(self):
        field = object.__new__(BoundaryJetField)
        xy, z = self.mesh.xyz[:, :2], self.mesh.xyz[:, 2]
        sample = _ChartSample.capture(field, xy, z)
        self.assertTrue(sample.matches(field, xy.copy()))
        self.assertFalse(sample.matches(object.__new__(BoundaryJetField), xy))
        self.assertFalse(sample.matches(field, xy[::-1]))
        self.assertFalse(sample.matches(field, xy.astype(np.float32)))
        z[:] = 1.
        self.assertEqual(sample.heights.max(), .08)
        xy[0, 0] = -0.
        self.assertFalse(sample.matches(field, xy))
        xy[0, 0] = .01
        self.assertFalse(sample.matches(field, xy))
        self.assertIsNone(_ChartSample.capture(self.field, xy, z))
        self.assertIsNone(_ChartSample.capture(field, np.zeros((100000, 2)), np.zeros(100000)))


if __name__ == '__main__':
    unittest.main()
