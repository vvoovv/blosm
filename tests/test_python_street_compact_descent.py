"""Regression checks independent of city captures."""
import unittest
import numpy as np
import _python_street_package
from test_python_street_quad_workspace import distorted_mesh
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.quad_charts import FixedRimQuality
from tested_python_streets.updates import drain_steps


class CompactDescent(unittest.TestCase):
    def test_exact_iterations(self):
        for power in (1, 2):
            for hole in (True, False):
                for steps in (0, 1, 32):
                    mesh = distorted_mesh(hole)
                    mesh.quads = mesh.quads[::-1]
                    solver = FixedRimQuality(power=power, target_ratio=1.02, iterations=steps)
                    before, info = drain_steps(solver._reference_iterations(mesh))
                    after, report = solver.improve(mesh)
                    self.assertEqual(before.xyz.tobytes(), after.xyz.tobytes())
                    self.assertEqual(info, report)
                    self.assertEqual(before.quads.tobytes(), after.quads.tobytes())

    def test_reject_almost_flat_and_cancel(self):
        mesh = distorted_mesh()
        original = mesh.xyz.copy()
        solver = FixedRimQuality(target_ratio=1.)
        it = solver._iterations(mesh)
        next(it)
        it.close()
        np.testing.assert_array_equal(mesh.xyz, original)
        mesh.xyz[:, 1] *= 1e-12
        with self.assertRaisesRegex(ValueError, 'positive initial'):
            solver.improve(mesh)

    def test_perimeter_splits_and_eviction(self):
        lib = PatternLibrary(max_bytes=4096)
        for counts in ((1, 1, 9, 7), (15, 11, 1, 1), (12, 14, 4, 2), (3, 5, 3, 9)):
            grid = lib.quad(*counts)
            self.assertIs(grid, lib.quad(*counts))
            self.assertFalse(grid.uv.flags.writeable)
            self.assertFalse(grid.quads.flags.writeable)
            self.assertLessEqual(lib.bytes, lib.max_bytes)
            for side, count in enumerate(counts):
                self.assertEqual(len(lib.boundary(grid, side)), count+1)
            edges = np.stack((grid.quads, np.roll(grid.quads, -1, axis=1)), axis=2)
            _, incidence = np.unique(np.sort(edges.reshape(-1, 2)), axis=0, return_counts=True)
            self.assertEqual(np.count_nonzero(incidence == 1), sum(counts))
            self.assertEqual(incidence.max(), 2)
        with self.assertRaises(ValueError):
            lib.quad(1, 1, 4, 1)
        with self.assertRaises(ValueError):
            lib.quad(2000001, 1, 1, 1)
