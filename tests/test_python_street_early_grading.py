"""Early feasibility checks retain the full projection as a fallback."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets.slope_projection import SlopeProjection, ProjectionIterationBudgetError
from tested_python_streets.sparse_projection import roller_steps
from tested_python_streets.updates import drain_steps
from test_python_street_height_projection import peak_grid, tilted_peak_grid


class EarlyGradingTests(unittest.TestCase):
    def test_roller_is_bounded_and_preserves_every_rim_and_face(self):
        for factory in (peak_grid, tilted_peak_grid):
            mesh, fixed = factory()
            before = mesh.xyz.copy()
            solver = SlopeProjection()
            result, report = drain_steps(roller_steps(solver, mesh, fixed, 0., .2, .05))
            self.assertLessEqual(report['iterations'], solver.max_iterations)
            self.assertLessEqual(report['active_corners'], 768)
            self.assertLessEqual(float(result.quad_slopes().max()), .05 + solver.slope_tolerance)
            self.assertTrue(np.all((result.xyz[:, 2] >= 0.) & (result.xyz[:, 2] <= .2)))
            np.testing.assert_array_equal(result.xyz[fixed], before[fixed])
            np.testing.assert_array_equal(result.xyz[:, :2], before[:, :2])
            np.testing.assert_array_equal(result.quads, mesh.quads)
            np.testing.assert_array_equal(mesh.xyz, before)

    def test_roller_declines_before_spending_an_unavailable_budget(self):
        mesh, fixed = peak_grid()
        before = mesh.xyz.copy()
        for solver in (SlopeProjection(max_iterations=7), SlopeProjection(memory_bytes=4096),
                       SlopeProjection(max_cells=3)):
            self.assertIsNone(drain_steps(roller_steps(solver, mesh, fixed, 0., .2, .05)))
        self.assertIsNone(drain_steps(roller_steps(SlopeProjection(), mesh, np.ones_like(fixed), 0., .2, .05)))
        steps = roller_steps(SlopeProjection(), mesh, fixed, 0., .2, .05)
        for _ in range(5):
            next(steps)
        steps.close()
        np.testing.assert_array_equal(mesh.xyz, before)

    def test_declined_checkpoint_continues_same_sweeps_without_mutation(self):
        mesh, fixed = tilted_peak_grid()
        initial = mesh.xyz.copy()
        options = dict(datum=0., ceiling=.2, maximum_slope=.035)
        solver = SlopeProjection(max_iterations=72)
        calls = []
        def reject(candidate):
            calls.append(candidate.xyz.copy())
            candidate.xyz[:, 2] = .2
            yield
            return False

        with patch('tested_python_streets.sparse_projection.scratch_bytes', return_value=10**9):
            with self.assertRaises(ProjectionIterationBudgetError) as original:
                solver.solve(mesh, fixed, **options)
            with self.assertRaises(ProjectionIterationBudgetError) as resumed:
                drain_steps(solver.solve_steps(mesh, fixed, publication_check=reject, **options))
        self.assertEqual(len(calls), 1)
        self.assertEqual(resumed.exception.report['iterations'], 72)
        np.testing.assert_array_equal(original.exception.candidate.xyz, resumed.exception.candidate.xyz)
        np.testing.assert_array_equal(mesh.xyz, initial)


if __name__ == '__main__':
    unittest.main()
