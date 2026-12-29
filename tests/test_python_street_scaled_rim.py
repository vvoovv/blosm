"""Differential checks for long descents and opt-in planar trials."""
import unittest
import numpy as np
import _python_street_package
from tested_python_streets.decomposition import VisibilitySplitter
from tested_python_streets.mesh import Mesh
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.quad_charts import FixedRimQuality
from tested_python_streets.scaled_rim import RimTrial, _bounded_steps
from tested_python_streets.updates import drain_steps


def grid():
    pattern = PatternLibrary().grid(32, 32)
    xy = pattern.uv * 32.
    xy[np.argmin(np.linalg.norm(xy - 16., axis=1))] += (.89, .04)
    return Mesh(np.column_stack((xy, .02*xy[:, 0])), pattern.quads, 'asphalt', {1: np.arange(33)})


class ScaledRimTests(unittest.TestCase):
    def test_long_descent_exact(self):
        mesh = grid()
        for power in (1, 2):
            solver = FixedRimQuality(power=power, iterations=100, target_ratio=1.00001)
            reference, details = drain_steps(solver._reference_iterations(mesh))
            result, actual = solver.improve(mesh)
            self.assertEqual(actual, details)
            self.assertEqual(result.xyz.tobytes(), reference.xyz.tobytes())

    def test_batches_match_individual_visibility(self):
        splitter = VisibilitySplitter()
        theta = np.arange(84) * (np.pi/42)
        polygon = np.column_stack((np.cos(theta), np.sin(theta)))
        polygon[::3] *= .6
        polygon[1] = (polygon[0]+polygon[2])*.5
        edge = np.roll(polygon, -1, axis=0) - polygon
        for i in (0, 3, 5, 83):
            for budget in (9, 100):
                ids = [j for j in range(84) if min((i-j)%84, (j-i)%84) >= 3][:budget]
                expected = {j for j in ids if splitter.visible(polygon, i, j)}
                self.assertEqual(splitter._visible_row(polygon, edge, i, range(84), budget), expected)

    def test_fit_is_private_and_fixed(self):
        mesh = grid()
        original = mesh.xyz.copy()
        rim = np.any((original[:, :2] == 0.) | (original[:, :2] == 32.), axis=1)
        for power, iterations, budget in ((1, 300, 32), (2, 100, 20), (2, 300, 48)):
            trial = RimTrial()
            solver = FixedRimQuality(power=power, iterations=iterations)
            fitted, info = drain_steps(trial.fit_steps(solver, mesh, refinement=power == 1))
            self.assertEqual(trial.events[0]['budget'], budget)
            self.assertGreater(info['steps'], 0)
            self.assertLessEqual(info['steps'], budget)
            np.testing.assert_array_equal(mesh.xyz, original)
            np.testing.assert_array_equal(fitted.xyz[rim], original[rim])
            np.testing.assert_array_equal(fitted.xyz[:, 2], original[:, 2])
            np.testing.assert_array_equal(fitted.quads, mesh.quads)
            np.testing.assert_array_equal(fitted.seams[1], mesh.seams[1])
            fitted.validate()

    def test_decline_and_cancel(self):
        mesh = grid()
        solver = FixedRimQuality(power=2)
        original = mesh.xyz.copy()
        it = _bounded_steps(solver, mesh, 48)
        next(it)
        it.close()
        np.testing.assert_array_equal(original, mesh.xyz)
        mesh.quads = np.vstack((mesh.quads, mesh.quads[:1]))
        self.assertIsNone(drain_steps(_bounded_steps(solver, mesh, 48)))
        self.assertFalse(PatternLibrary().experimental_scaled_rim)

    def test_retry_after_use_only(self):
        trial = RimTrial()
        mesh = grid()
        original = mesh.xyz.copy()
        calls = []

        def build(state):
            calls.append(state)
            if state is not None:
                yield from state.fit_steps(FixedRimQuality(power=2), mesh)
                raise ValueError('publication rejected')
            return mesh

        self.assertIs(drain_steps(trial.retry_steps(build)), mesh)
        self.assertEqual(calls, [trial, None])
        self.assertEqual(trial.events[-1]['retry'], 'publication rejected')
        np.testing.assert_array_equal(original, mesh.xyz)

        def reject(state):
            calls.append(state)
            yield
            raise ValueError('unrelated')

        with self.assertRaisesRegex(ValueError, 'unrelated'):
            drain_steps(trial.retry_steps(reject))
        self.assertEqual(calls, [trial, None, trial])
