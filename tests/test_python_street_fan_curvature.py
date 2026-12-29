"""Local subdivision keeps the complete rim and the original height seed."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import fan_curvature as fc
from tested_python_streets.mesh import Mesh
from tested_python_streets.partition import CompoundChartResult
from tested_python_streets.updates import drain_steps


def grid():
    x, y = np.meshgrid(np.arange(13), np.arange(13))
    xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    corners = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    faces = corners[:, None] + [0, 1, 14, 13]
    rim = np.r_[0:12, 12:168:13, 168:156:-1, 156:0:-13]
    return Mesh(xyz, faces, seams={0: rim})


class LocalCurvatureTests(unittest.TestCase):
    def test_steep_curb_retains_best_pass_and_exact_rim(self):
        mesh = grid()
        mesh.xyz[:, :2] *= .5

        def height(xy):
            return .08*np.exp(-np.sum((xy-[.9, 3.125])**2, axis=1)/.25)

        def evaluate(xy):
            yield
            return height(xy)

        mesh.xyz[:, 2] = height(mesh.xyz[:, :2])
        before = mesh.xyz.copy()
        with self.assertRaisesRegex(ValueError, 'severe curb'):
            fc.check_graded_rim(mesh)
        chart = CompoundChartResult(mesh, {}, None, None, {},
                                    dict(angular_cuts=0, fixed_rim_compound_recovery={}))
        updated, result = drain_steps(fc.refine_steps(
            chart, mesh, SimpleNamespace(evaluate_steps=evaluate), .5, 8192))
        attempts = updated.metadata['focused_attempts']
        self.assertEqual(len(attempts), 2)
        self.assertIn('reason', attempts[1])
        self.assertEqual(len(result.quads), attempts[1]['original_faces'])
        self.assertLessEqual(len(result.quads), len(mesh.quads)*4//3)
        fc.check_graded_rim(result)
        np.testing.assert_array_equal(mesh.xyz, before)
        rim = mesh.seams[0]
        np.testing.assert_array_equal(result.xyz[rim], before[rim])
        np.testing.assert_allclose(result.xyz[:, 2], height(result.xyz[:, :2]))

    def test_angular_limiter_keeps_unrelated_motion(self):
        from tested_python_streets.region_smoothing import _limit_changes
        ids = np.array([[0, 1], [1, 2], [3, 4]])
        coeff = np.array([[1., -1.]]*3)
        z = np.array([.059, 0., -.059, 0., 0.])
        delta = np.array([.004, -.003, -.004, .005, 0.])
        result = _limit_changes(z, ids, coeff, delta)
        self.assertTrue((abs((coeff*(z+result)[ids]).sum(1)) <= .06).all())
        np.testing.assert_array_equal(result[3:], delta[3:])
        self.assertTrue((abs(result) <= abs(delta)).all())

    def test_probe_cap_skips_large_unmarked_regions(self):
        from tested_python_streets.patterns import PatternLibrary
        pattern = PatternLibrary().grid(32, 32)
        mesh = Mesh(np.c_[pattern.uv, np.zeros(len(pattern.uv))], pattern.quads,
                    seams={0: np.flatnonzero(((pattern.uv == 0) | (pattern.uv == 1)).any(1))})
        selected = np.ones(len(mesh.xyz), bool)
        selected[mesh.seams[0]] = False
        with patch.object(fc, '_select', return_value=selected):
            marks = drain_steps(fc._focused_marks(mesh, None, .7, *fc._outliers(mesh)))
        self.assertFalse(marks.any())

    def test_curved_field_marks_only_a_local_neighborhood(self):
        from tested_python_streets.patterns import PatternLibrary
        pattern = PatternLibrary().grid(20, 20)
        xy = 20.*pattern.uv
        rim = np.r_[0:420:21, 420:440, 440:20:-21, 20:0:-1]

        def height(points):
            return .13*np.exp(-np.sum((points-[10.25, 10.25])**2, axis=1)/.8**2)

        def evaluate(points):
            yield
            return height(points)

        mesh = Mesh(np.c_[xy, height(xy)], pattern.quads, seams={0: rim})
        chart = CompoundChartResult(mesh, {}, None, None, {},
                                    dict(fixed_rim_compound_recovery={}))
        updated, result = drain_steps(fc.refine_steps(chart, mesh,
            SimpleNamespace(evaluate_steps=evaluate), 1., 8192))
        record = updated.metadata['curvature_refinement']
        self.assertLess(record['after'], record['before'])
        self.assertLess(record['resampled'], len(mesh.xyz))
        self.assertLessEqual(len(result.quads), len(mesh.quads)*4//3)
        np.testing.assert_array_equal(result.xyz[rim], mesh.xyz[rim])
        np.testing.assert_allclose(result.xyz[:, 2], height(result.xyz[:, :2]))

    def test_patterns_are_conforming_and_preserve_every_boundary_edge(self):
        for selected, growth in (([70], 8), ([70, 71], 10), ([70, 84], 15)):
            seed = grid()
            active = np.isin(np.arange(len(seed.xyz)), selected)
            result = drain_steps(fc._bisect_steps(seed, active, 250))
            fc.compact._check_region(result, (seed.xyz[seed.seams[0], :2],), 250)
            self.assertEqual(len(result.quads), len(seed.quads) + growth)
            self.assertTrue(fc._qualified(fc._shape(result)))
            np.testing.assert_array_equal(result.xyz[:len(seed.xyz)], seed.xyz)

    def test_budget_and_flat_surface(self):
        mesh = grid()
        active = np.arange(len(mesh.xyz)) == 70
        for mask, limit in ((active, 150), (np.arange(len(mesh.xyz)) % 2 == 0, 8192)):
            with self.assertRaisesRegex(ValueError, 'growth'):
                drain_steps(fc._bisect_steps(mesh, mask, limit))
        self.assertIsNone(drain_steps(fc.refine_steps(None, mesh, None, 1., 8192)))
        self.assertFalse(fc._select(mesh, 1.).any())

    def test_local_sampling_keeps_fixed_elevations_and_seed(self):
        mesh = grid()
        mesh.xyz[:, 2] = .01*mesh.xyz[:, 0]
        saved = mesh.xyz.copy()
        chart = CompoundChartResult(mesh, {}, None, None, {},
                                    dict(fixed_rim_compound_recovery={}))
        def evaluate(points):
            yield
            self.assertLess(len(points), len(mesh.xyz))
            return .01*points[:, 0]
        active = np.arange(len(mesh.xyz)) == 70
        with patch.object(fc, '_severe', side_effect=[4, 0]), patch.object(fc, '_select', return_value=active):
            updated, result = drain_steps(fc.refine_steps(chart, mesh,
                SimpleNamespace(evaluate_steps=evaluate), 1., 8192))
        np.testing.assert_array_equal(mesh.xyz, saved)
        np.testing.assert_array_equal(result.xyz[mesh.seams[0]], saved[mesh.seams[0]])
        np.testing.assert_allclose(result.xyz[:, 2], .01*result.xyz[:, 0])
        self.assertEqual(updated.metadata['total_quads'], len(result.quads))
        self.assertNotIn('curvature_refinement', chart.metadata)
