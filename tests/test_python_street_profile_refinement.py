"""Profile corrections must not cost a valid partition or move a shared rim."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets.compact_quad_charts import compact_reflex_steps
from tested_python_streets.compound_chart_recovery import recover_longitudinal_steps
from tested_python_streets.mesh import Mesh
from tested_python_streets.ownership import CompoundProduct
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.profile_refinement import ProfileTrial, _diagonal_steps, _resolve_steps
from tested_python_streets.shared_block_refinement import _disk_rim, _edge_errors
from tested_python_streets.updates import drain_steps


def grid(n):
    v = np.arange((n+1)**2).reshape(n+1, n+1)
    rim = np.r_[v[0, :-1], v[:-1, -1], v[-1, :0:-1], v[:0:-1, 0]]
    quads = v[:-1, :-1].reshape(-1, 1) + [0, 1, n+2, n+1]
    y, x = np.indices(v.shape)
    return Mesh(np.column_stack((x.ravel(), y.ravel(), np.zeros(v.size))), quads, seams={0: rim})


class Peak:
    datum = 0.
    ceiling = .08

    def __init__(self, height):
        self.height = height

    def evaluate_steps(self, xy):
        yield
        return self.height*np.exp(-12.*np.sum((xy-[8., 8.5])**2, axis=1))


class ProfileTests(unittest.TestCase):
    def test_move_through_threshold_and_back_preserves_rim_and_input(self):
        mesh = grid(16)
        original = mesh.xyz.copy()
        library = PatternLibrary()
        for height in (.005, .012, .004):
            trial = ProfileTrial()
            result = drain_steps(trial.refine_steps(mesh, Peak(height), library, 1000))
            self.assertEqual(trial.started, height > .005)
            if trial.started:
                self.assertGreater(trial.added, 0)
                self.assertLessEqual(len(result.quads), 7*len(mesh.quads)//5)
                self.assertGreater(result.xyz[:, 2].max(), .005)
                np.testing.assert_array_equal(_disk_rim(result), _disk_rim(mesh))
                np.testing.assert_array_equal(result.seams[0], mesh.seams[0])
                np.testing.assert_array_equal(result.xyz[:len(original)], original)
            else:
                self.assertIs(result, mesh)
        np.testing.assert_array_equal(mesh.xyz, original)

    def test_second_pass_ignores_old_edges_and_boundary_edges(self):
        def probe(xy):
            yield
            np.testing.assert_array_equal(xy, [[1.5, 0.]])
            return np.array([.008])
        field = SimpleNamespace(ceiling=.08, datum=0., evaluate_steps=probe)
        xyz = np.column_stack((np.arange(4), np.zeros((4, 2))))
        ids = np.arange(3)
        errors = drain_steps(_edge_errors(xyz, field, ids, ids+1, np.array([2, 2, 1]),
                                          np.ones(3), np.zeros(3), first_vertex=2))
        np.testing.assert_array_equal(errors, [0., .008, 0.])

    def test_promote_opposite_pair_only_on_interior(self):
        mesh = grid(1)
        def probe(xy):
            yield
            np.testing.assert_allclose(xy, [[.5, .5]])
            return np.array([.006])
        for counts, expected in (([2, 2, 2, 2], [1, 3]), ([2, 1, 2, 2], [3])):
            marked = np.zeros(4, bool)
            errors = np.array([.001, .002, .001, .002])
            drain_steps(_diagonal_steps(mesh, SimpleNamespace(evaluate_steps=probe),
                                        np.arange(4)[None], np.array(counts), errors, marked))
            np.testing.assert_array_equal(np.flatnonzero(marked), expected)

    def test_retain_highest_error_admissible_subset_and_break_ties(self):
        mesh = grid(1)
        mesh.xyz[:, 0] *= 3.
        for right, left, expected in ((.01, .02, [0, 3]), (.02, .02, [0, 1])):
            marked = np.array([True, True, False, True])
            cells = drain_steps(_resolve_steps(mesh, PatternLibrary(), np.arange(4)[None],
                                               marked, np.array([.003, right, 0., left])))
            np.testing.assert_array_equal(cells, [0])
            np.testing.assert_array_equal(np.flatnonzero(marked), expected)

    def test_flat_field_and_cell_limit(self):
        mesh = grid(16)
        t = ProfileTrial()
        field = Peak(.02)
        field.ceiling = 0.
        self.assertIs(drain_steps(t.refine_steps(mesh, field, PatternLibrary(), 500)), mesh)
        self.assertFalse(t.started)
        with self.assertRaisesRegex(ValueError, 'cell budget'):
            drain_steps(t.refine_steps(mesh, Peak(.02), PatternLibrary(), 256))
        self.assertTrue(t.started)

    def test_trial_allows_replay_even_when_first_field_probe_fails(self):
        trial = ProfileTrial()
        def miss(xy):
            yield
            raise ValueError('unsupported probe')
        field = SimpleNamespace(ceiling=.08, datum=0., evaluate_steps=miss)
        with self.assertRaisesRegex(ValueError, 'unsupported probe'):
            drain_steps(trial.refine_steps(grid(16), field, PatternLibrary(), 500))
        self.assertTrue(trial.started)

    def test_growth_cap_is_independent_of_global_limit(self):
        trial = ProfileTrial()
        def high(xy):
            yield
            return np.full(len(xy), .01)
        field = SimpleNamespace(ceiling=.08, datum=0., evaluate_steps=high)
        with self.assertRaisesRegex(ValueError, 'cell budget'):
            drain_steps(trial.refine_steps(grid(16), field, PatternLibrary(), 50000))
        self.assertTrue(trial.started)


class ProductTests(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(physical_layout=SimpleNamespace(source_cycle_full_width_proof='original'))

    def attempt(self, policy=compact_reflex_steps):
        return CompoundProduct._attempt_steps(None, None, self.group, True, policy)

    def test_late_failure_replays_original_policy_with_clean_proof(self):
        def product(context, owner, group, source, policy, *, profile_trial=None):
            self.assertIs(group, self.group)
            self.assertEqual(group.physical_layout.source_cycle_full_width_proof, 'original')
            self.assertIs(policy, recover_longitudinal_steps)
            yield
            if profile_trial is not None:
                profile_trial.started = True
                group.physical_layout.source_cycle_full_width_proof = 'recomputed'
                raise ValueError('publication rejected')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))
        with patch.object(CompoundProduct, '_product_steps', side_effect=product) as build:
            v = drain_steps(self.attempt(recover_longitudinal_steps))
            self.assertEqual(build.call_count, 2)
            self.assertEqual(v.pavement.metadata['profile_refinement'],
                             dict(rejection='publication rejected', replayed=True))

    def test_no_retry_before_activation_or_on_close_or_memory_error(self):
        for failure in (ValueError, GeneratorExit, MemoryError):
            def product(context, owner, group, source, policy, *, profile_trial):
                profile_trial.started = failure is not ValueError
                group.physical_layout.source_cycle_full_width_proof = 'trial'
                yield
                raise failure()
            with patch.object(CompoundProduct, '_product_steps', side_effect=product) as build:
                it = self.attempt()
                next(it)
                if failure is GeneratorExit:
                    it.close()
                else:
                    with self.assertRaises(failure):
                        drain_steps(it)
                self.assertEqual(build.call_count, 1)
                self.assertEqual(self.group.physical_layout.source_cycle_full_width_proof, 'original')


if __name__ == '__main__':
    unittest.main()
