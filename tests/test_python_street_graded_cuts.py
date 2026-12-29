"""Shared taper samples and bounded speculative repairs for compound charts."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import finite_scope_charts as collars
from tested_python_streets.partition import (BoundarySpan, CompoundPartition, CutSpan,
                                              PartitionBlock, PartitionEdge)
from tested_python_streets.updates import drain_steps
from tested_python_streets.mesh import Mesh
from tested_python_streets.publication_slopes import PublicationSlopeGuard
from tested_python_streets.height_slabs import HeightSlabs
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets import shared_quad_blocks as blocks, shared_block_refinement as thirds


def split_strip(reverse=False, depth=.02):
    # Two four-sided blocks meet on a long horizontal computational seam.
    xy = np.array([[0., 0.], [0., -depth], [8., -1.], [8., 0.], [8., 1.], [0., 1.]])
    edges = [PartitionEdge(i, (i+1) % 6, BoundarySpan(0, i, 0., 1.)) for i in range(6)]
    ends = (3, 0) if reverse else (0, 3)
    edges.append(PartitionEdge(*ends, cut=CutSpan(0, 0., 1.)))
    blocks = tuple(PartitionBlock((), tuple((i, True) for i in range(k, k+3)) +
                                  ((6, forward),), (), (), 0.)
                   for k, forward in ((0, reverse), (3, not reverse)))
    return CompoundPartition(None, xy, tuple(edges), blocks, (), {0: 'rim'}, (tuple(range(6)),), 0.)


class GradedCuts(unittest.TestCase):
    def test_reversed_seam_is_shared_even_and_spacing_capped(self):
        for reverse in (False, True):
            part = split_strip(reverse)
            old = part.sample(.8)
            graded = part.sample(.8, grade_cuts=True)
            np.testing.assert_array_equal(graded.xy[:6], part.xy)
            self.assertEqual(graded.boundary_loops, old.boundary_loops)
            self.assertEqual(graded.boundary_refs, old.boundary_refs)
            self.assertFalse(graded.xy.flags.writeable)
            n = graded.cut_intervals[6]
            self.assertIn(n-old.cut_intervals[6], range(0, 17, 2))
            left, right = graded.rims
            self.assertEqual(len(left) % 2, 0)
            self.assertEqual(len(right) % 2, 0)
            self.assertEqual(left[4:], right[4:][::-1])
            lengths = np.diff(graded.xy[[0, *right[4:], 3], 0])
            self.assertEqual(len(lengths), n)
            self.assertTrue(np.all(lengths > 0.))
            self.assertLessEqual(lengths.max(), .8 + 1e-10)
            self.assertLessEqual(lengths[0], .06 + 1e-10)
            self.assertTrue(np.all(lengths[1:] <= 2.4 * lengths[:-1] + 1e-10))
            if not reverse:
                reference = lengths
            else:
                np.testing.assert_allclose(lengths, reference, atol=1e-10)

    def test_declines_identical_layout_and_bad_cut_budgets(self):
        with self.assertRaisesRegex(ValueError, 'No short rim'):
            split_strip(depth=1.).sample(.8, grade_cuts=True)
        for depth, budget, message in ((0., 30, 'positive'), (.01, 10, 'budget'),
                                       (1e-15, 50, 'sixteen')):
            with self.assertRaisesRegex(ValueError, message):
                CompoundPartition._graded_fractions(8., .8, 10, depth, 1., budget)

    def test_two_short_edges_preserve_odd_and_even_parity(self):
        for count in (9, 10):
            t = CompoundPartition._graded_fractions(8., 1., count, .004, .023, 40)
            lengths = np.diff(np.r_[0., t, 1.])*8.
            self.assertEqual(len(lengths) % 2, count % 2)
            self.assertLessEqual(lengths[0], .012 + 1e-10)
            self.assertLessEqual(lengths[-1], .069 + 1e-10)
            self.assertLessEqual(lengths.max(), 1. + 1e-10)


class SharedBlockTests(unittest.TestCase):
    def test_failed_shared_heights_restore_full_source_atlas(self):
        from test_python_street_source_exterior_sampling import fixture
        from tested_python_streets import ownership, cycle_dimensional_retry
        from tested_python_streets.direct_quad_layout import shared_block_steps, mixed_source_steps
        from tested_python_streets.model import Settings
        group, _ = fixture()
        ctx = SimpleNamespace(network=SimpleNamespace(settings=Settings()))
        calls = []

        def proof(*args):
            yield
            return 'original'

        def attempt(context, owner, prepared, source_heights, policy):
            calls.append(policy)
            self.assertIs(prepared, group)
            yield
            if policy is shared_block_steps:
                raise ValueError('rejected height')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))

        policies = shared_block_steps, mixed_source_steps
        product = ownership.CompoundProduct
        with patch.object(ownership, 'early_candidates', return_value=policies), \
                patch.object(cycle_dimensional_retry, 'certify_layout_steps', proof), \
                patch.object(product, '_attempt_steps', side_effect=attempt):
            result = product.build(ctx, group.members[0], group, source_heights=True)
        self.assertEqual(calls, list(policies))
        self.assertEqual(result.pavement.metadata['early_subdivision_rejection'], 'rejected height')

    def test_one_seam_joins_two_blocks_and_declines_holes(self):
        part = split_strip(depth=1.)
        part.xy[:, 0] /= 8.
        part.boundary_refs = {i: i for i in range(6)}
        samples = part.sample(1.)
        chart = SimpleNamespace(patterns=PatternLibrary(), four_sided=True, max_cells=30, spacing=1.)
        sampled, mesh, refs, reports = drain_steps(blocks.assemble_steps(chart, part, samples))
        self.assertEqual(len(reports), 2)
        self.assertEqual(len(mesh.quads), 2)
        np.testing.assert_array_equal(mesh.xyz[mesh.seams[0], :2], part.xy)
        self.assertEqual(len(refs), 6)
        self.assertEqual(len(thirds._disk_rim(mesh)), 6)
        samples.boundary_loops += ((0, 1, 2),)
        with self.assertRaisesRegex(ValueError, 'one partitioned'):
            drain_steps(blocks.assemble_steps(chart, part, samples))

    def test_selective_thirds_share_ids_and_keep_outer_samples(self):
        mesh = Mesh(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.],
                              [0., 1., 0.], [1., 1., .08], [2., 1., 0.]]),
                    np.array([[0, 1, 4, 3], [1, 2, 5, 4]]), seams={0: np.array([0, 1, 2, 5, 4, 3])})
        context = SimpleNamespace(patterns=PatternLibrary(),
                                  network=SimpleNamespace(settings=SimpleNamespace(spacing=.7)))
        def field_steps(xy):
            yield
            return .08 * xy[:, 1]**2
        field = SimpleNamespace(ceiling=.08, datum=0., evaluate_steps=field_steps)
        def no_body(mesh, group, context, a, b, count, *, contact_cache=None):
            yield
            return np.zeros(len(a), dtype=bool)
        with patch.object(thirds, '_core_steps', no_body):
            result = drain_steps(thirds.refine_steps(mesh, field, context, None, 100))
            with self.assertRaisesRegex(ValueError, 'cell budget'):
                drain_steps(thirds.refine_steps(mesh, field, context, None, 2))
        self.assertGreater(len(result.quads), 2)
        np.testing.assert_array_equal(result.xyz[:6], mesh.xyz)
        np.testing.assert_array_equal(thirds._disk_rim(result), thirds._disk_rim(mesh))
        self.assertEqual(np.count_nonzero(np.isclose(result.xyz[:, 0], 1.)), 4)
        self.assertTrue(blocks._qualified(result))


class CollarTrials(unittest.TestCase):
    @staticmethod
    def face(sparse=False):
        return collars._collar_steps(np.eye(4, 2), None, 100, None, sparse=sparse)

    def test_late_failure_replays_full_product_once(self):
        seen = []
        def build():
            candidate = yield from self.face()
            seen.append(candidate)
            if candidate:
                raise ValueError('rejected after height checks')
            return 'qualified'
        def grade(*args, sparse):
            yield
            return sparse
        trial = collars.CollarTrial()
        with patch.object(collars, '_graded_face_steps', grade):
            self.assertEqual(drain_steps(trial.run_steps(build)), 'qualified')
        self.assertEqual(seen, [True, False])
        self.assertEqual(trial.attempts, 1)
        self.assertTrue(trial.replayed)

    def test_close_and_interleaving_never_expose_trial(self):
        def grade(*args, sparse):
            yield sparse
            return sparse
        with patch.object(collars, '_graded_face_steps', grade):
            trial = collars.CollarTrial()
            steps = trial.run_steps(self.face)
            self.assertTrue(next(steps))
            self.assertFalse(drain_steps(self.face()))
            self.assertTrue(drain_steps(collars.CollarTrial().run_steps(self.face)))
            steps.close()
            self.assertFalse(drain_steps(self.face()))
            self.assertFalse(trial.replayed)
            self.assertEqual(trial.attempts, 1)

    def test_already_limited_failure_does_not_repeat(self):
        def fail(*args, sparse):
            yield
            raise ValueError('already limited')
        with patch.object(collars, '_graded_face_steps', fail):
            trial = collars.CollarTrial()
            with self.assertRaisesRegex(ValueError, 'already limited'):
                drain_steps(trial.run_steps(lambda: self.face(True)))
            self.assertFalse(trial.replayed)

    def test_shared_budget_across_faces_and_full_failure_propagates(self):
        def grade(*args, sparse):
            yield
            if not sparse:
                raise ValueError('full failure')
        def build():
            for _ in range(65):
                yield from self.face()
        trial = collars.CollarTrial()
        with patch.object(collars, '_graded_face_steps', grade):
            with self.assertRaisesRegex(ValueError, 'full failure'):
                drain_steps(trial.run_steps(build))
        self.assertEqual(trial.attempts, 64)
        self.assertTrue(trial.replayed)


class SharedCornerRounding(unittest.TestCase):
    def setUp(self):
        # A small offset loses 0.43 micrometres when Blender stores X.
        # Two adjacent faces share a movable high vertex at the middle row.
        points = np.array([[1024. + i*.0001225, j*.0002, i*.0001225*.0999]
                           for j in range(3) for i in range(2)])
        self.mesh = Mesh(points, np.array([[0, 1, 3, 2], [2, 3, 5, 4]]))
        self.fixed = points[:, 0] == 1024.
        self.original = points.copy()
        self.field = SimpleNamespace(datum=0., ceiling=.08, metadata={})
        self.guard = PublicationSlopeGuard()

    def steps(self, scale=1., check=lambda m: None, slabs=None):
        return self.guard.correct_steps(self.mesh, self.field, self.fixed, exaggeration=scale,
            limit=.1, max_cells=10, check_joins=check, height_slabs=slabs, local_rounding=True,
            joint_rounding=True)

    def test_shared_rows_qualified_in_both_representations(self):
        for scale in (1., 10.):
            joins = []
            mesh, field, report = drain_steps(self.steps(scale, joins.append))
            self.assertGreater(report['initial_published_maximum'], .1)
            self.assertIn(report['joint_rounds'], (1, 2, 3))
            self.assertLessEqual(report['maximum_height_change'], 1e-5)
            self.assertIs(joins[-1], mesh)
            np.testing.assert_array_equal(mesh.xyz[self.fixed], self.original[self.fixed])
            np.testing.assert_array_equal(mesh.xyz[:, :2], self.original[:, :2])
            np.testing.assert_array_equal(mesh.quads, self.mesh.quads)
            np.testing.assert_array_equal(field.heights, mesh.xyz[:, 2])
            for grid in (mesh, self.guard.physical_buffer(mesh, 0., scale)):
                self.assertLessEqual(grid.quad_slopes().max(), .1 + 1e-7)
            np.testing.assert_array_equal(self.mesh.xyz, self.original)

    def test_close_rejected_join_and_pinned_body_preserve_input(self):
        steps = self.steps()
        for _ in range(4):
            next(steps)
        steps.close()
        def reject(mesh):
            raise ValueError('rejected join')
        # The central high vertex must stay at the same Z as a fixed peer.
        self.fixed[1] = True
        slabs = HeightSlabs([[3, 1, 2, 4]], [[1., -1., 0., 0.]], [0.])
        with patch.object(self.guard, 'fixed_gradient_floor', side_effect=ValueError('full retry')):
            with self.assertRaisesRegex(ValueError, 'full retry'):
                drain_steps(self.steps(slabs=slabs))
            self.fixed[1] = False
            with self.assertRaisesRegex(ValueError, 'full retry'):
                drain_steps(self.steps(check=reject))
        np.testing.assert_array_equal(self.mesh.xyz, self.original)
