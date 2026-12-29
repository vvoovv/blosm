"""Compact construction, fixed corners, storage and whole-product retries."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import compound_chart_recovery, compact_quad_charts as compact
from tested_python_streets import ownership
from tested_python_streets.direct_quad_layout import early_candidates
from tested_python_streets.mesh import Mesh
from tested_python_streets.updates import drain_steps


class CompactQuadTests(unittest.TestCase):
    def test_source_fan_preserves_policy_order_and_rejects_tiny_contacts(self):
        layout = SimpleNamespace(source_cycle_full_width_proof={})
        xy = np.array([[0., 0.], [.2, 0.], [20., 0.], [20., 20.], [0., 20.]])
        loop = SimpleNamespace(hole=False, xy=xy, area=400.)
        group = SimpleNamespace(loops=(loop,), physical_layout=layout, members=(1, 2), claims=(1,))
        fan = compact.compact_fan_steps
        reflex = compound_chart_recovery.recover_steps
        previous = (compact.compact_reflex_steps, reflex)
        self.assertEqual(early_candidates(group, 1., None), ())
        self.assertEqual(early_candidates(group, 1., None, compact=True), (fan,))
        self.assertEqual(early_candidates(group, 1., reflex, compact=True), (fan,) + previous)
        self.assertEqual(early_candidates(group, 1., reflex, compact=True, source_heights=False), previous)
        loop.xy[1, 0] = 10.
        self.assertEqual(early_candidates(group, 1., reflex, compact=True), previous)
        loop.xy[1, 0] = 1e-8
        self.assertEqual(early_candidates(group, 1., None, compact=True), ())
        loop.xy[1, 0] = .2
        layout.one_sided_source_preparation = True
        from tested_python_streets.one_sided_charts import limited_disk_steps
        self.assertEqual(early_candidates(group, 1., None, compact=True), (limited_disk_steps,))
        self.assertEqual(early_candidates(group, 1., None), ())

    def test_wide_retry_restarts_from_seed_and_keeps_rim_fixed(self):
        from tested_python_streets import compact_island as island
        from tested_python_streets.direct_quad_layout import SparseRepairBudget
        from test_python_street_interior_quad_refinement import distorted_grid
        mesh = distorted_grid()
        original = mesh.xyz.copy()
        marked = np.arange(len(mesh.quads)) == 5
        budget = SparseRepairBudget()
        with patch.object(island, '_bad', return_value=marked), \
                patch.object(island.islands, '_qualified', side_effect=[False, True]):
            result, info = drain_steps(island._fit_steps(mesh, 128, budget, retry_ring=True))
        self.assertGreater(info['free'], info['narrow_attempt']['free'])
        self.assertEqual(budget.remaining, 64 - info['collars'])
        np.testing.assert_array_equal(mesh.xyz, original)
        np.testing.assert_array_equal(result.xyz[mesh.seams[0]], original[mesh.seams[0]])

    def test_equal_chords_and_extra_straight_vertex_do_not_move_return_cuts(self):
        angles = np.linspace(0., np.pi, 114)
        points = np.column_stack((np.cos(angles), np.sin(angles)))
        for theta in (0., .47, 2.8):
            c, s = np.cos(theta), np.sin(theta)
            xy = points @ np.array(((c, s), (-s, c))) + [2400., -1600.]
            self.assertEqual(compact._StableIntervals.parity_interval(xy), 0)
        turns = np.r_[.9, np.full(16, -np.pi/16), .9]
        policy = compact._ReturnCuts()
        span = SimpleNamespace(owner='cap')
        for insert in (2, 6, 9, 15):
            split = np.insert(turns, insert, 0.)
            for offset in (0, 5, 12):
                indices = policy.ray_indices(np.roll(split, offset), [span]*len(split))
                unrolled = [(i-offset) % len(split) for i in indices]
                self.assertEqual([i-int(i > insert) for i in unrolled], [4, 12])

    def test_fixed_corner_inset_respects_budget_and_oriented_boundary(self):
        xy = np.array([[0., 0.], [1., -.001], [2., 0.], [1., 1.]])
        mesh = Mesh(np.column_stack((xy, np.zeros(4))), [[0, 1, 2, 3]], seams={0: np.arange(4)})
        with self.assertRaisesRegex(ValueError, 'Too many'):
            compact._protect_rim(mesh, 4)
        fitted, count = compact._protect_rim(mesh, 5)
        self.assertEqual((count, len(fitted.quads)), (1, 5))
        compact._check_disk(fitted, xy, 5)
        self.assertEqual(fitted.validate()['vertices'], 8)
        bad = fitted.quads.copy()
        bad[-1] = bad[-1, ::-1]
        with self.assertRaisesRegex(ValueError, 'conforming'):
            compact._check_disk(replace(fitted, quads=bad), xy, 5)
        with self.assertRaisesRegex(ValueError, 'physical vertex'):
            compact._check_disk(fitted, np.roll(xy, 1, axis=0), 5)

    def test_selection_is_limited_to_large_eligible_reflex_compounds(self):
        policy = compound_chart_recovery.recover_steps
        other = compound_chart_recovery.recover_longitudinal_steps
        loop = SimpleNamespace(hole=False, xy=np.zeros((600, 2)), area=400.)
        group = SimpleNamespace(loops=(loop,), physical_layout=object(), members=(1, 2), claims=(1,))
        self.assertEqual(early_candidates(group, .7, None, compact=True), ())
        self.assertEqual(early_candidates(group, .7, other, compact=True), (other,))
        self.assertEqual(early_candidates(group, .7, policy, compact=True),
                         (compact.compact_reflex_steps, policy))
        self.assertEqual(early_candidates(group, 2., policy, compact=True), (policy,))
        group.loops = (loop, SimpleNamespace(hole=True))
        self.assertEqual(early_candidates(group, .7, policy, compact=True), (policy,))

    def test_parent_verification_is_shared_only_within_one_chain(self):
        from tested_python_streets import displaced_corner_authority as authority
        from tested_python_streets.compounds import RimSpan, RimSegment
        from tested_python_streets.source_curb_conditions import (
            SourceCurbConditions, SourceCurbConditionUnavailable)
        from test_python_street_retained_arc_fillets import primitive_fixture, prepared_view

        context, group = primitive_fixture()
        _, _, view = prepared_view(group)
        fillet, = view.physical_layout.retained_arc_fillets
        resolver = SourceCurbConditions(context, view)
        before = resolver.source_rule(fillet.owner, 0, 0., .1)
        after = resolver.source_rule(fillet.owner, 0, .9, 1.)

        def chain(knots):
            spans = [RimSpan(fillet.owner, RimSegment('curb', 0, a, b))
                     for a, b in zip(knots, knots[1:])]
            return resolver.chain_rules(spans, fillet(np.asarray(knots)), False,
                                        before=before, after=after)

        with patch.object(authority, 'original_parent_corner', wraps=authority.original_parent_corner) as proof:
            self.assertEqual(len(chain((.1, .4, .7, .9))), 3)
            self.assertEqual(proof.call_count, len(fillet.parent_arcs))
        with patch.object(authority, 'original_parent_corner', return_value=False):
            with self.assertRaisesRegex(SourceCurbConditionUnavailable, 'parent source'):
                chain((.1, .5, .9))

    def test_whole_product_retry_preserves_rejection_history_and_final_errors(self):
        context = SimpleNamespace(network=SimpleNamespace(settings=SimpleNamespace(spacing=.7)))
        group = SimpleNamespace(physical_layout=object(), loops=())
        policies = (compact.compact_reflex_steps, compound_chart_recovery.recover_steps)
        product = ownership.CompoundProduct
        for rejected in (1, 2, 3):
            calls = []
            def attempt(ctx, owner, original, source_heights, policy):
                self.assertIs(original, group)
                self.assertTrue(source_heights)
                calls.append(policy)
                yield
                if len(calls) <= rejected:
                    raise ValueError(f'failure {len(calls)}')
                return SimpleNamespace(pavement=SimpleNamespace(metadata={}))
            with patch.object(ownership, 'early_policy', return_value=policies[1]), \
                    patch.object(ownership, 'early_candidates', return_value=policies), \
                    patch.object(product, '_attempt_steps', side_effect=attempt):
                steps = product.build_steps(context, 1, group, source_heights=True)
                if rejected == 3:
                    with self.assertRaisesRegex(ValueError, 'failure 3'):
                        drain_steps(steps)
                else:
                    meta = drain_steps(steps).pavement.metadata
                    self.assertEqual(meta['early_subdivision_rejection'], f'failure {rejected}')
                    self.assertEqual([x['policy'] for x in meta['early_subdivision_failures']],
                                     [p.__name__ for p in policies[:rejected]])
                self.assertEqual(calls, list((*policies, None)[:rejected+1]))


if __name__ == '__main__':
    unittest.main()
