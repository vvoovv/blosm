"""Direct quad construction and the bounded early subdivision path."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from test_python_street_compound_chart_recovery import fixture
from tested_python_streets import ownership, compound_chart_recovery
from tested_python_streets.compound_surfaces import CompoundSurfaceBuilder
from tested_python_streets.direct_quad_layout import (
    early_policy, SparseRepairBudget, inset_cells, _PATCH)
from tested_python_streets.four_side_charts import quality
from tested_python_streets.mesh import Mesh
from tested_python_streets.updates import drain_steps


class SparseSubdivisionTests(unittest.TestCase):
    def test_repairs_are_limited_across_blocks_and_include_stored_precision(self):
        # A width of .13 at this world offset stores as .125. The unit
        # edge of 1.01 is then more than eight times as long.
        def strip(n, narrow):
            widths = np.ones(n)
            widths[:narrow] = .13
            x = np.r_[0., widths.cumsum()] + 262144.
            xy = np.column_stack((np.repeat(x, 2), np.tile([0., 1.01], n+1)))
            ids = 2*np.arange(n)[:, None] + [0, 2, 3, 1]
            return Mesh(np.column_stack((xy, np.zeros(len(xy)))), ids)
        budget = SparseRepairBudget()
        seed = strip(20, 1)
        self.assertLess(quality(seed)['maximum_edge_ratio'], 8.)
        self.assertEqual(budget.reserve(seed, 24), {0})
        self.assertEqual(budget.remaining, 63)
        from tested_python_streets.direct_quad_layout import _SparseCollars
        collars = _SparseCollars(budget)
        self.assertEqual(collars.reserve_collars(seed, 24), {0})
        extreme = strip(20, 1)
        extreme.xyz[:2, 0] += .10
        with self.assertRaisesRegex(ValueError, 'extreme'):
            collars.reserve_collars(extreme, 24)
        self.assertEqual(budget.remaining, 62)
        with self.assertRaises(ValueError):
            budget.reserve(seed, 23)
        with self.assertRaises(ValueError):
            budget.reserve(strip(20, 2), 100)
        budget.remaining = 0
        with self.assertRaises(ValueError):
            budget.reserve(seed, 100)

    def test_filled_layout_needs_a_certified_compound_and_gradable_local_jumps(self):
        from tested_python_streets.direct_quad_layout import filled_steps
        def select(delta, angle, proof=True, claims=(3,)):
            # An isolated short segment has two intermediate neighbours.
            xy = np.array(((0.,0.), (1.,0.), (1.2,0.), (1.2+delta,0.),
                           (1.4+delta,0.), (2.,0.), (2.,1.), (1.,1.), (0.,1.)))
            c, s = np.cos(angle), np.sin(angle)
            loop = SimpleNamespace(hole=False, xy=xy @ [[c,s],[-s,c]] + (700.,230.))
            layout = SimpleNamespace(source_cycle_full_width_proof={'verified':True} if proof else None,
                                     source_cycle_proofs=())
            return early_policy(SimpleNamespace(physical_layout=layout, loops=(loop,),
                                members=(1,2), claims=claims), .7)
        for angle in (0., .83):
            self.assertIs(select(.01, angle), filled_steps)
            self.assertIsNone(select(.04, angle))
            self.assertIsNone(select(.001, angle))
            self.assertIsNone(select(.01, angle, False))
            self.assertIsNone(select(.01, angle, claims=()))

    def test_collar_preflight_rejects_dense_or_extreme_seeds_before_spending_budget(self):
        from tested_python_streets.patterns import PatternLibrary
        pattern = PatternLibrary().grid(10, 10)
        def grid(widths):
            grid = np.rint(pattern.uv*10).astype(int)
            x = np.r_[0., np.cumsum(widths)]
            rim = np.flatnonzero(np.any((grid == 0) | (grid == 10), axis=1))
            return Mesh(np.column_stack((x[grid[:,0]],grid[:,1],np.zeros(len(grid)))),
                        pattern.quads, seams={0:rim})
        budget = SparseRepairBudget()
        for widths in ([.1]*10, [.01]+[1.]*9):
            with self.assertRaises(ValueError):
                budget.reserve_collars(grid(widths), 2000)
        self.assertEqual(budget.remaining, 64)
        self.assertEqual(len(budget.reserve_collars(grid([.1]+[1.]*9), 2000)), 10)
        self.assertEqual(budget.remaining, 54)

    def test_sparse_assembled_repair_keeps_every_old_vertex_and_seam(self):
        from tested_python_streets.partition import CompoundQuadChart
        from tested_python_streets.patterns import PatternLibrary
        x = np.arange(21, dtype=float)
        x[0] = .89
        xy = np.column_stack((np.repeat(x, 2), np.tile([0., 1.], len(x))))
        faces = 2*np.arange(20)[:, None] + [0, 2, 3, 1]
        seed = Mesh(np.column_stack((xy, np.zeros(len(xy)))), faces,
                    seams={0: np.r_[0:42:2, 41:0:-2]})
        budget = SparseRepairBudget()
        chart = CompoundQuadChart(PatternLibrary(), repair_budget=budget)
        result, details = chart._repair_positive_candidate(seed)
        self.assertEqual(budget.remaining, 63)
        self.assertTrue(details['original_vertex_ids_preserved'])
        np.testing.assert_array_equal(result.xyz[:len(xy)], seed.xyz)
        np.testing.assert_array_equal(result.seams[0], seed.seams[0])
        self.assertLessEqual(quality(result)['maximum_edge_ratio'], 8.)
        self.assertGreaterEqual(quality(result)['minimum_corner_sine'], .03)

    def test_insets_keep_original_edges_and_reject_extreme_cells(self):
        p = np.array([[[0.,0.], [12.,0.], [13.,2.], [1.,1.]]]) + [2100.,-1400.]
        inner, _ = inset_cells(p)
        xy = np.vstack((p[0], inner[0]))
        for points in (xy, xy.astype(np.float32)):
            q = quality(Mesh(np.column_stack((points, np.zeros(8))), _PATCH))
            self.assertLessEqual(q['maximum_edge_ratio'], 8.)
            self.assertGreaterEqual(q['minimum_corner_sine'], .03)
        np.testing.assert_array_equal(_PATCH[:4,:2], [[0,1],[1,2],[2,3],[3,0]])
        with self.assertRaises(ValueError):
            inset_cells(np.array([[[0.,0.],[65.,0.],[65.,1.],[0.,1.]]]))

    def test_eligibility_depends_on_geometry_and_ownership(self):
        # Long strip with a narrow deep notch. Its two reflex corners
        # turn through pi together. No fixture identifiers are consulted.
        xy = np.array([[0.,0.],[40.,0.],[40.,10.],[20.,10.],
                       [20.,4.],[19.95,4.],[19.95,10.],[0.,10.]])
        xy = np.vstack([np.linspace(a, b, int(np.ceil(np.linalg.norm(b-a))), endpoint=False)
                        for a,b in zip(xy, np.roll(xy, -1, axis=0))])
        loop = SimpleNamespace(xy=xy, hole=False)
        layout = SimpleNamespace(source_cycle_full_width_proof={'verified': True})
        group = SimpleNamespace(physical_layout=layout, loops=(loop,),
                                members=(1,), claims=())
        self.assertIs(early_policy(group, .7), compound_chart_recovery.recover_longitudinal_steps)
        loop.xy = xy[:, ::-1] * [-1.,1.] + [4000., -2000.]
        group.members, group.claims = (1, 2), (3,)
        self.assertIs(early_policy(group, .7), compound_chart_recovery.recover_longitudinal_steps)
        loop.xy[:, 1] *= .55
        self.assertIs(early_policy(group, .7), compound_chart_recovery.recover_steps)
        layout.source_cycle_full_width_proof = None
        self.assertIsNone(early_policy(group, .7))
        layout.source_cycle_full_width_proof = {'verified': True}
        group.loops = (loop, SimpleNamespace(hole=True))
        self.assertIsNone(early_policy(group, .7))
        group.loops = (loop,)
        group.physical_layout.one_sided_source_preparation = True
        self.assertIsNone(early_policy(group, .7))

    def test_same_mesh_with_cooperative_and_blocking_builds_and_retry(self):
        context, group = fixture()
        owner = context[ownership.PLAN].owner(group.members[0])
        self.assertIsNone(early_policy(group, context.network.settings.spacing))
        original = ownership.JunctionOwnership.surface(context, owner)
        with patch.object(ownership, 'early_policy', return_value=compound_chart_recovery.recover_steps):
            trial = ownership.JunctionOwnership.surface(context, owner)
            self.assertIn('early_subdivision', trial.pavement.metadata['planar_chart'])
            steps = ownership.JunctionOwnership.surface_steps(context, owner)
            next(steps)
            resumed = drain_steps(steps)
            for name in ('xyz', 'quads'):
                np.testing.assert_array_equal(getattr(trial.pavement.mesh, name),
                                              getattr(resumed.pavement.mesh, name))
            build = CompoundSurfaceBuilder.early_surface_steps

            def reject_after_height(*args):
                yield from build(*args)
                raise ValueError('rejected after height checks')

            with patch.object(CompoundSurfaceBuilder, 'early_surface_steps', reject_after_height):
                retry = ownership.JunctionOwnership.surface(context, owner)
            self.assertEqual(retry.pavement.metadata['early_subdivision_rejection'],
                             'rejected after height checks')
            for name in ('xyz', 'quads'):
                np.testing.assert_array_equal(getattr(original.pavement.mesh, name),
                                              getattr(retry.pavement.mesh, name))


if __name__ == '__main__':
    unittest.main()
