"""Uneven island selection and local correction of sparse float32 slope errors."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import compact_region_islands as region, ownership
from tested_python_streets.direct_quad_layout import early_candidates
from tested_python_streets.mesh import Mesh
from tested_python_streets.publication_slopes import PublicationSlopeGuard
from tested_python_streets.updates import drain_steps


def compound():
    def loop(length, hole=True):
        return SimpleNamespace(hole=hole, xy=np.array([[0., 0.], [0., 1.], [1., 1.], [length, 0.]]))
    return SimpleNamespace(loops=[loop(1., False), loop(.001), loop(1.)],
                           claims=(1,), members=(1, 2),
                           physical_layout=SimpleNamespace(source_cycle_proofs={1: True},
                                                           source_cycle_full_width_proof=True))


class IslandSelectorTests(unittest.TestCase):
    def test_only_internal_jumps_and_original_cycles(self):
        g = compound()
        self.assertEqual(early_candidates(g, .7, None, compact=True), (region.uneven_hole_steps,))
        self.assertFalse(early_candidates(g, .7, None))
        self.assertFalse(early_candidates(g, .7, None, compact=True, source_heights=False))
        g.loops[0].xy, g.loops[1].xy = g.loops[1].xy, g.loops[0].xy
        self.assertIsNone(region.uneven_hole_ratio(g))
        for flag in ('extended_source_pool', 'one_sided_source_preparation', 'native_original_circle_fillets'):
            g = compound()
            setattr(g.physical_layout, flag, True)
            self.assertIsNone(region.uneven_hole_ratio(g))
        g = compound()
        g.loops[1].xy[-1] = g.loops[1].xy[0]
        self.assertIsNone(region.uneven_hole_ratio(g))

    def test_ordinary_retry_uses_original_group(self):
        ctx = SimpleNamespace(network=SimpleNamespace(settings=SimpleNamespace(spacing=.7)))
        group = compound()
        calls = []

        def trial(context, owner, original, source_heights, policy):
            calls.append(policy)
            self.assertIs(original, group)
            yield
            if policy:
                raise ValueError('late rejection')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))

        with patch.object(ownership.CompoundProduct, '_attempt_steps', side_effect=trial):
            product = ownership.CompoundProduct.build(ctx, 1, group, source_heights=True)
        self.assertEqual(calls, [region.uneven_hole_steps, None])
        self.assertEqual(product.pavement.metadata['early_subdivision_rejection'], 'late rejection')


class LocalPublicationTests(unittest.TestCase):
    def setUp(self):
        # The short X edge rounds from 0.17 mm to 0.122 mm at this map offset.
        x = 1024.
        self.mesh = Mesh(np.array([[x, 0., 0.], [x+.00017, 0., .00001105],
                                   [x+.00017, .0002, .000011], [x, .0002, .000010]]),
                         np.array([[0, 1, 2, 3]]))
        self.before = self.mesh.xyz.copy()
        self.fixed = np.array([True, False, True, False])
        self.guard = PublicationSlopeGuard()
        self.field = SimpleNamespace(datum=0., ceiling=.08, metadata={})

    def steps(self, scale=1., check=lambda mesh: None, enabled=True):
        return self.guard.correct_steps(self.mesh, self.field, self.fixed, exaggeration=scale,
            limit=.1, max_cells=100, check_joins=check, local_rounding=enabled)

    def test_correct_physical_and_published_coordinates(self):
        for scale in (1., 10.):
            with self.subTest(scale=scale):
                candidate, query, details = drain_steps(self.steps(scale))
                self.assertEqual(details['local_corners'], 1)
                self.assertLessEqual(details['maximum_height_change'], 1e-5)
                self.assertGreater(details['initial_published_maximum'], .1)
                self.assertLessEqual(details['published_maximum'], .1)
                self.assertLessEqual(candidate.quad_slopes().max(), .1)
                np.testing.assert_array_equal(query.heights, candidate.xyz[:, 2])
                np.testing.assert_array_equal(candidate.xyz[self.fixed], self.before[self.fixed])
                np.testing.assert_array_equal(candidate.xyz[:, :2], self.before[:, :2])
                np.testing.assert_array_equal(self.mesh.xyz, self.before)

    def test_cancel_or_reject_keeps_original_for_global_solver(self):
        steps = self.steps()
        next(steps)
        steps.close()
        def reject(mesh):
            raise ValueError('invalid join')
        with patch.object(self.guard, 'fixed_gradient_floor', side_effect=ValueError('global retry')):
            for enabled in (False, True):
                with self.assertRaisesRegex(ValueError, 'global retry'):
                    drain_steps(self.steps(check=reject, enabled=enabled))
        np.testing.assert_array_equal(self.mesh.xyz, self.before)

    def test_conflicting_support_is_declined(self):
        self.mesh.xyz[2, 2] = .00002105
        q = self.guard.physical_buffer(self.mesh, 0., 1.)
        self.assertIsNone(self.guard._local_rounding(self.mesh, q, self.field, self.fixed,
                          1., .1, 100, lambda m: None, None))

    def test_bad_projection_or_body_constraint_cannot_publish(self):
        rounded = self.guard.physical_buffer(self.mesh, 0., 1.)
        def attempt(slabs=None):
            return self.guard._local_rounding(self.mesh, rounded, self.field, self.fixed,
                                             1., .1, 100, lambda m: None, slabs)
        self.assertIsNone(attempt(SimpleNamespace(violation=lambda z: 1e-4)))
        for value in (np.nan, 1.):
            with patch('tested_python_streets.publication_slopes.SlopeProjection.project',
                       return_value=np.full((1, 4), value)):
                self.assertIsNone(attempt())
        np.testing.assert_array_equal(self.mesh.xyz, self.before)

    def test_fixed_only_and_disabled_projection(self):
        self.fixed[:] = True
        with self.assertRaises(ValueError):
            drain_steps(self.steps())
        with self.assertRaisesRegex(ValueError, 'projection is disabled'):
            drain_steps(self.guard.correct_steps(self.mesh, self.field, self.fixed, exaggeration=1.,
                limit=.1, max_cells=100, check_joins=lambda m: None, local_rounding=True,
                allow_projection=False))
