"""Early longitudinal partitions of densely sampled ordinary forks."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import angular_fans, compound_chart_recovery, ownership
from tested_python_streets.direct_quad_layout import dense_band_steps, early_candidates, graded_band_steps
from tested_python_streets.finite_scope_charts import _trial
from tested_python_streets.mesh import Mesh
from tested_python_streets.model import Key, Settings
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.shared_block_refinement import _band_marks, _disk_rim, refine_steps
from tested_python_streets.updates import drain_steps


def fixture(length=90., width=20., count=1024, angle=0.):
    # Equal counts along opposite sides of a sampled rectangle.
    corners = np.array([[0., 0.], [length, 0.], [length, width], [0., width]])
    points = np.linspace(corners, np.roll(corners, -1, 0), count // 4, endpoint=False)
    c, s = np.cos(angle), np.sin(angle)
    xy = points.transpose(1, 0, 2).reshape(-1, 2) @ [[c, s], [-s, c]] + [125., -378.]
    loop = SimpleNamespace(xy=xy, hole=False)
    layout = SimpleNamespace(mesh_strategy='bands', approaches=(1, 2, 3),
                             ordinary_complete_mouth_clearance={'corrections': (1,)})
    return SimpleNamespace(physical_layout=layout, loops=(loop,), footprints=(object(),),
                           members=(Key('intersection', 97),), claims=())


class DenseBands(unittest.TestCase):
    def choose(self, group, **kw):
        with patch.object(angular_fans, 'eligible', return_value=False):
            return early_candidates(group, .7, None, compact=True, **kw)

    def test_scale_aspect_and_count(self):
        for angle in (0., .77, 2.4):
            group = fixture(angle=angle)
            self.assertEqual(self.choose(group), (dense_band_steps,))
            self.assertEqual(self.choose(group, source_heights=False), ())
            self.assertEqual(early_candidates(group, .7, None), ())
            self.assertEqual(self.choose(fixture(angle=angle, count=1020)), ())
            self.assertEqual(self.choose(fixture(angle=angle, length=30.)), ())
            self.assertEqual(self.choose(fixture(angle=angle, length=145.)), ())
        group = fixture()
        group.loops[0].xy[1] = group.loops[0].xy[0]
        self.assertEqual(self.choose(group), ())

    def test_exclude_special_ownership(self):
        for name, value in (('mesh_strategy', 'boundary_chart'), ('approaches', (1, 2, 3, 4)),
                            ('ordinary_complete_mouth_clearance', None), ('finite_scope_ports', (1,)),
                            ('one_sided_source_preparation', True), ('source_cycle_proofs', (1,)),
                            ('native_original_circle_fillets', (1,)), ('extended_source_pool', True)):
            group = fixture()
            setattr(group.physical_layout, name, value)
            self.assertNotIn(dense_band_steps, self.choose(group), name)
        for name in ('claims', 'footprints', 'members'):
            group = fixture()
            setattr(group, name, (1, 2))
            self.assertNotIn(dense_band_steps, self.choose(group), name)

    def test_preceding_policy_and_ordinary_grading_preserved(self):
        group = fixture()
        with patch.object(angular_fans, 'eligible', return_value=True):
            self.assertEqual(early_candidates(group, .7, None, compact=True),
                             (angular_fans.angular_fan_steps, dense_band_steps))
            self.assertEqual(early_candidates(fixture(width=12.), .7, None, compact=True),
                             (angular_fans.angular_fan_steps, graded_band_steps, dense_band_steps))
        with patch.object(compound_chart_recovery, 'recover_longitudinal_steps',
                          return_value=iter(())) as recover:
            drain_steps(dense_band_steps('parent', group, 'ctx', [], repair_budget=object()))
            recover.assert_called_once_with('parent', group, 'ctx', [])

    def test_edit_across_spacing_threshold_has_no_selection_history(self):
        group = fixture()
        original = group.loops[0].xy.copy()
        with patch.object(angular_fans, 'eligible', return_value=False):
            for spacing, expected in ((.62, (dense_band_steps,)), (.61, ()), (.62, (dense_band_steps,))):
                self.assertEqual(early_candidates(group, spacing, None, compact=True), expected)
        np.testing.assert_array_equal(group.loops[0].xy, original)

    def test_fresh_scope_after_late_failure_and_close(self):
        group = fixture()
        ctx = SimpleNamespace(network=SimpleNamespace(settings=Settings()))
        product = ownership.CompoundProduct
        seen = []

        def attempt(context, owner, current, source_heights, policy):
            trial = _trial.get()
            self.assertIsNotNone(trial)
            self.assertEqual(trial.attempts, 0)
            seen.append((policy, trial))
            trial.attempts += 1
            yield
            self.assertIs(_trial.get(), trial)
            if policy is dense_band_steps:
                raise ValueError('late profile rejection')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))

        with patch.object(angular_fans, 'eligible', return_value=False), \
                patch.object(product, '_attempt_steps', side_effect=attempt):
            steps = product.build_steps(ctx, group.members[0], group, source_heights=True)
            next(steps)
            self.assertIsNone(_trial.get())
            steps.close()
            self.assertIsNone(_trial.get())
            self.assertEqual(len(seen), 1)
            seen.clear()
            result = product.build(ctx, group.members[0], group, source_heights=True)
        self.assertEqual([p for p, _ in seen], [dense_band_steps, None])
        self.assertIsNot(seen[0][1], seen[1][1])
        self.assertIsNone(_trial.get())
        self.assertEqual(result.pavement.metadata['early_subdivision_failures'],
                         [dict(policy='dense_band_steps', reason='late profile rejection')])


class BandHeights(unittest.TestCase):
    def test_selective_thirds_on_level_chord_without_rim_changes(self):
        mesh = Mesh(np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.],
                              [0., 1., 0.], [1., 1., 0.], [2., 1., 0.]]),
                    np.array([[0, 1, 4, 3], [1, 2, 5, 4]]), seams={0: np.array([0, 1, 2, 5, 4, 3])})
        context = SimpleNamespace(patterns=PatternLibrary(), network=SimpleNamespace(settings=Settings()))

        def evaluate(xy):
            yield
            return 4.*field.ceiling*xy[:, 1]*(1.-xy[:, 1])

        field = SimpleNamespace(ceiling=.004, datum=0., evaluate_steps=evaluate)
        self.assertIs(drain_steps(refine_steps(mesh, field, context, None, 100, band=True)), mesh)
        field.ceiling = .08
        result = drain_steps(refine_steps(mesh, field, context, None, 100, band=True))
        self.assertGreater(len(result.quads), 2)
        self.assertEqual(result.quads.shape[1], 4)
        np.testing.assert_array_equal(result.xyz[:6], mesh.xyz)
        np.testing.assert_array_equal(_disk_rim(result), _disk_rim(mesh))
        self.assertGreater(result.xyz[:, 2].max(), .07)
        with self.assertRaisesRegex(ValueError, 'cell budget'):
            drain_steps(refine_steps(mesh, field, context, None, 2, band=True))

    def test_bounded_probes_prioritize_steep_edges_and_exclude_boundary(self):
        a = np.arange(5000)
        b = a + 1
        xyz = np.column_stack((np.arange(5001), np.zeros((5001, 2))))
        count = np.full(len(a), 2)
        count[0] = 1
        length = np.ones(len(a))
        jump = np.zeros(len(a))
        jump[0] = jump[-1] = .05
        xyz[-1, 2] = .05

        def evaluate(xy):
            yield
            self.assertEqual(len(xy), 4096)
            self.assertEqual(xy[0, 0], 4999.5)
            return np.where(xy[:, 0] == 1.5, .002, 0.)

        field = SimpleNamespace(ceiling=.08, datum=0., evaluate_steps=evaluate)
        flags = drain_steps(_band_marks(xyz, field, a, b, count, length, jump))
        np.testing.assert_array_equal(np.flatnonzero(flags), [1, 4999])


if __name__ == '__main__':
    unittest.main()
