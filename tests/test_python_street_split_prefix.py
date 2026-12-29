"""Early partitions of dense original three-way source disks."""
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import angular_fans, compact_quad_charts, direct_quad_layout as layout
from tested_python_streets import ordinary_source_prefix_atlas as prefix, ownership
from tested_python_streets.model import Key, Settings
from tested_python_streets import finite_scope_charts as collars
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.partition import QuadChartGradingError
from tested_python_streets.source_exterior_sampling import contact_disk_steps
from tested_python_streets.updates import drain_steps


def fixture():
    corners = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
    points = np.linspace(corners, np.roll(corners, -1, 0), 16, endpoint=False)
    xy = points.transpose(1, 0, 2).reshape(-1, 2)
    xy[1, 0] = .002
    arms = tuple(Record(profile=Record(half=0)) for _ in range(3))
    source = Record(approaches=arms, source_cycle_full_width_proof={'sections': ()},
                    ordinary_complete_mouth_clearance=dict(
                        correction='FINITE_ORIGINAL_SINGLE_JUNCTION_SOURCE_UNION',
                        source_semantics='one_original_junction_and_its_owned_prefixes'))
    return Record(physical_layout=source, loops=(Record(xy=xy, hole=False),),
                  members=(Key('intersection', 12),), footprints=(1, 2, 3), claims=())


class SplitPrefixTests(unittest.TestCase):
    def test_cost_gate_is_scale_invariant_and_requires_a_certified_disk(self):
        for scale in (.1, 1., 10.):
            group = fixture()
            group.loops[0].xy *= scale
            self.assertTrue(layout._short_prefix_disk(group, .7 * scale))
            group.loops[0].xy[1, 0] = .125 * scale
            self.assertFalse(layout._short_prefix_disk(group, .7 * scale))
        for target, attr, value in (
                ('group', 'claims', (1,)), ('group', 'footprints', (1,)),
                ('group', 'loops', ()), ('group', 'members', (1, 2)),
                ('source', 'approaches', (1, 2, 3, 4)),
                ('source', 'source_cycle_full_width_proof', None),
                ('source', 'ordinary_complete_mouth_clearance', {}),
                ('source', 'one_sided_source_preparation', True),
                ('source', 'finite_scope_source_proof', True)):
            group = fixture()
            setattr(group if target == 'group' else group.physical_layout, attr, value)
            self.assertFalse(layout._short_prefix_disk(group, .7), attr)

    def test_selection_keeps_compact_priority_and_existing_retries(self):
        group = fixture()
        with patch.object(angular_fans, 'eligible', return_value=False), \
                patch.object(compact_quad_charts, 'fan_eligible', return_value=False) as fan, \
                patch.object(layout, '_disk_alternative', return_value=(contact_disk_steps,)):
            self.assertEqual(layout.early_candidates(group, .7, None, compact=True),
                             (layout.split_prefix_steps, contact_disk_steps))
            self.assertEqual(layout.early_candidates(group, .7, None), ())
            self.assertEqual(layout.early_candidates(group, .7, None, compact=True, source_heights=False), ())
            fan.return_value = True
            self.assertEqual(layout.early_candidates(group, .7, None, compact=True),
                             (compact_quad_charts.compact_fan_steps, layout.split_prefix_steps))

    def test_trial_skips_unsplit_rims_and_fits_only_one_axis(self):
        trial = prefix._SplitTrial()
        scope = Record(candidates=lambda: ((4,), (3,), (2,), (4, 3, 2)))
        axes = trial.axes(scope, 1)
        self.assertEqual(next(axes), (4,))
        with self.assertRaises(QuadChartGradingError):
            trial.reserve(Record(rims=(1,)))
        self.assertEqual(next(axes), (3,))
        trial.reserve(Record(rims=(1, 2)))
        self.assertEqual(list(axes), [])
        with self.assertRaises(QuadChartGradingError):
            trial.reserve(Record(rims=(1, 2)))
        self.assertEqual(list(prefix._SplitTrial().axes(scope, 2)), [])
        self.assertEqual(list(prefix._SplitTrial().axes(scope, 1)), [(4,), (3,), (2,)])

    def test_one_ring_publication_margin_is_scoped_to_assembled_cells(self):
        # A three-centimetre patch far from the origin. First pass meets
        # double precision limits but float32 storage exceeds the ratio cap.
        xy = np.array([[-1531.4241233010412, 173.52167737579217],
                       [-1531.4325643367213, 173.54048064311752],
                       [-1531.4505484017761, 173.54694130787803],
                       [-1531.4515414449997, 173.54442321944322]])
        def build(assembled):
            return collars._collar_steps(xy, PatternLibrary(), 32, xy.mean(axis=0),
                                         sparse=False, assembled=assembled)
        for enabled, assembled in ((False, True), (True, False)):
            trial = collars.CollarTrial(recheck_assembled=enabled)
            with self.assertRaises(ValueError):
                drain_steps(trial.run_steps(lambda: build(assembled), retry=False))
            self.assertIsNone(collars._trial.get())
        trial = collars.CollarTrial(recheck_assembled=True)
        mesh, details = drain_steps(trial.run_steps(lambda: build(True), retry=False))
        self.assertIsNone(collars._trial.get())
        self.assertEqual(trial.attempts, 1)
        self.assertEqual(details['radial_collars'], 1)
        self.assertLessEqual(len(mesh.quads), 16)
        np.testing.assert_array_equal(mesh.xyz[:4, :2], xy)
        for name in ('quality', 'stored_quality'):
            self.assertLessEqual(details[name]['maximum_edge_ratio'], 8.)
            self.assertGreaterEqual(details[name]['minimum_corner_sine'], .03)

    def test_probe_uses_first_seed_cost_only(self):
        def grid(count, bad):
            points = np.tile([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], (count, 1, 1))
            points[:bad, :, 0] *= 9.
            return Record(xyz=points.reshape(-1, 3), quads=np.arange(count * 4).reshape(-1, 4))

        for count, bad, expected in ((2047, 2047, False), (2048, 682, False),
                                     (2048, 683, True), (4200, 0, False)):
            probe = layout.PrefixFitProbe()
            self.assertEqual(probe.costly(grid(count, bad)), expected)
            self.assertFalse(probe.costly(grid(4096, 4096)))
            self.assertEqual(probe.cells, count)

    def test_failure_after_height_fit_resumes_the_original_seed(self):
        group = fixture()
        context = Record(network=Record(settings=Settings()))
        site, = group.members
        calls = []

        def attempt(ctx, owner, current, source_heights, policy, *, fit_probe=None):
            calls.append(policy)
            self.assertEqual(collars._trial.get().recheck_assembled, policy is layout.split_prefix_steps)
            yield
            if policy:
                raise ValueError('late grade rejection')
            trial = collars._trial.get()
            yield fit_probe
            self.assertIs(collars._trial.get(), trial)
            calls.append('resumed')
            return Record(pavement=Record(metadata={}))

        product = ownership.CompoundProduct
        with patch.object(ownership, 'early_policy', return_value=None), \
                patch.object(ownership, 'early_candidates', return_value=(layout.split_prefix_steps,)), \
                patch.object(product, '_attempt_steps', side_effect=attempt):
            result = product.build(context, site, group, source_heights=True)
        self.assertEqual(calls, [None, layout.split_prefix_steps, 'resumed'])
        self.assertEqual(result.pavement.metadata['early_subdivision_rejection'], 'late grade rejection')

    def test_cancellation_and_success_close_the_suspended_primary(self):
        product = ownership.CompoundProduct
        group = fixture()
        closed = []

        def attempt(ctx, owner, current, source_heights, policy, *, fit_probe=None):
            trial = collars._trial.get()
            try:
                if policy is None:
                    yield fit_probe
                    self.fail('unexpected replay')
                yield
                return Record(pavement=Record(metadata={}))
            finally:
                self.assertIs(collars._trial.get(), trial)
                closed.append(policy)

        with patch.object(product, '_attempt_steps', side_effect=attempt):
            for cancel in (True, False):
                probe = layout.PrefixFitProbe()
                steps = product._probed_steps(None, group.members[0], group, None, probe, [])
                self.assertIsNone(next(steps))
                self.assertIsNone(next(steps))
                self.assertIsNone(collars._trial.get())
                if cancel:
                    steps.close()
                else:
                    drain_steps(steps)
                self.assertEqual(probe.accepted, not cancel)
                self.assertEqual(closed, [layout.split_prefix_steps, None])
                self.assertIsNone(collars._trial.get())
                closed.clear()


if __name__ == '__main__':
    unittest.main()
