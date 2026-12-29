"""Eligibility and fallback for compact disks with uneven boundaries."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from test_python_street_source_exterior_sampling import fixture
from tested_python_streets import ownership, source_exterior_sampling as sampling
from tested_python_streets.direct_quad_layout import early_candidates
from tested_python_streets.model import Settings
from tested_python_streets.one_sided_charts import existing_disk_steps, limited_disk_steps
from tested_python_streets.updates import drain_steps


class EarlyLayouts(unittest.TestCase):
    def test_only_compact_source_disks_without_prior_policy(self):
        for angle in (0., .713):
            group, _ = fixture(False, angle, (1200., -1800.))
            choose = lambda **kw: early_candidates(group, .7, None, **kw)
            self.assertEqual(choose(), ())
            self.assertEqual(choose(compact=True, source_heights=False), ())
            self.assertEqual(choose(compact=True), (sampling.contact_disk_steps,))
            self.assertEqual(early_candidates(group, .7, existing_disk_steps, compact=True),
                             (existing_disk_steps,))
            self.assertFalse(sampling.steep_contact(replace(group, claims=())))
            group.physical_layout.source_rim_normalization = ('already normalized',)
            self.assertFalse(sampling.steep_contact(group))

    def test_jump_must_adjoin_the_actual_contact_and_exceed_64(self):
        # Binary fractions keep the 64:1 threshold exact.
        xy = np.array([[0., 0.], [1., 0.], [1., 64.], [512., 64.], [512., -64.], [0., -64.]]) / 256.
        group = SimpleNamespace(loops=[SimpleNamespace(xy=xy)])
        with patch.object(sampling, 'tiny_auxiliary_edges', return_value=[dict(boundary_segment=0)]):
            self.assertFalse(sampling.steep_contact(group))
            xy[-1, 1] -= .001
            self.assertTrue(sampling.steep_contact(group))
            xy[1] = xy[0]
            self.assertFalse(sampling.steep_contact(group))

    def test_limited_disk_precedes_existing_family_only_on_uneven_rim(self):
        group, _ = fixture()
        group.physical_layout.one_sided_source_preparation = True
        t = np.arange(8) * (np.pi / 4.)
        t = np.column_stack((t, t + .002)).ravel()
        xy = np.column_stack((np.cos(t), np.sin(t)))
        loop = replace(group.loops[0], xy=xy)
        group = replace(group, loops=(loop,))
        self.assertEqual(early_candidates(group, .7, None, compact=True),
                         (limited_disk_steps, existing_disk_steps))
        from tested_python_streets.direct_quad_layout import _disk_alternative
        hole = replace(loop, xy=xy[::-1] * .5)
        self.assertEqual(_disk_alternative(replace(group, loops=(loop, hole))), ())
        self.assertEqual(_disk_alternative(replace(group, loops=(replace(loop, xy=xy[::2]),))),
                         (limited_disk_steps,))
        group.physical_layout.provenance_rim_sampling = ('already sampled',)
        self.assertEqual(_disk_alternative(group), ())

    def setUp(self):
        self.group, _ = fixture()
        self.ctx = SimpleNamespace(network=SimpleNamespace(settings=Settings()))
        self.owner = self.group.members[0]

    def product(self):
        return ownership.CompoundProduct.build_steps(self.ctx, self.owner, self.group, source_heights=True)

    def test_original_failure_never_enters_candidate_handler(self):
        def proof(*args):
            yield
            raise ValueError('original width escaped')
        with patch.object(ownership, 'early_candidates', return_value=(sampling.contact_disk_steps,)), \
                patch('tested_python_streets.cycle_dimensional_retry.certify_layout_steps', proof), \
                patch.object(ownership.CompoundProduct, '_attempt_steps') as attempt:
            with self.assertRaisesRegex(ValueError, 'original width escaped'):
                drain_steps(self.product())
            attempt.assert_not_called()

    def test_late_product_failure_restores_ordinary_and_cancellation_does_not_retry(self):
        calls = []
        def attempt(context, owner, group, source_heights, policy):
            calls.append(policy)
            yield
            if policy is limited_disk_steps:
                raise ValueError('collar rejected')
            if policy:
                raise ValueError('attachment rejected')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))
        with patch.object(ownership, 'early_candidates', return_value=(limited_disk_steps, existing_disk_steps)), \
                patch.object(ownership.CompoundProduct, '_attempt_steps', side_effect=attempt):
            steps = self.product()
            next(steps)
            steps.close()
            self.assertEqual(calls, [limited_disk_steps])
            calls.clear()
            result = drain_steps(self.product())
            self.assertEqual(calls, [limited_disk_steps, existing_disk_steps, None])
            self.assertEqual([r['policy'] for r in result.pavement.metadata['early_subdivision_failures']],
                             ['limited_disk_steps', 'existing_disk_steps'])
            self.assertEqual(result.pavement.metadata['early_subdivision_rejection'], 'attachment rejected')


if __name__ == '__main__':
    unittest.main()
