"""Deferred rim fitting and certified island selection in the product path."""
from types import SimpleNamespace as Record
from unittest.mock import patch
import unittest

import numpy as np
import _python_street_package
from tested_python_streets import direct_quad_layout as layout, island_quad_charts as islands
from tested_python_streets import ownership, cycle_dimensional_retry as widths
from tested_python_streets.model import Settings
from tested_python_streets.updates import drain_steps
from test_python_street_piecewise_curb_sampling import ordinary_group


def island(scale=1., ratio=9.):
    def circle(radius, n, hole):
        t = np.linspace(0., 2.*np.pi, n, endpoint=False)
        return Record(hole=hole, xy=scale*radius*np.column_stack((np.cos(t), -np.sin(t) if hole else np.sin(t))))
    return Record(loops=(circle(ratio, 128, False), circle(1., 128, True)), members=(1, 2),
                  physical_layout=Record(source_cycle_full_width_proof=True),
                  claims=(Record(section_id=7),))


class EarlyRimTests(unittest.TestCase):
    def test_one_large_sampling_offer_only(self):
        for size in (1023, 1024, 2234):
            probe = layout.CurbSamplingProbe()
            sampled = Record(loops=[Record(xy=range(size))])
            self.assertEqual(probe.costly_rim(sampled), size >= 1024)
            self.assertFalse(probe.costly_rim(sampled))
            self.assertEqual(probe.samples, size)

    def test_ordinary_only_and_resume_after_product_rejection(self):
        group, _ = ordinary_group()
        self.assertTrue(layout.CurbSamplingProbe.eligible(group))
        for attr, value in (('claims', (1,)), ('physical_layout', object()),
                            ('members', (1, 2)), ('footprints', ()), ('loops', (Record(hole=True),))):
            self.assertFalse(layout.CurbSamplingProbe.eligible(Record(**dict(vars(group), **{attr:value}))))
        product = ownership.CompoundProduct
        events = []
        def attempt(ctx, owner, current, source_heights, policy, *, fit_probe=None):
            if policy is not None:
                events.append(policy.__name__)
                yield
                raise ValueError('rejected at final entrance')
            events.append('sampled')
            try:
                yield fit_probe
                events.append('continued')
                return Record(pavement=Record(metadata={}))
            finally:
                events.append('closed')
        with patch.object(product, '_attempt_steps', side_effect=attempt):
            context = Record(network=Record(settings=Settings()))
            steps = product.build_steps(context, group.members[0], group, source_heights=True)
            self.assertIsNone(next(steps))
            self.assertIsNone(next(steps))
            result = drain_steps(steps)
            self.assertEqual(events, ['sampled','piecewise_reflex_steps','continued','closed'])
            self.assertEqual(result.pavement.metadata['early_subdivision_rejection'], 'rejected at final entrance')
            events.clear()
            steps = product.build_steps(context, group.members[0], group, source_heights=True)
            next(steps)
            next(steps)
            steps.close()
            self.assertEqual(events, ['sampled','piecewise_reflex_steps','closed'])

    def test_island_cost_signal_is_scale_invariant_and_respects_authority(self):
        for scale in (.01, 1., 100.):
            self.assertTrue(islands.dense_inner_rim(island(scale)))
            self.assertFalse(islands.dense_inner_rim(island(scale, 7.9)))
        for flag in ('native_original_circle_fillets', 'extended_source_pool',
                     'finite_scope_source_proof', 'one_sided_source_preparation',
                     'ordinary_source_pool_closures'):
            group = island()
            setattr(group.physical_layout, flag, True)
            self.assertFalse(islands.dense_inner_rim(group))
        group = island()
        group.loops[1].xy[0] = group.loops[1].xy[1]
        self.assertFalse(islands.dense_inner_rim(group))
        group = island()
        group.claims = ()
        self.assertFalse(islands.dense_inner_rim(group))
        group = island()
        group.physical_layout.source_cycle_full_width_proof = None
        self.assertFalse(islands.dense_inner_rim(group))

    def test_failed_original_width_is_fatal_before_island_trial(self):
        group = island()
        context = Record(network=Record(settings=Settings()))
        def reject(ctx, source, sections):
            self.assertEqual(sections, {7})
            yield
            raise ValueError('unproved original source')
        with patch.object(ownership, 'early_policy', return_value=None), \
                patch.object(ownership, 'early_candidates', return_value=(islands.inner_rim_steps,)), \
                patch.object(widths, 'certify_layout_steps', reject), \
                patch.object(ownership.CompoundProduct, '_attempt_steps') as attempt:
            with self.assertRaisesRegex(ValueError, 'unproved original'):
                ownership.CompoundProduct.build(context, 1, group, source_heights=True)
            attempt.assert_not_called()


if __name__ == '__main__':
    unittest.main()
