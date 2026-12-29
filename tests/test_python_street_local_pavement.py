"""Reversible ordinary pavement trials and pinned physical boundaries."""
import unittest
from types import SimpleNamespace as Record
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets.local_pavement import PavementTrial
from tested_python_streets.direct_quad_layout import CurbSamplingProbe
from tested_python_streets.mesh import Mesh
from tested_python_streets.ownership import CompoundProduct
from tested_python_streets.partition import CompoundQuadChart
from tested_python_streets.updates import drain_steps


def grid():
    ids = np.arange(49**2).reshape(49, 49)
    y, x = np.indices(ids.shape)
    rim = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]
    xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(ids.size)))
    faces = ids[:-1, :-1].reshape(-1, 1) + [0, 1, 50, 49]
    return Mesh(xyz, faces, 'pavement', {0: rim})


class LocalPavementTests(unittest.TestCase):
    def test_pins_and_preserves_input(self):
        trial = PavementTrial()
        mesh = grid()
        mesh.xyz[1200, 0] += .93
        original = mesh.xyz.copy()
        result = drain_steps(trial.correct_steps(CompoundQuadChart(None), mesh))
        self.assertEqual(trial.accepted, 1)
        np.testing.assert_array_equal(original, mesh.xyz)
        rim = mesh.seams[0]
        np.testing.assert_array_equal(original[rim], result.xyz[rim])

    def test_scope_and_budget(self):
        class Special(CompoundQuadChart):
            pass
        trial = PavementTrial()
        mesh = grid()
        chart = CompoundQuadChart(None)
        self.assertFalse(trial.eligible(Special(None), mesh))
        self.assertFalse(trial.eligible(CompoundQuadChart(None, four_sided=True), mesh))
        with patch.object(trial, '_repair_steps', side_effect=ValueError('declined')) as repair:
            for _ in range(6):
                self.assertIsNone(drain_steps(trial.correct_steps(chart, mesh)))
            self.assertEqual(repair.call_count, 4)
        self.assertEqual(trial.accepted, 0)

    def test_late_rejection_and_cancellation(self):
        for cancel in (False, True):
            layout = Record(source_cycle_full_width_proof='original')
            group = Record(physical_layout=layout)

            def product(*args, pavement_trial=None, fit_probe=None):
                self.assertEqual(layout.source_cycle_full_width_proof, 'original')
                if pavement_trial is not None:
                    pavement_trial.accepted = pavement_trial.attempts = 1
                    layout.source_cycle_full_width_proof = 'graded'
                    yield
                    raise ValueError('publication rejected')
                return Record(pavement=Record(metadata={}))

            with patch.object(CompoundProduct, '_product_steps', side_effect=product) as build:
                steps = CompoundProduct._attempt_steps(None, None, group, True, None)
                next(steps)
                if cancel:
                    steps.close()
                else:
                    result = drain_steps(steps)
                    self.assertTrue(result.pavement.metadata['local_pavement_trial']['replayed'])
                self.assertEqual(build.call_count, 1 if cancel else 2)
                self.assertEqual(layout.source_cycle_full_width_proof, 'original')

    def test_replay_does_not_repeat_the_curb_offer(self):
        probe = CurbSamplingProbe()
        sampled = Record(loops=[Record(xy=range(1100))])

        def product(*args, fit_probe, pavement_trial=None):
            self.assertIs(fit_probe, probe)
            if fit_probe.costly_rim(sampled):
                yield probe
            if pavement_trial is not None:
                pavement_trial.accepted = pavement_trial.attempts = 1
                raise ValueError('height rejection')
            return Record(pavement=Record(metadata={}))

        with patch.object(CompoundProduct, '_product_steps', side_effect=product):
            steps = CompoundProduct._attempt_steps(None, None, Record(physical_layout=None),
                                                   True, None, fit_probe=probe)
            self.assertEqual(list(steps), [probe, None])

    def test_no_retry_without_a_qualified_trial(self):
        with patch.object(CompoundProduct, '_product_steps', side_effect=ValueError('source')) as build:
            with self.assertRaisesRegex(ValueError, 'source'):
                drain_steps(CompoundProduct._attempt_steps(None, None, Record(physical_layout=Record()), True, None))
            self.assertEqual(build.call_count, 1)
