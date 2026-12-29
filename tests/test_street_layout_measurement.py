"""Regression checks for the optional cold layout benchmark instrumentation."""
import json
import unittest
from unittest.mock import patch

import profile_street_quad_layout as layout
from _python_street_fixtures import short_junction_pair
from street_execution_diagnostics import ExecutionDiagnostics
from tested_python_streets import model
from tested_python_streets.backend import PythonMeshBackend


class LayoutMeasurementTests(unittest.TestCase):
    def test_control_paths_are_distinct_and_restore_production(self):
        from contextlib import ExitStack
        from test_python_street_source_exterior_sampling import fixture
        from tested_python_streets import ownership, source_exterior_sampling

        group, _ = fixture()
        original = ownership.early_candidates
        for variant in ('reference', 'sparse', 'direct', 'compact'):
            with ExitStack() as stack:
                layout._layout_control(stack, ownership, variant)
                choose = ownership.early_candidates
                self.assertEqual(choose(group, .7, None, compact=True),
                                 (source_exterior_sampling.contact_disk_steps,) if variant == 'compact' else ())
                if variant == 'compact':
                    self.assertIs(choose, original)
                else:
                    old = lambda: None
                    self.assertEqual(choose(group, .7, old, compact=True),
                                     () if variant == 'reference' else (old,))
            self.assertIs(ownership.early_candidates, original)

    def test_default_and_explicit_compact_match(self):
        network = short_junction_pair(model)
        default = layout.measure_network(network)
        self.assertTrue(default['compact'])
        self.assertFalse(default['sparse'] or default['reference'])
        self.assertEqual(default['parts'], layout.measure_network(network, compact=True)['parts'])
        with self.assertRaises(ValueError):
            layout.measure_network(network, sparse=True, reference=True)

    def test_schedules_exclude_probes_and_preserve_mesh(self):
        network = short_junction_pair(model)
        options = dict(compact=True, scaled_rim=True)
        reference = layout.measure_network(network, **options)
        self.assertNotIn('execution', reference)
        for cooperative in (False, True):
            with patch.object(ExecutionDiagnostics, 'save', side_effect=AssertionError('unexpected disk write')):
                result = layout.measure_network(network, cooperative=cooperative, calibrate=True, **options)
            json.dumps(result, allow_nan=False)
            for name in ('parts', 'attempts', 'scaled_trials', 'unchanged_update_rebuilt', 'input_sha256'):
                self.assertEqual(reference[name], result[name])
            timing = result['execution']
            self.assertEqual([x['label'] for x in timing['calibrations']], [
                'Building compound_plan:0', 'Finished compound_plan:0',
                'Building junction_surface:1', 'Finished junction_surface:2'])
            self.assertGreater(timing['probe_seconds'], 0.)
            self.assertGreaterEqual(timing['wall_seconds'] + .00001,
                                    result['fresh_seconds'] + timing['probe_seconds'])

    def test_probe_failure_closes_producer_before_policy_restore(self):
        events = []
        network = short_junction_pair(model)
        original = PythonMeshBackend.prepare_steps

        def observe(*args, **kwargs):
            try:
                return (yield from original(*args, **kwargs))
            finally:
                events.append('closed')

        class Request:
            status = 'active'

            def __enter__(self):
                events.append('requested')
                return self

            def __exit__(self, *exc):
                events.append('restored')

        with patch.object(layout, '_performance_request', return_value=Request()), \
                patch.object(PythonMeshBackend, 'prepare_steps', observe), \
                patch.object(ExecutionDiagnostics, 'calibrate', side_effect=RuntimeError('test interruption')):
            with self.assertRaisesRegex(RuntimeError, 'test interruption'):
                layout.measure_network(network, calibrate=True, performance_request=True)
        self.assertEqual(events, ['requested', 'closed', 'restored'])
