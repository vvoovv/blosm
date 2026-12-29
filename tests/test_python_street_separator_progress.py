import unittest

import numpy as np
import _python_street_package
from test_python_street_decomposition import U
from test_python_street_separator_surfaces import rectangle
from tested_python_streets.decomposition import VisibilitySplitter
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.separator_surfaces import FixedRimSeparator, _chart_steps
from tested_python_streets.updates import drain_steps


class SeparatorProgressTests(unittest.TestCase):
    def test_subclass_chart_keeps_its_own_shape_checks(self):
        events = []

        class Resumable:
            def build(self, boundary):
                return drain_steps(self.build_steps(boundary))

            def build_steps(self, boundary):
                events.append('base')
                yield None
                return boundary

        class Specialized(Resumable):
            def build(self, boundary):
                events.append('specialized')
                raise ValueError('Specialized chart rejected this boundary')

        boundary = rectangle()[:, :2]
        self.assertIs(drain_steps(_chart_steps(Resumable(), boundary)), boundary)
        with self.assertRaisesRegex(ValueError, 'Specialized chart rejected'):
            drain_steps(_chart_steps(Specialized(), boundary))
        self.assertEqual(events, ['base', 'specialized'])

    def test_cancel_during_visibility_search_and_retry_from_the_original_rim(self):
        polygon = U.copy()
        work = VisibilitySplitter().split_steps(polygon)
        for _ in range(3):
            self.assertIsNone(next(work))
        work.close()
        np.testing.assert_array_equal(polygon, U)
        cuts = drain_steps(VisibilitySplitter().split_steps(polygon))
        self.assertTrue(cuts)
        self.assertEqual(cuts, VisibilitySplitter().split(U))

    def test_cancel_and_retry_the_fixed_rim_build(self):
        boundary = rectangle()
        original = boundary.copy()
        settings = dict(datum=0., height=.8, exaggeration=10.)
        builder = FixedRimSeparator(PatternLibrary(), spacing=.7)
        pending = builder.build_steps(boundary, **settings)
        self.assertIsNone(next(pending))
        pending.close()
        np.testing.assert_array_equal(boundary, original)
        actual = drain_steps(builder.build_steps(boundary, **settings))
        expected = FixedRimSeparator(PatternLibrary(), spacing=.7).build(original, **settings)
        np.testing.assert_array_equal(actual.mesh.xyz, expected.mesh.xyz)
        np.testing.assert_array_equal(actual.mesh.quads, expected.mesh.quads)
        self.assertEqual(actual.metadata, expected.metadata)
