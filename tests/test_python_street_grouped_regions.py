"""Ordered region predicates, bounded declines and cooperative cancellation."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets import regions
from tested_python_streets.grouped_regions import GroupedRegions
from tested_python_streets.region_rows import classify_rows, expand_ranges
from test_python_street_regions import box


class OrdinaryUnion(regions.RegionUnion):
    pass


class GroupedTests(unittest.TestCase):
    def compare(self, operands, **kwargs):
        expected = OrdinaryUnion(**kwargs).build(operands)
        actual = regions.RegionUnion(**kwargs).build(operands)
        self.assertEqual(len(expected), len(actual))
        for a, b in zip(expected, actual):
            self.assertEqual(a.xy.tobytes(), b.xy.tobytes())
            self.assertEqual(a.spans, b.spans)

    def test_streamed_axis_overlaps_match_exhaustive_boxes(self):
        # Both dimensions exceed the single expansion limit. Diagonal
        # clusters keep the actual two-axis overlap count small.
        from tested_python_streets.updates import drain_steps
        xy = np.indices((60, 60)).reshape(2, -1).T.astype(float)
        group = GroupedRegions((box(1, 0., 0., 1., 1.),), np.array([0, 4]),
                               [((0., 0.), (1., 1.))], 1e-7)
        low = np.vstack((xy, xy[::100]))
        first, second = drain_steps(group._pair_steps(low, low + .25))
        self.assertEqual(set(zip(first, second)), set(zip(range(0, 3600, 100), range(3600, 3636))))
        self.assertIsNone(drain_steps(group._pair_steps(low, low + 100.)))

    def test_curb_rejection_requires_a_lost_split_interval(self):
        from types import SimpleNamespace
        from tested_python_streets.cyclic_root_support import _missing_curb
        from tested_python_streets.updates import drain_steps
        original = box(1, 0., 0., 3., 2.)
        source = SimpleNamespace(region=original, segments=[
            SimpleNamespace(kind='curb' if i == 0 else 'other', first=0., last=1.) for i in range(4)])
        def trial(other):
            return drain_steps(regions.RegionUnion()._build_steps(
                (original, other), lambda g, intervals: _missing_curb(source, g, intervals),
                probe_region=original))
        self.assertIsNone(trial(box(2, 1., -1., 2., 1.)))
        self.assertTrue(trial(box(2, 1., 1., 2., 3.)))
        self.assertTrue(trial(box(2, 1., -1., 2., 0.)))
        with patch('tested_python_streets.region_rows.classify_rows', return_value=None):
            self.assertTrue(trial(box(2, 1., -1., 2., 1.)))
        with self.assertRaisesRegex(ValueError, 'owners must be distinct'):
            trial(original)

    def test_probe_matches_full_intervals_in_both_collinear_directions(self):
        from tested_python_streets.updates import drain_steps
        operands = (box(1, 0., 0., 3., 2.), box(2, 1., 0., 5., 1.),
                    box(3, 2., -1., 4., 3.))
        for owner, source in enumerate(operands):
            records = []
            def observe(group, intervals):
                records.append(intervals)
                return False
            union = regions.RegionUnion()
            result = drain_steps(union._build_steps(operands, observe, probe_region=source))
            self.assertTrue(result)
            partial, full = records
            take = full[0] // 4 == owner
            for part, all_rows in zip(partial, full):
                self.assertEqual(part.tobytes(), all_rows[take].tobytes())
            records.clear()
            def decline(group, rows):
                records.append(rows)
                return True
            self.assertIsNone(drain_steps(union._build_steps(
                operands, decline, probe_region=source)))
            self.assertEqual(len(records), 1)
            np.testing.assert_array_equal(records[0][0], partial[0])

    def test_closing_probe_preserves_operands_and_full_retry(self):
        operands = (box(1, 0., 0., 3., 2.), box(2, 1., -1., 2., 1.))
        observed = []
        steps = regions.RegionUnion()._build_steps(
            operands, lambda g, rows: observed.append(rows), probe_region=operands[1])
        for _ in steps:
            if observed:
                break
        steps.close()
        self.assertEqual(len(observed), 1)
        self.compare(operands)

    def test_sparse_classifier_exact_parity_and_ties(self):
        angles = np.arange(256) * np.pi / 128.
        circle = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        for offset in (0., -1e6):
            a = circle + offset
            b = np.roll(a, -1, axis=0)
            p = np.vstack((a, a + 1e-7, a - 1e-7, (a + b) / 2., [[offset, offset]]))
            actual = classify_rows(p, a, b, 1e-7)
            self.assertIsNotNone(actual)
            expected = regions._exhaustive_edges(p, a, b, 1e-7)
            for x, y in zip(actual, expected):
                np.testing.assert_array_equal(x, y)

    def test_candidate_limit_defers_without_truncating(self):
        self.assertIsNone(expand_ranges(np.zeros(50, int), np.full(50, 100000), 4096))
        a = np.zeros((256, 2))
        b = np.ones_like(a)
        points = np.full((256, 2), .5)
        self.assertIsNone(classify_rows(points, a, b, 1e-7))
        inside, edge = regions._classify_edges(points, a, b, 1e-7)
        self.assertFalse(inside.any())
        self.assertTrue((edge == 0).all())

    def test_bounded_leaf_fallback_reuses_split(self):
        operands = (box(1, 0, 0, 3, 3), box(2, 1, 1, 5, 5))
        with patch('tested_python_streets.grouped_regions.classify_rows', return_value=None):
            self.compare(operands)
        with patch('tested_python_streets.grouped_regions.expand_ranges', return_value=None):
            self.compare(operands)
        with patch.object(GroupedRegions, 'intervals', return_value=None):
            self.compare(operands)

    def test_cancel_before_grouping_and_rebuild(self):
        operands = (box(1, 0, 0, 3, 3), box(2, 1, 1, 5, 5))
        steps = regions.RegionUnion().build_steps(operands)
        next(steps)
        steps.close()
        self.compare(operands)

    def test_coincidence_across_many_chords_and_gaps(self):
        poly = np.vstack((np.stack((np.arange(100), np.zeros(100)), axis=1), [[99., 1.], [0., 1.]]))
        args = np.array([.1, 0.]), np.array([98.9, 0.])
        self.assertTrue(regions._coincident_interval(*args, poly, 1e-7))
        poly[50, 1] = 1e-4
        self.assertFalse(regions._coincident_interval(*args, poly, 1e-7))
