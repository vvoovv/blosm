"""Regression for published curbs at staggered ends of an authored Bundle."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets.bundle_compounds import Terminal
from tested_python_streets.model import End, Key
from tested_python_streets.ownership import PLAN
from tested_python_streets.staggered_separator_caps import build, paired_cut, paired_members
from tested_python_streets.bundles import Member


class StaggeredSeparatorCapTests(unittest.TestCase):
    def test_paired_extent_follows_the_moving_mouth_in_both_directions(self):
        long = np.array([(0., y, .08) for y in range(7)])
        for y, expected in ((3.4, 3), (4.1, 4)):
            short = np.array([(4., 0., .08), (4., y, .08)])
            for end in (0, 1):
                banks = (long, short) if end else (short[::-1], long[::-1])
                members = tuple(Member((), bank, ()) for bank in banks)
                cap = paired_cut(banks, end, end, np.array([5., y]), np.array([0., -1.]), .7)
                caps = [None, None]
                caps[end] = cap
                cropped = paired_members(members, caps)
                np.testing.assert_array_equal(cropped[1-end].rim[::1 if end else -1], long[:expected+1])
                self.assertEqual(len(members[1-end].rim), 7)
                self.assertIs(cropped[end], members[end])

    def test_paired_cut_rejects_repeated_crossing_and_wrong_side(self):
        short = np.array([(4., 0., .08), (4., 3., .08)])
        for ys, x in (((0, 2, 4, 2, 5), 5.), ((0, 2, 4), 3.)):
            long = np.array([(0., y, .08) for y in ys])
            self.assertIsNone(paired_cut((long, short), 1, 1, np.array([x, 3.]), np.array([0., -1.]), .7))

    def setUp(self):
        ends = End(1, 0), End(2, 0)
        self.ends = ((1, 0), (2, 0))
        self.terminals = tuple(Terminal(e, Key('intersection', e.section_id), True) for e in ends)
        self.sites = {t.endpoint: SimpleNamespace(key=t.owner) for t in self.terminals}
        sections = {i: SimpleNamespace(scope_ends=(), selection_ends=()) for i in (1, 2)}
        context = type('Context', (dict,), {})
        self.context = context({PLAN: SimpleNamespace(owner=lambda key: None)})
        self.context.network = SimpleNamespace(section_index=sections, settings=SimpleNamespace(spacing=.7))
        for i, center in ((1, (-1., 0.)), (2, (5., 3.))):
            self.context[Key('path', i)] = SimpleNamespace(
                frame=lambda station, xy=np.array(center): (xy, np.array((0., 1.)), np.array((1., 0.))))
            self.context[Key('road', i)] = SimpleNamespace(metadata={})
        self.curves = [(np.array(((0., 0., .08), (0., -1., 0.))), (3, 1), 0.),
                       (np.array(((4., 3., .08), (3., .25, 0.), (3., -.5, 0.))), (4, 0), 1.)]

    def cap(self):
        expected = [curve[0] for curve, _, _ in self.curves]
        target = 'tested_python_streets.staggered_separator_caps.'
        with patch(target + 'endpoint_sites', return_value=self.sites), patch(
                target + 'separator_range', return_value=(0., 1.)):
            return build(self.context, self.terminals, self.ends, self.curves, expected)

    def test_closes_at_existing_curb_sample_before_next_mouth(self):
        cap = self.cap()
        self.assertIsNotNone(cap)
        np.testing.assert_array_equal(cap.first[0], self.curves[0][0][0])
        np.testing.assert_array_equal(cap.last, self.curves[1][0][:2][::-1])
        refined = cap.refine_connector()
        self.assertEqual(len(refined.middle), len(cap.middle) + 1)
        np.testing.assert_array_equal(refined.middle[[0, -1]], cap.middle[[0, -1]])
        np.testing.assert_array_equal(refined.last, cap.last)

    def test_rejects_connector_toward_carriageway(self):
        self.curves[1][0][1:, 0] = -2.
        self.assertIsNone(self.cap())

    def test_rejects_scope_boundary(self):
        self.context.network.section_index[1].scope_ends = (0,)
        self.assertIsNone(self.cap())
