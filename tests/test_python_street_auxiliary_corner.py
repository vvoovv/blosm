"""Signed auxiliary lead transitions retain the native part of a mixed chord."""
from types import SimpleNamespace as Record
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import auxiliary_corner as aux
from tested_python_streets.conditions import CurbEdge
from tested_python_streets.model import Key
from tested_python_streets.source_curb_conditions import _SourceRule
from tested_python_streets.source_offset_rules import SourceCurvePieces, SourceOffsetRule
from tested_python_streets.updates import drain_steps


def chain(high, keep, station=-5., *, cap=None, reports=None, foreign=False):
    # Isolate station selection from the production layout authentication.
    arms = [Record(), Record()]
    arms[high].profile = Record(half=1, rise=.08, value=lambda side: .08, derivative=lambda side: 0.)
    contacts = [1., 1.]
    contacts[high] = station
    curve = Record(corner=Record(first=arms[0], second=arms[1], stations=contacts))
    def lead(side, first, last):
        rule = object.__new__(SourceOffsetRule)
        rule.native = True
        rule._breaks = ()
        rule.sample_piece = lambda t, a, b: rule.sample(a+t*(b-a))
        rule.q = 2*side-1
        rule.curve = Record(approach=arms[side])
        rule._stations = lambda t: first+t*(last-first)
        rule.sample = lambda t: (np.asarray(t)*0.+(.08 if side == high else 0.), np.zeros(np.shape(t)+(2,)))
        return rule
    low = lead(1-high, 1., 2.)
    native = lead(1-high, 1., 2.)
    plateau = lead(high, *([station, station+2.] if high else [station+2., station]))
    arc = object.__new__(_SourceRule)
    arc.source_anchor = False
    arc.phase = (keep, 1.) if high else (0., 1.-keep)
    raw = [arc, plateau, low] if high else [arc, low, plateau]
    resolver = Record(maximum_slope=.1, derived_rule=lambda *args: native)
    labels = [Record(index=0, kind='curb', first=0., last=1.)]*3
    points = np.array([[0., 0.], [.5, 0.], [2.5 if high else -2., 0.]])
    baseline = [CurbEdge(0., .08, 0., 0., .5, 0., .5, (1., 0.)), None, None]
    if cap is not None:
        from tested_python_streets import original_pair as pair
        owner = Key('intersection', 7)
        spans = [Record(owner=owner) for _ in raw]
        if foreign:
            spans[1].owner = Key('intersection', 8)
        arm = arms[high]
        arm.profile.datum = 0.
        arm.source, arm.end = Record(id=5), 0
        curve.lengths, curve.length = [0., 0., 0.], 2.
        curve.leads = [None, None]
        distance = np.linspace(0., 2., 5)
        curve.leads[high] = (arm, station+(distance if high else distance[::-1]), distance, 0.)
        resolver.context = Record(network=Record(settings=Record(spacing=.7)))
        resolver.derived_rule = lambda *args: plateau
        domain = Record(maximum_station=cap, mouth_station=3., native_interval=lambda a,b: (a,b))
        with patch.object(aux, '_original_curve', return_value=None), \
                patch.object(pair, 'local_curve', return_value=curve), \
                patch.object(pair, 'native_domain', return_value=domain):
            return drain_steps(aux.auxiliary_steps(resolver, spans, labels, raw, points, [0],
                                                   baseline, reports=reports))
    with patch.object(aux, '_original_curve', return_value=curve):
        return drain_steps(aux.auxiliary_steps(resolver, [None]*3, labels, raw, points, [0], baseline))


class AuxiliaryCornerTests(unittest.TestCase):
    def test_positive_knots_keep_both_native_tails(self):
        for high in (0, 1):
            reports = []
            result = chain(high, 0., .125, cap=1.75, reports=reports)
            self.assertEqual(reports[0]['outward_interval'], (.125, 1.625))
            edge = result[1 if high else 2]
            self.assertIsInstance(edge, SourceCurvePieces)
            h, gradient = edge.sample(np.array([.8, .9, 1.]) if high else np.array([0., .1, .2]))
            np.testing.assert_array_equal(h, .08)
            np.testing.assert_array_equal(gradient, 0.)

    def test_positive_knot_exhaustion_and_foreign_flank(self):
        for high in (0, 1):
            for cap, foreign in ((1., False), (2., True)):
                reports = []
                self.assertIsNone(chain(high, 0., .125, cap=cap, reports=reports, foreign=foreign))
                self.assertEqual(reports, [])

    def test_mirrored_contact_and_wrap(self):
        for high in (0, 1):
            result = chain(high, 0.)
            self.assertEqual(set(result), {0, 1 if high else 2})
            self.assertIsInstance(result[0], CurbEdge)
            self.assertAlmostEqual(result[0].length, 2.5)

    def test_mixed_edge_keeps_native_interval(self):
        for high in (0, 1):
            edge = chain(high, .25)[0]
            self.assertIsInstance(edge, SourceCurvePieces)
            t = np.linspace(0., .24, 7)
            h, gradient = edge.sample(t if high else 1.-t)
            np.testing.assert_array_equal(h, 0.)
            np.testing.assert_array_equal(gradient, 0.)
            self.assertAlmostEqual(edge.records[high][2].length, 2.375)

    def test_no_extension_across_zero(self):
        for high in (0, 1):
            self.assertIsNone(chain(high, .25, station=-1.))

    def test_missing_clearance_and_shared_owner_decline(self):
        owner = Key('intersection', 7)
        group = Record(members=(owner,), claims=(), footprints=(None,), physical_layout=Record(),
                       loops=(Record(hole=False),))
        resolver = Record(group=group, sources={owner: Record(layout=Record())})
        spans = [Record(owner=owner)]
        self.assertIsNone(aux._original_curve(resolver, spans, [], 0))
        group.members += (Key('intersection', 8),)
        self.assertIsNone(aux._original_curve(resolver, spans, [], 0))
