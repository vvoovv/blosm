"""Ordinary ownership, native curb and single-region differential checks."""
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from _python_street_fixtures import ownership_fixture_networks
from profile_street_quad_layout import measure_network
from test_python_street_boundary_jet_pieces import OneSided, boundary
from tested_python_streets import model, native_curb_rules, ownership, regions
from tested_python_streets.surface_fields import BoundaryJetField


def decline(*args):
    yield
    return None


class OrdinaryConstructionTests(unittest.TestCase):
    def test_lead_exposure_ends_at_furthest_contact(self):
        from types import SimpleNamespace
        from tested_python_streets.consumed_profiles import _visible_lead

        # A two-metre lead starts three metres into a ten-metre boundary.
        # Only the last quarter metre lies beyond the other tangent.
        for stations in ((3.25, 4.25, 5.25), (5.25, 4.25, 3.25)):
            def exposed(a, b):
                return _visible_lead(SimpleNamespace(first=a, last=b), 10., 3., 5.,
                                     (0., 1., 2.), stations, 5.)
            self.assertFalse(exposed(.1, .3))
            self.assertFalse(exposed(.5, .8))
            if stations[0] < stations[-1]:
                self.assertFalse(exposed(.475, .6))
                self.assertTrue(exposed(.474, .6))
            else:
                self.assertFalse(exposed(.2, .325))
                self.assertTrue(exposed(.2, .326))

    def test_collapsed_chord_is_rejected(self):
        from types import SimpleNamespace
        with self.assertRaisesRegex(ValueError, 'physical chord'):
            native_curb_rules._SourceRule(SimpleNamespace(length=1.), 0., 1., 0., 0., 0., 0.,
                                          points=np.array([[0., 0.], [1.e-11, 0.]]))

    def test_native_and_general_paths_agree(self):
        from dataclasses import replace
        from tested_python_streets.updates import drain_steps

        accepted = []
        direct = native_curb_rules.attempt_steps

        def observe(*args):
            result = yield from direct(*args)
            if result is not None:
                accepted.append((bool(args[5]), result.hole))
                if result.hole:
                    # The ordinary closed island qualifies only at one level.
                    resolver = native_curb_rules.NativeCurbRules
                    original = resolver._boundary_rule

                    def mixed(self, *params):
                        rule = original(self, *params)
                        rule.z1 += .001
                        return rule

                    with patch.object(resolver, '_boundary_rule', mixed):
                        self.assertIsNone(drain_steps(direct(*args)))
                elif args[5]:
                    # A port substitution must still pass native rule admission.
                    data = args[3]
                    rules = list(data.rules)
                    rules[data.ports[0].vertices[0]] = object()
                    alternate = replace(data, rules=tuple(rules))
                    self.assertIsNone(drain_steps(direct(*args[:3], alternate, *args[4:])))
            return result

        for network in ownership_fixture_networks(model):
            with self.subTest(network=network.uuid):
                with patch.object(native_curb_rules, 'attempt_steps', observe), patch.object(
                        ownership, 'plain_steps', wraps=ownership.plain_steps) as ordinary:
                    fast = measure_network(network, cooperative=True)
                self.assertTrue(ordinary.called)
                with patch.object(native_curb_rules, 'attempt_steps', decline), patch.object(
                        ownership, 'plain_steps', decline), patch.object(regions, '_simple_rim', return_value=None):
                    original = measure_network(network)
                for key in ('parts', 'attempts', 'unchanged_update_rebuilt', 'scaled_trials'):
                    self.assertEqual(fast[key], original[key])
        self.assertTrue(accepted)
        self.assertIn((True, False), accepted)
        self.assertIn((False, True), accepted)

    def test_single_region_order_and_crossing(self):
        for size in (24, 127, 256, 1024):
            t = np.linspace(0., 2.*np.pi, size, endpoint=False)
            xy = np.column_stack((np.cos(t), np.sin(t)))
            owner = model.Key('intersection', 10)
            region = regions.Region(owner, xy.copy())
            fast = regions._simple_rim(region, 1e-7)
            self.assertIsNotNone(fast)
            with patch.object(regions, '_simple_rim', return_value=None):
                ordinary, = regions.RegionUnion().build((region,))
            self.assertEqual(fast.spans, ordinary.spans)
            self.assertEqual(fast.xy.tobytes(), ordinary.xy.tobytes())
            xy[[1, 2]] = xy[[2, 1]]
            crossed = regions.Region(owner, xy)
            self.assertIsNone(regions._simple_rim(crossed, 1e-7))
            with self.assertRaisesRegex(ValueError, 'intersect|touch'):
                regions.RegionUnion().build((crossed,))

    def test_strided_knot_queries_match_contiguous(self):
        field = BoundaryJetField((boundary(OneSided()),))
        t = np.array([[0., .3, .7, 1.], [.5, 0., 1., .7], [.8, .2, .4, .9]])
        expected = field._projected_jets(t)
        for view in (np.asfortranarray(t), np.repeat(t, 2, axis=1)[:, ::2]):
            self.assertFalse(view.flags.c_contiguous)
            np.testing.assert_array_equal(field._projected_jets(view), expected)
        self.assertAlmostEqual(expected[1, 0, 2], .07)

    def test_incomplete_port_rejects_before_width_proof(self):
        from types import SimpleNamespace as Record
        from tested_python_streets.updates import drain_steps
        context = Record(network=Record(bundles=()))
        group = Record(members=(1,), physical_layout=None, claims=(1,), loops=())
        with patch.object(ownership, 'incomplete_ports', return_value=True):
            self.assertFalse(drain_steps(ownership.plain_steps(context, (), {1: None}, (group,))))
