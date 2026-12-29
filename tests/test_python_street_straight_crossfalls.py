"""An exactly tangent curb can connect unequal full and half crossfalls."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
import _python_street_package
from _python_street_fixtures import height_fixture_networks
from tested_python_streets import model
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.compound_surfaces import CompoundSurfaceBuilder
from tested_python_streets.conditions import BoundaryConditions, CurbEdge
from tested_python_streets.junction_bank_transitions import (
    certify_body_domains, JunctionBankTransitionUnavailable)
from tested_python_streets.model import End, Key, Section
from tested_python_streets.paths import Path
from tested_python_streets.profiles import Crown
from tested_python_streets.source_bank_reconciliation import (
    BankOrigin, NativeBankWitness, SourceBankDiscovery)
from tested_python_streets.updates import BuildContext


class StraightCrossfallTests(unittest.TestCase):
    def pair(self, ends=(0, 0), mode=3, turn=0., gap=0., **changes):
        site = Key('intersection', 7)
        paths, banks, products = [], [], {}
        junction = model.Intersection(7, (End(1, ends[0]), End(2, ends[1]), End(3, 0)))
        for sid, end, outward in ((1, ends[0], -1), (2, ends[1], 1)):
            points = (((0., 0., 0.), (-25., 0., 0.)) if sid == 1 else
                      ((gap, 0., 0.), (25., turn, 0.)))
            section = Section(sid, sid, points[::-1] if end else points, width=5.4, interpolation=mode)
            if sid == 2:
                section = replace(section, **changes)
            path = Path(section)
            paths.append(path)
            side = outward*(1-2*end)
            products[Key('path', sid)] = path
            products[Key('profile', sid)] = Crown(.08, section.datum, 0 if sid == 1 else -side)
            banks.append(NativeBankWitness(path, side, end*path.length, ((0., path.length),),
                (BankOrigin(site, End(sid, end), outward),), Key('cycle_port', sid), 0,
                'EXPLICIT_PREPARED_NATIVE_VERTEX_PARAMETERS'))
        context = BuildContext(SimpleNamespace(intersections=(junction,)), products, None)
        group = SimpleNamespace(footprints=(), claims=(), members=(site,),
                                physical_layout=SimpleNamespace(approaches=(), outward_stations=()))
        scan = SourceBankDiscovery(context, group)
        point = paths[0].point(banks[0].station, banks[0].side*2.7)
        return scan, banks, point

    def test_strict_straight_endpoint_in_both_orientations(self):
        for ends in ((0, 0), (0, 1), (1, 0), (1, 1)):
            for mode in (0, 3):
                with self.subTest(ends=ends, mode=mode):
                    scan, banks, point = self.pair(ends, mode)
                    self.assertEqual(scan.straight_profile_site(*banks, point), Key('intersection', 7))

    def test_real_turn_gap_scope_profile_and_wrong_ownership_are_rejected(self):
        for changes in (dict(turn=.001), dict(gap=.0001), dict(scope_ends=(0,)),
                        dict(selection_ends=(0,)), dict(width=5.401), dict(offset=.0001),
                        dict(datum=.0001)):
            with self.subTest(changes=changes):
                scan, banks, point = self.pair(**changes)
                self.assertIsNone(scan.straight_profile_site(*banks, point))
        scan, (first, last), point = self.pair()
        for changed in (replace(last, station=.001), replace(last, intervals=((.1, 25.),)),
                        replace(last, origins=()), replace(last, proof='unverified'),
                        replace(last, path=Path(last.path.section))):
            self.assertIsNone(scan.straight_profile_site(first, changed, point))
        self.assertIsNone(scan.straight_profile_site(first, last, point + .001))
        scan.context.products[Key('profile', 2)] = Crown(.08, 0., last.side)
        self.assertIsNone(scan.straight_profile_site(first, last, point))

    def test_profiled_crossing_keeps_real_corners_zero_outer_edge_and_entrance_planes(self):
        network, = height_fixture_networks(model)
        original = network.to_dict()
        backend = PythonMeshBackend(network.settings)
        result = backend.prepare(network)
        context = BuildContext(network, result.products, backend.patterns)
        product = context[Key('junction_surface', 3)]
        group = product.group
        self.assertEqual(network.to_dict(), original)
        self.assertEqual([corner.radius for fp in group.footprints
                          for corner in getattr(fp.layout, 'corners', ())], [2., 2.])
        loop, = group.loops
        xy = loop.xy.copy()
        layouts = {p.region.owner: p.layout for p in group.footprints}
        baseline = BoundaryConditions().build(group, loop, layouts)
        builder = CompoundSurfaceBuilder(backend.patterns, source_heights=True)
        (data,), incoming, limit = builder.boundary_conditions(group, context)
        np.testing.assert_array_equal(xy, loop.xy)
        for port in baseline.ports:
            ids = list(port.vertices)
            np.testing.assert_array_equal(data.heights[ids], baseline.heights[ids])
            np.testing.assert_array_equal(data.gradients[ids], baseline.gradients[ids])
        self.assertEqual([row['section'] for row in data.source_transitions], [9, 1])
        for row in data.source_transitions:
            self.assertEqual(row['policy'], 'STRAIGHT_OUTER_CROSSFALL')
            self.assertLessEqual(row['native_interval'][1], 2.7)
            self.assertLessEqual(row['continuous_gradient_bound'], limit)
        length = data.source_transitions[0]['total_transition_length']
        rules = [r for r in data.rules if isinstance(r, CurbEdge) and r.length == length]
        self.assertGreaterEqual(len(rules), 2)
        self.assertEqual(rules[0].first_station, 0.)
        self.assertEqual(rules[-1].last_station, length)
        slopes = []
        for rule in rules:
            h, g = rule.sample(np.linspace(0., 1., 9))
            np.testing.assert_array_equal(h, np.zeros_like(h))
            slopes.extend(np.linalg.norm(g, axis=1))
        self.assertAlmostEqual(slopes[0], 4*.08/5.4)
        self.assertAlmostEqual(slopes[-1], 2*.08/5.4)
        self.assertTrue(np.all(np.diff(slopes) <= 1e-12))
        self.assertLessEqual(product.pavement.metadata['physical_slopes']['maximum'], limit+1e-7)
        ledger = product.pavement.metadata['source_body_heights']['preparation']
        certify_body_domains(SimpleNamespace(ledger=ledger), [data])
        conflict = dict(ledger, source_influence=[dict(s, core_ranges=[(.1, .2)])
                        if s['section'] == 9 else s for s in ledger['source_influence']])
        with self.assertRaisesRegex(JunctionBankTransitionUnavailable, 'overlaps'):
            certify_body_domains(SimpleNamespace(ledger=conflict), [data])
