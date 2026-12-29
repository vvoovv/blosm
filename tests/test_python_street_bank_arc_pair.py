"""Strict-radius width edits at a shallow bend between two junctions."""
from dataclasses import replace
import unittest
import numpy as np
import _python_street_package
from _python_street_fixtures import fixture_networks
from test_python_street_compounds import footprint_context
from test_python_street_dimensional_bundles import reverse_sections
from tested_python_streets import bank_arc_pair, model, ordinary_mouth_clearance
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.intersections import IntersectionProvider
from tested_python_streets.source_strip_containment import SourceStripContainmentError
from tested_python_streets.updates import drain_steps


def fixture(width=6.4):
    network = fixture_networks(model)[-1]
    first = replace(network.sections[0], width=float(np.float32(width)))
    return replace(network, sections=(first, *network.sections[1:]),
                   settings=replace(network.settings, exaggeration=1.))


class ArcPairTests(unittest.TestCase):
    def test_strict_contacts_and_complete_width(self):
        for width in (5.6, 6.05, 6.4):
            with self.subTest(width=width):
                network = fixture(width)
                ctx = footprint_context(network)
                node = network.intersections[0]
                layout = IntersectionProvider.footprint(ctx, node)
                with self.assertRaises(SourceStripContainmentError) as error:
                    ordinary_mouth_clearance._canonical_candidate(ctx, node.key, layout)
                candidate, proof, record = drain_steps(bank_arc_pair.fit_steps(
                    ctx, node.key, layout, error.exception.section_id,
                    ordinary_mouth_clearance._canonical_candidate_steps))
                self.assertEqual({s['section'] for s in proof['sections']}, {1, 2, 3})
                self.assertEqual(candidate.mouths, layout.mouths)
                self.assertEqual(min(record['contacts']), 0.)
                self.assertLess(min(record['replaced_circle_stations']), 0.)
                i = record['corner']
                first, pair, last = candidate.boundaries[i].pieces
                a, b = pair.chain.pieces
                np.testing.assert_allclose(a(1.), b(0.), atol=1e-10)
                np.testing.assert_allclose(first(1.), a(0.), atol=1e-10)
                np.testing.assert_allclose(last(0.), b(1.), atol=1e-10)
                self.assertLess(a.corner.sweep*b.corner.sweep, 0.)
                for arc in (a, b):
                    radial = arc(np.linspace(0., 1., 21))-arc.corner.center
                    np.testing.assert_allclose(np.linalg.norm(radial, axis=1), 2., atol=1e-10)
                for j, original in enumerate(layout.boundaries):
                    if j != i:
                        np.testing.assert_array_equal(original(.5), candidate.boundaries[j](.5))

    def test_declines_invalid_contacts(self):
        network = fixture()
        layout = IntersectionProvider.footprint(footprint_context(network), network.intersections[0])
        corner, = (c for c in layout.corners if c.sweep > 0.)
        for trial, mouths, sid in ((corner, (5., 5.), 2), (corner, (.05, 5.), 1),
                (replace(corner, radius_mode='STYLE'), (5., 5.), 1),
                (replace(corner, median_cap=True), (5., 5.), 1),
                (replace(corner, stations=(1., 1.)), (5., 5.), 1)):
            self.assertIsNone(drain_steps(bank_arc_pair._pair_steps(trial, mouths, sid)))

    def test_rotated_reversed_and_incremental_parity(self):
        for reverse in (False, True):
            def transform(network):
                if not reverse:
                    return network
                network = reverse_sections(network, {1, 2})
                return replace(network, sections=tuple(replace(s, points=tuple(
                    (21.-y, x-10., z) for x, y, z in s.points)) for s in network.sections))
            changed = transform(fixture())
            backend = PythonMeshBackend(changed.settings)
            backend.commit(backend.prepare(transform(fixture(6.))))
            edited = drain_steps(backend.prepare_steps(changed))
            fresh = PythonMeshBackend(changed.settings).prepare(changed)
            key = model.Key('junction_mesh', 1)
            part = edited.products[key]
            self.assertEqual(part.metadata['fitted_corner_radii'][0]['fit_policy'], 'STRICT_TANGENT_ARC_PAIR')
            self.assertLessEqual(part.mesh.quad_slopes().max(), .1)
            self.assertLessEqual(part.mesh.validate()['maximum_edge_ratio'], 8.)
            for key, value in edited.products.items():
                if getattr(value, 'mesh', None) is not None:
                    other = fresh.products[key].mesh
                    np.testing.assert_array_equal(value.mesh.xyz, other.xyz)
                    np.testing.assert_array_equal(value.mesh.quads, other.quads)
                    np.testing.assert_array_equal(value.mesh.uv_layers['UVMap'], other.uv_layers['UVMap'])
