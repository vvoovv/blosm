"""Guards for direct radial layout, retained curves and native path jets."""
from dataclasses import replace
import unittest
import numpy as np

import _python_street_package
from _python_street_fixtures import compound_cross_network, short_junction_pair
from test_python_street_partition import inputs
from test_python_street_boundary_jet_pieces import OneSided, boundary
from tested_python_streets import model
from tested_python_streets.boundary_jet_batch import _affine_normal
from tested_python_streets.mesh import Mesh
from tested_python_streets.partition import _edge_counts
from tested_python_streets.paths import Path
from tested_python_streets.sampling import CertifiedCurbSampler
from tested_python_streets.surface_fields import BoundaryJetField


class LocalShortcutTests(unittest.TestCase):
    def test_constant_normal_requires_exact_affinity(self):
        section = short_junction_pair(model).sections[0]
        for points in (section.points, section.points[::-1]):
            path = Path(replace(section, points=points, interpolation=3))
            samples = np.linspace(0., path.length, 23)
            actual = _affine_normal(path)
            np.testing.assert_array_equal(path.frame(samples)[2], np.tile(actual, (23, 1)))
            path.coefficients = path.coefficients.copy()
            path.coefficients[0, 2, 1] = 1e-18
            self.assertIsNone(_affine_normal(path))
        self.assertIsNone(_affine_normal(Path(replace(section, interpolation=0))))

    def test_retained_contacts_and_parity(self):
        group, _ = inputs(compound_cross_network(model))
        reused = set()
        for curve in group.footprints[0].layout.boundaries:
            if curve.corner.center is None:
                continue
            for t in curve.lengths / curve.length:
                np.testing.assert_array_equal(curve(t), curve(np.array([t]))[0])
            for last in np.linspace(.5, 1., 15):
                sampler = CertifiedCurbSampler(.005, .7, 16384)
                parameters, xy = sampler._sample(curve, 0., last)
                self.assertEqual(len(parameters) % 2, 1)
                reused.add(xy is not None)
                if xy is not None:
                    np.testing.assert_array_equal(xy, curve(parameters))
        self.assertEqual(reused, {True, False})

    def test_single_break_matches_general_search(self):
        field = BoundaryJetField([boundary(OneSided())], scratch_bytes=16384)
        t = np.tile(np.array([0., np.nextafter(.5, 0.), .5, np.nextafter(.5, 1.), 1.])[:, None], (1, 4))
        self.assertTrue(field._at_most_two_branches)
        fast = field._projected_jets(t)
        field._at_most_two_branches = False
        np.testing.assert_array_equal(fast, field._projected_jets(t))
        self.assertGreater(fast[2, 0, 2], fast[1, 0, 2])

    def test_large_id_edge_keys_preserve_shared_edge(self):
        mesh = Mesh(np.zeros((70000, 3)), [[1, 65536, 65537, 2], [65536, 3, 4, 65537]])
        keys, counts = _edge_counts(mesh)
        self.assertEqual(len(keys), 7)
        np.testing.assert_array_equal(keys[counts == 2], [65536 * 70000 + 65537])
