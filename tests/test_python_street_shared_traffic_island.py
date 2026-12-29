"""Two crossing divided streets must publish their common traffic island once."""
from dataclasses import replace
import unittest
import numpy as np

import _python_street_package
from tested_python_streets import model
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.shared_traffic_islands import owners


def divided_cross(exaggeration=1.):
    nw, ne, sw, se = (-12, 9), (12, 9), (-12, -9), (12, -9)
    segments = [(nw, ne), (sw, se), (sw, nw), (se, ne)]
    for x, y in (nw, ne, sw, se):
        segments.extend((((x, y), (3*x, y)), ((x, y), (x, 4*y))))
    sections = tuple(model.Section(i, i, ((*a, 0.), (*b, 0.)), interpolation=0)
                     for i, (a, b) in enumerate(segments, 1))
    junctions = tuple(model.Intersection(i, tuple(
        model.End(sid, end) for sid, line in enumerate(segments, 1)
        for end, point in enumerate(line) if point == corner))
        for i, corner in enumerate((nw, ne, sw, se), 1))
    bundles = tuple(model.Bundle(i, tuple(model.BundleMember((model.Traversal(sid),))
                    for sid in (i, i+1))) for i in (1, 3))
    return model.Network('two divided streets', sections, junctions, bundles,
                         settings=model.Settings(exaggeration=exaggeration))


class SharedTrafficIslandTests(unittest.TestCase):
    def test_single_owner_in_physical_and_flat_display(self):
        for exaggeration in (1., 0.):
            with self.subTest(exaggeration=exaggeration):
                network = divided_cross(exaggeration)
                network = replace(network, bundles=network.bundles[::-1])
                self.assertEqual(owners(network), {1: 1, 3: 1})
                update = PythonMeshBackend(network.settings).prepare(network)
                first, second = (model.Key('separator', i) for i in (1, 3))
                part = update.products[first]
                self.assertIn('shared_island_boundary', part.metadata)
                self.assertTrue(np.allclose(part.mesh.xyz[:, 2], .08 * exaggeration))
                self.assertIsNone(update.products[second])
                self.assertIn(first, update.dependencies[second])
                for sid in range(1, 5):
                    self.assertIsNotNone(update.products[model.Key('road', sid)].mesh)

    def test_shared_disk_rebuilds_after_edit_and_release(self):
        network = divided_cross()
        backend = PythonMeshBackend(network.settings)
        before = backend.prepare(network)
        backend.commit(before)
        backend.release_published_meshes()
        sections = (replace(network.sections[0], width=7.), *network.sections[1:])
        after = backend.prepare(replace(network, sections=sections))
        first, second = (model.Key('separator', i) for i in (1, 3))
        self.assertTrue({first, second} <= set(after.rebuilt))
        self.assertIn('shared_island_boundary', after.products[first].metadata)
        self.assertIsNone(after.products[second])

    def test_single_bundle_keeps_its_own_separator(self):
        network = divided_cross()
        network = replace(network, bundles=network.bundles[1:])
        self.assertEqual(owners(network), {})
        update = PythonMeshBackend(network.settings).prepare(network)
        part = update.products[model.Key('separator', 3)]
        self.assertGreater(len(part.mesh.quads), 0)
        self.assertNotIn('shared_island_boundary', part.metadata)


if __name__ == '__main__':
    unittest.main()
