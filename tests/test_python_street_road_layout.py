"""Compact road topology, seam, storage and Update contracts."""
from dataclasses import replace
import json
import unittest

import numpy as np
import _python_street_package
from tested_python_streets import model, road_layout
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.profiles import Crown


class RoadLayoutTests(unittest.TestCase):
    def setUp(self):
        self.section = model.Section(1, 1, ((0., 0., 0.), (100., 0., 0.)),
                                     width=9., offset=.25, datum=1.5)
        self.network = model.Network('compact', (self.section,))
        self.key = model.Key('road', 1)

    def test_roundtrip_and_closed_edges(self):
        result = PythonMeshBackend(self.network.settings).prepare(self.network)
        road = result.products[self.key]
        mesh = road.mesh
        meta = json.loads(json.dumps(road.metadata))
        self.assertTrue(meta['compact_rows_v1']['panels'])
        stations = np.asarray(meta['terrain_stations'])
        u, left, right = road_layout.row_layout(stations, meta)
        self.assertLess(len(mesh.quads), 12 * (len(stations)-1))
        expected = np.column_stack((u, -mesh.xyz[:, 1]))
        np.testing.assert_allclose(mesh.uv_layers['UVMap'], expected[mesh.quads], atol=1e-12)
        for bank, offset in ((left, -4.25), (right, 4.75)):
            np.testing.assert_array_equal(mesh.xyz[bank, 0], stations)
            np.testing.assert_array_equal(mesh.xyz[bank, 1], -offset)
        for end, station in enumerate((0., 100.)):
            ids = mesh.seams[end]
            np.testing.assert_array_equal(mesh.xyz[ids, 0], station)
            np.testing.assert_array_equal(mesh.xyz[ids, 1], -np.linspace(-4.25, 4.75, 17))
            z = self.section.datum + self.network.settings.exaggeration*Crown(
                self.section.rise, self.section.datum).value(np.linspace(-1., 1., 17))
            np.testing.assert_array_equal(mesh.xyz[ids, 2], z)
        ring = np.r_[mesh.seams[0], right[1:], mesh.seams[1][-2::-1], left[-2:0:-1]]
        a = np.r_[mesh.quads.ravel(), np.roll(ring, -1)]
        b = np.r_[np.roll(mesh.quads, -1, axis=1).ravel(), ring]
        self.assertCountEqual(zip(a, b), zip(b, a))
        self.assertEqual(len(set(zip(a, b))), len(a))
        self.assertEqual(len(mesh.xyz)-len(mesh.quads)-len(ring)//2, 1)

    def test_update_changes_layout_and_matches_fresh(self):
        backend = PythonMeshBackend(self.network.settings)
        before = backend.prepare(self.network)
        backend.commit(before)
        for width in (2., 10.):
            changed = replace(self.network, sections=(replace(self.section, width=width),))
            update = backend.prepare(changed)
            fresh = PythonMeshBackend(changed.settings).prepare(changed)
            a, b = update.products[self.key], fresh.products[self.key]
            self.assertEqual(a.metadata, b.metadata)
            np.testing.assert_array_equal(a.mesh.xyz, b.mesh.xyz)
            np.testing.assert_array_equal(a.mesh.quads, b.mesh.quads)
            np.testing.assert_array_equal(a.mesh.uv_layers['UVMap'], b.mesh.uv_layers['UVMap'])
            backend.commit(update)

    def test_old_recipe_recovers_bank_indices_and_stations(self):
        meta = {'compact_rows_v1': {'bands': [[1, 11]], 'panels': [[1, [2]]]}}
        u, left, right = road_layout.row_layout(np.arange(13.), meta)
        np.testing.assert_array_equal(left, [0, 17, 68, 81, 85, 98, 102, 115, 128, 141, 154, 34, 51])
        np.testing.assert_array_equal(u[right], np.arange(13.))
        np.testing.assert_allclose(u[167:], np.r_[np.repeat([1.4, 10.6], 6), [3, 4, 5]*2])

    def test_balanced_rows_keep_crown_and_bounded_profile(self):
        stations = np.linspace(0., 40., 59)
        centers = np.column_stack((stations, np.zeros_like(stations)))
        normals = np.tile([0., -1.], (len(stations), 1))
        section = replace(self.section, width=6.)
        settings = replace(self.network.settings, exaggeration=10.)
        for half in (-1, 0, 1):
            crown = Crown(.08, section.datum, half)
            mesh, recipe = road_layout.build(section, crown, settings, stations, centers, normals)
            self.assertEqual(recipe['version'], 2)
            self.assertEqual(len(mesh.quads), 616)
            self.assertLess(mesh.validate()['maximum_edge_ratio'], 2.)
            u, left, right = road_layout.row_layout(stations, {'compact_rows_v1': recipe})
            np.testing.assert_allclose(u, mesh.xyz[:, 0], atol=1e-12)
            q = (-mesh.xyz[:, 1]-section.offset)/3.
            z = (mesh.xyz[:, 2]-section.datum)/10.
            self.assertLessEqual(np.max(abs(z-crown.value(q))), .0008+1e-12)
            self.assertLessEqual(np.max(z), crown.rise+1e-12)
            np.testing.assert_allclose(z[np.r_[left, right]], crown.value(q[np.r_[left, right]]))
            self.assertLessEqual(np.ptp(q[mesh.quads], axis=1).max(), 1.7/8.+1e-12)
            self.assertIsNone(road_layout.build(section, crown, settings,
                                                stations*.1, centers*.1, normals))

    def test_regular_grid_fallback(self):
        for section, settings in (
                (replace(self.section, interpolation=0), self.network.settings),
                (self.section, replace(self.network.settings, resolution=2)),
                (replace(self.section, rise=.15), self.network.settings),
                (replace(self.section, points=((0., 0., 0.), (5., 0., 0.))), self.network.settings)):
            network = replace(self.network, sections=(section,), settings=settings)
            road = PythonMeshBackend(settings).prepare(network).products[self.key]
            self.assertNotIn('compact_rows_v1', road.metadata)
            rows = len(road.metadata['terrain_stations'])
            self.assertEqual(len(road.mesh.quads), (rows-1)*road.metadata['transverse_intervals'])
