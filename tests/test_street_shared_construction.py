"""Equivalence checks for shared boundary, partition and slope calculations."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

import _python_street_package
from _python_street_fixtures import compound_cross_network, short_junction_pair
from test_python_street_partition import inputs
from tested_python_streets import model, partition
from tested_python_streets.mesh import Mesh, cross
from tested_python_streets.regions import _Nodes


class SharedConstructionTests(unittest.TestCase):
    def test_partition_preserves_numbering_and_half_edges(self):
        for network in (compound_cross_network(model), short_junction_pair(model)):
            group, context = inputs(network)
            builder = partition.CompoundPartitioner()
            actual = builder.build(group, context)
            with patch.object(partition, '_seed_separated_rims', return_value=False):
                expected = builder.build(group, context)
            np.testing.assert_array_equal(actual.xy, expected.xy)
            self.assertEqual(actual.edges, expected.edges)
            self.assertEqual(actual.blocks, expected.blocks)
            self.assertEqual(actual.boundary_loops, expected.boundary_loops)

    def test_weld_guard_checks_across_loops_and_rejects_split_edges(self):
        xy = np.arange(24, dtype=float).reshape(-1, 2)
        registry = _Nodes(1e-7)
        seed = partition._seed_separated_rims
        self.assertFalse(seed([xy[:6], xy[5:11]], (), registry))
        self.assertFalse(seed([xy[:5], xy[5:]], (), registry))
        ref = partition.BoundaryRef(0, 0, .5)
        self.assertFalse(seed([xy], (SimpleNamespace(first=ref, last=ref),), registry))
        self.assertEqual(registry.points, [])
        self.assertTrue(seed([xy[:6], xy[6:]], (), registry))
        for i, point in enumerate(xy):
            self.assertEqual(registry.add(point + 1e-9), i)

    def test_nine_slope_samples_across_batches(self):
        rng = np.random.default_rng(42)
        p = rng.normal(0., .03, (2061, 4, 3))
        p[:, :, :2] += [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
        mesh = Mesh(p.copy().reshape(-1, 3), np.arange(len(p)*4).reshape(-1, 4))
        p[:, :, 2] /= 10.
        expected = np.zeros(len(p))
        for u in (0., .5, 1.):
            for v in (0., .5, 1.):
                a = (1.-v)*(p[:, 1]-p[:, 0]) + v*(p[:, 2]-p[:, 3])
                b = (1.-u)*(p[:, 3]-p[:, 0]) + u*(p[:, 2]-p[:, 1])
                gx = (a[:, 2]*b[:, 1]-b[:, 2]*a[:, 1])/cross(a, b)
                gy = (a[:, 0]*b[:, 2]-b[:, 0]*a[:, 2])/cross(a, b)
                expected = np.maximum(expected, np.hypot(gx, gy))
        np.testing.assert_array_equal(mesh.quad_slopes(10.), expected)
        mesh.xyz[2:4] = mesh.xyz[[3, 2]]
        mesh.xyz[:4, :2] = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]
        with self.assertRaisesRegex(ValueError, 'singular'):
            mesh.quad_slopes()
