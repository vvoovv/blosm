"""Production selection, replay and fixed-rim disk connectivity."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import _python_street_package
from _python_street_fixtures import merging_bundle_network
from profile_street_quad_layout import measure_network, verify_edit
from tested_python_streets import model, ring_disk
from tested_python_streets.patterns import PatternLibrary


class RingDiskTests(unittest.TestCase):
    def test_patterns(self):
        cache = PatternLibrary()
        for n, depth in ((32, 4), (82, 7), (218, 12), (256, 20)):
            p = cache.ring_disk(n, depth)
            self.assertIs(cache.ring_disk(n, depth), p)
            for arr in (p.quads, p.uv, p.extra):
                self.assertFalse(arr.flags.writeable)
            self.assertEqual(p.quads.shape[1], 4)
            edges = np.stack((p.quads, np.roll(p.quads, -1, 1)), 2).reshape(-1, 2)
            unique, count = np.unique(np.sort(edges, 1), axis=0, return_counts=True)
            self.assertLessEqual(count.max(), 2)
            self.assertEqual(set(map(tuple, unique[count == 1])),
                             {tuple(sorted((i, (i+1) % n))) for i in range(n)})
            self.assertEqual(p.quads.max()+1-len(unique)+len(p.quads), 1)
            t = np.arange(n) * (2*np.pi/n)
            rim = np.stack((np.cos(t), np.sin(t)), 1)
            for scale in (.25, 4.):
                boundary = scale*rim + [123., -84.]
                xy = ring_disk.place(boundary, p)
                np.testing.assert_array_equal(xy[:n], boundary)
                np.testing.assert_allclose(xy, scale*ring_disk.place(rim, p)+[123., -84.])
        self.assertLessEqual(cache.bytes, cache.max_bytes)
        small = PatternLibrary(max_bytes=100)
        small.ring_disk(32, 4)
        self.assertEqual(small.bytes, 0)
        for args in ((33, 5), (256, 4), (258, 15)):
            with self.assertRaises(ValueError):
                cache.ring_disk(*args)

    @patch('tested_python_streets.compact_rings.select', return_value=None)
    def test_product_and_replay(self, _compact):
        net = merging_bundle_network(model)
        with patch.object(ring_disk, 'difficult', return_value=False):
            original = measure_network(net)['parts']
        fast = measure_network(net)['parts']
        key = 'junction_mesh:1'
        self.assertLess(fast[key]['quads'], original[key]['quads'])
        self.assertEqual(fast, measure_network(net, cooperative=True)['parts'])
        for name in ('build_steps', 'verify_steps'):
            with patch.object(ring_disk, name, side_effect=ValueError('forced rejection')) as stub:
                self.assertEqual(measure_network(net)['parts'], original)
                stub.assert_called_once()

    def test_edited_update(self):
        net = merging_bundle_network(model)
        end = replace(net.sections[-1], points=((0., 0., 0.), (.05, -35., 0.)))
        edit = replace(net, sections=(*net.sections[:-1], end))
        a = verify_edit(net, edit)
        b = verify_edit(net, edit, cooperative=True)
        self.assertEqual(a['parts'], b['parts'])


if __name__ == '__main__':
    unittest.main()
