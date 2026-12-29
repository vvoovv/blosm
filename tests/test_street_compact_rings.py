"""Direct divided layouts, late replay and conservative drainage shortcuts."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from _python_street_fixtures import ownership_fixture_networks
from profile_street_quad_layout import measure_network
from tested_python_streets import compact_rings, model, ring_disk
from tested_python_streets.compound_surfaces import CompoundSurfaceBuilder
from tested_python_streets.drainage import BoundaryDrainage
from tested_python_streets.mesh import Mesh


class CompactTests(unittest.TestCase):
    def test_core(self):
        self.assertEqual(ring_disk.compact_depth(134, 6.88), 7)
        self.assertEqual(ring_disk.compact_depth(110, 6.47), 6)
        with self.assertRaises(ValueError):
            ring_disk.compact_depth(110, 30.)

    def test_late_rejection(self):
        verify = ring_disk.verify_steps
        for net in ownership_fixture_networks(model)[1:]:
            with self.subTest(net.uuid):
                with patch.object(compact_rings, 'select', return_value=None):
                    old = measure_network(net)['parts']
                fast = measure_network(net)['parts']
                changed = [key for key in old if old[key] != fast[key]]
                self.assertEqual(len(changed), 1)
                key = changed[0]
                self.assertTrue(key.startswith('junction_mesh:'))
                self.assertLess(fast[key]['quads'], old[key]['quads'])
                self.assertEqual(fast, measure_network(net, cooperative=True)['parts'])
                rejected = []

                def reject_first(*args):
                    yield from verify(*args)
                    if not rejected:
                        rejected.append(True)
                        raise ValueError('Reject after diagonal checks')

                with patch.object(ring_disk, 'verify_steps', reject_first):
                    replay = measure_network(net, cooperative=True)
                self.assertTrue(rejected)
                self.assertEqual(old, replay['parts'])
                self.assertFalse(replay['unchanged_update_rebuilt'])

    def test_outlet_proof_and_joins(self):
        xyz = np.array([(x, y, .01*x+.02*y) for y in range(3) for x in range(3)])
        mesh = Mesh(xyz, np.array([[i, i+1, i+4, i+3] for i in [0, 1, 3, 4]]))
        fixed = np.arange(9) != 4
        port = SimpleNamespace(vertices=[0, 1, 2, 5, 8, 7, 6, 3, 0])
        b = SimpleNamespace(xy=xyz[:, :2].copy(), ports=[port])
        flood = BoundaryDrainage()

        def accepted(limit=.03):
            return compact_rings.downhill_and_joins(flood, mesh, fixed, [b], limit)

        self.assertTrue(accepted())
        self.assertEqual(flood.fill(mesh, fixed)[1]['maximum_fill'], 0.)
        grade = CompoundSurfaceBuilder.projection_checks(mesh, fixed, [b])
        self.assertFalse(accepted(grade['maximum_entrance_longitudinal_slope']))
        b.xy[0, 0] += 1e-10
        self.assertFalse(accepted())
        b.xy[0, 0] = 0.
        fixed[4] = True
        port.vertices = [1, 4]  # Two incident faces.
        self.assertFalse(accepted())
        fixed[4] = False
        port.vertices = [0, 1]
        xyz[:, 2] = 0.
        self.assertFalse(accepted())
        xyz[4, 2] = -.001
        self.assertFalse(accepted())
        self.assertGreater(flood.fill(mesh, fixed)[1]['maximum_fill'], 0.)
        xyz[4] = xyz[0]
        with self.assertRaises(ValueError):
            accepted()


if __name__ == '__main__':
    unittest.main()
