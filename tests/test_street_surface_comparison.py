"""Analytical controls for comparison across different quad layouts."""
import unittest
import numpy as np
from street_surface_comparison import directed, shape
from tested_python_streets.mesh import Mesh


def grid(n, *, dz=0., offset=0., shift=0.):
    y, x = np.indices((n+1, n+1), dtype=float).reshape(2, -1) / n
    # Positive affine shear followed by an interior displacement.
    x += .13*y + shift + .2*x*(1-x)*y*(1-y)
    xyz = np.column_stack((x, y, .03*x-.02*y+dz))
    start = np.arange(len(x)).reshape(n+1, n+1)[:-1, :-1].ravel()
    faces = start[:, None] + np.array([0, 1, n+2, n+1])
    uv = 2.*xyz[faces, :2]+[offset, 0.]
    return Mesh(xyz, faces, uv_layers={'UVMap': uv})


def normal(mesh, angle=0.):
    return np.broadcast_to([0., np.sin(angle), np.cos(angle)], (*mesh.quads.shape, 3))


class Comparison(unittest.TestCase):
    def test_interior_and_boundary(self):
        a, b = grid(2), grid(9, dz=.006, offset=.25)
        for left, right in ((a, b), (b, a)):
            result = directed(left, right, normal(left), normal(right, np.radians(7.)))
            self.assertEqual(result['missed_vertices'] + result['missed_centres'], 0)
            self.assertEqual(result['above_5mm'], result['samples'])
            self.assertAlmostEqual(result['rim_mm']['max'], 0.)
            self.assertAlmostEqual(result['height_mm']['max'], 6.)
            self.assertAlmostEqual(result['uv']['UVMap']['median'], .25)
            self.assertAlmostEqual(result['normals_deg']['max'], 7.)
            summary = shape(left, drainage=True)
            self.assertAlmostEqual(summary['area'], 1.)
            self.assertAlmostEqual(summary['spill_mm'], 0.)
            self.assertAlmostEqual(summary['slope']['max'], np.hypot(.03,.02))

    def test_partial_and_absent_coverage(self):
        a = grid(4)
        b = grid(4, shift=.5)
        result = directed(a, b, normal(a), normal(b))
        self.assertGreater(result['missed_vertices'], 0)
        self.assertGreater(result['missed_centres'], 0)
        self.assertAlmostEqual(result['rim_mm']['max'], 500.)
        b = grid(4, shift=5.)
        result = directed(a, b, normal(a), normal(b))
        self.assertEqual(result['missed_vertices'] + result['missed_centres'], result['samples'])
        self.assertIsNone(result['height_mm'])
        self.assertIsNone(result['normals_deg'])

    def test_local_basin(self):
        m = grid(2)
        xyz = m.xyz.copy()
        xyz[4, 2] = -.05
        self.assertGreater(shape(m.with_positions(xyz), drainage=True)['spill_mm'], 25.)
