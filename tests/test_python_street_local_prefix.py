"""Early rows, patch seams and rejection of invalid local repairs."""
import unittest
from types import SimpleNamespace as Record

import numpy as np
import _python_street_package
from tested_python_streets import local_prefix
from tested_python_streets.mesh import Mesh
from tested_python_streets.model import Key
from tested_python_streets.partition import CompoundQuadChart
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.updates import drain_steps


def long_grid():
    ids = np.arange(25*49).reshape(25, 49)
    y, x = np.indices(ids.shape)
    xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(ids.size)))
    xyz[ids[12, [12, 36]], 0] -= .96
    quads = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=2)
    boundary = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]
    return Mesh(xyz, quads.reshape(-1,4), seams={0: boundary})


class LocalPrefixTests(unittest.TestCase):
    def test_elongation_is_independent_of_translation_and_rotation(self):
        angles = np.arange(600)*np.pi/300
        ring = np.column_stack((np.cos(angles), np.sin(angles)))
        layout = Record(approaches=[Record(profile=Record(half=h)) for h in (1, 0, -1)],
                        ordinary_complete_mouth_clearance=dict(
                            correction='FINITE_ORIGINAL_SINGLE_JUNCTION_SOURCE_UNION'))
        group = Record(loops=[Record(hole=False)], members=[Key('intersection', 7)],
                       physical_layout=layout, claims=())
        rotation = np.array([[.8, .6], [-.6, .8]])
        for length in (4., 9.):
            group.loops[0].xy = (ring * [length, 1.]) @ rotation + [2000., -5500.]
            self.assertEqual(local_prefix.eligible(group), length > 6.)
        layout.approaches.pop(1)
        self.assertFalse(local_prefix.eligible(group))

    def test_short_chord_only_delays_its_own_rays(self):
        reference = np.array([[12., 0.], [0., 12.], [-12., 0.], [0., -12.]])
        front = reference.copy()
        for k in range(4):
            radii = np.linalg.norm(front, axis=1)
            front = local_prefix.inset(front, reference, radii, np.array([.003,.003,1.,1.]), .7, k)
            lengths = np.linalg.norm(front, axis=1)
            self.assertTrue(np.all(lengths < radii))
            if k < 3:
                self.assertGreater(lengths[0], lengths[2])
        np.testing.assert_array_equal(lengths, np.full(4, lengths[0]))

    def test_two_disjoint_patches_pin_the_omitted_faces(self):
        mesh = long_grid()
        before = mesh.xyz.copy()
        _, _, mask = local_prefix._patch(mesh)
        fixed = np.unique(mesh.quads[~mask])
        correct = CompoundQuadChart(PatternLibrary())._correct_steps
        result, record = drain_steps(local_prefix.correct_steps(mesh, correct, 5000))
        self.assertLessEqual(result.validate()['maximum_edge_ratio'], 8.)
        self.assertEqual(record['local_faces'], int(mask.sum()))
        np.testing.assert_array_equal(result.xyz[fixed], before[fixed])
        np.testing.assert_array_equal(result.quads[~mask], mesh.quads[~mask])
        np.testing.assert_array_equal(mesh.xyz, before)

    def test_moved_interface_and_broken_incidence_are_rejected(self):
        mesh = long_grid()
        def damage(part, **kwargs):
            yield
            part.xyz[part.seams[0][0], 0] += .005
            return part, {}
        with self.assertRaisesRegex(ValueError, 'patch interface'):
            drain_steps(local_prefix.correct_steps(mesh, damage, 5000))
        mesh.quads[1] = mesh.quads[2]
        with self.assertRaisesRegex(ValueError, 'conforming region'):
            drain_steps(local_prefix.correct_steps(mesh, damage, 5000))


if __name__ == '__main__':
    unittest.main()
