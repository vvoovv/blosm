"""A pair of abrupt curb spacings must survive the stored direct-quad mesh."""
import unittest

import numpy as np

import _python_street_package
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.separator_grading import MultipleLocalSeparatorBands


def separator_rim(*, shared_edge=False):
    width, height = 8., 2.
    # Two 2.5 mm curb edges with ordinary curb chords between them.
    middle = [-.1225, -.0625, -.06, 0., .06, .0625, .1225]
    if shared_edge:
        middle.remove(0.)
    bottom = np.r_[np.arange(0., 4., .5), 4. + np.array(middle), np.arange(4.5, 8.1, .5)]
    top = np.linspace(width, 0., len(bottom))
    sides = np.array((.5, 1., 1.5))
    return np.vstack((np.c_[bottom, np.zeros(len(bottom))], np.c_[np.full(3, width), sides],
                      np.c_[top, np.full(len(top), height)], np.c_[np.zeros(3), sides[::-1]]))


class MultipleSeparatorBandTests(unittest.TestCase):
    def test_exact_rim_and_conforming_positive_stored_quads(self):
        xy = separator_rim()
        for rim in (xy, np.roll(xy, -11, axis=0) @ np.array(((.8, .6), (-.6, .8))) + (430., -270.)):
            with self.subTest(source=rim[0].tolist()):
                chart = MultipleLocalSeparatorBands(PatternLibrary(), spacing=.7, max_cells=4000)
                result = chart.build(rim)
                self.assertEqual(result.metadata['short_runs'], 2)
                np.testing.assert_array_equal(result.mesh.xyz[:len(rim), :2], rim)
                edges = np.sort(np.stack((result.mesh.quads, np.roll(result.mesh.quads, -1, axis=1)),
                                         axis=-1).reshape(-1, 2), axis=1)
                unique, counts = np.unique(edges, axis=0, return_counts=True)
                self.assertEqual({tuple(e) for e in unique[counts == 1]},
                                 {tuple(sorted((i, (i + 1) % len(rim)))) for i in range(len(rim))})
                self.assertLessEqual(counts.max(), 2)
                proof = result.metadata['rim_certificate']
                self.assertEqual(proof['added_boundary_samples'], 0)
                self.assertEqual(proof['protected_vertices'], len(rim))
                self.assertGreater(proof['stored_quality']['minimum_corner'], 0.)
                self.assertLessEqual(proof['stored_quality']['maximum_edge_ratio'], 8.)

    def test_shared_physical_edge_is_rejected(self):
        chart = MultipleLocalSeparatorBands(PatternLibrary())
        with self.assertRaisesRegex(ValueError, 'same curb edge'):
            chart.build(separator_rim(shared_edge=True))

    def test_cell_budget_and_cancellation(self):
        rim = separator_rim()
        with self.assertRaisesRegex(ValueError, 'cell budget'):
            MultipleLocalSeparatorBands(PatternLibrary(), max_cells=12).build(rim)
        original = rim.copy()
        steps = MultipleLocalSeparatorBands(PatternLibrary()).build_steps(rim)
        next(steps)
        steps.close()
        np.testing.assert_array_equal(rim, original)


if __name__ == '__main__':
    unittest.main()
