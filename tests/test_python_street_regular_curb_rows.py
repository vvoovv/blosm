"""Regression checks for the optional direct curb bands."""
import unittest
from types import SimpleNamespace

import numpy as np
import _python_street_package
from tested_python_streets import regular_curb_rows as rows
from tested_python_streets.mesh import Mesh
from tested_python_streets.updates import drain_steps


def fixture(angle=0., roll=0, step=.25):
    x, y = np.meshgrid(np.arange(81), np.arange(17))
    xy = np.c_[x.ravel(), y.ravel()] * step
    c, s = np.cos(angle), np.sin(angle)
    xy = xy @ np.array([[c, s], [-s, c]]) + [120., -870.]
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    rim = np.roll(np.r_[0:80, 80:1376:81, 1376:1296:-1, 1296:0:-81], roll)
    f = cells[:, None] + [0, 1, 82, 81]
    mesh = Mesh(np.c_[xy, np.zeros(len(xy))], f, seams={0: rim})
    a, b = x.ravel()[rim], y.ravel()[rim]
    mouth = a == 0
    mesh.xyz[rim[mouth], 2] = .08 * (1 - ((b[mouth]-8)/8.)**2)
    jet = np.zeros((len(rim), 3))
    jet[(a < 55) & ((b == 0) | (b == 16)), 1] = .16
    field = SimpleNamespace(origins=xy[rim], _start=jet, ceiling=.08, datum=0.)
    return mesh, field, (a == 24) & (b == 0), mouth


class RegularRowsTests(unittest.TestCase):
    def test_wrapped_and_rotated_rows_preserve_the_boundary(self):
        for angle, roll in ((0., 0), (.6, 11), (2., -30)):
            mesh, field, severe, mouth = fixture(angle, roll)
            before = mesh.xyz.copy()
            choice = rows._select(mesh, field, .7, 1706, severe, mouth)
            self.assertIsNotNone(choice)
            plane, _ = drain_steps(rows._plane_steps(mesh, choice, .7))
            rows.compact._check_region(plane, (field.origins,), 1706)
            self.assertTrue(rows.islands._qualified(rows.islands._shape(plane)))
            self.assertEqual(len(plane.quads), len(mesh.quads) + 2 * sum(a.sum() for a in choice[:2]))
            np.testing.assert_array_equal(mesh.xyz, before)

    def test_folded_core_declines_without_changing_initial_seed(self):
        mesh, field, severe, mouth = fixture(step=.125)
        before = mesh.xyz.copy()
        choice = rows._select(mesh, field, .7, 1706, severe, mouth)
        with self.assertRaisesRegex(ValueError, 'positive planar seed'):
            drain_steps(rows._plane_steps(mesh, choice, .7))
        np.testing.assert_array_equal(before, mesh.xyz)

    def test_budget_and_unrelated_mouth_decline(self):
        mesh, field, severe, mouth = fixture()
        self.assertIsNone(rows._select(mesh, field, .7, 1300, severe, mouth))
        self.assertIsNone(rows._select(mesh, field, .7, 1706, severe, ~mouth))
        self.assertIsNone(rows._select(mesh, field, .7, 1706, severe | mouth, mouth))

    def test_reversed_and_collapsed_edge(self):
        mesh, field, severe, mouth = fixture()
        outer, _, depth = rows._select(mesh, field, .7, 1706, severe, mouth)
        for i in (0, 1):
            xy = field.origins.copy()
            xy[2] = xy[i]
            with self.assertRaises(ValueError):
                rows._offset(xy, outer, depth)
