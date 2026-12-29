"""Shared corner guide corrections in a divided crossing."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import model, corner_tips
from tested_python_streets.intersections import IntersectionProvider
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.profiles import Crown
from tested_python_streets.providers import PathProvider
from tested_python_streets.routes import Route, RouteTopology, route_key
from tested_python_streets.updates import BuildContext
from tested_python_streets.mesh import publication_coordinates
from tested_python_streets.four_side_charts import quality


def crossing(width, resolution=1, angle=0., shift=(0., 0.), exaggeration=1.):
    origin = (*shift, 0.)
    arms = []
    for sid, w in enumerate((10.8, width, 10.8, 5.), 1):
        a = angle + (sid-1)*math.pi/2
        end = (shift[0]+45*math.cos(a), shift[1]+45*math.sin(a), 0.)
        arms.append(model.Section(sid, sid, (origin, end), width=w))
    site = model.Intersection(9, tuple(model.End(s.id, 0) for s in arms), 4., (4., 4., 4., 3.))
    settings = model.Settings(resolution=resolution, exaggeration=exaggeration)
    net = model.Network('straight-crossing', tuple(arms), (site,), settings=settings)
    ctx = BuildContext(net, {}, PatternLibrary())
    for arm, half in zip(arms, (-1, 0, 1, 0)):
        ctx.products[model.Key('profile', arm.id)] = Crown(arm.rise, 0., half)
        ctx.products[model.Key('path', arm.id)] = PathProvider.build(ctx, arm, ())
    topology = RouteTopology(net)
    for end in site.ends:
        ctx.products[route_key(end)] = Route.build(ctx, topology.trace(end))
    ctx.products[site.layout_key] = IntersectionProvider.layout(ctx, site)
    return ctx, site

class CornerTipTests(unittest.TestCase):
    def test_welded_caps_and_core_preserve_rim_height_and_faces(self):
        for width in (2.7, 10.8):
            for res in range(1, 5):
                with self.subTest(width=width, resolution=res):
                    ex = 10. if res % 2 == 0 else 1.
                    ctx, site = crossing(width, res, .12, (-1100., 400.), ex)
                    with patch.object(corner_tips, 'open_tips'):
                        old = IntersectionProvider.build(ctx, site).mesh
                    new = IntersectionProvider.build(ctx, site).mesh
                    self.assertLess(quality(old)['minimum_corner_sine'], .03)
                    np.testing.assert_array_equal(new.quads, old.quads)
                    np.testing.assert_array_equal(new.xyz[:, 2], old.xyz[:, 2])
                    q = new.quads
                    edges = np.stack((q, np.roll(q, -1, 1)), axis=2).reshape(-1, 2)
                    pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
                    rim = pairs[counts == 1]
                    np.testing.assert_array_equal(new.xyz[rim], old.xyz[rim])
                    for stored in (False, True):
                        def view(mesh):
                            if not stored:
                                return mesh
                            return mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True))
                        a, b = view(old), view(new)
                        self.assertGreaterEqual(quality(b)['minimum_corner_sine'], .03)
                        self.assertLessEqual(quality(b)['maximum_edge_ratio'], 8.)
                        self.assertLessEqual(b.quad_slopes(ex).max(), a.quad_slopes(ex).max()+1.e-10)

    def test_declined_shift_keeps_original_surface(self):
        ctx, site = crossing(10.8)
        with patch.object(corner_tips, 'open_tips'):
            old = IntersectionProvider.build(ctx, site).mesh
        with patch.object(corner_tips, '_amplitude', return_value=None) as attempt:
            new = IntersectionProvider.build(ctx, site).mesh
            self.assertTrue(attempt.called)
        np.testing.assert_array_equal(new.xyz, old.xyz)
        np.testing.assert_array_equal(new.quads, old.quads)

    def test_double_cap_limits_motion_to_its_own_half(self):
        pattern = PatternLibrary().band(24, 0, 0, middle=8)
        u, v = pattern.uv.T
        first = corner_tips._weights(pattern, 'first')
        last = corner_tips._weights(pattern, 'last')
        self.assertTrue(first.any() and last.any())
        self.assertFalse(first[u >= .5].any() or last[u <= .5].any())
        self.assertFalse((first+last)[(v == 0.) | (u == 0.) | (u == 1.)].any())

    def test_healthy_patch_and_planar_seed_are_untouched(self):
        ctx, site = crossing(10.8)
        with patch.object(corner_tips, '_adjust', side_effect=AssertionError):
            IntersectionProvider.planar_chart(ctx, site)
            pattern = ctx.patterns.grid(4, 4)
            from tested_python_streets.mesh import Mesh
            mesh = Mesh(np.column_stack((pattern.uv, np.zeros(len(pattern.uv)))), pattern.quads)
            corner_tips.open_tips(mesh, [(0, 0, pattern, 'core')], 1.)
