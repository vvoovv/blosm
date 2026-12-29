"""Angular fan scoring and selection must preserve physical boundaries."""
from types import SimpleNamespace
import unittest

import numpy as np
import _python_street_package
from tested_python_streets import angular_fans as fans
from tested_python_streets.direct_quad_layout import early_candidates
from tested_python_streets.updates import drain_steps


def boundary():
    corners = np.array([[0., 0.], [40., 0.], [40., 12.], [12., 12.],
                        [12., 28.], [40., 28.], [40., 40.], [0., 40.]])
    return np.concatenate([np.linspace(a, b, 10, endpoint=False)
                           for a, b in zip(corners, np.roll(corners, -1, 0))])


def group(xy):
    loop = SimpleNamespace(xy=xy, area=1152., hole=False)
    return SimpleNamespace(loops=(loop,), members=(1,), claims=(),
                           physical_layout=SimpleNamespace(ordinary_complete_mouth_clearance=True))


class AngularFanTests(unittest.TestCase):
    def test_batch_scores_against_complete_chains(self):
        xy = boundary()
        anchors = np.array([0, 7, 18, 30, 42, 59, 71])
        centers = np.random.default_rng(42).uniform(0, 40, (137, 2))
        steps = fans._scores_steps(xy, anchors, centers)
        for _ in range(3):
            self.assertIsNone(next(steps))
        full, scores = drain_steps(steps)

        def brute(points):
            values = []
            for p in centers:
                a = points-p
                b = np.roll(a, -1, 0)
                det = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
                r = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
                values.append((det/(np.linalg.norm(b-a, axis=1)*r)).min())
            return max(values)

        self.assertAlmostEqual(full, brute(xy))
        for i, a in enumerate(anchors):
            for j, b in enumerate(anchors):
                if i != j:
                    points = xy[(a+np.arange((b-a) % len(xy)+1)) % len(xy)]
                    self.assertAlmostEqual(scores[i, j], brute(points))

    def test_chords_use_existing_vertices(self):
        for shift, angle in ((0, 0.), (7, .376), (33, 1.53)):
            c, s = np.cos(angle), np.sin(angle)
            xy = np.roll(boundary(), shift, 0) @ np.array([[c, s], [-s, c]]) + [1200., -400.]
            cuts = drain_steps(fans.cuts_steps(group(xy), 1.))
            self.assertTrue(0 < len(cuts) <= 7)
            for cut in cuts:
                self.assertEqual((cut.first.fraction, cut.last.fraction), (0., 0.))
                self.assertTrue(fans.VisibilitySplitter().visible(xy, cut.first.edge, cut.last.edge))

    def test_selection_is_opt_in(self):
        g = group(boundary())
        self.assertEqual(early_candidates(g, 1., None), ())
        self.assertEqual(early_candidates(g, 1., None, compact=True), (fans.angular_fan_steps,))
        g.physical_layout.one_sided_source_preparation = True
        self.assertFalse(fans.eligible(g, 1.))
        g.physical_layout = SimpleNamespace(source_region_union=True)
        g.members, g.claims = (1, 2), (object(),)
        self.assertFalse(fans.eligible(g, 1.))
        g.physical_layout.internal_profile_fragments = dict(complete_source_width=True)
        self.assertTrue(fans.eligible(g, 1.))

    def test_dense_pair_requires_both_cost_and_width_evidence(self):
        from tested_python_streets.compact_quad_charts import fan_eligible
        angles = np.arange(256)*2*np.pi/256
        xy = 8.*np.column_stack((np.cos(angles), np.sin(angles)))
        g = group(xy)
        g.loops[0].area = 201.
        g.members, g.claims = (1, 2), (object(),)
        g.physical_layout = SimpleNamespace(source_region_union=True,
            internal_profile_fragments=dict(complete_source_width=True))
        self.assertFalse(fans.eligible(g, 1.))
        xy[1] = xy[0]+.05*(xy[1]-xy[0])
        self.assertFalse(fan_eligible(g, 1., reflex=False))
        self.assertEqual(early_candidates(g, 1., None, compact=True), (fans.angular_fan_steps,))
        g.members = (1, 2, 3)
        self.assertFalse(fans.eligible(g, 1.))
        g.members = (1, 2)
        g.physical_layout.internal_profile_fragments = {}
        self.assertFalse(fans.eligible(g, 1.))
        g.physical_layout.internal_profile_fragments = dict(complete_source_width=True)
        g.loops[0].xy = xy[:-1]
        self.assertFalse(fans.eligible(g, 1.))
        g.loops[0].xy = xy
        xy[1] = xy[0]
        self.assertFalse(fans.eligible(g, 1.))

    def test_limits(self):
        with self.assertRaises(ValueError):
            drain_steps(fans.cuts_steps(group(np.zeros((2049, 2))), 1.))
        xy = boundary()
        xy[1] = xy[0]
        with self.assertRaises(ValueError):
            drain_steps(fans._scores_steps(xy, np.arange(4), xy[:2]))
