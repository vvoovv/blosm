"""Direct tapered strips, shared boundary insertion and product fallback."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import tapered_islands as tap, ownership, cycle_dimensional_retry
from tested_python_streets.direct_quad_layout import early_candidates
from tested_python_streets.partition import (CompoundPartition, PartitionEdge, PartitionBlock,
                                              BoundarySpan, BoundaryRef)
from test_python_street_uneven_holes import compound


def narrow():
    g = compound()
    g.claims = (SimpleNamespace(section_id=7),)
    xy = np.array([[0., 0.], [1., .05], [2., .06], [3., .05], [4., 0.],
                   [3., -.05], [2., -.06], [1., -.05]])
    g.loops[1].xy = xy
    g.loops[2].xy = xy + 10.
    return g


class TaperTests(unittest.TestCase):
    def test_select_geometry_and_proof(self):
        g = narrow()
        self.assertEqual(early_candidates(g, .7, None, compact=True), (tap.tapered_island_steps,))
        self.assertFalse(early_candidates(g, .7, None))
        self.assertFalse(early_candidates(g, .7, None, compact=True, source_heights=False))
        g.physical_layout.source_cycle_full_width_proof = None
        self.assertFalse(tap.eligible(g, .7))
        g = narrow()
        g.loops[1].xy[:, 1] *= 10.
        self.assertFalse(tap.eligible(g, .7))

    def test_geometry_invariant_to_start_and_orientation(self):
        xy = narrow().loops[1].xy
        for ring in (xy, xy[::-1], np.roll(xy, 3, axis=0), xy[:, ::-1]+100.):
            self.assertTrue(tap._taper(ring, .7))
        xy[1] = xy[2]
        self.assertFalse(tap._taper(xy, .7))
        with self.assertRaises(ValueError):
            tap._grade(xy)

    def test_grade_preserves_chords_and_budget(self):
        xy = np.array([[0., 0.], [.01, 0.], [1., 0.], [1., 1.], [0., 1.]])
        rim = tap._grade(xy)
        self.assertGreater(len(rim), len(xy))
        for point in xy:
            self.assertEqual(np.all(rim == point, axis=1).sum(), 1)
        lengths = np.linalg.norm(np.roll(rim, -1, axis=0)-rim, axis=1)
        self.assertTrue((lengths <= 4.*np.minimum(np.roll(lengths, 1), np.roll(lengths, -1))).all())
        with self.assertRaises(ValueError):
            tap._grade(np.column_stack((np.arange(1025), np.zeros(1025))))

    def test_fallback_and_fatal_original_width(self):
        g = narrow()
        ctx = SimpleNamespace(network=SimpleNamespace(settings=SimpleNamespace(spacing=.7)))
        calls = []

        def trial(context, owner, original, source_heights, policy):
            self.assertIs(original, g)
            calls.append(policy)
            yield
            if policy:
                raise ValueError('rejected strip')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))

        with patch.object(ownership.CompoundProduct, '_attempt_steps', side_effect=trial), \
                patch.object(cycle_dimensional_retry, 'certify_layout_steps', return_value=iter(())) as proof:
            ownership.CompoundProduct.build(ctx, 1, g, source_heights=True)
            self.assertEqual(calls, [tap.tapered_island_steps, None])
            proof.side_effect = ValueError('original width')
            with self.assertRaisesRegex(ValueError, 'original width'):
                ownership.CompoundProduct.build(ctx, 1, g, source_heights=True)
            self.assertEqual(len(calls), 2)


class SpliceTests(unittest.TestCase):
    def setUp(self):
        xy = np.array([[0., 0.], [0., 1.], [1., 1.], [1., 0.]])
        edges = tuple(PartitionEdge(i, (i+1)%4, BoundarySpan(1, i, .25, .75)) for i in range(4))
        block = PartitionBlock((0, 1, 2, 3), tuple((i, True) for i in range(4)), (), (), 1.)
        refs = {i: BoundaryRef(1, i, .25) for i in range(4)}
        self.part = CompoundPartition(None, xy, edges, (block,), (), refs, ((), block.vertices), 0.)
        points = np.vstack((xy, [.75, 0.], [.25, 0.]))
        self.mesh = SimpleNamespace(xyz=points, seams={0: np.roll(np.arange(6)[::-1], 2)})
        self.disks = {1: SimpleNamespace(mesh=self.mesh)}

    def test_wrap_and_fraction(self):
        result = tap._splice(self.part, self.disks, 6)
        np.testing.assert_array_equal(result.xy, self.mesh.xyz[self.mesh.seams[0][::-1]])
        self.assertEqual(result.boundary_refs[4], BoundaryRef(1, 3, .375))
        self.assertEqual(result.boundary_refs[5], BoundaryRef(1, 3, .625))
        self.assertEqual(result.blocks[0].vertices, tuple(range(6)))
        self.assertEqual(len(self.part.edges), 4)

    def test_reject_budget_missing_point_and_off_chord(self):
        with self.assertRaises(ValueError):
            tap._splice(self.part, self.disks, 5)
        self.mesh.xyz[4, 1] = .01
        with self.assertRaises(ValueError):
            tap._splice(self.part, self.disks, 6)
        self.mesh.xyz[1, 1] = 2.
        with self.assertRaises(ValueError):
            tap._splice(self.part, self.disks, 6)
