"""Exact and local reuse during cooperative ownership planning."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import _python_street_package
from tested_python_streets import paths, planning_unions as pu
from tested_python_streets.model import Key
from tested_python_streets.regions import Region, RegionUnion, BoundaryIncidenceError
from tested_python_streets.updates import drain_steps


def circle(k, x, n=160):
    angle = np.arange(n) * (2*np.pi/n)
    return Region(Key('road', k), np.column_stack((x+np.cos(angle), np.sin(angle))))


def plan(*requests):
    def steps():
        result = []
        for operands in requests:
            result.append((yield from RegionUnion().build_steps(operands)))
        return result
    return paths.planning_frame_steps(steps())


def fingerprint(loops):
    return [(v.xy.tobytes(), v.spans) for v in loops]


class UnionTests(unittest.TestCase):
    def setUp(self):
        self.regions = (circle(1, 0), circle(2, 1.3), circle(3, 5), circle(4, 9))

    def test_retreat_and_changed_offsets(self):
        moved = (circle(1, -3, 170), *self.regions[1:])
        cases = (self.regions, moved, self.regions)
        expected = [fingerprint(RegionUnion().build(rs)) for rs in cases]
        hits = []
        original = pu._reuse

        def track(*args):
            result = original(*args)
            if result is not None:
                hits.append(len(result[0]))
            return result
        with patch.object(pu, '_reuse', track):
            loops = drain_steps(plan(*cases))
        self.assertEqual(expected, list(map(fingerprint, loops)))
        self.assertEqual(len(hits), 1)
        self.assertLess(hits[0], 650)
        self.assertIs(loops[0], loops[2])
        self.assertEqual(len(loops[1]), 4)

    def test_cancel_and_interleave(self):
        one, two = plan(self.regions), plan(self.regions, self.regions[::-1])
        next(one)
        next(two)
        self.assertIsNone(paths._planning_frames.get())
        one.close()
        a, b = drain_steps(two)
        self.assertIs(a, b)
        self.assertIsNot(a, drain_steps(plan(self.regions))[0])
        self.assertIsNone(paths._planning_frames.get())

    def test_budget_and_callback_bypass(self):
        def steps():
            yield from RegionUnion().build_steps(self.regions)
            value = yield from RegionUnion()._build_steps(self.regions, lambda g, cuts: True)
            self.assertIsNone(value)
            with self.assertRaisesRegex(ValueError, 'segment budget'):
                yield from RegionUnion(max_segments=50).build_steps(self.regions)
        drain_steps(paths.planning_frame_steps(steps()))

    def test_same_and_opposite_edges_and_hole(self):
        def box(k, x, y, w, h):
            a = np.array([[x,y], [x+w,y], [x+w,y+h], [x,y+h]], float)
            edges = np.roll(a, -1, axis=0)-a
            p = a[:, None] + np.arange(32)[None, :, None]*edges[:, None]/32
            return Region(Key('road', k), p.reshape(-1, 2))
        ring = (box(1,0,0,4,1), box(2,0,3,4,1), box(3,0,1,1,2), box(4,3,1,1,2))
        duplicate = (*ring, box(5,0,0,4,1))
        for rs in (ring, duplicate):
            loops = drain_steps(plan(rs))[0]
            self.assertEqual(fingerprint(loops), fingerprint(RegionUnion().build(rs)))
            self.assertEqual([x.hole for x in loops], [False, True])
        with self.assertRaises(BoundaryIncidenceError):
            drain_steps(plan((box(1,0,0,1,1), box(2,1,1,1,1))))

    def test_dense_guard_and_ambiguous_pairs(self):
        a = np.zeros((1025, 2))
        b = a + 1.
        group = SimpleNamespace(a=a, b=b, edge=b-a, epsilon=1.e-7)
        self.assertFalse(pu._vector_limit(group, a))
        self.assertIsNone(pu.paired_loops(group, None, None, np.zeros((24,2,2)), np.ones(24,bool)))

    def test_eviction(self):
        with patch.object(pu.UnionMemo, 'max_entries', 1):
            a, _, b = drain_steps(plan(self.regions, self.regions[1:], self.regions))
        self.assertIsNot(a, b)
        self.assertEqual(fingerprint(a), fingerprint(b))
