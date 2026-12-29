"""Planning cache isolation and positive-only open-chain certificates."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets import paths, strip_windows as sw
from tested_python_streets.mesh import Assembler, Mesh
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.conforming_boundary_refinement import _add_plain_run


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.path = object.__new__(paths.Path)
        self.calls = 0

        def compute(stations):
            self.calls += 1
            return tuple(np.stack((stations, stations), axis=1) for _ in range(3))

        self.path._frame = compute
        self.s = np.arange(10.)

    def work(self):
        result = self.path.frame(self.s)
        for array in result:
            array[:] = -50
        yield paths._planning_frames.get()
        for array in self.path.frame(self.s.copy()):
            np.testing.assert_array_equal(array[:, 0], self.s)
        return 42

    def test_interleaved_and_closed(self):
        first, second = (paths.planning_frame_steps(self.work()) for _ in range(2))
        a = next(first)
        self.assertIsNone(paths._planning_frames.get())
        self.assertIsNot(a, next(second))
        second.close()
        self.path.frame(self.s)
        with self.assertRaises(StopIteration) as done:
            next(first)
        self.assertEqual(done.exception.value, 42)
        self.assertEqual(self.calls, 3)
        self.assertIsNone(paths._planning_frames.get())

    def test_failure_and_limits(self):
        def fail():
            cache = paths._planning_frames.get()
            cache.max_bytes = 560
            for i in (0, 1, 0):
                self.path.frame(self.s+i)
            self.assertEqual(self.calls, 3)
            self.assertEqual(cache.size, 560)
            self.assertEqual(len(cache.entries), 1)
            raise ValueError('cancel')
            yield

        with self.assertRaisesRegex(ValueError, 'cancel'):
            next(paths.planning_frame_steps(fail()))
        self.assertIsNone(paths._planning_frames.get())


class GeometryTests(unittest.TestCase):
    def test_open_chain(self):
        poly = np.array([(0,0),(8,0),(8,6),(4,6),(4,3),(3.99999,3),(3.99999,6),(0,6)], float)
        proof = sw.ChainProof()
        a = np.array([[1., 4.]])
        for tol in (1e-7, .001):
            self.assertTrue(proof.accepts(a, a+(.5,0), poly, True, tol))
            # The 10 micrometre notch fits entirely in the wider boundary band.
            self.assertEqual(proof.accepts(a, a+(6,0), poly, True, tol), tol == .001)
            self.assertFalse(proof.accepts(a, a+(0,2.01), poly, True, tol))
            self.assertFalse(proof.accepts(a, a, poly, True, tol))
            with patch.object(sw, '_MAX_PAIRS', 0):
                self.assertFalse(proof.accepts(a, a+(0,2), poly, True, tol))

    def test_run_preserves_first_use_and_prior_keys(self):
        pattern = PatternLibrary().quad(1,1,1,1)
        order = np.array([{(0,0):0,(1,0):1,(1,1):2,(0,1):3}[tuple(p)] for p in pattern.uv])
        mesh = Mesh(np.array([(x,y,0.) for y in range(2) for x in range(301)]),
                    np.array([[i,i+1,i+302,i+301] for i in reversed(range(300))]))
        base, fast = Assembler(), Assembler()
        for builder in (base, fast):
            builder.add(mesh.xyz[[1]], [], [('vertex', 1)])
        for face in mesh.quads:
            ids = face[order]
            base.add(mesh.xyz[ids], pattern.quads, [('vertex', int(i)) for i in ids])
        for start in range(0, 300, 256):
            _add_plain_run(fast, mesh, mesh.quads[start:start+256], order, pattern)
        self.assertEqual(base.lookup, fast.lookup)
        np.testing.assert_array_equal(base.xyz, fast.xyz)
        np.testing.assert_array_equal(base.quads, fast.quads)
