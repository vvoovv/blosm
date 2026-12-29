"""Differential checks for bounded complete-width strip certificates."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets import strip_windows as sw, source_strip_containment as sc
from tested_python_streets import finite_containment as fc
from tested_python_streets.updates import drain_steps


def strip(count, polygon, holes=()):
    x = np.linspace(0., 10., count+1)
    high = np.stack((x, -np.ones_like(x)), axis=1)
    low = high + (0., 2.)
    cells = np.stack((high[:-1], high[1:], low[1:], low[:-1]), axis=1)
    return cells, high, low, np.asarray(polygon, float), holes, .002, .00175


class StripWindowTests(unittest.TestCase):
    def test_long_runs_require_an_unbroken_chain_of_shared_disks(self):
        x = np.linspace(0., 10., 161)
        edge = np.column_stack((x, np.full(len(x), -.999)))
        for gap in (False, True):
            if gap:
                edge[73, 1] = -.997
            args = strip(16, [(-1., -.999), *edge, (11., -.999), (11., 2.), (-1., 2.)])
            if gap:
                for method in (sc._ordered_cells_steps, sc._prove_cells_steps):
                    with self.assertRaisesRegex(sc.SourceStripContainmentError, 'exterior clips'):
                        drain_steps(method(*args, sc.SourceProofClassifier(), 9))
            else:
                with patch.object(sw, '_within_capsules', side_effect=AssertionError):
                    self.assertTrue(drain_steps(sw.prove_steps(*args, sc._distance)))

    def test_confirmed_endpoint_skips_replay_only_without_holes(self):
        args = strip(16, [(0., 0.), (10., 0.), (10., 2.), (0., 2.)])
        with patch.object(sc, '_ordered_cells_steps', side_effect=AssertionError):
            with self.assertRaisesRegex(sc.SourceStripContainmentError, 'exterior clips') as caught:
                drain_steps(sc._prove_cells_steps(*args, sc.SourceProofClassifier(), 13))
            self.assertEqual(caught.exception.section_id, 13)
        hole = np.array([(1., .25), (1., .5), (2., .5), (2., .25)])
        with patch.object(sc, '_ordered_cells_steps', wraps=sc._ordered_cells_steps) as ordered:
            with self.assertRaises(sc.SourceStripContainmentError):
                drain_steps(sc._prove_cells_steps(*args[:4], (hole,), *args[5:], sc.SourceProofClassifier(), 13))
            ordered.assert_called_once()

    def test_crossings_and_rays_include_duplicate_hits_and_distant_edges(self):
        xy = np.array([(0,0),(6,0),(6,4),(4,4),(4,1),(2,1),(2,4),(0,4)], float)
        rng = np.random.default_rng(849)
        for offset in (0., 900000.):
            loop = sw._Loop(xy+offset)
            a = np.vstack((xy, rng.uniform(-1, 7, (64, 2)))) + offset
            d = np.vstack((np.roll(xy, 1, axis=0), rng.uniform(-1, 7, (64, 2)))) + offset - a
            rows, cols = np.indices((len(a), len(xy))).reshape(2, -1)
            actual = sw._stations(a, d, loop, rows, cols)
            expected = fc._batch_stations(a, d, loop.xy, loop.edge, loop.length)
            for x, y in zip(actual, expected):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(loop.parity(a), sc._classify(a, loop.xy, 1e-10)[0])

    def test_shared_disk_and_yields(self):
        polygon = [(-1., -.999), (5., -.999), (11., -.999), (11., 2.), (-1., 2.)]
        args = strip(129, polygon)
        with patch.object(sw, '_within_capsules', side_effect=AssertionError):
            steps = sw.prove_steps(*args, sc._distance)
            for _ in range(3):
                next(steps)
            self.assertTrue(drain_steps(steps))

    def test_failure_identity_and_limits(self):
        outer = [(-1., -2.), (11., -2.), (11., 2.), (-1., 2.)]
        hole = np.array([(4.9999,-.0001),(4.9999,.0001),(5.0001,.0001),(5.0001,-.0001)])
        for args in (strip(20, outer, (hole,)), strip(16, [(0.,0.), (10.,0.), (10.,2.), (0.,2.)])):
            self.assertFalse(drain_steps(sw.prove_steps(*args, sc._distance)))
            errors = []
            for proof in (sc._ordered_cells_steps, sc._prove_cells_steps):
                with self.assertRaises(sc.SourceStripContainmentError) as caught:
                    drain_steps(proof(*args, sc.SourceProofClassifier(), 42))
                errors.append((str(caught.exception), caught.exception.section_id))
            self.assertEqual(errors[0], errors[1])
            self.assertEqual(errors[0][1], 42)
        with patch.object(sw, '_MAX_PAIRS', 1):
            args = strip(5, [(0., -1.), (10., -1.), (10., 1.), (0., 1.)])
            self.assertFalse(drain_steps(sw.prove_steps(*args, sc._distance)))
            drain_steps(sc._prove_cells_steps(*args, sc.SourceProofClassifier(), 1))

    def test_grazing_contacts_and_inlets(self):
        for delta in (-1e-7, -1e-12, 0., 1e-12, 1e-7):
            y = 1. - (.00175+delta)
            for width in (.00001, 2.):
                args = strip(17, [(-1.,-2.),(11.,-2.),(11.,2.),(5.+width,2.),
                                  (5.+width,y),(5.,y),(5.,2.),(-1.,2.)])
                try:
                    drain_steps(sc._ordered_cells_steps(*args, sc.SourceProofClassifier(), 1))
                except sc.SourceStripContainmentError:
                    self.assertFalse(drain_steps(sw.prove_steps(*args, sc._distance)))
                else:
                    drain_steps(sc._prove_cells_steps(*args, sc.SourceProofClassifier(), 1))
