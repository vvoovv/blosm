"""Numerical equivalence and failure boundaries for shared junction work."""
import heapq
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import _python_street_package
from tested_python_streets import native_contact_surface, source_body_heights
from tested_python_streets.compound_surfaces import CompoundSurfaceBuilder
from tested_python_streets.drainage import BoundaryDrainage
from tested_python_streets.mesh import Mesh
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.source_body_references import BodyGuideLimits, BodyWork, SourceBodyUnavailable
from tested_python_streets.source_curb_sectors import CoreDeferral
from tested_python_streets.updates import drain_steps


def reference_flood(mesh, fixed):
    neighbors = [set() for _ in mesh.xyz]
    for face in mesh.quads.tolist():
        for i, j in zip(face, face[1:] + face[:1]):
            neighbors[i].add(j)
            neighbors[j].add(i)
    levels = mesh.xyz[:, 2].copy()
    reached = fixed.copy()
    heap = [(levels[i], i) for i in np.flatnonzero(fixed)]
    heapq.heapify(heap)
    while heap:
        z, i = heapq.heappop(heap)
        for j in neighbors[i]:
            if not reached[j]:
                reached[j] = True
                levels[j] = max(levels[j], z)
                heapq.heappush(heap, (levels[j], j))
    return neighbors, levels


class SurfaceChecks(unittest.TestCase):
    def test_ordered_graph_and_spill(self):
        rng = np.random.default_rng(42)
        solver = BoundaryDrainage()
        for w, h in ((4, 3), (28, 12), (501, 2)):
            grid = PatternLibrary().grid(w, h)
            xy = grid.uv * [w, h]
            rim = ((grid.uv == 0.) | (grid.uv == 1.)).any(1)
            for z in (xy[:, 0], np.zeros(len(xy)), rng.normal(size=len(xy)),
                      rng.integers(-3, 5, size=len(xy)), ((xy - [w/2, h/2])**2).sum(1)):
                mesh = Mesh(np.column_stack((xy, z)), grid.quads)
                for fixed in (rim, np.arange(len(xy)) == 0, rng.random(len(xy)) < .25):
                    neighbors, expected = reference_flood(mesh, fixed)
                    offsets, target, _ = solver._graph(mesh, fixed)
                    self.assertEqual([sorted(row) for row in neighbors],
                                     [target[a:b].tolist() for a, b in zip(offsets, offsets[1:])])
                    np.testing.assert_array_equal(solver.fill(mesh, fixed)[0], expected)

    def test_disconnected_or_isolated_without_outlet(self):
        grid = PatternLibrary().grid(20, 20)
        xyz = np.column_stack((grid.uv, grid.uv[:, 0]))
        for faces in (grid.quads, np.vstack((grid.quads, grid.quads+len(xyz)))):
            mesh = Mesh(np.vstack((xyz, xyz+[2., 0., 0.])), faces)
            with self.assertRaisesRegex(ValueError, 'no fixed drainage outlet'):
                BoundaryDrainage().fill(mesh, np.arange(len(mesh.xyz)) == 0)

    def test_entrance_owner_must_be_unique(self):
        mesh = Mesh([[0, 0, 0], [1, 0, .1], [1, 1, .1], [0, 1, 0], [2, 0, .2], [2, 1, .2]],
                    [[0, 1, 2, 3], [1, 4, 5, 2]])
        fixed = np.array([True, True, True, False, False, False])
        port = SimpleNamespace(vertices=[0, 1])
        condition = SimpleNamespace(xy=mesh.xyz[:, :2], ports=[port])
        check = CompoundSurfaceBuilder.projection_checks
        self.assertEqual(check(mesh, fixed, [condition])['maximum_entrance_longitudinal_slope'], 0.)
        for port.vertices in ([1, 2], [0, 2]):
            with self.assertRaisesRegex(ValueError, 'profile edge'):
                check(mesh, fixed, [condition])


class ContactTests(unittest.TestCase):
    def test_reuse_recharges_and_checks_inputs(self):
        cache = source_body_heights.ContactCache()
        polygon = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        sources = [SimpleNamespace(region=SimpleNamespace(xy=polygon))]
        block = polygon[None].copy()
        work = BodyWork(BodyGuideLimits())
        def classify(work, clearance=.001):
            self.assertTrue(cache.bind(sources))
            return drain_steps(cache.classify_steps(block, (0,), sources, polygon.min(0)[None],
                                                     polygon.max(0)[None], work, clearance))
        with patch.object(source_body_heights, '_contact_block_steps',
                          wraps=source_body_heights._contact_block_steps) as compute:
            self.assertEqual(classify(work)[0].tolist(), [0])
            self.assertEqual(classify(work)[0].tolist(), [0])
            self.assertEqual(work.used['pairs'], 2)
            self.assertEqual(compute.call_count, 1)
            small = BodyWork(BodyGuideLimits(maximum_pairs=1))
            small.charge('pairs', 1)
            with self.assertRaises(SourceBodyUnavailable):
                classify(small)
            classify(work, .002)
            block += 3.
            self.assertEqual(len(classify(work)[0]), 0)
            polygon += 3.
            self.assertEqual(classify(work)[0].tolist(), [0])
            self.assertEqual(compute.call_count, 4)
            self.assertLessEqual(cache.used, cache.maximum_bytes)

    def test_core_deferral_requires_both_spacing_tests_and_large_candidate(self):
        trial = CoreDeferral()
        def eligible(short, large, faces):
            ring = np.array([[0., 0.], [short, 0.], [short, large], [0., large]])
            return trial.try_defer(ring, 1., SimpleNamespace(quads=range(faces)))
        self.assertFalse(eligible(1./32., 2., 101))
        self.assertFalse(eligible(.01, .22, 101))
        self.assertFalse(eligible(.01, .3, 100))
        self.assertTrue(eligible(.01, .3, 101))
        self.assertEqual(trial.count, 1)

    def test_late_failure_retries_only_after_a_deferral(self):
        for defer, retry_fails in ((False, False), (True, False), (True, True)):
            calls = []
            def finish(*args):
                trial = args[-1]
                calls.append(trial)
                yield
                if trial is not None:
                    trial.count = int(defer)
                    raise ValueError('height failure')
                if retry_fails:
                    raise ValueError('original failure')
                return 'qualified'
            with patch.object(native_contact_surface, '_finish_steps', finish):
                steps = native_contact_surface._contact_chart_steps(*([None]*9))
                if not defer or retry_fails:
                    with self.assertRaisesRegex(ValueError, 'original failure' if retry_fails else 'height failure'):
                        drain_steps(steps)
                else:
                    self.assertEqual(drain_steps(steps), 'qualified')
            self.assertEqual(len(calls), 2 if defer else 1)
            if defer:
                self.assertIsNone(calls[-1])


if __name__ == '__main__':
    unittest.main()
