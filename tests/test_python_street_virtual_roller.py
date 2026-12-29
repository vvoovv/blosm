"""Numerical invariants of the experimental virtual roller."""
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from profile_street_roller import PhaseClock, fixture_cases
from tested_python_streets.compound_surfaces import CompoundSurfaceBuilder
from tested_python_streets.height_slabs import HeightSlabs
from tested_python_streets.mesh import Mesh
from tested_python_streets.profiles import Crown
from tested_python_streets.updates import drain_steps
from tested_python_streets.virtual_roller import (
    PavementGraph, RollerRejected, _correct_steps, crown_tensor, trial_steps)


def grid():
    xy = np.array([(j, i) for i in range(-1, 2) for j in range(-1, 2)], dtype=float)
    xy[4] = [.13, -.09]
    xy[1, 0] = -.45
    xy[7, 0] = .34
    q = [[j, j+1, j+4, j+3] for j in (0, 1, 3, 4)]
    return Mesh(np.column_stack((xy, np.zeros(9))), q), np.arange(9) != 4


class TestWeights(unittest.TestCase):
    def test_tilted_plane_and_full_and_half_crowns(self):
        mesh, rim = grid()
        g = PavementGraph(mesh, rim)
        p = mesh.xyz[:, :2]
        plane = 12.5 + p @ [.05, -.03]
        self.assertAlmostEqual(g.average(plane)[4], plane[4], places=12)
        for half in (-1, 0, 1):
            profile = Crown(.08, 12.5, half)
            transverse = np.array([.6, .8])
            z = profile.datum + profile.value(2*(p @ transverse)/8.)
            tensor = np.tile(crown_tensor(profile, 8., transverse), (len(p), 1))
            self.assertAlmostEqual((g.average(z)+g.lift(tensor))[4], z[4], places=12)
            self.assertLess(g.average(z)[4], z[4])

    def test_invalid_rim_and_inversion(self):
        mesh, rim = grid()
        with self.assertRaises(RollerRejected):
            PavementGraph(mesh, ~rim)
        mesh.quads[0] = mesh.quads[0, ::-1]
        with self.assertRaises(RollerRejected):
            PavementGraph(mesh, rim)

    def test_distance_cannot_jump_a_gap(self):
        mesh, rim = grid()
        offset = mesh.xyz + [2.001, 0., 0.]
        both = Mesh(np.vstack((mesh.xyz, offset)), np.vstack((mesh.quads, mesh.quads+9)))
        graph = PavementGraph(both, np.tile(rim, 2))
        d, owner = drain_steps(graph.nearest_steps(np.arange(18) == 5))
        self.assertTrue(np.all(np.isinf(d[9:])))
        self.assertTrue(np.all(owner[9:] == -1))

    def test_locked_heights_and_local_slope_projection(self):
        mesh, rim = grid()
        mesh.xyz[4, 2] = .3
        rows = HeightSlabs(mesh.quads[:1], [[0., -1., 1., 0.]], [.07])
        with self.assertRaises(RollerRejected):
            drain_steps(_correct_steps(mesh, rim, rows, .1, 0., .3, 0))
        drain_steps(_correct_steps(mesh, rim, rows, .1, 0., .3, 8))
        self.assertLessEqual(mesh.quad_slopes().max(), .10000001)
        self.assertLessEqual(rows.violation(mesh.xyz[:, 2]), 1e-8)
        np.testing.assert_array_equal(mesh.xyz[rim, 2], 0.)

    def test_immutable_conflict(self):
        mesh, rim = grid()
        mesh.xyz[0, 2] = .3
        rows = HeightSlabs(mesh.quads[:1], [[1., -1., 0., 0.]], [.03])
        with self.assertRaisesRegex(RollerRejected, 'Locked entrance'):
            drain_steps(_correct_steps(mesh, rim, rows, .1, 0., .3, 8))


class TestFixture(unittest.TestCase):
    def test_comparison_does_not_change_chart(self):
        for context, group in fixture_cases():
            with self.subTest(case=context.network.uuid):
                builder = CompoundSurfaceBuilder(context.patterns)
                ref = builder.build(group, context)
                chart = ref.chart
                original = chart.mesh.xyz.copy()
                run = trial_steps(builder, chart, context)
                next(run)
                run.close()
                candidate = drain_steps(trial_steps(builder, chart, context, sweeps=5))
                np.testing.assert_array_equal(original, chart.mesh.xyz)
                np.testing.assert_array_equal(original[:, :2], candidate.mesh.xyz[:, :2])
                np.testing.assert_array_equal(chart.mesh.quads, candidate.mesh.quads)
                rim = list(chart.boundary_refs)
                np.testing.assert_array_equal(ref.physical_mesh.xyz[rim], candidate.mesh.xyz[rim])
                # Diagnostic regression bound for the initial prototype only.
                self.assertLess(np.max(abs(ref.physical_mesh.xyz[:, 2]-candidate.mesh.xyz[:, 2])), .010)

    def test_owner_replay_covers_nested_work(self):
        from profile_street_roller import network_case
        context, group = next(fixture_cases())
        report = network_case(context.network, group.members[0].id)
        phases = report['reference_seconds']
        for key in ('planning', 'layout', 'field', 'surface_other', 'assembly'):
            self.assertGreater(phases[key], 0.)
        self.assertEqual([trial['sweeps'] for trial in report['trials']], [5, 10, 20])
        self.assertTrue(all('max_height_mm' in item for item in report['trials']))

    def test_exclusive_time_and_unpatch(self):
        class Sample:
            @staticmethod
            def values():
                yield 1
                return 2

        original = Sample.values
        clock = PhaseClock()
        with clock.instrument(Sample, 'values', 'child'), patch(
                'profile_street_roller.perf_counter', side_effect=[0., 1., 3., 4., 10., 11., 14., 15.]):
            iterator = Sample.values()
            with clock.active('outer'):
                self.assertEqual(next(iterator), 1)
            with clock.active('outer'):
                self.assertEqual(drain_steps(iterator), 2)
        self.assertIs(Sample.values, original)
        self.assertEqual(clock.seconds, dict(outer=4., child=5.))


if __name__ == '__main__':
    unittest.main()
