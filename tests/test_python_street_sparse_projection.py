"""Compare local projection with the original full-set sweeps."""
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import sparse_projection as sparse
from tested_python_streets.height_slabs import HeightSlabs
from tested_python_streets.mesh import Mesh
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.slope_projection import SlopeProjection, ProjectionIterationBudgetError


def decline(*args):
    yield from ()


def cases():
    rng = np.random.default_rng(827941)
    for k in range(60):
        n = (5, 9, 13)[k % 3]
        grid = PatternLibrary().grid(n, n)
        uv = grid.uv.copy()
        fixed = np.any((uv == 0) | (uv == 1), axis=1)
        uv[~fixed] += rng.uniform(-.135/n, .135/n, (np.count_nonzero(~fixed), 2))
        angle = rng.uniform(-np.pi, np.pi)
        c, s = np.cos(angle), np.sin(angle)
        xy = ((uv - .5) * [n, n*.8]) @ np.array(((c, s), (-s, c))) + [8., -13.]
        datum = (0., .04, 18.375, 0.)[k % 4]
        z = np.full(len(uv), datum)
        ids = rng.choice(np.flatnonzero(~fixed), 1 + k % 3, replace=False)
        z[ids] += rng.uniform(.075, .12, len(ids))
        options = dict(datum=datum, ceiling=datum+.12, maximum_slope=float(rng.uniform(.053, .103)))
        if k % 4 == 0:
            floor = np.full(len(z), datum)
            floor[np.flatnonzero(~fixed)[0]] += .025
            options['minimum_heights'] = floor
        if k % 9 == 0:
            options['feasibility_slope'] = options['maximum_slope'] * 1.02
        yield Mesh(np.column_stack((xy, z)), grid.quads), fixed, options


def window_case():
    grid = PatternLibrary().grid(32, 32)
    xy = grid.uv * 32.
    fixed = np.any((xy == 0.) | (xy == 32.), axis=1)
    z = np.full(len(xy), .04)
    z[(xy[:, 0] % 8 == 3) & (xy[:, 1] % 8 == 3)] += .12
    floor = np.full_like(z, .04)
    floor[np.argmin(np.sum((xy - (16, 16))**2, axis=1))] += .075
    # The slab groups share a free vertex. The second one also reaches
    # outside the initial set of slope violations.
    vertices = np.array([[np.argmin(np.sum((xy - point)**2, axis=1)) for point in points]
                         for points in (((3, 3), (4, 3), (4, 4), (3, 4)),
                                        ((4, 3), (15, 13), (16, 13), (16, 14)))])
    slabs = HeightSlabs(vertices, np.array([[1., -1., 0., 0.]]*2), np.array([.01, .001]))
    return Mesh(np.column_stack((xy, z)), grid.quads), fixed, dict(
        datum=.04, ceiling=.17, maximum_slope=.058, height_slabs=slabs, minimum_heights=floor)


def outcome(solver, mesh, fixed, options):
    try:
        result, report = solver.solve(mesh, fixed, **options)
        return result.xyz, report, None
    except ProjectionIterationBudgetError as exc:
        return exc.candidate.xyz, exc.report, str(exc)


class WindowProjectionTests(unittest.TestCase):
    def compare(self, reference, actual):
        np.testing.assert_array_equal(reference[0], actual[0])
        self.assertEqual(reference[1:], actual[1:])

    def test_multiple_windows_and_last_candidate_match_dense(self):
        mesh, fixed, options = window_case()
        for iterations in (9, 300):
            solver = SlopeProjection(max_iterations=iterations)
            with patch.object(sparse, 'trial_steps', decline):
                expected = outcome(solver, mesh, fixed, options)
            self.assertEqual(expected[-1] is None, iterations == 300)
            sizes = []
            prepare = sparse._prepare

            def watch(*args):
                sizes.append(int(args[0].sum()))
                return prepare(*args)

            with patch.object(sparse, '_prepare', watch), patch.object(
                    solver, 'project', side_effect=AssertionError('unexpected dense solve')):
                actual = outcome(solver, mesh, fixed, options)
            self.assertGreater(sizes[0], 96)
            self.assertGreater(len(sizes), 1)
            self.compare(expected, actual)

    def test_late_decline_discards_corrections_and_cancellation_does_not_mutate(self):
        mesh, fixed, options = window_case()
        original = mesh.xyz.copy()
        solver = SlopeProjection(max_iterations=23)
        with patch.object(sparse, 'trial_steps', decline):
            expected = outcome(solver, mesh, fixed, options)
        prepare = sparse._prepare
        checkpoints = []

        def decline_on_checkpoint(*args):
            if args[-2]:
                checkpoints.append(len(args[-2]))
                raise sparse._Decline
            return prepare(*args)

        with patch.object(sparse, '_prepare', decline_on_checkpoint), patch.object(
                solver, 'project', wraps=solver.project) as full:
            actual = outcome(solver, mesh, fixed, options)
            self.assertTrue(full.called)
            self.assertEqual(len(checkpoints), 1)
        self.compare(expected, actual)
        steps = solver.solve_steps(mesh, fixed, **options)
        for _ in range(12):
            next(steps)
        steps.close()
        np.testing.assert_array_equal(mesh.xyz, original)
        self.compare(expected, outcome(solver, mesh, fixed, options))

    def test_slab_only_start_expands_at_a_new_location(self):
        mesh, fixed, options = window_case()
        mesh.xyz[:, 2] = .04
        options.pop('minimum_heights')
        options['height_slabs'] = HeightSlabs(np.array([[100, 0, 1, 2]]),
            np.array([[1., -3., 0., 0.]]), np.zeros(1))
        options['maximum_slope'] = .095
        solver = SlopeProjection(max_iterations=17)
        with patch.object(sparse, 'trial_steps', decline):
            expected = outcome(solver, mesh, fixed, options)
        self.compare(expected, outcome(solver, mesh, fixed, options))

    def test_reuse_only_on_equivalent_initial_projection(self):
        from tested_python_streets.compound_surfaces import _InitialProjection, CompoundSurfaceBuilder
        from tested_python_streets.updates import drain_steps
        mesh, fixed, options = next(cases())
        solver = SlopeProjection()
        result, report = solver.solve(mesh, fixed, **{**options, 'minimum_heights': None})
        datum, ceiling, limit = (options[k] for k in ('datum', 'ceiling', 'maximum_slope'))
        signature = _InitialProjection.signature(solver, datum, ceiling, limit)
        prior = _InitialProjection(mesh, fixed, signature, result, report)
        floors = np.full(len(fixed), datum)
        with patch.object(solver, 'solve_steps', side_effect=AssertionError('repeated solve')):
            reused, evidence = drain_steps(CompoundSurfaceBuilder._coupled_projection_steps(
                solver, mesh, fixed, datum=datum, ceiling=ceiling, limit=limit, floors=floors,
                previous=prior))
        np.testing.assert_array_equal(reused.xyz, result.xyz)
        self.assertEqual(evidence, report)
        self.assertFalse(np.shares_memory(reused.xyz, result.xyz))
        for changed in (dict(floors=options['minimum_heights']), dict(fixed=~fixed),
                        dict(limit=limit*.999), dict(projector=SlopeProjection(max_iterations=12)),
                        dict(mesh=mesh.with_positions(mesh.xyz + 1e-10))):
            args = dict(projector=solver, mesh=mesh, fixed=fixed, datum=datum, ceiling=ceiling,
                        limit=limit, floors=floors)
            self.assertFalse(prior.matches(**{**args, **changed}))

    def test_reused_exhaustion_still_requires_the_feasibility_retry(self):
        from test_python_street_height_projection import tilted_peak_grid
        from tested_python_streets.compound_surfaces import _InitialProjection, CompoundSurfaceBuilder
        from tested_python_streets.updates import drain_steps
        mesh, fixed = tilted_peak_grid()
        solver = SlopeProjection(max_iterations=3)
        params = dict(datum=0., ceiling=.2, limit=.05, floors=np.zeros(len(fixed)))
        expected, report = CompoundSurfaceBuilder._coupled_projection(solver, mesh, fixed, **params)
        with self.assertRaises(ProjectionIterationBudgetError) as caught:
            solver.solve(mesh, fixed, datum=0., ceiling=.2, maximum_slope=.05)
        error = caught.exception
        prior = _InitialProjection(mesh, fixed, _InitialProjection.signature(solver, 0., .2, .05),
                                   error.candidate, error.report, str(error))
        with patch.object(solver, 'solve_steps', wraps=solver.solve_steps) as solve:
            result, actual = drain_steps(CompoundSurfaceBuilder._coupled_projection_steps(
                solver, mesh, fixed, previous=prior, **params))
            self.assertEqual(solve.call_count, 1)
            self.assertEqual(solve.call_args.kwargs['feasibility_slope'], .05)
        np.testing.assert_array_equal(result.xyz, expected.xyz)
        self.assertEqual(actual, report)


class SparseProjectionTests(unittest.TestCase):
    def test_seeded_solutions_and_exhaustion_preserve_reference(self):
        solver = SlopeProjection(max_iterations=210)
        for k, (mesh, fixed, options) in enumerate(cases()):
            with self.subTest(case=k):
                before = mesh.xyz.copy()
                with patch.object(sparse, 'trial_steps', decline):
                    try:
                        expected, report = solver.solve(mesh, fixed, **options)
                        failed = False
                    except ProjectionIterationBudgetError as exc:
                        expected, report, failed = exc.candidate, exc.report, True
                if failed:
                    with self.assertRaises(ProjectionIterationBudgetError) as caught:
                        solver.solve(mesh, fixed, **options)
                    result, actual = caught.exception.candidate, caught.exception.report
                else:
                    result, actual = solver.solve(mesh, fixed, **options)
                np.testing.assert_array_equal(result.xyz, expected.xyz)
                np.testing.assert_array_equal(mesh.xyz, before)
                self.assertEqual(actual, report)

    def test_sparse_success_and_forced_restart(self):
        mesh, fixed, options = next(cases())
        solver = SlopeProjection()
        with patch.object(solver, 'project', side_effect=AssertionError('unexpected dense solve')):
            result, _ = solver.solve(mesh, fixed, **options)
        with patch.object(sparse, '_MAX_ROWS', 0), patch.object(solver, 'project', wraps=solver.project) as full:
            retry, _ = solver.solve(mesh, fixed, **options)
            self.assertTrue(full.called)
        np.testing.assert_array_equal(result.xyz, retry.xyz)

    def test_interval_catches_transient_slope(self):
        co = np.zeros((1, 4, 2, 4))
        co[0, 0, 0, :2] = [-1., 1.]
        low = np.zeros((1, 4))
        high = low.copy()
        high[0, 1] = .12
        self.assertFalse(sparse._uncertain(co, low, low, .1).any())
        self.assertTrue(sparse._uncertain(co, low, high, .1)[0, 0])

    def test_expansion_starts_again_with_zero_corrections(self):
        sizes = []
        prepare = sparse._prepare

        def watch(*args):
            local, remap, co, rows = prepare(*args)
            sizes.append(len(rows))
            for row in rows:
                self.assertEqual(row[-1], [0.] * 4)
            return local, remap, co, rows

        for mesh, fixed, options in cases():
            sizes.clear()
            with patch.object(sparse, '_prepare', watch):
                result, report = SlopeProjection().solve(mesh, fixed, **options)
            if len(sizes) > 1:
                self.assertTrue(all(a < b for a, b in zip(sizes, sizes[1:])))
                with patch.object(sparse, 'trial_steps', decline):
                    expected, reference = SlopeProjection().solve(mesh, fixed, **options)
                np.testing.assert_array_equal(result.xyz, expected.xyz)
                self.assertEqual(report, reference)
                return
        self.fail('No synthetic case expanded the working set')

    def test_tight_memory_uses_dense_path(self):
        mesh, fixed, options = next(cases())
        budget = len(mesh.quads)*2048 + len(mesh.xyz)*96
        with patch.object(sparse, 'trial_steps', side_effect=AssertionError('unexpected trial')):
            SlopeProjection(memory_bytes=budget).solve(mesh, fixed, **options)

    def test_cancellation_inside_trial_leaves_input_untouched(self):
        mesh, fixed, options = next(cases())
        before = mesh.xyz.copy()
        steps = SlopeProjection().solve_steps(mesh, fixed, **options)
        next(steps)
        next(steps)
        steps.close()
        np.testing.assert_array_equal(mesh.xyz, before)
