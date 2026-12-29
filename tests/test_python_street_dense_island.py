"""Protection of native controls and both rims during dense island construction."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import dense_island as dense, ownership
from tested_python_streets.compound_cycles import PolylineCurb
from tested_python_streets.compounds import CompoundGroup, RimSegment, RimSpan
from tested_python_streets.direct_quad_layout import early_candidates
from tested_python_streets.model import Key, Section
from tested_python_streets.paths import Path
from tested_python_streets.regions import BoundaryLoop
from tested_python_streets.source_curb_coordinates import CurbCoordinates
from tested_python_streets.updates import drain_steps


def bank(mode=3):
    path = Path(Section(1, 1, ((0., 0., 0.), (5., .1, 0.), (10., 0., 0.)),
                        width=4., interpolation=mode))
    t = np.linspace(0., path.length, 4101)
    curve = PolylineCurb(path.point(t, 2.))
    curve.source_coordinates = CurbCoordinates(path, t, np.full(len(t), 2.), np.ones(len(t)),
                                               maximum_chord_error=.00025)
    return path, curve


def group():
    path, curve = bank()
    key = Key('cycle_strip', 1)
    src = SimpleNamespace(region=SimpleNamespace(owner=key), layout=SimpleNamespace(boundaries=(curve,)))
    u = curve.stations/curve.length
    spans = tuple(RimSpan(key, RimSegment('curb', 0, a, b)) for a, b in zip(u, u[1:]))
    mouth = RimSpan(key, RimSegment('mouth', 0, 0., 1.))
    outer = BoundaryLoop(np.vstack((curve.points, [[10., 6.], [0., 6.]])), spans+(mouth,)*3)
    island = Key('cycle_corner', 2)
    side = tuple(RimSpan(island, RimSegment('curb', i, 0., 1.)) for i in range(4))
    hole = BoundaryLoop(np.array([[3., 3.], [3., 4.], [4., 4.], [4., 3.]]), side)
    members = tuple(Key('intersection', i) for i in (1, 2))
    g = CompoundGroup(members, (SimpleNamespace(section_id=1),), (src,), (outer, hole),
                      SimpleNamespace(source_cycle_full_width_proof=True))

    class Context(dict):
        network = SimpleNamespace(settings=SimpleNamespace(curve_tolerance=.005, spacing=.7))

    return Context({Key('path', 1): path}), g


def multiple():
    ctx, g = group()
    g.physical_layout.source_cycle_proofs = {}
    second = replace(g.loops[1], xy=g.loops[1].xy + [3., 0.])
    return ctx, replace(g, loops=g.loops+(second,))


def abrupt():
    from tested_python_streets.corner_patch import _PreparedCurve
    ctx, g = group()
    g.physical_layout.source_cycle_proofs = {}
    outer, island = g.loops
    xy = outer.xy[[0, 100, 101, 4100, 4101, 4102]]
    owner = Key('cycle_corner', 3)
    src = SimpleNamespace(region=SimpleNamespace(owner=owner),
                          layout=SimpleNamespace(boundaries=(_PreparedCurve(xy[1:3]),)))
    bank = g.footprints[0].region.owner
    spans = (RimSpan(bank, RimSegment('curb', 0, 0., 100/4100)),
             RimSpan(owner, RimSegment('curb', 0, 0., 1.)),
             RimSpan(bank, RimSegment('curb', 0, 101/4100, 1.))) + outer.spans[-3:]
    return ctx, replace(g, loops=(BoundaryLoop(xy, spans), island), footprints=g.footprints+(src,))


class DenseExteriorTests(unittest.TestCase):
    def test_single_corner_proofs_and_exclusions(self):
        _, g = abrupt()
        self.assertEqual(early_candidates(g, .7, None, compact=True), (dense.dense_exterior_steps,))
        for flag in ('partial_bundle_width_proof', 'generated_curb_prepared_neighbor_guard'):
            setattr(g.physical_layout, flag, True)
            self.assertFalse(dense.dense_exterior(g, .7))
            delattr(g.physical_layout, flag)
        self.assertEqual(dense._corner_jump(g, np.array([64., 1., 64., 1., 1., 1.])), 0.)
        g.physical_layout.source_cycle_full_width_proof = None
        self.assertFalse(dense.dense_exterior(g, .7))

    def test_interior_marks_and_strict_final_check(self):
        mesh = SimpleNamespace(xyz=np.zeros((6, 3)), seams={0: np.array([4, 5])},
                               quads=np.array([[0, 1, 2, 3], [3, 2, 4, 5]]))
        marks = dense._focused_marks(mesh, np.array([True, True]), mesh.seams[0])
        np.testing.assert_array_equal(marks, [False, True, False, True, False, False])
        with patch('tested_python_streets.fan_curvature._outliers',
                   return_value=(np.array([.07, 0.]), np.array([.011, 0.]))):
            dense.check_rims(mesh)
            with self.assertRaisesRegex(ValueError, 'severe twist'):
                dense.check_rims(mesh, interior=True)

    def test_select_unpaired_multiple_islands(self):
        _, g = multiple()
        self.assertEqual(early_candidates(g, .7, None, compact=True), (dense.dense_exterior_steps,))
        self.assertFalse(early_candidates(g, .7, None, compact=True, source_heights=False))
        self.assertFalse(early_candidates(g, .7, None))
        self.assertFalse(dense.dense_exterior(g, .001))
        self.assertFalse(dense.dense_exterior(g, np.nan))
        g.physical_layout.source_cycle_proofs = {1: True}
        self.assertTrue(dense.dense_exterior(g, .7))
        for flag in ('extended_source_pool', 'one_sided_source_preparation', 'native_original_circle_fillets',
                     'finite_scope_source_proof', 'source_rim_normalization', 'coupled_source_owner_proofs'):
            setattr(g.physical_layout, flag, True)
            self.assertFalse(dense.dense_exterior(g, .7))
            delattr(g.physical_layout, flag)
        del g.physical_layout.source_cycle_proofs
        self.assertFalse(dense.dense_exterior(g, .7))
        g.physical_layout.source_cycle_proofs = {}
        g.physical_layout.source_cycle_full_width_proof = None
        self.assertFalse(dense.dense_exterior(g, .7))

    def test_keep_both_original_islands_and_budget(self):
        ctx, g = multiple()
        result, info = drain_steps(dense._reduce_steps(g, ctx, .7, exterior_only=True))
        for old, new in zip(g.loops[1:], result.loops[1:]):
            self.assertIs(old, new)
        self.assertEqual(info['reduced_edges'], sum(len(loop.xy) for loop in result.loops))
        self.assertLess(info['reduced_edges'], 200)
        with patch.object(dense.islands, '_MAX_RIM', info['reduced_edges']-1):
            with self.assertRaisesRegex(ValueError, 'rim budget'):
                drain_steps(dense._reduce_steps(g, ctx, .7, exterior_only=True))

    def test_decline_if_one_hole_leaves_exterior(self):
        ctx, g = multiple()
        outside = replace(g.loops[-1], xy=g.loops[-1].xy + [10., 0.])
        with self.assertRaisesRegex(ValueError, 'leaves its exterior'):
            drain_steps(dense._reduce_steps(replace(g, loops=g.loops[:-1]+(outside,)), ctx, .7,
                                           exterior_only=True))

    def test_cancel_and_retry_original_input(self):
        for factory in (multiple, abrupt):
            with self.subTest(factory=factory):
                self._cancel_and_retry(*factory())

    def _cancel_and_retry(self, ctx, g):
        product = ownership.CompoundProduct
        calls = []

        def trial(context, owner, original, source_heights, policy):
            self.assertIs(original, g)
            calls.append(policy)
            yield
            if policy:
                raise ValueError('rejected chart')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))

        with patch.object(product, '_attempt_steps', side_effect=trial), patch(
                'tested_python_streets.cycle_dimensional_retry.certify_layout_steps',
                side_effect=lambda *args: iter(())) as proof:
            steps = product.build_steps(ctx, g.members[0], g, source_heights=True)
            next(steps)
            steps.close()
            product.build(ctx, g.members[0], g, source_heights=True)
            self.assertEqual(calls, [dense.dense_exterior_steps, dense.dense_exterior_steps, None])
            proof.side_effect = ValueError('original width')
            with self.assertRaisesRegex(ValueError, 'original width'):
                product.build(ctx, g.members[0], g, source_heights=True)
            self.assertEqual(len(calls), 3)


class DenseIslandTests(unittest.TestCase):
    def test_select_only_dense_unpaired_cycles(self):
        _, g = group()
        self.assertEqual(early_candidates(g, .7, None, compact=True), (dense.dense_island_steps,))
        self.assertFalse(early_candidates(g, .7, None))
        self.assertFalse(early_candidates(g, .7, None, compact=True, source_heights=False))
        self.assertFalse(dense.eligible(replace(g, loops=g.loops+(g.loops[1],)), .7))
        self.assertFalse(dense.eligible(g, .001))
        g.physical_layout.extended_source_pool = True
        self.assertFalse(dense.eligible(g, .7))

    def test_reduction_is_private_and_retains_contacts(self):
        ctx, g = group()
        orig = g.loops[0].xy.copy()
        steps = dense._reduce_steps(g, ctx, .7)
        next(steps)
        steps.close()
        result, info = drain_steps(dense._reduce_steps(g, ctx, .7))
        self.assertLess(info['reduced_edges'], 200)
        self.assertLessEqual(info['combined_error'], .00065)
        self.assertIsNot(g.physical_layout, result.physical_layout)
        np.testing.assert_array_equal(orig, g.loops[0].xy)
        np.testing.assert_array_equal(orig[[0, -3, -2, -1]], result.loops[0].xy[[0, -3, -2, -1]])
        np.testing.assert_array_equal(g.loops[1].xy, result.loops[1].xy)

    def test_exact_and_reversing_parameters(self):
        _, curve = bank(0)
        self.assertFalse(dense._smooth_bank(curve, 0., 1.))
        with self.assertRaisesRegex(ValueError, 'nonincreasing'):
            list(dense._chords(curve.points[:3], np.array([0., .2, .1]), curve, .0004, .5))

    def test_roundoff_uses_original_knot(self):
        curve = PolylineCurb(np.array([[0., 0.], [.5+1e-13, 0.], [1., 0.]]))
        points, values, _ = next(dense._chords(curve.points, curve.stations, curve, .0004, .5))
        self.assertEqual(values[1], curve.stations[1])
        np.testing.assert_array_equal(points[1], curve.points[1])

    def test_severe_twist_on_hole(self):
        mesh = SimpleNamespace(seams={0: np.arange(4), 1: np.arange(4, 8)},
                               quads=np.array([[4, 5, 8, 9]]))
        with patch('tested_python_streets.fan_curvature._outliers',
                   return_value=(np.array([.07]), np.array([.011]))):
            with self.assertRaisesRegex(ValueError, 'severe rim'):
                dense.check_rims(mesh)

    def test_only_speculative_failure_retries(self):
        ctx, g = group()
        calls = []

        def trial(context, owner, original, source_heights, policy):
            calls.append(policy)
            self.assertIs(original, g)
            yield
            if policy:
                raise ValueError('rejected island')
            return SimpleNamespace(pavement=SimpleNamespace(metadata={}))

        def proof(*args):
            yield
            return True

        product = ownership.CompoundProduct
        with patch.object(product, '_attempt_steps', side_effect=trial), patch(
                'tested_python_streets.cycle_dimensional_retry.certify_layout_steps', side_effect=proof) as check:
            product.build(ctx, g.members[0], g, source_heights=True)
            self.assertEqual(calls, [dense.dense_island_steps, None])
            check.side_effect = ValueError('invalid original')
            with self.assertRaisesRegex(ValueError, 'invalid original'):
                product.build(ctx, g.members[0], g, source_heights=True)
            self.assertEqual(len(calls), 2)
