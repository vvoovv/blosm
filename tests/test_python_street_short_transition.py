"""A nearby junction can leave less than two usable transition rows."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from _python_street_fixtures import clearance_fixture_networks
from test_python_street_dimensional_bundles import reverse_sections
from tested_python_streets import model
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.model import Key
from tested_python_streets.transitions import SectionTransition, TransitionClearance, TransitionRatioError
from tested_python_streets.updates import BuildContext, drain_steps


def sample(length=5.075):
    base = clearance_fixture_networks(model)[0]
    sections = tuple(replace(s, points=((0., 0., 0.), (.5*length, 0., 0.), (length, 0., 0.)), width=3.5)
                     if s.id == 1 else replace(s, points=((length, 0., 0.), *s.points[1:]), width=7., offset=0.)
                     if s.id == 2 else s for s in base.sections)
    return replace(base, sections=sections, furniture=(replace(base.furniture[0], station=length-.05),))


def snapshot(result):
    return ({key: (part.mesh.xyz.tobytes(), part.mesh.quads.tobytes(), part.mesh.uv_layers['UVMap'].tobytes())
             for key, part in result.products.items() if getattr(part, 'mesh', None) is not None},
            result.products[Key('placement', 81)])


class ShortTransitionTests(unittest.TestCase):
    def test_both_ends_and_explicit_limit(self):
        for reversed_ids in (set(), {1, 2}):
            net = reverse_sections(sample(), reversed_ids)
            backend = PythonMeshBackend(net.settings)
            result = backend.prepare(net)
            plan = result.products[Key('seam_surface', 6)].plan
            row, = plan.certification['clearance_constraints']
            self.assertAlmostEqual(row['preferred_clearance'], .175)
            self.assertAlmostEqual(row['clearance'], .1)
            self.assertAlmostEqual(row['retained_length'], .1)
            index = plan.source_index(1)
            self.assertAlmostEqual(plan.distances[index], .1)
            for key in (Key('road', 1), Key('seam_mesh', 6)):
                mesh = result.products[key].mesh
                self.assertLess(mesh.validate()['maximum_edge_ratio'], 8.)
                self.assertLess(mesh.with_positions(mesh.xyz.astype('f').astype('d')).validate()['maximum_edge_ratio'], 8.)
            ctx = BuildContext(net, result.products, backend.patterns)
            cap = TransitionClearance.build(ctx, plan.approaches, net.intersections)
            with self.assertRaises(TransitionRatioError):
                SectionTransition.solve(ctx, net.connections[0], plan.approaches, cap)
            self.assertAlmostEqual(cap.limits[index], .025)

    def test_unusable_retained_strip_preserves_original_refusal(self):
        net = sample()
        backend = PythonMeshBackend(net.settings)
        result = backend.prepare(net)
        ctx = BuildContext(net, result.products, backend.patterns)
        plan = result.products[Key('seam_surface', 6)].plan
        with patch('tested_python_streets.road_grading.valid_road_grid', return_value=False):
            with self.assertRaises(TransitionRatioError) as failure:
                SectionTransition.solve_layout(ctx, net.connections[0], plan.approaches, net.intersections)
        self.assertIn('Retained road strip', str(failure.exception.__cause__))

    def test_competing_mouth_and_no_space(self):
        arm = SimpleNamespace(source=SimpleNamespace(id=1), end=1, length=5.)
        def constraint(r):
            return dict(section=1, end=1, remaining_source_length=r, clearance=.175,
                        maximum_distance=r-.175)
        cap = TransitionClearance(np.array([.025]), (constraint(.24), constraint(.2)))
        self.assertAlmostEqual(cap.balanced([arm]).limits[0], .1)
        self.assertNotIn('preferred_clearance', cap.constraints[0])
        for r in (.15, .175, .35, 2.):
            self.assertIsNone(TransitionClearance(np.array([max(0., r-.175)]),
                                                  (constraint(r),)).balanced([arm]))

    def test_neighbor_edit_and_restore(self):
        net = sample()
        backend = PythonMeshBackend(net.settings)
        pending = backend.prepare_steps(net)
        next(pending)
        pending.close()
        first = drain_steps(backend.prepare_steps(net))
        self.assertEqual(snapshot(first), snapshot(PythonMeshBackend(net.settings).prepare(net)))
        backend.commit(first)
        self.assertFalse(backend.prepare(net).rebuilt)
        changed = replace(net, sections=tuple(replace(s, width=5.25) if s.id == 3 else s for s in net.sections))
        revised = drain_steps(backend.prepare_steps(changed))
        self.assertIn(Key('seam_layout', 6), revised.rebuilt)
        row, = revised.products[Key('seam_surface', 6)].plan.certification['clearance_constraints']
        self.assertNotIn('preferred_clearance', row)
        self.assertAlmostEqual(row['clearance'], .175)
        self.assertIs(first.products[Key('road', 5)], revised.products[Key('road', 5)])
        self.assertEqual(snapshot(revised), snapshot(PythonMeshBackend(changed.settings).prepare(changed)))
        backend.commit(revised)
        self.assertEqual(snapshot(backend.prepare(net)), snapshot(first))
