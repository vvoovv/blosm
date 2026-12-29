"""Dimensional changes inside junctions retain the terminal bank profile."""
from copy import copy
from dataclasses import replace
import unittest
import numpy as np
import _python_street_package
from _python_street_fixtures import absorbed_transition_fixture_networks
from test_python_street_dimensional_bundles import reverse_sections
from tested_python_streets import model
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.boundary_jet_batch import compile_steps
from tested_python_streets.compound_curbs import OffsetCurb
from tested_python_streets.model import Key
from tested_python_streets.ownership import footprint_key
from tested_python_streets.source_offset_rules import SourceOffsetRule
from tested_python_streets.transition_jet_domains import TransitionJetDomain
from tested_python_streets.updates import BuildContext, drain_steps


def fixture(reverse=False):
    base = absorbed_transition_fixture_networks(model)[0]
    sections = tuple(replace(s, interpolation=3, rise=.07, points=(
        (2., 0., 0.), (12., 0., 0.), (25., 2., 0.), (40., 2., 0.)))
        if s.id == 2 else replace(s, interpolation=3) for s in base.sections)
    return reverse_sections(replace(base, sections=sections), {1, 2} if reverse else set())


def parts(update):
    return {k: (p.mesh.xyz.tobytes(), p.mesh.quads.tobytes(), p.mesh.uv_layers['UVMap'].tobytes())
            for k, p in update.products.items() if getattr(p, 'mesh', None) is not None}


class TransitionJetTests(unittest.TestCase):
    def prepared(self, reverse=False):
        net = fixture(reverse)
        backend = PythonMeshBackend(net.settings)
        result = backend.prepare(net)
        ctx = BuildContext(net, result.products, backend.patterns)
        layout = ctx[footprint_key(Key('intersection', 1))]
        return ctx, next(a for a in layout.approaches if a.source.id == 1)

    def test_terminal_profile_and_one_sided_domains(self):
        for reverse in (False, True):
            ctx, a = self.prepared(reverse)
            for q in (-1., 1.):
                start, end = (-.15, 14.13) if q > 0 else (14.13, -.15)
                curb = OffsetCurb(a, start, end, a.offset + q*a.width*.5)
                rule = SourceOffsetRule(ctx, curb, 0., 1.)
                self.assertFalse(rule.native)
                self.assertIsNotNone(rule.transition_domain)
                self.assertIn(a.path.stations[1], rule._station_anchors.values())
                self.assertIn(0., rule._station_anchors.values())
                self.assertTrue(any(2. < x < 14. for x in rule.transition_domain.outward_knots()))
                with self.assertRaises(ValueError):
                    rule.sample_piece(.5, 0., 1.)
                t = np.linspace(0., 1., 217)
                h, g = rule.sample(t)
                np.testing.assert_allclose(h, a.profile.datum + a.profile.value(q))
                np.testing.assert_allclose(g, a.frame(rule._stations(t))[2] *
                                           (2.*a.profile.derivative(q)/a.width), atol=1e-12)
                bounds = (0., *rule.polynomial_breaks(), 1.)
                def fits(budget):
                    return [c for c in compile_steps([rule], [bounds], 1e-8, budget) if c is not None]
                scalar, batch = fits(4096), fits(8*1024**2)
                self.assertEqual(len(scalar), len(bounds)-1)
                self.assertEqual(len(batch), len(scalar))
                for first, second in zip(scalar, batch):
                    np.testing.assert_array_equal(first[0], second[0])
                    self.assertLessEqual(second[1], 1e-8)

    def test_stale_and_ineligible(self):
        ctx, a = self.prepared()
        bad = copy(a)
        bad.width += .1
        with self.assertRaises(ValueError):
            TransitionJetDomain.create(ctx, bad)
        ordinary = copy(a)
        ordinary.path = copy(a.path)
        ordinary.path.absorbed_sites = ()
        self.assertIsNone(TransitionJetDomain.create(ctx, ordinary))
        stale = dict(ctx.products)
        key = Key('path', a.source.id)
        stale[key] = copy(stale[key])
        with self.assertRaises(ValueError):
            TransitionJetDomain.create(BuildContext(ctx.network, stale, ctx.patterns), a)

    def test_update_and_restore(self):
        net = fixture()
        backend = PythonMeshBackend(net.settings)
        pending = backend.prepare_steps(net)
        next(pending)
        pending.close()
        original = drain_steps(backend.prepare_steps(net))
        self.assertEqual(parts(original), parts(PythonMeshBackend(net.settings).prepare(net)))
        backend.commit(original)
        self.assertFalse(backend.prepare(net).rebuilt)
        changed = replace(net, sections=tuple(replace(s, width=6.1) if s.id == 2 else s
                                              for s in net.sections))
        revised = drain_steps(backend.prepare_steps(changed))
        self.assertNotEqual(parts(original), parts(revised))
        self.assertEqual(parts(revised), parts(PythonMeshBackend(net.settings).prepare(changed)))
        backend.commit(revised)
        self.assertEqual(parts(backend.prepare(net)), parts(original))
