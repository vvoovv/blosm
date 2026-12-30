"""Ordinary four-arm crossings and width changes on a continuous median."""
from dataclasses import replace
import unittest

import numpy as np
import _python_street_package
from test_python_street_compounds import footprint_context
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.compound_cycles import ExposedPreparationSeam
from tested_python_streets.intersections import IntersectionProvider
from tested_python_streets.local_width_continuation import LocalTransition, TransitionHeight
from tested_python_streets.model import Bundle, BundleMember, End, Intersection, Key, Network, Section, Settings, Traversal
from tested_python_streets.ordinary_mouth_clearance import _canonical_candidate, _canonical_candidate_steps
from tested_python_streets.ordinary_singleton_sources import OriginalSingletonRootBounds, build
from tested_python_streets.skew_crossing import fit_steps
from tested_python_streets.source_strip_containment import SourceStripContainmentError
from tested_python_streets.updates import drain_steps


def radial_network(angles, widths, radii, *, reverse=False, mode='STYLE'):
    sections = []
    for i, (angle, width) in enumerate(zip(angles, widths)):
        theta = np.radians(angle)
        points = ((0., 0., 0.), (85.*np.cos(theta), 85.*np.sin(theta), 0.))
        sections.append(Section(i, i, points[::-1] if reverse else points, width=width))
    ends = tuple(End(s.id, int(reverse)) for s in sections)
    site = Intersection(7, ends, 3., radii, (mode,)*len(ends))
    return Network('skew-test', tuple(sections), (site,), settings=Settings(exaggeration=1.))


def crest_network(mode):
    network = radial_network((0., 85., 179.6), (5., 5., 2.5), (3., 2., 3.), mode=mode)
    wide, stem, narrow = network.sections
    peer = Section(3, 3, ((-85., -12., 0.), (85., -12., 0.)), width=5.)
    members = (BundleMember((Traversal(3, False),)), BundleMember((Traversal(0, False), Traversal(2))))
    return replace(network, sections=(wide, stem, replace(narrow, street_id=0), peer),
                   bundles=(Bundle(9, members),))


class SkewCrossingTests(unittest.TestCase):
    def failed_layout(self, network):
        site, = network.intersections
        context = footprint_context(network)
        layout = IntersectionProvider.footprint(context, site)
        with self.assertRaises(SourceStripContainmentError) as failure:
            _canonical_candidate(context, site.key, layout)
        return context, site, layout, failure.exception

    def test_adjacent_bank_preserves_width_profile_and_other_three_corners(self):
        for rotation, reverse in ((0., False), (107., True)):
            network = radial_network(np.array((100., 120., 280., 300.))+rotation,
                                     (5., 10.8, 7.5, 8.1), (3., 4., 3., 4.), reverse=reverse)
            context, site, layout, failure = self.failed_layout(network)
            self.assertEqual(failure.section_id, 1)
            group = build(context, site.key, layout, {site.key: layout}, (site,), failure)
            out = group.physical_layout
            self.assertEqual(layout.mouths, out.mouths)
            self.assertEqual(layout.outward_stations, out.outward_stations)
            record = out.ordinary_complete_mouth_clearance
            self.assertEqual({s['section'] for s in record['complete_source_width']['sections']}, set(range(4)))
            fit = record['local_width_transition']
            self.assertEqual(fit['policy'], 'STYLE_SKEW_BANK_ENVELOPE')
            self.assertEqual(fit['protected_section'], 1)
            self.assertEqual(fit['sections'], [3, 0])
            self.assertGreater(fit['outward_offset'], 0.)
            self.assertLessEqual(fit['outward_offset'], fit['maximum_offset'])
            self.assertLessEqual(fit['curvature_bound'], 1./4.)
            for i, corner in enumerate(layout.corners):
                if i != fit['corner']:
                    self.assertIs(out.corners[i], corner)
            left, core, right = out.boundaries[fit['corner']].pieces
            np.testing.assert_allclose(left(1.), core(0.), atol=1e-9)
            np.testing.assert_allclose(right(0.), core(1.), atol=1e-9)
            height, _ = TransitionHeight(core.curve, 0., 1.).sample(np.linspace(0., 1., 33))
            np.testing.assert_array_equal(height, np.zeros(33))

    def test_strict_outer_corner_cannot_be_replaced(self):
        network = radial_network((100., 120., 280., 300.), (5., 10.8, 7.5, 8.1),
                                 (3., 4., 3., 4.), mode='STRICT')
        context, site, layout, failure = self.failed_layout(network)
        bounds = OriginalSingletonRootBounds(site.key, layout, failure)
        self.assertIsNone(drain_steps(fit_steps(context, site.key, layout, failure, bounds,
                                                _canonical_candidate_steps)))

    def test_curved_bank_intrudes_away_from_the_node(self):
        # Rounded local controls from Karl-Marx-Allee. The widest intrusion
        # is several metres along the first arm, beyond the node cross-section.
        controls = (
            ((18.744, 4.329), (35.902, 6.788), (38.889, 7.066)),
            ((9.612, 3.806), (19.34, 9.761), (27.51, 19.646), (30.132, 26.325),
             (31.196, 32.225), (31.041, 36.767), (29.944, 46.062), (25.162, 57.283), (19.629, 65.989)),
            ((-7.607, -.99), (-15.661, -.8), (-25.517, .692), (-35.989, 3.81),
             (-42.912, 8.286), (-48.602, 12.783), (-62.656, 27.779)),
            ((-9.071, -3.517), (-16.278, -8.581), (-19.998, -11.854)))
        roads = tuple(Section(i, i, ((0., 0., 0.), *((x, y, 0.) for x, y in points)), width=w)
                      for i, (points, w) in enumerate(zip(controls, (8.1, 5., 8.1, 7.5))))
        site = Intersection(5, tuple(End(s.id, 0) for s in roads), 4., (4., 3., 4., 3.), ('STYLE',)*4)
        context, _, layout, failure = self.failed_layout(Network('curved', roads, (site,)))
        out = build(context, site.key, layout, {site.key: layout}, (site,), failure).physical_layout
        fit = out.ordinary_complete_mouth_clearance['local_width_transition']
        self.assertEqual((fit['protected_section'], fit['sections']), (0, [1, 2]))
        self.assertEqual(out.mouths, layout.mouths)
        self.assertLessEqual(fit['curvature_bound'], 1./3.)
        _canonical_candidate(context, site.key, out)

    def test_skew_crossing_builds_valid_pavement(self):
        network = radial_network((100., 120., 280., 300.), (5., 10.8, 7.5, 8.1), (3., 4., 3., 4.))
        result = PythonMeshBackend(network.settings).prepare(network)
        surface = result.products[Key('junction_surface', 7)]
        self.assertGreater(surface.pavement.mesh.validate()['quads'], 0)

    def test_continuous_crest_retains_height_and_rejects_strict_reduction(self):
        context, site, layout, failure = self.failed_layout(crest_network('STYLE'))
        out = build(context, site.key, layout, {site.key: layout}, (site,), failure).physical_layout
        self.assertEqual(layout.mouths, out.mouths)
        fit = out.ordinary_complete_mouth_clearance['local_width_transition']
        self.assertEqual(fit['policy'], 'STYLE_CONTINUOUS_CREST')
        self.assertAlmostEqual(fit['radius'], 2.4)
        self.assertLessEqual(fit['curvature_bound'], 1./fit['radius'])
        core, = [p.curve for p in out.boundaries[fit['corner']].pieces if isinstance(p, LocalTransition)]
        z, g = TransitionHeight(core, 0., 1.).sample(np.linspace(0., 1., 33))
        np.testing.assert_array_equal(z, np.full(33, .08))
        np.testing.assert_array_equal(g, np.zeros((33, 2)))
        context, site, layout, failure = self.failed_layout(crest_network('STRICT'))
        with self.assertRaises(ExposedPreparationSeam):
            build(context, site.key, layout, {site.key: layout}, (site,), failure)


if __name__ == '__main__':
    unittest.main()
