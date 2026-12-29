"""Direct island charts, fixed rim patch fitting and shared edge templates."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import compact_island as island
from tested_python_streets import island_quad_charts as layouts
from tested_python_streets.compact_quad_charts import _check_region
from tested_python_streets.conforming_boundary_refinement import refine, refine_steps
from tested_python_streets.direct_quad_layout import SparseRepairBudget, early_candidates
from tested_python_streets.mesh import Mesh
from tested_python_streets.model import Key, Settings
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.updates import drain_steps
from tested_python_streets.validation import validate_overlaps
from test_python_street_conforming_boundary_refinement import fixture, requested
from test_python_street_interior_quad_refinement import distorted_grid
from test_python_street_physical_holes import holed_region


def build_rectangle(angle, limit=20000):
    # Synthetic polygons do not have authored Section strips. Exercise all
    # planar operations after admission, including the actual existing cuts.
    group = holed_region(((-2., -1., 2., 1.),), angle, (1300., -450.))
    group = replace(group, claims=(SimpleNamespace(section_id=7),))
    parent = SimpleNamespace(patterns=PatternLibrary(), spacing=.7,
                             max_cells=limit, quality_iterations=100)
    ctx = SimpleNamespace(network=SimpleNamespace(settings=Settings()))

    def sampled(parent, group, context):
        yield
        return group

    proofs = []
    def certify(context, group, sections, **kwargs):
        proofs.append(sections)
        yield
        return dict(verified=True)

    with patch.object(layouts, 'sampled_island_steps', sampled), \
            patch.object(island, 'certify_steps', certify), \
            patch.object(island.PhysicalHoleCuts, '_source_cuts', return_value=[]):
        chart = drain_steps(island.compact_island_steps(parent, group, ctx, [],
                                                       repair_budget=SparseRepairBudget()))
    return chart, proofs


class CompactIslandTests(unittest.TestCase):
    def test_candidate_precedes_existing_layout_only_when_enabled(self):
        old = layouts.existing_island_steps
        self.assertEqual(early_candidates(None, .7, old), (old,))
        self.assertEqual(early_candidates(None, .7, old, compact=True),
                         (island.compact_island_steps, old))
        self.assertEqual(early_candidates(None, .7, layouts.island_steps, compact=True),
                         (layouts.island_steps,))

    def test_shared_rim_shape_and_coverage_after_rotation(self):
        for angle in (0., .713):
            with self.subTest(angle=angle):
                chart, proofs = build_rectangle(angle)
                self.assertEqual(proofs, [{7}, {7}])
                pavement, grass = chart.mesh, chart.holes[1].mesh
                self.assertGreater(chart.metadata['compact_layout']['split']['split_edges'], 0)
                self.assertEqual(chart.metadata['total_quads'], len(pavement.quads)+len(grass.quads))
                self.assertTrue(layouts._qualified(layouts._shape(pavement)))
                self.assertEqual(set(chart.boundary_refs), set(np.concatenate(list(pavement.seams.values()))))
                self.assertTrue(all(len(q) == 4 for q in pavement.quads))
                np.testing.assert_array_equal(pavement.xyz[pavement.seams[1][::-1]],
                                              grass.xyz[grass.seams[0]])
                validate_overlaps({Key('part', 1): pavement, Key('part', 2): grass})
                for li, loop in enumerate(chart.partition.group.loops):
                    xy = pavement.xyz[pavement.seams[li], :2]
                    for point in loop.xy:
                        self.assertTrue(np.all(xy == point, axis=1).any())
        with self.assertRaisesRegex(ValueError, 'budget'):
            build_rectangle(0., limit=chart.metadata['total_quads']-1)

    def test_free_vertex_includes_all_incident_faces_and_pins_the_others(self):
        mesh = distorted_grid()
        free = np.arange(len(mesh.xyz)) == 12
        ids, local, pins = island._incident_patch(mesh.quads, free, 4)
        self.assertEqual(len(local), 4)
        self.assertEqual(len(pins), 8)
        np.testing.assert_array_equal(ids[local], mesh.quads[free[mesh.quads].any(axis=1)])
        self.assertEqual(set(ids[pins]), set(ids)-{12})
        with self.assertRaisesRegex(ValueError, 'bounded local patch'):
            island._incident_patch(mesh.quads, free, 3)

    def test_patch_repairs_positive_cells_without_mutating_seed_or_seams(self):
        seed = distorted_grid()
        saved = seed.xyz.copy()
        result, details = drain_steps(island._fit_steps(seed, 100, SparseRepairBudget()))
        self.assertTrue(layouts._qualified(layouts._shape(result)))
        self.assertGreater(details['iterations'], 0)
        np.testing.assert_array_equal(result.xyz[result.seams[0]], saved[seed.seams[0]])
        np.testing.assert_array_equal(seed.xyz, saved)
        _check_region(result, (saved[seed.seams[0], :2],), 100)

    def test_long_edges_keep_both_boundaries_and_enforce_work_limits(self):
        m, _, _ = fixture()
        planar = Mesh(m.xyz * (2., .6, 0.), m.quads, seams=m.seams)
        boundaries = tuple(planar.xyz[rim, :2].copy() for rim in planar.seams.values())
        def split(limit):
            return drain_steps(island._split_steps(planar, PatternLibrary(), .7, limit))
        result, report = split(1000)
        self.assertGreater(report['split_edges'], 0)
        _check_region(result, boundaries, 1000)
        for k, ids in result.seams.items():
            np.testing.assert_array_equal(ids, planar.seams[k])
            np.testing.assert_array_equal(result.xyz[ids], planar.xyz[ids])
        with self.assertRaisesRegex(ValueError, 'cell budget'):
            split(len(result.quads)-1)
        with patch.object(island, '_MAX_SPLITS', 0), self.assertRaisesRegex(ValueError, 'Too many'):
            split(1000)
        with self.assertRaises(ValueError):
            drain_steps(island._split_steps(m, PatternLibrary(), .7, 1000))

    def test_unaffected_cells_keep_the_same_vertex_order_as_textured_refinement(self):
        textured, refs, group = fixture()
        rim = requested(textured, {0: (.3,), 3: (.7,)})
        plain = Mesh(textured.xyz, textured.quads, seams=textured.seams)
        reference = refine(textured, refs, group, PatternLibrary(), rim)
        steps = refine_steps(plain, refs, group, PatternLibrary(), rim)
        self.assertIsNone(next(steps))
        actual = drain_steps(steps)
        np.testing.assert_array_equal(actual[0].xyz, reference[0].xyz)
        np.testing.assert_array_equal(actual[0].quads, reference[0].quads)
        np.testing.assert_array_equal(actual[2], reference[2])
        self.assertEqual(actual[1], reference[1])


if __name__ == '__main__':
    unittest.main()
