from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import level_bank_sampling as bank
from tested_python_streets import island_quad_charts as islands
from tested_python_streets import compact_quad_charts as compact
from tested_python_streets.compound_cycles import _port_at_stations
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.updates import BuildContext
from test_python_street_physical_holes import holed_region, _use_existing_rim
from tested_python_streets.corner_patch import corner_patch
from tested_python_streets.corner_radii import CornerRadiusPolicy
from tested_python_streets.direct_quad_layout import early_policy
from tested_python_streets.intersections import Approach
from tested_python_streets.mesh import Mesh
from tested_python_streets.model import Key, Settings
from tested_python_streets.regions import RegionUnion
from tested_python_streets.routes import Piece, Route
from tested_python_streets.updates import drain_steps
from test_python_street_source_exterior_sampling import fixture


def bank_fixture(angle=0., half=True, turn=.00043, stations=None):
    group, seed = fixture(half=half, angle=angle, shift=(1200., -1800.), turn=turn, radius=2.)
    a, b = [Approach(Route((Piece(app.path, True),)), 0, app.profile)
            for app in (seed.first, seed.second)]
    corner = CornerRadiusPolicy.solve(a, b, 2., 'STRICT')
    patch = corner_patch(Key('cycle_corner', 1), corner, .7, .00025)
    if stations is None:
        stations = np.linspace(0., 5., 11)
    ports = tuple(_port_at_stations(Key('cycle_port', app.source.id), app,
                  5., 8, .00025, stations) for app in (a, b))
    sources = (patch, *ports)
    loops = RegionUnion().build(source.region for source in sources)
    context = BuildContext(SimpleNamespace(settings=Settings()),
        {Key('path', app.source.id): app.path.pieces[0].path for app in (a, b)}, PatternLibrary())
    return context, replace(group, members=group.members[:1], claims=(), footprints=sources, loops=loops)


def islands_fixture(angle=0.):
    group = holed_region(((-4., -2., -2., 2.), (1., -2., 4., 1.)), angle, (1300., -450.))
    roles = tuple(SimpleNamespace(role=i, bundle=1, bundle_end='HEAD', sections=(i+1,)) for i in range(2))
    layout = SimpleNamespace(partial_bundle_width_proof={'sections': [1, 2]},
                             partial_bundle_claims=roles, source_cycle_full_width_proof={'verified': True})
    group = replace(group, members=(*group.members, Key('intersection', 1000)), claims=roles,
                    physical_layout=layout)
    return group


def synthetic_chart(group, limit=20000):
    from tested_python_streets.physical_hole_cuts import PhysicalHoleCuts
    parent = SimpleNamespace(spacing=.7, max_cells=limit, patterns=PatternLibrary())
    ctx = SimpleNamespace(network=SimpleNamespace(settings=Settings()))
    # The synthetic rectangles have no imported source centerlines.
    with patch.object(islands, 'original_intervals', return_value=group.claims), \
            patch.object(islands.AnalyticalBoundarySampler, 'build_steps', _use_existing_rim), \
            patch.object(PhysicalHoleCuts, '_source_cuts', return_value=[]):
        return drain_steps(islands.island_steps(parent, group, ctx, []))


class BankSamplingTests(unittest.TestCase):
    def test_outer_fillet_requires_both_adjacent_banks_and_complete_arc(self):
        from tested_python_streets import source_exterior_sampling as sampling
        from tested_python_streets.direct_quad_layout import early_candidates
        stations = np.r_[0., .0012, .0019, np.linspace(.5, 5., 10)]
        for angle in (0., .713):
            _, group = bank_fixture(angle, half=False, stations=stations)
            rows = sampling.outer_contact_pair(group)
            self.assertEqual(len(rows), 2)
            loop, = group.loops
            offset = rows[0]['boundary_segment'] + 1
            crossed = replace(loop, xy=np.roll(loop.xy, -offset, axis=0),
                              spans=loop.spans[offset:]+loop.spans[:offset])
            self.assertEqual(early_candidates(replace(group, loops=(crossed,)), .7, None, compact=True),
                             (sampling.contact_disk_steps,))
            with patch.object(sampling, 'generated_contact_witnesses', return_value=rows[:1]):
                self.assertFalse(sampling.outer_contact_pair(group))
            spans = list(loop.spans)
            spans[offset], spans[offset+1] = spans[offset+1], spans[offset]
            self.assertFalse(sampling.outer_contact_pair(replace(group, loops=(replace(loop, spans=tuple(spans)),))))
        for half, grid in ((True, stations), (False, None),
                           (False, np.r_[0., .001, .01, .011, np.linspace(.5, 5., 10)])):
            _, group = bank_fixture(half=half, stations=grid)
            self.assertFalse(sampling.outer_contact_pair(group))

    def test_strict_level_bank_preserves_original_operands_across_cyclic_seam(self):
        for angle in (0., .713):
            context, group = bank_fixture(angle)
            loop, = group.loops
            offset = bank.generated_contact_witnesses(group)[0]['boundary_segment']+1
            crossed = replace(loop, xy=np.roll(loop.xy, -offset, axis=0),
                              spans=loop.spans[offset:]+loop.spans[:offset])
            for original in (loop, crossed):
                result, report = drain_steps(bank.resample_steps(replace(group, loops=(original,)), context))
                self.assertEqual(len(result.loops[0].xy), len(loop.xy)-4)
                self.assertLess(report['maximum_projection_error'], 1.e-6)
                self.assertLessEqual(report['composed_error_bound'], context.network.settings.curve_tolerance)
                self.assertTrue(result.footprints[-1].region.boundary_only)
                self.assertEqual(result.area_footprints, group.area_footprints)
                cv = result.footprints[-1].layout.boundaries[0]
                self.assertEqual(len(cv.source_spans), 6)
                np.testing.assert_array_equal(cv.points, cv.original_polyline[[0, 3, 6]])
                self.assertEqual(group.footprints[0].layout.corners[0].radius, 2.)

    def test_no_shortcut_for_outer_edges_ambiguous_provenance_or_unsupported_budget(self):
        ctx, original = bank_fixture(half=False)
        with self.assertRaises(ValueError):
            drain_steps(bank.resample_steps(original, ctx))
        ctx, original = bank_fixture()
        with patch.object(bank, 'generated_contact_witnesses', return_value=()):
            with self.assertRaises(ValueError):
                drain_steps(bank.resample_steps(original, ctx))
        with self.assertRaisesRegex(ValueError, 'allowance'):
            ctx.network.settings = replace(ctx.network.settings, curve_tolerance=.00025)
            drain_steps(bank.resample_steps(original, ctx))
        self.assertFalse(bank.eligible(replace(original, claims=(object(),))))


class IslandTests(unittest.TestCase):
    def test_only_certified_paired_intervals_enter_the_island_path(self):
        group = islands_fixture()
        self.assertIs(early_policy(group, .7), islands.island_steps)
        self.assertIsNone(early_policy(replace(group, loops=group.loops[:2]), .7))
        self.assertIsNone(early_policy(replace(group, claims=()), .7))
        group.physical_layout.partial_bundle_claims = group.claims[:1]
        self.assertIsNone(early_policy(group, .7))

    def test_island_preflight_requires_both_grading_risks(self):
        from tested_python_streets.partition import BoundaryRef
        group = islands_fixture()
        single = replace(group, loops=group.loops[:2])
        self.assertIsNone(early_policy(single, .7))
        for angle in (0., .713):
            group = islands_fixture(angle)
            outer, hole = group.loops[:2]
            # Make a small exterior interval with both neighboring edges long.
            xy = outer.xy.copy()
            xy[1] = xy[0] + .003 * (xy[1] - xy[0])
            group = replace(group, loops=(replace(outer, xy=xy), hole))
            self.assertIs(early_policy(group, .7), islands.existing_island_steps)
            self.assertIsNone(early_policy(replace(group, claims=()), .7))
            def split(loop, f):
                cut = SimpleNamespace(first=BoundaryRef(0, 0, 0.), last=BoundaryRef(loop, 1, f))
                return islands._small_island_split(group, (cut,))
            self.assertFalse(split(0, .003))
            self.assertFalse(split(1, 0.))
            self.assertFalse(split(1, 1.))
            self.assertFalse(split(1, .02))
            self.assertTrue(split(1, .003))
            self.assertTrue(split(1, .997))

    def test_fixed_rims_and_grass_survive_rotation(self):
        from tested_python_streets.validation import validate_overlaps
        for angle in (0., .713):
            group = islands_fixture(angle)
            result = synthetic_chart(group)
            mesh = result.mesh
            self.assertEqual(set(result.holes), {1, 2})
            self.assertEqual(set(result.boundary_refs), set(np.concatenate(list(mesh.seams.values()))))
            self.assertTrue(islands._qualified(islands._shape(mesh)))
            meshes = [mesh]
            for i, loop in enumerate(group.loops):
                xy = mesh.xyz[mesh.seams[i], :2]
                for point in loop.xy:
                    self.assertTrue(np.all(xy == point, axis=1).any())
                if i:
                    grass = result.holes[i].mesh
                    np.testing.assert_array_equal(grass.xyz[grass.seams[0], :2], xy[::-1])
                    meshes.append(grass)
            self.assertEqual(sum(len(m.quads) for m in meshes), result.metadata['total_quads'])
            validate_overlaps({Key('part', i): mesh for i, mesh in enumerate(meshes)})
            damaged = Mesh(mesh.xyz, mesh.quads[:-1], mesh.material, mesh.seams)
            with self.assertRaisesRegex(ValueError, 'conforming'):
                compact._check_region(damaged, [mesh.xyz[v, :2] for v in mesh.seams.values()], 20000)

    def test_pavement_and_grass_share_the_cell_budget(self):
        group = islands_fixture()
        with self.assertRaises(ValueError):
            synthetic_chart(group, 20)
        normal = synthetic_chart(group)
        with self.assertRaises(ValueError):
            synthetic_chart(group, len(normal.mesh.quads))


if __name__ == '__main__':
    unittest.main()
