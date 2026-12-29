"""Direct island selection, cut parity, fixed seams and the narrow grass tip."""
from types import SimpleNamespace
import unittest

import numpy as np
import _python_street_package
from tested_python_streets import compact_region_islands as region
from tested_python_streets import island_quad_charts as islands
from tested_python_streets.direct_quad_layout import SparseRepairBudget, early_candidates
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.updates import drain_steps


class RegionIslandTests(unittest.TestCase):
    def setUp(self):
        self.parent = SimpleNamespace(patterns=PatternLibrary(), spacing=.7)

    def test_select_only_certified_opt_in(self):
        layout = SimpleNamespace(source_region_union=True, internal_profile_fragments={})
        loops = [SimpleNamespace(hole=hole, xy=np.zeros((12, 2))) for hole in (False, True)]
        group = SimpleNamespace(physical_layout=layout, loops=loops, claims=(1,), members=(1, 2))
        self.assertFalse(region.eligible(group))
        layout.internal_profile_fragments['complete_source_width'] = dict(sections=[1])
        self.assertEqual(early_candidates(group, .7, None), ())
        self.assertEqual(early_candidates(group, .7, None, compact=True, source_heights=False), ())
        self.assertEqual(early_candidates(group, .7, None, compact=True), (region.region_island_steps,))
        layout.extended_source_pool = True
        self.assertFalse(region.eligible(group))

    def test_transverse_cut_keeps_order_and_parity(self):
        xy = np.array([(x, 0.) for x in range(13)] + [(12., 1.)] +
                      [(x, 2.) for x in range(12, -1, -1)] + [(0., 1.)])
        for opposite in (19, 20):
            mesh, report = drain_steps(region._cross_steps(self.parent, xy, 6, opposite, 512))
            self.assertEqual(len(report['parts']), 2)
            np.testing.assert_array_equal(mesh.xyz[mesh.seams[0], :2], xy)
            region.charts._check_disk(mesh, xy, 512)
        with self.assertRaises(ValueError):
            drain_steps(region._cross_steps(self.parent, xy, 6, 20, 4))

    def test_acute_tip_rotated_and_shifted(self):
        x = np.arange(1, 10, dtype=float)*.45
        # The opposite endpoint is the midpoint of the transverse band cut.
        xy = np.vstack(([0., 0.], np.c_[x, -.026*x], [x[-1], 0.], np.c_[x, .026*x][::-1]))
        for at in (0, 7):
            rim = np.roll(xy, at, axis=0) @ np.array([[.8, .6], [-.6, .8]]) + [1200., -450.]
            tip = region._tip(rim, 64)
            self.assertTrue(islands._qualified(islands._shape(tip)))
            np.testing.assert_array_equal(tip.xyz[tip.seams[0], :2], rim)
            self.assertEqual(len(tip.quads), len(rim)-3)
            with self.assertRaises(ValueError):
                region._tip(rim, 4)

    def test_bands_preserve_all_samples(self):
        t = np.linspace(0., 2.*np.pi, 96, endpoint=False)
        rim = np.c_[9.*np.cos(t), 1.8*np.sin(t)]
        disk = drain_steps(region._grass_steps(self.parent, rim, 2048, SparseRepairBudget()))
        self.assertGreater(disk.metadata['band_count'], 1)
        self.assertEqual(disk.metadata['added_boundary_samples'], 0)
        np.testing.assert_array_equal(disk.mesh.xyz[disk.mesh.seams[0], :2], rim)
        self.assertEqual(disk.mesh.material, 'grass')
