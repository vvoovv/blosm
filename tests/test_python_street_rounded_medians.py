"""Rounded median charts keep the published curbs and physical crown at every scale."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import _python_street_package
from tested_python_streets.bundles import BundleProvider, Cap, Member, _join
from tested_python_streets.fixed_grass_heights import boundary_mask
from tested_python_streets.model import Bundle, BundleMember, Key, Settings, Traversal
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.profiles import Crown
from tested_python_streets.rounded_medians import rounded_heights
from tested_python_streets.updates import BuildContext
from tested_python_streets import median_terminals as terminals
from tested_python_streets.rounded_medians import build_rounded
from tested_python_streets.separator_panels import body_sections


def example():
    datum, rise = 3., .08
    center = np.linspace(0., 68., 97)
    def bank(y):
        return Member((), np.column_stack((center, np.full(len(center), y),
                                           np.full(len(center), datum+rise))), ())
    def cap(end, direction, samples):
        theta = np.pi/32 * samples
        heights = datum + rise*np.cos(theta)**2
        points = np.column_stack((end + direction*3.*np.sin(theta), 3.*np.cos(theta), heights))
        points[[0,-1],0] = end
        return Cap.rounded(points)
    members = (bank(3.), bank(-3.))
    regular = np.arange(33)
    # A 100:1 jump between neighboring curb intervals requires separate
    # inward edges if every quad must satisfy the 8:1 edge-ratio limit.
    fine = np.sort(np.r_[regular, 6. + np.array((.50, .82, .95, .99))])
    caps = (cap(0., -1, fine), cap(68., 1, regular))
    profiles = {Key('profile',i): Crown(rise, datum, sign) for i, sign in ((1,1),(2,-1))}
    bundle = Bundle(1, tuple(BundleMember((Traversal(i),)) for i in (1, 2)))
    context = BuildContext(SimpleNamespace(settings=Settings(exaggeration=1.)), profiles, PatternLibrary())
    return context, bundle, members, caps


class RoundedMedianTests(unittest.TestCase):
    def test_returning_end_preserves_whole_edges_and_heights_in_both_directions(self):
        context, bundle, members, caps = example()
        # A shallow indentation gives three axial extrema on a simple cap.
        end = caps[1].rim.copy()
        end[16,0] -= .022
        shift = np.array([1200.,-800.,0.])
        caps = (Cap.rounded(caps[0].rim+shift),Cap.rounded(end+shift))
        members = tuple(Member((), m.rim+shift, ()) for m in members)
        for reverse in (False,True):
            # Reversing travel interchanges the left and right banks.
            rows = tuple(Member((),m.rim[::-1],()) for m in members[::-1]) if reverse else members
            ends = tuple(Cap.rounded(c.rim[::-1]) for c in caps[::-1]) if reverse else caps
            with patch.object(terminals,'_terminal_patch',wraps=terminals._terminal_patch) as local:
                part = build_rounded(context,bundle,rows,ends,0)
                self.assertEqual(local.call_count,1)
            mesh = part.mesh
            fixed = boundary_mask(mesh)
            boundary = _join(rows[0].rim,ends[1].rim,rows[1].rim[::-1],ends[0].rim[::-1])[:-1]
            self.assertEqual(set(map(tuple,mesh.xyz[fixed])),set(map(tuple,boundary)))
            self.assertLessEqual(part.metadata['stored_quality']['maximum_edge_ratio'],8.)
            for scale in (0.,1.,10.):
                rim = boundary.copy()
                rim[:,2] = 3.+scale*(boundary[:,2]-3.)
                displayed,report = rounded_heights(mesh.with_positions(mesh.xyz.copy()),boundary,rim,3.,.08,scale)
                self.assertEqual(set(map(tuple,displayed.xyz[fixed])),set(map(tuple,rim)))
                self.assertLessEqual(report['maximum_stored_physical_slope'],.1000001)
                self.assertLessEqual(report['drainage']['maximum_fill'],1e-6)

    def test_invalid_cut_and_explicit_axis_do_not_relax_acceptance(self):
        context, bundle, members, caps = example()
        left,right = (m.rim[::-1] for m in members)
        end = caps[1].rim.copy()
        end[16,0] -= .022
        spacing = context.network.settings.spacing
        splits,marks,length = body_sections(left,right,caps[::-1],spacing)
        cut = splits[1][2].rim.copy()
        cut[0,0] += .00001
        args = (left,right,end,(marks[0],cut),context.patterns,spacing,{},3.)
        with self.assertRaisesRegex(ValueError,'exact cut endpoint'):
            terminals.terminal_panels(*args)
        with self.assertRaisesRegex(ValueError,'not monotone'):
            terminals.terminal_panels(*args,axis=np.array([-1.,0.]))

    def test_shared_boundary_and_physical_heights_include_flat_display(self):
        context, bundle, members, caps = example()
        edges = np.linalg.norm(np.diff(caps[0].rim[:,:2], axis=0), axis=1)
        self.assertGreater(np.max(edges[1:] / edges[:-1]), 8.**2)
        with patch.object(terminals,'_terminal_patch',wraps=terminals._terminal_patch) as local:
            part = BundleProvider.region(context, bundle, members, caps, 7)
            local.assert_not_called()
        self.assertEqual(part.metadata['construction'], 'rounded station-partitioned median')
        self.assertGreater(part.metadata['panels'], 2)
        self.assertLessEqual(part.metadata['maximum_stored_physical_slope'], .1000001)
        self.assertLessEqual(part.metadata['stored_quality']['maximum_edge_ratio'], 8.)
        physical = part.mesh
        boundary = _join(members[0].rim, caps[1].rim, members[1].rim[::-1], caps[0].rim[::-1])[:-1]
        fixed = boundary_mask(physical)
        for scale in (0., 10.):
            expected = boundary.copy()
            expected[:,2] = 3. + scale*(expected[:,2]-3.)
            rebuilt = physical.with_positions(physical.xyz.copy())
            displayed, report = rounded_heights(rebuilt, boundary, expected, 3., .08, scale)
            self.assertEqual(set(map(tuple, displayed.xyz[fixed])), set(map(tuple, expected)))
            np.testing.assert_array_equal(displayed.quads, physical.quads)
            np.testing.assert_array_equal(displayed.xyz[:,:2], physical.xyz[:,:2])
            self.assertLessEqual(report['maximum_stored_physical_slope'], .1000001)
            self.assertLessEqual(report['drainage']['maximum_fill'], 1e-6)
            if not scale:
                self.assertTrue(np.all(displayed.xyz[:,2] == 3.))
                self.assertGreater(float(rebuilt.xyz[:,2].max()), 3.)


if __name__ == '__main__':
    unittest.main()
