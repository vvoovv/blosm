"""Physical road-row contracts for a tight bend, a short span and a regular road."""
import unittest

import numpy as np
import _python_street_package
from tested_python_streets.intersections import half_intervals
from tested_python_streets.model import Section, Settings
from tested_python_streets.paths import Path
from tested_python_streets.providers import RoadSampling
from tested_python_streets.road_grading import SignedOffsetBounds, valid_road_grid


class BendGradingTests(unittest.TestCase):
    def test_rejected_bend_keeps_regular_profile_curves_and_mouths(self):
        points = np.array(((0., 0.), (-.74683, .59003), (-3.78085, 2.21539),
                           (-7.05606, 3.25073), (-10.47133, 3.66272)))
        settings = Settings()
        offsets = np.linspace(-2.5, 2.5, 2*half_intervals(settings)+1)
        for reverse, reflection, angle in ((False, 1., 0.), (True, -1., .71)):
            with self.subTest(reverse=reverse):
                c, s = np.cos(angle), np.sin(angle)
                xy = (points * (1., reflection)) @ np.array(((c, s), (-s, c))) + (1830., -2670.)
                control = np.c_[xy[::-1] if reverse else xy, np.zeros(len(xy))]
                path = Path(Section(1, 1, tuple(map(tuple, control)), width=5.))
                a, b = .888, path.length-1.34
                if reverse:
                    a, b = path.length-b, path.length-a
                original = path.samples(a, b, settings.spacing)
                self.assertFalse(valid_road_grid(path, original, offsets))
                at = RoadSampling(a, b).samples(path, settings)
                np.testing.assert_array_equal(at[[0,-1]], [a,b])
                self.assertLess(len(at),len(original))
                self.assertTrue(valid_road_grid(path, at, offsets))
                np.testing.assert_array_equal(RoadSampling.from_metadata(dict(start=a,end=b)).samples(path, settings),at)
                bound = SignedOffsetBounds(path)
                self.assertTrue(all(bound(left,right)<=path.tolerance for left,right in zip(at,at[1:])))
                probes=at[:-1,None]+np.diff(at)[:,None]*np.linspace(0.,1.,65)
                for t in offsets:
                    bank = path.point(at,t)
                    delta = np.diff(bank,axis=0)[:,None,:]
                    sampled=path.point(probes,t)-bank[:-1,None,:]
                    u=np.clip(np.sum(sampled*delta,axis=-1)/np.sum(delta**2,axis=-1),0.,1.)
                    self.assertLessEqual(np.linalg.norm(sampled-u[...,None]*delta,axis=-1).max(),path.tolerance)

    def test_tight_returning_bend_retains_crown_curbs_and_mouth_rows(self):
        from tested_python_streets.profiles import Crown
        from tested_python_streets.road_grading import graded_road_grid
        from tested_python_streets.mesh import Mesh, publication_coordinates
        from tested_python_streets.patterns import PatternLibrary

        # Bergamo returning carriageway with the aligned continuation tangent.
        points = ((831.967041015625, 976.2606811523438, 0.),
                  (835.7557373046875, 969.0477294921875, 0.),
                  (845.3840942382812, 972.1436767578125, 0.),
                  (847.101806640625, 980.3927001953125, 0.),
                  (837.564453125, 994.8073120117188, 0.))
        path = Path(Section(1, 1, points, width=7.), returning=True,
                    endpoint_directions={0: (.09512785967846688, -.9954650623266463)})
        settings = Settings()
        profile = Crown(.08, 0.)
        regular = np.linspace(-1., 1., 2 * half_intervals(settings) + 1)
        original = path.samples(0., 35.713755705510636, settings.spacing)
        self.assertFalse(valid_road_grid(path, original, 3.5 * regular))
        stations, q = graded_road_grid(path, original, settings, profile)
        self.assertEqual(q.shape, (len(stations), len(regular)))
        self.assertLess(len(stations), len(original))
        np.testing.assert_array_equal(stations[[0, -1]], original[[0, -1]])
        np.testing.assert_array_equal(q[[0, -1]], np.stack((regular, regular)))
        fixed_columns = [0, len(regular) // 2, -1]
        np.testing.assert_array_equal(q[:, fixed_columns],
                                      np.broadcast_to(regular[fixed_columns], (len(stations), 3)))
        proof = SignedOffsetBounds(path)
        self.assertLessEqual(max(proof(a, b) for a, b in zip(stations, stations[1:])), path.tolerance)
        center, _, normal = path.frame(stations)
        xy = center[:, None, :] + (3.5 * q)[:, :, None] * normal[:, None, :]
        xyz = np.dstack((xy, profile.value(q))).reshape(-1, 3)
        mesh = Mesh(xyz, PatternLibrary().grid(len(stations) - 1, len(regular) - 1).quads[:, ::-1])
        for candidate in (mesh, mesh.with_positions(publication_coordinates(xyz, 1., physical=True))):
            self.assertLessEqual(candidate.validate()['maximum_edge_ratio'], 8.)
            self.assertLessEqual(candidate.quad_slopes().max(), .10)

    def test_short_fixed_mouths_and_regular_road(self):
        settings = Settings()
        path = Path(Section(1,1,((0.,0.,0.),(8.,.3,0.),(18.,1.,0.)),width=5.))
        at=RoadSampling(4.,4.07).samples(path,settings)
        np.testing.assert_array_equal(at,[4.,4.07])
        regular=path.samples(1.,path.length-1.,settings.spacing)
        np.testing.assert_array_equal(RoadSampling(1.,path.length-1.).samples(path,settings),regular)

if __name__=='__main__':
    unittest.main()
