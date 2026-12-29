import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import ordinary_mouth_clearance as ordinary
from tested_python_streets import source_pool_clearance as pools
from tested_python_streets.compound_preparation import DeferredCompoundFootprint
from tested_python_streets.model import Key
from tested_python_streets.updates import drain_steps


def group(*ids):
    return SimpleNamespace(members=tuple(Key('intersection', i) for i in ids),
        physical_layout=SimpleNamespace(source_region_union=True), claims=(), loops=())


def returns(result):
    yield
    return result


class SourcePoolClearanceTests(unittest.TestCase):
    def test_only_actual_neighbors_of_one_prepared_owner_are_rebuilt(self):
        first, other = group(2, 3), group(5, 6)
        a, b, remote = [Key('intersection', i) for i in (0, 1, 4)]
        layouts = {s: None for s in (*first.members, *other.members, a, b, remote)}
        for site, touched in ((a, first.members[:1]), (b, first.members[1:]), (remote, other.members)):
            layouts[site] = DeferredCompoundFootprint(site, (), touched, 'opposite mouth')
        with patch.object(ordinary, 'prepare_steps', return_value=returns((layouts, {}))):
            with self.assertRaises(ordinary.PreparedOwnerClearanceRequired) as caught:
                drain_steps(ordinary.finalize_steps(None, (), layouts, (other, first)))
        self.assertEqual(caught.exception.sites, (a, b))
        self.assertIs(caught.exception.group, first)
        self.assertEqual(caught.exception.prepared_groups, (other, first))

    def test_finite_and_paired_owners_remain_protected_on_expansion(self):
        previous, stranger = group(1, 2), group(4, 5)
        outside, = group(3).members
        required = ordinary.PreparedOwnerClearanceRequired((outside,), previous, 'certified_source_pool')
        layouts = {s: None for s in (*previous.members, *stranger.members, outside)}
        def expand(planner, members, owners, *, admit):
            admit(tuple(sorted(members)))
            admit(tuple(sorted(set(members).union(stranger.members))))
            yield
            raise AssertionError('A protected owner reached exterior construction')
        with patch.object(pools, '_close_steps', side_effect=expand), patch.object(pools, 'DeferredCompoundPlanner'):
            with self.assertRaises(ordinary.PreparedOwnerClearanceRequired) as caught:
                drain_steps(pools.rebuild_steps(None, (), layouts, (previous, stranger), required, set(stranger.members)))
        self.assertIs(caught.exception, required)

    def test_previously_owned_mouth_prefix_must_survive_at_both_ends(self):
        old, new = group(1, 2), group(1, 2, 3)
        def inventory(stations):
            return SimpleNamespace(mouths={(27,end):SimpleNamespace(station=s) for end,s in enumerate(stations)})
        for stations in ((.49, 1.5), (.5, 1.51)):
            with patch.object(pools, '_owner_mouths', side_effect=(inventory(stations), inventory((.5, 1.5)))):
                with self.assertRaisesRegex(ValueError, 'previously owned'):
                    pools._retain_owners(None, (old,), new)
        with patch.object(pools, '_owner_mouths', side_effect=(inventory((.6, 1.4)), inventory((.5, 1.5)))):
            self.assertEqual(pools._retain_owners(None, (old,), new), set())

    def test_existing_hole_boundary_is_invariant_to_loop_origin(self):
        points = np.array(((0., 0.), (0., 1.), (1., 1.), (1., 0.)))
        self.assertTrue(pools._same_hole(points, np.roll(points, 2, axis=0)))
        self.assertFalse(pools._same_hole(points, points[::-1]))
        edited = points.copy()
        edited[1, 0] = .01
        self.assertFalse(pools._same_hole(points, edited))

    def test_failed_candidate_does_not_change_cache_signature_of_other_groups(self):
        blank, solved = group(1, 2), group(3, 4)
        for old in (blank, solved):
            old.footprints = ()
        self.assertIsNone(ordinary.signature(blank))
        solved.physical_layout.original_circle_entry_repairs = ({'radius': 2.},)
        self.assertIn('original_circle_entry_repairs', dict(ordinary.signature(solved)[1]))


if __name__ == '__main__':
    unittest.main()
