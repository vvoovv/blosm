"""Regression checks for resolver lifetime and bounded footprint batches."""
from copy import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from test_python_street_merged_run_inventory import prepared, side_junction
from tested_python_streets import source_offset_rules
from tested_python_streets.model import Key, Network
from tested_python_streets.ownership import surface_key
from tested_python_streets.regions import Region, RegionUnion, _Nodes
from tested_python_streets.source_curb_conditions import SourceCurbConditions
from tested_python_streets.updates import BuildContext, drain_steps


class BoundaryBatchTests(unittest.TestCase):
    def test_native_heights_keep_both_sides_and_ignore_port_override(self):
        from types import SimpleNamespace
        from tested_python_streets.conditions import BoundaryData, CurbEdge, edge_height
        from tested_python_streets.junction_bank_transitions import TransitionBoundaryData
        def edge(h):
            return CurbEdge(h, h, 0., 0., 1., 0., 1., (1., 0.))
        rules = (edge(.04), edge(.04000001), edge(.04))
        data = BoundaryData(np.array([[0.,0.],[1.,0.],[0.,1.]]), np.full(3,.06),
                            np.zeros((3,2)), rules, (SimpleNamespace(vertices=(1,)),), 0., .08, False)
        loop = SimpleNamespace(spans=(), xy=data.xy)
        def chain(*args, **kwargs):
            yield
            return rules
        for transitions in ([], ['join']):
            resolver = SourceCurbConditions(None, SimpleNamespace(footprints=()))
            resolver.transitions = transitions
            with patch.object(resolver, 'chain_rule_steps', chain):
                result = drain_steps(resolver.apply_steps(loop, data))
            self.assertEqual(isinstance(result, TransitionBoundaryData), bool(transitions))
            self.assertEqual(result.heights[1], .06)
            self.assertFalse(result._endpoint_table[1].flags.writeable)
            with patch.object(CurbEdge, 'sample', side_effect=AssertionError):
                self.assertEqual(edge_height(result, 0, 1.), .04)
                self.assertEqual(edge_height(result, 1, 0., raw=True), .04000001)
                with self.assertRaises(AssertionError):
                    edge_height(result, 0, np.nextafter(0., 1.))
                with self.assertRaises(AssertionError):
                    result.edge_samples(1, 0.)
            changed = replace(result, rules=(edge(.02), *rules[1:]))
            self.assertEqual(edge_height(changed, 0, 0.), .02)

    def test_proof_scope_and_retries(self):
        context, _ = prepared(side_junction(False))
        owner = Key('intersection', 200)
        group = context[surface_key(owner)].group
        curve = group.footprints[0].layout.boundaries[0]
        resolver = SourceCurbConditions(context, group)
        original = source_offset_rules.whole_original_curve
        with patch.object(source_offset_rules, 'whole_original_curve', side_effect=ValueError):
            with self.assertRaises(ValueError):
                resolver._complete_curve(curve)
        with patch.object(source_offset_rules, 'whole_original_curve', wraps=original) as check:
            first = resolver.derived_rule(curve, 0., .5)
            second = resolver.derived_rule(curve, .5, 1.)
            self.assertIsNot(first, second)
            self.assertTrue(resolver._complete_curve(curve))
            other = copy(curve)
            self.assertFalse(resolver._complete_curve(other))
            self.assertFalse(resolver._complete_curve(other))
            self.assertEqual(check.call_count, 2)
            fresh = Network.from_dict(context.network.to_dict())
            changed = replace(fresh, intersections=tuple(
                replace(j, radius=j.radius+.1) if j.key == owner else j for j in fresh.intersections))
            for network, expected in ((fresh, True), (changed, False)):
                ctx = BuildContext(network, context.products, context.patterns)
                self.assertEqual(SourceCurbConditions(ctx, group)._complete_curve(curve), expected)
            self.assertEqual(check.call_count, 4)

    def test_ordered_welding_matches_scalar_search(self):
        points = np.array([[0., 0.], [0., 0.], [1.5, 0.], [.75, 0.], [.75, 0.],
                           [.99, .2], [1., 1.], [-1., 0.], [.75, 0.]])
        for shift in (0., -1000.):
            a, b = _Nodes(1.), _Nodes(1.)
            original = points + shift
            batch = original.copy()
            self.assertEqual(a.add_ordered(batch), [b.add(p) for p in original])
            batch[:] = 77.
            np.testing.assert_array_equal(a.points, b.points)

    def test_multiple_batches_preserve_segment_order_and_close(self):
        count = 8200
        angle = np.arange(count) * (2*np.pi/count)
        xy = np.column_stack((np.cos(angle), np.sin(angle)))
        region = Region(Key('intersection', 1), xy)
        union = RegionUnion(max_segments=count)
        with patch.object(union, '_classify_batch', wraps=union._classify_batch) as classify:
            loop, = drain_steps(union.build_steps((region,)))
            self.assertEqual([len(c.args[0]) for c in classify.call_args_list], [8192, 8])
        self.assertEqual([s.segment for s in loop.spans],
                         [(i + count//2) % count for i in range(count)])
        self.assertTrue(all((s.first, s.last) == (0., 1.) for s in loop.spans))
        np.testing.assert_allclose(loop.xy, np.roll(xy, -count//2, axis=0), atol=1e-15, rtol=0.)
