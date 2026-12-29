"""One original member supplies cut axes; both source intervals stay owned."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import _python_street_package
from tested_python_streets.compound_surfaces import CompoundPhysicalSlopeError, CompoundSurfaceBuilder
from tested_python_streets.partition import CompoundQuadChart
from tested_python_streets import paired_interval_atlas
from test_python_street_partial_bundle_claims import paired_ends
from tested_python_streets.partial_bundle_claims import prepare
from tested_python_streets.paired_interval_atlas import eligible,original_intervals,PairedIntervalCuts
from tested_python_streets.physical_hole_cuts import PhysicalHoleCuts
from tested_python_streets.model import End
from tested_python_streets.model import Key
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.providers import PathProvider
from tested_python_streets.profiles import ProfileProvider
from tested_python_streets.routes import Route,RouteTopology
from tested_python_streets.intersections import Approach
from tested_python_streets.updates import BuildContext,UpdateCoordinator,drain_steps


def fixture(reverse=False):
    context,bundle,approaches,members=paired_ends()
    if reverse:
        def end(e):return End(e.section_id,1-e.end) if e.section_id<=6 else e
        network=replace(context.network,
            sections=tuple(replace(s,points=s.points[::-1]) if s.id<=6 else s for s in context.network.sections),
            intersections=tuple(replace(j,ends=tuple(map(end,j.ends))) for j in context.network.intersections),
            connections=tuple(replace(j,ends=tuple(map(end,j.ends))) for j in context.network.connections),
            bundles=(replace(bundle,members=tuple(replace(member,path=tuple(replace(v,forward=not v.forward)
                for v in member.path)) for member in bundle.members)),))
        products=UpdateCoordinator((PathProvider(),ProfileProvider()),PatternLibrary()).prepare(network).products
        context=BuildContext(network,products,PatternLibrary());bundle=network.bundles[0]
        approaches=[Approach(Route.build(context,RouteTopology(network).trace(e)),e.end,
            context[Key('profile',e.section_id)]) for e in (End(2,0),End(5,0))]
    ids={3,6,9}
    intervals=prepare(context,bundle,ids,approaches,members)
    layout=SimpleNamespace(approaches=approaches,partial_bundle_claims=intervals,
        partial_bundle_width_proof=dict(sections=[dict(section=sid) for sid in ids],maximum_error=.002),
        source_cycle_proofs={})
    group=SimpleNamespace(physical_layout=layout,members=tuple(sorted(members)),
        claims=tuple(SimpleNamespace(section_id=sid) for sid in sorted(ids)),
        loops=(SimpleNamespace(hole=False),SimpleNamespace(hole=True)))
    return context,group


class PairedIntervalAtlasTests(unittest.TestCase):
    def test_only_computational_normal_selection_changes_for_both_original_roles(self):
        for reverse in (False,True):
            with self.subTest(reverse=reverse):
                context,group=fixture(reverse);before=context.network.to_dict();claims=group.claims
                self.assertTrue(eligible(group))
                intervals=original_intervals(context,group)
                self.assertEqual(PhysicalHoleCuts()._source_inventory(group,context),({3,6,9},set()))
                for role,expected in ((0,{3,9}),(1,{6,9})):
                    selected,paired=PairedIntervalCuts(intervals,role)._source_inventory(group,context)
                    self.assertEqual(selected,expected);self.assertEqual(paired,set())
                    self.assertIs(group.claims,claims)
                    self.assertEqual({claim.section_id for claim in group.claims},{3,6,9})
                self.assertEqual(context.network.to_dict(),before)

    def test_original_bundle_intervals_and_complete_half_profile_cuts_are_rechecked(self):
        context,group=fixture();layout=group.physical_layout;original=layout.partial_bundle_claims
        for changed,reason in ((replace(original[0],bundle=999),'original Bundle'),
                               (replace(original[0],sections=(2,)),'original source interval'),
                               (replace(original[0],cuts=(End(1,1),)),'half-profile cut')):
            layout.partial_bundle_claims=(changed,original[1])
            with self.subTest(changed=changed),self.assertRaisesRegex(ValueError,reason):
                original_intervals(context,group)
        layout.partial_bundle_claims=original
        for proof in ({},dict(sections=[dict(section=3)],maximum_error=.00201)):
            layout.partial_bundle_width_proof=proof
            with self.assertRaisesRegex(ValueError,'source-width proof'):
                original_intervals(context,group)

    def test_retained_empty_sides_and_whole_bundles_keep_the_existing_policy(self):
        context,group=fixture();layout=group.physical_layout;original=layout.partial_bundle_claims
        layout.partial_bundle_claims=(original[0],replace(original[1],sections=()))
        self.assertFalse(eligible(group))
        layout.partial_bundle_claims=tuple(replace(claim,bundle_end='WHOLE') for claim in original)
        self.assertFalse(eligible(group))
        with self.assertRaisesRegex(ValueError,'original member role'):
            PairedIntervalCuts(original,2)


class PairedSlopeRetryTests(unittest.TestCase):
    def setUp(self):
        self.context, self.group = fixture()
        self.builder = CompoundSurfaceBuilder(self.context.patterns, source_heights=True)
        self.primary = SimpleNamespace(metadata=dict(
            chart_policy='PairedIntervalCuts', paired_interval_atlas=True))
        self.alternate = SimpleNamespace(metadata=dict(chart_policy='OwnedPairedPrefixCuts'))
        self.surface = SimpleNamespace(metadata={})

    def test_only_a_physical_slope_rejection_retries_the_chart(self):
        for outcome in (self.surface, ValueError('bad source'), CompoundPhysicalSlopeError('slope limit')):
            with self.subTest(outcome=outcome):
                attempts = [outcome, self.surface]

                def evaluate(chart, context, one_sided):
                    value = attempts.pop(0)
                    if isinstance(value, ValueError):
                        raise value
                    return iter_return(value)

                with patch.object(CompoundQuadChart, 'build_steps', return_value=iter_return(self.primary)), \
                        patch.object(self.builder, '_build_on_chart_steps', side_effect=evaluate) as evaluate_chart, \
                        patch.object(paired_interval_atlas, 'retry_owned_prefix_steps',
                                     return_value=iter_return(self.alternate)) as retry:
                    if type(outcome) is ValueError:
                        with self.assertRaisesRegex(ValueError, 'bad source'):
                            self.builder.build(self.group, self.context)
                    else:
                        self.assertIs(self.builder.build(self.group, self.context), self.surface)
                    if isinstance(outcome, CompoundPhysicalSlopeError):
                        retry.assert_called_once()
                        self.assertIs(retry.call_args.args[1], self.group)
                        self.assertEqual(evaluate_chart.call_count, 2)
                        self.assertEqual(self.surface.metadata['physical_slope_chart_retry']['accepted_chart'],
                                         'OwnedPairedPrefixCuts')
                    else:
                        retry.assert_not_called()
                        self.assertEqual(evaluate_chart.call_count, 1)

    def test_rejected_alternate_stops_after_one_retry(self):
        with patch.object(CompoundQuadChart, 'build_steps', return_value=iter_return(self.primary)), \
                patch.object(self.builder, '_build_on_chart_steps', side_effect=[
                    CompoundPhysicalSlopeError('primary slope'), CompoundPhysicalSlopeError('alternate slope')]), \
                patch.object(paired_interval_atlas, 'retry_owned_prefix_steps',
                             return_value=iter_return(self.alternate)) as retry:
            with self.assertRaisesRegex(ValueError, 'primary slope.*alternate slope'):
                self.builder.build(self.group, self.context)
            retry.assert_called_once()

    def test_cancellation_closes_the_alternate_chart_builder(self):
        closed = []

        def alternate():
            try:
                yield "alternate chart"
            finally:
                closed.append(True)
            return self.alternate

        with patch.object(CompoundQuadChart, 'build_steps', return_value=iter_return(self.primary)), \
                patch.object(self.builder, '_build_on_chart_steps',
                             side_effect=CompoundPhysicalSlopeError('primary slope')) as evaluate_chart, \
                patch.object(paired_interval_atlas, 'retry_owned_prefix_steps', return_value=alternate()):
            steps = self.builder.build_steps(self.group, self.context)
            next(steps)
            self.assertEqual(next(steps), "alternate chart")
            steps.close()
            self.assertEqual(closed, [True])
            evaluate_chart.assert_called_once()

    def test_retry_cannot_build_a_chart_after_source_proof_failure(self):
        with patch.object(paired_interval_atlas, 'certify_layout_steps', side_effect=ValueError('bad width')), \
                patch.object(paired_interval_atlas, '_owned_prefix_chart_steps') as chart:
            with self.assertRaisesRegex(ValueError, 'bad width'):
                drain_steps(paired_interval_atlas.retry_owned_prefix_steps(
                    self.builder, self.group, self.context, 'primary slope'))
            chart.assert_not_called()


def iter_return(value):
    yield
    return value


if __name__=='__main__':unittest.main()
