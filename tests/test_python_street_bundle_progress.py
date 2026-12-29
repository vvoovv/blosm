"""The two merged Bundle lookups must preserve nested progress and cancellation."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import _python_street_package
from test_python_street_merged_bundles import source_for
from tested_python_streets.bundle_merged_entrances import preparation_key
from tested_python_streets.bundle_merged_plan import MergedBundlePlan
from tested_python_streets.bundles import BundleProvider
from tested_python_streets.model import Key
from tested_python_streets.ownership import PLAN
from tested_python_streets.updates import BuildContext


class BundleProgressTests(unittest.TestCase):
    def test_each_merged_lookup_forwards_progress_and_closes_unfinished_work(self):
        network = source_for(3)
        bundle = network.bundles[0]
        task = next(task for task in BundleProvider().tasks(network)
                    if task.key == Key('bundle_plan', bundle.id))
        for direct in (True, False):
            with self.subTest(ownership_lookup=direct):
                specification = object()
                sources = {bundle.id: specification} if direct else {}
                products = {PLAN: SimpleNamespace(bundle_sources=sources)}
                if not direct:
                    products[preparation_key(bundle)] = specification
                context = BuildContext(network, products, None)
                accepted = products.copy()
                checkpoint = object()
                plan = SimpleNamespace(mode='union')
                events = []

                def build(actual_context, actual_bundle, actual_specification):
                    self.assertIs(actual_context, context)
                    self.assertIs(actual_bundle, bundle)
                    self.assertIs(actual_specification, specification)
                    try:
                        yield checkpoint
                        events.append('finished')
                        return plan
                    finally:
                        events.append('closed')

                with patch.object(MergedBundlePlan, 'create_steps', side_effect=build):
                    pending = task.build.steps(context)
                    self.assertIs(next(pending), checkpoint)
                    pending.close()
                    self.assertEqual(events, ['closed'])
                    self.assertEqual(products, accepted)
                    self.assertIs(task.build(context), plan)
                    self.assertEqual(events, ['closed', 'finished', 'closed'])
