"""Clipped crest contacts and whole-edge angular grass repair."""
from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np
import _python_street_package
from test_python_street_internal_unions import network
from tested_python_streets import clipped_crest, model
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.direct_quad_layout import inset_physical_faces
from tested_python_streets.fixed_grass_heights import boundary_edges
from tested_python_streets.mesh import Mesh
from tested_python_streets.source_offset_rules import SourceOffsetRule
from tested_python_streets.updates import drain_steps


class ClippedCrestTests(unittest.TestCase):
    def test_native_contacts_and_fixed_cap_publication(self):
        original = clipped_crest.crest_contacts
        contacts = []

        def observe(resolver, spans, rules, ids):
            result = original(resolver, spans, rules, ids)
            if result is None:
                return None
            left, right = ids[0]-1, (ids[-1]+1) % len(spans)
            old = rules[left], rules[right]
            for before, after in zip(old, result):
                self.assertEqual(before.polynomial_breaks(), after.polynomial_breaks())
                for a, b, piece, _, _ in before.records:
                    t = np.linspace(0., 1., 9)
                    z, g = after.sample_piece(t, a, b)
                    if isinstance(piece, SourceOffsetRule):
                        h, grad = before.sample_piece(t, a, b)
                        np.testing.assert_array_equal(z, h)
                        np.testing.assert_array_equal(g, grad)
                    else:
                        np.testing.assert_array_equal(z, float(np.float32(.08)))
                        np.testing.assert_array_equal(g, 0.)
            # No shared claim, no authority to replace these arc fragments.
            from copy import copy
            stale = copy(resolver)
            stale.group = replace(resolver.group, claims=())
            self.assertIsNone(original(stale, spans, rules, ids))
            changed = list(rules)
            changed[ids[0]] = old[0]
            self.assertIsNone(original(resolver, spans, changed, ids))
            contacts.append((left, right))
            return result

        source = network(0)
        with patch.object(clipped_crest, 'crest_contacts', observe):
            backend = PythonMeshBackend(source.settings)
            result = drain_steps(backend.prepare_steps(source, cooperative_tasks=True))
        self.assertTrue(contacts)
        sep = result.products[model.Key('separator', 13)]
        caps = [cap for run in sep.metadata['runs'] for cap in run['separator']['caps']]
        corrected = [cap for cap in caps if 'fixed_grass_reconciliation' in cap]
        self.assertEqual(len(corrected), 2)
        for cap in corrected:
            proof = cap['fixed_grass_reconciliation']
            self.assertTrue(proof['exact_boundary'])
            self.assertGreater(proof['original_slope'], .1)
            self.assertEqual(cap['quality']['quads'], proof['original_quads'] + 4)
            self.assertLessEqual(proof['maximum_stored_physical_slope'], .1 + 1e-7)
            self.assertLessEqual(proof['drainage']['maximum_fill'], 1e-6)
        blocking = PythonMeshBackend(source.settings).prepare(source)
        for key, part in result.products.items():
            if getattr(part, 'mesh', None) is None:
                continue
            mesh, other = part.mesh, blocking.products[key].mesh
            np.testing.assert_array_equal(mesh.xyz, other.xyz)
            np.testing.assert_array_equal(mesh.quads, other.quads)
            self.assertEqual(set(mesh.uv_layers), set(other.uv_layers))
            for name in mesh.uv_layers:
                np.testing.assert_array_equal(mesh.uv_layers[name], other.uv_layers[name])

    def test_inset_preserves_outer_edges_and_bilinear_height(self):
        mesh = Mesh(np.array([[0, 0, 0], [1, 0, .04], [1, 1, .05], [0, 1, .01]]),
                    np.array([[0, 1, 2, 3]]), 'grass')
        bad = np.array([0])
        with self.assertRaises(ValueError):
            inset_physical_faces(mesh, bad, 4)
        with self.assertRaises(ValueError):
            inset_physical_faces(mesh.with_uv_layer('UVMap', np.zeros((1, 4, 2))), bad, 5)
        refined, choices = inset_physical_faces(mesh, bad, 5)
        self.assertEqual(len(choices), 1)
        self.assertEqual(len(refined.quads), 5)
        np.testing.assert_array_equal(boundary_edges(refined), boundary_edges(mesh))
        np.testing.assert_array_equal(refined.xyz[:4], mesh.xyz)
        x, y, z = refined.xyz.T
        np.testing.assert_allclose(z, .04*x+.01*y, atol=1e-15)
