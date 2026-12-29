"""Ordinary divided crossings require physical and semantic evidence."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
import numpy as np
import _python_street_package
from _python_street_fixtures import compound_cross_network
from tested_python_streets import model
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.compound_preparation import DeferredCompoundPlanner
from tested_python_streets.divided_crossings import classify, UnprovenCrossing, with_crossing_origins
from tested_python_streets.divided_crossing_layout import certify_clearance
from tested_python_streets.model import End, Key, Network
from tested_python_streets.paths import Path
from tested_python_streets.updates import drain_steps


def fixture():
    """Two one-way pairs, four short links around an apparent island."""
    n = compound_cross_network(model)
    inside = {2, 5, 8, 11}
    sites = tuple(replace(j, radius=4., radius_modes=('STYLE',)*len(j.ends)) for j in n.intersections)
    def section(s):
        width = 10.8 if s.id <= 6 else 5.
        category = 'primary' if s.id <= 6 else 'secondary'
        if s.id in inside:
            width = 2.7 if s.id <= 6 else 2.5
            category += '_link'
        def point(x, y, z):
            return (1.7*x if abs(x) == 5 else x, 1.8*y if abs(y) == 5 else y, z)
        return replace(s, width=width, category=category, width_inferred=True,
                       points=tuple(point(*p) for p in s.points))
    bundles = tuple(model.Bundle(10*i+j, tuple(model.BundleMember((m.path[j],)) for m in b.members))
                    for i, b in enumerate(n.bundles, 1) for j in range(3))
    n = replace(n, sections=tuple(map(section, n.sections)), bundles=bundles, intersections=sites,
                settings=replace(n.settings, exaggeration=1.))
    owners = {e: j.id for j in sites for e in j.ends}
    ring, records = [], []
    for b in bundles:
        if set(b.sections) <= inside:
            continue
        endpoints = []
        for sid in b.sections:
            e, = (e for e in owners if e.section_id == sid)
            x = dict(terminal_kind='Section', terminal_id=sid, end=e.end, street_id=n.section_index[sid].street_id)
            records.append(dict(logical_connector_id=b.id, physical_junction_id=owners[e], endpoint=x, status='EXACT'))
            endpoints.append(x)
        ring.append(dict(connector_id=b.id, item_id=b.id, item_kind='Bundle', endpoints=endpoints))
    origins = dict(components=[dict(physical_junction_ids=[j.id for j in sites], logical_junction_ids=[51],
                                    status='MAPPED', shared_physical_junction_ids=[], unresolved=[])],
                   logical=[dict(junction=dict(junction_id=51, ring=ring), endpoints=records)])
    originals = {s.id: dict(category=s.category, tags=dict(oneway='-1' if 4 <= s.id <= 9 else 'yes'))
                 for s in n.sections}
    return n, origins, originals


def evaluate(n):
    index = n.section_index
    layouts = {}
    for j in n.intersections:
        approaches = []
        for e in j.ends:
            s = index[e.section_id]
            a, b = np.asarray(s.points[::-1] if e.end else s.points)[:2, :2]
            approaches.append(SimpleNamespace(source=s, end=e.end, origin=a, width=s.width, offset=0.,
                                              direction=(b-a)/np.linalg.norm(b-a)))
        layouts[j.key] = SimpleNamespace(approaches=approaches)
    planner = DeferredCompoundPlanner(SimpleNamespace(network=n), n.intersections, layouts)
    origin, = (j.crossing_origin for j in n.intersections if j.crossing_origin)
    return classify(planner, origin, index)


class DividedCrossingTests(unittest.TestCase):
    def test_exact_ports_survive_save_and_arbitrary_iteration_order(self):
        n = with_crossing_origins(*fixture())
        saved = Network.from_dict(json.loads(json.dumps(n.to_dict())))
        self.assertEqual(saved, n)
        crossing = evaluate(saved)
        self.assertEqual(len(crossing.medians), 4)
        self.assertEqual(len(crossing.through), 4)
        self.assertEqual(dict(crossing.widths), {2: 10.8, 5: 10.8, 8: 5., 11: 5.})
        reordered = replace(n, intersections=tuple(replace(j, ends=j.ends[::-1]) for j in n.intersections[::-1]),
                            sections=n.sections[::-1], bundles=n.bundles[::-1])
        self.assertEqual(evaluate(reordered), crossing)
        legacy, _, _ = fixture()
        self.assertEqual(Network.from_dict(legacy.to_dict()), legacy)
        self.assertFalse(any(j.crossing_origin for j in legacy.intersections))

    def test_protected_sources_and_uncertain_origins_do_not_allow_paving(self):
        for tag in (dict(junction='circular'), dict(junction='roundabout'), dict(layer='1'),
                    dict(bridge='yes'), dict(tunnel='yes')):
            n, origins, originals = fixture()
            originals[8]['tags'].update(tag)
            self.assertIs(with_crossing_origins(n, origins, originals), n)
        for key, value in (('status', 'UNRESOLVED'), ('shared_physical_junction_ids', [1])):
            n, origins, originals = fixture()
            origins['components'][0][key] = value
            self.assertIs(with_crossing_origins(n, origins, originals), n)
        n, origins, originals = fixture()
        origins['logical'][0]['endpoints'][0]['physical_junction_id'] = 9999
        self.assertIs(with_crossing_origins(n, origins, originals), n)

    def test_recheck_flow_scale_and_explicit_width(self):
        n, origins, originals = fixture()
        originals[8]['tags']['oneway'] = 'yes'
        with self.assertRaises(UnprovenCrossing):
            evaluate(with_crossing_origins(n, origins, originals))
        n = with_crossing_origins(*fixture())
        block = replace(n, sections=tuple(replace(s, points=tuple(tuple(10.*v for v in p) for p in s.points))
                                          for s in n.sections))
        with self.assertRaises(UnprovenCrossing):
            evaluate(block)
        narrow = replace(n, sections=tuple(replace(s, width_inferred=False) if s.id == 2 else s
                                           for s in n.sections))
        with self.assertRaises(UnprovenCrossing):
            evaluate(narrow)

    def test_reflection_rotation_and_oblique_axes_retain_the_same_routes(self):
        n = with_crossing_origins(*fixture())
        expected = evaluate(n)
        for matrix in (np.array(((-1., 0.), (0., 1.))), np.array(((0., -1.), (1., 0.))),
                       np.array(((1., .3), (0., 1.)))):
            def transform(s):
                points = np.asarray(s.points)
                points[:, :2] = points[:, :2] @ matrix.T + (210., 230.)
                return replace(s, points=points)
            moved = replace(n, sections=tuple(map(transform, n.sections)))
            self.assertEqual(evaluate(moved).through, expected.through)

    def test_explicit_interior_seam_can_be_traced_without_spatial_welding(self):
        n, origins, originals = fixture()
        a = n.section_index[2]
        mid = tuple(np.mean(a.points, axis=0))
        second = replace(a, id=90, points=(mid, a.points[-1]))
        originals[90] = originals[2]
        sections = tuple(replace(s, points=(s.points[0], mid)) if s.id == 2 else s for s in n.sections)
        def reassign(j):
            return replace(j, ends=tuple(End(90, 1) if e == End(2, 1) else e for e in j.ends))
        def extend(m):
            return replace(m, path=(*m.path, model.Traversal(90))) if m.path[0].section_id == 2 else m
        n = replace(n, sections=(*sections, second), intersections=tuple(map(reassign, n.intersections)),
                    bundles=tuple(replace(b, members=tuple(map(extend, b.members))) for b in n.bundles))
        self.assertIs(with_crossing_origins(n, origins, originals), n)
        n = replace(n, connections=(model.Connection(80, (End(2, 1), End(90, 0))),))
        crossing = evaluate(with_crossing_origins(n, origins, originals))
        self.assertEqual(dict(crossing.widths)[90], 10.8)

    def test_fifth_street_is_allowed_only_if_through_pairing_remains_unique(self):
        n, origins, originals = fixture()
        site = next(j for j in n.intersections if End(5, 1) in j.ends)
        point = n.section_index[5].points[-1]
        arm = model.Section(50, 50, (point, (33., 34., 0.)))
        originals[50] = dict(category=arm.category, tags={})
        tag = dict(terminal_kind='Section', terminal_id=50, end=0, street_id=50)
        logical, = origins['logical']
        logical['junction']['ring'].append(dict(connector_id=50, item_id=50, item_kind='Street', endpoints=[tag]))
        logical['endpoints'].append(dict(logical_connector_id=50, physical_junction_id=site.id,
                                         status='EXACT', endpoint=tag))
        extra = replace(site, ends=(*site.ends, End(50, 0)), radius_modes=(*site.radius_modes, 'STYLE'))
        n = replace(n, sections=(*n.sections, arm),
                    intersections=tuple(extra if j == site else j for j in n.intersections))
        n = with_crossing_origins(n, origins, originals)
        self.assertEqual(len(evaluate(n).through), 4)
        moved = replace(arm, points=(point, (33., 10., 0.)))
        with self.assertRaises(UnprovenCrossing):
            evaluate(replace(n, sections=(*n.sections[:-1], moved)))

    def test_clearance_guard_checks_whole_edge_between_vertices(self):
        s = model.Section(7, 7, ((0., 0., 0.), (5., 0., 0.)), width=2.)
        context = {Key('path', 7): Path(s)}
        crossing = SimpleNamespace(widths=((7, 6.),))
        xy = np.array(((-10., -4.), (20., -4.), (20., 4.), (-10., 4.)))
        certify_clearance(context, xy, crossing)
        xy[2:, 1] = 2.
        with self.assertRaises(UnprovenCrossing):
            certify_clearance(context, xy, crossing)

    def test_strict_shoulders_cannot_shrink_to_make_a_median_fit(self):
        from tested_python_streets.divided_crossing_layout import _fit_pair
        from tested_python_streets.intersections import Approach
        from tested_python_streets.profiles import Crown
        from tested_python_streets.routes import RouteTopology
        n = with_crossing_origins(*fixture())
        proof = evaluate(n)
        first, last = next(pair for pair in proof.medians if pair[0].section_id == 4)
        chain = ((first, End(8, 1)), (End(8, 0), last))
        arms = {e: Approach(Path(n.section_index[e.section_id]), e.end, Crown(.08, 0.))
                for pair in chain for e in pair}
        planner = SimpleNamespace(topology=RouteTopology(n), sites={j.key: j for j in n.intersections},
                                  context=SimpleNamespace(network=n))
        widths = dict(proof.widths)
        corners = drain_steps(_fit_pair(planner, chain, arms, widths))
        self.assertTrue(all(.5 <= c.radius < c.requested_radius for c in corners))
        self.assertEqual(arms[End(8, 0)].width, 2.5)
        planner.sites = {j.key: replace(j, radius_modes=('STRICT',)*len(j.ends)) for j in n.intersections}
        with self.assertRaises(UnprovenCrossing):
            drain_steps(_fit_pair(planner, chain, arms, widths))

    def test_update_changes_only_derived_clearance_and_matches_a_fresh_build(self):
        n = with_crossing_origins(*fixture())
        backend = PythonMeshBackend(n.settings)
        initial = backend.prepare(n)
        backend.commit(initial)
        key = Key('junction_mesh', min(j.id for j in n.intersections))
        changed = replace(n, sections=tuple(replace(s, width=10.95, width_inferred=False)
                                            if s.id == 1 else s for s in n.sections))
        update = backend.prepare(changed)
        fresh = PythonMeshBackend(changed.settings).prepare(changed)
        part = update.products[key]
        self.assertEqual(dict(part.metadata['divided_crossing']['clearance_widths'])[2], 10.95)
        self.assertEqual(changed.section_index[2].width, 2.7)
        self.assertIn(key, update.rebuilt)
        np.testing.assert_array_equal(part.mesh.xyz, fresh.products[key].mesh.xyz)
        np.testing.assert_array_equal(part.mesh.quads, fresh.products[key].mesh.quads)
        backend.commit(update)
        restored = backend.prepare(n)
        np.testing.assert_array_equal(restored.products[key].mesh.xyz, initial.products[key].mesh.xyz)
        np.testing.assert_array_equal(restored.products[key].mesh.uv_layers['UVMap'],
                                      initial.products[key].mesh.uv_layers['UVMap'])

    def test_clear_pavement_and_four_exterior_medians(self):
        n = with_crossing_origins(*fixture())
        backend = PythonMeshBackend(n.settings)
        result = backend.prepare(n)
        owner = min(j.id for j in n.intersections)
        pavement = result.products[Key('junction_mesh', owner)]
        self.assertEqual(pavement.metadata['divided_crossing']['logical_id'], 51)
        self.assertEqual(sorted(pavement.metadata['consumed_sections']), [2, 5, 8, 11])
        self.assertIsNone(result.products[Key('junction_grass', owner)])
        self.assertEqual({key.id for key, part in result.products.items()
                          if key.kind == 'separator' and getattr(part, 'mesh', None) is not None}, {10, 12, 20, 22})
        self.assertIn('UVMap', pavement.mesh.uv_layers)
        self.assertLessEqual(float(pavement.mesh.quad_slopes().max()), .10001)
        self.assertLessEqual(float(pavement.mesh.xyz[:, 2].max()), .080001)
        backend.commit(result)
        self.assertFalse(backend.prepare(n).rebuilt)
        second = PythonMeshBackend(n.settings)
        replay = drain_steps(second.prepare_steps(Network.from_dict(json.loads(json.dumps(n.to_dict())))))
        for key, part in result.products.items():
            if getattr(part, 'mesh', None) is not None:
                other = replay.products[key].mesh
                np.testing.assert_array_equal(part.mesh.xyz, other.xyz)
                np.testing.assert_array_equal(part.mesh.quads, other.quads)
                np.testing.assert_array_equal(part.mesh.uv_layers['UVMap'], other.uv_layers['UVMap'])


if __name__ == '__main__':
    unittest.main()
