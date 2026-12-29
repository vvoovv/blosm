"""An ordinary circular rise can share sampled edges with both native leads."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
import test_python_street_attached_angular as fixture
from tested_python_streets import intact_corner as arc, ordinary_angular_ports as ports
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.model import End, Key
from tested_python_streets.updates import drain_steps


def parts(update):
    return {k: (p.mesh.xyz.tobytes(), p.mesh.quads.tobytes(), p.mesh.uv_layers['UVMap'].tobytes())
            for k, p in update.products.items() if getattr(p, 'mesh', None) is not None}


class IntactCornerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = fixture.source_network(0, radius=20.)
        cls.calls = []
        cls.bindings = []
        original, check = arc.intact_steps, ports.ordinary_ports

        def observe(*args):
            ok = yield from original(*args)
            if ok:
                cls.calls.append(args)
            return ok

        def record(*args):
            ok = check(*args)
            if ok:
                cls.bindings.append(args)
            return ok

        with patch.object(arc, 'intact_steps', observe), patch.object(ports, 'ordinary_ports', record):
            cls.first = PythonMeshBackend(cls.source.settings).prepare(cls.source)

    def test_authentic_mirrored_contacts(self):
        self.assertEqual({args[0].group.members[0].id for args in self.calls}, {200, 210})
        for args in self.calls:
            resolver, spans, xy, raw, ids, align = args
            self.assertTrue(drain_steps(arc.intact_steps(*args)))
            with patch.object(resolver, 'maximum_slope', .04):
                self.assertFalse(drain_steps(arc.intact_steps(*args)))
            layout = next(iter(resolver.sources.values())).layout
            with patch.object(layout, 'ordinary_complete_mouth_clearance', None):
                self.assertFalse(drain_steps(arc.intact_steps(*args)))
            broken = list(spans)
            broken[ids[0]] = spans[ids[-1]]
            self.assertFalse(drain_steps(arc.intact_steps(resolver, broken, xy, raw, ids, align)))
            flank = (ids[0]-1 if align[0] > 0 else (ids[-1]+1) % len(raw))
            native = raw[flank].records[0 if align[0] > 0 else -1][2]
            z, gradient = native.sample(float(align[0] > 0))
            for bad in ((z, -gradient), (z+.001, gradient)):
                with patch.object(native, 'sample', return_value=bad):
                    self.assertFalse(drain_steps(arc.intact_steps(*args)))
            pending = arc.intact_steps(*args)
            self.assertIsNone(next(pending))
            pending.close()

    def test_missing_and_merged_ports(self):
        ctx, bundle, owners = self.bindings[0]
        self.assertTrue(ports.ordinary_ports(ctx, bundle, owners))
        visible = ctx[ports.PORTS].resolve(End(17, 0))
        binding = ports.bind_physical_port(ctx, visible, End(17, 0))
        points = dict(binding.product.port_points)
        del points[17, 0, .5]
        with patch.object(binding.product, 'port_points', points):
            self.assertFalse(ports.ordinary_ports(ctx, bundle, owners))
        with patch.object(ports, 'bind_physical_port', return_value=replace(binding, aliases=binding.aliases*2)):
            self.assertFalse(ports.ordinary_ports(ctx, bundle, owners))

    def test_only_visible_overlap(self):
        class Ray:
            stations = np.array([0., .5, 1.])

            def __init__(self, h):
                self.h = h

            def __call__(self, t):
                return np.column_stack((t, np.interp(t, self.stations, self.h)))

        for h, expected in (([1., 1., 1.], False), ([1., 0., 1.], False),
                            ([1., -1., 1.], True), ([-1., -1., 1.], False)):
            domain = SimpleNamespace(head=0., tail=1., frame=SimpleNamespace(local=lambda v: v),
                                     rays=[None, Ray(h), Ray([0.]*3)])
            self.assertEqual(ports.visible_overlap(domain), expected)

    def test_cooperative_update_and_restore(self):
        backend = PythonMeshBackend(self.source.settings)
        initial = drain_steps(backend.prepare_steps(self.source))
        self.assertEqual(parts(self.first), parts(initial))
        backend.commit(initial)
        self.assertFalse(backend.prepare(self.source).rebuilt)
        changed = replace(self.source, sections=tuple(
            replace(s, width=float(np.float32(6.1))) if s.id == 17 else s
            for s in self.source.sections))
        revised = drain_steps(backend.prepare_steps(changed))
        self.assertNotEqual(parts(initial), parts(revised))
        self.assertEqual(parts(revised), parts(PythonMeshBackend(changed.settings).prepare(changed)))
        self.assertNotIn(Key('road', 99), revised.rebuilt)
        backend.commit(revised)
        self.assertEqual(parts(backend.prepare(self.source)), parts(initial))

    def test_physical_caps_at_zero_display(self):
        source = fixture.source_network(0, radius=20., exaggeration=0.)
        result = PythonMeshBackend(source.settings).prepare(source)
        plan = fixture.AttachedAngularTests().qualify(source, result)
        self.assertGreater(plan.grass_query.heights.max(), .07)
