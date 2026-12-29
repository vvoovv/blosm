"""Direct flat T transition, protected perimeter and opt-in Update policy."""
from dataclasses import replace
import unittest
import numpy as np
import _python_street_package
from _python_street_fixtures import fixture_networks
from tested_python_streets import model
from tested_python_streets.backend import PythonMeshBackend
from tested_python_streets.flat_tee import _pattern_steps
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.updates import drain_steps


KEY = model.Key('junction_mesh', 1)


def tee(angle=0., scale=1., order=0):
    net = fixture_networks(model)[0]
    c, s = np.cos(angle), np.sin(angle)
    rotation = scale*np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    sections = tuple(replace(a, points=tuple(map(tuple, np.array(a.points) @ rotation)),
                             width=scale*a.width, rise=.08*scale) for a in net.sections)
    j = net.intersections[0]
    j = replace(j, ends=j.ends[order:]+j.ends[:order], radius=j.radius*scale)
    return replace(net, sections=sections, intersections=(j,),
                   settings=replace(net.settings, cell_size=.9*scale, curve_tolerance=.005*scale))


def perimeter(mesh):
    edges = np.stack((mesh.quads, np.roll(mesh.quads, -1, axis=1)), axis=-1).reshape(-1,2)
    unique, first, counts = np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    assert counts.max() == 2 and len(np.unique(edges,axis=0)) == len(edges)
    assert len(mesh.xyz)-len(unique)+len(mesh.quads) == 1
    return {edge.tobytes() for edge in mesh.xyz[edges[first[counts==1]]]}


class TeeTests(unittest.TestCase):
    def test_unit_patterns_are_bounded_and_immutable(self):
        cache = PatternLibrary()
        for h in range(8,33,2):
            pattern = drain_steps(_pattern_steps(cache, h))
            self.assertIs(pattern, drain_steps(_pattern_steps(cache, h)))
            self.assertFalse(pattern.uv.flags.writeable)
            self.assertFalse(pattern.quads.flags.writeable)
            self.assertLess(len(pattern.quads),h*h)
            shift = pattern.uv.reshape(3,h+1,h+1,2)
            self.assertFalse(shift[:,:2].any() or shift[:,:,:2].any())
        cache = PatternLibrary(0)
        drain_steps(_pattern_steps(cache, 12))
        self.assertEqual(cache.bytes, 0)
        self.assertEqual(cache.stats()['patterns'], 0)

    def test_rotated_and_scaled(self):
        for angle, scale, order in [(0.,1.,0),(.72,1.,1),(1.6,1.1,2),(1.6,2.,2)]:
            net = tee(angle,scale,order)
            old = PythonMeshBackend(net.settings).prepare(net).products[KEY]
            new = PythonMeshBackend(net.settings,experimental_flat_tees=True).prepare(net).products[KEY]
            if old.metadata['rows'] < 16:
                np.testing.assert_array_equal(new.mesh.xyz,old.mesh.xyz)
                np.testing.assert_array_equal(new.mesh.quads,old.mesh.quads)
            else:
                self.assertLess(len(new.mesh.quads),len(old.mesh.quads))
            self.assertEqual(perimeter(new.mesh), perimeter(old.mesh))
            self.assertEqual(new.metadata['physical_slopes']['maximum'], old.metadata['physical_slopes']['maximum'])
            np.testing.assert_array_equal(new.mesh.uv_layers['UVMap'], new.mesh.xyz[new.mesh.quads,:2])

    def test_update_and_fallback(self):
        net = tee()
        backend = PythonMeshBackend(net.settings,experimental_flat_tees=True)
        p = drain_steps(backend.prepare_steps(net))
        backend.commit(p)
        self.assertFalse(backend.prepare(net).rebuilt)
        changed = replace(net, sections=(replace(net.sections[0],rise=.07), *net.sections[1:]))
        update = backend.prepare(changed)
        fresh = PythonMeshBackend(net.settings).prepare(changed)
        self.assertIn(KEY,update.rebuilt)
        for key in ('xyz','quads'):
            np.testing.assert_array_equal(getattr(update.products[KEY].mesh,key),
                                          getattr(fresh.products[KEY].mesh,key))
