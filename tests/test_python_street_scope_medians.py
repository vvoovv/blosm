"""An open ground handoff cuts a rounded recess into a compound median."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import _python_street_package
from test_python_street_rounded_medians import example
from tested_python_streets.bundles import BundleProvider, Cap, Member
from tested_python_streets.model import End, Key, Section
from tested_python_streets.ownership import PLAN, CurbChainUnavailable
from tested_python_streets.scope_medians import open_cap, scope_roads
from tested_python_streets.updates import drain_steps
from tested_python_streets.uv import PlanarMapping, apply_mapping


def fixture(length=9., reverse=False):
    context, bundle, _, _ = example()
    owner = Key('intersection', 7)
    section = Section(3,3, ((0.,0.,3.),(length,0.,3.)), width=2., datum=3., scope_ends=(1-int(reverse),))
    site = SimpleNamespace(key=Key('intersection',8), ends=(End(3,int(reverse)),))
    context.network.section_index = {3:section}
    context.network.intersections = (site,)
    context.network.bundles = (bundle,)
    context.products[PLAN] = SimpleNamespace(owner=lambda key: owner)
    def frame(s):
        ones = np.ones_like(s)
        sign = -1 if reverse else 1
        return np.column_stack((length-s if reverse else s,0.*s)), None, np.column_stack((0.*s,-sign*ones))
    context.products[Key('path',3)] = SimpleNamespace(length=length, frame=frame)
    context.products[Key('profile',3)] = replace(context[Key('profile',1)],half=0)
    context.products[Key('road',3)] = SimpleNamespace(metadata=dict(
        compound_spans=[dict(owner=owner.text())], terrain_stations=np.linspace(0,length,17).tolist()))
    t = np.linspace(0.,np.pi,25)
    curves = [(np.column_stack((-2*np.sin(t), sign*(3+2*np.cos(t)), 3.04+.04*np.cos(t))),
               (3,int(reverse)),u) for sign,u in ((1,0.),(-1,1.))]
    for row,_,_ in curves:
        row[-1,0] = 0.
    return context,bundle,owner,curves


def cap_of(context,bundle,owner,curves):
    return open_cap(context,owner,curves,[row[0] for row,_,_ in curves])


def region(length=9.):
    args = fixture(length)
    context,bundle = args[:2]
    head = cap_of(*args)
    x = np.linspace(0.,68.,105)
    members = tuple(Member((),np.column_stack((x,0.*x+y,0.*x+3.08)),()) for y in (5.,-5.))
    t = np.linspace(0.,np.pi,33)
    end = Cap.rounded(np.column_stack((68.+5*np.sin(t),5*np.cos(t),3.+.08*np.cos(t)**2)))
    return context,bundle,members,[head,end]


class ScopeMedianTests(unittest.TestCase):
    def test_either_road_direction_and_only_private_arc_refined(self):
        for reverse in (True,False):
            cap = cap_of(*fixture(reverse=reverse))
            np.testing.assert_allclose(cap.arc[[0,6,-1]], [[9,1,3],[10,0,3],[9,-1,3]], atol=1e-14)
            np.testing.assert_allclose(np.linalg.norm(cap.arc[:,:2]-[9,0],axis=1),1.)
            refined = cap.refine_connector()
            self.assertEqual(len(refined.rim),len(cap.rim)+1)
            for original,new in zip(cap.banks,refined.banks):
                np.testing.assert_array_equal(original,new)

    def test_ambiguous_mouth_and_missing_scope_rejected(self):
        args = fixture()
        context,bundle,owner,curves = args
        self.assertIn(Key('road',3),scope_roads(context.network))
        with self.assertRaises(CurbChainUnavailable):
            cap_of(context,bundle,owner,[curves[0],curves[0]])
        with self.assertRaises(CurbChainUnavailable):
            cap_of(context,bundle,Key('intersection',9),curves)
        context.network.section_index[3] = replace(context.network.section_index[3],scope_ends=())
        with self.assertRaises(CurbChainUnavailable):
            cap_of(*args)

    def test_edited_endpoint_and_fitted_width_after_release(self):
        baseline = cap_of(*fixture())
        args = fixture(length=10.)
        ctx = args[0]
        road = ctx[Key('road',3)]
        road.mesh = None
        road.metadata['facing_edge_clearance'] = dict(
            stations=[0.,5.,10.], insets=[[0.,0.],[.2,.1],[0.,0.]])
        edited = cap_of(*args)
        np.testing.assert_allclose(edited.banks[0][8], [5.,.8,3.])
        np.testing.assert_allclose(edited.banks[1][8], [5.,-.9,3.])
        self.assertAlmostEqual(edited.arc[:,0].max()-baseline.arc[:,0].max(),1.)
        np.testing.assert_array_equal(cap_of(*fixture()).rim,baseline.rim)

    def test_update_tracks_absorbed_handoff_but_ignores_distant_road(self):
        from tested_python_streets.ownership import surface_key
        from tested_python_streets.separator_ports import PORTS
        ctx,bundle,owner,_ = fixture()
        ctx.products[PORTS] = SimpleNamespace(signature=lambda sections: [])
        local,far = Key('road',3),Key('road',4)
        sites = {local:Key('intersection',8),far:Key('intersection',10)}
        ctx[PLAN].owner = lambda key: owner if key == sites[local] else None
        ctx.task_digests = {surface_key(owner):'unchanged',local:'original',far:'old'}
        def signature():
            return BundleProvider.signature(ctx,bundle,(),(local,far),sites)
        with patch('tested_python_streets.bundle_compounds.compound_owners',return_value=(owner,)), \
                patch('tested_python_streets.bundle_regions.continuation_sections',return_value=set()):
            original = signature()
            ctx.task_digests[far] = 'new'
            self.assertEqual(original, signature())
            ctx.task_digests[local] = 'edited'
            self.assertNotEqual(original, signature())

    def test_physical_reconstruction_at_zero_and_ten(self):
        source = region()
        reference = BundleProvider.region(*source,0,compound=True)
        for scale in (0.,10.):
            ctx,bundle,members,caps = region()
            ctx.network.settings = replace(ctx.network.settings,exaggeration=scale)
            for m in members:
                m.rim[:,2] = 3.+scale*(m.rim[:,2]-3.)
            for c in caps:
                for name in ('first','middle','last'):
                    row = getattr(c,name).copy()
                    row[:,2] = 3.+scale*(row[:,2]-3.)
                    setattr(c,name,row)
            with patch('tested_python_streets.rounded_medians.physical_inputs',
                       return_value=(source[0],source[2],source[3])):
                result = BundleProvider.region(ctx,bundle,members,caps,0,compound=True)
            np.testing.assert_array_equal(result.mesh.quads,reference.mesh.quads)
            np.testing.assert_allclose(result.mesh.xyz[:,2],3.+scale*(reference.mesh.xyz[:,2]-3.),atol=1e-10)

    def test_cancellation_and_forward_reverse_region(self):
        args = region()
        ctx,bundle,members,caps = args
        steps = BundleProvider.region_steps(*args,0,compound=True)
        next(steps)
        steps.close()
        part = BundleProvider.region(*args,0,compound=True)
        flipped = tuple(Member((),m.rim[::-1],()) for m in members)
        other = drain_steps(BundleProvider.region_steps(ctx,bundle,flipped,caps[::-1],0,compound=True))
        np.testing.assert_array_equal(other.mesh.xyz,part.mesh.xyz)
        np.testing.assert_array_equal(other.mesh.quads,part.mesh.quads)
        first = apply_mapping(part.mesh,PlanarMapping())
        second = apply_mapping(other.mesh,PlanarMapping())
        for layer,uv in first.uv_layers.items():
            np.testing.assert_array_equal(uv,second.uv_layers[layer])
            np.testing.assert_array_equal(uv,first.xyz[first.quads,:2])
        self.assertLessEqual(part.metadata['maximum_stored_physical_slope'],.1000001)
        self.assertLessEqual(part.metadata['stored_drainage']['maximum_fill'],1e-6)

    def test_opening_beyond_the_last_body_cut_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no complete cross-section'):
            BundleProvider.region(*region(length=67.),0,compound=True)


if __name__ == '__main__':
    unittest.main()
