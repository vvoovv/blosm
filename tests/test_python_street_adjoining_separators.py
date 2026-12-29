"""Two staggered T-junctions border one continuous median between Bundles."""
import unittest
from dataclasses import replace

import numpy as np
import _python_street_package
from tested_python_streets import model
from tested_python_streets.adjoining_separators import candidates, split_caps
from tested_python_streets.backend import PythonMeshBackend
from test_python_street_bundles import boundary_edges


def network():
    segments = [((-40,7),(4,7)), ((-40,-7),(-4,-7)), ((4,7),(40,7)),
                ((-4,-7),(40,-7)), ((4,7),(4,30)), ((-4,-7),(-4,-30))]
    sections = tuple(model.Section(i,i,((*a,0),(*b,0)),interpolation=0)
                     for i,(a,b) in enumerate(segments,1))
    junctions = tuple(model.Intersection(i,(model.End(i,1),model.End(i+2,0),model.End(i+4,0)))
                      for i in (1,2))
    bundles = tuple(model.Bundle(k,tuple(model.BundleMember((model.Traversal(i),))
                                        for i in (k,k+1))) for k in (1,3))
    return model.Network("adjoining medians",sections,junctions,bundles,
                         settings=model.Settings(exaggeration=1.))


class AdjoiningSeparatorsTests(unittest.TestCase):
    def test_two_bundles_publish_every_join_edge_and_invalidate_together(self):
        source = network()
        backend = PythonMeshBackend(source.settings)
        result = backend.prepare(source)
        (pair,) = candidates(source)
        caps = result.products[pair[0].key()]
        self.assertEqual(len(caps),2)
        seam = next(iter(caps.values())).middle
        for key in (model.Key("separator",1),model.Key("separator",3)):
            edges = boundary_edges(result.products[key].mesh)
            for a,b in zip(seam,seam[1:]):
                self.assertTrue(np.any(np.all(edges == (a,b),axis=(1,2)) |
                                       np.all(edges == (b,a),axis=(1,2))))
        backend.commit(result)
        sections = list(source.sections)
        sections[2] = replace(sections[2],width=7.)
        update = backend.prepare(replace(source,sections=tuple(sections)))
        self.assertTrue({pair[0].key(),model.Key("separator",1),model.Key("separator",3)} <= set(update.rebuilt))

    def test_reversed_member_order_reuses_every_original_curb_edge(self):
        a = np.array([(0.,2.,.08),(1.,2.,.08),(2.,2.,.08)])
        b = np.array([(-2.,0.,.08),(-1.,0.,.08),(0.,0.,.08)])
        first,second = split_caps(a,b,.5,swapped=True)
        np.testing.assert_array_equal(first.middle,second.middle[::-1])
        np.testing.assert_array_equal(np.vstack((first.first,second.last[1:])),a)
        np.testing.assert_array_equal(np.vstack((first.last[::-1],second.first[::-1][1:])),b)

    def test_a_real_crossroad_interrupts_both_separators(self):
        source = network()
        crossroad = replace(source.sections[4],points=((4.,7.,0.),(-4.,-7.,0.)))
        a,b = source.intersections
        b = replace(b,ends=(*b.ends[:2],model.End(crossroad.id,1)))
        source = replace(source,sections=(*source.sections[:4],crossroad),intersections=(a,b))
        (pair,) = candidates(source)
        result = PythonMeshBackend(source.settings).prepare(source)
        self.assertEqual(result.products[pair[0].key()],{})
        for bundle in source.bundles:
            self.assertIsNotNone(result.products[model.Key("separator",bundle.id)].mesh)


if __name__ == "__main__":
    unittest.main()
