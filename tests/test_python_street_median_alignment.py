"""Original terminal identity and conforming median subdivision."""
from dataclasses import replace
import unittest
import numpy as np
import _python_street_package
from tested_python_streets.bundle_scope import aligned_network
from tested_python_streets.model import (Bundle, BundleMember, End, Intersection,
                                         Network, Section, Traversal)
from tested_python_streets.median_terminals import graded_body_panels
from tested_python_streets.patterns import PatternLibrary


def corridor(length=80., sign=1, swap=False, reverse=False, extra=False, gap=10.):
    def point(x, y):
        return (0.8*x-0.6*y, 0.6*x+0.8*y, 0.)
    a, b = point(0, sign*gap), point(length, sign*gap)
    c, d = point(length, 0), point(0, 0)
    edges = [(a,b), (c,d), (a,d), (b,c)]
    if extra:
        edges.append((a,d))
    sections = tuple(Section(i,i,p[::-1] if reverse else p) for i,p in enumerate(edges,1))
    junctions = tuple(Intersection(i, tuple(End(s.id, e) for s in sections
                        for e,p in enumerate(s.points) if p == vertex))
                      for i,vertex in enumerate((a,b,c,d),1))
    members = tuple(BundleMember((Traversal(i, not reverse),)) for i in (1,2))
    return Network('cross', sections, junctions, (Bundle(1, members[::-1] if swap else members),))


class AlignmentTests(unittest.TestCase):
    def test_orientation_is_derived_and_stable(self):
        for sign in (-1,1):
            for swap in (True,False):
                for reverse in (True,False):
                    source = corridor(sign=sign, swap=swap, reverse=reverse)
                    before = source.to_dict()
                    aligned, changes = aligned_network(source)
                    self.assertEqual(changes[0]['reversed_sections'], (2 if (sign > 0) != swap else 1,))
                    self.assertIs(aligned.sections, source.sections)
                    self.assertEqual(before, source.to_dict())
                    self.assertIs(aligned_network(aligned)[0], aligned)

    def test_require_two_unique_links_and_longitudinal_overlap(self):
        n = corridor()
        touch = replace(n.sections[0], points=(n.sections[0].points[0], (32.,24.,0.),
                                               n.sections[0].points[-1]))
        for source in (replace(n, intersections=n.intersections[:-1]), corridor(extra=True),
                       corridor(length=5), replace(n, sections=(touch, *n.sections[1:]))):
            self.assertIs(aligned_network(source)[0], source)

    def test_shared_rows_and_odd_end_parity(self):
        for flip in (False, True):
            def bank(count,y):
                return np.column_stack((np.linspace(0,6,count+1),np.full(count+1,y),np.zeros(count+1)))
            left, right = bank(12 if flip else 6,5), bank(6 if flip else 12,0)
            front, back = (np.linspace(left[i],right[i],6) for i in (0,-1))
            pieces = list(graded_body_panels((left,right),(0,0),(len(left)-1,len(right)-1),
                                             front,back,PatternLibrary(),1.))
            self.assertEqual(len(pieces),2)
            self.assertIs(pieces[0][1],pieces[1][0])
            self.assertEqual(len(pieces[0][1])%2,1)
            for _,_,mesh in pieces:
                mesh.validate()
