"""Declared source pieces change jet evaluation, never physical edge weights."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from test_python_street_surfaces import boundary_data
from tested_python_streets.conditions import PlateauEdge
from tested_python_streets.surface_fields import BoundaryJetField


class Kink:
    def sample(self,t):
        at=np.asarray(t)
        return np.full(at.shape,.04),np.stack((np.zeros(at.shape),.02+.04*abs(at-.371)),axis=-1)


class DeclaredKink(Kink):
    def polynomial_breaks(self):return (.371,)


class Linear:
    def sample(self,t):
        at=np.asarray(t)
        return np.full(at.shape,.04),np.stack((np.zeros(at.shape),.02+.04*at),axis=-1)


class SplitLinear(Linear):
    def polynomial_breaks(self):return (.123,.4567)


class OneSided:
    def polynomial_breaks(self):return (.5,)
    def sample(self,t):
        at=np.asarray(t)
        return np.full(at.shape,.04),np.stack((np.zeros(at.shape),np.where(at<.5,.02,.07)),axis=-1)
    def sample_piece(self,t,first,last):
        at=np.asarray(t);value=.02 if .5*(first+last)<.5 else .07
        return np.full(at.shape,.04),np.stack((np.zeros(at.shape),np.full(at.shape,value)),axis=-1)


def boundary(rule):
    return replace(boundary_data(),heights=np.full(4,.04),gradients=np.zeros((4,2)),
                   rules=(rule,PlateauEdge(.04),PlateauEdge(.04),PlateauEdge(.04)))


class BoundaryJetPieceTests(unittest.TestCase):
    def test_degree_five_windows_preserve_supplied_coefficients_and_replay_errors(self):
        from tested_python_streets import boundary_jet_batch as batch
        from tested_python_streets.conditions import CurbEdge
        for count in (63, 64, 65):
            rules = tuple(CurbEdge(.02, .07, .03, .04, count, i, i+1, (1., 0.))
                          for i in range(count))
            intervals = [(0., 1.)] * count
            def compile_all(scratch):
                return [row for row in batch.compile_steps(rules, intervals, 1e-8, scratch)
                        if row is not None]
            with patch.object(batch, '_fit', side_effect=AssertionError):
                expected = compile_all(4096)
            for error in (None, np.linalg.LinAlgError('replay')):
                with patch.object(batch, '_fit', wraps=batch._fit, side_effect=error) as fit:
                    result = compile_all(8 << 20)
                    self.assertEqual(fit.call_count, (count+63)//64)
                self.assertEqual(len(result), count)
                for actual, reference in zip(result, expected):
                    self.assertEqual(actual[0].tobytes(), reference[0].tobytes())
                    self.assertEqual(actual[1:], reference[1:])

    def test_batch_keeps_exact_branch_side_and_horner_order(self):
        class ManyKnots(OneSided):
            def polynomial_breaks(self):
                return (.125, np.nextafter(.125, 1.), .25, .375, .5, .99)

        rules = (SplitLinear(), OneSided(), PlateauEdge(.04), ManyKnots())
        field = BoundaryJetField((replace(boundary(Linear()), rules=rules),))
        rng = np.random.default_rng(814)
        t = rng.uniform(-1., 2., (6000, 4)).clip(0., 1.)
        for edge, rule in enumerate(rules):
            for i, x in enumerate(getattr(rule, 'polynomial_breaks', lambda: ())()):
                t[3*i:3*i+3, edge] = np.nextafter(x, 0.), x, np.nextafter(x, 1.)
        expected = np.empty(t.shape + (3,))
        for edge, rule in enumerate(rules):
            bounds = np.asarray((0., *getattr(rule, 'polynomial_breaks', lambda: ())(), 1.))
            # Independent per-edge search, including both clamped ends.
            at = t[:, edge]
            branch = np.searchsorted(bounds[1:-1], at, side='right')
            local = (at - bounds[branch]) / (bounds[branch + 1] - bounds[branch])
            value = np.zeros((len(t), 3))
            for c in field.coefficients[::-1]:
                value = value * local[:, None] + c[field._offsets[edge] + branch]
            expected[:, edge] = value
        np.testing.assert_array_equal(field._projected_jets(t), expected)

    def test_large_unsplit_field_retains_the_original_height_blend(self):
        from _python_surface_performance_reference import ReferenceBoundaryJetField
        data = replace(boundary(Linear()), rules=(Linear(),) * 4)
        controls = tuple(replace(data, xy=data.xy + (2*i, 0.)) for i in range(12))
        sample = np.random.default_rng(24).uniform((-10., -4.), (35., 7.), (1337, 2))
        points = np.vstack((sample, *(b.xy for b in controls)))
        expected = ReferenceBoundaryJetField(controls)(points)
        actual = BoundaryJetField(controls, scratch_bytes=16384)(points)
        np.testing.assert_array_equal(actual, expected)

    def test_declared_knot_meets_original_fit_limit_and_keeps_original_edge_weights(self):
        with self.assertRaisesRegex(ValueError,'different approximation branch'):
            BoundaryJetField((boundary(Kink()),))
        data=boundary(DeclaredKink());field=BoundaryJetField((data,))
        self.assertLessEqual(field.metadata['maximum_sampled_fit_error'],1e-8)
        self.assertEqual(field.metadata['declared_polynomial_pieces']['prediction_branches'],5)
        np.testing.assert_array_equal(field.origins,data.xy)
        np.testing.assert_array_equal(field.edges,np.roll(data.xy,-1,axis=0)-data.xy)
        points=np.array(((.2,.1),(.6,.3),(.37,.02),(.8,.4)))
        x,y=points.T;gradient=.02+.04*abs(x-.371)
        # Four original unit edges retain their inverse-fourth-distance weights.
        edge_weight_fraction=1./(1.+(y/(1.-x))**4+(y/(1.-y))**4+(y/x)**4)
        expected=.04+.06*np.tanh(y*gradient/.06)*edge_weight_fraction
        np.testing.assert_allclose(field(points),expected,atol=2e-13,rtol=0.)

    def test_redundant_declared_breaks_preserve_the_original_field_and_batching(self):
        points=np.random.default_rng(1729).uniform(.01,.99,(1001,2))
        original=BoundaryJetField((boundary(Linear()),))
        split=BoundaryJetField((boundary(SplitLinear()),))
        small=BoundaryJetField((boundary(SplitLinear()),),scratch_bytes=4096)
        np.testing.assert_allclose(split(points),original(points),atol=5e-16,rtol=0.)
        np.testing.assert_allclose(small(points),split(points),atol=5e-16,rtol=0.)
        self.assertEqual(split.batch_rows,original.batch_rows)
        for _,bounds,coefficients in split._pieces:
            self.assertFalse(bounds.flags.writeable);self.assertFalse(coefficients.flags.writeable)

    def test_compilation_can_yield_between_pieces_and_reproduce_the_sync_field(self):
        from tested_python_streets.updates import drain_steps
        data = boundary(SplitLinear())
        points = np.array(((.1,.1),(.4,.2),(.7,.3)))
        expected = BoundaryJetField((data,))
        work = BoundaryJetField.build_steps((data,))
        next(work)
        next(work)
        work.close()
        actual = drain_steps(BoundaryJetField.build_steps((data,)))
        self.assertEqual(actual.metadata, expected.metadata)
        np.testing.assert_array_equal(actual(points), expected(points))

    def test_true_one_sided_source_jets_are_not_averaged_at_a_declared_break(self):
        field=BoundaryJetField((boundary(OneSided()),))
        points=np.array(((.499,.1),(.5,.1),(.501,.1)))
        x,y=points.T;gradient=np.where(x<.5,.02,.07)
        weight=1./(1.+(y/(1.-x))**4+(y/(1.-y))**4+(y/x)**4)
        expected=.04+.06*np.tanh(y*gradient/.06)*weight
        np.testing.assert_allclose(field(points),expected,atol=2e-13,rtol=0.)

    def test_invalid_or_excessive_declarations_refuse_before_any_fit(self):
        for values in ([.5],(0.,), (1.,), (float('nan'),), (.7,.3), (.5,.5),
                       tuple(np.linspace(.0001,.9999,19999))):
            rule=DeclaredKink();rule.polynomial_breaks=lambda:values
            with patch.object(rule,'sample',side_effect=AssertionError('Budget must be checked before fitting')):
                with self.assertRaises(ValueError):BoundaryJetField((boundary(rule),))
        rule=DeclaredKink();rule.polynomial_breaks=False
        with self.assertRaises(ValueError):BoundaryJetField((boundary(rule),))

    def test_explicit_pieces_cannot_bypass_residual_degree_or_branch_guards(self):
        class Unresolved(DeclaredKink):
            def sample(self,t):
                at=np.asarray(t)
                return np.full(at.shape,.04),np.stack((np.zeros(at.shape),np.sin(1200.*at)),axis=-1)
        with self.assertRaisesRegex(ValueError,'different approximation branch'):
            BoundaryJetField((boundary(Unresolved()),))


if __name__=='__main__':unittest.main()
