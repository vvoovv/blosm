"""Plan-local numerical contact and projected support reuse."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets import paths, intersections as ix, compound_root_envelopes as roots
from tested_python_streets.model import Section, Key, Settings
from tested_python_streets.profiles import Crown
from tested_python_streets.routes import Route, Piece
from tested_python_streets.updates import drain_steps
from tested_python_streets.corner_radii import CornerContactError, CornerRadiusPolicy
from tested_python_streets.continuations import ContinuationReachError


def arm(i, x, y):
    section = Section(i, i, ((0., 0., 0.), (x, y, 0.)))
    return ix.Approach(Route([Piece(paths.Path(section), True)]), 0, Crown(.08, 0.))


class Contacts(unittest.TestCase):
    def setUp(self):
        self.a, self.b = arm(1, 100., 0.), arm(2, 0., 100.)

    def test_retry_caches_only_ambient_context_and_recreates_error(self):
        calls, errors = [], []
        def fail(*args):
            calls.append(args)
            if nested:
                try:
                    raise ValueError('internal')
                except ValueError:
                    raise CornerContactError('no contact')
            raise CornerContactError('no contact')
            yield

        def work():
            for attempt in range(2):
                try:
                    raise LookupError(attempt)
                except LookupError as outer:
                    try:
                        yield from ix._corner_steps(self.a, self.b, 2.)
                    except CornerContactError as error:
                        errors.append(error)
                        if nested:
                            self.assertIsInstance(error.__context__, ValueError)
                        else:
                            self.assertIs(error.__context__, outer)

        for nested in (False, True):
            calls.clear()
            errors.clear()
            with patch.object(ix, '_solve_contact_steps', fail):
                drain_steps(paths.planning_frame_steps(work()))
            self.assertEqual(len(calls), 2 if nested else 1)
            self.assertIsNot(errors[0], errors[1])

    def test_rebound_and_independent(self):
        a, b = self.a, self.b

        def work():
            first = yield from ix._corner_steps(a, b, 2.)
            xy = first.center.copy()
            first.center[:] = -1.
            first.fit_policy = 'CHANGED'
            other = ix.Approach(Route(a.path.pieces), 0, a.profile)
            second = yield from ix._corner_steps(other, b, 2.)
            self.assertIs(second.first, other)
            self.assertEqual(second.fit_policy, 'ORDINARY')
            np.testing.assert_array_equal(second.center, xy)
            yield from ix._corner_steps(a, b, 3.)
            yield from ix._corner_steps(a, b, 2., -0.)
            yield from ix._corner_steps(a, b, 2., side_override=1.)
            yield from ix._corner_steps(arm(1, 100., 0.), b, 2.)
            other.width += .1
            yield from ix._corner_steps(other, b, 2.)
            self.assertEqual(len(paths._planning_frames.get().contacts.entries), 6)

        drain_steps(paths.planning_frame_steps(work()))
        self.assertIsNone(paths._planning_frames.get())

    def test_policy_still_checks_cached_contacts(self):
        def work():
            a, b = self.a, self.b
            yield from ix._corner_steps(a, b, 2.)
            with self.assertRaisesRegex(CornerContactError, 'insufficient approach'):
                yield from CornerRadiusPolicy.solve_steps(a, b, 2., 'STRICT', accept=lambda c: False)
            accepted = yield from CornerRadiusPolicy.solve_steps(
                a, b, 2., 'STYLE', accept=lambda c: c.radius < 2.)
            self.assertEqual(accepted.radius_attempts, (2., 1.6))
            self.assertEqual(accepted.radius, 1.6)
            exact = yield from CornerRadiusPolicy.solve_steps(a, b, 2., 'STRICT')
            self.assertEqual(exact.radius_attempts, (2.,))
            self.assertEqual(len(paths._planning_frames.get().contacts.entries), 2)
        drain_steps(paths.planning_frame_steps(work()))

    def test_failure_isolation_and_bypass(self):
        calls = []
        def fail(*args):
            calls.append(args)
            raise CornerContactError('no contact')
            yield

        def work():
            for _ in range(2):
                with self.assertRaisesRegex(CornerContactError, 'no contact'):
                    yield from ix._corner_steps(self.a, self.b, 2.)

        with patch.object(ix, '_solve_contact_steps', fail):
            one, two = (paths.planning_frame_steps(work()) for _ in range(2))
            next(one)
            self.assertIsNone(paths._planning_frames.get())
            drain_steps(two)
            one.close()
            self.assertEqual(len(calls), 2)
            drain_steps(work())
            self.assertEqual(len(calls), 4)
            class Custom(ix.Approach):
                pass
            self.b = Custom(self.b.path, 0, self.b.profile)
            drain_steps(paths.planning_frame_steps(work()))
            self.assertEqual(len(calls), 6)

    def test_eviction_and_disabled_storage(self):
        def work():
            cache = paths._planning_frames.get().contacts
            cache.max_entries = 1
            for r in (1., 2., 1.):
                yield from ix._corner_steps(self.a, self.b, r)
            self.assertEqual(len(cache.entries), 1)
            self.assertGreater(cache.size, 0)
            cache.max_bytes = 1
            yield from ix._corner_steps(self.a, self.b, 3.)
            self.assertEqual(len(cache.entries), 1)
        drain_steps(paths.planning_frame_steps(work()))

    def test_radius_rechecked_before_skipping_rejection(self):
        # A straight root leaves the geometry unchanged when the style
        # minimum radius changes. Record calls without building a fake mesh.
        a, b = self.a, arm(2, -100., 0.)
        corner = ix._corner(a, b, 1.)
        memo = roots._ProjectionMemo()
        def dummy(*args):
            yield
        def search(radius, cache):
            with self.assertRaises(ContinuationReachError):
                roots._search(Key('curb', 1), corner, Settings(), (5., 5.),
                    root_points=(np.array((0., 3.)),), minimum_radius=radius,
                    root_audit=lambda *args: False, projection_memo=cache)
        with patch.object(roots, '_patch_steps', side_effect=dummy) as build, \
                patch.object(roots, 'CurbEnvelope', wraps=roots.CurbEnvelope) as certify:
            search(1., memo)
            checks, patches = certify.call_count, build.call_count
            self.assertGreater(patches, 0)
            self.assertTrue(memo.projections)
            search(.75, memo)
            self.assertEqual(certify.call_count, 2*checks)
            self.assertEqual(build.call_count, patches)
            search(.75, roots._ProjectionMemo())
            self.assertEqual(build.call_count, 2*patches)
