"""A small failed contact chart can recover without losing the original retry."""
import unittest
from unittest.mock import patch
import _python_street_package
from tested_python_streets import local_quad_grading as grading
from tested_python_streets.finite_scope_charts import CollarTrial
from tested_python_streets.updates import drain_steps


class SparseContactTests(unittest.TestCase):
    def test_threshold_and_late_failure_replay(self):
        trial = CollarTrial()
        visits = []

        def grade(mesh, limit):
            yield 'grading'
            return mesh, limit

        def build():
            self.assertIsNone(trial.contact_grader(0))
            self.assertIs(trial.contact_grader(257), grading.grade_dense_steps)
            repair = trial.contact_grader(256)
            visits.append(repair is not None)
            if repair is None:
                return 'original'
            self.assertIsNotNone(trial.contact_grader(1))
            result = yield from repair('mesh', 300)
            self.assertEqual(result, ('mesh', 300))
            self.assertIsNone(trial.contact_grader(1))
            raise ValueError('late profile rejection')

        with patch.object(grading, 'grade_steps', grade):
            steps = trial.run_steps(build)
            self.assertEqual(next(steps), 'grading')
            self.assertIsNone(trial.contact_grader(256))
            self.assertEqual(drain_steps(steps), 'original')
        self.assertEqual(visits, [True, False])
        self.assertTrue(trial.replayed)
        self.assertEqual(trial.attempts, 0)

    def test_rejection_and_cancellation_leave_no_scope_or_replay(self):
        def reject(mesh, limit):
            yield 'pending'
            raise ValueError('no local fit')

        def build():
            yield from trial.contact_grader(138)(None, 500)

        with patch.object(grading, 'grade_steps', reject):
            for cancel in (True, False):
                trial = CollarTrial()
                steps = trial.run_steps(build)
                self.assertEqual(next(steps), 'pending')
                if cancel:
                    steps.close()
                else:
                    with self.assertRaisesRegex(ValueError, 'no local fit'):
                        next(steps)
                self.assertFalse(trial.sparse_grading_accepted)
                self.assertFalse(trial.replayed)
                self.assertIsNone(trial.contact_grader(138))
