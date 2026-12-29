"""An ordinary recovery retry may resume a radial fit, never skip its guards."""
import unittest
from unittest.mock import patch
import numpy as np
import _python_street_package
from tested_python_streets.patterns import PatternLibrary
from tested_python_streets.quad_charts import LayeredQuadChart, RadialProbe, QuadChartQualityError
from tested_python_streets.updates import drain_steps


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.patterns = PatternLibrary()
        self.store = RadialProbe(self.patterns)
        self.chart = LayeredQuadChart(self.patterns)
        self.xy = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])

    def build(self, quality, xy=None, chart=None):
        return drain_steps(self.store.build_steps(chart or self.chart,
            self.xy if xy is None else xy, require_quality=quality))

    def test_isolated_buffers_and_one_use(self):
        ref = self.chart.build(self.xy)
        first = self.build(False)
        first.mesh.material = 'grass'
        first.mesh.xyz[:] = -1.
        first.mesh.seams[0][:] = -1
        first.metadata['initial'].clear()
        with patch.object(self.chart, '_layers', side_effect=AssertionError):
            retry = self.build(True)
        self.assertEqual(retry.mesh.material, 'pavement')
        self.assertEqual(retry.metadata, ref.metadata)
        for a,b in [(retry.mesh.xyz,ref.mesh.xyz),(retry.mesh.quads,ref.mesh.quads),
                    (retry.mesh.seams[0],ref.mesh.seams[0])]:
            np.testing.assert_array_equal(a,b)
        self.assertFalse(self.store.entries)

    def test_misses(self):
        self.build(False)
        moved = self.xy.copy()
        moved[0,0] = 1.e-10
        with patch.object(self.chart, '_layers', wraps=self.chart._layers) as layers:
            self.build(True, moved)
            self.build(True, np.roll(self.xy,1,axis=0))
            self.chart.max_cells -= 1
            self.build(True)
            self.assertEqual(layers.call_count,3)
        self.assertEqual(len(self.store.entries),1)

    def test_quality_failure_and_rotation_still_run(self):
        self.xy[:,0] *= 1.6
        seed = LayeredQuadChart(self.patterns, quality_iterations=0)
        ratio = seed.build(self.xy, require_quality=False).metadata['quality']['maximum_edge_ratio']
        self.chart = LayeredQuadChart(self.patterns, maximum_ratio=.8*ratio, quality_iterations=0)
        self.build(False)
        from tested_python_streets.quad_rotations import QuadEdgeRotations
        def unchanged(solver, mesh, quality):
            yield
            return mesh, {}
        with patch.object(QuadEdgeRotations,'improve_steps',autospec=True,side_effect=unchanged) as spin:
            with self.assertRaises(QuadChartQualityError):
                self.build(True)
            spin.assert_called_once()

    def test_budget_and_cancellation(self):
        self.store.byte_limit = 100
        self.build(False)
        self.assertFalse(self.store.entries)
        self.store = RadialProbe(self.patterns)
        self.build(False)
        steps = self.store.build_steps(self.chart, self.xy, require_quality=True)
        next(steps)
        steps.close()
        self.assertFalse(self.store.entries)
        self.build(True)
