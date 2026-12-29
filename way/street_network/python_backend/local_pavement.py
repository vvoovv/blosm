"""Bounded local shape repair for ordinary assembled junction pavements."""
import numpy as np


class _ShortRelaxation:
    def improve_steps(self, mesh):
        from .scaled_rim import _bounded_steps
        from .quad_charts import FixedRimQuality
        result = yield from _bounded_steps(FixedRimQuality(power=2), mesh, 24)
        if result is None:
            raise ValueError('Short relaxation declined the rotated mesh')
        return result


class PavementTrial:
    """One allowance per product, including discarded partition alternatives."""
    def __init__(self):
        self.attempts = self.accepted = 0
        self.disk_attempted = self.disk_used = False
        self.allow_compact = False
        self.compact_mode = None

    def eligible(self, chart, mesh):
        from .partition import CompoundQuadChart, BoundaryOwnershipCuts
        from .physical_hole_cuts import PhysicalHoleCuts
        if (self.attempts >= 4 or type(chart) is not CompoundQuadChart
                or chart.quality_iterations not in (100, 300) or chart.repair_budget is not None
                or mesh.material != 'pavement' or mesh.uv_layers
                or not 2048 <= len(mesh.quads) <= min(8192, chart.max_cells)
                or np.any(mesh.xyz[:, 2])):
            return False
        policy = type(chart.partitioner.policy)
        if chart.four_sided:
            return policy is PhysicalHoleCuts and len(mesh.seams) == 2
        return policy is BoundaryOwnershipCuts and len(mesh.seams) == 1

    def correct_steps(self, chart, mesh):
        if not self.eligible(chart, mesh):
            return None
        from .updates import numerical_time_slices
        self.attempts += 1
        try:
            result = yield from numerical_time_slices(self._repair_steps(mesh, chart.max_cells))
        except ValueError:
            return None
        self.accepted += 1
        return result

    @staticmethod
    def _repair_steps(mesh, limit):
        from .local_quad_grading import _fixed_rim
        from .quad_rotations import QuadEdgeRotations
        from .shared_quad_blocks import _patch_steps
        rotations = QuadEdgeRotations(max_passes=6, max_cells=limit)
        seed, _ = yield from rotations.improve_steps(mesh, _ShortRelaxation())
        fixed = _fixed_rim(seed, limit)
        result = yield from _patch_steps(seed, limit, fixed, local=True)
        if (not np.array_equal(fixed, _fixed_rim(result, limit))
                or not np.array_equal(mesh.xyz[fixed], result.xyz[fixed])):
            raise ValueError('Local repair changed the physical rim')
        return result

    @staticmethod
    def check_disks(result):
        from .shared_quad_blocks import _metrics
        for hole in result.holes.values():
            mesh = hole.mesh
            ratios, _ = _metrics(mesh.xyz[:, :2], mesh.quads)
            if np.percentile(ratios, 95) > 8.:
                raise ValueError('Prefer a partition with a better initial grass disk')
