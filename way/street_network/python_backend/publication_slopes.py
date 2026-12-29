"""Keep physical slope bounds after Blender's float32 vertex storage.

Only an actual rounded-buffer violation triggers a correction. XY, topology,
boundary profiles and curb heights remain fixed; the numerical query uses the
same corrected physical heights as the mesh later sent for publication.
"""
import numpy as np
from .drainage import BoundaryDrainage
from .mesh import Mesh
from .slope_projection import SlopeProjection, ProjectionIterationBudgetError, corner_matrices
from .surface_query import QuadHeightField
from .updates import drain_steps, numerical_time_slices


class PublicationSlopeGuard:
    tolerance = 1e-7
    maximum_rounds = 8

    @staticmethod
    def fixed_gradient_floor(mesh, fixed, datum):
        """Maximum unavoidable corner gradient for this fixed-height mask."""
        return float(PublicationSlopeGuard.fixed_gradient_floors(mesh,fixed,datum).max())

    @staticmethod
    def fixed_gradient_floors(mesh, fixed, datum):
        """Per-corner minimum slopes allowed by immutable boundary heights.

        Free vertex heights can change a corner gradient only in the range of
        its two-by-four free-height matrix. The component in the orthogonal
        complement is fixed. A global roundoff allowance must not request a
        target below that component; doing so can reject a representable mesh
        before its actual stored slopes are tested.
        """
        coefficient = corner_matrices(mesh)
        free = ~np.asarray(fixed)[mesh.quads]
        movable = coefficient * free[:, None, None, :]
        gram = np.einsum('fcij,fckj->fcik', movable, movable)
        values, vectors = np.linalg.eigh(gram)
        gradient = np.einsum('fcij,fj->fci', coefficient,
                            mesh.xyz[mesh.quads, 2] - datum)
        component = np.einsum('fcji,fcj->fci', vectors, gradient)
        # Use the same rank convention as the authoritative projection. The
        # zero-rank case has two immutable gradient components.
        largest = np.maximum(values[..., 1], 0.)
        zero = largest <= 1e-20
        null = np.stack((zero | (values[..., 0] <= largest * 1e-12), zero), axis=-1)
        return np.linalg.norm(np.where(null, component, 0.), axis=-1)

    @staticmethod
    def physical_buffer(mesh, datum, exaggeration):
        xyz = mesh.xyz.copy()
        xyz[:, 2] = datum + exaggeration * (xyz[:, 2] - datum)
        xyz = xyz.astype(np.float32).astype(np.float64)
        xyz[:, 2] = datum + (xyz[:, 2] - datum) / exaggeration
        return Mesh(xyz, mesh.quads, mesh.material, dict(mesh.seams))

    def correct(self, mesh, field, fixed, *, exaggeration, limit, max_cells, check_joins,
                allow_projection=True,height_slabs=None):
        return drain_steps(self.correct_steps(mesh, field, fixed, exaggeration=exaggeration,
            limit=limit, max_cells=max_cells, check_joins=check_joins,
            allow_projection=allow_projection, height_slabs=height_slabs))

    def _local_rounding(self, mesh, rounded, field, fixed, exaggeration, limit, max_cells,
                        check_joins, height_slabs):
        """One stored-coordinate projection per independent offending corner."""
        threshold = limit+self.tolerance
        if len(mesh.quads) > max_cells or not mesh.quad_slopes().max() <= threshold:
            return None
        slopes = rounded.quad_slopes()
        bad = np.flatnonzero(slopes > threshold)
        if not 1 <= len(bad) <= 16:
            return None
        faces = mesh.quads[bad]
        matrices = corner_matrices(Mesh(rounded.xyz, faces))
        heights = rounded.xyz[faces, 2]-field.datum
        norms = np.linalg.norm(np.einsum('fcij,fj->fci', matrices, heights), axis=-1)
        rows, corners = np.where(norms > threshold)
        if not 1 <= len(rows) <= 16:
            return None
        matrix = matrices[rows, corners]
        nodes = faces[rows]
        movable = matrix*(~fixed[nodes])[:, None, :]
        active = np.any(movable != 0., axis=1)
        ids = nodes[active]
        if not len(ids) or len(np.unique(ids)) != len(ids):
            return None
        values, vectors = np.linalg.eigh(movable @ movable.transpose(0, 2, 1))
        projected = SlopeProjection.project(heights[rows], matrix, movable, values, vectors, .999*limit)
        delta = (projected-heights[rows])[active]
        if not np.isfinite(delta).all() or np.max(abs(delta)) > 1e-5:
            return None
        xyz = mesh.xyz.copy()
        xyz[ids, 2] += delta
        candidate = mesh.with_positions(xyz)
        if (not np.array_equal(candidate.xyz[fixed], mesh.xyz[fixed])
                or not np.array_equal(candidate.xyz[:, :2], mesh.xyz[:, :2])
                or not np.array_equal(candidate.quads, mesh.quads)
                or (height_slabs is not None and
                    not height_slabs.violation(xyz[:, 2]) <= SlopeProjection().slope_tolerance)):
            return None
        stored = self.physical_buffer(candidate, field.datum, exaggeration)
        flood = BoundaryDrainage(max_cells=max_cells)
        for surface in (candidate, stored):
            z = surface.xyz[:, 2]
            if (not np.isfinite(z).all() or z.min() < field.datum-1e-8 or z.max() > field.ceiling+1e-8
                    or not surface.quad_slopes().max() <= threshold
                    or not flood.fill(surface, fixed)[1]['maximum_fill'] <= 1e-6):
                return None
        check_joins(candidate)
        details = dict(initial_published_maximum=float(slopes.max()),
                       published_maximum=float(stored.quad_slopes().max()),
                       maximum_height_change=float(np.max(abs(delta))), local_corners=len(rows),
                       exact_boundary=True, exact_xy=True, exact_quads=True, rounds=[])
        query = QuadHeightField(candidate, datum=field.datum, ceiling=field.ceiling,
            metadata=dict(field.metadata, publication_roundoff=details), max_cells=max_cells)
        return candidate, query, details

    def _joint_rounding_steps(self, mesh, rounded, field, fixed, exaggeration, limit,
                              max_cells, check_joins, slabs, initial):
        """Repair coupled rounding errors without moving the rim or exact body rows."""
        from .sparse_projection import project_roundoff
        threshold = limit + self.tolerance
        faces = mesh.quads
        estimate = len(faces) * 2048 + len(mesh.xyz) * 512
        if slabs is not None:
            estimate += slabs.estimated_bytes
        if (len(faces) > max_cells or estimate > SlopeProjection().memory_bytes
                or not 0. < initial - threshold <= .01 * limit or exaggeration <= 0.):
            return None
        datum, ceiling = field.datum, field.ceiling
        base = mesh.xyz[:, 2]
        z = base.copy()
        locked = fixed.copy()
        state = None
        if slabs is not None:
            if slabs.vertices.max() >= len(base) or slabs.violation(base) > 1e-9:
                return None
            zero = slabs.limits == 0.
            if (not fixed[slabs.vertices[zero, 1:]].all() or
                    not np.all(slabs.coefficients[zero, 0] == 1.)):
                return None
            locked[slabs.vertices[zero, 0]] = True
            state = slabs.prepare(mesh, locked, 64)
        floor = np.full_like(z, datum)
        flood = BoundaryDrainage(max_cells=max_cells)
        matrices = (corner_matrices(mesh), corner_matrices(rounded))
        pair = mesh, rounded
        for attempt in range(3):
            target = limit - max(1e-6, limit * .0001) * 2**(attempt // 2)
            if target <= 0.:
                return None
            sweeps = []
            for surface, matrix in zip(pair, matrices):
                yield
                grad = np.einsum('fcij,fj->fci', matrix, surface.xyz[faces, 2] - datum)
                norms = np.linalg.norm(grad, axis=-1)
                if attempt == 0 and surface is mesh and not norms.max() <= threshold:
                    return None
                sweeps.append(project_roundoff(norms > limit - 1e-5, matrix, faces, locked,
                                                z, target, limit + 1e-8))
            physical, stored = sweeps
            for _ in range(4 << attempt):
                yield
                # Apply just the correction measured on the actual stored grid.
                # Keep the physical heights between sweeps at full precision.
                display = (datum + exaggeration * (z - datum)).astype(np.float32).astype(float)
                stored(datum + (display - datum) / exaggeration)
                physical(z)
                if state is not None:
                    state.corrections.fill(0.)
                    state.sweep(z)
                np.clip(z, floor, ceiling, out=z)
                z[locked] = base[locked]
            change = float(np.max(abs(z - base)))
            if not change <= 1e-5:
                return None
            xyz = mesh.xyz.copy()
            xyz[:, 2] = z
            candidate = mesh.with_positions(xyz)
            pair = candidate, self.physical_buffer(candidate, datum, exaggeration)
            for surface in pair:
                yield
                heights = surface.xyz[:, 2]
                maximum = float(surface.quad_slopes().max())
                if (not maximum <= threshold or heights.min() < datum-1e-8 or heights.max() > ceiling+1e-8
                        or (slabs is not None and slabs.violation(heights) >
                            (1e-9 if surface is candidate else 1e-8))):
                    break
                fill, drainage = flood.fill(surface, fixed)
                if drainage['maximum_fill'] > 1e-6:
                    raised = fill > heights + 1e-10
                    if np.any(raised & locked):
                        return None
                    floor[raised] = np.maximum(floor[raised], fill[raised])
                    np.maximum(z, floor, out=z)
                    break
            else:
                yield
                check_joins(candidate)
                yield
                details = dict(initial_published_maximum=initial, published_maximum=maximum,
                               maximum_height_change=change, joint_rounds=attempt+1,
                               exact_boundary=True, exact_xy=True, exact_quads=True, rounds=[])
                query = QuadHeightField(candidate, datum=datum, ceiling=ceiling,
                    metadata=dict(field.metadata, publication_roundoff=details), max_cells=max_cells)
                return candidate, query, details
        return None

    def correct_steps(self, mesh, field, fixed, *, exaggeration, limit, max_cells, check_joins,
                      allow_projection=True,height_slabs=None, local_rounding=False, joint_rounding=False,
                      checkpoint_joins=None):
        slab_tolerance=None
        if height_slabs is not None:
            from .height_slabs import HeightSlabs
            if not isinstance(height_slabs,HeightSlabs):
                raise ValueError('Publication directional constraints require HeightSlabs')
            slab_tolerance=SlopeProjection().slope_tolerance
        if exaggeration == 0.:
            return mesh, field, None
        rounded = self.physical_buffer(mesh, field.datum, exaggeration)
        initial = float(rounded.quad_slopes().max())
        if (initial <= limit + self.tolerance
                and (height_slabs is None or height_slabs.violation(mesh.xyz[:,2])<=slab_tolerance)):
            if height_slabs is not None:check_joins(mesh)
            return mesh, field, None
        if not allow_projection:
            raise ValueError('Publication slope correction is required but height projection is disabled')
        if local_rounding and initial > limit+self.tolerance:
            yield
            try:
                repaired = self._local_rounding(mesh, rounded, field, fixed, exaggeration,
                                                limit, max_cells, check_joins, height_slabs)
            except (ValueError, np.linalg.LinAlgError):
                repaired = None
            if repaired is not None:
                return repaired
        if joint_rounding and local_rounding and initial > limit+self.tolerance:
            from .sparse_projection import _Decline
            try:
                repaired = yield from self._joint_rounding_steps(mesh, rounded, field, fixed,
                    exaggeration, limit, max_cells, check_joins, height_slabs, initial)
            except (ValueError, np.linalg.LinAlgError, _Decline):
                repaired = None
            if repaired is not None:
                return repaired
        original = mesh
        fixed_floor = self.fixed_gradient_floor(mesh, fixed, field.datum)
        stored_fixed_floor = self.fixed_gradient_floor(rounded, fixed, field.datum)
        if max(fixed_floor, stored_fixed_floor) > limit + self.tolerance:
            raise ValueError('Fixed boundary gradients cannot meet the published physical slope limit')
        floors = np.full(len(mesh.xyz), field.datum)
        rounds = []
        continued_after_spill = False
        fallback_targets = 0
        previous_target = None

        def check_iterate(candidate):
            # Only inspect copies. A spill, a join failure or a rounded slope
            # violation must leave the original projection free to continue.
            if (not np.array_equal(candidate.xyz[fixed], original.xyz[fixed])
                    or not np.array_equal(candidate.xyz[:, :2], original.xyz[:, :2])
                    or not np.array_equal(candidate.quads, original.quads)):
                return False
            try:
                for stored in (False, True):
                    yield
                    test = self.physical_buffer(candidate, field.datum, exaggeration) if stored else candidate
                    z = test.xyz[:, 2]
                    eps = 1e-8 if stored else 1e-10
                    if (not np.all((z >= floors - eps) & (z <= field.ceiling + eps))
                            or not test.quad_slopes().max() <= limit + self.tolerance
                            or height_slabs.violation(z) > (1e-8 if stored else slab_tolerance)):
                        return False
                    yield
                    if BoundaryDrainage(max_cells=max_cells).fill(test, fixed)[1]['maximum_fill'] > 1e-6:
                        return False
                yield
                checkpoint_joins(candidate)
            except ValueError:
                return False
            return True

        for iteration in range(self.maximum_rounds):
            def gradients(candidate):
                z = candidate.xyz[candidate.quads, 2] - field.datum
                return np.einsum('fcij,fj->fci', corner_matrices(candidate), z)
            error = float(np.linalg.norm(gradients(rounded) - gradients(mesh), axis=-1).max())
            margin = max(1e-6, 4. * error)
            target = limit - margin
            # Retain the established target whenever it is feasible. Otherwise
            # reserve one quarter of the fixed-gradient headroom. This is
            # a search target, never an acceptance tolerance: the actual stored
            # buffer must still pass the unchanged limit below.
            if (target <= fixed_floor + 1e-9
                    or (fallback_targets and target >= previous_target)):
                # Keep the established first target exactly. Repeating that
                # infeasible stored target cannot improve rounding: spend
                # successively less of the same immutable-gradient headroom.
                fraction = .75 if fallback_targets == 0 else .5 ** fallback_targets
                target = fixed_floor + fraction * (limit - fixed_floor)
                fallback_targets += 1
                if fallback_targets > 1 and target >= previous_target:
                    target = fixed_floor + .5 * (previous_target - fixed_floor)
            if target <= 0. or target <= fixed_floor:
                raise ValueError('Published coordinate precision cannot represent the physical slope limit')
            previous_target = target
            exhausted = None
            try:
                directional={} if height_slabs is None else dict(height_slabs=height_slabs)
                if checkpoint_joins is not None and height_slabs is not None and iteration == 0:
                    directional['publication_check'] = check_iterate
                mesh, projection = yield from numerical_time_slices(SlopeProjection(max_cells=max_cells).solve_steps(mesh, fixed,
                    datum=field.datum, ceiling=field.ceiling, maximum_slope=target,
                    minimum_heights=floors,**directional))
            except ProjectionIterationBudgetError as failure:
                # The conservative inner target is not an acceptance limit.
                # A last iterate can already satisfy the actual stored mesh
                # contract before nearest-displacement convergence. Preserve
                # the default solver's rejection unless every physical box,
                # publication, drainage and join condition can be certified.
                candidate=failure.candidate
                if (not np.array_equal(candidate.xyz[fixed],original.xyz[fixed])
                        or not np.array_equal(candidate.xyz[:,:2],original.xyz[:,:2])
                        or not np.array_equal(candidate.quads,original.quads)
                        or np.any(candidate.xyz[:,2]<floors-1e-10)
                        or np.any(candidate.xyz[:,2]>field.ceiling+1e-10)
                        or float(candidate.quad_slopes().max())>limit+self.tolerance
                        or float(self.physical_buffer(candidate,field.datum,exaggeration).quad_slopes().max())
                           >limit+self.tolerance
                        or (height_slabs is not None
                            and height_slabs.violation(candidate.xyz[:,2])>slab_tolerance)):
                    raise
                exhausted = failure
                mesh=candidate
                projection=dict(failure.report,convergence='independently_qualified_published_candidate',
                    conservative_target_converged=False)
            filled, drainage = BoundaryDrainage(max_cells=max_cells).fill(mesh, fixed)
            rounded = self.physical_buffer(mesh, field.datum, exaggeration)
            maximum = float(rounded.quad_slopes().max())
            rounds.append(dict(roundoff_gradient_error=error, target=target,
                               fixed_gradient_floor=fixed_floor,
                               stored_fixed_gradient_floor=stored_fixed_floor,
                               published_maximum=maximum, projection=projection, drainage=drainage))
            if ((exhausted is not None or iteration+1==self.maximum_rounds) and maximum<=limit+self.tolerance
                    and drainage['maximum_fill']>1e-6):
                # Reprojection can recreate a small depression even when the
                # actual spill surface itself satisfies every slope bound.
                # Test that surface before exhausting the existing budget.
                xyz=mesh.xyz.copy()
                xyz[:,2]=filled
                candidate=mesh.with_positions(xyz)
                stored=self.physical_buffer(candidate,field.datum,exaggeration)
                stored_max=float(stored.quad_slopes().max())
                if (np.array_equal(candidate.xyz[fixed],original.xyz[fixed])
                        and np.all((filled>=floors-1e-10)&(filled<=field.ceiling+1e-10))
                        and float(candidate.quad_slopes().max())<=limit+self.tolerance
                        and stored_max<=limit+self.tolerance
                        and (height_slabs is None or height_slabs.violation(filled)<=slab_tolerance)):
                    drainage_guard=BoundaryDrainage(max_cells=max_cells)
                    _,physical_drainage=drainage_guard.fill(candidate,fixed)
                    _,stored_drainage=drainage_guard.fill(stored,fixed)
                    if max(physical_drainage['maximum_fill'],stored_drainage['maximum_fill'])<=1e-6:
                        mesh,maximum,drainage=candidate,stored_max,physical_drainage
                        rounds[-1].update(accepted_spill_surface=True,
                            spill_surface_published_maximum=maximum,spill_surface_stored_drainage=stored_drainage)
                if exhausted is not None and not rounds[-1].get('accepted_spill_surface'):
                    # The iterate meets both slope bounds. Feed its spill
                    # floors into the next ordinary round if the height
                    # envelope and any authored slabs permit the fill.
                    if (iteration+1 == self.maximum_rounds or np.any(filled > field.ceiling + 1e-10)
                            or (height_slabs is not None and height_slabs.violation(filled)>slab_tolerance)):
                        raise exhausted
                    continued_after_spill = True
                    rounds[-1]['continued_with_spill_floors'] = True
                    projection['convergence'] = 'feasible_slopes_pending_drainage'
            if (maximum <= limit + self.tolerance and drainage['maximum_fill'] <= 1e-6
                    and (height_slabs is None or height_slabs.violation(mesh.xyz[:,2])<=slab_tolerance)):
                if continued_after_spill:
                    stored = self.physical_buffer(mesh, field.datum, exaggeration)
                    _, stored_drainage = BoundaryDrainage(max_cells=max_cells).fill(stored, fixed)
                    if stored_drainage['maximum_fill'] > 1e-6:
                        raise ValueError('Projected spill floors leave a depression after vertex storage')
                    rounds[-1]['stored_drainage'] = stored_drainage
                check_joins(mesh)
                if (not np.array_equal(mesh.xyz[fixed], original.xyz[fixed])
                        or not np.array_equal(mesh.xyz[:, :2], original.xyz[:, :2])
                        or not np.array_equal(mesh.quads, original.quads)):
                    raise ValueError('Publication slope correction changed its fixed geometry')
                details = dict(initial_published_maximum=initial, published_maximum=maximum,
                    maximum_height_change=float(abs(mesh.xyz[:, 2] - original.xyz[:, 2]).max()),
                    exact_boundary=True, exact_xy=True, exact_quads=True, rounds=rounds)
                if height_slabs is not None:
                    details['directional_height_slabs']=dict(rows=len(height_slabs.vertices),
                        maximum_violation=height_slabs.violation(mesh.xyz[:,2]))
                query = QuadHeightField(mesh, datum=field.datum, ceiling=field.ceiling,
                    metadata=dict(field.metadata, publication_roundoff=details), max_cells=max_cells)
                return mesh, query, details
            raised = filled > mesh.xyz[:, 2] + 1e-10
            floors[raised] = np.maximum(floors[raised], filled[raised])
        raise ValueError('Publication slope correction exceeded its iteration budget')
