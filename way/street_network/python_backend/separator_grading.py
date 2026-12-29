"""Grade a compact run of short physical bank edges into a coarser grass disk."""
import numpy as np

from .fixed_rim_bands import BandedSeparatorChart, _qualified
from .hole_banded_chart import audit
from .mesh import Mesh, publication_coordinates
from .model import Key
from .quad_charts import ChartResult, LayeredQuadChart
from .updates import drain_steps
from .validation import validate_overlaps, validate_overlaps_steps


class RefinedSeparatorLayers(LayeredQuadChart):
    """Fit a denser interior layer grid and refine its elongated interior cells."""

    def build(self, boundary):
        return drain_steps(self.build_steps(boundary))

    def build_steps(self, boundary):
        from .interior_quad_refinement import InteriorQuadRefinement
        from .quality_correction import QuadShapeCorrection

        seed = yield from super().build_steps(boundary, require_quality=False)
        mesh = seed.mesh
        mesh.material = 'grass'
        mesh.seams = {0: np.arange(len(boundary))}
        correction = QuadShapeCorrection(max_iterations=1000, max_cells=self.max_cells,
                                         minimum_sine=1e-6, target_sine=1e-5)
        mesh, _ = yield from correction.improve_steps(mesh)
        if not _qualified(mesh):
            refinement = InteriorQuadRefinement(self.patterns, max_cells=self.max_cells)
            mesh, _, _ = yield from refinement.improve_steps(mesh)
        rim = mesh.seams[0]
        if not np.array_equal(mesh.xyz[rim, :2], boundary):
            raise ValueError('Interior separator refinement displaced its source rim')
        order = np.r_[rim, np.setdiff1d(np.arange(len(mesh.xyz)), rim)]
        mesh = Mesh(mesh.xyz[order], np.argsort(order)[mesh.quads], 'grass',
                    seams={0: np.arange(len(boundary))})
        certificate = audit(mesh, boundary)
        for candidate in (mesh, mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True))):
            yield from validate_overlaps_steps({Key('grass', 0): candidate})
        return ChartResult(mesh, dict(construction='refined interior separator layers',
            rim_certificate=certificate, interior_spacing=self.spacing))


class LocalSeparatorBands(BandedSeparatorChart):
    """Nested quad bands share both endpoints of the dense boundary run."""

    def build(self, boundary):
        xy = np.asarray(boundary, dtype=float)
        count = len(xy)
        if xy.shape != (count, 2) or not 8 <= count <= 8192 or count % 2 or not np.isfinite(xy).all():
            raise ValueError('Local separator bands need a finite even rim')
        lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
        short = lengths < np.median(lengths) / 32
        starts = np.flatnonzero(short & ~np.roll(short, 1))
        size = int(np.sum(short))
        if len(starts) != 1 or not 1 <= size <= min(32, count - 4):
            raise ValueError('Local separator bands need one compact run of short edges')
        run = (int(starts[0]) + np.arange(size + 1)) % count
        for sources, patch, interface in self._patch_choices(xy, lengths, run):
            try:
                return self._fill(xy, sources[0], sources[-1], run, patch, interface)
            except ValueError:
                continue
        raise ValueError('No local separator bands met the fixed-rim quality and coverage checks')

    def _patch_choices(self, xy, lengths, run):
        count, size = len(xy), len(run) - 1
        left, right = int(run[0]), int(run[-1])
        before, after = (left - 1) % count, (right + 1) % count
        sources = np.r_[before, run, after]
        local = xy[sources]
        chord = xy[right] - xy[left]
        half = .5 * np.linalg.norm(chord)
        if half <= 1e-8 or min(lengths[before], lengths[right]) < 8 * max(lengths[run[:-1]]):
            raise ValueError('Separator bank has no isolated spacing transition')
        tangent = chord / (2 * half)
        inward = np.array((-tangent[1], tangent[0]))
        center = (xy[right] + xy[left]) / 2
        if np.any(np.diff(local @ tangent) <= 0.) or np.max(abs((xy[run]-center) @ inward)) > .1 * half:
            raise ValueError('The fine bank run is not locally straight')
        endpoints = xy[[before, after]] - center
        radii = np.linalg.norm(endpoints, axis=1)
        angles = np.arctan2(endpoints @ inward, endpoints @ tangent)
        angles[0] %= 2 * np.pi
        # Try a small family of radial growth rates. All physical bank vertices,
        # including the two long adjacent edges, stay fixed in every candidate.
        levels = int(np.clip(round(np.log2(max(radii) / half)), 3, 8))
        shapes = (((1.75,1.6),(2.,1.6),(2.,1.2),(3.,1.4)) if size == 1 else
                  ((1.4,.45),(1.3,.5),(1.2,.55),(1.15,.65),(1.,.85)))
        for layers in dict.fromkeys((levels, min(8, levels+1), max(3, levels-1))):
            for inner_radius, aspect in shapes:
                patch, interface = self._patch(local, center, tangent, inward, radii, angles,
                                               half * inner_radius, layers, aspect)
                if _qualified(patch):
                    yield sources, patch, interface

    @staticmethod
    def _patch(local, center, tangent, inward, radii, angles, inner_radius, layers, aspect):
        points = list(local)
        old = list(range(1, len(local)-1))
        faces = []
        for j, f in enumerate(np.linspace(0., 1., layers)):
            axes = radii**f * inner_radius**(1.-f)
            margin = (1. if len(local) == 4 else 1.05) * (1.-f)
            theta = np.linspace(angles[0]-margin, angles[1]+margin, len(old))
            if len(local) == 4:
                # Concentrate angular samples near the fixed endpoints. The
                # previous ring must stay inside the new endpoint cells.
                u = np.linspace(0.,1.,len(old))
                u = .5*np.where(u <= .5,(2*u)**1.2,2-(2*(1-u))**1.2)
                theta = (angles[0]-margin)*(1.-u)+(angles[1]+margin)*u
            scale = np.linspace(*axes, len(old))[:, None]
            arc = center + scale*(np.cos(theta)[:, None]*tangent +
                                  np.sin(theta)[:, None]*inward*aspect**(1.-f))
            ids = []
            for i, p in enumerate(arc):
                if j == layers-1 and i in (0, len(arc)-1):
                    ids.append(0 if i == 0 else len(local)-1)
                else:
                    ids.append(len(points))
                    points.append(p)
            row = [old[0], *ids, old[-1]]
            # An extra interval at each end lets each band meet the fixed
            # endpoint with a full quad while its radial edges grow longer.
            faces.append((old[0], old[1], row[2], row[1]))
            faces.extend((old[i], old[i+1], row[i+2], row[i+1]) for i in range(1, len(old)-2))
            # A single short source edge needs one seed quad. The two
            # endpoint cells coincide on this first row; later rows have
            # at least three edges and distinct endpoint cells.
            if len(old) > 2:
                faces.append((old[-2], old[-1], row[-2], row[-3]))
            old = row
        xyz = np.column_stack((points, np.zeros(len(points))))
        return Mesh(xyz, np.asarray(faces)), np.asarray(old[1:-1])

    def _fill(self, xy, before, after, run, patch, interface):
        count = len(xy)
        sources = np.r_[before, run, after]
        added = patch.xyz[len(sources):, :2]
        remap = np.r_[sources, count + np.arange(len(added))]
        other = (after + 1 + np.arange((before-after-1) % count)) % count
        outer = np.r_[remap[interface], other]
        outer = np.roll(outer, -np.argmin(outer))
        points = np.vstack((xy, added))
        return _complete_disk(self, xy, points, remap[patch.quads], outer,
            construction='graded bands around a short boundary run', short_intervals=len(run)-1)


def _complete_disk(chart, xy, points, faces, outer, **metadata):
    """Weld the core by index and certify the entire disk against its original rim."""
    budget = chart.max_cells-len(faces)
    try:
        core = BandedSeparatorChart(chart.patterns, spacing=chart.spacing,
            interior_spacing=chart.interior_spacing, max_cells=budget,
            bands=chart.bands).build(points[outer]).mesh
    except ValueError:
        if metadata.get('short_intervals') != 1:
            raise
        from .separator_surfaces import PartitionedSeparatorChart
        core = PartitionedSeparatorChart(chart.patterns,spacing=chart.spacing,
            interior_spacing=chart.interior_spacing,max_cells=budget).build(points[outer]).mesh
    core_indices = np.r_[outer, len(points) + np.arange(len(core.xyz)-len(outer))]
    points = np.vstack((points, core.xyz[len(outer):, :2]))
    mesh = Mesh(np.column_stack((points, np.zeros(len(points)))),
        np.vstack((faces, core_indices[core.quads])), 'grass')
    mesh.seams = {0: np.arange(len(xy))}
    certificate = audit(mesh, xy)
    for candidate in (mesh, mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True))):
        validate_overlaps({Key('grass', 0): candidate})
    return ChartResult(mesh, dict(exact_whole_boundary_edges=True, rim_certificate=certificate,
        local_quads=len(faces), **metadata))


class MultipleLocalSeparatorBands(LocalSeparatorBands):
    """Grade separated short curb runs together, freeing their interior interfaces."""

    def build(self, boundary):
        return drain_steps(self.build_steps(boundary))

    def build_steps(self, boundary):
        xy = np.asarray(boundary, dtype=float)
        count = len(xy)
        if xy.shape != (count, 2) or not 8 <= count <= 8192 or count % 2 or not np.isfinite(xy).all():
            raise ValueError('Multiple local separator bands need a finite even rim')
        lengths = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
        if np.any(lengths <= 0.):
            raise ValueError('The physical separator rim contains a zero-length edge')
        short = lengths < np.median(lengths) / 32
        starts = np.flatnonzero(short & ~np.roll(short, 1))
        if len(starts) < 2:
            raise ValueError('The separator needs at least two separate runs of short curb edges')

        covered = set()
        choices = []
        seed_cells = 0
        for first in starts:
            end = int(first)
            while short[end]:
                end = (end + 1) % count
            size = (end - first) % count
            if size > 32:
                raise ValueError('A separator run exceeds the local band construction limit')
            run = (first + np.arange(size + 1)) % count
            # A patch may share a fixed endpoint with its neighbor, never a curb edge.
            edges = (first - 1 + np.arange(size + 2)) % count
            if covered.intersection(edges):
                raise ValueError('Two local separator bands would occupy the same curb edge')
            covered.update(edges)
            yield None
            options = list(self._patch_choices(xy, lengths, run))
            if not options:
                raise ValueError('A short separator run has no admissible local quad patch')
            seed_cells += min(len(patch.quads) for _, patch, _ in options)
            if seed_cells + 1 > self.max_cells:
                raise ValueError('The local separator patches exceed the disk cell budget')
            choices.append(options)

        # Try a bounded family, independently of the number of short runs.
        selections = (tuple(0 for _ in choices), tuple(len(row)-1 for row in choices),
                      tuple((len(row)-1) * (i % 2) for i, row in enumerate(choices)),
                      tuple((len(row)-1) * ((i+1) % 2) for i, row in enumerate(choices)))
        for selection in dict.fromkeys(selections):
            patches = [row[index] for row, index in zip(choices, selection)]
            yield None
            try:
                return (yield from self._disk_steps(xy, patches, covered))
            except ValueError as error:
                last_error = error
        raise ValueError('No multiple-run separator disk passed its fixed-rim checks') from last_error

    def _disk_steps(self, xy, patches, covered):
        from .interior_quad_refinement import InteriorQuadRefinement
        from .quad_charts import LayeredQuadChart
        from .quality_correction import QuadShapeCorrection

        points = list(xy)
        faces, replacements = [], {}
        for sources, patch, interface in patches:
            private = patch.xyz[len(sources):, :2]
            remap = np.r_[sources, len(points) + np.arange(len(private))]
            points.extend(private)
            faces.extend(remap[patch.quads])
            replacements[sources[0]] = remap[interface][:-1]
        core_rim = []
        for index in range(len(xy)):
            if index in replacements:
                core_rim.extend(replacements[index])
            elif index not in covered:
                core_rim.append(index)
        core_rim = np.asarray(core_rim, dtype=np.intp)
        points = np.asarray(points)
        remaining = self.max_cells - len(faces)
        if remaining < 1 or len(core_rim) < 4 or len(core_rim) % 2:
            raise ValueError('The local separator patches leave no admissible quad core')
        builder = LayeredQuadChart(self.patterns, spacing=self.spacing, max_cells=remaining)
        core = (yield from builder.build_steps(points[core_rim], require_quality=False)).mesh
        if not np.array_equal(core.xyz[:len(core_rim), :2], points[core_rim]):
            raise ValueError('The local separator core changed a shared patch interface')
        inside = core.xyz[len(core_rim):, :2]
        indices = np.r_[core_rim, len(points) + np.arange(len(inside))]
        points = np.vstack((points, inside))
        mesh = Mesh(np.column_stack((points, np.zeros(len(points)))),
                    np.vstack((faces, indices[core.quads])), 'grass')
        mesh.seams = {0: np.arange(len(xy))}
        # Only the road-facing boundary is prescribed. The provisional core and
        # the patch rows can now move together or acquire interior quad rings.
        correction = QuadShapeCorrection(max_iterations=1000, max_cells=self.max_cells,
                                         minimum_sine=1e-6, target_sine=1e-5)
        mesh, _ = yield from correction.improve_steps(mesh)
        if not _qualified(mesh):
            refinement = InteriorQuadRefinement(self.patterns, max_cells=self.max_cells)
            mesh, _, _ = yield from refinement.improve_steps(mesh)
            seam = mesh.seams[0]
            order = np.r_[seam, np.setdiff1d(np.arange(len(mesh.xyz)), seam)]
            mesh = Mesh(mesh.xyz[order], np.argsort(order)[mesh.quads], 'grass')
            mesh.seams = {0: np.arange(len(xy))}
        if len(mesh.quads) > self.max_cells or not np.array_equal(mesh.xyz[:len(xy), :2], xy):
            raise ValueError('A multiple-run separator lost its physical rim or exceeded the cell budget')
        certificate = audit(mesh, xy)
        stored = mesh.with_positions(publication_coordinates(mesh.xyz, 1., physical=True))
        for candidate in (mesh, stored):
            yield from validate_overlaps_steps({Key('grass', 0): candidate})
        return ChartResult(mesh, dict(construction='jointly graded fixed-rim separator',
            rim_certificate=certificate, exact_whole_boundary_edges=True,
            short_runs=len(patches), local_quads=len(faces)))


class PointedSeparatorChart(BandedSeparatorChart):
    """Stagger interior rows down a narrow tip between two fixed carriageway banks."""

    def build(self, boundary):
        xy = np.asarray(boundary, dtype=float)
        count = len(xy)
        if xy.shape != (count, 2) or not 16 <= count <= 8192 or count % 2 or not np.isfinite(xy).all():
            raise ValueError('Pointed separator needs a finite even rim')
        edges = np.roll(xy, -1, axis=0) - xy
        lengths = np.linalg.norm(edges, axis=1)
        if lengths.min() <= 1e-8:
            raise ValueError('Degenerate separator edge')
        unit = edges / lengths[:, None]
        prev = np.roll(unit, 1, axis=0)
        turn = prev[:, 0]*unit[:, 1] - prev[:, 1]*unit[:, 0]
        tips = np.flatnonzero((turn > 0.) & ((prev*unit).sum(axis=1) < -np.cos(np.deg2rad(10.))))
        if len(tips) != 1:
            raise ValueError('Pointed separator needs one acute convex tip')
        tip = int(tips[0])
        for rows in (12, 8, 16, 24, 5):
            if 2*(rows+2) >= count:
                continue
            indices = np.arange(rows+3)
            left, right = (tip-indices) % count, (tip+indices) % count
            axis = unit[tip] - prev[tip]
            axis /= np.linalg.norm(axis)
            banks = (xy[left], xy[right])
            depths = [(bank - xy[tip]) @ axis for bank in banks]
            if any(np.any(np.diff(t) <= 0.) for t in depths):
                continue
            # Two short intervals at each bank end lead into the ordinary spacing.
            if any(max(np.diff(t[:3])) >= .5*(t[3]-t[2]) for t in depths):
                continue
            for bias, stagger in ((.16,.45), (.18,.55), (.19,.7)):
                try:
                    points, faces, interface = self._tip(rows, left, right, xy, banks, depths, bias, stagger)
                    patch = Mesh(np.column_stack((points, np.zeros(len(points)))), faces)
                    if not _qualified(patch):
                        continue
                    other = (right[rows]+1+np.arange(count-2*rows-1)) % count
                    outer = np.r_[interface, other]
                    outer = np.roll(outer, -np.argmin(outer))
                    return _complete_disk(self, xy, points, faces, outer,
                        construction='staggered quad rows at an acute separator tip', tip_rows=rows)
                except ValueError:
                    continue
        raise ValueError('No bounded pointed separator chart passed its original rim checks')

    @staticmethod
    def _tip(rows, left, right, xy, banks, depths, bias, stagger):
        points = list(xy)
        a, b = depths

        def point(depth, fraction):
            if depth > min(a[-1], b[-1]):
                raise ValueError('Interior row leaves the common bank span')
            sides = [np.array([np.interp(depth, t, coord) for coord in bank.T])
                     for t, bank in zip(depths, banks)]
            points.append((1.-fraction)*sides[0] + fraction*sides[1])
            return len(points)-1

        step = min(a[3]-a[2], b[3]-b[2])
        middle = point(max(a[1], b[1]) + 2*min(a[1], b[1]), .5)
        near_left = point(a[2]+bias*step, .22)
        near_right = point(b[2]+bias*step, .78)
        end = point(max(a[2], b[2])+2*bias*step, .5)
        faces = [(left[1],left[0],right[1],middle), (left[2],left[1],middle,near_left),
                 (middle,right[1],right[2],near_right), (near_left,middle,near_right,end)]
        previous = [left[2], near_left, end, near_right, right[2]]
        for j in range(3, rows+1):
            step = min(a[j]-a[j-1], b[j]-b[j-1])
            row = [left[j]]
            for fraction in (.25, .5, .75):
                depth = (1.-fraction)*a[j] + fraction*b[j]
                row.append(point(depth + 2*min(fraction,1.-fraction)*stagger*step, fraction))
            row.append(right[j])
            faces.extend((row[i],previous[i],previous[i+1],row[i+1]) for i in range(4))
            previous = row
        return np.asarray(points), np.asarray(faces), previous
