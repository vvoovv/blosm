"""Exclusive active-time profiling for numerical junction replays (no Blender import).

Use with a prepared BuildContext or wrap an entire numerical prepare in measure().
Timers pause on each generator yield and are removed even on cancellation.
"""
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import wraps
from inspect import getattr_static, isgeneratorfunction
from time import perf_counter
from unittest.mock import patch

import _python_street_package
from tested_python_streets import compound_surfaces as surfaces
from tested_python_streets import source_body_heights, hole_surfaces, one_sided_charts
from tested_python_streets.ownership import JunctionOwnership, OwnershipPlan
from tested_python_streets.updates import drain_steps


class PhaseClock:
    def __init__(self):
        self.seconds = Counter()
        self.calls = Counter()
        self.stack = []

    @contextmanager
    def active(self, key):
        start = perf_counter()
        if self.stack:
            self.seconds[self.stack[-1]] += start - self.start
        self.start = start
        self.stack.append(key)
        try:
            yield
        finally:
            end = perf_counter()
            self.seconds[self.stack.pop()] += end - self.start
            self.start = end

    def instrument(self, owner, name, key):
        original = getattr_static(owner, name)
        descriptor = isinstance(original, (staticmethod, classmethod))
        target = original.__func__ if descriptor else original

        @wraps(target)
        def steps(*args, **kwargs):
            self.calls[key] += 1
            iterator = target(*args, **kwargs)
            try:
                while True:
                    with self.active(key):
                        try:
                            value = next(iterator)
                        except StopIteration as finished:
                            return finished.value
                    yield value
            finally:
                iterator.close()

        @wraps(target)
        def direct(*args, **kwargs):
            self.calls[key] += 1
            with self.active(key):
                return target(*args, **kwargs)

        wrapped = steps if isgeneratorfunction(target) else direct
        return patch.object(owner, name, type(original)(wrapped) if descriptor else wrapped)

    @contextmanager
    def measure(self):
        builder = surfaces.CompoundSurfaceBuilder
        hooks = (
            (OwnershipPlan, 'build_steps', 'planning'),
            (JunctionOwnership, 'surface_steps', 'assembly'),
            (builder, 'build_steps', 'dispatch'),
            (builder, '_build_on_chart_steps', 'surface_other'),
            (one_sided_charts.OneSidedQuadChart, 'build_steps', 'layout'),
            (surfaces.CompoundQuadChart, 'build_steps', 'layout'),
            # improve_steps returns an iterator without advancing it.
            (surfaces.FixedRimQuality, '_iterations', 'rim_relaxation'),
            (surfaces.QuadShapeCorrection, '_iterations', 'grading'),
            (builder, 'boundary_condition_steps', 'boundary'),
            (surfaces.BoundaryJetField, '_initialize_steps', 'compile'),
            (surfaces.BoundaryJetField, 'evaluate_steps', 'field'),
            (source_body_heights, 'prepare_steps', 'body'),
            (surfaces.SlopeProjection, 'solve_steps', 'projection'),
            (surfaces.BoundaryDrainage, 'fill', 'drainage'),
            (surfaces.BoundaryDrainage, 'fill_preserving', 'drainage'),
            (builder, 'correct_publication_steps', 'publication'),
            (hole_surfaces, 'build', 'islands'),
        )
        with ExitStack() as stack:
            for hook in hooks:
                stack.enter_context(self.instrument(*hook))
            yield self


def replay(context, site):
    """Time one already planned owner, without loading a saved output mesh."""
    clock = PhaseClock()
    with clock.measure():
        result = drain_steps(JunctionOwnership.surface_steps(context, site))
    if result is None:
        raise ValueError('Replay needs the physical owner of the intersection')
    return result, dict(seconds=dict(clock.seconds), calls=dict(clock.calls),
                        active_seconds=sum(clock.seconds.values()))


def fixture_cases():
    """The same prepared physical groups used by check_python_street_compound_surfaces."""
    from dataclasses import replace
    from _python_street_fixtures import compound_cross_network, short_junction_pair
    from check_python_street_footprints import ApproachInputs
    from tested_python_streets import model
    from tested_python_streets.compounds import CompoundPlanner
    from tested_python_streets.intersections import IntersectionProvider
    from tested_python_streets.patterns import PatternLibrary
    from tested_python_streets.profiles import ProfileProvider
    from tested_python_streets.providers import PathProvider
    from tested_python_streets.updates import BuildContext, UpdateCoordinator

    pair = short_junction_pair(model)
    mixed = replace(pair, uuid='unequal_crown_compound', sections=tuple(
        replace(s, rise=.04 if s.id % 2 else .08) for s in pair.sections))
    raised = replace(pair, uuid='nonzero_common_datum', sections=tuple(
        replace(s, datum=12.5) for s in pair.sections))
    for network in (pair, compound_cross_network(model), mixed, raised):
        patterns = PatternLibrary()
        providers = (PathProvider(), ProfileProvider(), ApproachInputs())
        prepared = UpdateCoordinator(providers, patterns).prepare(network)
        context = BuildContext(network, prepared.products, patterns)
        layouts = {j.key: IntersectionProvider.footprint(context, j) for j in network.intersections}
        groups = CompoundPlanner().build(layouts)
        if not groups:
            raise ValueError(f'No physical junction in {network.uuid}')
        for group in groups:
            yield context, group


def compare_chart(builder, context, surface, sweeps):
    """Report a height-only comparison. Never assign a speedup to a failed trial."""
    import numpy as np
    from tested_python_streets.virtual_roller import trial_steps
    from tested_python_streets.slope_projection import corner_matrices
    reference = surface.physical_mesh
    chart = surface.chart
    started = perf_counter()
    try:
        candidate = drain_steps(trial_steps(builder, chart, context, sweeps=sweeps))
    except ValueError as exc:
        return dict(sweeps=sweeps, seconds=perf_counter()-started, rejected=str(exc))
    elapsed = perf_counter() - started
    mesh = candidate.mesh
    if (not np.array_equal(mesh.quads, reference.quads)
            or not np.array_equal(mesh.xyz[:, :2], reference.xyz[:, :2])):
        return dict(sweeps=sweeps, seconds=elapsed, incomparable='Reference changed its planar layout')
    anchors = list(chart.boundary_refs)
    if not np.array_equal(mesh.xyz[anchors], reference.xyz[anchors]):
        raise AssertionError('Physical rim changed')
    dz = abs(mesh.xyz[:, 2]-reference.xyz[:, 2])
    matrix = corner_matrices(mesh)

    def normals(item):
        gradient = np.einsum('fcij,fj->fci', matrix, item.xyz[item.quads, 2])
        vectors = np.concatenate((-gradient, np.ones_like(gradient[..., :1])), axis=2)
        return vectors / np.linalg.norm(vectors, axis=2, keepdims=True)

    cosine = (normals(mesh)*normals(reference)).sum(axis=2)
    angles = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
    return dict(sweeps=sweeps, seconds=elapsed, corrections=candidate.corrections,
                drainage_repairs=candidate.drainage_repairs,
                max_height_mm=float(dz.max()*1000), p95_vertex_mm=float(np.quantile(dz, .95)*1000),
                max_corner_degrees=float(angles.max()), p95_corner_degrees=float(np.quantile(angles, .95)))


def network_case(network, site_id):
    """Run the dependency closure of one surface through the existing task engine."""
    from tested_python_streets.backend import PythonMeshBackend
    from tested_python_streets.model import Key
    from tested_python_streets.updates import DependencyIndex, UpdateCoordinator

    engine = PythonMeshBackend(network.settings)
    captured = []
    original = surfaces.CompoundSurfaceBuilder._build_on_chart_steps

    def capture(builder, chart, context, one_sided):
        surface = yield from original(builder, chart, context, one_sided)
        captured.append((builder, context, surface))
        return surface

    clock = PhaseClock()
    with patch.object(surfaces.CompoundSurfaceBuilder, '_build_on_chart_steps', capture), clock.measure():
        tasks = [task for provider in engine.providers for task in provider.tasks(network)]
        graph = DependencyIndex(tasks)
        key = Key('junction_surface', site_id)
        if key not in graph.tasks:
            raise ValueError(f'No {key.text()} in this network')
        pending, required = [key], set()
        while pending:
            item = pending.pop()
            if item in graph.tasks and item not in required:
                required.add(item)
                pending.extend(graph.tasks[item].dependencies)

        class Selected:
            def tasks(self, network):
                return (task for task in tasks if task.key in required)

        prepared = UpdateCoordinator((Selected(),), engine.patterns).prepare(network)
    report = dict(case=network.uuid, site=site_id, reference_seconds=clock.seconds,
                  calls=clock.calls, surface_seconds=prepared.timings['tasks'][key.text()],
                  preparation_seconds=prepared.timings['total'])
    if not captured:
        report['bypassed'] = 'No general chart for this task'
    else:
        builder, context, reference = captured[-1]
        report['quads'] = len(reference.mesh.quads)
        report['trials'] = [compare_chart(builder, context, reference, n) for n in (5, 10, 20)]
    return report


def main():
    import argparse
    import json
    from pathlib import Path
    from tested_python_streets.model import Network
    from tested_python_streets import virtual_roller  # Load before timing.

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--network', type=Path, help='One serialized Network, without prepared geometry')
    parser.add_argument('--site', type=int, help='Physical owner junction ID')
    args = parser.parse_args()
    if (args.network is None) != (args.site is None):
        parser.error('Supply both --network and --site, or neither for the four fixtures')
    if args.network:
        network = Network.from_dict(json.loads(args.network.read_bytes()))
        print(json.dumps(network_case(network, args.site)))
        return
    for context, group in fixture_cases():
        builder = surfaces.CompoundSurfaceBuilder(context.patterns)
        clock = PhaseClock()
        with clock.measure():
            reference = builder.build(group, context)
        trials = [compare_chart(builder, context, reference, n) for n in (5, 10, 20)]
        print(json.dumps(dict(case=context.network.uuid, quads=len(reference.mesh.quads),
                              reference_seconds=clock.seconds, trials=trials)), flush=True)


if __name__ == '__main__':
    main()
