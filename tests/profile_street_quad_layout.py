"""Trace complete planar attempts and collect numeric rims for local design work.

Use in a single-threaded, blocking numerical replay, outside the UI. Times
include nested calls. Sibling calls can be added, parents and children cannot.
No Python objects are serialized.
"""
from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
import json
from time import perf_counter, thread_time
from unittest.mock import patch

import numpy as np
import _python_street_package
from tested_python_streets import finite_scope_charts, four_side_charts, partition
from tested_python_streets import quad_charts, quality_correction, quad_rotations
from tested_python_streets.updates import drain_steps


class LayoutTrace:
    def __init__(self, *, sample_bytes=16*1024**2):
        self.rows = []
        self.pending = []
        self.samples = {}
        self.remaining = sample_bytes

    def _sample(self, row, boundary):
        a = np.ascontiguousarray(boundary, dtype=np.float64)
        key = sha256(a.tobytes()).hexdigest()[:24]
        row.update(rim=key, points=len(a))
        if key not in self.samples and a.nbytes <= self.remaining:
            self.samples[key] = a.copy()
            self.remaining -= a.nbytes

    def _watch(self, owner, name, kind, sample=None):
        target = getattr(owner, name)

        @wraps(target)
        def steps(*args, **kw):
            i = len(self.rows)
            row = dict(id=i, kind=kind, parent=self.pending[-1] if self.pending else None)
            if sample is not None:
                self._sample(row, args[sample])
            if kind in ('fit', 'grade', 'rotate', 'correct'):
                row['cells'] = len(args[1].quads)
            if kind == 'partition':
                row.update(policy=type(args[0].partitioner.policy).__name__,
                           quality=kw.get('require_quality', True))
            self.rows.append(row)
            self.pending.append(i)
            start = perf_counter()
            try:
                result = yield from target(*args, **kw)
                mesh = getattr(result, 'mesh', None)
                if isinstance(result, tuple) and len(result) == 2 and hasattr(result[0], 'quads'):
                    mesh, info = result
                    for k in ('qualified', 'iterations', 'stop', 'steps', 'passes'):
                        if k in info:
                            row[k] = info[k]
                if mesh is not None:
                    row['output_cells'] = len(mesh.quads)
                return result
            except ValueError as exc:
                row['rejected'] = str(exc)[:180]
                raise
            finally:
                row['seconds'] = perf_counter() - start
                self.pending.pop()
        return patch.object(owner, name, steps)

    @contextmanager
    def track(self):
        hooks = (
            (partition.CompoundQuadChart, '_build_steps', 'partition'),
            (partition.CompoundQuadChart, '_correct_steps', 'correct'),
            (quad_charts.LayeredQuadChart, '_layers', 'radial', 1),
            (four_side_charts.FourSidedQuadChart, 'build_steps', 'four', 1),
            (finite_scope_charts, 'fixed_rim_chart_steps', 'fixed', 0),
            (finite_scope_charts, '_graded_face_steps', 'collar', 0),
            (quad_rotations.QuadEdgeRotations, 'improve_steps', 'rotate'),
            (quality_correction.QuadShapeCorrection, '_iterations', 'grade'),
            (quad_charts.FixedRimQuality, '_iterations', 'fit'),
        )
        with ExitStack() as stack:
            for hook in hooks:
                stack.enter_context(self._watch(*hook))
            yield self

    def write(self, folder, name):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / (name + '.npz'), **self.samples)
        (folder / (name + '.json')).write_text(
            json.dumps(self.rows, default=lambda v: v.item()), encoding='utf8')


def trace_surface(context, site, folder, name):
    from tested_python_streets.ownership import JunctionOwnership
    trace = LayoutTrace()
    try:
        with trace.track():
            return drain_steps(JunctionOwnership.surface_steps(context, site))
    finally:
        trace.write(folder, name)


@contextmanager
def _direct_grids():
    """Only for the experimental inset pass in a single numerical process."""
    from tested_python_streets.direct_quad_layout import direct_leaf_steps

    def direct(builder, boundary):
        return (yield from direct_leaf_steps(boundary, builder.patterns, max_cells=builder.max_cells))

    def decline(*args, **kwargs):
        raise ValueError('Direct grid missed, use the radial leaf')

    with patch.object(four_side_charts.FourSidedQuadChart, 'build_steps', direct), \
            patch.object(finite_scope_charts, 'fixed_rim_chart_steps', decline):
        yield


def _layout_control(stack, ownership, variant):
    """Leave production dispatch untouched unless explicitly measuring a control."""
    if variant == 'reference':
        stack.enter_context(patch.object(ownership, 'early_policy', lambda *_: None))
        stack.enter_context(patch.object(ownership, 'early_candidates', lambda *a, **kw: ()))
    elif variant in ('sparse', 'direct'):
        candidates = ownership.early_candidates

        def sparse(group, spacing, policy, *, compact):
            return candidates(group, spacing, policy, compact=False)

        stack.enter_context(patch.object(ownership, 'early_candidates', sparse))


def compare_surface(context, site, *, variant):
    """Time one fresh planned owner, including rejection and normal fallback.

    The compact variant uses the production retry path.
    UV assignment and Blender publication are downstream tasks.
    """
    from tested_python_streets import ownership
    if variant not in ('reference', 'sparse', 'direct', 'compact'):
        raise ValueError('Unknown layout experiment')
    select = ownership.early_policy

    def experimental(group, spacing):
        policy = select(group, spacing)
        if policy is None:
            return None

        def inset(*args, **kwargs):
            with _direct_grids():
                return (yield from policy(*args, **kwargs))
        return inset

    with ExitStack() as stack:
        _layout_control(stack, ownership, variant)
        if variant == 'direct':
            stack.enter_context(patch.object(ownership, 'early_policy', experimental))
        start = perf_counter()
        result = drain_steps(ownership.JunctionOwnership.surface_steps(context, site))
        elapsed = perf_counter() - start
    metadata = result.pavement.metadata if result is not None else {}
    selected = metadata.get('planar_chart', {}).get('early_subdivision')
    rejection = metadata.get('early_subdivision_rejection')
    report = dict(variant=variant, seconds=elapsed, attempted=bool(selected) or rejection is not None,
                  fallback=rejection is not None)
    if selected:
        report.update(selected)
    if rejection is not None:
        report['rejection'] = rejection
        report['failures'] = metadata.get('early_subdivision_failures', [])
    return result, report


def save_surface(product, path):
    """Export a planar-mapped junction for the controlled Blender comparison."""
    from tested_python_streets.uv import PlanarMapping, apply_mapping, publication_uv_coordinates
    mesh = apply_mapping(product.pavement.mesh, PlanarMapping())
    np.savez(path, xyz=mesh.xyz, quads=mesh.quads,
             uv=publication_uv_coordinates(mesh.uv_layers['UVMap']))


def _part_hashes(prepared):
    from tested_python_streets.providers import Part

    def fingerprint(array):
        return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()

    parts = {}
    for key, part in prepared.products.items():
        if isinstance(part, Part) and part.mesh is not None:
            mesh = part.mesh
            parts[key.text()] = dict(owner=part.owner.text(), material=mesh.material,
                quads=len(mesh.quads), vertices=len(mesh.xyz), xyz=fingerprint(mesh.xyz),
                faces=fingerprint(mesh.quads), uv={k:fingerprint(v) for k,v in mesh.uv_layers.items()})
    return parts


def verify_edit(network, edited, *, cooperative=False):
    """Check that an incremental edit produces exactly the same parts as a fresh build."""
    from tested_python_streets.backend import PythonMeshBackend

    if network.uuid != edited.uuid:
        raise ValueError('Compare the same network before and after an edit')

    def build(engine, source):
        return drain_steps(engine.prepare_steps(source, cooperative_tasks=cooperative))

    engine = PythonMeshBackend(network.settings)
    initial = build(engine, network)
    before = _part_hashes(initial)
    engine.commit(initial)
    del initial
    updated = build(engine, edited)
    after = _part_hashes(updated)
    if not updated.rebuilt or before == after:
        raise AssertionError('The supplied edit did not change a mesh')
    engine.commit(updated)
    unchanged = build(engine, edited)
    if unchanged.rebuilt or unchanged.removed or _part_hashes(unchanged) != after:
        raise AssertionError('Repeated Update changed the edited result')
    rebuilt = len(updated.rebuilt)
    del unchanged, updated, engine
    fresh = _part_hashes(build(PythonMeshBackend(edited.settings), edited))
    if after != fresh:
        mismatches = sorted(k for k in after.keys() | fresh.keys() if after.get(k) != fresh.get(k))
        raise AssertionError(f'Update differs from fresh preparation at {mismatches[:10]}')
    return dict(rebuilt=rebuilt, changed=sorted(k for k in before.keys() | after.keys()
                                             if before.get(k) != after.get(k)), parts=after)


def _performance_request(enabled):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'app/import_performance.py'
    spec = importlib.util.spec_from_file_location('street_layout_performance', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ImportPerformance(enabled)


def _peak_mib():
    import os
    if os.name == 'nt':
        import ctypes
        counters = (ctypes.c_size_t * 12)()
        counters[0] = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), ctypes.sizeof(counters)):
            return counters[1] / 1024**2
    return None


def _calibrated_build(engine, network, cooperative, execution):
    """Run the probes only while both nested preparation timers are suspended."""
    from street_execution_diagnostics import ExecutionDiagnostics
    from tested_python_streets.ownership import PLAN

    diagnostics = ExecutionDiagnostics(None)
    total = sum(len(j.ends) > 2 for j in network.intersections)
    # Reserve two probes for the plan, one for the end and at most 64 starts.
    stride = max(16, (total + 63) // 64)
    surface_count = 0
    pending = after = None

    def progress(label):
        nonlocal pending, after, surface_count
        if after and (label.startswith('Evaluating ') or label == 'Street geometry prepared'):
            pending, after = after, None
        if label == 'Building ' + PLAN.text():
            pending, after = label, 'Finished ' + PLAN.text()
        elif label.startswith('Building junction_surface:'):
            if surface_count % stride == 0:
                pending = label
            surface_count += 1
            if surface_count == total:
                after = 'Finished ' + label[len('Building '):]

    steps = engine.prepare_steps(network, cooperative_tasks=cooperative, on_progress=progress)
    start, cpu = perf_counter(), thread_time()
    probe_wall = probe_cpu = 0.
    try:
        while True:
            try:
                next(steps)
            except StopIteration as done:
                prepared = done.value
                break
            if pending is None:
                continue
            t, c = perf_counter(), thread_time()
            diagnostics.calibrate(pending, save=False)
            diagnostics.calibrations[-1].update(elapsed=t-start, surface_count=surface_count,
                                                thread_cpu=c-cpu, earlier_probes=probe_wall)
            pending = None
            probe_cpu += thread_time() - c
            probe_wall += perf_counter() - t
    finally:
        steps.close()
    wall = perf_counter() - start
    execution.update(wall_seconds=wall, thread_cpu_seconds=thread_time()-cpu,
                     probe_seconds=probe_wall, probe_thread_seconds=probe_cpu,
                     other_suspension_seconds=wall-probe_wall-prepared.timings['total'],
                     calibrations=diagnostics.calibrations, surface_stride=stride,
                     topology=diagnostics.processor.topology, topology_error=diagnostics.processor.error)
    if surface_count != total or after or prepared.timings['total'] > wall-probe_wall+1.e-5:
        raise AssertionError('Incomplete surface accounting or calibration included in active time')
    return prepared


def measure_network(network, *, reference=False, cooperative=False, compact=False, sparse=False, scaled_rim=False,
                    calibrate=False, performance_request=False):
    """Cold numerical preparation with the same provider graph as Import."""
    from tested_python_streets import ownership
    from tested_python_streets.backend import PythonMeshBackend

    if sum((compact, reference, sparse)) > 1:
        raise ValueError('Select a single layout variant')
    compact = not (reference or sparse)
    if scaled_rim and (not compact or any(s.datum or any(p[2] for p in s.points) for s in network.sections)):
        raise ValueError('Scaled rim requires the compact planar replay')
    engine = PythonMeshBackend(network.settings)
    engine.patterns.experimental_scaled_rim = scaled_rim
    execution = {}
    with ExitStack() as stack:
        _layout_control(stack, ownership, 'reference' if reference else 'sparse' if sparse else 'compact')
        if calibrate or performance_request:
            import os
            import sys
            request = stack.enter_context(_performance_request(performance_request))
            execution.update(python=sys.version, numpy=np.__version__, policy=request.status,
                             environment={key:os.environ.get(key) for key in
                                          ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONHASHSEED')})
        if calibrate:
            prepared = _calibrated_build(engine, network, cooperative, execution)
        elif cooperative:
            prepared = drain_steps(engine.prepare_steps(network, cooperative_tasks=True))
        else:
            prepared = engine.prepare(network)
        engine.commit(prepared)
        unchanged = engine.prepare(network)
    if execution:
        execution.update(policy_after=request.status, peak_working_set_mib=_peak_mib(),
                         task_order=list(prepared.timings['tasks']), pattern_cache=prepared.timings['pattern_cache'])
    if unchanged.rebuilt or unchanged.removed:
        raise AssertionError('An unchanged Update rebuilt work')

    # Use existing task accounting so suspensions are excluded, and all
    # failed work within a completed task is charged exactly once.
    times = prepared.timings['tasks']
    parts, attempts, trials, profiles = _part_hashes(prepared), {}, {}, {}
    for key, part in prepared.products.items():
        if key.kind == 'junction_surface' and part is not None:
            info = part.pavement.metadata
            if 'scaled_rim_trials' in info:
                trials[key.text()] = info['scaled_rim_trials']
            if 'profile_refinement' in info:
                profiles[key.text()] = info['profile_refinement']
            accepted = info.get('planar_chart', {}).get('early_subdivision')
            if accepted or 'early_subdivision_rejection' in info:
                attempts[key.text()] = dict(accepted or {})
                if 'early_subdivision_rejection' in info:
                    attempts[key.text()].update(rejection=info['early_subdivision_rejection'],
                                                failures=info['early_subdivision_failures'])
    surface = {k:v for k,v in times.items() if k.startswith('junction_surface:')}
    grass = sum(v for k,v in times.items() if k.startswith('junction_grass:'))
    planning = times.get(ownership.PLAN.text(), 0.)
    return dict(network=network.uuid, sections=len(network.sections),
        input_sha256=sha256(json.dumps(network.to_dict(), sort_keys=True).encode()).hexdigest(),
        reference=reference, cooperative=cooperative, compact=compact, sparse=sparse,
        scaled_rim=scaled_rim, scaled_trials=trials, profile_refinements=profiles,
        unchanged_update_rebuilt=len(unchanged.rebuilt),
        fresh_seconds=prepared.timings['total'], surface_seconds=sum(surface.values()),
        planning_seconds=planning, grass_seconds=grass,
        combined_seconds=sum(surface.values())+planning+grass,
        attempts=attempts, surface_tasks=surface, parts=parts,
        **({'execution': execution} if execution else {}))


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    from tested_python_streets.model import Network
    parser = argparse.ArgumentParser(description=measure_network.__doc__)
    parser.add_argument('network', type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--reference', action='store_true')
    variants.add_argument('--compact', action='store_true', help='Production selection (default)')
    variants.add_argument('--sparse', action='store_true', help='Replay the previous sparse selection')
    parser.add_argument('--scaled-rim', action='store_true')
    parser.add_argument('--cooperative', action='store_true')
    parser.add_argument('--calibrate', action='store_true', help='Sample execution rate between timed tasks')
    parser.add_argument('--performance-request', action='store_true', help='Use the temporary Import performance preference')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    network = Network.from_dict(json.loads(args.network.read_bytes()))
    report = measure_network(network, reference=args.reference, cooperative=args.cooperative,
                             compact=args.compact, sparse=args.sparse, scaled_rim=args.scaled_rim,
                             calibrate=args.calibrate, performance_request=args.performance_request)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('parts','surface_tasks','attempts','execution')}))
