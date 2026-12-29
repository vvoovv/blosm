"""Audit two fresh, unmodified flat-ground street imports stored in Blender files.

Run with an isolated factory Blender in background mode. Arguments after --
are the original .blend, candidate .blend and an unused report path. Supply
--buffers to keep the changed mesh pairs for independent visual review.
This tool checks numerical differences. It does not declare visual parity.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_street_progressive as suite
from street_surface_comparison import directed, shape
from tested_python_streets.mesh import Mesh


def _get(items, attribute, dtype, columns):
    data = np.empty(len(items)*columns, dtype=dtype)
    items.foreach_get(attribute, data)
    return data.reshape(-1, columns)


def _buffers(obj):
    m = obj.data
    xyz = _get(m.vertices, 'co', np.float32, 3)
    faces = _get(m.loops, 'vertex_index', np.int32, 1).reshape(-1, 4)
    normals = _get(m.corner_normals, 'vector', np.float32, 3).reshape(-1, 4, 3)
    layers = {uv.name: _get(uv.uv, 'vector', np.float32, 2).reshape(-1, 4, 2) for uv in m.uv_layers}
    return Mesh(xyz, faces, uv_layers=layers), normals.astype(float)


def _objects(path):
    if not bpy.app.background:
        raise RuntimeError('Open comparison scenes in a dedicated background process')
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    bpy.context.view_layer.update()
    if bpy.context.scene.unit_settings.scale_length != 1.:
        raise ValueError('Expected physical metres')
    objects, inputs, orders, times = {}, {}, {}, Counter()
    for controller in suite.controllers(committed=True):
        source = suite.controller_source(controller)
        key = str(min(section['id'] for section in source['sections']))
        if key in inputs or controller['st_py_exaggeration'] != 1.:
            raise ValueError('Duplicate component or exaggerated import')
        inputs[key] = hashlib.sha256(json.dumps(source, sort_keys=True, allow_nan=False).encode()).hexdigest()
        update = json.loads(controller['st_py_last_update'])
        tasks = update['timings']['tasks']
        if update['removed'] or set(tasks) != set(update['rebuilt']):
            raise ValueError('Last operation was not a complete rebuild')
        orders[key] = list(tasks)
        for task, seconds in tasks.items():
            if not np.isfinite(seconds) or seconds < 0:
                raise ValueError('Invalid elapsed time')
            times[task.split(':')[0]] += seconds
        for obj in controller['st_py_outputs'].objects:
            name = key + '/' + obj['st_py_key']
            if (name in objects or obj.type != 'MESH' or obj.modifiers or
                    not np.array_equal(np.asarray(obj.matrix_world), np.eye(4)) or
                    not np.all(_get(obj.data.polygons, 'loop_total', np.int32, 1) == 4)):
                raise ValueError('Expected unique unmodified world-space quad meshes ' + name)
            objects[name] = obj
    if not objects or not times['junction_surface']:
        raise ValueError('No fresh intersections')
    return objects, inputs, orders, times


def _summary(times):
    return dict(tasks=times, surface=times['junction_surface'],
                combined=sum(times[k] for k in ('junction_surface', 'junction_grass', 'compound_plan')))


def compare(original, candidate, buffers=None):
    if buffers is not None:
        buffers.mkdir(exist_ok=False)
    old, inputs, order, before = _objects(original)
    states = {name: suite.mesh_state(obj.data) for name, obj in old.items()}
    owners = {name: obj.get('st_py_owner') for name, obj in old.items()}
    del old
    new, current, other_order, after = _objects(candidate)
    if inputs != current or states.keys() != new.keys() or order != other_order:
        raise ValueError('Changed controller inputs, outputs or task order')
    report = dict(components=len(current), tasks=sum(map(len, order.values())), outputs=len(new),
                  source_hashes=inputs, original=_summary(before), candidate=_summary(after),
                  changed={}, identical=0)
    collected = {}
    for name, obj in new.items():
        state = suite.mesh_state(obj.data)
        fields = sorted(k for k in state if states[name][k] != state[k])
        if owners[name] != obj.get('st_py_owner'):
            fields.append('owner')
        if not fields:
            report['identical'] += 1
            continue
        report['changed'][name] = dict(fields=fields, original_materials=states[name]['materials'],
                                       candidate_materials=state['materials'])
        collected[name] = _buffers(obj)
    del new, states
    if not collected:
        return report
    original_objects, check, original_order, _ = _objects(original)
    if check != inputs or original_order != order:
        raise ValueError('Original changed during comparison')
    for index, name in enumerate(sorted(collected)):
        a, na = _buffers(original_objects[name])
        b, nb = collected.pop(name)
        pavement = name.split('/')[1].startswith('junction_mesh:')
        row = report['changed'][name]
        row.update(original=shape(a, drainage=pavement), candidate=shape(b, drainage=pavement),
                   forward=directed(a, b, na, nb), reverse=directed(b, a, nb, na))
        if buffers is not None:
            row['buffers'] = f'pair_{index:04d}.npz'
            np.savez_compressed(buffers / row['buffers'], old_xyz=a.xyz, old_faces=a.quads,
                                new_xyz=b.xyz, new_faces=b.quads, old_normals=na, new_normals=nb,
                                **{prefix+k: value for prefix, mesh in [('old_uv_', a), ('new_uv_', b)]
                                   for k, value in mesh.uv_layers.items()})
        print(name, row['fields'], row['forward']['height_mm'], flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('original', 'candidate', 'report'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--buffers', type=Path)
    options = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if options.report.exists():
        raise FileExistsError(options.report)
    result = compare(options.original, options.candidate, options.buffers)
    with options.report.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print('Identical', result['identical'], 'changed', len(result['changed']), flush=True)
