"""Inspect a single measured junction with identical cameras across layouts.

Run in background factory Blender. Use an NPZ with physical xyz, quads and
per-loop uv from profile_street_quad_layout.save_surface. No scene code runs.
"""
import argparse
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('buffers', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--focus', type=float, nargs=3, metavar=('X', 'Y', 'WIDTH'),
                        help='Inspect the same fixed ground area in both layouts, in metres')
    parser.add_argument('--views', nargs='+',
                        choices=('top', 'wire', 'oblique', 'relief', 'side', 'pbr', 'diffuse'))
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    args.output.mkdir(exist_ok=True, parents=True)
    with np.load(args.buffers, allow_pickle=False) as data:
        xyz, quads, uv = data['xyz'], data['quads'], data['uv']
    assert quads.shape[1] == 4 and uv.shape == (len(quads), 4, 2)
    assert np.array_equal(uv, xyz[quads, :2].astype(np.float32))
    scene = bpy.data.scenes.new('Junction inspection')
    bpy.context.window.scene = scene
    mesh = bpy.data.meshes.new('Pavement')
    mesh.from_pydata(xyz.tolist(), [], quads.tolist())
    assert not mesh.validate()
    mesh.polygons.foreach_set('use_smooth', np.ones(len(quads), dtype=bool))
    mesh.uv_layers.new(name='UVMap').data.foreach_set('uv', np.ascontiguousarray(uv, np.float32).ravel())
    mesh.update()
    obj = bpy.data.objects.new('Pavement', mesh)
    scene.collection.objects.link(obj)
    material = bpy.data.materials.new('Neutral')
    material.diffuse_color = (.24, .29, .32, 1.)
    wire = bpy.data.materials.new('Edges')
    wire.diffuse_color = (.003, .005, .006, 1.)
    mesh.materials.append(material)
    mesh.materials.append(wire)
    library = Path(__file__).resolve().parents[1] / 'assets/prochitecture_street_materials.blend'
    names = [f'Prochitecture Streets / Asphalt / Worn / {v}' for v in ('PBR', 'Diffuse')]
    with bpy.data.libraries.load(str(library), link=False) as (source, target):
        assert set(names) <= set(source.materials)
        target.materials = names
    pbr, diffuse = target.materials
    camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    camera.data.type = 'ORTHO'
    camera.data.clip_end = 10000.
    scene.camera = camera
    scene.collection.objects.link(camera)
    sun = bpy.data.objects.new('Grazing sun', bpy.data.lights.new('Sun', 'SUN'))
    sun.rotation_euler = Vector((-.55, -.65, -.19)).to_track_quat('-Z', 'Y').to_euler()
    sun.data.energy = 4.
    sun.data.angle = .05
    scene.collection.objects.link(sun)
    scene.world = bpy.data.worlds.new('World')
    scene.world.color = (.08, .08, .08)
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = 1701
    scene.cycles.max_bounces = 1
    scene.render.resolution_x = scene.render.resolution_y = 832
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'AgX'
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    center = Vector((lo + hi)*.5)
    width = float(np.linalg.norm((hi-lo)[:2])) * 1.04
    if args.focus:
        x, y, width = args.focus
        if not np.isfinite(args.focus).all() or width <= 0.:
            parser.error('Focus needs finite coordinates and a positive width')
        center = Vector((x, y, float(lo[2])))
    for name, scale, direction, shader, zoom in (
            ('top', 1., (0., 0., 1.), material, 1.),
            ('wire', 1., (0., 0., 1.), material, 1.),
            ('oblique', 1., (.4, -.7, .7), material, 1.),
            ('relief', 10., (.4, -.7, .7), material, 1.),
            ('side', 10., (.7, -.2, .06), material, 1.),
            ('pbr', 1., (.4, -.7, .7), pbr, .26),
            ('diffuse', 1., (.4, -.7, .7), diffuse, .26)):
        if args.views and name not in args.views:
            continue
        coords = xyz.astype(np.float32)
        coords[:, 2] *= scale
        mesh.vertices.foreach_set('co', coords.ravel())
        mesh.materials[0] = shader
        mesh.update()
        if name in ('top', 'relief'):
            np.savez(args.output / (name + '_stored.npz'), xyz=coords, quads=quads,
                     normals=np.asarray([tuple(v.normal) for v in mesh.vertices]))
        if name == 'wire':
            mod = obj.modifiers.new('Edges', 'WIREFRAME')
            mod.thickness = .035
            mod.use_replace = False
            mod.material_offset = 1
        camera.location = center + Vector(direction).normalized()*max(100., width)
        camera.rotation_euler = (center-camera.location).to_track_quat('-Z','Y').to_euler()
        camera.data.ortho_scale = width if args.focus else width*zoom
        scene.render.filepath = str(args.output / (name + '.png'))
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
        if name == 'wire':
            obj.modifiers.remove(mod)
        print('JUNCTION_RENDER', name, flush=True)


if __name__ == '__main__':
    main()
