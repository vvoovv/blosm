"""Diagnostic graph identity and editable 5.2/5.3 runtime asset reuse."""
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import addon_utils
import bpy

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root.parent))
assert addon_utils.enable(root.name, default_set=True) is not None
identity = importlib.import_module(root.name + '.app.node_group_identity')
groups = importlib.import_module(root.name + '.app.node_group_library')
assets = importlib.import_module(root.name + '.building.padl_integration.assets')
library = assets.BuildingProgramLibrary()
record = library.record('simple_3d')
expected = record.pop('fingerprint')
unrelated = bpy.data.node_groups.new(record['tree'], 'GeometryNodeTree')


def load(service):
    with patch.object(groups, 'graph_fingerprint', side_effect=AssertionError('Runtime graph hash')), \
            patch.object(identity, 'graph_fingerprint', side_effect=AssertionError('Runtime graph hash')):
        return service.tree('simple_3d')


tree = load(library)
assert tree != unrelated and not unrelated.get('blosm_asset_reference')
assert identity.graph_fingerprint(tree) == expected
count = len(bpy.data.node_groups)
dependencies = list(groups._closure([tree]).values())[1:]
assert dependencies and all(g.get('blosm_asset_reference') for g in dependencies)
assert load(library) == tree and len(bpy.data.node_groups) == count
tree.name = 'Edited building program'
helper = dependencies[0]
control = helper.nodes.new('FunctionNodeInputBool')
control.boolean = True
assert load(assets.BuildingProgramLibrary()) == tree and control.boolean
assert len(bpy.data.node_groups) == count
helper.nodes.remove(control)

for group in dependencies + [tree]:
    node = next((n for n in group.nodes if n.bl_idname == 'GeometryNodeRealizeInstances'
                 and n.inputs.get('Preserve Normals')), None)
    if node:
        socket = node.inputs['Preserve Normals']
        assert not socket.default_value and not socket.is_linked
        socket.default_value = True
        assert identity.graph_fingerprint(tree) != expected
        assert load(library) == tree and socket.default_value
        socket.default_value = False
        control = group.nodes.new('FunctionNodeInputBool')
        group.links.new(control.outputs[0], socket)
        assert identity.graph_fingerprint(tree) != expected
        assert load(library) == tree and socket.is_linked
        group.nodes.remove(control)
        break
assert identity.graph_fingerprint(tree) == expected

seed = next(s for s in tree.interface.items_tree if s.name == 'Seed')
seed.name = 'Wrong input'
try:
    load(library)
except assets.PadlError as error:
    assert error.code == 'incompatible_asset'
else:
    raise AssertionError('Changed public interface accepted')
seed.name = 'Seed'

# A freshly appended root can still reuse edited helpers of its own revision.
helper.name = 'Edited helper'
control = helper.nodes.new('FunctionNodeInputBool')
control.boolean = True
bpy.data.node_groups.remove(tree)
tree = load(assets.BuildingProgramLibrary())
assert len(bpy.data.node_groups) == count
assert helper.as_pointer() in groups._closure([tree]) and control.boolean

# Model a scene imported from a previous revision at the same path.
for group in dependencies + [tree]:
    group['blosm_asset_reference'] = group['blosm_asset_reference'].replace(
        library.catalog['library']['sha256'], '0' * 64)
new_tree = load(assets.BuildingProgramLibrary())
assert new_tree != tree
assert not set(groups._closure([new_tree])).intersection(groups._closure([tree]))
assert load(assets.BuildingProgramLibrary()) == new_tree
print('VERSION_FINGERPRINT_OK', bpy.app.version_string, flush=True)
