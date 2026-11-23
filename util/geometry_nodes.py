"""Version-independent access to Geometry Nodes modifier sockets.

Use socket identifiers, never modifier-key order or display names. Values are
per modifier; these helpers do not change a shared node tree's defaults.
See geometry_nodes.md for examples and the supported operations.
"""

import bpy


def _sockets(modifier, direction):
    if modifier.type != 'NODES':
        raise TypeError("Expected a Geometry Nodes modifier")
    group = modifier.node_group
    if group is None:
        raise ValueError("Geometry Nodes modifier has no node group")
    if hasattr(group, "interface"):
        return (
            item for item in group.interface.items_tree
            if item.item_type == 'SOCKET' and item.in_out == direction
        )
    return iter(group.inputs if direction == 'INPUT' else group.outputs)


def _socket(modifier, identifier, direction):
    for socket in _sockets(modifier, direction):
        if socket.identifier == identifier:
            return socket
    raise KeyError("Node group %r has no %s socket %r" % (
        modifier.node_group.name, direction.lower(), identifier
    ))


def _input(modifier, identifier):
    socket = _socket(modifier, identifier, 'INPUT')
    if bpy.app.version >= (5, 2, 0):
        value = getattr(modifier.properties.inputs, identifier)
        if hasattr(value, "value"):
            return value
    elif hasattr(socket, "default_value"):
        return None
    raise TypeError("Input %r does not support a modifier value" % identifier)


def iterGnInputs(modifier):
    """Yield value-bearing input sockets in interface order (skip geometry/panels)."""
    for socket in _sockets(modifier, 'INPUT'):
        if bpy.app.version >= (5, 2, 0):
            if hasattr(getattr(modifier.properties.inputs, socket.identifier), "value"):
                yield socket
        elif hasattr(socket, "default_value"):
            yield socket


def getGnInput(modifier, identifier):
    """Read the stored literal value, not an evaluated field or named attribute."""
    value = _input(modifier, identifier)
    return value.value if value is not None else modifier[identifier]


def setGnInput(modifier, identifier, value):
    """Set a literal socket value and switch off attribute/layer input mode."""
    prop = _input(modifier, identifier)
    if prop is not None:
        prop.value = value
        prop.type = 'VALUE'
    else:
        modifier[identifier] = value
        if identifier + "_use_attribute" in modifier:
            modifier[identifier + "_use_attribute"] = False
    modifier.id_data.update_tag()


def getGnInputAttribute(modifier, identifier):
    """Return the active named attribute, or None for a literal input.

    Blender's layer-selection mode is distinct and is not a named attribute.
    Reject it so callers copying inputs cannot silently change its meaning.
    """
    prop = _input(modifier, identifier)
    if prop is not None:
        if prop.type == 'ATTRIBUTE':
            return prop.attribute_name
        if prop.type != 'VALUE':
            raise ValueError("Input %r uses unsupported mode %r" % (identifier, prop.type))
    elif modifier.get(identifier + "_use_attribute", False):
        return modifier[identifier + "_attribute_name"]
    return None


def useAttributeForGnInput(modifier, identifier, attributeName):
    """Bind a field-capable input to a named attribute (an empty name is valid)."""
    prop = _input(modifier, identifier)
    if prop is not None:
        if not hasattr(prop, "attribute_name"):
            raise TypeError("Input %r does not support named attributes" % identifier)
        prop.attribute_name = attributeName
        prop.type = 'ATTRIBUTE'
    else:
        if identifier + "_use_attribute" not in modifier:
            raise TypeError("Input %r does not support named attributes" % identifier)
        modifier[identifier + "_attribute_name"] = attributeName
        modifier[identifier + "_use_attribute"] = True
    modifier.id_data.update_tag()


def getGnOutputAttribute(modifier, identifier):
    """Read the name used to store a field output on the generated geometry."""
    _socket(modifier, identifier, 'OUTPUT')
    if bpy.app.version >= (5, 2, 0):
        return getattr(modifier.properties.outputs, identifier).attribute_name
    return modifier[identifier + "_attribute_name"]


def setGnOutputAttribute(modifier, identifier, attributeName):
    """Set the output attribute name; an empty string disables storing it."""
    _socket(modifier, identifier, 'OUTPUT')
    if bpy.app.version >= (5, 2, 0):
        getattr(modifier.properties.outputs, identifier).attribute_name = attributeName
    else:
        key = identifier + "_attribute_name"
        if key not in modifier:
            raise TypeError("Output %r does not support storing an attribute" % identifier)
        modifier[key] = attributeName
    modifier.id_data.update_tag()


def _rnaSocketState(owner):
    """Copy socket configuration without retaining mutable RNA array wrappers."""
    state = []
    for prop in owner.bl_rna.properties:
        if prop.identifier in ('rna_type', 'name'):
            continue
        value = getattr(owner, prop.identifier)
        if prop.type in ('BOOLEAN', 'INT', 'FLOAT', 'STRING', 'ENUM'):
            value = tuple(value) if getattr(prop, 'is_array', False) else value
        elif prop.type == 'POINTER':
            if value is not None:
                value = value.as_pointer() if isinstance(value, bpy.types.ID) else _rnaSocketState(value)
        else:
            continue
        state.append((prop.identifier, value))
    return tuple(state)


def getGnModifierState(modifier):
    """Snapshot input values/modes and output attributes for change detection.

    Blender's typed socket interface replaces modifier IDProperties in 5.2.
    Feature detection also supports builds that retain the older interface.
    Reading the state never initializes or edits modifier properties.
    """
    if modifier.type != 'NODES':
        raise TypeError("Expected a Geometry Nodes modifier")
    if modifier.node_group is None:
        return ()
    if hasattr(modifier, 'properties'):
        interface = modifier.properties
        return (_rnaSocketState(interface.inputs), _rnaSocketState(interface.outputs))
    return tuple((key, _legacySocketState(value)) for key, value in sorted(modifier.items()))


def _legacySocketState(value):
    """Store array contents, not IDPropertyArray's length-only display string."""
    if isinstance(value, bpy.types.ID):
        return value.as_pointer()
    if hasattr(value, 'to_list'):
        return tuple(_legacySocketState(item) for item in value.to_list())
    if hasattr(value, 'to_dict'):
        return tuple((key, _legacySocketState(item)) for key, item in sorted(value.to_dict().items()))
    return value
