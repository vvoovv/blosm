"""Conservative spatial prefilter for ordered dense-node PBF snapshots.

Each node gets four bits describing which sides of the selection it lies outside.
A shared bit rejects a whole way or relation. The existing selector performs the
exact segment and ring tests on the remaining records and their dependencies.
"""
from collections import defaultdict
from contextlib import ExitStack
from os import fstat
from os.path import getsize
from tempfile import TemporaryFile

import numpy as np

from . import Blob, PrimitiveBlock, blobs, message, payload, primitives, read_exact, records
from .osmformat_pb2 import StringTable
from ..selection import validate_bounds
from ....lib.protobuf.internal.decoder import _DecodeVarint
from ....lib.protobuf.message import DecodeError

# The extra two bits distinguish ways confined to one longitude hemisphere.
# For mixed hemispheres keep the way, since a segment could cross the date line.
SPATIAL = 15
HEMISPHERES = 48
ENDS = bytes(int(value < 128) for value in range(256))


class UseGeneralReader(Exception):
    """Valid layouts outside the fast path use the ordinary PBF reader."""


def fields(data):
    """Read the varint and length-delimited fields used by the geometry projection."""
    pos = 0
    while pos < len(data):
        tag, pos = _DecodeVarint(data, pos)
        value, pos = _DecodeVarint(data, pos)
        if tag & 7 == 2:
            end = pos + value
            if end > len(data):
                raise ValueError('Truncated PBF field')
            value = data[pos:end]
            pos = end
        elif tag & 7 != 0:
            raise UseGeneralReader
        yield tag >> 3, value


def packed_values(data):
    octets = np.frombuffer(data, np.uint8)
    if not len(octets) or octets[-1] >= 128:
        raise UseGeneralReader
    if octets.max() < 128:
        return octets.astype(np.int64)
    starts = np.r_[0, np.flatnonzero(octets[:-1] < 128) + 1]
    widths = np.diff(starts, append=len(octets))
    if widths.max() > 9:
        raise UseGeneralReader
    shifts = (np.arange(len(octets)) - np.repeat(starts, widths)) * 7
    return np.bitwise_or.reduceat((octets.astype(np.int64) & 127) << shifts, starts)


def packed_deltas(data):
    values = packed_values(data)
    return (values >> 1) ^ -(values & 1)


class Index:
    def __init__(self, resources):
        self.file = resources.enter_context(TemporaryFile())
        self.codes = bytearray()
        self.blocks = []
        self.last = 0
        self.ids = None

    def append(self, ids, codes, frame):
        if self.ids is not None or not len(ids) or ids[0] <= self.last or np.any(ids[1:] <= ids[:-1]):
            raise UseGeneralReader
        self.last = int(ids[-1])
        self.file.write(ids.tobytes())
        start = len(self.codes)
        self.codes.extend(codes.tobytes())
        if frame is not None:
            self.blocks.append((frame, slice(start, len(self.codes))))

    def seal(self):
        if self.ids is None:
            self.file.flush()
            self.ids = (np.memmap(self.file, dtype=np.int64, mode='r', shape=(len(self.codes),))
                        if self.codes else np.empty(0, np.int64))
            self.codes = np.frombuffer(self.codes, np.uint8)

    def locate(self, refs, require_all=False):
        refs = np.asarray(refs, dtype=np.int64)
        positions = np.searchsorted(self.ids, refs)
        present = positions < len(self.ids)
        if require_all:
            if not present.all() or not np.array_equal(self.ids[positions], refs):
                raise UseGeneralReader
        else:
            positions = positions[present]
            positions = positions[self.ids[positions] == refs[present]]
        return positions


def dense_columns(data):
    columns = {}
    for key, value in fields(data):
        if key in (1, 8, 9, 10):
            if key in columns or not isinstance(value, bytes):
                raise UseGeneralReader
            columns[key] = value
    if not {1, 8, 9} <= columns.keys():
        raise UseGeneralReader
    return columns


def coordinates(columns):
    # Keep the same floating-point boundary decisions as primitives().
    lon = np.cumsum(packed_deltas(columns[9]))
    lat = np.cumsum(packed_deltas(columns[8]))
    if np.any((lon < -1800000000) | (lon > 1800000000)) or np.any((lat < -900000000) | (lat > 900000000)):
        raise UseGeneralReader
    return (100 * lon) / 1e9, (100 * lat) / 1e9


def project_dense(data, bounds):
    columns = dense_columns(data)
    ids = np.cumsum(packed_deltas(columns[1]))
    x, y = coordinates(columns)
    if len(ids) != len(x) or len(ids) != len(y):
        raise UseGeneralReader
    west, south, east, north = bounds
    codes = ((x < west).astype(np.uint8) | ((x > east).astype(np.uint8) << 1)
             | ((y < south).astype(np.uint8) << 2) | ((y > north).astype(np.uint8) << 3)
             | np.where(x < 0, np.uint8(16), np.uint8(32)))
    return ids, codes


def project_ways(items, nodes, *, allow_missing=False):
    ids, packed, lengths = [], [], []
    for item in items:
        identity = refs = None
        for key, value in fields(item):
            if key == 1:
                if identity is not None or not isinstance(value, int) or value >= 1 << 63:
                    raise UseGeneralReader
                identity = value
            elif key == 8:
                if refs is not None or not isinstance(value, bytes):
                    raise UseGeneralReader
                refs = value
        if identity is None or not refs or refs[-1] >= 128:
            raise UseGeneralReader
        ids.append(identity)
        packed.append(refs)
        lengths.append(refs.translate(ENDS).count(1))
    # Decode many short lists together; delta accumulation restarts at each way.
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    sums = np.cumsum(packed_deltas(b''.join(packed)))
    refs = sums - np.repeat(np.r_[0, sums[starts[1:] - 1]], lengths)
    if allow_missing:
        # An incomplete way remains a candidate for the exact selector.
        positions = np.searchsorted(nodes.ids, refs)
        present = positions < len(nodes.ids)
        present[present] = nodes.ids[positions[present]] == refs[present]
        sides = np.zeros(len(refs), dtype=np.uint8)
        sides[present] = nodes.codes[positions[present]]
    else:
        sides = nodes.codes[nodes.locate(refs, require_all=True)]
    codes = np.bitwise_and.reduceat(sides, starts)
    codes[(codes & HEMISPHERES) == 0] = 0
    return np.asarray(ids, dtype=np.int64), codes & SPATIAL


def geometry_blocks(stream, bounds, progress, *, prefer_full_scan=False):
    size = fstat(stream.fileno()).st_size
    stage = 'Reading PBF header'
    for header, offset, encoded in blobs(stream, offsets=True):
        if prefer_full_scan and header is not None and header.HasField('bbox'):
            box = header.bbox
            if (bounds[0] <= box.left/1e9 and bounds[1] <= box.bottom/1e9 and
                    bounds[2] >= box.right/1e9 and bounds[3] >= box.top/1e9):
                # Little to prune. The ordinary filter still checks actual coordinates.
                raise UseGeneralReader
        if header is None and encoded is not None:
            raw = payload(message(Blob, encoded))
            groups = []
            string_tables = 0
            for key, value in fields(raw):
                if key == 1:
                    if not isinstance(value, bytes):
                        raise UseGeneralReader
                    string_tables += 1
                if key == 2:
                    groups.append(value)
                if (key == 17 and value != 100) or (key in (19, 20) and value != 0):
                    raise UseGeneralReader
            if string_tables != 1 or len(groups) != 1:
                raise UseGeneralReader
            items = list(fields(groups[0]))
            kinds = {key for key, _ in items}
            frame = offset, len(encoded)
            if kinds == {2} and len(items) == 1:
                stage = 'Reading nodes'
                yield 'node', items[0][1], frame
            elif kinds == {3}:
                stage = 'Reading ways'
                yield 'way', (v for _, v in items), frame
            elif kinds == {4}:
                stage = 'Reading relations'
                yield 'relation', raw, frame
            else:
                raise UseGeneralReader
        if progress:
            progress(stage, stream.tell(), size)
        yield None


def index_snapshot(stream, bounds, nodes, ways, relations, progress):
    for block in geometry_blocks(stream, bounds, progress, prefer_full_scan=True):
        if block is None:
            yield None
            continue
        kind, data, frame = block
        if kind == 'node':
            nodes.append(*project_dense(data, bounds), frame)
        elif kind == 'way':
            nodes.seal()
            ways.append(*project_ways(data, nodes), frame)
        else:
            for record in primitives(message(PrimitiveBlock, data)):
                _, identity, members, tags = record
                if tags and tags.get('type') in ('multipolygon', 'boundary', 'building'):
                    if identity in relations:
                        raise UseGeneralReader
                    relations[identity] = record
    nodes.seal()
    ways.seal()


def select_dependencies(relations, ways, nodes):
    # A parent can pull in remote members and a selected child can select its
    # parent. Keep the connected relations for the exact selector to decide.
    neighbors = defaultdict(list)
    selected = set()
    for i, (identity, record) in enumerate(relations.items()):
        members = record[2]
        positions = ways.locate([ref for kind, ref, role in members if kind == 'way'])
        if len(positions) and np.bitwise_and.reduce(ways.codes[positions]) == 0:
            selected.add(identity)
        for kind, ref, role in members:
            if kind == 'relation' and ref in relations:
                neighbors[identity].append(ref)
                neighbors[ref].append(identity)
        if i % 256 == 0:
            yield None
    pending = list(selected)
    walked = 0
    while pending:
        walked += 1
        if walked % 256 == 0:
            yield None
        for other in neighbors[pending.pop()]:
            if other not in selected:
                selected.add(other)
                pending.append(other)
    for i, identity in enumerate(selected):
        members = relations[identity][2]
        for kind, index in (('way', ways), ('node', nodes)):
            index.codes[index.locate([ref for typ, ref, role in members if typ == kind])] = 0
        if i % 256 == 0:
            yield None
    return selected


def selected_ways(raw, keep):
    # Decode tags and refs only for the shortlisted ways, using the same
    # schema reader and string table as an ordinary PrimitiveBlock.
    block = PrimitiveBlock()
    group = block.primitivegroup.add()
    for key, value in fields(raw):
        if key == 1:
            block.stringtable.ParseFromString(value)
        elif key == 2:
            for i, (_, way) in enumerate(fields(value)):
                if keep[i]:
                    group.ways.add().ParseFromString(way)
    return primitives(block)


def selected_nodes(raw, ids, keep):
    parts = dict(fields(raw))
    _, dense = next(fields(parts[2]))
    columns = dense_columns(dense)
    tags = columns.get(10)
    if tags:
        try:
            tags = packed_values(tags)
            ends = np.flatnonzero(tags == 0)
            simple = (len(ends) == len(ids) and ends[-1] == len(tags)-1
                      and np.all(np.diff(ends, prepend=-1) % 2 == 1))
        except UseGeneralReader:
            simple = False
        if not simple:
            # Zero is also a legal string value. Let the schema parser walk
            # key/value pairs when delimiters cannot be identified uniquely.
            for i, record in enumerate(primitives(message(PrimitiveBlock, raw))):
                if keep[i]:
                    yield record
            return
        strings = StringTable.FromString(parts[1]).s
    lon, lat = coordinates(columns)
    for i in np.flatnonzero(keep):
        node_tags = None
        if tags is not None and len(tags):
            start = ends[i-1]+1 if i else 0
            if ends[i] > start:
                node_tags = {strings[int(tags[k])].decode(): strings[int(tags[k+1])].decode()
                             for k in range(start, ends[i], 2)}
        yield 'node', int(ids[i]), (float(lon[i]), float(lat[i])), node_tags


def materialize(stream, index, needed, progress, *, nodes):
    label = 'Reading candidate nodes' if nodes else 'Reading candidate ways'
    for frame, rows in index.blocks:
        if progress:
            progress(label, rows.start, len(needed))
        keep = needed[rows]
        if keep.any():
            offset, length = frame
            stream.seek(offset)
            raw = payload(message(Blob, read_exact(stream, length)))
            if nodes:
                yield from selected_nodes(raw, index.ids[rows], keep)
            else:
                yield from selected_ways(raw, keep)
        yield None
    if progress:
        progress(label, len(needed), len(needed))


def filtered_records(path, bounds, progress):
    validate_bounds(bounds)
    with open(path, 'rb') as stream, ExitStack() as resources:
        nodes, ways = Index(resources), Index(resources)
        relations = {}
        try:
            yield from index_snapshot(stream, bounds, nodes, ways, relations, progress)
        except (UseGeneralReader, IndexError, DecodeError, OverflowError, TypeError):
            # Let the schema decoder handle unusual wire layouts and diagnose
            # malformed inputs. No source records have been emitted yet.
            pass
        else:
            if progress:
                progress('Finding regional features', 0, 0)
            selected = yield from select_dependencies(relations, ways, nodes)
            for identity in selected:
                yield relations[identity]
            for record in materialize(stream, ways, ways.codes == 0, progress, nodes=False):
                if record is not None:
                    nodes.codes[nodes.locate(record[2])] = 0
                yield record
            yield from materialize(stream, nodes, (nodes.codes & SPATIAL) == 0, progress, nodes=True)
            return
    del nodes, ways, relations
    size = getsize(path)
    yield from records(path, (lambda pos: progress('Reading OSM', pos, size)) if progress else None)
