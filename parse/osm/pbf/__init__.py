"""Read OSM snapshot records using Blosm's private Python Protobuf runtime."""
from itertools import accumulate
from struct import unpack
import zlib

from ....lib.protobuf.message import DecodeError
from .fileformat_pb2 import Blob, BlobHeader
from .osmformat_pb2 import HeaderBlock, PrimitiveBlock

MAX_HEADER = 64 * 1024
MAX_BLOB = 32 * 1024 * 1024
MEMBER_TYPES = ('node', 'way', 'relation')


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('Truncated OSM PBF block')
    return data


def message(cls, data):
    obj = cls.FromString(data)
    if not obj.IsInitialized():
        raise ValueError('Missing required fields in PBF ' + cls.__name__)
    return obj


def payload(blob):
    codec = blob.WhichOneof('data')
    if codec == 'raw':
        return blob.raw
    if codec != 'zlib_data':
        raise ValueError('Unsupported OSM PBF compression: ' + str(codec))
    if not 0 < blob.raw_size < MAX_BLOB:
        raise ValueError('Invalid uncompressed OSM PBF block size')
    decoder = zlib.decompressobj()
    data = decoder.decompress(blob.zlib_data, blob.raw_size + 1)
    if len(data) != blob.raw_size or not decoder.eof or decoder.unused_data:
        raise ValueError('Invalid compressed OSM PBF payload')
    return data


def blobs(stream, *, offsets=False):
    """Yield validated block frames with offsets suitable for re-reading data."""
    first = True
    while size := stream.read(4):
        if len(size) != 4:
            raise ValueError('Truncated OSM PBF header length')
        length, = unpack('>I', size)
        if not 0 < length < MAX_HEADER:
            raise ValueError('Invalid OSM PBF header size')
        header = message(BlobHeader, read_exact(stream, length))
        if not 0 < header.datasize < MAX_BLOB:
            raise ValueError('Invalid OSM PBF blob size')
        offset = stream.tell() if offsets else None
        encoded = read_exact(stream, header.datasize)
        if first and header.type != 'OSMHeader':
            raise ValueError('Missing OSM PBF header')
        if header.type == 'OSMHeader':
            if not first:
                raise ValueError('Duplicate OSM PBF header')
            first = False
            info = message(HeaderBlock, payload(message(Blob, encoded)))
            unsupported = set(info.required_features) - {'OsmSchema-V0.6', 'DenseNodes'}
            if unsupported:
                raise ValueError('Unsupported required OSM PBF features: ' + ', '.join(sorted(unsupported)))
            yield info, offset, encoded
        else:
            yield None, offset, encoded if header.type == 'OSMData' else None
    if first:
        raise ValueError('Empty OSM PBF file')


def blocks(stream, on_read=None):
    for info, _, encoded in blobs(stream):
        if info is not None:
            if info.HasField('bbox'):
                b = info.bbox
                yield 'bounds', None, (b.left/1e9, b.bottom/1e9, b.right/1e9, b.top/1e9), None
        elif encoded is not None:
            yield from primitives(message(PrimitiveBlock, payload(message(Blob, encoded))))
        if on_read:
            on_read(stream.tell())
        yield None


def primitives(block):
    strings = tuple(v.decode('utf-8') for v in block.stringtable.s)
    def string(index):
        if index < 0 or index >= len(strings):
            raise ValueError('Invalid OSM PBF string index')
        return strings[index]

    def tags(item):
        return {string(k): string(v) for k, v in zip(item.keys, item.vals, strict=True)} or None

    def location(x, y):
        return ((block.lon_offset + scale*x)/1e9, (block.lat_offset + scale*y)/1e9)

    scale = block.granularity
    if scale <= 0:
        raise ValueError('Invalid OSM PBF coordinate granularity')
    for group in block.primitivegroup:
        for node in group.nodes:
            yield 'node', node.id, location(node.lon, node.lat), tags(node)
        dense = group.dense
        encoded = iter(dense.keys_vals)
        tagged = bool(dense.keys_vals)
        for identity, x, y in zip(accumulate(dense.id), accumulate(dense.lon),
                                  accumulate(dense.lat), strict=True):
            node_tags = None
            if tagged:
                while (key := next(encoded, None)) != 0:
                    value = next(encoded, None)
                    if key is None or value is None:
                        raise ValueError('Truncated dense OSM PBF tags')
                    if node_tags is None:
                        node_tags = {}
                    node_tags[string(key)] = string(value)
            yield 'node', identity, location(x, y), node_tags
        if next(encoded, None) is not None:
            raise ValueError('Excess dense OSM PBF tags')
        for way in group.ways:
            yield 'way', way.id, list(accumulate(way.refs)), tags(way)
        for rel in group.relations:
            members = [(MEMBER_TYPES[k], ref, string(role)) for k, ref, role in
                       zip(rel.types, accumulate(rel.memids), rel.roles_sid, strict=True)]
            yield 'relation', rel.id, members, tags(rel)


def records(filepath, on_read=None):
    with open(filepath, 'rb') as stream:
        try:
            yield from blocks(stream, on_read)
        except (DecodeError, zlib.error, UnicodeError, IndexError, ValueError) as exc:
            raise ValueError(f'Cannot read OSM PBF: {exc}') from exc
