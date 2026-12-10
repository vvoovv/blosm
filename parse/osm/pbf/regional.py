"""Spatial selection across ordered dense extracts, in snapshot priority order."""
from contextlib import ExitStack
from itertools import chain
from os import fstat

import numpy as np

from .. import ordered_snapshots, snapshot_records
from ..selection import validate_bounds
from .filtered import (DecodeError, Index, PrimitiveBlock, SPATIAL, UseGeneralReader,
                       geometry_blocks, materialize, message, primitives, project_dense,
                       project_ways, select_dependencies)


class Extract:
    def __init__(self, path, stamp, resources):
        self.path = path
        self.stamp = stamp
        self.stream = resources.enter_context(open(path, 'rb'))
        self.size = fstat(self.stream.fileno()).st_size
        self.nodes = Index(resources)
        self.ways = Index(resources)

    def read_nodes(self, bounds, progress):
        self.remaining = geometry_blocks(self.stream, bounds, progress)
        for block in self.remaining:
            if block is None:
                yield None
                continue
            kind, data, frame = block
            if kind != 'node':
                self.remaining = chain((block,), self.remaining)
                break
            self.nodes.append(*project_dense(data, bounds), frame)
        self.nodes.seal()


def combine(indexes, stamps, resources, progress, label):
    """Merge sorted ID runs in bounded chunks. First copy wins in each run.

    Keep the IDs that still need full record comparison (including tags) in
    the exact merger, even when they are outside the requested rectangle.
    """
    merged = Index(resources)
    check = []
    # Assign equal timestamps equal integers for the vectorized comparison.
    groups = {stamp: i for i, stamp in enumerate(dict.fromkeys(stamps))}
    dates = np.array([groups[stamp] for stamp in stamps])
    unknown = np.array([stamp is None for stamp in stamps])
    starts = [0] * len(indexes)
    total = sum(len(index.ids) for index in indexes)
    while True:
        limits = [index.ids[min(start + 65536, len(index.ids)) - 1]
                  for index, start in zip(indexes, starts) if start < len(index.ids)]
        if not limits:
            break
        limit = min(limits)
        ends = [int(np.searchsorted(index.ids, limit, side='right')) for index in indexes]
        chunks = [slice(a, b) for a, b in zip(starts, ends)]
        ids = np.concatenate([index.ids[chunk] for index, chunk in zip(indexes, chunks)])
        codes = np.concatenate([index.codes[chunk] for index, chunk in zip(indexes, chunks)])
        unique, first, inverse, counts = np.unique(ids, return_index=True, return_inverse=True,
                                                   return_counts=True)
        merged.append(unique, codes[first], None)
        if np.any(counts > 1):
            # Test only duplicate positions. One higher-priority known date
            # settles all older copies, exactly as in selection.stage().
            duplicates = np.flatnonzero(counts[inverse] > 1)
            boundaries = np.cumsum(np.subtract(ends, starts))
            owner = np.searchsorted(boundaries, duplicates, side='right')
            winner = np.searchsorted(boundaries, first[inverse[duplicates]], side='right')
            verify = (owner != winner) & (unknown[winner] | (dates[winner] == dates[owner]))
            if verify.any():
                check.append(np.unique(ids[duplicates[verify]]))
        starts = ends
        if progress:
            progress(label, sum(ends), total)
        yield None
    merged.seal()
    return merged, np.concatenate(check) if check else np.empty(0, np.int64)


def read_geometry(extracts, nodes):
    relations = {}
    relation_sources = {}
    for source in extracts:
        for block in source.remaining:
            if block is None:
                yield None
                continue
            kind, data, frame = block
            if kind == 'way':
                source.ways.append(*project_ways(data, nodes, allow_missing=True), frame)
            elif kind == 'relation':
                for record in primitives(message(PrimitiveBlock, data)):
                    identity = record[1]
                    previous = relation_sources.get(identity)
                    if previous is None:
                        relation_sources[identity] = source
                        relations[identity] = record
                    elif (previous.stamp is None or previous.stamp == source.stamp) and relations[identity] != record:
                        raise ValueError(f'Conflicting copies of OSM relation {identity} in '
                                         f'{previous.path} and {source.path}. '
                                         'Refresh the regional extracts together and retry.')
            else:
                raise UseGeneralReader
        source.ways.seal()
    return {identity: r for identity, r in relations.items()
            if r[3] and r[3].get('type') in ('multipolygon', 'boundary', 'building')}


def candidate_mask(local, joined):
    """Locate shortlisted IDs in this file without expanding the whole selection."""
    mask = np.zeros(len(local.ids), dtype=bool)
    for start in range(0, len(joined.ids), 262144):
        rows = slice(start, start + 262144)
        keep = (joined.codes[rows] & SPATIAL) == 0
        if keep.any():
            mask[local.locate(joined.ids[rows][keep])] = True
        yield None
    return mask


def prefilter(snapshots, bounds, progress):
    with ExitStack() as resources:
        extracts = [Extract(path, stamp, resources) for path, stamp in snapshots.items()]
        stamps = list(snapshots.values())
        total = sum(source.size for source in extracts)

        completed = 0

        def file_progress():
            previous = 0

            def update(label, position, size):
                nonlocal previous, completed
                completed += position - previous
                previous = position
                progress(label, completed, total)
            return update

        try:
            for source in extracts:
                yield from source.read_nodes(bounds, file_progress() if progress else None)
            nodes, check_nodes = yield from combine([s.nodes for s in extracts], stamps, resources,
                                                    progress, 'Indexing regional nodes')
            supported = yield from read_geometry(extracts, nodes)
            ways, check_ways = yield from combine([s.ways for s in extracts], stamps, resources,
                                                  progress, 'Indexing regional ways')
        except (UseGeneralReader, IndexError, DecodeError, OverflowError, TypeError):
            # No records have been emitted. Restart the entire merge so
            # unusual files can still supply geometry to their neighbors.
            return False
        if progress:
            progress('Finding regional features', 0, 0)
        selected = yield from select_dependencies(supported, ways, nodes)
        for identity in selected:
            yield supported[identity]
        ways.codes[ways.locate(check_ways)] = 0
        for source in extracts:
            yield 'snapshot', source.path, source.stamp, None
            mask = yield from candidate_mask(source.ways, ways)
            for record in materialize(source.stream, source.ways, mask, progress, nodes=False):
                if record is not None:
                    nodes.codes[nodes.locate(record[2])] = 0
                yield record
        nodes.codes[nodes.locate(check_nodes)] = 0
        for source in extracts:
            yield 'snapshot', source.path, source.stamp, None
            mask = yield from candidate_mask(source.nodes, nodes)
            yield from materialize(source.stream, source.nodes, mask, progress, nodes=True)
        return True


def regional_records(paths, bounds, progress):
    validate_bounds(bounds)
    if not (yield from prefilter(ordered_snapshots(paths), bounds, progress)):
        yield from snapshot_records(paths, progress)
