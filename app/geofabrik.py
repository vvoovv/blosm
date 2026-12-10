"""On-demand Geofabrik coverage index and regional extract cache."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.error import HTTPError
import zlib

from ..downloads import Request
from ..parse.osm.selection import validate_bounds

INDEX_URL = 'https://download.geofabrik.de/index-v1.json'
CONFIRM_BYTES = 1_000_000_000


@contextmanager
def temporary_path(directory, suffix):
    fd, name = tempfile.mkstemp(dir=directory, prefix='.blosm-', suffix=suffix)
    os.close(fd)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def filename(identity):
    if not re.fullmatch(r'[a-zA-Z0-9-]+(?:/[a-zA-Z0-9-]+)*', identity):
        raise ValueError('Invalid Geofabrik region ID: ' + identity)
    stem = identity.replace('/', '_')
    if re.fullmatch(r'CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]', stem, re.I):
        stem = '_' + stem
    return stem + '.osm.pbf'


def build_index(path, content):
    with temporary_path(path.parent, '.sqlite') as temp:
        with closing(sqlite3.connect(temp)) as db:
            yield from populate_index(db, content)
        os.replace(temp, path)


def populate_index(db, content):
    db.execute("""CREATE TABLE regions (name TEXT PRIMARY KEY COLLATE NOCASE,
               url TEXT, area REAL, polygons BLOB)""")
    if db.execute("SELECT sqlite_compileoption_used('ENABLE_RTREE')").fetchone()[0]:
        db.execute('CREATE VIRTUAL TABLE coverage USING rtree(region, west, east, south, north)')
    else:
        db.execute('CREATE TABLE coverage(region INTEGER PRIMARY KEY, west REAL, east REAL, south REAL, north REAL)')
    features = json.loads(content)['features']
    for feature in features:
        properties, geometry = feature['properties'], feature['geometry']
        url = properties['urls'].get('pbf')
        if not url or not geometry:
            continue
        if not re.fullmatch(r'https://download\.geofabrik\.de/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.osm\.pbf', url):
            raise ValueError('Invalid Geofabrik PBF URL for ' + properties['id'])
        polygons = geometry['coordinates']
        if geometry['type'] == 'Polygon':
            polygons = [polygons]
        elif geometry['type'] != 'MultiPolygon':
            raise ValueError('Unexpected Geofabrik coverage geometry')
        x, y = zip(*(point for polygon in polygons for ring in polygon for point in ring))
        west, east, south, north = min(x), max(x), min(y), max(y)
        row = db.execute('INSERT INTO regions VALUES (?,?,?,?)', (
            filename(properties['id']), url, (east-west)*(north-south),
            zlib.compress(json.dumps(polygons, separators=(',', ':')).encode())))
        db.execute('INSERT INTO coverage VALUES (?,?,?,?,?)', (row.lastrowid, west, east, south, north))
        yield None
    if not db.execute('SELECT 1 FROM regions LIMIT 1').fetchone():
        raise ValueError('Geofabrik index contains no downloadable regions')
    db.commit()


def coverage(index, directory, bounds):
    from ..lib.pygeos.geom import GeometryFactory
    from ..lib.pygeos.shared import Coordinate
    factory = GeometryFactory()

    def ring(points):
        return factory.createLinearRing([Coordinate(x, y) for x, y in points])

    west, south, east, north = validate_bounds(bounds)
    area = factory.createPolygon(ring([(west, south), (east, south), (east, north),
                                       (west, north), (west, south)]), [])
    remaining = area
    selected = []
    with closing(sqlite3.connect(index)) as db:
        candidates = db.execute("""SELECT name,url FROM coverage JOIN regions ON regions.rowid=region
                WHERE west < ? AND east > ? AND south < ? AND north > ? ORDER BY area, name""",
                (east, west, north, south)).fetchall()
        candidates.sort(key=lambda row: not (directory / row[0]).is_file())
        for name, url in candidates:
            raw, = db.execute('SELECT polygons FROM regions WHERE name=?', (name,)).fetchone()
            shape = factory.createMultiPolygon([
                factory.createPolygon(ring(shell), [ring(hole) for hole in holes])
                for shell, *holes in json.loads(zlib.decompress(raw))])
            if shape.covers(area):
                return [(directory / name, url)]
            if shape.covers(remaining):
                selected.append((directory / name, url, shape))
                break
            if shape.intersects(remaining) and not shape.touches(remaining):
                remaining = remaining.difference(shape)
                selected.append((directory / name, url, shape))
                if remaining.is_empty:
                    break
        else:
            raise ValueError('Geofabrik extracts do not cover the entire selected area.')
    # Try removing the larger, later choices first. A parent can initially add
    # coverage that a neighboring extract supplies later in the same plan.
    for candidate in reversed(selected.copy()):
        remaining = area
        for other in selected:
            if other is candidate:
                continue
            if other[2].covers(remaining):
                selected.remove(candidate)
                break
            remaining = remaining.difference(other[2])
            if remaining.is_empty:
                selected.remove(candidate)
                break
    return [(path, url) for path, url, _ in selected]


def check_download(path):
    """Check PBF framing without decoding every node before cache publication."""
    from ..parse.osm.pbf import BlobHeader, MAX_HEADER, MAX_BLOB, message, read_exact
    size = path.stat().st_size
    with path.open('rb') as stream:
        first = True
        while stream.tell() < size:
            length = int.from_bytes(read_exact(stream, 4), 'big')
            if not 0 < length < MAX_HEADER:
                raise ValueError('Invalid OSM PBF header size')
            header = message(BlobHeader, read_exact(stream, length))
            if first and header.type != 'OSMHeader':
                raise ValueError('Missing OSM PBF header')
            first = False
            if not 0 < header.datasize < MAX_BLOB or stream.tell() + header.datasize > size:
                raise ValueError('Truncated or invalid OSM PBF block')
            stream.seek(header.datasize, 1)
        if first:
            raise ValueError('Empty OSM PBF file')


def acquire(session, root, bounds):
    validate_bounds(bounds)
    directory = root / 'pbf'
    directory.mkdir(parents=True, exist_ok=True)
    index = root / 'index.sqlite'
    if not index.exists():
        session.phase = 'Downloading Geofabrik index'
        content = yield Request(INDEX_URL, decode_gzip=True)
        session.phase = 'Building regional extract index'
        yield from build_index(index, content)
        del content
    session.phase = 'Finding regional extracts'
    yield None
    extracts = coverage(index, directory, bounds)
    missing = []
    for path, url in extracts:
        if path.is_file():
            continue
        session.phase = 'Checking download size for ' + path.name
        try:
            size = json.loads((yield Request(url, method='HEAD')))
        except HTTPError as exc:
            if exc.code not in (405, 501):
                raise
            size = None
        missing.append((path, url, size))
    if missing:
        unknown = any(size is None for _, _, size in missing)
        total = sum(size or 0 for _, _, size in missing)
        if unknown or total > CONFIRM_BYTES:
            estimate = 'Total download size is unknown.' if unknown else 'Total download: %.2f GB.' % (total / 1e9)
            noun = 'extract' if len(missing) == 1 else 'extracts'
            yield from session.confirm(f'Download {len(missing)} regional {noun}?', estimate, 'Download extracts')
        for i, (path, url, size) in enumerate(missing, 1):
            session.phase = 'Downloading %s (%d/%d)' % (path.name, i, len(missing))
            with temporary_path(directory, '.part') as part:
                session.transfer = part, size
                try:
                    yield Request(url, destination=str(part), expected_size=size, timeout=3600.)
                finally:
                    session.transfer = None
                check_download(part)
                os.replace(part, path)
    return tuple(path for path, _ in extracts)
