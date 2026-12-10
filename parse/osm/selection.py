"""Stage a snapshot on disk so references can precede their geometry in the extract."""
from contextlib import closing
from collections import defaultdict
import json
import sqlite3

def validate_bounds(bounds):
    west, south, east, north = bounds
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError('Select a WGS84 extent with west < east and south < north. '
                         'Split selections that cross the antimeridian.')
    return bounds


def inside(point, bounds):
    x, y = point
    west, south, east, north = bounds
    return west <= x <= east and south <= y <= north


def segment_hits(a, b, bounds):
    """Intersect the segment's parameter interval with each closed axis interval."""
    lo, hi = 0., 1.
    for start, end, lower, upper in zip(a, b, bounds[:2], bounds[2:]):
        if max(start, end) < lower or min(start, end) > upper:
            return False
        if start != end:
            t0, t1 = (lower-start)/(end-start), (upper-start)/(end-start)
            lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
            if hi < lo:
                return False
    return True


def way_position(db, refs, bounds):
    """Return boundary contact and ray-crossing parity at the southwest corner.

    Parity is additive modulo two, including when a relation ring spans ways.
    """
    west, south = bounds[:2]
    previous = None
    crossed = odd = False
    for ref in refs:
        point = db.execute('SELECT x,y FROM nodes WHERE id=?', (ref,)).fetchone()
        if point is None:
            return False, False, False
        if previous is not None:
            x, y = point
            px, py = previous
            # Across the date line the short segment has a copy at each
            # end of the longitude range. Use a vertical ray for containment.
            if abs(x - px) > 180:
                shifts = (0, -360) if x < px else (0, 360)
                x += 360 if x < px else -360
            else:
                shifts = (0,)
            for shift in shifts:
                x0, x1 = px + shift, x + shift
                if not crossed and segment_hits((x0, py), (x1, y), bounds):
                    crossed = True
                if (x0 > west) != (x1 > west) and py + (west-x0)*(y-py)/(x1-x0) < south:
                    odd = not odd
        previous = point
    return crossed, odd, True


def filled(tags):
    if not tags or tags.get('area') == 'no':
        return False
    return (tags.get('area') == 'yes' or
            any(key in tags for key in ('building', 'building:part', 'landuse', 'amenity', 'leisure')) or
            tags.get('natural') in ('water', 'wood', 'scrub', 'wetland', 'grassland', 'heath') or
            tags.get('waterway') == 'riverbank')


def stage(db, records, bounds, merge):
    db.executescript("""
        CREATE TABLE nodes(id PRIMARY KEY, x REAL, y REAL, tags TEXT, hit INTEGER, needed INTEGER) WITHOUT ROWID;
        CREATE TABLE ways(id PRIMARY KEY, refs TEXT, tags TEXT, hit INTEGER, needed INTEGER,
                          crossed INTEGER, odd INTEGER, first, last) WITHOUT ROWID;
        CREATE TABLE relations(id PRIMARY KEY, members TEXT, tags TEXT) WITHOUT ROWID;
    """)
    fields = {'node': 'id,x,y,tags,hit,needed', 'way': 'id,refs,tags', 'relation': 'id,members,tags'}
    sources = [(None, None)]
    source = 0
    inserts, lookups = {}, {}
    for kind, columns in fields.items():
        if merge:
            db.execute(f'ALTER TABLE {kind}s ADD COLUMN source INTEGER')
            columns += ',source'
        placeholders = ','.join('?' for _ in columns.split(','))
        inserts[kind] = f'INSERT INTO {kind}s({columns}) VALUES ({placeholders})'
        if merge:
            inserts[kind] += ' ON CONFLICT(id) DO NOTHING'
            lookups[kind] = f'SELECT {columns} FROM {kind}s WHERE id=?'
    for i, record in enumerate(records):
        if record is None or i % 1024 == 0:
            yield None
        if record is None:
            continue
        kind, identity, data, tags = record
        if kind == 'snapshot':
            source = len(sources)
            sources.append((identity, data))
            continue
        encoded = json.dumps(tags, sort_keys=merge) if tags else None
        if kind == 'node':
            hit = bounds is None or inside(data, bounds)
            values = (identity, *data, encoded, hit, hit)
        elif kind == 'way':
            values = (identity, json.dumps(data), encoded)
        elif kind == 'relation':
            if not merge and bounds is not None and not (tags and tags.get('type') in ('multipolygon', 'boundary', 'building')):
                continue
            values = (identity, json.dumps(data), encoded)
        else:
            if kind == 'bounds' and bounds is None:
                yield (*record, True)
            continue

        if merge:
            values += (source,)
        if not db.execute(inserts[kind], values).rowcount:
            previous = db.execute(lookups[kind], (identity,)).fetchone()
            if previous[:-1] != values[:-1]:
                old_path, old_date = sources[previous[-1]]
                path, date = sources[source]
                if old_date is not None and date is not None and old_date > date:
                    continue
                files = f' in {old_path} and {path}' if path is not None else ''
                raise ValueError(f'Conflicting copies of OSM {kind} {identity}{files}. '
                                 'Refresh the regional extracts together and retry.')

    if merge and bounds is not None:
        db.execute("""DELETE FROM relations WHERE coalesce(json_extract(tags, '$.type'), '')
                      NOT IN ('multipolygon', 'boundary', 'building')""")


def counted_rows(db, columns, table, progress, label, interval, order=''):
    if progress:
        total, = db.execute('SELECT count(*) FROM ' + table).fetchone()
        progress(label, 0, total)
    for i, row in enumerate(db.execute(f'SELECT {columns} FROM {table}' + order)):
        yield i, row
        if progress and ((i+1) % interval == 0 or i+1 == total):
            progress(label, i+1, total)


def select_ways(db, bounds, progress):
    for i, (identity, encoded, tags) in counted_rows(
            db, 'id,refs,tags', 'ways', progress, 'Filtering ways', 128):
        refs = json.loads(encoded)
        crossed, odd, complete = way_position(db, refs, bounds)
        first = refs[0] if refs and complete else None
        last = refs[-1] if refs and complete else None
        hit = crossed or (odd and first == last and filled(json.loads(tags) if tags else None))
        db.execute('UPDATE ways SET hit=?,needed=?,crossed=?,odd=?,first=?,last=? WHERE id=?',
                   (hit, hit, crossed, odd, first, last, identity))
        if i % 128 == 0:
            yield None


def select_relations(db, progress):
    selected = set()
    parents = defaultdict(list)
    for i, (identity, encoded, tags) in counted_rows(
            db, 'id,members,tags', 'relations', progress, 'Filtering relations', 128):
        building = json.loads(tags)['type'] == 'building'
        endpoints = set()
        touched = odd = missing = False
        for kind, ref, role in json.loads(encoded):
            if building and role not in ('outline', 'part'):
                continue
            if building and kind == 'relation':
                parents[ref].append(identity)
            if kind != 'way' or (not building and role not in ('outer', 'inner', '')):
                continue
            way = db.execute('SELECT hit,crossed,odd,first,last FROM ways WHERE id=?', (ref,)).fetchone()
            if not way or way[3] is None:
                missing = True
                continue
            hit, crossed, parity, first, last = way
            touched |= bool(crossed or (building and hit))
            odd ^= bool(parity)
            endpoints.symmetric_difference_update([first])
            endpoints.symmetric_difference_update([last])
        if touched or (odd and not endpoints and not missing):
            selected.add(identity)
        if i % 128 == 0:
            yield None

    if progress:
        progress('Resolving relation members', 0, 0)
    pending = list(selected)
    while pending:
        for parent in parents.get(pending.pop(), ()):
            if parent not in selected:
                selected.add(parent)
                pending.append(parent)
    # Retain complete member geometries, including remote parts of selected buildings.
    pending = list(selected)
    while pending:
        identity = pending.pop()
        row = db.execute('SELECT members,tags FROM relations WHERE id=?', (identity,)).fetchone()
        if row:
            building = json.loads(row[1])['type'] == 'building'
            for kind, ref, role in json.loads(row[0]):
                if kind == 'way':
                    if building and role in ('outline', 'part'):
                        db.execute('UPDATE ways SET hit=1,needed=1 WHERE id=?', (ref,))
                    else:
                        db.execute('UPDATE ways SET needed=1 WHERE id=?', (ref,))
                elif kind == 'node':
                    db.execute('UPDATE nodes SET needed=1 WHERE id=?', (ref,))
                elif kind == 'relation' and ref not in selected:
                    selected.add(ref)
                    pending.append(ref)
        yield None
    return selected


def ordered_records(records, bounds=None, *, merge=False, progress=None):
    """Yield nodes, ways and relations, plus periodic checkpoints for cancellation."""
    if bounds is not None:
        validate_bounds(bounds)
        yield 'bounds', None, bounds, None, True
    # An unnamed temporary SQLite file is private to this import. SQLite removes
    # it when the generator completes, fails or is closed by the import scheduler.
    with closing(sqlite3.connect('')) as db:
        yield from stage(db, records, bounds, merge)
        relations = set()
        if bounds is not None:
            yield from select_ways(db, bounds, progress)
            relations = yield from select_relations(db, progress)
            for i, (refs,) in counted_rows(
                    db, 'refs', 'ways WHERE needed=1', progress, 'Resolving way nodes', 128):
                db.executemany('UPDATE nodes SET needed=1 WHERE id=?', ((r,) for r in json.loads(refs)))
                if i % 128 == 0:
                    yield None
        where = '' if bounds is None else ' WHERE needed=1'
        # XML identifiers are strings. Emit both formats in numeric OSM ID order
        # so Blender constructs and tessellates geometry in the same sequence.
        order = ' ORDER BY CAST(id AS INTEGER), id' if bounds is not None else ''
        for i, (identity, x, y, tags, hit) in counted_rows(
                db, 'id,x,y,tags,hit', 'nodes' + where, progress, 'Loading nodes', 1024, order):
            yield 'node', identity, (x,y), json.loads(tags) if tags else None, bool(hit)
            if i % 1024 == 0:
                yield None
        for i, (identity, refs, tags, hit) in counted_rows(
                db, 'id,refs,tags,hit', 'ways' + where, progress, 'Loading ways', 128, order):
            yield 'way', identity, json.loads(refs), json.loads(tags) if tags else None, bounds is None or hit
            if i % 128 == 0:
                yield None
        for i, (identity, members, tags) in counted_rows(
                db, 'id,members,tags', 'relations', progress, 'Loading relations', 128, order):
            if bounds is None or identity in relations:
                yield 'relation', identity, json.loads(members), json.loads(tags) if tags else None, True
            if i % 128 == 0:
                yield None
