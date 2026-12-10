"""Regional import regressions through Blender's operator and the regional planner."""
import importlib
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from types import SimpleNamespace

import bpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_support import arguments, enable, meshes, real_fixture, reset, run
from release_target import PACKAGE

args = arguments()
enable(args)
geo = importlib.import_module(PACKAGE + '.app.geofabrik')
runtime = importlib.import_module(PACKAGE + '.app.osm_import')
pbf = importlib.import_module(PACKAGE + '.parse.osm.pbf')
schema = importlib.import_module(pbf.__name__ + '.osmformat_pb2')
selection = importlib.import_module(PACKAGE + '.parse.osm.selection')
worker = importlib.import_module(PACKAGE + '.downloads.worker')


def rectangle(w, s, e, n):
    return [[w,s], [e,s], [e,n], [w,n], [w,s]]


def region(identity, *polygons):
    url = 'https://download.geofabrik.de/' + identity + '-latest.osm.pbf'
    return dict(properties=dict(id=identity, urls=dict(pbf=url)),
                geometry=dict(type='MultiPolygon', coordinates=polygons))


def catalog(*features):
    return json.dumps(dict(type='FeatureCollection', features=features)).encode()


def frame(kind, value):
    body = pbf.Blob(raw=value.SerializeToString()).SerializeToString()
    header = pbf.BlobHeader(type=kind, datasize=len(body)).SerializeToString()
    return struct.pack('>I', len(header)) + header + body


def extract(ids, conflicting=False):
    block = schema.PrimitiveBlock()
    block.stringtable.s.extend([b'', b'building', b'yes', b'type', b'multipolygon', b'outer'])
    group = block.primitivegroup.add()
    coords = [(0,0), (20000,0), (20000,20000), (0,20000)]
    for i in ids:
        x, y = coords[i-1]
        group.nodes.add(id=i, lon=x+int(conflicting), lat=y)
    # Both files contain the same way and relation. Neither file alone has
    # every referenced node. Node, way, and relation deliberately share ID 1.
    group.ways.add(id=1, refs=[1,1,1,1,-3])
    group.relations.add(id=1, keys=[1,3], vals=[2,4], roles_sid=[5], memids=[1], types=[1])
    return frame('OSMHeader', schema.HeaderBlock()) + frame('OSMData', block)


def dense_extract(path, stamp, nodes, ways=(), relations=()):
    """Write sorted dense groups, including incomplete cross-file geometries."""
    def delta(values):
        return [v - prior for v, prior in zip(values, [0] + values[:-1])]

    def block():
        value = schema.PrimitiveBlock()
        value.stringtable.s.extend([b'', b'type', b'multipolygon', b'outer', b'building', b'outline'])
        return value

    header = schema.HeaderBlock()
    if stamp is not None:
        header.osmosis_replication_timestamp = stamp
    chunks = [frame('OSMHeader', header)]
    if nodes:
        value = block()
        dense = value.primitivegroup.add().dense
        for column, values in ((dense.id, [n[0] for n in nodes]),
                               (dense.lon, [round(n[1]*1e7) for n in nodes]),
                               (dense.lat, [round(n[2]*1e7) for n in nodes])):
            column.extend(delta(values))
        chunks.append(frame('OSMData', value))
    if ways:
        value = block()
        group = value.primitivegroup.add()
        for identity, refs in ways:
            group.ways.add(id=identity, refs=delta(refs))
        chunks.append(frame('OSMData', value))
    if relations:
        value = block()
        group = value.primitivegroup.add()
        for identity, kind, members in relations:
            group.relations.add(id=identity, keys=[1], vals=[kind],
                                types=[m[0] for m in members], roles_sid=[m[1] for m in members],
                                memids=delta([m[2] for m in members]))
        chunks.append(frame('OSMData', value))
    path.write_bytes(b''.join(chunks))


class RegionalChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=args.artifacts)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        prefs = bpy.context.preferences.addons[PACKAGE].preferences
        previous = prefs.dataDir
        self.addCleanup(setattr, prefs, 'dataDir', previous)
        prefs.dataDir = str(self.root)
        self.cache = self.root / 'osm/geofabrik'
        self.cache.mkdir(parents=True)
        self.west = region('west', [rectangle(-1,-1,.001,1)])
        self.east = region('east', [rectangle(.001,-1,1,1)])
        self.bounds = (.0005,.0005,.0015,.0015)

    def plan(self, features, bounds):
        index = self.cache / 'index.sqlite'
        list(geo.build_index(index, catalog(*features)))
        return [p.name for p, _ in geo.coverage(index, self.cache / 'pbf', bounds)]

    def configure(self, bounds):
        settings = reset(args)
        settings.dataType, settings.osmSource, settings.mode = 'osm', 'extracts', '2D'
        settings.minLon, settings.minLat, settings.maxLon, settings.maxLat = bounds
        settings.buildings = settings.singleObject = True
        for layer in ('water','forests','vegetation','highways','railways'):
            setattr(settings, layer, False)

    def test_exact_coverage(self):
        shell = rectangle(-2,-2,2,2)
        hole = rectangle(-1,-1,1,1)
        island = rectangle(5,5,6,6)
        donut = region('donut', [shell,hole], [island])
        self.assertEqual(self.plan([donut], (5.2,5.2,5.6,5.6)), ['donut.osm.pbf'])
        for bounds in [(-.1,-.1,.1,.1), (2,2,3,3), (0,0,3,3)]:
            with self.assertRaisesRegex(ValueError, 'entire selected area'):
                self.plan([donut], bounds)
        # Parent extends slightly past the child, then a neighboring extract covers
        # that extension. Retain the smaller child in the final download plan.
        child = region('child', [rectangle(0,0,1,1)])
        larger = region('larger', [rectangle(0,0,1.1,1)])
        neighbor = region('neighbor', [rectangle(1,0,3,1)])
        self.assertEqual(self.plan([larger,neighbor,child], (.1,.1,2.1,.9)),
                         ['child.osm.pbf', 'neighbor.osm.pbf'])
        self.assertEqual(set(self.plan([self.west,self.east], self.bounds)),
                         {'west.osm.pbf', 'east.osm.pbf'})
        parent = region('parent', [rectangle(-2,-2,2,2)])
        cache = self.cache / 'pbf'
        cache.mkdir()
        (cache / 'parent.osm.pbf').touch()
        self.assertEqual(self.plan([self.west,self.east,parent], self.bounds), ['parent.osm.pbf'])

    def test_names_and_atomic_index(self):
        self.assertEqual(geo.filename('us/georgia'), 'us_georgia.osm.pbf')
        self.assertEqual(geo.filename('georgia'), 'georgia.osm.pbf')
        self.plan([self.west,self.east], self.bounds)
        for identity in ('../west', 'us_georgia', 'foo\\bar'):
            with self.assertRaises(ValueError):
                self.plan([region(identity, [rectangle(0,0,1,1)])], self.bounds)
        self.assertEqual([p.name for p in self.cache.iterdir()], ['index.sqlite'])

    def test_operator_cold_and_offline_overlap(self):
        data = {'west': extract((1,2,3)), 'east': extract((1,3,4))}
        seen = []
        index_data = catalog(self.west, self.east)

        class Transport:
            def __init__(self, max_requests):
                self.max_requests, self.reply = max_requests, None

            def submit(self, request):
                seen.append(request)
                if request.url == geo.INDEX_URL:
                    result = index_data
                else:
                    content = data[Path(request.url).name.split('-')[0]]
                    if request.method == 'HEAD':
                        result = str(len(content)).encode()
                    else:
                        Path(request.destination).write_bytes(content)
                        result = b''
                self.reply = len(seen), result, None
                return len(seen)

            def poll(self):
                reply, self.reply = self.reply, None
                return reply

            def close(self):
                pass
        for mode in ('cold', 'mixed', 'offline'):
            self.configure(self.bounds)
            if mode == 'mixed':
                (self.cache / 'pbf/west.osm.pbf').unlink()
            transport = Mock(side_effect=AssertionError('cache used network')) if mode == 'offline' else Transport
            with patch.object(runtime, 'DownloadTransport', transport):
                self.assertEqual(bpy.ops.blosm.import_data(), {'FINISHED'})
            self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), 1)
        self.assertEqual([r.method for r in seen], ['GET','HEAD','HEAD','GET','GET','HEAD','GET'])
        self.assertEqual(sorted(p.name for p in (self.cache/'pbf').iterdir()), ['east.osm.pbf','west.osm.pbf'])

    def test_failed_or_cancelled_download_does_not_publish(self):
        self.plan([self.west,self.east], self.bounds)
        for malformed in (False, True):
            self.configure(self.bounds)
            session = runtime.OsmImport(bpy.context)
            steps = session.steps()
            try:
                reply = None
                while True:
                    command = steps.send(reply)
                    reply = None
                    if not isinstance(command, geo.Request):
                        continue
                    if command.method == 'HEAD':
                        reply = b'20'
                    else:
                        Path(command.destination).write_bytes(extract((1,2,3))[:-1])
                        if not malformed:
                            break
            except ValueError as exc:
                self.assertTrue(malformed)
                self.assertIn('Truncated', str(exc))
            finally:
                steps.close()
                session.cancel()
                session.finish(silent=True)
            self.assertEqual(list((self.cache/'pbf').iterdir()), [])

    def test_cancel_during_parse_keeps_completed_extracts(self):
        self.plan([self.west,self.east], self.bounds)
        self.configure(self.bounds)
        session = runtime.OsmImport(bpy.context)
        steps = session.steps()
        reply = None
        try:
            while session.phase != 'Parsing OSM':
                command = steps.send(reply)
                reply = None
                if isinstance(command, geo.Request):
                    if command.method == 'HEAD':
                        reply = b'100'
                    else:
                        Path(command.destination).write_bytes(extract((1,2,3,4)))
        finally:
            steps.close()
            session.cancel()
            session.finish(silent=True)
        self.assertEqual(sorted(p.name for p in (self.cache/'pbf').iterdir()),
                         ['east.osm.pbf','west.osm.pbf'])

    def test_interactive_scheduler_for_regional_cache(self):
        self.plan([self.west,self.east], self.bounds)
        directory = self.cache / 'pbf'
        directory.mkdir()
        (directory/'west.osm.pbf').write_bytes(extract((1,2,3)))
        east = directory/'east.osm.pbf'
        east.write_bytes(extract((1,3,4)))
        ui = Mock(wraps=bpy)
        ui.context, ui.path = bpy.context, bpy.path
        ui.app = SimpleNamespace(background=False, handlers=bpy.app.handlers)
        for progressive, missing in ((False,False), (True,False), (False,True)):
            self.configure(self.bounds)
            bpy.context.scene.blosm.progressiveImport = progressive
            if missing:
                east.unlink()
            with patch.object(runtime, 'bpy', ui), patch.object(runtime.driver, 'start') as start, \
                    patch.object(runtime, 'DownloadTransport', side_effect=AssertionError('unexpected network')):
                self.assertEqual(runtime.import_osm(Mock(), bpy.context), {'FINISHED'})
                if progressive or missing:
                    start.assert_called_once()
                    session = start.call_args.args[0]
                    self.assertEqual(session.job.waiting, missing)
                    session.cancel()
                    session.finish(silent=True)
                else:
                    start.assert_not_called()
                    self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), 1)

    def test_stalled_database_worker_retries_with_new_transport(self):
        self.configure(self.bounds)
        bpy.context.scene.blosm.osmSource = 'server'
        session = runtime.OsmImport(bpy.context)
        ui = Mock(wraps=bpy)
        ui.context, ui.path = bpy.context, bpy.path
        ui.app = SimpleNamespace(background=False, handlers=bpy.app.handlers)
        stalled, replacement = Mock(max_requests=1), Mock(max_requests=1)
        stalled.submit.return_value = 1
        stalled.poll.side_effect = TimeoutError('A download worker remained blocked past its deadline')
        replacement.submit.return_value = 2
        replacement.poll.return_value = None
        def confirm(*_):
            yield runtime.YieldToUI()
        try:
            with patch.object(runtime, 'bpy', ui), patch.object(session, 'confirm', side_effect=confirm) as prompt, \
                    patch.object(runtime, 'DownloadTransport', side_effect=[stalled, replacement]):
                for _ in range(50):
                    session.job.step()
                    if replacement.submit.called or session.job.done:
                        break
                self.assertIsNone(session.job.error)
                prompt.assert_called_once()
                self.assertEqual(prompt.call_args.args[-1], 'Retry with Regional extracts')
                self.assertEqual(prompt.call_args.args[0], 'The database server request timed out.')
                self.assertEqual(prompt.call_args.args[1].splitlines()[-1],
                                 'Blosm may need to download up to 1 GB from geofabrik.de.')
                stalled.close.assert_called_once()
                self.assertEqual(bpy.context.scene.blosm.osmSource, 'extracts')
                self.assertEqual(replacement.submit.call_args.args[0].url, geo.INDEX_URL)
        finally:
            session.cancel()
            session.finish(silent=True)

    def test_cached_retry_yields_for_status_before_blocking(self):
        self.plan([self.west,self.east], self.bounds)
        directory = self.cache / 'pbf'
        directory.mkdir()
        (directory/'west.osm.pbf').write_bytes(extract((1,2,3)))
        (directory/'east.osm.pbf').write_bytes(extract((1,3,4)))
        self.configure(self.bounds)
        bpy.context.scene.blosm.osmSource = 'server'
        session = runtime.OsmImport(bpy.context)
        ui = Mock(wraps=bpy)
        ui.context, ui.path = bpy.context, bpy.path
        ui.app = SimpleNamespace(background=False, handlers=bpy.app.handlers)
        stalled = Mock(max_requests=1)
        stalled.submit.return_value = 1
        stalled.poll.side_effect = TimeoutError('Database timed out')
        def confirm(*_):
            yield runtime.YieldToUI()
        try:
            with patch.object(runtime, 'bpy', ui), patch.object(session, 'confirm', side_effect=confirm) as prompt, \
                    patch.object(runtime, 'DownloadTransport', return_value=stalled), \
                    patch.object(runtime.driver, 'show_blocking_status') as paint:
                for _ in range(50):
                    session.job.step_from_timer()
                    if session.extract_paths or session.job.done:
                        break
                prompt.assert_called_once()
                self.assertEqual(len(session.extract_paths), 2)
                self.assertFalse(session.job.done)
                self.assertEqual(session.blocking_status, 'Importing OSM from regional extracts...')
                paint.assert_not_called()
                session.job.step_from_timer()
                paint.assert_called_once_with('Importing OSM from regional extracts...')
                self.assertTrue(session.job.done)
                self.assertIsNone(session.job.error)
                self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), 1)
        finally:
            session.cancel()
            session.finish(silent=True)

    def test_database_retry_and_cancel(self):
        self.plan([self.west,self.east], self.bounds)
        directory = self.cache / 'pbf'
        directory.mkdir()
        (directory/'west.osm.pbf').write_bytes(extract((1,2,3)))
        (directory/'east.osm.pbf').write_bytes(extract((1,3,4)))
        for accept in (False, True):
            self.configure(self.bounds)
            bpy.context.scene.blosm.osmSource = 'server'
            session = runtime.OsmImport(bpy.context)
            steps = session.steps()
            ui = Mock(wraps=bpy)
            ui.context = bpy.context
            ui.app = SimpleNamespace(background=False, handlers=bpy.app.handlers)
            ui.path = bpy.path
            def confirm(*_):
                yield 'confirmation'
            with patch.object(runtime, 'bpy', ui), patch.object(session, 'confirm', confirm):
                try:
                    while not isinstance(next(steps), geo.Request):
                        pass
                    error = HTTPError('https://example.invalid', 429, 'Busy', {}, io.BytesIO())
                    self.assertEqual(steps.throw(error), 'confirmation')
                    self.assertEqual(bpy.context.scene.blosm.osmSource, 'server')
                    if accept:
                        for command in steps:
                            self.assertNotIsInstance(command, geo.Request)
                        self.assertEqual(bpy.context.scene.blosm.osmSource, 'extracts')
                        self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), 1)
                finally:
                    steps.close()
                    session.cancel()
                    session.finish(silent=True)
        for status, body, expected in [(400,b'too many nodes',True), (400,b'invalid query',False),
                                       (401,b'',False), (503,b'',True)]:
            self.assertEqual(runtime.offer_extracts(HTTPError('',status,'',{},io.BytesIO(body))), expected)

    def test_spatial_merge_across_three_files(self):
        regional = importlib.import_module(pbf.__name__ + '.regional')
        parser = importlib.import_module(PACKAGE + '.parse.osm')
        a, b, c = [self.root / (name+'.pbf') for name in 'abc']
        # The four sides of a ring are in different files. Node 5 moves from
        # east to west in the newest snapshot, making old way 14 cross the box.
        dense_extract(a, 100, [(1,9,19),(2,12,19),(5,14,20.5),(6,15,20.5),(10,60,60)],
                      [(11,[1,2]),(14,[5,6]),(15,[1,999]),(19,[10,10])])
        dense_extract(b, 200, [(3,12,22),(4,9,22),(10,60,60)], [(12,[2,3]),(13,[3,4,1])],
                      [(30,2,[(1,3,11),(1,3,12),(1,3,13)])])
        dense_extract(c, 300, [(5,8,20.5),(7,179,0),(8,-179,0)], [(16,[7,8]),(19,[5,5])],
                      [(31,4,[(2,5,30)])])
        for bounds in [(10,20,11,21), (179.5,-1,180,1), (50,50,51,51)]:
            def select(source):
                return [r for r in selection.ordered_records(source,bounds,merge=True) if r]
            expected = select(parser.snapshot_records((a,b,c),None))
            with patch.object(regional, 'snapshot_records', side_effect=AssertionError('unexpected fallback')):
                for paths in ((a,b,c),(c,b,a)):
                    actual = select(regional.regional_records(paths,bounds,None))
                    self.assertEqual(actual,expected)
            if bounds[0] == 10:
                selected = {(r[0],r[1]) for r in actual if r[-1]}
                self.assertTrue({('way',14),('relation',30),('relation',31)} <= selected)

    def test_spatial_merge_fallback_keeps_cross_file_dependencies(self):
        regional = importlib.import_module(pbf.__name__ + '.regional')
        parser = importlib.import_module(PACKAGE + '.parse.osm')
        a, b = self.root/'dense.pbf', self.root/'mixed.pbf'
        dense_extract(a,None,[(1,0,0)])
        # Ordinary nodes and a mixed primitive group require the general reader.
        b.write_bytes(extract((2,3,4)))
        def selected(source):
            return [r for r in selection.ordered_records(source,self.bounds,merge=True) if r]
        expected = selected(parser.snapshot_records((a,b),None))
        with patch.object(regional, 'snapshot_records', wraps=parser.snapshot_records) as fallback:
            self.assertEqual(selected(regional.regional_records((a,b),self.bounds,None)),expected)
            fallback.assert_called_once()
        self.assertIn(('node',1), [(r[0],r[1]) for r in expected])

    def test_spatial_merge_checks_distant_ambiguous_duplicates(self):
        regional = importlib.import_module(pbf.__name__ + '.regional')
        a, b = self.root/'a.pbf', self.root/'b.pbf'
        for stamp in (200,None):
            for conflict in ('node','way','relation'):
                for path, changed in ((a,False),(b,True)):
                    moved = changed and conflict == 'node'
                    reverse = changed and conflict == 'way'
                    member = changed and conflict == 'relation'
                    dense_extract(path, stamp if path == a else 200, [(1,80+int(moved),20),(2,85,21)],
                                  [(3,[2,1] if reverse else [1,2])],[(4,2,[(1,3,3+int(member))])])
                with patch.object(regional, 'snapshot_records', side_effect=AssertionError('unexpected fallback')):
                    with self.assertRaisesRegex(ValueError,'Conflicting copies of OSM '+conflict):
                        source = regional.regional_records((b,a),self.bounds,None)
                        list(selection.ordered_records(source,self.bounds,merge=True))

    def test_snapshot_merge(self):
        parser = importlib.import_module(PACKAGE + '.parse.osm')
        a, b = self.root/'a.pbf', self.root/'b.pbf'
        def write(path, stamp, moved):
            header = schema.HeaderBlock()
            if stamp is not None:
                header.osmosis_replication_timestamp = stamp
            content = extract((1,2,3,4), conflicting=moved)
            path.write_bytes(frame('OSMHeader',header) + content[len(frame('OSMHeader',schema.HeaderBlock())):])
        write(a, 100, False)
        write(b, 200, True)
        for paths in ((a,b),(b,a)):
            result = list(selection.ordered_records(parser.snapshot_records(paths,None),merge=True))
            self.assertIn(('node',1,(1e-7,0.),None,True), result)
        for stamp in (200,None):
            write(a,stamp,False)
            with self.assertRaisesRegex(ValueError, r'Conflicting copies of OSM node 1.*a.pbf.*b.pbf'):
                list(selection.ordered_records(parser.snapshot_records((b,a),None),merge=True))

    def test_conflicting_duplicates_in_either_order(self):
        a, b = extract((1,2,3)), extract((1,3,4), conflicting=True)
        merged = (r for content in (a, extract((1,3,4))) for r in pbf.blocks(io.BytesIO(content)))
        keys = [(r[0],r[1]) for r in selection.ordered_records(merged, self.bounds, merge=True) if r and r[0]!='bounds']
        self.assertEqual(keys, [('node',1),('node',2),('node',3),('node',4),('way',1),('relation',1)])
        for first, second in [(a,b),(b,a)]:
            records = (r for content in (first,second) for r in pbf.blocks(io.BytesIO(content)))
            with self.assertRaisesRegex(ValueError, 'Conflicting copies of OSM node 1'):
                list(selection.ordered_records(records, self.bounds, merge=True))
        for kind, a, b in [('way',[1,2],[2,1]), ('relation',[('way',1,'outer')],[('way',2,'outer')])]:
            tags = {'type':'multipolygon'}
            with self.assertRaisesRegex(ValueError, f'OSM {kind} 1'):
                list(selection.ordered_records([(kind,1,a,tags),(kind,1,b,tags)], self.bounds, merge=True))

    def test_size_consent_and_partial_cleanup(self):
        list(geo.build_index(self.cache / 'index.sqlite', catalog(self.west)))
        class Session:
            def confirm(self, title, detail, action):
                yield detail
        for response, text in [(b'null', 'unknown'), (b'1200000000', '1.20 GB')]:
            job = geo.acquire(Session(), self.cache, (-.5,0,-.4,.1))
            self.assertIsNone(next(job))
            self.assertEqual(next(job).method, 'HEAD')
            self.assertIn(text, job.send(response))
            request = job.send(None)
            self.assertTrue(request.destination.endswith('.part'))
            Path(request.destination).write_bytes(b'partial')
            job.close()
            self.assertEqual(list((self.cache/'pbf').iterdir()), [])

    def test_worker_stream_size_and_truncation(self):
        path = self.root / 'stream.part'
        path.write_bytes(b'old bytes')
        job = dict(destination=str(path), expected_size=4)
        for data, length, error in [(b'abcd',4,None), (b'abc',4,'Incomplete'), (b'abcde',5,'changed')]:
            response = io.BytesIO(data)
            response.headers = {'Content-Length':str(length)}
            if error:
                with self.assertRaisesRegex(worker.Failure, error):
                    worker.stream_response(response, job, SimpleNamespace(check=lambda: 10))
            else:
                worker.stream_response(response, job, SimpleNamespace(check=lambda: 10))
                self.assertEqual(path.read_bytes(), data)

    def test_andorra_from_cache(self):
        bounds = (1.516,42.498,1.53,42.513)
        self.plan([region('andorra', [rectangle(1,42,2,43)])], bounds)
        directory = self.cache / 'pbf'
        directory.mkdir()
        shutil.copyfile(real_fixture(args, 'andorra'), directory / 'andorra.osm.pbf')
        self.configure(bounds)
        with patch.object(runtime, 'DownloadTransport', side_effect=AssertionError('cached Andorra used network')):
            self.assertEqual(bpy.ops.blosm.import_data(), {'FINISHED'})
        self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), 537)


run(args, RegionalChecks)
