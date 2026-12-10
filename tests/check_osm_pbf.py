"""Offline PBF regressions. Run in Blender with the standard release test arguments."""
from pathlib import Path
import hashlib
import importlib
import sqlite3
import struct
import sys
import unittest
from unittest.mock import patch

import bpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_support import arguments, enable, meshes, real_fixture, reset, run
from release_target import PACKAGE

args = arguments()
enable(args)
ambient_protobuf = {k:v for k,v in sys.modules.items() if k.startswith('google.protobuf')}
pbf = importlib.import_module(PACKAGE + '.parse.osm.pbf')
selection = importlib.import_module(PACKAGE + '.parse.osm.selection')
schema = importlib.import_module(pbf.__name__ + '.osmformat_pb2')
runtime = importlib.import_module(PACKAGE + '.app.osm_import')
andorra = real_fixture(args, 'andorra')


def frame(kind, message):
    body = pbf.Blob(raw=message.SerializeToString()).SerializeToString()
    header = pbf.BlobHeader(type=kind,datasize=len(body)).SerializeToString()
    return struct.pack('>I',len(header)) + header + body


class PbfChecks(unittest.TestCase):
    def test_success_message(self):
        self.assertEqual(runtime.result_message(dict(outcome='success', committed=3, errors=[])),
                         'OSM import completed successfully.')

    def test_stage_progress_for_xml_and_multiple_pbfs(self):
        parser = importlib.import_module(PACKAGE + '.parse.osm')
        path = args.artifacts / 'progress.osm'
        path.write_text('<osm>' + ' ' * 20000 + '<node id="1" lat="0" lon="0"/></osm>')
        block = schema.PrimitiveBlock()
        block.stringtable.s.append(b'')
        block.primitivegroup.add().nodes.add(id=1, lat=0, lon=0)
        data = frame('OSMHeader', schema.HeaderBlock()) + frame('OSMData', block)
        first, second = [args.artifacts / (name + '.osm.pbf') for name in ('first','second')]
        first.write_bytes(data)
        second.write_bytes(data + frame('OSMData', block))
        for paths, reader in [((path,), parser.xml.records), ((first,second), pbf.records)]:
            updates = []
            def progress(label, done, total):
                updates.append((label, done, total))
            records = parser.source_records(paths, reader, progress)
            list(selection.ordered_records(records, (-1,-1,1,1), merge=True, progress=progress))
            positions = [done for label, done, total in updates if label == 'Reading OSM']
            size = sum(file.stat().st_size for file in paths)
            self.assertEqual(positions, sorted(positions))
            self.assertEqual((positions[0], positions[-1]), (0, size))
            self.assertTrue(any(0 < pos < size for pos in positions))
            self.assertTrue(all(total == size for label, done, total in updates if label == 'Reading OSM'))
            self.assertIn(('Loading nodes', 1, 1), updates)

    def test_dense_spatial_prefilter(self):
        filtered = importlib.import_module(pbf.__name__ + '.filtered')
        path = args.artifacts / 'dense-spatial.osm.pbf'
        target = (10., 20., 11., 21.)
        # Split outer ring surrounds the box, with all four edges outside.
        # A separate road crosses the selection, and a remote building part is
        # retained through a nested relation. Nodes 11 and 12 span the date line.
        coords = [(9,19),(12,19),(12,22),(9,22),(8,20.5),(13,20.5),
                  (11,21),(40,40),(41,41),(42,40),(179,0),(-179,0),(50,50),
                  (9.5,19.5),(11.5,19.5),(11.5,21.5),(9.5,21.5)]
        def delta(values):
            return [value-previous for value,previous in zip(values, [0]+values[:-1])]
        strings = [b'',b'building',b'yes',b'type',b'multipolygon',b'outer',
                   b'part',b'outline',b'name',b'Point',b'inner']
        def block():
            value = schema.PrimitiveBlock()
            value.stringtable.s.extend(strings)
            return value
        ns, ws, rs = block(), block(), block()
        dense = ns.primitivegroup.add().dense
        dense.id.extend([1]*len(coords))
        dense.lon.extend(delta([round(x*1e7) for x,y in coords]))
        dense.lat.extend(delta([round(y*1e7) for x,y in coords]))
        for i in range(len(coords)):
            dense.keys_vals.extend([8,9 if i else 0,0])
        group = ws.primitivegroup.add()
        for i, refs in enumerate(([1,2],[2,3],[3,4],[4,1],[5,6],[8,9,10,8],[11,12],[12,13],[14,15,16,17,14])):
            group.ways.add(id=20+i, refs=delta(refs), keys=[1],vals=[2])
        group = rs.primitivegroup.add()
        group.relations.add(id=100,keys=[3,1],vals=[4,2],roles_sid=[5]*4,
                            memids=[20,1,1,1],types=[1]*4)
        group.relations.add(id=101,keys=[3],vals=[1],roles_sid=[7,6],memids=[100,-75],types=[2,1])
        group.relations.add(id=102,keys=[3],vals=[4],roles_sid=[5]*4+[10],
                            memids=[20,1,1,1,5],types=[1]*5)
        header = frame('OSMHeader', schema.HeaderBlock())
        def check(bounds):
            def selected(source):
                return [r for r in selection.ordered_records(source, bounds) if r is not None]
            reference = selected(pbf.records(path))
            self.assertEqual(selected(filtered.filtered_records(path,bounds,None)), reference)
        path.write_bytes(header + b''.join(frame('OSMData',b) for b in (ns,ws,rs)))
        with patch.object(filtered,'records',side_effect=AssertionError('unexpected fallback')):
            for bounds in (target,(179.4,-1,180,1),(-180,-1,-179.4,1),(-1,-1,1,1),
                           (10.5,20.5,11,21),(80,70,81,71),(-180,-90,180,90)):
                check(bounds)
        ws.primitivegroup[0].ways.add(id=29,refs=[1,500])
        path.write_bytes(header + b''.join(frame('OSMData',b) for b in (ns,ws,rs)))
        check(target)
        # Reordered data and non-default coordinates must still load correctly.
        ns.lon_offset = 100
        path.write_bytes(header + b''.join(frame('OSMData',b) for b in (ws,ns,rs)))
        check(target)

    def test_andorra_spatial_prefilter_matches_all_selected_records(self):
        filtered = importlib.import_module(pbf.__name__ + '.filtered')
        bounds = (1.516,42.498,1.53,42.513)
        def selected(source):
            return [r for r in selection.ordered_records(source,bounds) if r is not None]
        expected = selected(pbf.records(andorra))
        with patch.object(filtered,'records',side_effect=AssertionError('unexpected fallback')):
            updates = []
            def progress(stage, done, total):
                if stage in ('Reading nodes', 'Reading ways', 'Reading relations'):
                    updates.append((stage, done, total))
            self.assertEqual(selected(filtered.filtered_records(andorra,bounds,progress)),expected)
            self.assertEqual(list(dict.fromkeys(stage for stage, _, _ in updates)),
                             ['Reading nodes', 'Reading ways', 'Reading relations'])
            positions = [done for _, done, _ in updates]
            self.assertEqual(positions, sorted(positions))
            self.assertEqual(positions[-1], andorra.stat().st_size)
            self.assertTrue(all(total == positions[-1] for _, _, total in updates))

    def test_andorra_matches_reference_xml(self):
        # Reference digest from the matching XML snapshot, including all member
        # roles, node coordinates, ordered refs and tags, independent of metadata.
        digest = hashlib.sha256()
        counts = dict(n=0, w=0, r=0)
        for record in pbf.records(andorra):
            if record is None or record[0] == 'bounds':
                continue
            kind, identity, data, tags = record
            kind = kind[0]
            counts[kind] += 1
            if kind == 'n':
                data = tuple(round(coord * 1e9) for coord in data)
            elif kind == 'r':
                data = tuple((t[0], ref, role) for t, ref, role in data)
            else:
                data = tuple(data)
            primitive = kind, identity, data, sorted((tags or {}).items())
            digest.update((repr(primitive) + '\n').encode())
        self.assertEqual(counts, dict(n=501795, w=26822, r=814))
        self.assertEqual(digest.hexdigest(), '138801330cfc746787516628b73f54444600154622c816b66b5c8e37ce0644b6')

    def test_andorra_filtered_operator(self):
        settings = reset(args)
        settings.dataType, settings.osmSource, settings.mode = 'osm', 'file', '2D'
        settings.osmFilepath = str(andorra)
        settings.coordinatesAsFilter = True
        settings.minLon, settings.minLat = 1.516, 42.498
        settings.maxLon, settings.maxLat = 1.53, 42.513
        settings.buildings = True
        settings.singleObject = True
        for layer in ('water', 'forests', 'vegetation', 'highways', 'railways'):
            setattr(settings, layer, False)
        with patch.object(runtime, 'DownloadTransport', side_effect=AssertionError('PBF accessed the network')):
            self.assertEqual(bpy.ops.blosm.import_data(), {'FINISHED'})
        face_count = sum(len(obj.data.polygons) for obj in meshes())
        print('Andorra filtered building faces:', face_count, flush=True)
        self.assertEqual(face_count, 537)
        self.assertAlmostEqual(bpy.context.scene['lat'], (settings.minLat+settings.maxLat)/2)
        self.assertAlmostEqual(bpy.context.scene['lon'], (settings.minLon+settings.maxLon)/2)

    def test_andorra_whole_file(self):
        settings = reset(args)
        settings.dataType, settings.osmSource, settings.mode = 'osm', 'file', '2D'
        settings.osmFilepath = str(andorra)
        self.assertFalse(settings.coordinatesAsFilter)
        settings.buildings = settings.singleObject = True
        for layer in ('water', 'forests', 'vegetation', 'highways', 'railways'):
            setattr(settings, layer, False)
        with patch.object(runtime, 'DownloadTransport', side_effect=AssertionError('PBF accessed the network')):
            self.assertEqual(bpy.ops.blosm.import_data(), {'FINISHED'})
        self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), 7604)

    def test_private_runtime(self):
        backend = importlib.import_module(PACKAGE + '.lib.protobuf.internal.api_implementation')
        self.assertEqual(backend.Type(), 'python')
        self.assertEqual(ambient_protobuf, {k:v for k,v in sys.modules.items() if k.startswith('google.protobuf')})

    def test_cancel_discards_working_index(self):
        db = sqlite3.connect('')
        with patch.object(selection.sqlite3, 'connect', return_value=db):
            reader = selection.ordered_records(pbf.records(andorra))
            next(reader)
            reader.close()
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute('SELECT 1')

    def test_dateline_way(self):
        data = [('node',1,(179,0),None), ('node',2,(-179,0),None),
                ('way',3,[1,2],{'highway':'primary'})]
        for west, east, hits in ((-1,1,False), (-180,-179.5,True), (179.5,180,True)):
            rows = list(selection.ordered_records(data, (west,-1,east,1)))
            self.assertEqual(any(r and r[0]=='way' for r in rows), hits)

    def test_reference_geometry(self):
        # The selection is inside the hole of a two-way outer ring and a closed
        # inner ring. A second multipolygon shares the outer but has no hole.
        points = {1:(-3,-3), 2:(3,-3), 3:(3,3), 4:(-3,3),
                  5:(-2,-2), 6:(2,-2), 7:(2,2), 8:(-2,2),
                  9:(-5,0), 10:(5,0), 11:(0,0), 12:(9,9)}
        ways = {20:[1,2,3],21:[3,4,1],22:[5,6,7,8,5],23:[9,10],24:[1,2,3,4,1]}
        members = [('way',20,'outer'),('way',21,'outer')]
        data = [('relation',30,members+[('way',22,'inner')],{'type':'multipolygon'}),
                ('relation',31,members,{'type':'multipolygon'})]
        data += [('way',k,v,{'building':'yes'} if k == 24 else None) for k,v in ways.items()]
        data += [('node',k,v,{'name':str(k)}) for k,v in points.items()]
        selected = [r for r in selection.ordered_records(data, (-1,-1,1,1)) if r]
        ids = {kind:{r[1] for r in selected if r[0]==kind} for kind in ('node','way','relation')}
        self.assertEqual(ids['relation'], {31})
        self.assertEqual(ids['way'], {20,21,23,24})
        self.assertEqual(ids['node'], {1,2,3,4,9,10,11})
        self.assertEqual({r[1] for r in selected if r[0]=='node' and r[4]}, {11})

    def test_progressive_filtered_import_keeps_scene_origin(self):
        block = schema.PrimitiveBlock()
        block.stringtable.s.extend([b'', b'building', b'yes'])
        # A complete footprint around the requested area, with no node inside.
        block.primitivegroup.add().ways.add(id=90, refs=[1,1,1,1,-3], keys=[1], vals=[2])
        group = block.primitivegroup.add()
        for identity, x, y in [(1,0,0), (2,20000,0), (3,20000,20000), (4,0,20000)]:
            group.nodes.add(id=identity, lon=x, lat=y)
        sample = args.artifacts / 'enclosing-building.osm.pbf'
        sample.write_bytes(frame('OSMHeader', schema.HeaderBlock()) + frame('OSMData',block))
        settings = reset(args)
        settings.dataType, settings.osmSource, settings.mode = 'osm', 'file', '2D'
        settings.osmFilepath = str(sample)
        settings.buildings = settings.coordinatesAsFilter = settings.progressiveImport = True
        settings.relativeToInitialImport = True
        settings.minLon = settings.minLat = .0005
        settings.maxLon = settings.maxLat = .0015
        scene = bpy.context.scene
        scene['lat'], scene['lon'] = .003, .004
        session = runtime.OsmImport(bpy.context)
        try:
            while not session.job.done:
                session.job.step()
            self.assertIsNone(session.job.error)
        finally:
            session.finish(silent=True)
        self.assertEqual((scene['lat'], scene['lon']), (.003, .004))
        self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), 1)

    def test_empty_extent_report(self):
        # The untagged node produces no Blender objects in either case.
        xml_path = args.artifacts / 'point.osm'
        xml_path.write_text('<osm version="0.6"><node id="1" lat="0" lon="0"/></osm>')
        block = schema.PrimitiveBlock()
        block.stringtable.s.append(b'')
        block.primitivegroup.add().nodes.add(id=1, lat=0, lon=0)
        pbf_path = args.artifacts / 'point.osm.pbf'
        pbf_path.write_bytes(frame('OSMHeader', schema.HeaderBlock()) + frame('OSMData', block))
        for path in (xml_path, pbf_path):
            for filtered, west, empty in ((True, 1, True), (True, -1, False), (False, 1, False)):
                with self.subTest(path=path.name, filtered=filtered, west=west):
                    settings = reset(args)
                    if empty:
                        # Reproduce the first import in a fresh Blender session.
                        vars(runtime.app).pop('terrain', None)
                    settings.dataType, settings.osmSource, settings.mode = 'osm', 'file', '2D'
                    settings.osmFilepath = str(path)
                    settings.coordinatesAsFilter = filtered
                    settings.minLon, settings.maxLon = west, 2
                    settings.minLat, settings.maxLat = -1, 1
                    self.assertEqual(bpy.ops.blosm.import_data(), {'FINISHED'})
                    result = runtime.last_result
                    self.assertEqual(result['empty_extent'], empty)
                    self.assertEqual('intersect the selected area' in result['message'], empty)

    def test_xml_numeric_id_order(self):
        source = [('node', ident, (0, 0), None) for ident in ('10', '2', '1')]
        rows = selection.ordered_records(source, (-1, -1, 1, 1))
        self.assertEqual([row[1] for row in rows if row and row[0] == 'node'], ['1', '2', '10'])

    def test_xml_extent_toggle(self):
        # A building enclosing the extent and a second building outside it.
        sample = args.artifacts / 'extent.osm'
        nodes = [(1,0,0),(2,.002,0),(3,.002,.002),(4,0,.002),
                 (5,.01,0),(6,.012,0),(7,.012,.002),(8,.01,.002)]
        sample.write_text('<osm version="0.6">' + ''.join(
            f'<node id="{i}" lon="{x}" lat="{y}"/>' for i,x,y in nodes) + ''.join(
            f'<way id="{first}">' + ''.join(f'<nd ref="{i}"/>' for i in
                (first, first+1, first+2, first+3, first)) + '<tag k="building" v="yes"/></way>'
            for first in (1,5)) + '</osm>')
        for filtered, expected in ((True,1), (False,2)):
            settings = reset(args)
            settings.dataType, settings.osmSource, settings.mode = 'osm', 'file', '2D'
            settings.osmFilepath = str(sample)
            settings.buildings = settings.singleObject = True
            settings.coordinatesAsFilter = filtered
            settings.minLat = settings.minLon = .0005
            settings.maxLat = settings.maxLon = .0015
            self.assertEqual(bpy.ops.blosm.import_data(), {'FINISHED'})
            self.assertEqual(sum(len(obj.data.polygons) for obj in meshes()), expected)

    def test_raw_and_malformed(self):
        import io
        header = frame('OSMHeader', schema.HeaderBlock(required_features=['OsmSchema-V0.6']))
        block = schema.PrimitiveBlock(granularity=10, lon_offset=100, lat_offset=-20)
        block.stringtable.s.extend([b'', b'name', b'Point'])
        block.primitivegroup.add().nodes.add(id=7,lon=3,lat=-4,keys=[1],vals=[2])
        encoded = frame('OSMData',block)
        self.assertIn(('node',7,(130/1e9,-60/1e9),{'name':'Point'}), list(pbf.blocks(io.BytesIO(header+encoded))))
        for bad in (b'', header+encoded[:-1], frame('OSMHeader',schema.HeaderBlock(required_features=['HistoricalInformation']))):
            with self.assertRaises(ValueError):
                list(pbf.blocks(io.BytesIO(bad)))
        for bounds in ((1,0,-1,1), (0,1,1,1), (0,-100,1,0)):
            with self.assertRaises(ValueError):
                selection.validate_bounds(bounds)


run(args, PbfChecks)
