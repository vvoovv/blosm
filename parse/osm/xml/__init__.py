"""
This file is a part of Blosm addon for Blender.
Copyright (C) 2014-2018 Vladimir Elistratov
prokitektura+support@gmail.com

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

import xml.etree.cElementTree as etree

def elements(filepath, on_read=None):
    # Clear only after the consumer has decoded the entire top-level record.
    # Removing it from the root also bounds the XML tree for large files.
    parser = etree.XMLPullParser(events=('start', 'end'))
    depth = 0
    root = None
    with open(filepath, 'rb') as stream:
        while True:
            chunk = stream.read(16384)
            if not chunk:
                parser.close()
                break
            parser.feed(chunk)
            for event, element in parser.read_events():
                if event == 'start':
                    depth += 1
                    if depth == 1:
                        root = element
                else:
                    if depth == 2:
                        yield element
                        root.remove(element)
                        element.clear()
                    depth -= 1
            if on_read:
                on_read(stream.tell())
            yield None


def records(filepath, on_read=None):
    for element in elements(filepath, on_read):
        if element is None:
            yield None
            continue
        kind = element.tag
        if element.get('action') == 'delete':
            continue
        if kind == 'node':
            geometry = float(element.attrib['lon']), float(element.attrib['lat'])
        elif kind == 'way':
            geometry = [item.get('ref') for item in element if item.tag == 'nd']
        elif kind == 'relation':
            geometry = [(item.get('type'), item.get('ref'), item.get('role'))
                        for item in element if item.tag == 'member']
        elif kind == 'bounds':
            geometry = tuple(float(element.attrib[key]) for key in ('minlon','minlat','maxlon','maxlat'))
        else:
            continue
        tags = {item.get('k'): item.get('v') for item in element if item.tag == 'tag'} or None
        yield kind, element.get('id'), geometry, tags
