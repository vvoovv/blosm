"""Record geometric crossings separately from authoritative OSM connectivity.

The optional source-topology policy records nonconnections retained by the new
preparation graph. The default still audits older callers without assuming they
have fixed their graph. Layer tags never become invented physical elevations.
"""
from collections import Counter, defaultdict
from itertools import combinations
from time import perf_counter


class ConnectivityAudit:
    @staticmethod
    def grade(tags):
        return tuple(str(tags.get(key, default)).strip().lower()
            for key, default in (('layer', '0'), ('bridge', 'no'), ('tunnel', 'no')))

    def read(self, ways, splits, *, source_topology=False):
        steps = self.read_steps(ways, splits, source_topology=source_topology)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def read_steps(self, ways, splits, *, source_topology=False):
        events = defaultdict(list)
        deadline = perf_counter() + .015
        for way in ways:
            for segment in way.segments:
                if perf_counter() >= deadline:
                    yield None
                    deadline = perf_counter() + .015
                first, last = tuple(segment.v1), tuple(segment.v2)
                points = splits.get((first, last), splits.get((last, first), (first, last)))
                for point in points:
                    point = tuple(point)
                    node_ids = set()
                    if point == first: node_ids.add(str(segment.id1))
                    if point == last: node_ids.add(str(segment.id2))
                    events[point].append((way, node_ids))
        rows = []
        seen = set()
        for point, participants in events.items():
            if perf_counter() >= deadline:
                yield None
                deadline = perf_counter() + .015
            for (a, an), (b, bn) in combinations(participants, 2):
                if an & bn:
                    continue  # Explicit OSM connectivity, including grade transitions.
                ids = tuple(sorted((str(a.source_id), str(b.source_id))))
                key = point, ids
                if key in seen: continue
                seen.add(key)
                grade_a, grade_b = self.grade(a.element.tags), self.grade(b.element.tags)
                rows.append(dict(location=point, osm_way_ids=ids,
                    code='GRADE_SEPARATED_XY' if grade_a != grade_b else 'INFERRED_XY_CONNECTION',
                    categories=(a.category, b.category), grades=(grade_a, grade_b),
                    connectivity='SEPARATE_SOURCE_INCIDENCES' if source_topology else 'UNVERIFIED_XY'))
        return dict(policy=('OSM_NODE_IDENTITY' if source_topology else
                    'Audit only: legacy graph uses XY intersections; these events lack a shared OSM endpoint node'),
                    counts=dict(Counter(row['code'] for row in rows)), events=rows)
