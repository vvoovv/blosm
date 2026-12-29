"""Extend original source grades across tangent joins in a closed island."""
import math
import numpy as np

from .compounds import rim_label
from .displaced_corner_authority import original_parent_corner
from .paths import right
from .retained_arc_fillets import OriginalAnalyticalCircleCurve, RetainedArcFillet
from .source_curb_conditions import SourceCurbConditionUnavailable, _SourceRule


class ContactGrade:
    def __init__(self, ends, length, datum, ceiling, slope_limit):
        (self.h0, self.d0, self.k0), (h1, self.d1, self.k1) = ends
        self.length = length
        mean = (h1 - self.h0) / length
        for degree in range(3, 21):
            middle = (degree * mean - self.d0 - self.d1) / (degree - 2)
            controls = (self.h0, self.h0 + length*self.d0/degree,
                        h1 - length*self.d1/degree, h1)
            # The derivative and height stay inside their Bernstein control hulls.
            slope = math.hypot(max(abs(self.d0), abs(self.d1), abs(middle)), max(self.k0, self.k1))
            reversal = min(self.d0*mean, self.d1*mean) >= 0. and middle*mean < 0.
            if not reversal and min(controls) >= datum-1e-12 and max(controls) <= ceiling+1e-12 and slope <= slope_limit:
                self.degree, self.middle = degree, middle
                return
        raise SourceCurbConditionUnavailable('Original circle contacts need a grade outside the physical limits')

    def sample(self, t):
        n, m = self.degree, self.middle
        h = self.h0 + self.length * (m*t + ((self.d0-m)*(1.-(1.-t)**n)+(self.d1-m)*t**n)/n)
        d = m + (self.d0-m)*(1.-t)**(n-1) + (self.d1-m)*t**(n-1)
        k = self.k0 + (self.k1-self.k0)*t**3*(10.+t*(-15.+6.*t))
        return h, d, k


class _SpanGrade:
    def __init__(self, grade, first, last, edge):
        self.grade, self.first, self.last = grade, first, last
        self.tangent = edge / np.linalg.norm(edge)

    def sample(self, t):
        h, d, k = self.grade.sample(self.first + np.asarray(t)*(self.last-self.first))
        return h, d[..., None]*self.tangent - k[..., None]*right(self.tangent)


def recover_steps(resolver, loop, boundary):
    """Use only the original circles and both exact contacts of each full fillet."""
    refuse = SourceCurbConditionUnavailable
    labels = [rim_label(span, resolver.sources) for span in loop.spans]
    curves, rules = [], []
    for span, label in zip(loop.spans, labels):
        yield
        if label.kind != 'curb' or not 0. <= label.first < label.last <= 1.:
            raise refuse('Closed island requires forward original curb intervals')
        source = resolver.sources[span.owner]
        curve = source.layout.boundaries[label.index]
        rule = resolver.source_rule(span.owner, label.index, label.first, label.last)
        if not isinstance(rule, _SourceRule) or rule.source_anchor or not rule.corner_fragment:
            raise refuse('Closed island requires exclusively unanchored original corner fragments')
        if isinstance(curve, OriginalAnalyticalCircleCurve) and curve.circle_interval is None:
            if (min(rule.z0, rule.z1) < boundary.datum-1e-12
                    or max(rule.z0, rule.z1) > boundary.ceiling+1e-12
                    or math.hypot(1.875*abs(rule.z1-rule.z0)/rule.length,
                                  max(rule.k0, rule.k1)) > resolver.maximum_slope):
                raise refuse('Original circle curb exceeds the island elevation or slope bounds')
        elif not isinstance(curve, RetainedArcFillet):
            raise refuse('Closed island lost a pure original circle or a retained fillet')
        curves.append(curve)
        rules.append(rule)

    nodes = {node.key: node for node in resolver.context.network.intersections}
    contacts = {}
    for i, current in enumerate(curves):
        yield
        previous = curves[i-1]
        if previous is current:
            if abs(labels[i-1].last-labels[i].first) > 1e-10:
                raise refuse('Closed island has a gap in its original curve intervals')
            continue
        if isinstance(current, RetainedArcFillet):
            child, parent, end = i, i-1, 0
            child_at, parent_at = labels[i].first, labels[i-1].last
        else:
            child, parent, end = i-1, i, 1
            child_at, parent_at = labels[i-1].last, labels[i].first
        fillet, original = curves[child], curves[parent]
        if not isinstance(fillet, RetainedArcFillet) or not isinstance(original, OriginalAnalyticalCircleCurve):
            raise refuse('Each closed island fillet must join two exact original circles')
        record = fillet.parent_arcs[end]
        token = fillet.owner, end
        phase = record.analytical_contact_parameter
        low, high = sorted(record.exposed_circle_parameters)
        owner = loop.spans[parent].owner
        site = getattr(resolver.sources[owner].layout, 'original_junction', None)
        if (token in contacts or not low <= phase <= high or abs(child_at-end) > 1e-12
                or record.owner != owner or record.curve_index != labels[parent].index
                or record.original_corner is not original.corner
                or record.original_curve is not original.original_prepared_curve
                or site not in resolver.group.members or site not in nodes
                or not original_parent_corner(resolver, nodes[site], original.corner)
                or abs(parent_at-original.source_parameter(phase)) > 1e-10):
            raise refuse('Closed island lost an original curve contact or incidence')
        point = fillet(float(end))
        corner = original.corner
        angle = corner.start_angle + corner.sweep*phase
        tangent = np.sign(corner.sweep)*np.array((-math.sin(angle), math.cos(angle)))
        if (max(np.linalg.norm(point-original(parent_at)), np.linalg.norm(point-loop.xy[i])) > 1e-8
                or np.linalg.norm(tangent-fillet.tangent(end)) > 1e-8):
            raise refuse('Closed island lost its shared tangent contact')
        rule = rules[parent]
        height, gradient = rule.sample(float(1-end))
        contacts[token] = float(height), float(gradient @ rule.tangent), float(gradient @ -right(rule.tangent))

    grades = {}
    for i, (curve, label) in enumerate(zip(curves, labels)):
        if not isinstance(curve, RetainedArcFillet):
            continue
        if curve.owner not in grades:
            ends = tuple(contacts.get((curve.owner, end)) for end in (0, 1))
            if any(row is None for row in ends):
                raise refuse('Closed island requires both contacts of each retained fillet')
            bank_heights = [a.profile.datum + float(a.profile.value(side))
                            for parent in curve.parent_arcs
                            for a, side in ((parent.original_corner.first, -1.),
                                            (parent.original_corner.second, 1.))]
            low = max(boundary.datum, min(bank_heights))
            high = min(boundary.ceiling, max(bank_heights))
            grades[curve.owner] = ContactGrade(ends, curve.length, low, high, resolver.maximum_slope)
        chord = curve(label.last)-curve(label.first)
        rules[i] = _SpanGrade(grades[curve.owner], label.first, label.last, chord)
    if not grades:
        raise refuse('Closed island has no fully exposed retained fillet')
    for i, current in enumerate(rules):
        yield
        previous = rules[i-1]
        za, ga = previous.sample(1.)
        zb, gb = current.sample(0.)
        if (max(abs(float(za)-float(zb)), abs(float(ga @ previous.tangent - gb @ current.tangent)),
                abs(float(ga @ right(previous.tangent) - gb @ right(current.tangent)))) > 1e-10):
            raise refuse('Closed island contacts disagree in height or slope')
    return rules
