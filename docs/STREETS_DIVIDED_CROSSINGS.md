# Divided crossings and median clearance

## What the Python backend recognizes

Two divided roads can cross at several physical junctions. At an ordinary
crossing, the approaching carriageways need continuous pavement across the
middle. A short link may have a much smaller inferred lane count than either
approach. A separator built up to the edge of that narrow link would force
through traffic to swerve.

The dev151 construction uses Blosm's original logical junction to propose
a group. It then verifies the physical endpoints, paired carriageways and
current through routes before changing the surface. The two Beijing cases
explain why the decision belongs upstream of grass generation.

| Logical junction | Original physical sites | Old result |
|---|---|---|
| 4401 | 239, 474, 565, 661 | Separate east and west owners left pavement strips 112 and 237 and a grass separator from Bundle 26 between them. |
| 4399 | 61, 387, 417, 451 | One owner enclosed a hole that received junction grass. |

The same change handles both sources of grass. The original centerlines and
Section IDs remain editable. Physical site numbers identify examples in these
particular captures and have no role in selecting the policy.

## Measurements from the saved Beijing scenes

![Street 209 follows the input more closely and crossing 4401 has a clear paved center with rounded median ends](illustrations/divided-crossing-clearance.svg)

The comparison uses pavement and grass outlines extracted after reopening
the Blender files. On Street 209, the largest sampled distance from a mesh
center row point to the input polyline fell from 3.784 m to 0.290 m. The
input vertices stayed in place. Smooth interpolation still rounds the bend.

At 4401 the minimum distance from the centerline to the median tips grew
from 1.35 m to 5.40 m on the east–west routes and from 1.25 m to 2.50 m
on the north–south routes. These distances equal half the corresponding
approach widths. All eight median ends across 4401 and 4399 passed the
clearance test within 0.2 mm of storage tolerance. Each crossing has a
single pavement boundary and no interior hole. Both surfaces stay between
0 and 80 mm in height, with peak measured slopes of 9.49% at 4401 and
7.80% at 4399.

## Selection and rejection

1. [The adapter](../way/street_network/python_backend/adapter.py) passes the
   physical inventory and the original connector report to
   [the crossing detector](../way/street_network/python_backend/divided_crossings.py).
   A candidate needs a resolved, non-shared logical junction. Each selected
   terminal must bind to its original physical Section end. Both members of
   every divided arm must end at the same end of a complete Bundle on distinct
   sites. A cycleway omitted from the carriageway selection can be ignored.
   Missing vehicle terminals veto the candidate.
2. Walk explicit two-ended Section connections along each internal route.
   Require reciprocal opposite incidences and complete internal Bundle
   ownership. A split without a declared connection breaks the proof even if
   the vertices coincide. A mapped roundabout, circular junction, tunnel,
   bridge or non-ground layer is ineligible. A one-way cycle by itself is
   inconclusive. The four short links at 4401 also form a directed cycle.
3. Save a compact `CrossingOrigin` on the first physical Intersection of a
   candidate. It records source IDs, directed terminals and one-way signs.
   Re-evaluate the geometric tests during planning and Update. Follow the
   counterclockwise order at each physical node, crossing internal edges to
   the opposite occurrence. This walk must produce one exterior and exactly
   one enclosed cycle. Each pair of facing Bundle ports must have a unique
   intervening curb walk.
4. Require the two outward directions of a Bundle end to differ by less
   than 35°. The gap must extend to the left of the first arm in the chosen
   walk and have a transverse projection greater than half its length at
   both ends. The distance between the origins may be at most twice the sum
   of their road widths. These conservative checks exclude staggered and
   block-scale pairings.
5. Find the unique continuation within 32° of straight ahead at each
   incidence. Its reverse must make the same choice. Require consistent
   travel direction, compatible road categories including their link forms,
   and no intervening detour. The two members must connect to the same
   opposing Bundle in opposite traffic directions. Every internal Section
   must belong to exactly one through route.

The policy needs two complete divided axes. An additional street can join
the exterior if it leaves through pairing unambiguous. Trees, multiple
enclosed faces, incomplete pairs, nonzero offsets and unproven circulation
retain their existing construction. A small traffic island whose mapping is
indistinguishable from an ordinary crossing may need additional source
semantics. The available inventory does not include arbitrary land-use
polygons or turn restrictions.

## Pavement and median construction

For an internal Section on a proven route, let $w_s$ be its width and
$w_a,w_b$ the current widths at the two opposing entrances. Use the
following temporary width for the two shoulder contacts.

$$
w_{clear}=\max(w_s,w_a,w_b)
$$

An explicitly authored narrower Section vetoes this widening. The original
profile and width remain unchanged even when the link width was inferred.
The [layout builder](../way/street_network/python_backend/divided_crossing_layout.py)
fits two tangent arcs and a short straight curb at each median end. It tries
the original radii first. Only style defaults can step down through the
existing radius schedule. The remaining straight interval must be at least
half the configured base cell size. A strict radius stays fixed.

A successful replacement must contain whole previous owners and avoid
protected sites. It passes the same original source-strip and Bundle
separation checks as other compounds. Its single pavement covers the
interior. Ordinary road and separator generators retain the visible exterior
runs up to the new rounded caps. The existing surface builder produces the
quads, heights and UVs. No postprocessing pass deletes grass faces.

For each straight internal Section, project an edge of the exterior onto
longitudinal and transverse axes. Clip it to $0\le x\le L$. Both transverse
ordinates of the clipped segment must lie on the same side of the open
interval $(-w_{clear}/2,w_{clear}/2)$. This test catches an edge that crosses
a lane even when both of its original vertices are outside the lane.
Repeat the check on the generated rim. Curved interior corridors require a
different clearance proof and keep the existing construction. Curved
exterior approaches remain possible.

## Reproduction and compatibility

Use a fresh street import to obtain the logical origin records. Old saved
controllers remain readable. They do not gain missing OSM evidence by
pressing Update. In a new scene, inspect `divided_crossing` in the
junction mesh metadata for the logical ID, median pairs, opposing routes
and clearance widths. Editing an approach recomputes the affected plan.
If the candidate fails during planning, the previously resolved physical
groups remain available. Mesh publication still requires the regular
geometry, slope and overlap tests.

Run the following from the development checkout's `tests` folder in an
environment with NumPy. The tests use no Blender installation.

```powershell
python -B -m unittest test_python_street_divided_crossings test_python_street_local_smoothing test_python_street_dense_controls
```

[Short-jog smoothing](STREETS_PYTHON_LOCAL_SMOOTHING.md) explains the
independent fit correction on Street 209, one of the approaches to 4399.
See also the [construction study](STREETS_JUNCTION_CONSTRUCTION_STUDY.md)
for the wider performance and qualification work.
