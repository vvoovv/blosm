# Early selection of quad layouts for Python streets

The [development baseline](#phase-78-wait-for-evidence-of-an-expensive-fit)
includes the split selection repair. The
[next construction study](STREETS_JUNCTION_CONSTRUCTION_STUDY.md#phase-79-choosing-where-to-spend-the-work)
compares five expensive junctions on that baseline.

The development checkout based on `d223fa6eff39a4fe1602821b18b0e53573a3b9cd`
uses early subdivision with sparse repairs for eligible inputs. The five-quad
inset remains an experiment. See [integration](#integration-in-streets_development)
for the current rules and the [earlier height experiment](STREETS_VIRTUAL_ROLLER.md)
for the reason to examine the planar mesh first.

## What to measure

The 10× goal applies separately to the sum of fresh junction surface tasks
and to that sum plus compound planning and junction grass. Include failed
attempts and every fallback once. Count time spent executing the work, with
progressive waiting reported separately. Use the same input geometry, settings,
code, scheduling and thread limits for both variants. A local repair speedup or
a warm Update cannot establish that result.

## Why some intersections are slow

The original solver tries multiple ways to divide a physical region into
computational blocks. It also tries to fit some of those blocks by adjusting
vertices and rotating edges. In a block with many bad cells, work on all the
earlier cells is lost when a later one cannot be fixed. When the block is
rejected, a radial layout may already cover the same region correctly.

A trace of an archived Beijing owner with three junctions (794) spent
256.43 s in 23 rejected local repairs. The entire task took 340.71 s.
On a separate single junction (912), a discarded 8,177-quad layout spent
32.00 s in assembled shape correction. The winning layout had 3,776 quads.
Times for nested operations overlap. Add times only for disjoint calls.

## Initial experiments on the same physical boundaries

The [replay harness](../tests/profile_street_quad_layout.py) uses a geometry
test to propose an earlier subdivision. It considers a prepared single exterior
with a pronounced concave curb run and a longest edge over eight times the
shortest. A compound with claimed Sections can try the existing reflex cuts.
A single unclaimed junction with principal-axis length between two and six
times the width and at least eight mesh spacings can try longitudinal cuts
through all substantial fork noses. These are hypotheses about cost. They
are independent of city, coordinates, names and junction IDs. Existing
ordinary fast paths, holes, one-sided sources and special contact layouts
are outside this experiment.

**Sparse repair.** Only in the fixed-boundary repair pass, inspect the entire
positive mapped grid first. Let `N` be the cell count and `B` the number
failing in either double precision or Blender's stored float32 coordinates.
Defer this seed when `B > min(16, floor(N / 20))`. The usual iterative method
remains available for a few isolated failures. The 5% threshold is a trial
work limit. It does not prove that rejected grids are impossible. The other
grids and radial blocks remain available.

**Direct inset.** The [numerical prototype](../way/street_network/python_backend/direct_quad_layout.py)
maps up to six four-sided grids using the existing pattern library. A completely
qualified grid takes precedence. For a sparse set of defective convex cells,
keep each external edge whole and build four side quads surrounding one
interior quad. This adds four cells per replacement, at most 20% within the
trial block. No diagonals, triangles or changes to the neighboring edge
indices are needed.

For counterclockwise corners A, B, C, D, the interpolating map is

```text
P(u,v) = (1-u)(1-v) A + u(1-v) B + uv C + (1-u)v D
```

Choose bottom, right, top and left insets b, r, t, l independently from
1/4, 1/3 and 2/5. Sample P at (b,l), (1-b,r), (1-t,1-r) and (t,1-l).
Store the 81 sets of interpolation weights once. For every generated face
in both precisions, require a signed corner determinant above 1e-10,
a maximum edge ratio of 8 and minimum corner sine of 0.03. Minimize the
worst of ratio/8 and 0.03/sine. Reject the entire trial if no combination
meets every limit. The physical points are computed relative to A and
checked again after restoring their world coordinates. In all cases the
full assembled mesh, height, slope, drainage and publication checks still
apply downstream.

## Reproducing the comparison

Use an isolated single-threaded numerical test process with the checkout's
`tests` folder on the Python path. Call `trace_surface(context, site, folder, name)`
to record nested timings and a size-limited sample of numeric rims. Each row has
an ID and parent ID. For comparisons use a fresh, equivalent planned context
per call to `compare_surface(context, site, variant=...)`, with variant
`reference`, `sparse`, `direct` or `compact`. Supply the physical owner's intersection
key. The harness temporarily substitutes methods only in its own process.
Keep the harness out of a live Blender session. A trial rejection restores
the original methods before the ordinary task runs again. The reported timer
covers both attempts. Verify whether the proposed route actually ran using
the attempted and fallback fields.

## Evidence and limits

Initial diagnostic runs used older 1,072-Section Beijing inputs after planning,
with the integrated junction test modules and a fresh numerical context per
owner. The contexts had already been prepared. The harness measured surface
construction and recorded nested operations. The two early routes were
selected explicitly in these exploratory timings. The geometry selector in
the harness subsequently chose the same two routes. These wall times are
single runs with variable machine load and include tracing overhead.

| Beijing owner | Original surface | Early subdivision with sparse repairs | Original quads | Sparse quads | Inset quads |
|---|---:|---:|---:|---:|---:|
| 912 | 75.54 s | 11.20 s | 3,776 | 3,776 | 3,752 |
| 794 | 340.71 s | 33.09 s | 7,225 | 7,225 | 7,133 |

A separate run of the sparse comparison harness in the development checkout
without the older test modules produced the same vertex coordinates and
quad indices as the sparse diagnostic for both owners, with no fallback.
Those runs overlapped other work and took 18.24 s and 49.87 s. The archived
912 geometry differs from the later saved city's 9,279-quad owner. The
aggregate goal cannot be inferred from these examples.

The insets preserved the external vertex coordinates on both surfaces but
altered interior coordinates across the assembled region after shape
correction. Querying the opposite bilinear surface at all vertices and face
centers in both directions found maximum sampled height differences relative
to sparse repair of 3.48 mm on 912 and 3.32 mm on 794. These are sample
maxima, not continuous bounds. Counts fell by 0.64% and 1.27% respectively.
The remaining work after the planar stage is substantial.

In a synthetic local shape experiment, the 81 patterns handled all 144
cases of nominal length to short width 9, 12, 16 and 20, 48 of 72 at
24 and 32, and none of 72 at 48 and 65. At each length L, the four
corners were (0,0), (L,0), (L+s,t), (s,1) with t in {1,1.5,2,4}
and s in {-1,0,1}. Scale by 0.1, rotate by 0, 0.29 or 0.91 radians
and translate by (2100,-1400) m. These are individual cells, not complete
junctions. Some passing cells approach the minimum angle. Passing the
shape guard alone does not demonstrate a smooth-looking surface.

## Choice of method

Prioritize early subdivision with sparse repairs. A second original replay
saved the actual numerical meshes. Both xyz and quad index arrays were
byte-identical to the sparse variant for both owners, including vertex
and face order. The second original runs took 68.74 s and 367.72 s.
UV layers had not yet been assigned at this stage. The first matched pair
of timing totals gives about 9.4× across these two prepared surfaces.
The five-quad inset remains experimental.

## Integration in streets_development

The [geometry selector](../way/street_network/python_backend/direct_quad_layout.py)
checks multiple boundary loops separately for the [island route](#construction-with-fixed-island-boundaries).
The single-boundary shortcut requires a prepared proof of full street widths.
It leaves native circle fillets, one-sided sources, measured pools,
special contact and finite-scope layouts on their established routes.
It declines unsampled long edges above two mesh spacings and looks for
a substantial concave turn and more than 8× variation in rim edge lengths.

The principal axes give length L and width W. The original long-strip
selector retains priority when L reaches both 6W and eight spacings.
Otherwise, try transverse cuts through all substantial noses when L reaches
eight spacings and at least 2W for a single junction or 3W for a compound.
Shorter compounds with claims can try cuts from concave curbs. These
are cost heuristics. Neither the street widths nor the curb geometry changes.

The [product builder](../way/street_network/python_backend/ownership.py)
tries the selected route once. A rejection during chart construction, height
projection, publication checks or product assembly returns to the ordinary
route with the original inputs. The speculative solver checks both coordinate
precisions before fitting, with up to 16 local repairs per seed and a shared
allowance of 64 across blocks. A local repair tries one ring at scale 1 or 0.5
and at most 64 shape iterations per scale. The assembled shape correction
also gets at most 64 iterations after rotations. The full retry retains its
previous budgets. Both scheduling modes use the same generator. The changed
surface task version invalidates older cached surface results.

On archived inputs the integrated code reproduced the stored numerical meshes
of Beijing owners 912 and 794 exactly in 10.28 s and 36.87 s. In Bergamo
a first trial of concave curb cuts at 510 failed and fell back, taking 92 s.
Giving elongated compounds transverse cuts first produced all 2,662 quads
and their positions byte for byte in 14.37 s. Separate ordinary runs took
68.24 s and 93.63 s. At 1609 an early attempt without the width proof
changed the cell count from 1,434 to 1,483. The width proof requirement
keeps it on its original path. These tests overlapped other numerical work.
Treat their timing as diagnostic.

## Fresh numerical network comparison

From the checkout's tests directory, provide a saved solver Network, with
identical settings for each run. Write the reports under the street artifacts
folder. Use a fresh process for each invocation.

```text
python -B profile_street_quad_layout.py INPUT --reference --output REFERENCE
python -B profile_street_quad_layout.py INPUT --output BLOCKING
python -B profile_street_quad_layout.py INPUT --cooperative --output COOPERATIVE
```

Compare input digests first. Compare all part keys, owners, materials, UV,
vertex and face hashes, and inspect any differences. The harness verifies a
no-change Update and sums the recorded junction surface, planning and grass
timings. Cooperative mode exercises resumable numerical preparation without
Blender UI scheduling. Full scene publication, visual review, changed-input
Update and peak memory still need separate checks. Source proofs, height
evaluation, large compounds with islands and substantial quad reduction
remain open performance work.

## Follow-up checks

The sparse budget also applies to an assembled positive mesh. If correction
stalls while only a few cells remain out of bounds, try the same local repair
while preserving all existing vertices and seam indices. This avoids escalating
to full interior refinement in the speculative pass. In the archived 688-Section
Bergamo component, 2581 stalled after 18 iterations. Repairing the 12 remaining
cells produced 1,819 quads in a 15.0 s surface trial. Both coordinate and index
arrays matched the ordinary 74.93 s replay. Owner 2857 took 58.76 s against
319.67 s with the same 5,584 quads and coordinates. These times came from
overlapping diagnostic processes. At 2855 the archived ordinary and trial
layouts both failed, the latter exhausting the layer budget. Check against
fresh planning before drawing a conclusion about that archived input.

The short junction pair and divided cross produced matching part geometry,
materials and UV hashes in cold reference, blocking and cooperative runs.
Neither triggered the shortcut. Regression tests force the new route and a
post-height failure on a short pair to exercise the retry and cooperative path.

The earlier 87-test run exposed a regression. In
`test_python_street_longitudinal_charts.LongitudinalQuadTests.test_original_compound_clears_stored_shape_height_and_profile_guards`
the standalone surface builder produced 8,631 quads against a limit below
5,000. The 0.47-radian rotation with translation lacked the required
`reflex_curb_partition` marker. This standalone, reduced input uses the
ordinary builder directly. It differs from the archived owner replay. Both
versions of the reduced exterior have 836 points. Undoing the rigid motion
and aligning the first point cyclically left a maximum paired sample
distance of 89.33 mm. This metric can reflect sample placement along a
curve and does not establish a change to the physical outline. Check the
continuous curves, sample ordering and parity before changing topology.
Keep the existing thresholds and profile assertions.

## Compact direct quads for an exterior with several junctions

[The numerical candidate](../way/street_network/python_backend/compact_quad_charts.py)
is opt-in for source-height imports. It reduces the cell count on one
class of compound. See the [product comparison](#reusing-source-checks-and-measuring-the-effect)
for the scope of the timing evidence.

### Why the rotated case differed

On the reduced 794 source, a run of 113 nearly equal chords needed an
extra interval for parity. Comparing lengths at full precision picked a
different chord after a rigid motion. A single collinear midpoint in a
concave arc then split the turn accumulation. The two orientations gave
seven and six cuts, with fourteen and twelve blocks respectively. This
explains the large paired-sample distance above. There was no evidence
that the intended curb itself moved by that distance.

The candidate breaks length ties within 1 nm in source parameter order
and starts the loop at a source label. It rotates the coordinates and spans
together. It bridges an isolated straight subdivision between two negative
turns. For a substantial concave run, use one bisector unless a single
owner contributes at least twice the minimum turn of 1.3 rad. In that case
use the quarter and three-quarter angles of the accumulated turn. Both
rays must still pass the ordinary cut and incidence checks. The partition
chooses seam parity jointly so each leaf has an even rim. No extra
four-sided parity splits are necessary on the physical perimeter.

### Construction and shape control

Let h be the physical mesh spacing. Above 256 h², compare at most five
positive four-sided grids and prefer the lowest mean sum of fourth powers
of edge lengths per quad. This penalizes a long edge hidden among very
short edges. Otherwise use radial layers with the existing 3-to-1 pattern,
internal spacing 1.25 h and a median inset multiplier of 4/3. Shared seams
still use h. A nearly straight corner with three fixed perimeter points
cannot change angle by moving other vertices. For those faces only, inset
a half-scale copy about the face centroid and connect corresponding edges.
The four outer edges stay intact. Limit this operation to sixteen faces.

After assembly, fix the physical boundary and let computational seams move.
For directed consecutive edges e and f of each quad, use

```text
J = cross(e,f)
q = (|e|² + |f|²) / J
E = sum over corners [q²/2 + 0.3 (|e|/h)^4]
```

Each vertex uses its own 2×2 diagonal Hessian block. Two passes of at most
18 steps surround one batch of disjoint two-quad edge rotations. Backtrack
a move that increases E or violates the positive Jacobian bound. End with
at most 40 shape corrections. The candidate requires an exact physical
rim, oriented edge incidence, the disk Euler count, full area, positive
cells, maximum edge ratio 7.5 and minimum corner sine 0.24 in physical
and Blender storage coordinates. It caps the rim at 2,048 samples, the
partition at 48 leaves, and the total at 8,192 cells or the caller's
smaller limit. The regular height and product checks still apply.

### Numerical decision record

These runs used the development modules without the historical test overlay.
The comparison starts from a prepared owner. All times are diagnostic,
with another planning job running. They exclude fresh network creation,
Blender, UV assignment and validation of the other owners.

| Input | Previous quads | Candidate quads | Candidate observation |
|---|---:|---:|---|
| Reduced 794, original | 8,631 | 4,259 | 1.87 s planar, 7.15 s through ordinary heights |
| Reduced 794, rotated 0.47 rad and translated | Previous route changed | 4,259 | 1.76 s planar, 6.54 s through ordinary heights |
| Archived Beijing 794 with source heights | 7,225 | 4,285 | 36.94 s for the product including height and assembly |

Both reduced orientations preserved every referenced profile sample to
the existing 1e-8 m tolerance. The indices were identical. Undoing the rigid
motion left maximum differences of 1.17e-10 m in XY and 3.06e-11 m in Z
(rounded up). Both peaks were 0.080 m and the steepest sampled slope was
6.81%. The original standalone regression now passes in both orientations
with its existing profile and shape assertions.

The archived product retained a 0.080 m crown and a maximum sampled slope
of 6.46%. Its median and 95th-percentile edge ratios were 1.97 and 3.56,
compared with 1.95 and 4.18 on the earlier surface. The maximum edge fell
from 2.63 m to 2.07 m. Sampling vertices and face centers against the
other bilinear surface in both directions found maximum differences of
2.87 and 3.22 mm, with 95th percentiles of 0.37 and 0.41 mm. No queried
point was outside the other surface. These are sample differences, not
continuous bounds or a visual approval.

### Product integration and reproducible comparisons

The standalone builder can use `compact_reflex_steps` when projecting
heights without the original source rules. For source-height production
owners the [comparison harness](../tests/profile_street_quad_layout.py)
can put it first in the product builder. Ordinary imports retain sparse
repair as the first choice. A candidate needs a physical layout, several
members, a claim, one exterior without holes, at most 2,048 samples,
at least 256 h² and eligibility for the existing reflex solver.

Each attempt includes height projection and product assembly. A rejection
restarts on the original group with sparse repair, then the ordinary solver.
The product retains ordered reasons under `early_subdivision_failures`.
If the ordinary solver also fails, its error propagates. Both scheduling
modes use this same sequence. For cold runs extend the earlier commands
with these two variants and compare the same input digest.

```text
python -B profile_street_quad_layout.py INPUT --compact --output COMPACT
python -B profile_street_quad_layout.py INPUT --compact --cooperative --output COMPACT_COOPERATIVE
```

For the rigid-motion regression run the following from the tests directory.

```text
python -B -m unittest test_python_street_compact_quad_charts test_python_street_longitudinal_charts
```

For an owner replay use a fresh planned context per variant. In an isolated
Python test process, call `compare_surface(context, site, variant=variant)`
with `sparse` and `compact` in turn. Pass the first return value to
`save_surface(product, path)` to export a numerical NPZ after planar UV
assignment. Use separate output folders. For a visual check run
[the rendering script](../tests/render_street_quad_layout.py) with a
private Blender profile and the usual process memory limits.

```text
blender --background --factory-startup --threads 2 --disable-autoexec --python-exit-code 1 --python render_street_quad_layout.py -- BUFFERS.npz OUTPUT_FOLDER --samples 8
```

### Reusing source checks and measuring the effect

Build the Section lookup once per prefix search. Within one curb chain,
verify a retained circular parent once per pair of original node and corner
identities. Each interval still checks its own ancestry, contact bounds
and slopes. A different chain receives a fresh set of proofs. At 794 the
number of Section lookup constructions fell from 84,664 to 145 and the
number of original parent checks fell from 92 to two in the profiles.

The table covers the same archived Beijing 794 surface, including product
assembly. All four blocking runs succeeded on the first attempt. The
times exclude prior planning, UV assignment and Blender. They are single
observations with variable machine load.

| Layout | Before reuse | After reuse | Quads |
|---|---:|---:|---:|
| Sparse | 43.90 s | 30.12 s | 7,225 |
| Compact | 24.67 s | 13.48 s | 4,285 |

Compact used 40.7% fewer quads. Each layout reproduced its own coordinates,
indices and stored planar UVs exactly after the change. The cooperative
compact run took 19.08 s and matched the blocking compact buffers exactly.
The short pair and divided cross produced identical geometry, material and
UV hashes in reference, trial and cooperative modes and a clean unchanged
Update. Neither fixture entered the compact path. Archived Bergamo owners
510 and 2581 retained their longitudinal layouts and reference meshes.

In the spatial index, round segment envelopes outward in windows of 4,096
and retain the original pair order, long-edge handling and budget charging.
An isolated comparison of the first 1,770 advances of the same Bergamo
688-Section planning generator took 20.18 s before and 19.46 s after this
change. The ordered pair indices in all 152 batches hashed identically.
This short sample gives no reliable estimate for a complete planning run.

### Visual review and remaining risks

Inspect both wireframes, neutral views and the two asphalt materials.
At corresponding face centers in both directions, interpolating the Blender
vertex normals gave a maximum sampled difference of 0.33° at real scale
and 3.16° at 10× vertical exaggeration. The larger of the two 95th
percentiles was 0.058° and 0.54° respectively. A faint line remains near
one entrance in both exaggerated views. The low sample count and the
limited viewpoints leave some shading uncertainty. Check edited sources,
terrain, memory use and more junctions before changing the import default.

The fresh Bergamo 688-Section preparation through planning took 3,353 s
including prerequisites. It confirmed the 0.323 mm edge within a 1.51 mm
curb run at 2855. This is a single junction without claims, outside the
compact route. The prepared outlines at 2857, 1609 and 2831 differed
from their archived inputs. Use fresh inputs for deciding coverage.
The earlier cold 133-Section run stopped at 995, a compound with four
boundary loops, during station repair after slope projection. The new
layout passes that junction. Neither aggregate 10× target has been
demonstrated.

## Short contacts and compounds with islands

Both constructions below now run in the development checkout through
[early layout selection](../way/street_network/python_backend/direct_quad_layout.py).
Eligibility uses geometry, source proofs and budgets. The site numbers
identify diagnostic data only. The separate compact single-rim experiment
still requires the benchmark's `--compact` option.

### Very short generated contacts on a level bank

At Bergamo 2855 a 2 m circle joins half profiles at their common plateau.
The directions differ from straight by about 0.02464°. The two generated
contact stations are about −0.323 mm from the roots. Two lead edges and two
arc chords occupy only 1.505 mm between curb edges of 498 and 475 mm.
Treating all of these knots as mandatory mesh vertices creates a scale
jump above 1,500 to one. The contacts are real. Preserve them in the
original curves and in the height rule's parameter map.

[Level bank sampling](../way/street_network/python_backend/level_bank_sampling.py)
runs before longitudinal cuts on an eligible single junction.

1. Require a width-certified physical exterior, one member, no claims and
   no holes. Identify a complete exposed corner via the two original
   root/contact witnesses from [source exterior sampling](../way/street_network/python_backend/source_exterior_sampling.py).
   Factor out the witness lookup from the existing compound-only eligibility
   test. Keep that test unchanged. Require both negative generated phases,
   a common constant plateau with zero transverse derivative, both original
   anchors and uninterrupted curb ownership. Exclude authored knots,
   mouths, sharp turns, mixed banks and ambiguous or overlapping spans.
2. Include exactly one adjacent physical curb edge on each side. In cyclic
   order, make a [ResampledSourceCurb](../way/street_network/python_backend/source_rim_normalization.py)
   over that small interval with its original span and curve ledger. Require
   monotone projection, distinct endpoints and a retained interior turn.
   Bound added chord deviation by the smaller of one micrometre and the
   available curve budget. Retain the source chord accuracy proof. For a
   straight segment between successive original samples, the distance to
   its replacement segment is convex, so checking the corresponding
   endpoints suffices. Decline if parity, profile order or a declared
   source contact cannot be preserved.
3. Keep the rest of the loop untouched. Use a boundary-only lookup with
   no approaches for the replacement spans. The lookup must never enter
   the area union. Use one span for each successive pair of retained
   parameters. The existing mapped rule evaluates the original chain and
   its internal breaks. Preserve every original footprint, corner and
   Section. Verify loop simplicity and orientation, recheck full width,
   compare all profile samples and retained height and gradient values.
4. Use the existing longitudinal layout and full product checks. On a
   candidate failure resume the original group with its original policies.
   Never substitute a different radius or drop the original contact proof.

In the 352-edge diagnostic exterior the six-edge window retained its
endpoints and middle point. The largest added projection was 4.621e-8 m.
The same middle sample survived 72 orientations at each of three offsets.
Every retained height and gradient matched exactly. The replay produced
1,969 quads, a stored maximum edge ratio of 7.745 and a stored minimum
corner sine of 0.0468. Its maximum slope was 0.16928 against a limit of
0.176 inherited from the incoming 2 m street. The full prepared owner
attempt took 9.96–12.90 s, excluding the separate sampling experiment.
This was an archived owner whose raw exterior matches fresh preparation.

### Multiple islands and hard interior heights

The fresh Bergamo 133-Section run used the dependency closure of planning
and the owner mouths. All four physical loops matched the prepared inputs.
Preparation took 88.27 s. The existing surface then used about 569 s to
produce a 21,327-quad pavement with paired-interval cuts and failed after
about 844 s of surface work. The height projection exhausted 1,000
iterations. Native stencil refinement declined a mixed constraint and the
subsequent station move failed the quad shape checks.

For one corner let A be its 2×4 physical gradient matrix. With prescribed
heights z_F and remaining free heights z_U, a necessary gradient bound is

```text
g = A_F z_F
lower = ||g − A_U pinv(A_U) g||
```

This relaxes the height envelope, drainage and other corners. A lower
bound above the limit proves infeasibility of that fixed chart. Apply
[the existing check](../way/street_network/python_backend/native_body_stencil_refinement.py)
with both actual rim heights and exact interior body targets. Do not treat
interior targets as drainage outlets. At 995 three quads were infeasible,
two with four prescribed vertices and one with three. All were on the
same original full-crown Section. The worst required at least 21.04%
against the 10% limit. Additional smoothing on those fixed coordinates
cannot work. A check before projection should preserve the existing typed
recovery conditions and never declare the entire junction infeasible.

#### Construction with fixed island boundaries

* Select a bounded, width-certified compound with multiple real holes,
  consumed source strips and verified paired terminal intervals. Retain
  both members, original interval proofs and seam identities. Keep the
  existing specialized and measured-pool routes separate. Bound samples,
  leaves, cells including grass, work and memory before allocations.
* Use the ordinary analytical sampler. Run `PhysicalHoleCuts` with
  `source_corridors=True`, `hole_bridges=True` and
  `existing_vertices=False`. This combines cuts normal to the streets
  with cross-sections of the region. All cuts are computational. Keep
  each original loop, every incoming row and the original source rules.
* Use `CompoundPartitioner` with the prepared cuts and its parity solver.
  Apply the [compact leaf construction](../way/street_network/python_backend/compact_quad_charts.py)
  to each block. Share vertices by partition index, with separate interior
  indices. Preserve the mapping from every assembled boundary vertex to
  the correct source loop, edge and fraction.
* Lock **all** physical loops during redistribution. The shared assembly
  and fitting routines now take the union of the fixed vertex sets and
  preserve each loop in its original order. Use four passes of up to
  18 distribution steps each, each
  followed by a disjoint pair rotation pass. No triangles are constructed.
  Keep the existing disk budgets independent of the larger compound case.
* When fixed boundary lengths imply incompatible incident edge ratios,
  [propagate lower bounds](../way/street_network/python_backend/fixed_rim_quad_repair.py)
  across faces. Give only the affected faces a five-quad inset and run
  bounded shape correction. Recheck both coordinate precisions. Build
  each grass disk on the reversed exact pavement seam, drawing from the
  same remaining cell budget. Verify directed edge incidence, the Euler
  characteristic 1 minus the number of holes, signed area, actual seam
  order, profile and full source-width coverage before height processing.
* Pass the result through ordinary field generation, source influence,
  exact crown targets, entrance constraints, spill correction, publication
  and grass height construction. Keep whole-product fallback and record
  its cost. Avoid rebuilding body proofs solely for preflight when the
  same exact geometry and proof inputs are already available.

#### Evidence from the fresh 995 plan

The mixed cuts produced 70 positive leaves. After three distribution
passes, 77 cells missed the usual shape limits. Two alternatives using
only scan cuts still had 855 and 935 misses. After a fourth pass the
mixed layout had 62 misses. Seven local insets added 28 faces, then the
existing fixed-rim repair and publication correction qualified the mesh.
The assembled area discrepancy was below 2e-12 m². All three hole seams
were checked in reverse against their grass disks.

| Quantity | Earlier chart | Mixed cuts |
|---|---:|---:|
| Pavement quads | 21,327 | 13,510 |
| Grass quads | 3,350 | 2,861 |
| 95th percentile edge ratio | 7.70 | 3.91 |
| 5th percentile corner sine | 0.080 | 0.456 |
| Hard interior samples | 1,296 | 1,233 |
| Locally infeasible faces | 3 | 0 |
| Maximum necessary slope | 21.04% | 6.54% |

The original source ranges and influence records matched exactly. The
number of prescribed samples follows the new vertex positions. The final
surface matched all 1,233 targets exactly. Physical and stored slopes
peaked at 6.85% and 6.92%. Maximum longitudinal entrance slope was 0.157%.
The independent drainage check raised zero vertices. The height range
was 0 to 0.080 m. All three grass surfaces passed the usual product path.

The trial assembled a chart in separate numerical steps, then supplied
that chart to the complete surface and product builder. The latter took
119.64 s, including an extra width check. It excludes partitioning, mesh
construction and the earlier planning. This is **not** a matched speed
measurement. A separate prototype of accelerated height projection was
unnecessary for this result. Retain the ordinary height solver initially.

### Integration and checks

[Island quad charts](../way/street_network/python_backend/island_quad_charts.py)
accept two to eight holes and at most 4,096 boundary samples. The builder
limits the partition to 96 blocks and the pavement to 20,000 cells. Grass
disks share the caller's remaining cell budget. A rejected candidate returns
to the original group and the ordinary builder. The level bank route first
retries the unchanged longitudinal construction. Rejected work counts in
the same surface task as the accepted result.

The ordinary half-profile layout supplies its own single-rim generator.
Both execution modes use that generator through the shared cut policy.
A subclass with a custom synchronous `cuts` method retains its override.
This matters because a single exterior has no physical hole to connect.

[Regression tests](../tests/test_python_street_island_and_bank_layouts.py)
cover rotated fixtures, a window spanning the start of the loop, missing
source evidence, shared grass vertices, conforming edges, overlap and the
total cell budget. They require no diagnostic snapshots. The production
builder took 5.76 s for 2855 from its prepared owner. Blocking and cooperative
runs agreed exactly on coordinates, face indices and stored UVs. From the
freshly prepared 995 plan the integrated builder took 118.79 s, including
the layout, and reproduced the prototype's pavement buffers. These single
diagnostics exclude planning and Blender. They cannot establish a speedup
over the earlier prototype timed under different conditions.

### Cold Bergamo component with 133 Sections

The blocking numerical import completed on component 214, with input
SHA-256 `6387e957ac421751a2cdde76434d3b7c8d71f115c6f5b6f2c30a6740eb84db7f`.
It generated 153 parts with UVs and 228,285 quads across all products.
An unchanged Update rebuilt zero tasks. The previous failure at 995 no
longer prevents the rest of the component from building.

| Measured work | Seconds |
|---|---:|
| All 68 surface tasks including retries | 450.35 |
| Compound planning | 77.95 |
| Separate junction grass tasks | 0.00073 |
| Surfaces, planning and junction grass | 528.30 |
| Complete numerical preparation | 560.82 |

Island disk construction inside the surface task already counts toward
surface time. The two slowest owners were 1238 at 146.95 s for 2,995
pavement quads and 995 at 128.78 s for 13,510. Together they account for
61.2% of surface time. Profile rejected work at 1238 separately from
successful construction at 995 before deciding which algorithm to change.

This run overlapped other tests and preceded the single-rim dispatch fix
and the tighter level bank prefilter. Treat it as coverage evidence.
Repeat with the final code in isolation, record peak memory and compare
blocking and cooperative output including changed inputs. Check rendered
results on both cities. Report incomplete reference runs as failures
without assigning a speed ratio to them.

### Profiling the two slowest prepared junctions

Run one owner at a time on the same freshly prepared 133-Section plan,
with one OpenBLAS thread and a 1 GiB system reserve. The following
diagnostic uses [LayoutTrace](../tests/profile_street_quad_layout.py)
and samples the main Python thread at random intervals of 12–36 ms.
The sampling percentages describe stack presence and can overlap. They
are approximate because the sampler also needs the Python interpreter lock.
Both replays reproduced the cold run's pavement coordinate and face hashes.

* 1238 took 118.43 s. Correction of the original 5,683-cell layout failed
  after 24.86 s. In the subsequent subdivision, five of seven attempts
  to fit quads inside fixed boundaries failed after a combined 71.81 s.
  One block with 310 boundary samples consumed 66.38 s of this. The two
  successful blocks had 90 and eight boundary samples. The assembled
  mesh grew from 2,971 to 2,995 quads during final correction.
* 995 took 94.08 s. The planar layout appeared in 30% of samples and
  subsequent surface work in 69%. Preparing the original street heights
  accounted for 34% of all samples and certifying street width for 18%.
  Within layout construction, correcting for stored precision accounted
  for 18% of all samples. All 73 radial builds succeeded. Skipping failed
  planar attempts alone has little potential here.

#### Prepared 1238 comparison without profiling

Separate processes used the same plan, hash seed zero, one OpenBLAS
thread and the same reserve. The ordinary surface took 106.03 s and
a trial took 17.14 s (6.18×). The trial called the existing filled-source
partition first, including analytical sampling, source containment and
the complete surface and product checks. Only the fixed-boundary fitting
attempts on blocks with at least 128 rim samples used the shared sparse
repair budget. Smaller blocks and final correction kept their full budgets.
The 2,995 quads, coordinates and planar UVs at stored precision matched
byte for byte. The sparse budget had all 64 repairs left. Applying the
sparse limit to every block instead failed final grading.

The 128-sample split was an experimental control. The implemented selector
below does not use a rim sample count cutoff. These prepared attempts
exclude planning, other owners, separate grass tasks and Blender publication.

## Adaptive repair and repeated geometric checks

### Choosing the subdivision and repair work

For a width-certified compound with claims, one sampled exterior, and no
substantial concave return, consider the filled-source subdivision. The
existing checks exclude specialized layouts and edges longer than twice
the target spacing. Define R as the longest divided by the shortest edge.
Let J be the largest ratio of longer to shorter edges at any adjacent pair,
including the last and first. Try the new route when R > 64 and 8 < J ≤ 64.
Eight is the existing quad edge ratio limit. The square of eight estimates
the range covered by two grading steps. This scheduling heuristic never
declares geometry infeasible. A greater local jump can require a different
sampling phase. Keep the existing route for it.

[The selector and repair budget](../way/street_network/python_backend/direct_quad_layout.py)
inspect each positive mapped grid before fitting individual faces. For
each quad let r be its longest to shortest edge ratio and s the smallest
sine of its corner angles. Take the larger of r/8 and 0.03/s, then the
worse result across physical and stored coordinates. An invalid Jacobian
has infinite cost. A cost above one needs correction. Decline a grid if
any cost exceeds eight, if more than one correction per boundary edge
would be needed, or if the remaining cell or shared 64-repair allowance
is insufficient. On admitted grids use the ordinary local ring solver.
This preserves the established sequence of attempts on tractable blocks.
The alternative that restricted every local solve to one ring changed
2,995 quads to 2,988 at 1238 and lost exact agreement.

The [partitioner](../way/street_network/python_backend/partition.py) keeps
the original analytical sampling, complete source containment and final
assembled correction. If a candidate fails, the whole ordinary product
path remains available. The height checks and mesh budget still apply.

* At 1238 the 90-edge block's first grid had 62 cells needing repair.
  Two more repairs belonged to an eight-edge block. A 310-edge block
  needed 240 on its first grid alone. The integrated candidate used the
  full 64-repair allowance, succeeded first time in 20.32 s and reproduced
  all 2,995 pavement faces, coordinates and stored UVs. This observation
  preceded the additional optimizations below.
* Testing the candidate outside these selection limits on archived Bergamo
  inputs was useful. At 2685 and 2514 it failed grading after about 8 s
  and 32 s. At 2631 it passed in 14.22 s against 16.38 s but changed
  coordinates, indices and UVs. All three remain on their previous routes.
  The selection thresholds need independent coverage on further networks.

### Repeating only the work that can change

* [Source strips](../way/street_network/python_backend/source_strip_containment.py)
  regenerate the stations, finite cells and tolerances and check allocations
  and orientation on each pass. The expensive continuous containment proof
  can reuse a previous success for the same Section, error band, maximum
  error and exactly identical ordered cell coordinates. The exterior and
  all hole coordinates must match byte for byte. The cache belongs to
  one surface attempt. It holds at most 1 MiB of coordinate data, 32 loops
  and 512 strips. Ineligible inputs run the complete proof. No failed test
  is cached, and an edit or a fallback starts with a new cache.
* [Source influence](../way/street_network/python_backend/source_body_heights.py)
  tests eight convex road cells at a time. An inside corner, a corner well
  inside the clearance band, or a polygon vertex strictly inside the cell
  establishes a contact. Separation requires outside cell vertices and a
  separating support line for **every** foreign polygon segment. Both
  endpoints of each segment must be beyond that line by the clearance plus
  a numerical margin. Since a segment is convex, the entire segment is
  excluded. The test works on concave foreign boundaries as well. Ambiguous
  contacts still use continuous segment and capsule tests. The original
  cell and pair limits, witness order and opposite Bundle role rules remain.
* [Position correction](../way/street_network/python_backend/quality_correction.py)
  recalculates metrics for every face with a movable vertex when at least
  half of a large mesh is fixed and at most half its faces can change.
  It retains the full ordered vector of losses, including pinned faces,
  for every trial. This preserves the floating-point reduction order and
  line search. The initial and final checks use the entire mesh.

### Integration observations and next comparison

The cooperative prepared run at 995 completed in 66.75 s. Its 13,510
pavement quads, positions and stored UVs matched the reference hashes.
The before and after width records, influence witnesses and work counts
also matched. Three proof requests needed 13 geometric strip checks in
total. Their containment work took 5.81 s. Contact checks took 1.89 s for
7,128 pairs, compared with 20.21 s in the earlier instrumented run. Shape
correction iterations took 1.64 s. The separate random contact comparison
used 120 simple radial polygons and eight rotated rectangles per polygon
with translations up to 100 km. All 840 fast classifications agreed
with the continuous test. The other 120 went to the continuous test.

These diagnostics establish local behavior. Run the cold comparison
above with one process at a time. Compare all part hashes, active work in
both scheduling modes, edited and unchanged Update behavior and peak
memory. The harness option `--reference` switches off early layout
selection only. It still includes the shared width, contact and correction
changes. Use a preserved pre-optimization source revision for an actual
overall speed ratio. A failed baseline supplies no such ratio. Neither
aggregate 10× target is established.

## Cold network checks after adaptive repairs

The run used the isolated streets checkout based on `d223fa6e` with the
working changes. The SHA-256 of the sorted top-level backend Python file
names followed by each file's bytes was
`99c486fe0d62498a960f193785be3a03d78c5c0d1809069c6e25ecfeaa5fac87`.
Use a separate Python process per component and mode, one OpenBLAS thread,
hash seed zero and a 1 GiB system reserve. The harness drains cooperative
work without UI waits. These are numerical builds from solver inputs,
excluding OSM decoding, Blender object creation and viewport drawing.
Peak working set is the Windows high-water mark for one process.

| Case and mode | Surfaces (s) | Planning (s) | Combined with grass (s) | All numerical work (s) | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Short pair, blocking | 0.428 | 0.128 | 0.557 | 0.747 | 57.0 |
| Short pair, cooperative | 0.445 | 0.126 | 0.571 | 0.771 | 56.6 |
| Divided cross, blocking | 1.020 | 0.227 | 1.247 | 1.802 | 61.7 |
| Divided cross, cooperative | 1.001 | 0.222 | 1.223 | 1.776 | 61.5 |
| Bergamo 133 Sections, blocking | 227.54 | 77.96 | 305.50 | 343.16 | 199.6 |
| Bergamo 133 Sections, cooperative | 307.90 | 93.38 | 401.28 | 440.22 | 199.5 |
| Beijing all ten components, blocking | 2,568.94 | 347.70 | 2,916.63 | 3,458.73 | 1,324.9 |

The two synthetic networks also matched their saved controls with early
selection disabled. All 153 Bergamo parts matched the previous run and
each other on keys, owners, materials, vertex and face counts and coordinate,
index and UV hashes. The 228,285 quads include roads and grass. The most
expensive blocking surfaces were 447 (61.97 s), 995 (58.05 s), 498
(34.00 s) and 1238 (12.22 s). The earlier 560.82 s run overlapped other
work. The timing difference is indicative only.

Blender 5.2.5 read the ten controllers of the previously generated Beijing
scene through `SourceObjects.read`. The largest component contains 1,075
Sections and 508 intersections. Its solver input SHA-256 is
`181f670909833eaed02cd7c1dc7349e343295cbc9deb7ee2197384bc23a7ce25`.
Use this input instead of the earlier 1,072-Section diagnostic network.
All ten components total 1,091 Sections. The nine smaller ones matched
between blocking and cooperative builds. The largest has only been checked
in blocking mode in this series. All 1,484 part keys matched the saved
scene inventory. Compared to the earlier Blender version of the scene,
21 part counts differed and total quads fell from 2,884,963 to 2,877,962
(0.24%). Equal counts alone do not prove equal surfaces. NumPy emitted
three conditioning warnings during polynomial fitting. The residual checks
remained enabled and preparation completed.

The dominant Beijing surface tasks were 185 (760.28 s), 553 (454.17 s),
122 (210.61 s), 856 (126.40 s) and 784 (81.57 s). Rejected initial cuts
at 122, 784 and 1132 are included in these measurements. The first two
owners together took 47.3% of all Beijing surface time. Examine their
attempts and the changed island at 185 before further broad deployment.
The original saved scene used 22,537 pavement and 664 grass quads there.
The new build used 23,980 and 320. Compare the actual boundaries, slopes
and rendered surfaces before accepting that change.

The regression suite passed 235 tests. Every unchanged Update rebuilt zero
tasks. For changed inputs call `verify_edit(network, edited, cooperative=...)`
in [the comparison harness](../tests/profile_street_quad_layout.py) in
both modes. Increasing Section 2 width by 0.10 m in the short pair rebuilt
11 tasks and changed three parts. Moving the second point of Section 1277
by +0.05 m in X in Beijing component 1277 rebuilt 12 tasks and changed four
parts. Both matched a fresh build after each edit and a second Update was
clean. The reports are under `artifacts/streets/junction_layout/bounded_*`.

The larger Bergamo component, full Beijing cooperative parity, visual
qualification and matched pre-optimization timings are still outstanding.
The results so far fall well short of the desired order of magnitude.

## Single islands and repeated height evaluations

The December 14 diagnostics use the 1,075-Section input above. All site
numbers below identify test data. The selectors use physical geometry
and source proofs. Two of six single-island groups in that plan entered
the new trials. The other four kept the ordinary order.

### One-sided paired entrances

[One-sided charts](../way/street_network/python_backend/one_sided_charts.py)
count neighboring chord lengths whose ratio exceeds eight, including the
cyclic closing pair. Try an earlier layout only on a prepared one-sided
pair with a real separator, one hole, and at least eight such jumps
affecting at least one eighth of each rim. Check again after strict
normalization. A failed trial restores the ordinary strict-first sequence
at the product level, including when a later height or attachment check
rejects the new chart.

The candidate uses the existing bounded resampling ledger once. Keep all
physical profile vertices, source strips, original curve witnesses, hole
tips and plateau conditions. Recheck the independent 2 mm complete-width
budget and the analytical curve allowance. Limit additional projection
to 0.4 mm. Decline if either derived rim still has frequent jumps. Try
the cut family that uses existing boundary vertices. The one-sided
physical and stored mesh quality checks still apply.

At 553 the strictly normalized exterior had 139 jumps on 768 chords.
The separator had 136 on 706. The derived rims had three on 218 and
zero on 128 before analytical sampling. The integrated surface used
the early candidate without fallback. It reproduced all 5,463 pavement
and 434 grass quads, the vertex coordinates, indices, materials and
planar UV hashes from the cold reference. The maximum measured pavement
slope was 0.176. One replay took 52.29 s during concurrent profiling.
The earlier blocking run recorded 454.17 s. Retime both in isolation
before quoting a speedup.

### Paired compounds with a short island cut

[Island layouts](../way/street_network/python_backend/island_quad_charts.py)
consider a single hole in a width-certified compound with claims, paired
source intervals, at most 4,096 boundary points, and a neighboring
exterior edge ratio above 64. Exclude extended pools and native circle
layouts. Inspect the proposed source-normal cuts on the analytical sample.
For a cut strictly inside an island edge at fraction f, let u = min(f, 1−f).
When 64u < 1−u, the cut creates a ratio above 8². This indicates potential
repair cost. It proves nothing about physical feasibility.

Try the existing source-normal construction with vertex reuse and the
additional energy repair enabled from the first attempt. It still runs
ordinary correction first and can continue from its rejected mesh.
[Source-normal recovery](../way/street_network/python_backend/physical_hole_recovery.py)
checks full-width containment before and after the chart, with a bounded
proof cache local to the attempt. Keep the whole ordinary product route
available after any candidate rejection.

At 185 the first layout proposed a split at f ≈ 0.003084, producing a
1.50 mm chord and a 323:1 jump. Choosing an existing vertex alone did
not qualify. The ordinary trace rebuilt the same 23,521-cell construction
three times. Only the last attempt continued into the additional repair.
It used 500 power-one relaxation steps, further rotations and grading, and
a banded grass disk. Both the ordinary replay and a diagnostic trial with
altered cut ordering, local correction and faster field evaluation matched
the current cold hashes for 23,980 pavement and 320 grass quads. Maximum
sampled slope was 0.12844836. The trial still traversed repeated failures.
It is **not** a timing of the final selector. The experimental dynamic
correction was not enabled in the checkout. The older Blender island
comparison remains open.

### Height calculation

[Boundary fields](../way/street_network/python_backend/surface_fields.py)
keep one projection and weight per physical edge. Store the polynomial
pieces in consecutive columns per edge. Evaluate the two endpoint jets once,
then evaluate only interior projections with bounded gathers. Binary
search uses the original parameters and takes the right branch on an exact
interior knot. An edge ID added to a floating-point parameter could erase
a very short interval. Keep the existing fit tolerances, physical query
batch, Horner arithmetic and edge reduction order. The mapped curb resolver
shares its inverse station map and exact knot lookup across the chords of
one carrier. The original source knot still wins on an exact parameter tie.

On the archived 553 chart a prototype evaluation at 5,879 positions took
0.52–0.71 s versus 9.12 s for the earlier evaluator. The height arrays were
identical. This measurement excludes construction and all other stages.

### Next comparison

1. Use the isolated checkout's tests directory. Run the boundary jet,
   mapped rule, separator, physical hole, banded grass, direct layout and
   source energy tests. The two focused sets passed 56 and 16 tests.
2. Use a fresh process per owner and variant, one OpenBLAS thread, hash
   seed zero and the 1 GiB system reserve. Reconstruct the network with
   Network.from_dict from `junction_layout/beijing_1.json`. To replay
   only these compounds, stop at the first JunctionOwnership.surface_steps
   after planning. Keep the network and products together to preserve
   object identity. The local trusted diagnostic snapshot is
   `junction_layout/beijing_1_fresh_plan.pkl.gz`. Rebuild it after input,
   planning or class changes. It is not a distributable asset. Never
   unpickle an external input.
3. For each fresh BuildContext with a new pattern library, use
   compare_surface with reference and sparse. Check the early policy
   name and rejection details. Compare both pavement and grass after
   apply_mapping with PlanarMapping to `bounded_beijing_1_block.json`.
   Inspect 185 first. Check all coordinates, indices and UV hashes.
   Reference disables early layouts only. Preserve an independent
   pre-change baseline for the overall comparison.
4. The costly work remaining at 185 is the global rotation and relaxation
   of the accepted seed. Measure the effect of this before broadening
   eligibility. Retain the cold city, Update, visual, memory and
   progressive checks above. No 10× city result has been established.

## Matched replays after integrating single-island selection

The December 14 runs used separate processes in sequence, with the same
input digests, one OpenBLAS thread, hash seed zero and a 1 GiB reserve.
Both variants used the new boundary field evaluator. Reference disabled
early layout selection only. The Beijing rows measure fresh surface
construction on the same prepared plan. They exclude planning, separate
grass tasks, UV assignment and Blender publication.

| Beijing owner | Reference (s) | Early selection (s) | Speedup | Pavement / grass quads |
|---|---:|---:|---:|---:|
| 185 | 809.24 | 341.58 | 2.37× | 23,980 / 320 |
| 553 | 526.92 | 20.08 | 26.24× | 5,463 / 434 |
| Both | 1,336.16 | 361.66 | 3.69× | 29,443 / 754 |

Both early policies succeeded without fallback. For each owner the
coordinates, face indices, planar UV hashes, owner, material and counts
matched between variants and against the saved cold numerical run. The
peak slopes were 12.845% and 17.600% respectively. Each time is one
observation. The older Blender island still needs a visual comparison.

| Cold network | Mode | Surfaces (s) | Including planning and grass (s) |
|---|---|---:|---:|
| Short pair | Reference / blocking / cooperative | 0.491 / 0.489 / 0.516 | 0.626 / 0.626 / 0.659 |
| Divided cross | Reference / blocking / cooperative | 0.985 / 0.998 / 0.954 | 1.231 / 1.299 / 1.213 |
| Bergamo 133 Sections | Blocking | 185.23 | 266.79 |
| Bergamo 133 Sections | Cooperative | 282.82 | 404.36 |

All five short-pair parts, twelve cross parts and 153 Bergamo parts
matched the earlier cold hashes in both scheduling modes. Every unchanged
Update rebuilt zero tasks. The cooperative Bergamo run spanned a monitoring
interruption. Its 2,007 s wall time is unsuitable for a scheduling comparison.
The Bergamo reference stopped at junction 995 with
`Station repair exceeds the quad shape limits`. Keep that failure in the
coverage record. There is no completed reference time for this component.
The enabled route completed 995 in 45.87 s in blocking mode.

The reports are under `artifacts/streets/junction_layout/matched_*.json`.
The next design problem is reducing the repeated full-mesh relaxation of
the successful 185 layout. The entire 185 task accounts for 94% of the
two optimized surface times. Recheck quad quality and the interior surface
if the seed or relaxation changes. A full matched city benchmark still
requires an independently working baseline and the larger components.

## Local repair of a single island with uneven sampling

The December 15 numerical design trial used the fresh Beijing plan for
owner 185, a compound with seven members. Its 15 ordinary radial blocks
contained 23,521 pavement quads before assembled correction. Of these,
1,044 failed the shape limits. The largest edge ratio was 80.01. The
earlier solver optimizes whole blocks, then the whole pavement repeatedly.
The trial spends most of its fitting work on the much smaller set of
vertices incident to the remaining poor cells.

### Selected construction for integration

1. Offer a separate candidate before `existing_island_steps` using the
   same two geometric preconditions, source proofs, existing-vertex cuts,
   even-sided partition and common rim samples. Keep both the previous
   island candidate and ordinary product as fallbacks. Start each attempt
   on the original group so even a rejection during height solving or
   publication can recover. Keep the candidate opt-in until qualified.
2. Fill the blocks with direct radial layers at 1.25 h and a median inset
   multiplier of 4/3. Skip individual leaf fitting. Use six passes of the
   compact shape energy above with disjoint edge rotations at the end of
   each pass. All exterior and island vertices remain fixed.
3. Use the fixed-rim edge bounds to identify incompatible boundary pairs.
   Insert one five-quad collar in each incident face. Mark faces above
   ratio 7.85 or below corner sine 0.045. Free only their non-rim vertices.
   Include every face incident to a free vertex and pin all other vertices.
   Restrict the existing damped log-length and angle solver to this patch
   for up to 32 steps. Check the entire region in both coordinate precisions.
   In this trial three collars and 502 local faces with 281 free vertices
   sufficed. The fit took 12 steps.
4. Split internal edges longer than 2 h into thirds using shared edge IDs
   and cached quad patterns on both sides. Preserve all original vertices.
   Redistribute new vertices and three rings of their neighbors with the
   physical boundary locked. Include the incident faces of every free
   vertex. Apply one more local fit if needed. Recheck area, oriented
   incidence, Euler count, ordered seams, cell budgets and both precisions.
   Bound selected edges, patch size and temporary allocations before use.
5. Grade the shared island rim. Try the longitudinal grass bands directly
   and reconcile extra chord points with the conforming pavement templates.
   Retain complete source-width certification, physical height constraints,
   join, slope, drainage, publication and product checks. Preserve generator
   yields and invalidate the surface cache when enabling the policy.

### Decision evidence

| Prepared 185 pavement | Quads | Longest edge | Peak slope | Largest sampled height difference |
|---|---:|---:|---:|---:|
| Ordinary | 23,980 | 2.59 m | 12.845% | Reference |
| Original seed with local correction | 23,694 | 2.64 m | 12.743% | 17.56 mm |
| Compact radial seed | 15,938 | 3.15 m | 12.079% | 13.38 mm |
| Compact with long-edge splits | 16,946 | 1.72 m | 12.605% | 9.05 mm |

The selected trial kept all 3,428 exterior samples exactly. Differences
on the 194 island samples were below 2e-13 m. Grass retained 320 quads.
Both original source guide domains survived. Section 127 had two interior
guide vertices instead of three, and Section 128 kept ten. The reported
height constraint violation was zero. Maximum entrance grade was 1.34%.
The shared crown ceiling was 80 mm. In both directions, querying the
opposite bilinear surface at vertices and face centers gave a 95th
percentile below 0.40 mm. Of 85,474 probes, 102 differed by over 5 mm.
Inspect the tight curb and the guide coverage visually before promotion.
These differences are samples and do not bound continuous error.

The prototype used a separately prepared long-edge split during one
timed replay. The split and local fit took about 0.6 s separately. The
76.16 s process timer included loading the plan and omitted that split.
Discard the run interrupted overnight. No integrated speedup follows
from these observations. Rerun fresh including every step, failed attempt
and fallback. Compare blocking and cooperative buffers, Update, UVs,
rotations, both cities and synthetic inputs as described above.

The exploratory scripts and numerical buffers are under
`artifacts/streets/junction_layout`. The construction experiments are
`island_patch_design.py`, `length_trial.py` and `test_island_band.py`.
`island_probe_diff.py` compares the prepared products. They rely on
local diagnostic inputs and temporary test substitutions. The production
implementation should have no dependency on these files.

### First integrated candidate

[The integrated island layout](../way/street_network/python_backend/compact_island.py)
now runs under the benchmark's `--compact` option in the development
checkout. It requires the existing single-island selector. It precedes
the previous candidate and the ordinary product, so a failed height or
publication check can still fall back. The default import policy is unchanged.
The numerical implementation uses no external mesh samples. For the
diagonal three-ring smoothing step it admits at most 8,192 incident faces.
The coupled local fit has a separate 4,096-face limit. Split at most
512 long internal edges. Cap pavement at 20,000 cells and grass at
8,192 cells within the caller's combined budget.

The first controlled attempt at Beijing 185 included all construction
and long-edge splits from a fresh context on the prepared plan. It took
85.02 s, with 321.3 MiB peak process working set. There were 244 split
edges and 6,232 incident faces in redistribution. The two local fits used
502 and 453 faces. The 16,946 pavement and 320 grass quads passed the
product checks. Maximum physical slope was 12.605%. The exterior matched
the previous surface exactly. The largest coordinate change on the island
rim was 1.14e-13 m. Compared with the selected numerical prototype the
pavement face stream was identical and the largest sampled vertex height
change was 0.0044 mm, rounded up. The implementation uses the network's
actual spacing throughout.

This diagnostic called one candidate directly. It excludes planning,
policy retry, UV assignment and Blender publication. The historical
809.24 s reference is indicative only. For comparable timings, run
`compare_surface` with `variant='compact'` through the entire product
dispatcher, then use fresh network runs for both aggregate targets.
The 17 tests in `test_python_street_compact_island`,
`test_python_street_conforming_boundary_refinement` and
`test_python_street_hole_banded_chart` passed. The rectangle tests isolate
the planar construction with synthetic admission and width proofs.
The real owner trial used the actual source checks.

For the next matched comparison, the local diagnostic launcher
`integrated_island_probe.py` in the same artifacts directory accepts
`185 matched_compact185`. Set the checkout's tests directory on
`PYTHONPATH`, OpenBLAS threads to one and the hash seed to zero.
Its `controlled_island185` report is the direct attempt described here.
Inspect both scheduling modes, edits, UVs and the two height-sensitive
locations before enabling the policy. Keep the two city benchmarks and
the independent baseline requirement above.

### Dispatcher and visual checks for the integrated single island

The prepared Beijing 185 surface selected `compact_island_steps` on its
first attempt. The blocking replay took 62.14 s and peaked at 320.5 MiB.
The earlier 809.24 s reference divided by this observation gives 13.02×
for one surface. The controlled candidate took 85.02 s, illustrating the
timing variability. The cooperative replay manually advanced the same
numerical generator with a short sleep every ten advances. It spent
99.08 s in computation and 100.91 s overall. Among 14,186 advances,
the 99th percentile was 43.6 ms and the longest took 2.08 s. Profile
the long advances before drawing conclusions about GUI responsiveness.
Pavement and grass coordinates, face indices, planar UVs, ownership and
materials matched exactly across the three compact runs. The timings
exclude the preceding plan, UV assignment and Blender publication.

All 54 focused regression tests passed. Cold compact runs of the short
pair and divided cross matched all 5 and 12 earlier parts respectively
in both scheduling modes. Unchanged Update rebuilt zero tasks. Changing
the short pair length from 6 to 6.1 m changed the same junction and two
roads in both modes and matched fresh construction. These two fixtures
do not select the single-island layout.

For visual inspection, use the rendering script with `--samples 4` and
`--focus 861 -519 10` or `--focus 928.3 -480.63 10`. The latter
arguments give ground X, Y and image width in metres. The corresponding
folders in `junction_layout` are named `curb_ordinary185`,
`curb_matched_compact185`, `bank_ordinary185` and `bank_matched_compact185`.
The 10× curb render shows some radial shading in both variants. The
bank render shows a thin new dark line in the compact layout at 10×.
It was not apparent in the neutral real-scale view. At the line,
compact face 12898 projects a diagonal from pixel (505,359) to (508,420).
Its opposite corner normals differ by up to 6.57° at real scale and
56.75° at 10×. The reference patch reaches 3.64° and 32.46° respectively.
At 10× one compact corner faces away from the grazing light. This is
consistent with the diagonal shadow. Evaluate a general local warp
criterion after height fitting before promoting this candidate.
Check the full physical surface, both precisions and source conditions
after any refinement. The aggregate city targets remain open.

### Reducing twist without transferring the crease to another quad

The first experiment used the stored compact Beijing 185 surface.
The integrated opt-in version is described below. At the intersection
of the two diagonals of a convex quad ABCD in plan, write
`A + u(C-A) = B + v(D-B)`. Set `s = C-A`, `t = D-B` in XY. For corner
heights relative to the datum, the signed difference between the two
interpolated heights is `g = (1-u, v-1, u, -v) · z`. Define

```text
k = max(length(s)/(v(1-v)), length(t)/(u(1-u))) / abs(cross(s,t))
r = k g
```

The magnitude of r is the largest difference in gradient between
opposite corners. Each pair shares the derivative along one diagonal.
Its perpendicular derivatives differ by g times the sum of the two
inverse distances to that diagonal. This agrees with the existing
corner matrices to within 4e-15 on this mesh. No lighting direction,
camera, site ID or triangulation enters the calculation.

Seed on faces with `|r| > 0.06` and `|g| > 1 mm`. Include one ring of
neighboring vertices and score every incident face. Lock physical rims,
all vertices of faces with two or more rim vertices, and all original
body core samples. For each free coordinate limit upward and downward
changes separately to 5 mm, the height envelope, and 49% of the
distance in height to each neighbor in that direction. An equal-height
edge pins both ends. This preserves existing descending paths. Also cap
motion at 95% of the available slope margin divided by the sum of the
four corner gradient coefficient vector lengths, taking the minimum
over incident corners in both physical and stored coordinates.

Minimizing the largest twists alone moved the visible line to an
adjacent face. Instead let `h(x,b) = max(|x|-b,0)` and minimize the
sum over affected faces of
`h(r,0.03)^2 + 15 h(r,max(0.03,|r_initial|))^2`.
The second term discourages making a nearby face worse. Add a height
penalty `0.01 sum_i D_i delta_i^2`, where for the signed rows R mapping
heights to r, `D_i = sum_f |R_fi| sum_j |R_fj|`. The prototype takes 48
projected steps using the gradient of half the objective divided by
`16 (1 + 0.01) D_i`, with extrapolation `j/(j+3)` at step j starting at
zero. Return the final projected solution. Work only on affected rows
and bound local allocations before computing the corner matrices.

On the stored pavement this changed 103 heights, by at most 4.775 mm.
The diagonal gap decreased from 11.39 to 7.79 mm. The line disappeared
from the 10× bank render without a line appearing on the neighboring
face. The 12 original core nodes and 3,622 rim nodes remained fixed.
The source constraint residual and maximum drainage fill were zero.
Maximum physical slope was 12.6051% under a 13.0370% limit. The stored
slope stayed below 12.592% at exaggerations 0.1, 1 and 10. The count of
faces above 0.04 decreased from 57 to 48, while the 99th percentile
of absolute r rose from 0.0198 to 0.0211. This is a local tradeoff.
There is no citywide quality or performance result from this test.

Reproduction files in the local diagnostic directory are
`trial_local_warp2.py testwarp2185` and `warp185_core_test.py`.
The latter reconstructed the original hard constraints from the plan
and reproduced the rendered coordinates exactly. Compare
`bank_matched_compact185/relief.png` with `bank_testwarp2185/relief.png`.
For integration, apply only to the opt-in compact single island after
publication correction and before rebuilding the final physical query.
Keep the original if the result fails any physical, stored, drainage,
entrance or body check, introduces severe twists or fails to improve
the objective. Recheck actual fresh products, both scheduling modes,
UVs, render views and costs before deciding whether to enable it.

### Integrated island warp check

[The correction](../way/street_network/python_backend/island_warp.py)
runs only for CompactSingleIsland with source body guides. It considers
up to 4,096 local faces within a pavement of at most 20,000 cells. Every
entrance face stays fixed. Reject any increase in peak twist, any new
face above 0.06, or an increase greater than 0.001 on an existing face
that ends above 0.06. The last condition allows small redistribution.
For example, one face went from 0.08947 to 0.08976 in the prototype.
The solver also requires an improvement in the penalized objective.
It checks physical and stored slopes, drainage and hard profile rows
before the final query is built. Default import selection is unchanged.

In the fresh Beijing 185 replay on the prepared plan, blocking took
74.96 s with no fallback and a 320.4 MiB process peak. The cooperative
generator took 88.11 s of work and 90.00 s elapsed, with 14,200 advances,
a 51 ms 99th percentile and a 1.74 s longest advance. The outputs matched
on all pavement and grass hashes including planar UVs. The 16,946 pavement
quads matched the prototype exactly in coordinates, indices and UVs.
The correction alone took 0.20 s on the stored mesh. New real-scale and
10× bank views showed no diagonal line. All 58 focused tests passed.

See the local reports `warp185.json`, `cooperative_warp185.json`,
`bank_warp185` and `curb_warp185`. The timing runs overlapped some tests
and rendering. Use them for functional verification only. The 809.24 s
historical reference and this replay cannot establish the aggregate
speedup. The cold city benchmarks, including planning, remain outstanding.

## Assembled radial blocks for a single exterior

### December 15 numerical design decision

Trial a compact surface for large, width-certified junctions without
islands. Several expensive attempts fit the same rim block by block and
discard the result when one block fails. The alternative builds direct
quad rows on each visible block, joins the rows, then allows internal
partition edges to move. The physical boundary, profiles and source
references stay fixed. Production selection remains unchanged.

Use the analytical sampler with the requested curve tolerance and spacing
h. Keep the ordinary ownership cuts and visibility proof. Cap sampling at
2,048 exterior points, decomposition at 48 blocks and construction at
min(8,192, caller budget) quads. Reject growth before allocation. The trial
uses the following operations from
[compact quad charts](../way/street_network/python_backend/compact_quad_charts.py)
and [compact islands](../way/street_network/python_backend/compact_island.py).

1. Assemble radial blocks with `radial_only=True`. The internal row spacing
   is 1.25 h with median inset 4/3. Keep all existing seam keys.
2. Run up to six passes of distribution and pair rotation. Stop when no
   face exceeds edge ratio 7.85 or falls below corner sine 0.045, or
   when at most five such faces remain after at least two passes.
3. Insert collars at conflicting fixed samples once, sharing the existing
   64-face allowance across the attempt. Fit only free vertices incident
   to the marked faces. Include every face incident to these vertices.
   Bound each fit to 4,096 faces. If the result misses the physical or
   float32 shape limits, restart from the same post-collar coordinates
   with one extra ring of movable vertices. Pin the rim again. Skip an
   empty or unchanged second set. Keep this retry optional so the existing
   single-island policy retains its original behavior.
4. Subdivide only long shared edges over 2 h using conforming quad
   templates. Limit this operation to 512 edges and the remaining cell
   allowance. Repeat local fitting only if necessary. Check both precisions
   for positive corner determinants above 1e-10, edge ratios at most 8 and
   corner sines at least 0.03. Require oriented edge pairing, unchanged
   boundary coordinates, Euler characteristic and covered area.
5. Return the original partition, samples and boundary references with
   `source_width_visibility` and a populated `fixed_rim_compound_recovery`.
   The latter forces drainage and entrance checks even below the slope cap.
   Without this check the trial at 778 left a 1.857 mm depression.
   Retain body constraints, publication correction and product assembly.
   Run the existing guarded twist reduction for this candidate when body
   guides exist. Restore the unmodified heights if correction is declined.

For the next integration use the opt-in source-height comparison route.
Factor out the shared physical eligibility checks from `early_policy`.
Require one exterior without holes, full-width proof and at least 256 h².
Exclude extended, finite, one-sided and special source pools, original
circle fillets and ordinary source pool closures. Defer contacts shorter
than four times the largest float32 coordinate spacing on the rim.
Two such cases had contacts shorter than a single coordinate step in stored coordinates.
The cutoff is a conservative cost heuristic. Physical acceptance remains
the responsibility of the full solver.

Offer the candidate when no early policy exists, or before the reflex
policy when the largest ratio of adjacent rim lengths in either direction
exceeds 16. Keep the previous compact and sparse attempts in order after
a decline. Preserve longitudinal, filled and island choices, and keep the
standalone builder's behavior separate from the source-height experiment.
The factor 16 is a provisional routing threshold. A missed candidate can
cost several seconds. Include every failed attempt in the aggregate timers.

### Prepared Beijing observations

The diagnostic used the 1,075-Section plan and called one full product
attempt per case. Earlier counts come from `bounded_beijing_1_block.json`.
The last column times the proposed product only, before optional twist
reduction. The experiment excludes fresh planning, the dispatcher retry
sequence, subsequent UV work and Blender publication.

| Junction | Earlier quads | Trial quads | Trial seconds |
|---|---:|---:|---:|
| 68 | 2,058 | 1,541 | 1.91 |
| 317 | 2,779 | 1,939 | 4.21 |
| 325 | 3,566 | 2,208 | 3.89 |
| 343 | 3,088 | 2,332 | 4.93 |
| 778 | 2,670 | 1,214 | 2.27 |
| 784 | 10,101 | 3,823 | 6.19 |
| 1132 | 2,600 | 1,304 | 4.42 |
| 1229 | 2,429 | 1,860 | 5.31 |
| Total | 29,291 | 16,221 | 33.13 |

Measured drainage fill was zero for all eight. The proposed selector
also leaves two explored cases on their earlier routes. At 486 the
direct attempt succeeded in 1.34 s. At 794 it failed during visibility
decomposition after 4.95 s. Both have adjacent length ratios under 16
and existing reflex candidates. The 133-Section Bergamo plan offers
longitudinal or filled routes for its two large certified exteriors.
This experiment gives no Bergamo speed estimate.

On 68 the narrow fit exhausted 32 steps on 81 incident faces. The wider
retry succeeded in nine steps on 116 faces. At 784 the narrow fit
succeeded in eight steps on 171 faces and widening it unconditionally
failed. In the 68 curb patch, the comparison sampled a 33 by 33 grid
at 0.1 m spacing around the trial vertex with the largest discrepancy.
Among 873 points inside both shapes, the 95th-percentile absolute error
against the analytical height field decreased from 31.71 to 1.73 mm.
The maximum decreased from 40.52 to 5.68 mm. The analytical field is a
local diagnostic where body constraints permit it. The 95th-percentile
edge ratio increased from 3.76 to 4.71. The two exaggerated Blender
views show fewer abrupt changes at this curb.

The separate twist probe reduced the maximum gradient difference on 317
from 0.161 to 0.112 with at most 1.54 mm of motion. At 1132 the correction
declined and left the surface intact. Its 99th-percentile twist rose from
0.056 on the old surface to 0.070 despite a lower peak. Review that
entrance at real scale and 10× before considering default use.

Run the local diagnostic in `artifacts/streets/junction_layout` with the
tests directory on the Python path, one OpenBLAS thread and hash seed zero.

```text
python -B probe_assembled_fan4.py all 343 486 794 325 778 68 784 1132 317 1229
```

It reads a trusted local plan. Use `fan_review.py` and
`review_height_areas.py` for the earlier stored per-policy comparisons.
The 44.6% reduction applies to the eight selected meshes. A matched
comparison still needs both city networks, synthetic fixtures, scheduling
parity, Update, UVs and peak memory. Keep planning and grass in the
second performance total.

### Integrated disk experiment and remaining geometry question

The compact source-height dispatcher now tries `compact_fan_steps` in
[compact_quad_charts.py](../way/street_network/python_backend/compact_quad_charts.py)
under the selection rules above. The standalone projection path retains
its existing choices. The two-stage fit records the first attempt under
`narrow_attempt` if it widens the patch. The guarded height correction
ran on 68, 317, 778 and 784. Ordinary imports retain their prior selection.

The local `verify_fan_dispatch.py 68 784 1132 317 1229 343 325 778`
replay through the product dispatcher took 26.40 s for the eight prepared
blocking surfaces. All eight selected the fan without fallback. Individual
manual advances of the same generator, with a sleep every ten advances,
reproduced the exact positions, quad indices and published planar UVs.
All eight meshes passed both shape checks and had zero measured drainage
fill. These runs precede the change to interval batching below. They
exclude the network plan, separate grass tasks and publication time.

The oblique views around (1988, −80) at 1132 look similar at actual height.
At 10× a small angular shading transition appears near the right curb
in the new view. Inspect `focus1132_raw_sparse_1132/relief.png` and
`focus1132_integrated_fan_1132/relief.png` before promotion. Determine
whether a local change in quad density or orientation can preserve that
transition without moving fixed heights. Keep the candidate opt-in.

The finite containment proof now computes intersections for bounded groups
of segments sharing the same polygon. It preserves duplicate crossings,
the scalar parallelism test and full capsule coverage for each excursion.
Against the scalar station loop, 64-segment batches on 16, 128 and 512
polygon edges were 8.64×, 5.67× and 2.00× faster in a local microbenchmark.
At 2,048 edges with 16 segments the ratio was 0.99×. These figures apply
only to generating interval midpoints. A regression compares both interval
endpoints and inside and outside proofs against the scalar implementation.

After batching, 39 focused tests passed. The two cold synthetic networks
retained all 5 and 12 part hashes across the reference, compact blocking
and compact cooperative builds. Neither fixture selected the fan. Changing
the short pair from 6 to 6.1 m matched fresh construction in both modes.
The junction mesh and roads 4 and 5 changed. Check an actual fan edit,
both full city workloads and the unresolved Bergamo reference before
drawing conclusions about aggregate performance.

### Curvature refinement for steep compact fans, December 15

The right curb near (1991, −80.2) on Beijing 1132 has a rapid variation in
crossfall. The vertices at the angular shading change agree with the
unconstrained boundary field. A nearby 0.424 m edge misses that field at
its midpoint by 1.97 mm. The largest diagonal twists occur elsewhere.
A height-only correction declined this surface. More accurate sampling
between the existing height controls helped here.

#### Proposed construction

Use a single optional pass on CompactFan immediately after the boundary
field and exact rim heights are assigned, before slope and drainage
correction. Keep the original mesh available. First check the diagonal
gradient differences r and gaps g from the twist section. As a provisional
cost filter require more than 1% of the faces with both |r| above 0.06
and |g| above 1 mm. On the eight prepared analytical seeds only 1132
passed, with 16 out of 1,304. This is a selection heuristic. The candidate
must still meet all physical constraints. Leave the other charts untouched.

Compute the four gradients of each bilinear quad using
`corner_matrices` once. Let G(v) be the arithmetic mean of incident
corner gradients at v. For each interior edge from a to b denote by J
the larger of the two differences in incident gradient at its endpoints,
measured by the Euclidean norm. Match both sides at the same endpoint.
With d = b − a in XY and mesh spacing h, use

```text
C = abs(dot(G(b) - G(a), d)) / 8
B = J length(d) / 8
S = max(C, B / 2) / (0.002 h)
```

C estimates midpoint error from the end derivatives of a quadratic.
B also responds to an abrupt change across the edge. Set S to zero for
edges shorter than h/4. Flag S > 1. Score each vertex by summing
min(S,3)² over all incident interior edges. Visit vertices in descending
score with stable index ties. Skip rim nodes and nodes with no flagged
edge. Select a node if no neighbor on a flagged edge is already selected.

Bisect each edge with exactly one selected endpoint. Every face has an
even number of label changes around its boundary. Both ends of every
physical rim edge remain unselected. Create a single shared midpoint per
undirected split edge and apply one of four direct patterns.

- Zero splits retain the existing quad.
- Two opposite splits join their midpoints to form two quads.
- For adjacent splits AB and BC, use midpoints P and R and the mean O of
  the four parent corners. Emit (A,P,O,D), (P,B,R,O), (O,R,C,D).
- Four splits join the four midpoints to O, one quad at each corner.

Use one ring only. Free each new point and the original interior vertices
of every replaced face. Fit all incident faces with the existing bounded
planar distribution step. Pin the remaining vertices and all rim samples.
Check physical and stored quality, seam equality, oriented edges, area
and Euler characteristic. Sample the original field at changed or new
positions only. Preserve the exact heights on the rim. Continue through
the ordinary profile, drainage, slope, twist and publication checks.
Keep the original if the optional trial cannot qualify. The successful
1132 trial required no additional collars or fitting. Bound prospective
growth before allocation to one third of the original cell count and the
existing 8,192-cell maximum. Limit split edges to 512. Yield between
blocks of work. Treat all these limits as optional work budgets.

#### Decision evidence

The three layouts below used the same analytical reference. The global
probe uses the union of both original sets of face centers. The curb
probe uses a 31 × 31 grid at 4 cm spacing clipped to the pavement.

| Layout | Quads | Global p95 / max error (mm) | Curb p95 / max (mm) | Peak twist | Faces above 0.06 |
|---|---:|---:|---:|---:|---:|
| Earlier sparse | 2,600 | 0.926 / 6.293 | 0.750 / 1.423 | 0.138 | 22 |
| Compact fan | 1,304 | 1.121 / 9.274 | 0.865 / 1.937 | 0.106 | 16 |
| One-ring bisection | 1,682 | 0.630 / 2.692 | 0.627 / 1.042 | 0.065 | 1 |

The selected design split 211 edges around 46 selected vertices. It
moved 241 existing vertices, preserved rim XYZ exactly, and gave zero
drainage fill and a 16.52% maximum slope under the 17.60% limit. The
95th-percentile edge ratio was 3.34 versus 5.40 on the earlier sparse
surface. The maximum increased from 7.69 to 7.84, below the limit of 8.
A three-way split trial used 1,716 cells and reached peak twist 0.141.
Moving three rings under bisection increased the curb p95 to 0.942 mm.
In Blender at 10× the right curb is smoother with the one-ring version.
A short shaded transition remains visible near the opposite curb.

The local geometry diagnostic is `review_star_rings.py star1_1`. Its
`focus1132_rs_star1_1/relief.png` uses the same camera as the previous
two views. The diagnostic recomputed the entire height field and ran
one product attempt. Integrate and verify the selective update before
using this comparison for timing. No default selection changes follow
from this experiment.

#### Other high-cost geometries

The earlier Beijing component report attributes 210.6 s to 122 and
126.4 s to 856. The first is a five-member compound with two islands.
Its early hole partition rejected all orientations during visibility
decomposition. The second has a single island with original circular
fillets excluded by the current compact island selector. Keep these
distinct when testing cut choices and reusing failed work. Neither is
eligible for single-exterior curvature refinement.

### Integrated curvature pass and radial batching

The [optional curvature pass](../way/street_network/python_backend/fan_curvature.py)
runs on CompactFan after sampling the field and the exact boundary. It
rejects excessive growth before allocating the new mesh. It evaluates
heights only for new and moved points, checks planar quality in both
precisions and requires fewer severe twists. If the refined chart fails
grading, the same incoming conditions and original height seed remain
available for ordinary grading. Source-body checks, publication guards
and the optional final height correction still apply.

In the eight-owner prepared replay, 1132 selected 46 vertices and
resampled 619 heights. The first pass reduced severe twists from 16 to
5. The final guarded correction left one. The coordinates, quad indices
and planar UVs matched the one-ring prototype exactly. The other seven
meshes matched their unrefined compact versions exactly. All eight
matched between blocking and manually advanced cooperative builds.
Measured drainage fill was zero. The combined pavement count was 16,599,
down 43.3% from 29,291. Blocking took 28.47 s on the prepared inputs.
The artifact launcher is `verify_curve_dispatch.py` with the eight
junction numbers from the previous table.

A second fixture retained the four source junctions 1124, 1132, 1155
and 1156 and all ten incident Sections. Keeping the two far junctions
avoids an artificial overlap at the cut. In `edit1132_full.py`, moving
the penultimate point of Section 562 by 5 cm in X rebuilt 22 of 67 tasks.
The result matched a fresh build and a repeated Update rebuilt zero
tasks. Both scheduling modes agreed. This smaller network used the fan
without triggering the optional curvature pass. A separate analytical
hill regression exercises selective sampling with the pass enabled.

[Radial transitions](../way/street_network/python_backend/quad_charts.py)
now evaluate the three possible insets together for up to 64 windows.
Scalar dot products retain the original visibility decisions. Rank with
the original rounded ratio and stable tie order. Isolated median times
over three runs on elliptical rims with 32, 128 and 512 samples improved
by 1.97×, 2.20× and 1.98×. All coordinates and indices matched exactly.
The eight numerical products and published UVs also matched the previous
buffers in both modes. Some runs overlapped tests. Use fresh network
timings to assess the effect on full generation.

### Bergamo component after curvature and batching

The cold blocking run `measure_fan_batch_133.py block` rebuilt the
133-Section input from its numerical source records. Input SHA-256
`6387e957ac421751a2cdde76434d3b7c` (prefix) matched the earlier
successful build. All 153 parts matched on ownership, material, counts,
coordinates, connectivity and UVs. Unchanged Update rebuilt zero tasks.

| Numerical work | Earlier successful run (s) | Current compact trial (s) |
|---|---:|---:|
| Surface tasks | 185.23 | 185.77 |
| Surfaces with planning and grass | 266.79 | 267.90 |

Planning took 82.13 s and full numerical preparation 299.15 s. There is
no measurable component speedup here. The earlier reference with all
early selection disabled still lacks a valid time because it failed 995.
See `fan_batch_133_block.json`. This was a blocking component run only.

Three owners consumed 113.89 s of surface work. Junction 995 took 48.29 s
with seven members and three islands. The single islands at 447 and 498
have areas about 3 and 14 m². Those compounds took 39.56 and 26.04 s.
Neither carries the full-width proof required by the existing compact
island path. Investigate how to preserve their source coverage and all
physical boundaries while reusing subdivision and local repair. Keep
their eligibility distinct from the existing 185 and 995 contracts.

### Direct island patterns and the long-corridor decision

The December 15 design trials use prepared numerical inputs. They exercise
one complete product attempt, including the height solve, grass attachment
and pavement assembly. Keep the existing selector and fallback available
while integrating these trials behind the compact option.

| Compound | Earlier pavement + grass | Trial pavement + grass | Trial attempt (s) |
|---|---:|---:|---:|
| Bergamo 447 | 4,566 + 206 | 3,399 + 62 | 10.78 |
| Bergamo 498 | 4,166 + 127 | 3,078 + 111 | 6.92 |
| Beijing 122 | 23,111 + 13,540 | 16,154 + 2,678 | 33.23 |
| Beijing 856 | 13,578 + 2,367 | 9,192 + 2,185 | 22.60 |

Earlier counts come from the ordinary Bergamo products and the Beijing
component inventory. The trials exclude network planning, policy selection
and failed alternatives. Compare fresh runs with all attempts counted before
reporting a speedup. The complete visual comparison, cooperative scheduling
and Update checks still need the integrated implementation.

#### Preserve each type of physical input

* For a single hole in a source-region union, require the complete strip
  proof in the internal profile fragments and recheck all claimed Sections
  against the sampled partition using `source_strip_containment.certify_steps`.
  Keep the original height rules. Creating a cycle proof here would change
  those rules. For 447 and 498 the old and new rim vertices and chord
  midpoints projected onto the opposite polygon in both directions with
  maximum coordinate error below 5e-13 m. The 95th percentile pavement
  edge ratios fell from 5.53 to 3.63 and 3.95 to 3.51. Both products had
  zero drainage fill. Sampled interior differences against the other
  height field reached 7.01 and 7.78 mm. Check shaded relief at the joins.
* For a paired multi-island compound such as 122, retain
  `paired_interval_atlas.original_intervals`, full width recertification and
  the original source-body height constraints. Prefer a new trial when the
  normal cut inventory contains a very long crossing. Retain the successful
  existing path on ordinary multi-island inputs such as 995.
* For original-circle fillets like 856, require the original bank-circle
  validation, identical members, claims, owned ranges and incoming mouth
  points. Recheck all meshes in both precisions and certify all widths.
  A partial Bundle width record alone does not establish a paired terminal.
  Use the paired interval check only when its eligibility predicate holds.
  Leave the specialized single-island selector for 185 in place.

#### Split the computational layout while preserving the rim

Take analytical samples and use source-normal cuts with hole bridges and
existing vertices. Use the existing even-sided partition and common seam
samples. Fit the assembled mesh with at most six distribution and rotation
passes, stopping when no cells need work or fewer than six remain after
the second pass. Use the existing small local fit with one wider ring on
failure, then split long internal edges and recheck. Keep the direct trial
bounded by 96 blocks and 20,000 pavement cells within the parent budget.
Check every oriented edge, area, seam reference and grass attachment.

Two independent geometric effects caused difficulty at 122.

1. A 110.8 m source normal crossed nearly the entire pavement alongside an
   island. Two computational slivers of area about 7 and 3 m² accounted for
   253 of the 388 suspect faces after redistribution. Omit only proposed
   source normals longer than 64 times the requested spacing in this trial,
   then recompute visibility. The limit is a work heuristic. Never trim a
   physical Section or island. Filtering instead at eight individual road
   widths also removed two useful shorter cuts and prevented decomposition.
2. A 79 m bent block had a visibility center 68.6 m from its far end. With
   48 layers, spacing 1.25h and median inset 4/3 the maximum advance is
   80h, or 56 m for this input. Try a transverse diagonal before starting
   the rings. Rank bends over 0.35 radians in the middle three quarters
   along the principal axis. Connect to a visible opposite sample near the
   same station, requiring a minimum cut angle of 0.34 radians. Round the
   number of intervals up from length/h and match its parity to that of
   either boundary chain. Reuse identical IDs on the two sides. One
   four-sided grid of 1,255 cells and one radial end of 582 cells fit the
   original ordered rim. Reject an unsuccessful split without recursion.

#### Build the grass against the exact pavement vertices

For long disks, use the existing grass bands on the original chords.
With principal length L, area A and requested spacing h, the trial uses
ceil(L / (1.5 × max(A/L, 4h))) bands, capped by rejection above 64.
Assemble the radial blocks before local repair. Recheck the ordered rim
exactly in reverse against the pavement and audit the complete disk.

One 68.7 m island ends at an angle of about 3°. For an even end block,
pair the two banks in order from that tip to the opposite cut midpoint.
Join the tip, first bank points and first interior midpoint in a single
quad. Continue with two rows of quads along a central line. Where the
paired points are closer than twice the offset, advance their midpoint
along the tip-to-cut axis by 0.14 times the longer incoming bank edge.
Use the next pair of edges for the first offset. Keep the opposite cut
midpoint fixed. Test positivity and shape in both precisions. Exclude an
accepted tip patch from redistribution and rotations, pinning its shared
vertices. Free redistribution destroyed the initial shape in the trial.
The 19-cell tip retained minimum corner sine 0.0478 and maximum ratio 6.60
or less. The two complete grass meshes took 1,581 and 1,097 quads.

The numerical prototypes in the local `artifacts/streets/junction_layout`
folder use `island_trial.py all sbv 447 498` and
`beijing_shape_product2.py all sbvgk beijing 122 856` with the checkout's
`tests` on the module path. Their inputs are `cold995_plan` and
`beijing_1_fresh_plan`. The prototype substitutes chart builders inside a
disposable process. Pass the leaf policy explicitly in the implementation
so independent builds and cooperative yields cannot affect each other.
Retain the per-attempt memory, topology and repair bounds and fall back
to the existing product on any rejected trial.

### Integration of the fixed-rim island trial

[The integrated implementation](../way/street_network/python_backend/compact_region_islands.py)
passes the leaf builder explicitly and shares one repair budget across
pavement and grass. The compact selector offers this option for certified
single-hole unions, original-circle joins and coupled multi-hole paired
compounds. The ordinary production selector remains unchanged.

The local scripts `verify_region_islands.py` and
`verify_region_cooperative.py` take the arguments `447 498 bj 122 856`.
All four blocking products selected the new path without fallback. Times
on prepared plans were 7.13, 6.04, 33.12 and 23.55 seconds respectively.
Coordinates and quad indices of pavement and grass matched the prototypes
exactly in both scheduling modes. The cooperative replay also matched the
prototype planar pavement UVs after publication conversion. The drainage
check fixed all rims and reported zero fill for each pavement.

Thirty tests passed across the compact region, compact island, island and
bank, compact quad and direct layout suites. The new synthetic cases cover
admission, even and odd cross-cut parity, budget rejection, an acute end
with a shifted cyclic origin and a banded grass disk. Next compare the
fresh 133-Section component in both modes against `fan_batch_133_block.json`
using separate output names. Check the changed parts and shaded relief
before widening selection. These owner timings exclude planning and cannot
establish the network speedup.

### Fresh component check after island integration

The local `measure_region_133.py` runs in `block` and `coop` modes
reconstructed the same 133-Section Bergamo input as the preceding
`fan_batch_133_block.json` run. Both new reports matched on all 153 part
records. Only pavement and grass at 447 and 498 changed from the earlier
inventory. Both unchanged Updates rebuilt zero tasks.

| Numerical work (seconds) | Earlier blocking | New blocking | New cooperative |
|---|---:|---:|---:|
| Surface tasks | 185.77 | 121.03 | 128.30 |
| Planning | 82.13 | 74.61 | 87.95 |
| Combined including grass | 267.90 | 195.64 | 216.25 |
| Fresh preparation | 299.15 | 224.76 | 247.75 |

This is a 1.53× surface and 1.37× combined improvement over the previous
compact run on this component. Planning time varies between runs. Owner
995 still used the earlier island path and took 40.67 s blocking.

The isolated Blender renders from `inspect_region_relief.py` compare the
same 16 m view at 10× height for each pavement. The outlines agree, but
the new view shows stronger thin dark lines immediately above the island
at 447 and below the island at 498. Similar marks occur elsewhere on the
older surfaces. Check local face twist, normals and rendering at actual
scale before accepting this visual change. The compact route remains opt-in.

### Controlling the highlighted creases on single-hole unions

The true-height oblique views from `inspect_region_actual.py` show no
corresponding sharp streaks at the two island edges. The grazing sun is
above the tangent planes of every pavement corner in both layouts at 1×.
At 10× some gradients on the same quad put the sun on opposite sides of
the tangent plane. In the compact surface the difference in interpolated
height at the two diagonals of face 1384 at 498 is 7.82 mm. Its scaled
corner light terms range from −0.23 to +0.48. The dark line in that area
is sensitive to both the twist and the neighboring slopes. The physical
rim matches and the measured drainage fill is zero.

The selected numerical trial is `peak` in the local diagnostic
`probe_region_gradients.py`. Use the prepared `trial_sbv` products and
compare `elev_447_peak_447/relief.png` and `elev_498_peak_498/relief.png`
against the uncorrected 10× views. The strongest lines immediately above
447 and below 498 disappear. Some weaker streaks and uneven shading remain
along the outer curves. The diagnostic estimates 0.06–0.07 s per fit on
these inputs, excluding the cost of rebuilding the final query object.

| Metric | 447 before | 447 trial | 498 before | 498 trial |
|---|---:|---:|---:|---:|
| Peak gradient difference within a quad | .1259 | .0434 | .0851 | .0380 |
| Peak difference across a shared edge | .0967 | .0553 | .0738 | .0496 |
| Quads above .06 | 9 | 0 | 9 | 0 |
| Interior edges above .06 | 16 | 0 | 4 | 0 |
| Maximum slope | 7.81% | 7.07% | 8.29% | 7.14% |

#### Geometry and acceptance

Use the signed diagonal rows from `island_warp._rows`. Also form four rows
per shared edge AB, pairing each of the two opposite vertices C on one
quad with each of the two D on its neighbor. With e = (B−A)/length(AB),
write u(P) = dot(P−A,e)/length(AB) and v(P) = cross(e,P−A). The
perpendicular slope through the edge and P is

```text
s(P) = [z(P) − (1−u(P)) z(A) − u(P) z(B)] / v(P)
r = s(C) − s(D)
```

The along-edge derivative is common. This bounds the corner differences
for either diagonal without imposing a display triangulation. Using only
the diagonal term introduced four new edge rows above .06 at 498.

* Seed on absolute diagonal differences above .033 or edge differences
  above .045. Expand by one incident ring. Lock the complete physical rims
  and every vertex of every face touching an incoming mouth vertex. Derive
  the latter from the actual boundary references and incident mouth edges.
  The diagnostic kept 72 entrance faces at 447 and 89 at 498 unchanged.
* Limit each change to 5 mm and the original height envelope. For each
  non-boundary node with a strictly lower neighbor, reserve the descent
  to its lowest neighbor, including any ties. Allow both ends to consume
  at most 49% each of the drop. Pin nodes without a lower neighbor and
  their equal-height neighbors. Recheck drainage independently. Merely
  limiting displacement left small depressions on both test surfaces.
* Use the projected iteration from the earlier twist experiment for 36
  steps. Weight diagonal rows by 1 and shared-edge rows by .1. Use .005
  for the soft gradient threshold, .5 for the penalty on worsening a row
  beyond its initial magnitude or threshold, and .001 for the diagonal
  displacement penalty. Include all rows touched by a free vertex.
  The trial had 8,750 and 7,045 active rows. Both RMS errors decreased.
* Restrict initial integration to compact, strip-certified region unions
  without source-body guides. Keep the existing height solution if the
  candidate violates physical or stored slope, drainage, height or entrance
  constraints, adds severe rows above .06, or increases either peak or
  RMS error. Check both row families separately. In the trial the stored
  slopes stayed below 7.15% at exaggerations .1, 1 and 10, with zero fill.
  Keep the fit bounded and yield between iteration batches. Rebuild the
  physical QuadHeightField with the accepted heights and original metadata
  before generating downstream attachments. XY, topology and UVs stay fixed.

This is a geometry experiment. The saved network times above still refer
to the uncorrected version. Repeat the product and scheduling checks after
integration. The remaining major timing targets include the 40.67 s surface
at 995 and 74.61 s of planning in the blocking component run.

### Integrated region smoothing

[Region smoothing](../way/street_network/python_backend/region_smoothing.py)
now runs after publication correction on compact region islands with
strip containment evidence and no source-body guides. A failed trial
returns the untouched mesh and query. The physical query can share its
XY index when coordinates and connectivity match exactly. It owns a new
read-only height array. The fit allows up to 8,192 quads, 16,384 vertices
and 16,384 active gradient rows. It yields between batches of four steps.

Run the local `check_region_fit.py block-447 block-498 coop-447 coop-498`
against the saved 133-Section plan. Both modes reproduced the selected
prototype coordinates, connectivity and converted planar UVs exactly.
Grass matched the previous compact output. Maximum sampled height query
error was below 1.4e-17 m. Both pavements had zero drainage fill.
The correction moved 618 and 503 vertices respectively, each by at most
5 mm. The report counts shared-edge gradient rows, four per internal
edge, so a single edge may account for more than one severe row.
The 14 tests covering region smoothing, island warp and compact region
islands passed. See [the new tests](../tests/test_python_street_region_smoothing.py).

For fresh timing use separate report names and compare against
`region_133_block.json`. Check the part differences for both affected
owners and the unchanged Update. Record planning and 995 separately.
The compact option remains experimental pending broader qualification.

### Bergamo 133-Section component after smoothing

Fresh numerical runs with compact selection enabled, in seconds. Combined
includes surface attempts, compound planning and junction grass. Fresh
includes the rest of the numerical generation, excluding Blender publication.

| Scheduling | Surfaces | Planning | Combined | Fresh |
|---|---:|---:|---:|---:|
| Blocking | 123.21 | 79.65 | 202.86 | 233.06 |
| Cooperative | 146.87 | 75.42 | 222.29 | 252.87 |

All 153 part records matched across modes for coordinates, indices, UVs and
materials. Both unchanged Updates rebuilt zero tasks. Against the previous
blocking run only coordinate hashes for junctions 447 and 498 changed.
Previous combined times were 195.64 and 216.25 s respectively. Single runs
cannot isolate smoothing overhead. Disabling early candidates fails at 995,
so that run cannot establish a matched speedup. Evidence in junction_layout
includes smooth_133_block.json, smooth_133_coop.json and region_133_block.json.

Junction 995 used 43.53 s of blocking surface time and 47.57 s cooperative.
Separate cProfile runs show a shared cost. Planning spent 33.50 of 109.65 s
in 30,550 path frame evaluations, including 28.62 s in parameter lookup.
Junction 995 spent 14.41 of 60.16 s in 12,661 frame evaluations, including
12.38 s in parameter lookup. Full-width certification consumed 25.59 s
and 5.02 s respectively. Inclusive costs overlap. Keep instrumented results
separate from fresh timings. Investigate reuse of path samples and faster
arc-length inversion with error checks before changing coverage tests.
Even eliminating frame evaluation alone would leave most work in both stages.

### Path frames inside planning and surface construction

The prepared Bergamo component above allows a separate experiment on the
actual inputs to `Path.frame`. Rebuilding ownership from the prepared upstream
products gave 30,082 requests (7,358 distinct by path, dtype, shape and
station bytes). Building owner 995 gave 12,661 (6,401 distinct). The prepared
replay and a fresh profile need not have identical request counts. The
largest opportunity in planning is 28,559 requests of size one. At 995 there
are also 2,024 calls of size six and 2,032 of size seventeen, consistent with
fitting and checking the degree-five boundary rules.

| Frame replay only | Current (s) | Prototype (s) | Ratio |
|---|---:|---:|---:|
| Planning | 20.696 | 2.500 | 8.28× |
| Junction 995 | 10.156 | 2.601 | 3.90× |

These are sums of four size buckets, one pass including result hashing on
each side. All 42,743 results matched the captured position, unit tangent
and right normal bytes. Local experiment scripts in the junction_layout
artifact directory are `capture_133_frames.py` and `frame_numpy_sum_compare.py`
(arguments `995 plan`). This is a prototype. No full import speedup follows
from these ratios.

**Design for integration.** Keep the existing source representation and
metric lookup table. Each adaptive leaf [lo, hi] is constructed by splitting
one original cubic. For a requested distance s, retain the original table
bracket and linear seed. The Newton residual at t is the eight-point
Gauss integral from lo to t minus (s − station at lo). Use the same speed,
clipping and four iterations. An unchanged iterate is a fixed point and
needs no further iterations. A small nonzero residual alone is insufficient
for an early exit.

- For up to eight stations, evaluate the individual polynomial components
  with double-precision scalars and the current Horner order. Keep NumPy's
  sum of the eight weighted speeds so the code need not assume a particular
  reduction tree. Re-select the final right-sided piece for the frame.
- For larger vectors, gather the derivative coefficients once per station
  at lo. Broadcast them over the eight nodes and reuse through the Newton
  loop. Use the existing jet for final positions and tangents. Normalize once.
- Use this only for ordinary Smooth paths and float64 scalar or 1D inputs.
  Leave Exact miters, subclasses, other shapes and dtypes, empty arrays and
  out-of-domain or nonfinite inputs to the original evaluator. Retain the
  original undefined-tangent check. Do not retain frame arrays on products.
- Never extrapolate the selected polynomial through a knot. Check the
  iterate and both extreme quadrature nodes against the active piece during
  each step. An internal upper knot belongs to the next piece. Fall back to
  the original evaluator on any ambiguity, including roundoff at a join.
  Preserve the existing continuous curvature and complete-width proofs.

Before enabling, compare with the original on both sides of every knot,
including next-representable values, localized rounds, long straight runs,
repeated and reversed samples, terminal stations and invalid requests.
Repeat the captured replays and the fresh paired component checks with
the integrated code, including part hashes and unchanged Update.

**Integration checkpoint.** The Smooth frame dispatch is now in
[`paths.py`](../way/street_network/python_backend/paths.py). The general
evaluator remains available as `Path._general_frame`. The integrated replay
matched all 30,082 planning and 12,661 owner 995 frame hashes. Bucket sums
were 2.278 and 2.299 seconds respectively, including hashing. These are
separate runs from the prototype comparison. The frame evaluation, core,
local smoothing and native curb condition suites passed 42 tests, including
byte comparisons near joins and checks that ordinary requests take the fast
path. See [frame tests](../tests/test_python_street_frame_evaluation.py).

Next, run the fresh component with separate output names for both schedules.
Keep the smooth_133 reports as references. Compare every part, attempts,
unchanged Update, surface time and combined time. Frame replay alone does
not verify the full mesh or establish a network speedup.

### Integrated frames on the fresh 133-Section component

The same compact configuration and input digest were used in separate
processes. Times in seconds include rejected work. Combined includes
planning and junction grass. Fresh includes the other numerical tasks.

| Schedule | Surfaces before → after | Planning before → after | Combined before → after | Fresh before → after |
|---|---:|---:|---:|---:|
| Blocking | 123.21 → 103.94 | 79.65 → 54.76 | 202.86 → 158.70 | 233.06 → 185.05 |
| Cooperative | 146.87 → 105.98 | 75.42 → 62.43 | 222.29 → 168.42 | 252.87 → 193.99 |

Local run_frames_133.py block and coop compared frames_133 reports with
smooth_133 reports. Both matched all 153 part records, the recorded attempt
metadata and zero rebuilt tasks on unchanged Update. The two new schedules
also matched one another on parts. Single runs are sensitive to machine load.
These numerical comparisons exclude Blender scheduling and publication.

Owner 995 still consumed 40.08 and 39.19 seconds (39% and 37% of surface
time). Next investigate complete-width proofs shared between planning and
construction, especially repeated boundary tests. Retain the continuous
checks for crossing edges and contained holes. Measure on fresh inputs.
This component alone cannot qualify the two-city 10× target.

### Design for faster complete-width checks

The full-width test starts **after** the original station budget, curvature
proof, width offsets and convexity checks. Its inputs are the ordered
convex cells of a road strip and the complete exterior and hole loops.
Keep those checks and the bounded StripProofCache. There were only 13 exact
repeats among 214 geometric checks left during prepared Bergamo planning.
Although all 13 strips at 995 matched planning inputs, sharing caches across
tasks would complicate invalidation and would still leave most planning
checks. Improve the geometric check itself first.

#### Acceptance-only route

Try a bounded positive certificate in `_prove_cells_steps` before the current
ordered checker. An inconclusive result restarts that checker on the entire
strip. It retains the original error, Section and first failing edge. Never
cache a negative result. Do not catch arbitrary exceptions or cancellation.
Keep the existing scalar and batched finite-containment APIs available to
other callers. No persistent polygon index is needed.

1. Prepare one loop at a time, with its original directed edges, lengths,
   squared lengths and axis-aligned bounds. Only use finite float64 XY
   inside ±1,000,000 m, nondegenerate edges at least 1e-8 m long,
   tolerance at least 1e-6 m and bounded loops (at most 20,000 edges).
   Otherwise use the existing checker. Work on at most 64 contiguous
   cells. Include all four directed edges of every cell, even the reverse
   side of a previous cross-section. Yield between blocks. Halve the block
   if its directed edges times nearby polygon edges would exceed 32,768.
   Decline when even one cell cannot fit. Bound all intermediate pair
   expansions independently, including ray crossings and interval witnesses.
2. Expand each query edge box by its boundary tolerance plus 1/16 of its
   largest absolute XY component of displacement. Expand each polygon edge
   box by 1e-7 m plus the same fraction of its own displacement. Select
   overlapping boxes first for the block, then for each directed edge.
   This broad phase changes no physical tolerance. An empty block window
   has constant parity throughout its rectangle. Check one anchor against
   the complete polygon. Otherwise compute the original determinant,
   parallelism threshold, t and u for retained pairs. Preserve right and
   left station endpoints, duplicate vertex hits, sorting and the original
   [-1e-10, 1+1e-10] test on u. Use the original scalar norm near the
   parallelism threshold.
3. Classify every first vertex (which also includes every last vertex)
   and the midpoints of all intersection intervals. Ray parity still needs
   the **whole loop**, including distant edges to the right. Sort query Y
   once and find each polygon edge's half-open range [minY, maxY) by two
   left searches. Expand only these pairs and use the original ray formula.
   For a wrong-side endpoint, require a finite segment within tolerance.
   Preserve the 1e-10 m midpoint coincidence check. A wrong-side midpoint
   beyond this band requires coverage of the entire corresponding interval.
4. A segment expanded by a disk is convex. If the two ends of an interval
   lie in one such capsule, so does the interval. Use radius
   `tolerance - 1e-7` for this shortcut. For two consecutive polygon edges
   carrying opposite ends, project their shared vertex onto the closed
   query interval. If the projected point is inside the reduced vertex
   disk, both capsules contain it. Convexity covers the two subintervals.
   Require a common interval ID for the two witnesses. For all other cases
   keep the original continuous `_within_capsules` interval union. Decline
   the shortcut if more than eight remaining intervals need that slower
   proof in a block.
5. Check every potentially enclosed polygon vertex against each overlapping
   cell with the original 1e-9 m box, parity and distance predicates. At most
   8,192 cell/vertex pairs produce 32,768 side tests. A vertex within
   `maximum_error - 1e-7` of either longitudinal bank already meets the
   depth test. Accumulate other occupied vertices across blocks. Test them
   against **all** longitudinal sides and the two real end caps with the
   original distances and limit. Decline above 128 residual vertices per
   loop. Internal sampling cross-sections are never end caps.

The loose box margin also guards nearly parallel numerical intersections.
Write d and e for the two displacements, r for the offset between starts
and D for their computed determinant. A retained hit obeys
`abs(D) > 1e-12 |d| |e|` with Euclidean lengths. For float64 inputs in
the range above, each two-product cross has absolute rounding error bounded
by about `3 eps |a| |b|` for operands a and b. In the identity
`r D = d cross(r,e) - e cross(r,d)` the three determinant errors divided
by the retained denominator contribute less than `0.003 |r|` to the
position residual, with small additional division and endpoint roundoff.
Since t and u are bounded, the triangle inequality gives
`|r| < 1.004 (|d| + |e|)` apart from endpoint rounding. Conversion to
maximum-component lengths costs at most sqrt(2). The 1/16 expansion is
deliberately wider. Keep the coordinate limits, endpoint padding and the
original narrow phase together.

#### Diagnostic evidence before integration

The sample uses prepared Bergamo planning and fresh surface calls on
prepared owners, after the existing cache. No timing here includes the
rest of the surface or planning algorithms. The reference column records
the original geometric calls during capture. The trial replays their
inputs, including repeats and fallback. These separate runs are sensitive
to machine load and cannot establish a full-network ratio.

| Workload | Calls | Original capture (s) | Guarded replay (s) |
|---|---:|---:|---:|
| Bergamo planning | 214 | 24.248 | 1.163 |
| Bergamo 995 | 13 | 4.100 | 0.115 |
| Bergamo 447, 498, 1238 | 21 | 3.460 | 0.151 |
| Beijing 185 | 28 | 10.296 | 0.213 |
| Beijing 122 | 13 | 10.951 | 0.124 |
| Beijing 856 | 9 | 2.168 | 0.105 |

All 298 outcomes matched. The shortcut proved 287 directly. Six successful
strips and all five rejected strips went through the original checker.
Bergamo 3341 and Beijing 553 made no such calls. In a separate diagnostic
before adding the two-edge shortcut, 332,432 directed edge/loop tests
matched the exhaustive ordered crossing parameters and witness ray parity.
The synthetic differential run used seed 849 and 1,600 rotated and translated
strips with short inlets, tiny holes, grazing contacts, adjacent capsules
and near-parallel edges. Of 710 valid cases, 604 passed directly and 106
needed fallback. None of the 890 rejected cases passed directly.

Local diagnostics in junction_layout include capture_raw_strip_proofs.py
(plan), capture_strip_surface.py (city then owner IDs), verify_strip_windows.py,
window_guards.py and check_strip_safety.py. The prototype is diagnostic only.
For integration keep a reproducible test in the checkout covering the
intermediate crossing arrays, ray parity, shared-vertex disk, tolerance
limits, holes, failure messages, memory bounds and progress yields. Rerun
the fresh numerical component in both schedules against frames_133 and
compare all parts and attempted layouts. Time both cities and synthetic
networks before drawing conclusions about the objective.

### Complete-width integration checkpoint

The [window proof](../way/street_network/python_backend/strip_windows.py)
now runs inside the existing source strip checker, after cache lookup.
An inconclusive result restarts the full ordered check from the first cell.
The [regression tests](../tests/test_python_street_strip_windows.py) cover
ray parity, duplicate crossings, the shared disk, progress yields, allocation
limits, grazing inlets and failure identity. All 33 tests across strip windows,
source strip containment, prepared source classification, retained widths and
compact islands passed. Replaying all 298 captured checks through the integrated
functions gave 287 direct successes, six fallback successes and five identical
rejections including Section IDs. Fresh component timings and complete mesh
comparisons remain outstanding. Use separate report names to preserve frames_133.

### Bergamo component after integrating the window proof

Fresh numerical builds of the same 133 Sections with compact selection
enabled, one OpenBLAS thread and a 1 GiB reserve. Times are seconds.

| Schedule | Surfaces before → after | Planning before → after | Combined including grass | All numerical work |
|---|---:|---:|---:|---:|
| Blocking | 103.94 → 102.62 | 54.76 → 39.92 | 158.70 → 142.54 | 185.05 → 159.76 |
| Cooperative | 105.98 → 97.82 | 62.43 → 41.10 | 168.42 → 138.92 | 193.99 → 154.66 |

Both windows_133 reports matched the corresponding frames_133 input digest,
all 153 part records and recorded attempt metadata. Both schedules matched
one another on parts and both unchanged Updates rebuilt zero tasks.
These single observations exclude Blender publication and UI waiting.
The clearest improvement was in planning. Junction 995 took 37.32 and
32.81 seconds respectively.

Separate cProfile replay on prepared owner 995 (windows_995.prof, 44.30 s)
spent 16.47 s constructing the island layout and 15.78 s grading the chart.
Fixed-rim repair used 6.09 s, height queries 5.82 s and compiling boundary
rules 4.42 s. These inclusive times overlap. Investigate layout and repair
work across owners before choosing another optimization. Full-city and
synthetic comparisons are still required.

### Choosing fan splits by their angle to the rim

#### Cost on prepared inputs

The December 15 replay after the window proof profiled one fresh surface
per prepared junction. These cProfile times include instrumentation. Nested
costs overlap. They explain where to work and do not measure speedup.

| Junction | Surface (s) | Large costs within that surface (s) |
|---|---:|---|
| Bergamo 3341 | 17.23 | Finding visibility centers 5.94 across 1,348 calls and slope projection 4.32 |
| Bergamo 1238 | 11.01 | Layout 7.70 including shape correction and rotations |
| Bergamo 806 | 8.83 | Layout 5.59 including four-sided charts and shape correction |
| Bergamo 447 | 6.74 | Sampling source offsets 2.74 and boundary field construction 2.36 |
| Bergamo 430 | 0.73 | Assembling boundary conditions 0.28 and compiling boundary rules 0.25 |
| Beijing 9 | 59.63 | Layout 53.73 including 41.81 in shape iterations |
| Beijing 1269 | 69.74 | Layout 64.00 including 33.08 in shape iterations and 12.22 in visibility centers |
| Beijing 377 | 45.41 | Layout 23.22 and grading 18.35 |
| Beijing 540 | 48.73 | Shape iterations 20.56 and interior refinement 18.64 |
| Beijing 122 | 33.05 | Layout 11.84 and grading 12.34 |
| Beijing 185 | 63.79 | Layout 20.71 and grading 26.80 |
| Beijing 553 | 27.55 | Separator layout 14.72 and building the surface on it 12.20 |

A center can see every boundary edge while the rays are nearly tangent
to a long stretch of curb. At Beijing 9 one visibility block had only
0.149 m of clearance from an edge line and rays up to 32.5 m long. The
first compact trial with the original split produced 6,295 quads. It still
had 133 marked faces after six distribution passes before local repair.
The shortest final edge was about 0.7 mm. A different computational split
allows directed rows to approach the same physical curb more directly.

#### Bounded search for a computational chord

Use the analytical sampler and a single counterclockwise exterior. For
each candidate center P and directed edge AB, form the signed margin

```text
s(AB,P) = cross(A - P, B - A) / (length(B - A) max(length(A - P), length(B - P)))
```

For points on the interior side the numerator is positive and constant
along AB. The farthest point on the edge is an endpoint. This expression
therefore gives the smaller endpoint sine and bounds the entire edge.
Negative values rule out a center. Test each closing chord as a whole,
even when it will receive more samples later.

1. Form a local frame at the perimeter centroid. With edge length L,
   centered midpoint M and displacement D, use the principal directions
   of the sum of L times (M Mᵀ + D Dᵀ/12). This is the exact second moment
   of the sampled line segments. It avoids bias toward densely sampled
   corners. Test the centroid and the 17 by 17 box cell centers. The
   centers rank candidate splits. The actual row builder still computes
   and certifies its own strict visibility center.
2. Consider at most 65 original vertex indices. Include the cyclic origin,
   the 16 largest absolute turns with stable ties, and the next vertex at
   each of 48 equally spaced perimeter stations. For each center, reduce
   the edge margins to their minimum between consecutive anchors. Grow
   the cyclic arc one anchor at a time by taking minima. Include the
   return chord from the last anchor to the first, then maximize over
   centers. Pair the two directed arc scores for each chord. This avoids
   clipping a full visibility polygon separately for every potential arc.
3. Let m and M be the smaller and larger scores, b the smaller share of
   area computed from prefix cross sums, and d the chord length divided
   by the square root of the total area. Require m > 0.002, b > 0.02 and
   at least six edges per side. Rank by
   `m + 0.12 min(M, 0.25) + 0.21 b − 0.035 d`, rounding to seven places
   and retaining the original index order for ties. Try at most twelve
   candidates. Require a cut angle of at least 0.20 radians and the
   existing visibility test. A grid miss conveys no infeasibility result.
4. Stop for a whole-block center score of at least 0.14. A smaller,
   positive whole-block score warrants a cut only above 150 h² and with
   an improvement factor above 1.25 in the weaker side. Reconsider both
   children when m < 0.14. Stop under 48 h² or at depth three. Children
   retain the original vertex indices. Bound the binary tree to seven
   chords and eight leaf blocks. Decline an unresolved nonvisible root.
5. Turn each chord into a computational JunctionCut between existing
   boundary vertices. Pass prepared cuts through the ordinary partitioner.
   Keep the exact orientation, area, parity, visibility, incidence, seam,
   physical and stored quality checks. Assemble the existing direct radial
   rows, distribute, rotate disjoint pairs, repair locally and conformingly
   split overlong edges. A rejected candidate must return to the original
   policy and retain its cost in the total.

For integration, compute margins in bounded batches of centers, retaining
only the best score per anchor pair and the best whole-block score. A
64-center batch by 2,048 vertices holds 131,072 pairs. Avoid allocating
a full vertex by vertex by center table. Yield between batches and during
arc growth. Define a stable local axis for nearly equal moments, and retain
tie and visibility checks under translation, rotation and a shifted cyclic
origin. Exact topology across an ambiguous tie is secondary to equivalent
quality and identical blocking and cooperative results on a given input.

#### Quality decision for localized curvature

On Beijing 377 the six-block trial gave 2,864 quads. Only 17 had a
diagonal gradient difference above 0.06 and a gap above 1 mm. That missed
the previous 1% trigger. One quad had a 20.20 mm diagonal height gap.
Refining around every high-scoring edge failed the stored or physical
shape check. The following narrower treatment reduced the maximum gap
to 11.29 mm after grading, compared with 12.49 mm on the original mesh.

- Keep the existing curvature pass when its trigger fires. Otherwise, on
  these new disks only, test for a quad with both gradient difference
  above 0.06 and diagonal height gap above 5 mm. Use the existing
  [curvature selection](../way/street_network/python_backend/fan_curvature.py)
  intersected with the vertices of faces exceeding both 0.06 and 2 mm.
  No extra ring of split candidates is needed. The ordinary fitting patch
  still includes all faces affected by the moving vertices.
- Allow at most two passes. Keep the 512-edge budget per pass, the 8,192
  cell limit, the caller limit, and at most one third growth over the
  original chart in total. Require fewer severe faces and strict decreases
  in both peak twist and peak gap. Keep the last accepted proposal if the
  next pass declines. Grade the resulting candidate with the original
  rim, profiles, slope, drainage and publication checks, retaining the
  initial seed for retry. Record both passes.
- On a certified source-region union without body guides, test the
  [region smoothing](../way/street_network/python_backend/region_smoothing.py)
  correction after grading. Protect every mouth and its adjacent faces.
  Limit the proposed step before the existing acceptance tests. For each
  signed row with initial value v, change w, |v| ≤ 0.06 and
  |v + w| > 0.06, intersect the step with the allowable interval.
  The upper bound is (0.06 − sign(w) v) / |w|. Use the minimum of these
  bounds and 1, just inside the bound if limited. This keeps a former
  mild crease from becoming severe. Keep all original energy, peak,
  publication and drainage guards. At 377 the limiting factor was 0.303
  and maximum displacement was 1.52 mm. The correction may decline.
  At 806 unrestricted fairing improved twist but increased the largest
  sampled difference from the original surface from 2.95 to 6.94 mm.
  Prefer leaving a disk without severe twist alone until visual review.

#### Decision evidence and integration boundary

Individual, unprofiled numerical product attempts on the same prepared
graphs, with a single OpenBLAS thread and the 1 GiB reserve. Each row
compares the ordinary attempt to a diagnostic proposal. The 377 row uses
both local passes and the guarded smoothing step. The other rows use the
new angular splits only. These observations exclude planning, independent
grass, publication into Blender, UV assignment and scheduling. There was
one observation per variant, in separate processes. They cannot establish
the two network-level performance targets.

| Junction | Ordinary → trial (s) | Quads | 95th percentile edge ratio | Peak twist | Maximum physical slope, trial / limit |
|---|---:|---:|---:|---:|---:|
| Bergamo 806 | 5.956 → 2.292 | 1,848 → 1,494 | 4.24 → 3.14 | .0486 → .0440 | 6.04% / 10% |
| Beijing 9 | 52.158 → 4.273 | 5,072 → 4,337 | 4.54 → 3.96 | .0519 → .0226 | 6.06% / 10% |
| Beijing 377 | 29.214 → 3.089 | 5,603 → 3,075 | 4.78 → 3.44 | .1831 → .1077 | 16.21% / 17.60% |

All 68, 68 and 102 keyed mouth points respectively matched the original
XYZ values exactly. The number of rim samples changed from 512 to 508
at 806 and from 724 to 716 at 9. The largest original-rim vertex distance
to the new polyline was 0.0165 mm and below 0.000001 mm respectively.
The opposite direction gave zero. At 377 the complete rim matched exactly.
The crown range remained 0–80 mm. The largest computed drainage fill was
0.000162 mm at 9, below the existing 0.001 mm tolerance. The other two
had zero. At 377 the count of quads above 0.06 twist decreased from 60
to 8 and the largest shared-edge gradient difference from .235 to .112.
The two meshes still differ by up to 12.30 mm in height when comparing
vertices and face centers in both directions. The 95th percentile is
1.22 mm or less. Review that curb at real scale and 10× before any
default change. At 806 one shared-edge gradient difference reached .0623.

For the next opt-in implementation restrict the experiment to prepared,
single-exterior disks with no prior early policy, no special source or
finite-scope handling, and the same area, spacing and float32 contact
filters as the certified fan. Admit ordinary complete mouth clearance for
a single owner without claims, recertifying all finite prefixes with
`certify_layout_steps`. Also admit a source-region union with claims and
complete internal width evidence. Reprove the consumed strips against
the sampled region using `source_strip_containment.certify_steps`.
Retain separate chart metadata, the fixed-rim recovery flag and product
checks. Preserve the existing certified cycle, island, standalone and
one-sided policies. At 1269 and 540 very short contacts caused seed aspect
ratios above 2,000. A speculative unprepared compound at 1051 retained a
15.57 mm gap. These cases need separate work.

The local diagnostic is `trial_angular_poles.py` in the junction_layout
artifacts, with DISK_MODE values base, poles and local. Its temporary
policy routing only exercises existing functions in a diagnostic process.
The next implementation should use explicit function arguments and
metadata. Add tests for rejection and fallback, arc scoring versus direct
enumeration, parity, cyclic starts and rotations, both precision checks,
and bounded progress. Measure fresh components, synthetic edits and
Update, preserve the unmodified default, and include all attempt costs
when comparing both schedules.

### Angular fan integration checkpoint

The [angular split search](../way/street_network/python_backend/angular_fans.py)
is now available through compact selection for source-height comparisons.
The default import policy is unchanged. The search uses batches of 64
centers and at most seven chords. The partitioner verifies visibility.
The surface builder retains the CompactFan policy and records angular_cuts.
The local curvature passes and bounded smoothing are restricted to the new
route. A failed trial returns to ordinary construction.

| Prepared owner | Blocking seconds | Cooperative advances | Quads | Cuts |
|---|---:|---:|---:|---:|
| Bergamo 806 | 2.535 | 1,285 | 1,494 | 1 |
| Beijing 9 | 4.421 | 2,664 | 4,337 | 3 |
| Beijing 377 | 3.213 | 1,877 | 3,075 | 5 |

Both schedules matched the design trial exactly on XYZ, quad indices and
keyed mouth records for all three products. The manually advanced schedule
excludes Blender UI waits. All 38 tests across angular fans, compact charts,
compact islands, compact region islands, direct layout, curvature and region
smoothing passed. Next compare the fresh 133-Section Bergamo component to
windows_133 in both schedules, recording every changed owner, rejected
attempt, part and Update. Full-city, visual and synthetic comparisons remain
open. These prepared owner timings do not establish the network target.

### Angular component and remaining eligible owners

Fresh numerical builds of the 133-Section Bergamo component used the
same input digest and settings as windows_133. The angular_133 reports
record seconds including attempts and fallback.

| Schedule | Surfaces | Planning | Combined with grass | Fresh total | Owner 806 before → after |
|---|---:|---:|---:|---:|---:|
| Blocking | 81.60 | 34.41 | 116.01 | 135.16 | 6.80 → 1.99 |
| Cooperative | 90.28 | 37.74 | 128.02 | 149.00 | 5.67 → 2.01 |

Both schedules matched all 153 part records including UVs. Both unchanged
Updates rebuilt zero tasks. Only 806 changed attempt metadata. Its pavement
changed from 1,848 to 1,494 quads and separator 10 from 1,205 to 1,146.
Review the separator seam. Other timing differences include run variation.

The prepared Beijing main component had nine eligible owners. Beyond 9
and 377, all seven below accepted directly with zero measured fill.
Separate unprofiled numerical surface calls on the prepared graph follow.

| Owner | Ordinary → angular seconds | Quads | Maximum diagonal gap (mm) |
|---|---:|---:|---:|
| 250 | 0.901 → 1.154 | 1238 → 904 | 4.88 → 3.60 |
| 876 | 1.954 → 2.398 | 1708 → 2254 | 5.00 → 4.97 |
| 880 | 0.425 → 0.432 | 672 → 528 | 10.58 → 13.40 |
| 71 | 0.944 → 0.425 | 595 → 501 | 5.75 → 5.59 |
| 725 | 10.159 → 0.890 | 2207 → 793 | 4.87 → 20.37 |
| 649 | 0.615 → 0.593 | 1075 → 811 | 3.69 → 4.18 |
| 768 | 1.341 → 0.426 | 740 → 538 | 3.82 → 4.93 |

Keep the route experimental. Investigate the local curvature and grading
at 725 and 880 before rollout. At 725 peak gradient difference rose
from .0945 to .2614. At 876 density and cost both increased. Find a
geometry-based selection or refinement rule and repeat all nine cases.

### Local refinement around steep curbs

#### Geometry decision from the December 15 prepared Beijing trial

At 725, eight of 793 faces exceeded the severe twist and gap thresholds.
That just exceeded 1%, invoking the broad pass. It selected 39 vertices
and exhausted the growth allowance. The input field rose from a fixed
curb vertex at zero to 75.3 mm on an adjacent interior vertex. The
largest gap was 22.35 mm before grading and 20.37 mm after it. At 880
the smaller trial failed to decrease the severe count. Both seeds
include a narrow 2 m approach beside wider streets. The selection below
uses only the actual geometry and elevation data.

The separate problem at 876 was a long internal chord. One 209 h² block
required 982 seed cells with the longest ray extending 32.2 h. Across
the three blocks, 63 long edges needed further subdivision. Change the
rank in [angular_fans](../way/street_network/python_backend/angular_fans.py)
by subtracting an additional `0.07 max(0, d − 0.7)`, where d is the chord
length divided by the square root of the current polygon area. This
retains the original ranking among short cuts. A uniform change from
0.035 d to 0.075 d saved more cells at 876, but increased its worst
center height error against the analytical field from 3.57 to 5.44 mm.
The additional long-chord penalty also preserved the previous cuts at 9.

#### Proposed integration in the experimental angular route only

1. After assigning exact rim heights, use the existing absolute twist T
   and diagonal height gap G in metres. If any face touching the rim
   has T > 0.06 and G > 0.010, try the following local construction
   **before** the percentage-based pass. Keep the existing route for
   other cases and for an unsuccessful proposal. Use only a single
   exterior and the existing 8,192-cell maximum.
2. Mark all free vertices of faces where T > 0.045 and G > 0.004.
   At the curb this marks both sides of the fixed vertex. The existing
   cyclic binary subdivision then splits both incident spokes, leaving
   the physical boundary intact. Independently compute the existing
   gradient-based vertex selection. Find faces with at least one such
   selected vertex and no marked vertex. If there are 1 to 512, sample
   the boundary field at their XY means. When the difference from mean
   vertex height exceeds 5 mm, add the gradient-selected vertices of
   that face. Otherwise leave the marks alone. A low-twist face at 725
   missed the analytical profile by 10.62 mm. The first 69 probes
   caught it and the second 103 needed no extra split.
3. Reuse the existing binary templates, incident patch distribution,
   shape checks in both precisions and selective field resampling. Use
   at most two passes, 512 split edges per pass and one third growth
   in total. Stop before taking a pass that raises either peak T or
   peak G. A first pass may temporarily increase the count of severe
   faces. Retain the latest pass with no more severe faces than the
   original seed and require a real improvement before publication.
   At 725 the counts were 8 → 9 → 7. Both passes precede grading.
   Preserve the old seed for the usual grading retry. Keep reports for
   both passes, including discarded work. The diagnostic drained nested
   generators for convenience. Integration must yield through them.
4. Allow the guarded [smoothing pass](../way/street_network/python_backend/region_smoothing.py)
   on angular disks with certified source widths, including ordinary
   prefix clearance. Keep the no-body-guide condition, twist trigger,
   mouth and adjacent face pins, drainage and slope protections. Cap
   vertex displacement **before fitting** by min(5 mm, 0.002 h).
   This is 1.4 mm for the measured inputs. Using 5 mm at 725 put seven
   face centers over 5 mm away from the original field.
5. Apply two local limits to the fitted displacement before the existing
   global step bound. For each initially mild signed row v with
   |v| ≤ 0.06, form its proposed value w = v + sum(a_j delta_j).
   If |w| exceeds 0.06, take p_j = max(0, sign(w) a_j delta_j).
   For the vertices with p_j > 0 limit their multiplier to
   `clamp(1 − (abs(w) − 0.0599) / sum(p), 0, 1)`. The denominator
   is positive for a violated row. Take the minimum incident multiplier
   at each vertex and apply the limits simultaneously. Recompute the
   violations for the second pass. Shared vertices can weaken helpful
   changes in another row, so retain the global step bound and all
   original final acceptance checks. At 725 the global bound alone let
   one row restrict every vertex to a maximum movement of 0.25 mm.

For integration, check the final angular product for residual severe
curb faces over 10 mm even after a skipped or rejected trial. If such a
face remains, decline the speculative route and count the ordinary
fallback. This extra safeguard was not exercised in the diagnostic.
Recheck all nine eligible owners, rotated and perturbed synthetic inputs,
Update and both schedules. Compare the physical and stored surfaces
and inspect the 10× views before changing production behavior.

#### Evidence and limitations

Unprofiled product calls on the prepared graph. The original, earlier
angular and trial observations used separate runs. Times exclude
planning, separate grass tasks, UVs and Blender. The local script
`trial_focused_curbs.py` in junction_layout temporarily substitutes
functions in the diagnostic process. The addon is unchanged.

| Beijing owner | Ordinary → trial seconds | Quads, ordinary → trial | Peak diagonal gap in mm, ordinary → previous angular → trial | Peak twist, ordinary → trial |
|---|---:|---:|---:|---:|
| 725 | 9.738 → 1.149 | 2,207 → 1,011 | 4.87 → 20.37 → 3.99 | .0945 → .0793 |
| 880 | 0.479 → 0.557 | 672 → 648 | 10.58 → 13.40 → 5.74 | .1296 → .0691 |
| 876 | 2.016 → 1.749 | 1,708 → 1,449 | 5.00 → 4.97 → 4.12 | .0795 → .0582 |
| 71 | 1.022 → 0.628 | 595 → 501 | 5.75 → 5.59 → 5.59 | .0876 → .0553 |
| 377 | 29.214 → 3.529 | 5,603 → 3,266 | 12.49 → 11.29 → 5.62 | .1831 → .0666 |

All five passed physical and float32 planar checks and had zero measured
drainage fill. The largest errors at trial face centers against the
analytical height field were 4.92, 4.29, 3.57, 4.05 and 4.79 mm in
table order. This diagnostic samples the field before reconciliation.
At 725 and 71 the ordinary mesh was closer to that field. Comparing
against the adjusted ordinary mesh instead gave maxima of 8.22 mm at
880 and 12.48 mm at 377. Visual equivalence still needs review. The
trial at 880 took longer. The full-network performance target remains
open.

### Integrated local curb checks

The experimental angular route now uses the additional long-chord penalty,
two bounded local passes, selective center probes and locally limited
smoothing. A severe rim twist remaining after grading in either physical
or stored coordinates rejects the proposal. The ordinary route remains
available. The default selector has not changed.

Both schedules matched on all nine eligible owners in the prepared Beijing
main component. Coordinates, faces and keyed entrance records agreed exactly.
All nine accepted the angular proposal. All passed both planar precision
checks. Maximum drainage fill was 0.000162 mm at 9 and zero elsewhere.
Each matched its saved trial or unchanged angular mesh to within 1e-12 m.
At 71 the height difference was 3.47e-18 m. The local comparison script
is check_integrated_curbs.py in junction_layout.

| Owner | Single blocking product (s) | Quads | Maximum diagonal gap (mm) |
|---|---:|---:|---:|
| 725 | 1.077 | 1,011 | 3.99 |
| 880 | 0.577 | 648 | 5.74 |
| 876 | 1.564 | 1,449 | 4.12 |
| 71 | 0.488 | 501 | 5.59 |
| 377 | 3.036 | 3,266 | 5.62 |
| 9 | 4.366 | 4,337 | 3.34 |
| 250 | 0.810 | 904 | 3.60 |
| 649 | 0.660 | 811 | 4.18 |
| 768 | 0.479 | 538 | 4.93 |

These are fresh product calls after planning, before UV assignment or
Blender publication. The 41 focused tests include a synthetic steep curb,
a rejected second pass, exact boundary retention, local limiting and the
512-probe cap. Next verify fresh components, UVs and Updates across both
schedules and review the curb and separator geometry at both exaggerations.
Full city and synthetic timings are still required.

### Focused curb validation, December 15

Fresh preparation with the experimental compact selector, one run per
schedule. Times in seconds include failed attempts. Combined includes
planning and junction grass. Fresh includes the other preparation work.

| Bergamo component 133 | Surfaces | Planning | Combined | Fresh |
|---|---:|---:|---:|---:|
| Blocking | 88.02 | 38.21 | 126.23 | 146.36 |
| Cooperative | 90.83 | 42.18 | 133.02 | 154.90 |

Both focused_133 records match each other and the corresponding angular_133
records on all 153 part fingerprints (coordinates, quad indices and UVs).
Attempt records matched their predecessors. Unchanged Update rebuilt zero.
Owner 995 consumed 32.12 and 33.84 seconds. The disabled-selector reference
cannot complete 995, so this component gives no reference speedup ratio.

Synthetic reference / compact blocking / compact cooperative surface and
combined seconds respectively, single samples from focused_synthetic_*.
Short pair 0.374/0.486, 0.260/0.281, 0.268/0.290.
Compound divided cross 0.645/0.706, 0.665/0.737, 0.663/0.726.
All five and twelve parts respectively matched. The short pair edit changed
junction mesh 1 and roads 4 and 5 with identical results in both schedules.

Visual hold. Compare refcurb and focused physical meshes using
render_street_quad_layout.py with a 10 m window centered on
(-1542.287, 168.016) for Beijing 725 and (824.77, 645.38) for 880.
The normal-height views are close. At 10x, 725 has visible shading ripples
along the straight mouth and a less even curved shadow in the focused
version. Inspect normals, local grades and the assembled road seam before
accepting the correction. These isolated pavement views do not establish
the cause. Full network timings and visual qualification remain open.

### Regular rows along steep straight curbs, December 15 design trial

The long straight edge in the 725 view is a zero-height curb. The short
transverse edge at the bottom of the view is the actual connection to
Section 363. All 17 positions at the join agree exactly. The worst rim
face in the 793-quad angular seed touched the endpoint of a partition
chord, where a long interior edge met this curb. There was still a
ripple after local bisection. The slope across that first row varied
with its depth. The angle variation along the curb was already present
before the last smoothing pass. Removing that pass alone did little.

The following experiment uses the unmodified analytical field and
unchanged exterior samples. All timings below are fresh product calls on
the same prepared Beijing component, including the path to the selected
chart. Planning, UV assignment, road generation and scene publication
are outside these timings. The diagnostic ran in a separate process with
temporary function substitutions. No addon change has been made for
this experiment.

| Beijing 725 | Ordinary | Focused refinement | Two pairs of rows |
|---|---:|---:|---:|
| Product seconds | 9.477 | 0.837 | 0.832 |
| Pavement quads | 2,207 | 1,011 | 1,057 |
| Peak diagonal height gap, mm | 4.87 | 3.99 | 3.90 |
| Peak change in gradient across a diagonal | .0945 | .0793 | .0505 |
| Peak across a shared edge | .1038 | .1020 | .0628 |
| Largest face-center discrepancy from analytical field, mm | 2.77 | 4.92 | 4.18 |
| Peak physical slope | 16.87% | 16.27% | 15.96% |
| Along-curb normal variation at 10×, middle 5 m | 0.187° | 0.577° | 0.141° |
| Along-curb normal variation at 10×, including ends | 0.273° | 0.539° | 0.315° |
| Estimated variation at 1×, including ends | 0.047° | 0.090° | 0.045° |
| RMS normal mismatch at the 17 road samples at 10× | 1.318° | 1.373° | 1.272° |

The two compact timings are medians of three interleaved calls each.
The ordinary time is a single call. Treat the compact times as tied.
All three trial meshes were identical. The nominal limit was 17.6%.
The trial preserved all 228 rim positions, passed both planar precision
checks, and met slope and drainage limits before and after storage at
1× and 10×. Physical drainage fill was zero. Maximum edge ratio 4.46,
minimum corner sine .344. This single comparison cannot establish
network speed or quality. In particular, variation including both ends
at 10× still exceeds the ordinary result.

The comparison uses identical neutral grazing-light renders of the
junction with the adjacent carriageway, preserving their separate seam
vertices. Sample the Blender vertex normals stored at 10× by normalized
bilinear interpolation in XY on the quads. At 1× use an angle-weighted
estimate. Take the RMS length of successive normal differences in
degrees (a small-angle approximation) every 5 cm in the direction of
the straight curb, 2.5–82.5 cm inward at 5 cm intervals. Stations are
1–6 m for the middle and 0.05–7.10 m for the full check. This includes
real changes in grade near the ends. For the entrance comparison take
the actual angle between colocated normals. Use the same camera as the
previous check. Local experiments in the junction_layout artifacts are
trial_regular_curb_rows.py and measure_regular_curb_rows.py. The image
regular_rows_725.png shows ordinary, focused and trial from left to right,
with 1× above 10×.

#### Decision for the experimental selector

Try two nested bands before focused bisection only on an angular disk
with a severe rim face. Keep the existing route for any unsupported,
unqualified or unsuccessful proposal. The following thresholds are
heuristics and must remain independent of owner identifiers and coordinates.

1. Require one boundary carrying exactly the ordered field origins. Let
   H be the height envelope, h the requested spacing, G the maximum
   magnitude of the boundary gradients at the starts of the edges. Use
   d = min(0.6 h, 0.8 H / G) when H is positive and G exceeds 0.10.
   Mark samples where the gradient magnitude times d exceeds 0.75 H.
   Close short breaks cyclically by eight dilations and eight erosions
   with the two neighbors. Expand by three samples. Require one partial
   run with two convex turns whose signed sines exceed 0.5. Check the
   actual mouth between the turns and reject ambiguous or folded offsets.
2. Within that run find a straight bank with zero heights (including
   both neighbors), gradient magnitude above 0.10, consecutive unit
   tangents differing by less than .005, and maximum deviation from the
   first tangent at most .03. Require at least 24 samples and length
   at least 8 d. All rim vertices of severe faces must lie in its central
   subrun. Use the middle 80% rounded down, shortened symmetrically at
   need, with at least 20 samples and 75% retained. Each active sample
   costs exactly two new vertices and two quads per band. Reserve both
   bands together within the original growth limit of one third, 8,192
   cells and the caller's budget. Retain the existing work and memory
   bounds. In the trial the two runs had 90 and 42 samples.
3. For each run, offset the current rim along the inward miter
   perp(t_prev + t) / dot(t_prev + t, t) of CCW unit tangents. Use
   depth d capped at 4.4 times the shorter neighbor, and half the
   outside edge length at each end. In 12 simultaneous sweeps limit
   depth by each neighbor's depth plus .27 times the connecting length.
   Start the middle row at half depth. Across the mouth multiply the
   middle and inside offsets by .5 and .8, returning to unity via a
   half cosine over ten samples on either side. Use cyclic distances.
   This reduced the 10× RMS seam mismatch from 2.10° to 1.27°.
4. At each end move the inside row toward the adjacent inactive vertex
   by .14 of that outside edge and the middle row away by .065 of it.
   This leaves a convex end quad instead of three collinear vertices.
   Spread both offsets tangentially by 24 simultaneous steps of .45
   times the projected second difference. Pin ends, corners and inactive
   points. Build both rows as direct quads per edge with a single quad at
   each end. Use the inner line as the next band's exterior. The two
   outer rows alone left a visible transition in the high-curvature area.
5. Propagate the combined boundary displacement once into the original
   core across its quad edges. Start with zero interior displacement,
   one neighbor mean and 23 updates at 70% neighbor mean plus 30% old
   displacement, keeping rim motions fixed. Run the existing compact
   distribution on the core once. Restore the exact physical rim and
   remap core face indices to the innermost row. Verify coverage, winding,
   topology and both precisions before resampling the analytical field.
   Preserve exact entrance values. Reject any increase in severe count
   or failure to improve both peaks. Avoid a full field resample for
   points whose XY stayed unchanged.
6. Only for this construction use 16 steps of the existing bounded
   height fit with a per-row dead zone. Use .05 on shared-edge rows
   and min(.05, .0035 times the diagonal scale) on diagonal rows.
   The latter also targets larger faces with small gradient differences.
   Keep the existing pins, limits, rejection tests, drainage, grade,
   publication and recovery rules. The ordinary .005 dead zone moved
   297 points and reintroduced ripples. The trial moved 78 points.

On the same seed, rotating by 17°, 93° and 195°, translating and wrapping
the rim across different start vertices gave the same reported seed
metrics to four decimal places. Scaling XY by (.99, 1.01), (1.02, 1.02)
and (.97, .97) preserved planar qualification. Varying the trial spacing
on this fixed seed to .65 and .75 m succeeded. At .5 m the proposal
declined. These checks transform the seed and field together. They do
not replace fresh edits or retessellation. Owners 880 and 377 have
different geometries and should retain the existing selection.

Next implement the bounded proposal with cooperative yields, accurate
chart metadata and measured rejection paths. Test rotated and cyclic
synthetic inputs, reversed or collapsed turns, insufficient budgets,
rejected grading, both schedules, Update and the assembled result. Keep
the default selector unchanged pending wider timing and visual checks.

### Regular curb rows integrated in the experimental selector

[Regular curb rows](../way/street_network/python_backend/regular_curb_rows.py)
now run before focused bisection on eligible angular fans. The implementation
checks the actual mouth mask and requires matching field origins. A failed
construction or grading attempt records its reason and leaves the original
seed available for focused bisection. The production selector is unchanged.

On the nine prepared Beijing owners only 725 selected the rows. Its 1,057
quads and XYZ buffer matched the rendered trial exactly. The other eight
matched the earlier layout indices exactly and positions within 1e-12 m.
Blocking and cooperative calls agreed exactly on physical and display
geometry and port records for all nine. A forced grading rejection on 725
restored the earlier 1,011-quad focused result exactly. The 45 focused unit
tests passed, including rotation, wrapped indexing, budget and mouth
rejections, collapsed edges and an intentionally folded core.

These are prepared owner checks before UV assignment. Next measure fresh
network preparation with UVs, Update and both schedules, including the cost
of all failures. Reassess the biggest remaining costs against the two
network targets before adding more local policies.

### Beijing main component after regular curb integration

The rows_beijing_1_block and rows_beijing_1_coop numerical reports use
the same 1,075 Sections and input digest as bounded_beijing_1_block.
Fresh Network reconstruction from the prepared input discarded all
previous products. Single numerical thread, 1 GiB available memory
reserve, no Blender UI waiting. Elapsed task seconds include retries.

| Variant | 508 surface tasks | Planning | Combined including grass | Fresh preparation |
|---|---:|---:|---:|---:|
| Archived default blocking | 2564.77 | 346.49 | 2911.26 | 3451.92 |
| Compact blocking | 681.20 | 228.32 | 909.52 | 1437.57 |
| Compact cooperative | 674.79 | 217.12 | 891.92 | 1489.22 |

Both compact runs matched all 1,464 part records including mesh and UV
hashes, matched attempt records and rebuilt zero tasks on unchanged Update.
Compared with the archive, 22 junction pavements, three junction grass
parts and six separators changed. All keys, owners, materials and UV
layer names match. Pavement quads fell from 549,571 to 508,832 and total
quads from 2,856,787 to 2,804,335. The blocking run repeated the three
polynomial conditioning warnings. Review the changed geometry separately.

The historical ratios are 3.77× for surfaces and 3.20× combined. The
archive has compact and reference both false. These are indicative,
not matched same-revision qualification or whole-city timings. For a
10× reduction against that archive, even cutting surface time to
256.48 s leaves only 34.65 s for planning and grass. The three costliest
surface tasks (185, 1269, 540) account for only 136.50 s together.
Profile common work across owners and the planner before further local
layout changes. Full-city comparison, changed Updates and visual review
remain open.

### Common costs after the Beijing run, December 15

**Decision.** Preserve the compact fallback and its slope checks. First
remove repeated curve checks within one boundary assembly and batch the
footprint operations below. Both changes can preserve the numerical
results exactly. These experiments used the isolated development checkout
with uncommitted changes. Neither proposal has been enabled in Blosm.

#### Surface construction

Group the 508 tasks in `rows_beijing_1_block.json` by their prepared
ownership and charge each physical group to its first site. The 60 other
members contribute negligible time.

| Physical task | Count | Surface seconds |
|---|---:|---:|
| Standalone | 371 | 258.00 |
| Source cycle with full-width proof and one loop | 24 | 135.08 |
| Physical layout with islands | 5 | 131.76 |
| Other single-site physical layout | 22 | 87.92 |
| Compound without a physical layout | 22 | 57.25 |
| Other multi-site physical layout | 4 | 11.19 |

Of the 371 standalone sites, 60 started with a boundary chart. For 311
band layouts replay the ordinary build and apply the existing physical
slope limit. 170 passed, 14 exceeded the edge ratio and two failed face
checks. The remaining 125 exceeded the slope limit after the band mesh
passed its shape checks. Their complete surface tasks took 130.12 s,
including fallback. Keeping their XY meshes for a new height solve would
use 141,368 quads in place of 45,820. Only one would save faces.

Take 12 sites at evenly spaced ranks in increasing task time from each
of the 125 slope rejections and the 60 initial boundary charts. Include
the slowest member of each. The two profiles spent 7.36 and 12.61 s in
`Network.records()` alone. These are diagnostic timings with profiling
overhead. In a separate replay, computing the original-curve check once
per curve and source assembly reduced 908 and 1,330 checks to 38 and 40.
All 24 pavement XYZ and face hashes matched the fresh report before UV
assignment.

Store the result of [whole_original_curve](../way/street_network/python_backend/source_offset_rules.py)
with the existing per-assembly caches in
[SourceCurbConditions](../way/street_network/python_backend/source_curb_conditions.py).
Key by actual curve identity, retaining a strong reference. Cache True and
False only after a completed check. Preserve all original route, profile,
radius, source identity and complete span tests. Continue constructing
the interval-specific rule for every call. Never share results across
resolvers or Updates. Test same-curve fragments, distinct equal-looking
curves, false results, a failed check, a changed source and an equal
reread with the original canonical Path.

The 24 sites made 99,328 calls to the local slope projector. 68,020
returned identical heights and 27,190 changed a single row. A future
sparse solver must account for accumulated corrections, shared free
vertices, height slabs and box clipping, including effects of earlier
colors within a sweep. A zero change in one pass cannot justify permanently
removing a constraint. Leave this solver alone for the two changes above.

#### Footprint planning

In a fresh profile of ownership planning, `regions.build_steps` consumed
243.90 s inclusive of a 408.27 s profile. Cyclic root audits and direct
source cycles accounted for 90.08 and 68.85 s of the union work. Generator
resumptions contribute to profiler call counts. For actual invocations,
rebuild the 77 groups from the 508 prepared junctions with the old plan
removed and record each call to [RegionUnion](../way/street_network/python_backend/regions.py).
All group member tuples matched. The capture took 247.23 s including
instrumentation and writing. Of 2,880 calls, 2,598 had distinct operands,
owner keys and budgets. Exact repeats consumed only 4.99 s. Among
multi-operand calls, 64% of input edges were in a polygon unchanged from
the last successful call with the same owner set and budgets. Only 15%
also had matching neighboring polygons by conservatively expanded bounds.
These fractions count edges, independent of edge length.

| Union operations only | Calls | Capture (s) | Batch prototype replay (s) |
|---|---:|---:|---:|
| Single polygon | 1,916 | 32.23 | 9.95 |
| Multiple polygons | 964 | 112.75 | 91.47 |
| All | 2,880 | 144.99 | 101.41 |

All 2,876 successes matched the ordered loop coordinates and every
source owner, segment and fractional range. Four exceptions matched
type and message. These are separate runs with some concurrent CPU use.
The ratio measures the potential of a local change. Repeat with matched
scheduling for qualification.

**Batch construction.**

1. Keep input validation, candidate pair order, both pair budgets,
   intersection arithmetic, edge cuts and selection of the classifier.
   Iterate in the existing region, edge and increasing fraction order.
2. Where the only cuts are 0 and 1 and the largest absolute component of
   the edge exceeds twice epsilon, append one whole interval. Use the
   original scalar length and sorted greedy cut coalescing for every
   ambiguous or subdivided edge. Preserve the 8,192 interval limit, split
   positions and cooperative yields, including one edge over the limit.
3. Gather edge indices and pairs of fractions once per batch. Form the
   midpoint with the mean fraction and the two endpoints with the same
   base plus fraction times edge vector. Preserve floating-point operation
   order, including for the endpoint at fraction one. Run the existing
   coincidence, ownership and interior tests. Never classify by a sample
   of the curve or by bounding boxes alone.
4. Precompute floor cells for surviving endpoints in bounded chunks.
   Keep the nine neighboring cells and insertion order of the current
   weld. An immediately repeated, exactly equal point can reuse the last
   node without another search. A near match still requires the original
   distance test. Preserve the original scalar path for unsafe cell
   ranges, including signed integer overflow. Avoid retaining scratch
   arrays via row views. Retain the first span for every directed edge,
   incidence failures, hole orientation and canonical loop order.
5. Check translated and rotated coincident polygons, touching and
   self-intersecting edges, epsilon ties, hidden strips, holes, limits,
   empty batches and cancellation. Compare all recorded calls, then
   matched fresh city components and synthetic controls, including UVs,
   changed and unchanged Update and both schedules. No 10× claim follows
   from these local results.

**Local replay.** Under `artifacts/streets/junction_layout` the local
`shared_bj_union_calls.pkl.gz` has SHA-256
`46c8169792d6cfaf4e4886a376951a7147ae1ca9a5dc52e6a6a95c9886c43656`.
Use only this trusted capture. Run `python -B -u <path-to-replay_shared_unions.py> bj`
from this checkout's tests directory. The helper uses the currently checked
out implementation, a 1 GiB available memory reserve and a separate
timer for the union itself. An optional positive stride after `bj`
subsamples calls for diagnosis. Omit it for the complete check. The
capture and helper are local diagnostics and are never import dependencies.

### Integrated curve checks and footprint batches

Both changes above now run on the common path in the development checkout.
The [regression tests](../tests/test_python_street_boundary_batches.py)
cover resolver lifetime, source edits, interval independence, retries,
ordered welding and an 8,200-edge loop. All 38 tests passed across
boundary_batches, region_pairs, regions, region_classification_bounds,
source_offset_rules and source_curb_conditions.

The full Beijing replay matched every recorded result, including the four
expected rejections. Single-polygon work took 9.60 s and multiple-polygon
work 85.34 s, totaling 94.94 s against 144.99 s at capture. Other tests
overlapped part of this replay. This only measures union operations.

Next run fresh preparation on the 133-Section Bergamo component and
Beijing component 1 with the compact selector and both schedules. Compare
with focused_133_block and rows_beijing_1_block respectively. Verify the
input digest, attempt records, every part and UV hash, and Update.
Separate full-city qualification and the overall 10× target remain open.

### Fresh component measurements after batching

The four local `batch_checked_{bg,bj}_{block,coop}.json` reports use
measure_network with compact enabled, a newly reconstructed Network per
run, one OpenBLAS thread and a 1 GiB available memory reserve. Seconds
exclude Blender interaction. Combined includes planning and junction grass.

| Component and schedule | Previous combined | Surfaces | Planning | Combined | Fresh preparation |
|---|---:|---:|---:|---:|---:|
| Bergamo 133 blocking | 126.23 | 91.99 | 36.79 | 128.78 | 149.09 |
| Bergamo 133 cooperative | 133.02 | 87.41 | 33.87 | 121.28 | 142.05 |
| Beijing 1 blocking | 909.52 | 601.51 | 171.52 | 773.03 | 1239.85 |
| Beijing 1 cooperative | 891.92 | 611.90 | 158.86 | 770.77 | 1260.69 |

Both schedules matched the corresponding focused_133 and rows_beijing_1
input digests, selectors, recorded attempts and all part records. Every
part had UVs (153 and 1,464 respectively). Unchanged Update rebuilt zero
tasks. Both Beijing runs emitted three NumPy polynomial rank warnings.
Single runs show mixed Bergamo timings. They do not establish a general
speedup. Against the older Beijing archive the blocking surface ratio is
4.26× and combined ratio 3.77×. Even eliminating the three most expensive
Beijing surfaces entirely would save only 127.73 s of 601.51 s.
Investigate shared surface work next. Changed Updates, full-city coverage
and matched target qualification remain open.

### Sparse height projection with a check on every omitted constraint

**Decision for implementation.** Use a bounded sparse trial for local
slope violations. Preserve the existing [dense solver](../way/street_network/python_backend/slope_projection.py)
as the authority on unsuccessful trials. This is a numerical prototype.
The development backend still uses the dense solver.

#### Where the time goes

Rebuild surfaces from prepared upstream inputs using the compact selector.
In the 133-Section Bergamo component, include the 48 productive tasks.
For Beijing component 1, use 44 task times sampled at evenly spaced ranks
within six ownership or failure classes plus the small group class.
This deliberately includes slow sites. The figures below describe the
sample and cannot be extrapolated to all owners. Nested calls suspend the
parent timer. Counts include retries. All 92 pavement XYZ and face hashes
matched the fresh blocking reports before UV generation.

| Disjoint surface work, seconds | Bergamo | Beijing sample |
|---|---:|---:|
| All measured phases | 86.94 | 244.41 |
| Fixed rim fitting | 6.5 | 78.8 |
| Other chart construction within CompoundQuadChart | 8.4 | 25.6 |
| Slope projection | 12.1 | 23.6 |
| Boundary conditions and compiling their polynomials | 21.3 | 28.4 |
| Evaluating the boundary field | 5.3 | 19.2 |

In the 22 Beijing samples starting from a boundary chart or rejected band
slope, projection took 20.4 of 33.7 seconds. By contrast, fixed rim
fitting took 27.94 s at 1269, 17.53 s at 540 and 15.39 s at 691. Examine
which of these fits are discarded when deciding the next XY change.
Reducing projection alone cannot achieve the overall target.

#### Trial and proof

Each corner has two gradient components given by a 2 by 4 matrix A
applied to its face heights. Use the same four matrices, physical slope
limit, initial full gradient pass, fixed mask, budgets and face coloring
as the existing solve. Retain the zero-iteration return. Within a color
no faces share movable vertices. Therefore rows can run serially in
(color, corner, original face index) order, including fixed vertices.

1. Begin with all corners whose initial gradient norm exceeds the target.
   Include their face vertices and every vertex initially outside its
   height box. Ignore no spill floors. For the first version keep solves
   with additional directional height slabs on the dense path. Also keep
   zero iteration budgets, nonfinite intermediate arithmetic, unsafe
   scales and inadequate workspace on the existing path.
2. Restrict the variable array to those vertices. All other heights start
   inside the box and remain constant. Diagonalize the same free-gradient
   Gram matrices for the selected rows. Store each correction separately.
   Use the same rank cases, rejection thresholds, Newton brackets, 40-step
   limit and box correction as the dense solver. A row inside the ball
   can still have an old correction to discharge. Record extrema of every
   actual free height at the start, after each row scatter and after
   clipping. The temporary height plus correction inside one row is private
   to that row. It is never an input to an omitted constraint.
3. Check displacement, or the existing feasibility criterion, each sweep.
   When the selected constraints would permit a return, prove every
   omitted row would have been inactive throughout. For each vertex j,
   let L and H be its observed minimum and maximum. For component k form

   ```text
   low[k]  = sum_j min(A[k,j] L[j], A[k,j] H[j])
   high[k] = sum_j max(A[k,j] L[j], A[k,j] H[j])
   B[k]    = max(abs(low[k]), abs(high[k]))
   guard   = 128 eps (target + sum_kj max(abs(A[k,j] L[j]), abs(A[k,j] H[j])))
   ```

   Require finite arithmetic and norm(B) + guard at most the target.
   Untouched faces retain their initial gradients. An omitted row starts
   with zero correction. If its bound holds it cannot alter the iterate,
   so this argument applies inductively to the ordered sweeps. Merely
   checking the final surface would miss transient violations.
4. Add any uncertified rows and restart from the original mesh with zero
   corrections. The trial also predicts neighbors using 1.75 times the
   observed excursions from the initial heights, only when that fits the
   row budget. This extra margin affects selection alone. Verify the true
   range of the new trial independently. Require a final full gradient
   check, original height envelope, floors, fixed heights and convergence.
   Maintain all downstream drainage, profile and publication guards.
5. Limit the experiment to 96 rows, 96 initially out-of-box vertices,
   4,096 affected faces, six trials and a cumulative two original sweep
   budgets. For production reserve scratch before constructing temporary
   arrays, process proof rows in bounded chunks and keep cooperative yields
   at every sweep and restart. Release the trial before a dense retry.
   Any uncertainty, numerical failure or budget exhaustion must resume
   the original solver from its unmodified inputs, including its original
   exception and last-candidate semantics.

The prototype uses scalar floating point on very short vectors. On this
NumPy build the four-product contraction adds (0 + 2) + (1 + 3).
Check arithmetic on Blender's bundled NumPy too. The interval check
certifies omitted constraints. It does not by itself establish cross-build
bitwise reproducibility of the active scalar kernel.

#### Measured projection cost

Alternate which implementation runs first on each captured solve.
Include the original path for directional constraints in the proposed time.

| Input | Calls | Dense seconds | Trial including fallback | Ratio |
|---|---:|---:|---:|---:|
| Bergamo | 30 | 11.309 | 2.945 | 3.84× |
| Beijing sample | 67 | 24.691 | 3.077 | 8.02× |

All 97 matched the captured XYZ hashes and iteration counts, including
14 calls kept on the dense path. A seeded rotation, perturbation, datum,
floor and feasibility test matched all 59 successful reference solves.
Synthetic case 32 exhausted the reference budget of 210 iterations and
was excluded from this prototype comparison. Exercise that failure
explicitly in the implementation tests, along with cancellation, rank
deficiency, memory limits, expanding active sets, a transient violation,
unchanged and edited Updates and both schedules.

Local diagnostics in `artifacts/streets/junction_layout` include
`phase2_capture.py bg` and `phase2_capture.py bj` for fresh captures
under the phase2_recheck prefix. Run `phase2_trial.py` from the isolated
checkout's tests directory to compare the original phase2_bg and
phase2_bj captures. The optional argument `synthetic` runs only the seeded
control. Use Python with -B and one OpenBLAS thread. Use only these trusted
local pickle files. The experiment omits production input validation and
cooperative scheduling. Keep the scripts out of the add-on.

### Integrated sparse height projection, December 16

The [local sweeps](../way/street_network/python_backend/sparse_projection.py)
now run from the shared [slope solver](../way/street_network/python_backend/slope_projection.py).
The solver uses the original face coloring, full final slope check and
result reporting. It reserves an additional 1 MiB for trial scratch and
checks affected faces in chunks of 128. Directional slabs, insufficient
workspace and failed trials retain the original dense implementation.
Cancellation is possible at each restart, sweep and interval chunk.

The local phase2_integrated.py harness alternated dense and integrated
calls using the same 97 captured inputs. All XYZ hashes and complete
solver reports matched both the dense run and the saved results.

| Projection calls | Dense seconds | Integrated seconds | Ratio |
|---|---:|---:|---:|
| Bergamo, 30 | 11.274 | 2.954 | 3.82× |
| Beijing sample, 67 | 21.815 | 2.921 | 7.47× |

The [new tests](../tests/test_python_street_sparse_projection.py) and
existing height projection, drainage and deferred drainage suites passed
(43 tests plus a separate working-set expansion test). The initial five
new tests also passed under Blender 5.2's standalone Python with NumPy
2.3.4. The seeded comparison includes the original exhaustion case and
checks the failed candidate and report. This is numerical testing only.

Next compare fresh compact blocking and cooperative runs to the four
batch_checked reports. Include changed Update, mesh and UV comparisons.
The projection ratios do not establish an overall intersection speedup.
The main remaining design investigation concerns repeated planar fitting
and discarded attempts at complex junctions.

### Fresh component checks after sparse projection

The local phase2_fresh.py and phase2_repeat.py diagnostics used the same
compact selector and reconstructed inputs as batch_checked, one OpenBLAS
thread and a 1 GiB available memory guard. Timings are numerical seconds
including failed attempts. Combined includes planning and junction grass.

| Component and schedule | Previous combined | Surfaces | Planning | Combined | Fresh preparation |
|---|---:|---:|---:|---:|---:|
| Bergamo 133 blocking | 128.78 | 72.52 | 34.33 | 106.85 | 127.76 |
| Bergamo 133 cooperative | 121.28 | 76.11 | 33.88 | 109.98 | 130.22 |
| Beijing 1 blocking | 773.03 | 642.99 | 204.72 | 847.71 | 1352.31 |
| Beijing 1 blocking repeat | 773.03 | 590.36 | 157.15 | 747.52 | 1279.42 |
| Beijing 1 cooperative | 770.77 | 524.38 | 156.74 | 681.13 | 1168.87 |

All five runs matched input and selector records, recorded attempts and all
153 or 1,464 part records including mesh and UV hashes. Unchanged Update
rebuilt nothing. Each Beijing run repeated three polynomial rank warnings.
The first seconds of the blocking repeat overlapped an edit test.
The blocking timings span the previous Beijing result. Planning varied
by 47.57 s even though that stage does not use this new solver.

The local phase2_edit.py check isolated all arms of Beijing 2755 and
Bergamo 3341. Moving the second point of Section 1375 or 499 by +0.05 m
along X rebuilt 11 tasks and changed the junction mesh and two road parts
in each fixture. Both schedules matched fresh edited builds and each
other. Repeating the edit without further changes rebuilt nothing.
These checks do not establish whole-city performance or the 10× goal.
Next investigate discarded planar fits, especially Beijing 1269, 540
and 691, and compare on matched inputs with alternating execution order.

### Choosing a less expensive first layout, December 16

**Design decision for the next implementation.** Keep the compact selector
experimental. Give it two narrowly defined ways to try an existing layout
earlier. Use the same physical checks as the ordinary route. Do not change
iteration limits or skip fitting on accepted meshes. These are measurements
from a diagnostic process. The addon has not yet adopted the two choices.

#### What the fit trace found

The local `phase3_trace.py` diagnostic wraps the numerical steps with
[LayoutTrace](../tests/profile_street_quad_layout.py). It rebuilds each
surface from prepared inputs, records enclosing failures and compares
pavement XYZ and quad indices with the sparse height blocking report.
All seven matched. Times include retries. The last two time columns are
disjoint. The repeated portion is already in the preceding fit total.

| Owner | Surface s | Fixed rim calls | Fixed rim s (repeated) | Shape correction s |
|---|---:|---:|---:|---:|
| Beijing 1269 | 50.58 | 24 | 32.42 (3.41) | 0.62 |
| Beijing 540 | 34.71 | 181 | 16.58 (0.32) | 12.43 |
| Beijing 691 | 20.75 | 47 | 12.29 (0) | 0.44 |
| Beijing 1051 | 12.51 | 9 | 8.77 (0) | 0.18 |
| Bergamo 3341 | 6.16 | 13 | 1.31 (0.61) | 0.06 |
| Bergamo 1238 | 7.73 | 77 | 1.84 (0) | 1.59 |
| Bergamo 778 | 3.05 | 18 | 1.39 (0) | 0.02 |

The repeated estimate uses digests of ordered XY, faces and solver
parameters within one owner. It indicates the opportunity for reuse.
A long-lived mesh cache would miss most of the cost and complicate edits.

* At 1269, the first 6,293-quad correction failed after 25.21 s.
  Eight rounds of edge rotations each triggered 300 fitting steps.
  The maximum edge ratio was still 69.33. Two exposed contacts were
  about 0.087 mm long. The existing derived exterior succeeded.
* At 540, the first cutting scheme built 3,091 quads in 8.07 s and
  spent 11.96 s on a failed correction. The second scheme put the
  cut endpoints on existing vertices of the same strict rim.
* At 691, the successful layout used seven large fits during edge
  rotations. At 1051, three further fits followed grading refinements.
  A fit that still exceeds the final ratio limit can be a useful seed.
  Counting all such fits as wasted work would misrepresent the result.

#### Numerical trial on matched inputs

The local `phase3_pairs.py` process reloaded the input and prepared
upstream products for each call. Time starts at
`JunctionOwnership.surface_steps` and includes selection, any failures,
fallback, height construction and product checks. It excludes preparing
the upstream network, loading, UV assignment and Blender. One OpenBLAS
thread and a 1 GiB available memory guard were used. The order alternated
between owners. The comparison is one pair per owner, without tracing.

| Beijing owner | First run | Ordinary order s | Proposed order s | Ratio | Pavement quads |
|---|---|---:|---:|---:|---:|
| 1269 | Ordinary | 41.75 | 9.78 | 4.27× | 2,879 |
| 540 | Proposed | 33.84 | 12.55 | 2.70× | 1,317 |
| 629 | Ordinary | 10.46 | 7.61 | 1.38× | 2,555 |
| All three | | 86.05 | 29.95 | 2.87× | 6,751 |

Totals use unrounded times. XYZ and face hashes matched the ordinary
order and the previous blocking reference in all three pairs. This is a
deliberately expensive subset. No change in mesh count or UV validation
is implied for the whole network. The gate selected no additional owners
in the scanned 133-Section Bergamo component. The 10× target on fresh
surfaces and combined work remains open.

#### Proposed routing and safety conditions

Extend [early_candidates](../way/street_network/python_backend/direct_quad_layout.py)
only for compact, source-height-enabled products with one exterior, no
holes and no existing earlier candidate. Keep policy order identical in
the two schedules. Use geometry and provenance only.

1. For a claimed complete-width source cycle, require
   `_certified_exterior`. Reject nonfinite or degenerate rim lengths.
   Skip the witness search if the shortest edge is longer than 5 mm.
   Use [tiny_auxiliary_edges](../way/street_network/python_backend/source_exterior_sampling.py)
   to establish an exposed generated contact on the actual original
   circle. For at least one witnessed edge of length e, require an
   adjacent length above 64e, two successive factors of the 8:1 shape
   limit. This is a cost signal. It does not prove infeasibility.
   Neither a short authored interval nor a short edge elsewhere suffices.
2. Certify the original complete strips and terminal prefixes **before**
   the speculative recovery handler. Original coverage errors must
   propagate. Reuse the normalization and proof logic from
   `recover_sampling` with an explicit reason for early selection.
   Do not fabricate a prior grading exception. Preserve the lesser of
   1 μm and 10% of curve tolerance for projection, the original chord
   allowance and their combined bound. Keep original area operands,
   analytical curves, corner radii and exact profile rows. Use
   `certify_layout_steps` on normalized and final partition groups and
   the same height admission as the ordinary chart. Recorded maximum
   projection was 0.9794 μm at 1269 and 0.4838 μm at 629.
3. For an explicitly prepared one-sided merged entrance without holes,
   require the existing [_uneven_rim](../way/street_network/python_backend/one_sided_charts.py)
   test on the input exterior. At least max(8, N/8) consecutive length
   pairs must jump by more than 8:1 on the cyclic rim of N edges.
   At 540 there were 71 such pairs among 183 edges. Certify the sources,
   run `strict_sampling_steps`, then use `_CutFamilies.build_steps` with
   `existing_only=True`. This changes the choice of computational cuts.
   Keep the strict normalization and complete mouth profiles. Do not use
   the more permissive resampling retry for this trial.
4. Bound this to one extra candidate per owner. On candidate rejection,
   release intermediate objects, yield and retain the established
   ordinary sequence, including its typed recovery and attempt limits.
   Keep the trial inside the complete product boundary so failures in
   heights, drainage, stored precision or attachment can still fall back.
   Record early selection separately from failure diagnostics. Preserve
   original-source errors and cancellation. The numerical trial exercised
   successful early selection. Its injected wrapper is insufficient as a
   production error-handling implementation.

#### Why the paired rule stays narrow

Trying existing cut endpoints on every one-sided disk changed three
additional pavements. At 354 it took 38.67 s, compared with 14.85 s
in an earlier blocking report. This comparison was unpaired. At 547
the matched time fell from 13.32 to 1.20 s and quads from 1,184 to 582.
At 531 the time fell from 9.40 to 4.36 s and quads from 1,090 to 773.
The latter two changed sampled rim counts. Evaluating bilinear quads
at vertices and face centers in both directions found maximum absolute
height differences of 7.37 and 7.34 mm respectively at true scale.
The 95th percentile of edge ratios rose from 4.22 to 4.77 and 4.37
to 5.40. Both proposals had zero drainage fill. Keep all three out
of this change. Their original rim jump counts were 2, 1 and 6.

Before enabling either route, test rotated and translated cases, authored
knots, exact thresholds, excluded holes and prior policies, fatal original
coverage errors, rejected candidates including late product failures,
progress yields and cancellation. Check fresh components with changed
and unchanged Update, both schedules and mesh and UV hashes. Preserve
the default selector until the broader qualification is complete.
Investigate the accepted large fits and common planning work separately.
The 56.11 s observed saving across these three owners cannot by itself
meet the whole-network performance goal.

### Integrated first-layout choices, December 16

The compact selector now offers `contact_disk_steps` and
`existing_disk_steps` under the conditions above. The original source
width proof runs outside the product retry handler. The contact route
shares the normalization budget with the ordinary recovery. The paired
route uses only the strict rim. Production still defaults to the sparse
selector.

The local `phase3_integrated.py` replay regenerated six Beijing pavements
from separately reloaded planning inputs. All six matched the sparse
height blocking report for XYZ, faces and the planar UVMap. The early
surface succeeded at 1269, 540 and 629. The ordinary surface ran at
354, 547 and 531. The replay overlapped other checks and is used only
for geometry and dispatch evidence. The timing table above describes
the earlier paired experiment.

The [selector tests](../tests/test_python_street_early_layouts.py) cover
rotated contacts, strict jump thresholds, existing policy precedence,
paired disks, excluded holes, source failure, late rejection and
cancellation. A first run of 55 tests had one invalid test fixture
that assigned a computed hole property. After reversing the winding
instead, the 13 selector and exterior sampling tests passed. Repeat
the entire set and run fresh components and edits before drawing any
conclusions about net speed. Compare against the sparse height reports,
allowing only the three expected new early selections in the attempt
records. Write separate reports so the earlier measurements survive.

### Fresh component checks after first-layout selection

All 55 regression tests passed on rerun. The local phase3_fresh.py
diagnostic discarded all prepared products before each build and retained
the compact selector, one OpenBLAS thread and 1 GiB available reserve.
Times in seconds include rejected attempts. Combined includes planning
and junction grass. Fresh includes the rest of numerical preparation.
Previous combined times are from separate sparse_height runs.

| Component | Schedule | Surfaces | Planning | Combined | Previous combined | Fresh |
|---|---|---:|---:|---:|---:|---:|
| Bergamo 133 | Blocking | 91.01 | 33.90 | 124.91 | 106.85 | 146.14 |
| Bergamo 133 | Cooperative | 74.55 | 33.32 | 107.87 | 109.98 | 127.86 |
| Beijing 1 | Blocking | 468.63 | 233.16 | 701.79 | 847.71 | 1199.60 |
| Beijing 1 | Cooperative | 620.83 | 179.56 | 800.39 | 681.13 | 1258.78 |

Both schedules matched all 153 and 1,464 reference part records,
including XYZ, face and UV hashes. Attempt records agreed across
schedules. Only Beijing 540, 629 and 1269 changed selection. Together
these three tasks fell from 130.80 to 34.83 s blocking and from 95.48
to 46.25 s cooperative. Other work varied enough to reverse the overall
comparison. Beijing repeated three polynomial rank warnings per run.
Unchanged Update rebuilt zero tasks. The phase2_edit.py 5 cm edits at
Beijing 2755 and Bergamo 3341 matched fresh edited builds across both
schedules, rebuilding 11 tasks and changing one junction and two roads
each. These edits exercise ordinary layouts. Edits crossing the new
selector thresholds still need qualification.

These are component measurements outside Blender. The whole-city 10×
target remains open. Even removing all remaining time at the three
selected owners would leave over 430 s of Beijing blocking surface work.
The next design must address costs shared across many owners and planning.

### Batching shared geometry work, December 16

The next experiment targets three repeated calculations and one duplicate
field evaluation. It keeps the same surface construction, inputs and
acceptance criteria. All changes below are local numerical prototypes.
The times measure different parts of the build and must not be added.

#### Where the time went

In the Beijing blocking run above, 170 simple standalones took 4.01 s
together. Five owners with islands took 117.87 s. Other expensive groups
included 24 source cycles at 85.96 s and 125 standalones that fell back
from steep bands at 65.46 s. Three owners with islands in the Bergamo
component took 47.64 s. A change that accelerates only the simplest
junctions has very little leverage on these samples.

In a sample of 194 multi-polygon Beijing footprint operations, 6,028
calls to split polygon pairs took about 3 s out of 13.58 s. A large
union also pays for repeated classification of the resulting intervals
against other polygons. The same point and edge predicates occur in
physical containment proofs. Grouping the operations within a call
allows reuse without keeping mutable state across builds.

#### Replay evidence

The local helpers in `artifacts/streets/junction_layout` ran from the
isolated checkout's tests directory with one OpenBLAS thread, a fixed
hash seed and a 1 GiB available memory reserve. The paired comparisons
alternate evaluation order between the reference and the prototype.
Use only locally generated, trusted captures. These are diagnostic
artifacts.

| Operation | Measured sample | Current (s) | Prototype (s) |
| --- | ---: | ---: | ---: |
| Beijing multi-polygon union | 964 calls | 49.40 | 17.27 |
| Bergamo point and edge classification | 2,789 calls | 3.63 | 0.58 |
| Beijing point and edge classification | 2,028 calls | 0.72 | 0.32 |
| Projected quad lookup across both samples | 53,788 points | 10.18 | 1.36 |

- `phase4_grouped.py bj 1 1` uses the shared Beijing union capture
  identified above. All 961 successes matched ordered loop coordinates,
  source owners, segments and fractional bounds. Three failures matched
  type and message. Five large cases retained the indexed split. The
  1,916 single-polygon calls are outside the comparison.
- `phase4_classify.py bg bj` matched both inside flags and nearest
  boundary edge indices. The capture samples calls with more than 256
  point and edge combinations and stops recording new calls at a
  per-city size limit. Small calls in this sample keep the old algorithm.
- `phase4_inverse.py bg bj` matched every returned height by exact
  numerical comparison. Copying stored heights for identical mesh XY
  would change 744 of 14,842 results on Bergamo 995 by up to about
  3.1 × 10⁻¹⁷ m. Keep the actual interpolation even for original vertices.
- `phase4_compare_jets.py` found repeated queries at identical points
  on seven sampled owners. Several other queries changed the point set.
  Only the former can reuse a previous evaluation.

#### Paired surface experiment

`phase4_compare_parts.py` reloaded the same prepared plan before each
call to `JunctionOwnership.surface_steps`. It alternated which variant
went first for successive owners and used the experimental compact
selector for both. Timing includes attempts, fallback and any grass
built in the surface call. It excludes planning, loading inputs, mapping,
hashing, other tasks and Blender. Results are one pair per owner.

| Sample | Owner | Reference (s) | Prototype (s) |
| --- | ---: | ---: | ---: |
| Beijing | 185 | 40.11 | 26.21 |
| Beijing | 122 | 19.30 | 13.63 |
| Beijing | 691 | 17.63 | 19.07 |
| Beijing | 553 | 15.83 | 13.33 |
| Beijing | 2454 | 1.22 | 1.22 |
| Beijing | 629 | 8.32 | 6.73 |
| Bergamo | 995 | 26.44 | 21.14 |
| Bergamo | 1238 | 7.03 | 7.51 |
| **Total from unrounded times** | **8** | **135.88** | **108.84** |

The six Beijing calls fell from 102.41 to 80.19 s. The two Bergamo
calls fell from 33.47 to 28.65 s. All eight pavement parts and five
grass parts matched the fresh blocking reports for owner and hashes
of XYZ, ordered quads and planar UVMap in both runs. Six calls reused
one field evaluation each. Time in the three measured operations fell
from 41.58 to 13.63 s. At 691 and 1238 those operations also became
faster, but the rest of each call took longer. Repeat these two cases
in reversed order before attributing the difference to the changes.

The combined sample took 19.9% less time. This is a useful gain for
the more expensive queries, with limited benefit where other work
dominates. These selected surfaces cannot establish a full-city ratio.
Even eliminating all three measured operations in the reference would
leave over 94 s of work on these eight calls.

#### Integration constraints

**Projected heights.** In
[QuadHeightField](../way/street_network/python_backend/surface_query.py),
validate the full request and retain the current 32-row progress windows.
Filter outside points before converting to grid indices. Gather grid
candidates in query order and within each query in original face order.
Use the batch only with at most 512 candidates per point and 4,096 for
the window. Charge the same number of tested faces as the original.
Keep one 5,000,000-candidate budget across all windows. If a batch
could reach a failure or exceed the remaining budget, use the original
ordered loop for that window with the original counter. Never bill a
discarded batch twice. Preserve long-row yields every 4,096 candidates.

Keep the bounding boxes, oriented face inequalities and first containing
face. For the inverse bilinear map, keep the same near-linear test,
quadratic root order, signed square root, parameter tolerances, residual
test, clipping and weight order. Use stacked matrix products for the
two- and four-term dot products. Defer ambiguous inputs to the reference
before committing the window. Test shared edges and vertices, holes,
defaults, invalid input, extreme coordinates and budget exhaustion.

**Repeated field evaluations.** In
[compound surfaces](../way/street_network/python_backend/compound_surfaces.py),
retain one optional sample in the lifetime of a single chart attempt.
Capture the raw Z from `_build_on_chart_steps` before restoring reference
heights. Own copies of the XY and Z rows up to a combined 2 MiB. Pass
the sample explicitly through `_grade_chart_steps` to
`correct_refined_grading_steps` for source-cycle reconciliation. Require
the same original, unchanged `BoundaryJetField` instance, exact type,
shape, dtype and ordered XY bits after planar repair. Compare native
float64 data via unsigned integer views so signed zero is distinguished.
A changed field or point, a different row order, a projected field or
an oversize sample requires evaluation. Always restore the fixed
references and apply the full slope, drainage and publication checks.
Keep this state out of products, Update caches and other attempts.

**Point and edge classification.** Share a bounded helper between
[region tests](../way/street_network/python_backend/regions.py) and the
multi-owner classifier. Work on finite float64 arrays with distinct
edge endpoints, absolute scale at most 10¹² and epsilon in [10⁻¹², 1].
The prototype uses the ordinary path for fewer than two points, fewer
than 2,048 point and edge combinations or more than 20,000 points or
edges in the single-polygon predicate.

1. Stable-sort the points by Y. For each edge, find the range of rows
   inside its expanded Y interval with two binary searches. Expand by
   epsilon plus 512 times float64 machine epsilon times the maximum of
   one and the absolute point, endpoint and edge components. This margin
   only selects candidates. Bound the total count before expanding rows
   (32,768 for the single predicate, 65,536 for a union batch).
2. Keep the original strict Y crossing and X ray comparison for parity.
   X bounds can exclude distance candidates only. A distant edge to the
   right can still contribute a ray crossing. Retain the original squared
   distance test. Choose the closest hit per row, breaking ties by the
   earliest edge in input order. For the union, key these reductions by
   both source interval and other polygon. Exclude the source owner and
   preserve the existing rounded owner bounds.
3. Preserve whole-interval coincidence. When endpoint checks fail,
   intersect the segment with the finite strips and vertex disks of
   the complete polygon. Keep the original direction products, zero
   slope handling, scalar disk radii and ordered gap test. Apply the
   original direction and lower-owner tie rules only for full coverage.
   Limit work between yields when many intervals need this check.

**Footprint unions.** After the existing validation, owner sort, bounds
and pair estimate in `RegionUnion.build_steps`, use the grouped path for
ordinary unions of 2 to 64 operands with up to 20,000 edges under the
original limits. Keep overrides and unsupported input on the reference
path. Flatten in owner and segment order, wrapping each polygon separately.

- On the ordinary split, use the same boxes formed from A and A + (B − A).
  Stable-sort lower coordinates on the axis with lower total projected
  box width relative to span. Binary-search the end of each overlap range.
  If there are over 65,536 candidate pairs, try the other axis or decline
  before allocating. Test the second axis, owner bounds and adjacency
  including the wrap edge. Restore original pair orientation. Above 8,192
  narrow pairs or 1,024 collinear pairs use the ordinary splitter. Keep
  determinant and collinearity thresholds, scalar projections and clipping.
  Replay suspected self-intersections in original order for diagnostics.
- When the original estimate exceeds the pair limit, keep the existing
  indexed split, order and single pair budget. Reuse its cuts. Do not
  repeat the split if later classification needs the ordinary path.
  Keep scalar length and sorted greedy coalescing for split or short
  edges. Bound interval storage before expansion. Stream excessive
  cases through the original interval loop.
- Process at most 8,192 source intervals and 131,072 interval and owner
  combinations per batch. Subdivide overloaded ranges in original order
  or use the ordinary classifier for that range. Keep ordered welding,
  first retained provenance, incidence validation and loop assembly
  common to both paths. Preserve yields, cancellation and memory limits.
  Check near-parallel and coincident edges, unequal subdivisions,
  concavity, self-contact, holes, epsilon ties and translated inputs.

#### Decision and remaining checks

Integrate the projected lookup first, then the single-attempt field
reuse, then the shared point classifier and grouped multi-owner unions.
Keep each independently testable against the current implementation.
The local prototypes can retry whole operations, capture one field over
a diagnostic call and omit some intermediate progress events. Apply the
narrower lifetimes, budgets and scheduling rules above before enabling
these changes in the backend.

Check synthetic and captured inputs, then fresh Beijing and Bergamo
builds including failed attempts, planning and junction grass, with
identical settings and resource limits. Compare both schedules, Update
with and without edits, coverage, complete part hashes, cancellation,
memory and progress. Profile the remaining fit and construction time.
The 10× target remains open on both measures.

### Shared calculations integrated, December 16

The development backend now batches 32 projected queries at a time,
keeps a chart-local raw field sample for source reconciliation and uses
[bounded row selection](../way/street_network/python_backend/region_rows.py)
in containment and [grouped unions](../way/street_network/python_backend/grouped_regions.py).
These changes apply to both selectors. The default selector is unchanged.
An overloaded group can decline splitting, interval construction or just a
classification range. The last two reuse the paid-for cuts. Indexed
splitting retains its original pair budget.

The local phase5_lookup.py paired replay checked all 53,788 stored heights
byte for byte. Ordered lookup took 14.35 s and batched lookup 1.68 s.
The first integrated union replay matched all 2,880 recorded Beijing
outcomes in 41.21 s. The historical 144.99 s capture used an earlier
implementation and different runtime conditions. Repeat this replay
after the subsequent strip interval vectorization. All 39 targeted
tests passed after that change, including the new grouped region and
surface batch tests. The earlier 58-test height run had one incorrect
expected yield count for 96 rows. The corrected test passed in the
targeted run. Rerun the broader set before qualification.

Next, repeat the local captured classifications and union replay,
then run the fresh component and edit checks above with new report
names and the phase3_fresh references. Require unchanged attempts
and parts, including UV hashes. Check the slower paired cases 691 and
1238 in reverse order. No city-level speedup has yet been established
for this integration.

### Fresh component validation of shared calculations

The local phase5_fresh.py run used the same compact selector, input hashes,
single OpenBLAS thread and 1 GiB available reserve as phase3_fresh.py.
The times below are seconds outside Blender, with attempts and fallback.
Combined includes surface tasks, compound planning and junction grass.
Fresh also includes the other numerical preparation.

| Component | Schedule | Surface | Planning | Combined | Prior combined | Fresh |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bergamo 133 | Blocking | 57.43 | 24.32 | 81.75 | 124.91 | 100.70 |
| Bergamo 133 | Cooperative | 63.25 | 26.98 | 90.22 | 107.87 | 110.00 |
| Beijing 1 | Blocking | 410.48 | 111.76 | 522.24 | 701.79 | 995.16 |
| Beijing 1 | Cooperative | 399.46 | 108.89 | 508.35 | 800.39 | 971.42 |

All 153 Bergamo and 1,464 Beijing part records and attempt records matched
both the corresponding prior run and the other schedule. Unchanged Update
rebuilt zero tasks. The 5 cm edits at Beijing 2755 and Bergamo 3341 matched
fresh edited builds and each other across schedules, with 11 tasks rebuilt
and one junction and two roads changed per edit. Each Beijing run still
issued three polynomial rank warnings.

All 58 height and surface tests passed on rerun. After strip vectorization
all 2,880 union outcomes matched in 27.28 s and the captured classifiers
matched all 2,789 Bergamo and 2,028 Beijing calls. In reverse-order checks
with the batch paths and sample reuse disabled for comparison, retaining
the new strip arithmetic in both, 1238 took 7.96 s disabled and 7.52 s
enabled. Owner 691 took 20.16 and 19.71 s respectively. The earlier
slowdowns did not repeat. These single pairs do not establish a speedup.

Against the historical bounded_beijing_1_block report with the same input
hash, 2,564.77 s of surfaces and 2,911.26 s combined imply illustrative
ratios of 6.25× and 5.57×. A matched full-city comparison remains open.
Even eliminating planning entirely would leave 410.48 s of surface work,
exceeding the 291.13 s combined target. The six largest blocking tasks together cost
109.72 s. Concentrating only on those cannot close the surface gap to
256.48 s. Profile repeated construction and grading across the 508 tasks
before choosing the next design.

### Boundary calculations and repeated quad corrections, December 16

This is a numerical design experiment outside the addon, following the
fresh component runs above. The objective remains 10× on each of the two
fresh timing measures. The measurements below isolate possible changes.
They exclude preparation, planning and Blender publication.

#### Where the surface time goes

Replay every physical owner from the saved plan in shuffled order, using
the same compact routing. Charge each interval to the innermost active
operation, including attempts later rejected. The timing wrapper checks
pavement coordinates and quad order against the fresh blocking report.
All 48 Bergamo and 448 Beijing owners matched. Other surface tasks in
those components belong to an owner already counted. Instrumentation,
machine load and capture overhead affect the totals.

| Exclusive time in seconds | Bergamo 133 | Beijing 1 |
| --- | ---: | ---: |
| Fixed rim fit | 6.8 | 112.3 |
| Shape correction | 2.8 | 37.7 |
| Grading outside the above | 6.0 | 35.3 |
| Boundary field preparation | 12.1 | 67.0 |
| Boundary field evaluation | 5.9 | 28.7 |
| Source endpoint evaluation | 4.6 | 28.3 |
| Source rule construction | 4.1 | 24.4 |
| All measured surface work, including other operations | 72.2 | 474.5 |

A trace of ordered XY, face indices and solver settings identified around
8.72 s of repeated fixed rim fits and 13.55 s of repeated shape correction
in Beijing, versus 0.53 s and zero in Bergamo. This is a screening estimate.
In particular, the trace did not distinguish every positional guide argument.
A reuse decision must compare all inputs that can affect the result.

#### Keep the current fit

A trial on five Bergamo and nine Beijing owners used a five-pair L-BFGS
history, diagonal scaling by incident corner distortion and Jacobian,
and backtracking that requires positive Jacobians and lower energy.
The trial used one fifth of the usual iteration budget.
It kept the original rim and energy, using the existing fit for meshes below
64 faces or budgets below 100 iterations. It declined a stalled first step
or a final corner sine below 0.002. Those thresholds only selected a solver.
The normal publication checks still decided whether to accept a surface.

Beijing 691 failed the existing stored grass quality check. Of the 13
successful surfaces, five changed their quad count. Beijing 1701 grew from
619 to 942. A different iterate may alter later edge rotations, subdivision,
grass and the layout ultimately selected. Reject this general substitution.
Keep the grass guard and the original descent.

#### Batch the boundary values and gradients

The field projects onto physical edges. A single edge may use several
prediction polynomials. Flatten the **declared prediction intervals** in
the original order, while keeping one physical edge, projection and weight.
For each eligible piece use the same 17 residual samples and six fit nodes

```text
t[j] = j / 16                        for j = 0, ..., 16
u[k] = (1 - cos(k × π / 5)) / 2      for k = 0, ..., 5
```

Each sample is the triple of height and both components of the physical
gradient. For a window of `m` pieces, stack the three columns of each
piece side by side into a `6 × (3m)` array and use the same degree-five
NumPy polynomial fit. Evaluate by Horner's rule on the 17 test points.
Keep each piece's own maximum absolute residual and maximum sampled
gradient norm. For a supplied curb polynomial, retain the supplied
coefficients and check those first. Keep the existing per-piece tolerance
(default `1e-8`) and full scalar degree 5, 10 and 20 fallback.

| Captured pieces | Total | Batched | Scalar | Original s | Trial s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bergamo, four owners | 3,781 | 3,781 | 0 | 4.608 | 0.413 |
| Beijing, twelve owners | 6,585 | 5,856 | 729 | 7.032 | 2.411 |

These are single local replays of the first captured field per owner,
including fallback. All 10,366 coefficient arrays matched byte for byte.
All maximum residuals and sampled slopes matched. The Beijing scalar cases
included 498 mapped pieces and 196 source offsets. Beijing 629 and 154
therefore saw little benefit. The result depends on the array library
and numerical backend. Check the target Blender distribution separately.

#### Whole surface comparison

A second prototype combined the batch with assembly-local reuse of
endpoint and corner samples, and a bounded record of already completed
quad fits and shape corrections within one surface. It kept the ordinary
fit algorithm and every fallback. Reload each prepared plan for each run
and alternate which version goes first. Measure the complete surface call,
including failures and any grass built within it. Compare coordinates,
ordered face indices and planar UVs separately with the fresh blocking
report. All twelve pavements and both grass meshes matched. The last two
columns count solver calls served from the temporary record.

| Owner | Ordinary s | Trial s | Fit hits | Correction hits |
| --- | ---: | ---: | ---: | ---: |
| Bergamo 441 | 0.652 | 0.566 | 0 | 0 |
| Bergamo 1001 | 0.846 | 0.651 | 0 | 0 |
| Bergamo 1238 | 7.101 | 6.698 | 0 | 0 |
| Bergamo 3341 | 6.403 | 6.402 | 6 | 0 |
| Bergamo 995 | 25.881 | 25.538 | 0 | 0 |
| **Bergamo sample** | **40.882** | **39.855** | | |
| Beijing 1701 | 1.220 | 1.081 | 0 | 0 |
| Beijing 547 | 16.039 | 12.349 | 36 | 99 |
| Beijing 1539 | 9.162 | 5.509 | 2 | 0 |
| Beijing 691 | 22.067 | 23.490 | 0 | 0 |
| Beijing 154 | 3.329 | 3.974 | 0 | 0 |
| Beijing 629 | 7.814 | 8.257 | 5 | 0 |
| Beijing 1051 | 12.284 | 12.780 | 0 | 0 |
| **Beijing sample** | **71.915** | **67.440** | | |

The two samples together went from 112.80 s to 107.29 s. Four Beijing owners
were slower. Owner 691 nearly filled the 4 MiB allowance without any
solver reuse. Owners 547 and 1539 account for most of the savings. One
pair per owner cannot separate machine variation from systematic cost.
Measure the boundary change alone first. Qualify solver reuse separately,
including reverse-order runs on 691, 154, 629 and 1051. Retain it only if
the saved work justifies the memory use and scheduling complexity.
These samples do not establish a fresh network speedup.

#### Implementation boundaries

* Start in [surface_fields.py](../way/street_network/python_backend/surface_fields.py).
  Retain the existing validation, branch counts, offsets, knots, immutable
  buffers and metadata. Bound a window to at most 64 prediction pieces
  (1,472 sample positions). Split or decline it for a smaller scratch
  allowance. Do not accumulate windows across fields. Preserve progress
  inside the scalar fallback, particularly on long runs of mapped rules.
  Let only known pure rules enter a batch. Process custom rules in order
  through the current evaluator without speculative sampling. Discard a
  failed numerical batch before retrying in order. Never catch cancellation.
* Group ordinary `ProfileEdge` rows by the identical approach and station.
  Use the original `physical_gradient` with the original transverse
  coordinates. Sample `_SourceRule` with the original clamped quintic and
  chord direction. Preserve the supplied `CurbEdge` polynomial. Unwrap
  `SourceCurvePieces` only for a unique exact pair of declared bounds.
* For smooth original paths, group positions by path identity. Preserve
  the station anchors, interval side, path orientation, width and original
  profile. In [source offsets](../way/street_network/python_backend/source_offset_rules.py)
  choose the Route piece using the original midpoint rule. Reverse station
  and bank side together when needed. For native ledgers, select the record
  using the original physical metric and enforce its seam tolerance.
  Preserve the Exact miter evaluator, auxiliary extensions, derived or
  paired domains, mapped rules and all uncertain cases on their ordinary
  path. A simplification that crosses a knot can replace one incident
  gradient with the other.
* In [source curb conditions](../way/street_network/python_backend/source_curb_conditions.py)
  reuse both endpoint samples by rule identity and end, and the two
  original slopes by corner identity, for one assembly only. Retain the
  source object while using an identity key. Restrict reuse to immutable
  built-in inputs. Keep incident sides distinct even at identical XY.
  Never publish a cache to a mesh or carry one through an edit.
* Consider the solver cache separately. Scope it to one owner and its
  retries. Allow at most 96 entries and 4 MiB including keys, results
  and reports. Skip large inputs before copying. The prototype charged
  4 KiB per report as an estimate. Use a conservative bound in the addon.
  Require matching solver type and all parameters, array shapes, types and
  bytes for XYZ and ordered quads, including signed zeros. Bypass guides,
  UV-bearing meshes, custom solvers and invalid inputs. Store only completed
  fits, including unqualified reports that may seed later repairs. Avoid
  caching exceptions and calls that returned their original mesh. Copy
  outputs and reports on replay and retain the current seams and material.
  Always run downstream checks. Preserve deterministic attempt accounting.
  Keep a suspended job isolated from any interleaved jobs. Clear retained
  data on success, rejection, cancellation and generator close.

Test the batch and the cache independently. Compare with the ordinary
path on both sides of the window limit, exact knots, reversed routes,
nonzero half crowns, multiple branches, invalid declarations, fallback
and low scratch limits. For reuse, test one-bit changes, vertex order,
changed settings, fixed guides, output mutation, full capacity, concurrent
paused generators and early close. Test both import schedules, unchanged
Update and fresh versus updated edits. Include all preparation, alternate
attempts and grass in the appropriate fresh totals. Reprofile before any
further changes to the fitting algorithm.

### Boundary calculation integrated, December 16

The development branch now uses [bounded prediction windows](../way/street_network/python_backend/boundary_jet_batch.py)
and assembly-local reuse of source endpoints and corner slopes. The
ordinary solver and its retries remain in place. The independent solver
cache experiment above is still outside the addon.

The field replay compared the integrated compiler with the original
per-piece evaluator in alternating order. All 16 captured fields matched
the previously recorded coefficient, offset, knot and incident jet arrays
byte for byte and matched all field metadata. Including field setup, the
four Bergamo fields took 3.576 s scalar and 0.285 s batched. The twelve
Beijing fields took 8.633 s scalar and 2.328 s batched. These measurements
exclude the surrounding mesh build and cannot establish the 10× goal.

All 83 tests in the ten focused suites passed, including the 63, 64 and
65 piece cases, small scratch allowance and forced fit failure. A rank
warning occurred in the polynomial tests. The paired owner runs in
`phase6_integrated.py` overlap other tests and should be used only for
correctness. Check both schedules against the phase 5 fresh component
reports, including attempt records, unchanged Update and edited results,
before assessing the remaining performance gap.

### Fresh component checks after boundary batching

The 12 paired owner comparisons matched all pavement and grass XYZ,
ordered quads and UVs. Separate sequential fresh builds gave the following
numerical times in seconds. Combined includes surface attempts, compound
planning and junction grass. Fresh includes the other preparation work.

| Component | Schedule | Surface | Planning | Combined | Previous combined | Fresh |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Bergamo 133 | Blocking | 77.70 | 35.83 | 113.52 | 81.75 | 144.14 |
| Bergamo 133 | Cooperative | 57.49 | 39.67 | 97.16 | 90.22 | 117.05 |
| Beijing 1 | Blocking | 336.28 | 105.52 | 441.81 | 522.24 | 895.57 |
| Beijing 1 | Cooperative | 337.53 | 105.87 | 443.40 | 508.35 | 897.42 |

Both schedules matched each other and the previous reports for the input
hash, all 153 Bergamo and 1,464 Beijing part records and all attempts.
Unchanged Update rebuilt zero tasks. Each Beijing run still produced three
polynomial rank warnings. The isolated 5 cm edits at Beijing 2755 and
Bergamo 3341 matched fresh edited builds and each other across schedules.
Each rebuilt 11 tasks and changed one junction and two road meshes.

These are single runs on components. Bergamo slowed down, including in
planning, so use interleaved controls before attributing changes to the
compiler. Beijing blocking gives historical ratios of 7.63× for surfaces
and 6.59× combined. Reaching the component targets still requires saving
79.80 s of surfaces and 150.68 s combined. The 10× goal remains open.
The estimated duplicate solver work alone cannot cover the remaining gap.

### Separating measurement variation from work, December 16

The earlier Bergamo slowdown did not repeat in the controlled comparison.
Four fresh blocking builds of component 133 used the same compact selector,
input, Python environment, hash seed 0, single OpenBLAS thread and 1 GiB
system reserve. The scalar control reinstated the previous boundary rule,
endpoint and corner-slope computations. Each run rebuilt the network from
its input and included failed surface attempts and fallback. Times are
seconds. Combined includes planning and junction grass.

| Order | Evaluator | Surfaces | Planning | Combined | Fresh | Process CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Scalar | 67.05 | 28.78 | 95.83 | 116.65 | 116.17 |
| 2 | Batched | 49.26 | 28.36 | 77.63 | 97.35 | 97.58 |
| 3 | Batched | 48.83 | 26.27 | 75.10 | 94.63 | 94.81 |
| 4 | Scalar | 64.56 | 28.81 | 93.37 | 112.28 | 112.56 |

Mean surface time fell from 65.80 to 49.05 s (25.5%) and combined time
from 94.60 to 76.37 s (19.3%). All four reports matched the phase 6
input hash, 153 part records, attempt records and zero tasks rebuilt
on unchanged Update. Keep the batched boundary evaluator. This control
compares two implementations of one operation on an experimental layout.
It cannot establish the overall speedup against the original generator.

### Bounded first repair on a single exterior

Profiling the four one-sided disks in Beijing component 1 showed expensive
local repairs that were discarded by later chart decisions. On owners
540, 547, 354 and 531 the ordinary compact route took a total of 52.99 s.
Deferring a local cell when its smallest altitude relative to the
corresponding edge was below 0.06 reduced this to 23.13 s. This missed
other costly failures. A trial using the existing sparse repair on all
39 applicable four-edge calls took 14.23 s. All three produced identical
XYZ, ordered quads and UVs, with 1,317, 1,184, 1,088 and 1,090 quads.
These diagnostics changed the repair inside the trial. A shippable
selector must retain the complete original attempt sequence.

The sparse repair fixes the four original vertices and uses a single
inner ring, factors 1 and 0.5, at most 16 faces and 64 correction steps.
It still checks both double and stored coordinates. It can quickly
decline a face where the full solver would try three depths, five factors,
rotations and repeated shape corrections. A decline establishes only
that this trial ran out of budget. It says nothing about whether the
intersection can be built.

#### Where to try the limited repair

Use the [compact selector](../way/street_network/python_backend/direct_quad_layout.py)
only when source heights are enabled, there is no competing policy,
the physical layout has one-sided source preparation, and the sole loop
is an exterior with no previous provenance resampling. The existing
candidate list must be empty or just `existing_disk_steps`. Prepend one
attempt to that list and retain all the original retries.

* In [one_sided_charts.py](../way/street_network/python_backend/one_sided_charts.py)
  certify and strictly sample the original group as before. Use only
  the first cut family. When the old selector would have tried existing
  rim vertices first, keep that choice. Otherwise try the normal cuts.
  Keep the original boundary conditions and source proof.
* Pass a local first-attempt flag through the source chart and the two
  [partition repair sites](../way/street_network/python_backend/partition.py)
  to `fixed_rim_chart_steps` and `grade_fixed_cells_steps` in
  [finite_scope_charts.py](../way/street_network/python_backend/finite_scope_charts.py).
  Apply it only to four-edge local repairs. The existing `repair_budget`
  and `collar_budget` also change which seeds are eligible. Leave those
  decisions alone. Preserve the existing budgets, yields and diagnostics.
* Let [CompoundProduct.build_steps](../way/street_network/python_backend/ownership.py)
  arbitrate the complete result. On any ordinary trial rejection, including
  a late height, drainage or seam failure, discard the trial and continue
  through the original candidates. Preserve fatal source checks and
  cancellation. Do not retain modified settings between attempts or calls.

The combined numerical prototype included the two changes below. Each
timed call rebuilt the surface from a separately reloaded prepared plan
and a cold pattern library. Both variants used the compact selector and
alternated order. Timings include attempted repairs and any fallback.
Loading, planning and independent UV comparison are outside this timing.

| Beijing owner | Control seconds | Trial seconds | Limited repairs |
| --- | ---: | ---: | ---: |
| 540 | 14.674 | 4.196 | 19 |
| 547 | 13.612 | 2.559 | 10 |
| 354 | 13.855 | 4.116 | 5 |
| 531 | 10.436 | 1.484 | 5 |
| Total | 52.577 | 12.355 | 39 |

The four trials accepted the first product and matched the reference
XYZ, ordered quads and UVs. This is 4.26× on this subset. The full retry
path was available but none of these four needed it. Add forced early
and late rejections to prove fallback and a cancellation test across
both schedules. The numerical prototype modified methods temporarily
in a single test process. Implement explicit arguments in the addon.

#### Preserve the numerical fit while reducing data movement

[FixedRimQuality](../way/street_network/python_backend/quad_charts.py)
already separates the accepted and trial buffers. The experiment kept
that division, the same search and the same yield locations. It
changed the data layout in the [workspace](../way/street_network/python_backend/quad_workspace.py).

1. Gather the closed face indices (0, 1, 2, 3, 0) from contiguous X and
   Y arrays. Adjacent differences give the four edge components. A take
   with clipping is only safe on validated indices. Never silently remap
   an invalid index. Preserve the current path for unsupported inputs.
2. Keep squared edge lengths from the accepted evaluation. Encode each
   undirected edge as `min(a,b) * vertex_count + max(a,b)` in signed
   64-bit integers after checking the range. Unique keys sort in the
   same order as the original pairs. Count one pins both endpoints. Use
   the first occurrence of each edge to read its squared length, then
   repeat those values for both directions in the original order.
3. For successive edge components (x,y) and (u,v) keep the numerator
   `(x*x + u*u) + (y*y + v*v)` and the determinant `x*v - y*u`.
   Preserve both divisions and scatter each coordinate in the original
   corner, contribution, face order. Build the target indices directly
   so the old gradient buffers need no allocation. Retain the same energy
   powers, pinned boundary, displacement cap and 16 backtracking trials.
4. A previous violation is only a hint. Recompute that face's ratio at
   the current iterate. If still too high, another iteration is necessary.
   Before stopping for quality always evaluate all ratios and corner sines.
   Keep the existing fresh Jacobian check for rejected trials. Keep
   scratch local to one fit and preserve the original error behavior for
   invalid data, unreferenced vertices and nonfinite arithmetic.

Alternating the two evaluators on the recorded fits yielded these
times in seconds. Every result matched the recorded XYZ bytes and the
reference step count, final energy and boundary error.

| Recorded fits | Count | Original | Trial |
| --- | ---: | ---: | ---: |
| Bergamo | 41 | 4.557 | 2.477 |
| Beijing | 458 | 91.958 | 48.486 |

The recordings sample expensive calls. The faster first repair can also
avoid some of those calls, so adding the two savings would double count
work. Keep the existing solver as a test oracle for both powers and test
near-zero determinants, a failed line search, a moved worst face,
noncontiguous input, exhausted iterations and cancellation.

#### Build a four-sided pattern from its perimeter

In [PatternLibrary.quad](../way/street_network/python_backend/patterns.py)
let m and n be the smaller counts on the two opposite pairs and let
s be half the sum of their absolute differences. Reserve the base grid
plus 4s vertices and 3s faces. Copy the base arrays once. Initialize the
four heaps from the exterior indices in the original order on each side.
For a split, write the four replacement faces in the same order, reusing
the original face slot for the first child. Insert the three new edges
and renew the tickets of any other exposed edges of the old face with
their new owners. Tickets matter when two choices have equal lengths.
Each edge on the unit square varies on one axis only. Preserve the
original parity checks, two-million-vertex bound, convexity checks and
immutable byte-limited cache. The grid copy and convexity checks still
scale with area, but Python no longer scans the interior for boundary edges.

The diagnostic used a fresh library for each call and alternated order.
All 711 cases agreed on unit coordinates and ordered face bytes or on
the exception text. The 256 small input combinations were adjusted to
compatible parity, so they include repeats. They took 0.086 versus
0.055 s. Another 450 seeded cases took 1.358 versus 0.318 s and five
large cases took 0.410 versus 0.035 s. This measures cold pattern
creation only. Include strips one cell wide, adjacent split sides,
repeated ties, invalid counts, cache hits and eviction in product tests.

#### What remains to measure

The planning replay rebuilt ownership for Beijing component 1 in
107.34 s with instrumentation. Group members, loop coordinates, order
and span descriptions matched. Exclusive times included 34.54 s in
cycle preparation, 18.95 s in boundary conditions, 12.14 s in ordinary
mouth preparation, 10.75 s in unions for cyclic root support and 10.38 s
in other cycle unions. Very little union time was spent repeating the
same ordered owner and coordinate inputs. Optimizing earlier decisions
and invariant support calculations looks more promising than a global
union cache. Retain the source-width and coverage proofs.

Integrate the three trials in the isolated checkout, then compare fresh
components in both schedules with the phase 6 reports. Check complete
part and attempt records, explain any new speculative attempts, exercise
a real edit and unchanged Update, and measure peak memory. Include the
other compound and island cases, particularly Bergamo 995. Repeat the
matched city and synthetic benchmarks before promoting the compact
selector. The historical Beijing component targets are 256.48 s for
surfaces and 291.13 s combined. The isolated trials do not demonstrate
either target or full-city visual equivalence.

The local diagnostics are `phase7_pair.py`, `phase7_collar.py`,
`phase7_light.py`, `phase7_combo.py`, `phase7_fit.py`, `phase7_pattern.py`
and `phase7_plan_b.py` under `artifacts/streets/junction_layout`. They
use local trusted recordings and belong outside the addon. Retain the
test cases and numerical invariants in repository tests independently
of these recordings.

### Limited repair, fixed-rim descent and pattern integration, December 16

The development checkout now selects the limited repair only in the
experimental compact route. The perimeter builder and coordinate-major
descent also serve ordinary callers. The previous descent remains available
as an oracle and for unsupported inputs. No change was made to the default
layout selection.

The nine focused suites passed 54 tests. The integrated pattern builder
matched the previous implementation on 711 calls, including compatible
small inputs, seeded examples and large cases. Both fresh Bergamo 133
runs matched the phase 6 input, all 153 part records, the attempts and
zero rebuilt tasks for unchanged Update. In seconds, blocking took 46.93
for surfaces and 76.86 combined. Cooperative took 48.62 and 83.54.
Some unit tests overlapped these measurements. Use these runs for
correctness and repeat in isolation before drawing performance conclusions.

For the next checks, compare the phase 8 Beijing component reports
against phase 6 and each other. Check the actual policy changes on the
four one-sided disks and investigate any additional differences. Replay
the 499 recorded fits with `phase8_fit.py` and compare the edited builds
with fresh edited networks under both schedules. Local diagnostics and
reports are under `artifacts/streets/junction_layout`. The two-component
checks alone cannot qualify the default layout or establish city timings.

### Integrated component results, phase 8

The Beijing 1 input hash matched the archived blocking run. The 508
surface tasks include retries. Combined also charges planning and junction
grass. All times are seconds.

| Schedule | Surface | Planning | Combined | Fresh |
| --- | ---: | ---: | ---: | ---: |
| Archived default blocking | 2564.77 | 346.49 | 2911.26 | 3451.92 |
| Compact blocking | 252.05 | 113.04 | 365.09 | 788.47 |
| Compact cooperative | 254.12 | 109.19 | 363.32 | 768.45 |

Relative to that one historical baseline, the surface ratios are 10.18×
and 10.09×. Combined ratios are 7.97× and 8.01×. Reaching 291.13 s
requires another 73.96 and 72.19 s respectively. At unchanged blocking
surface cost, planning would need to fall to about 39 s. Reprofile cycle
preparation, boundary conditions and repeated support construction before
choosing how to divide that saving between planning and surface work.

All 1,464 parts matched phase 6 in both schedules. Only owners 354, 531,
540 and 547 changed policy to limited_disk_steps. Both schedules matched
on attempts, rebuilt zero unchanged tasks and emitted three polynomial
rank warnings each. Junction pavement fell from 549,571 archived quads to
508,832. Full-city comparison and visual qualification remain open.

The integrated replay matched all 499 recorded fits byte for byte with
identical reports. Bergamo took 5.36 s reference and 2.68 s integrated,
Beijing 99.53 and 53.24 s. Moving one point 5 cm in the isolated Beijing
2755 and Bergamo 3341 fixtures rebuilt 11 tasks each, changing one junction
and two roads. Both schedules matched fresh edited builds and subsequent
unchanged Updates rebuilt nothing.

Single synthetic combined times for the reference policy, compact blocking
and compact cooperative were 0.653, 0.544 and 0.450 s for the divided
cross, and 0.179, 0.162 and 0.161 s for the short pair. Both compact
schedules agreed on every part and attempt. These small cases show modest
gains. The reference policy disables early subdivision in the current
code and is distinct from the archived Beijing baseline.

### Reducing repeated planning work, phase 9

This design experiment uses the current numerical backend and locally
recorded inputs for Beijing component 1 and Bergamo component 133. The
first profile of the unmodified code reproduced the phase 8 junction
outputs (including grass) on both inputs. A sampling thread perturbed the
timings, so use its stacks only to locate work. For the trials below,
rebuild the ownership plan from the prepared upstream inputs, discard the
prior plan before the timed call and compare with the saved plan outside
the timer. The comparison keys each group by its ordered members and
checks the ordered loop coordinates and original span descriptions. It
does not check all plan metadata, every unsuccessful trial or the
resulting mesh. These are isolated planning times in seconds.

| Component | Current planning | Trial B | Trial C |
| --- | ---: | ---: | ---: |
| Beijing 1 | about 117.77 | 86.68 | 85.04 |
| Bergamo 133 | 32.20 | about 24.4 | 14.68 |

The Beijing control took 119.11 s including a 1.34 s diagnostic on root
candidates. The table deducts only that measured diagnostic. Single runs
cannot resolve a difference of one or two seconds. Each trial matched
the saved plan on the compared fields. The trial processes ran separately,
with one BLAS thread, a fixed hash seed and the 1 GiB system reserve.

#### B. Avoid work that cannot affect a repair or clearance test

* Before attempting a width-transition repair, scan the actual cyclically
  adjacent boundary owners. The incoming strip must lead into a corner
  with a dimensional composite and a certified width continuation. For
  island repairs there must be a hole with a strip and port, or two
  distinct native strip paths, in consecutive spans. The native witness
  takes its owner from the source region. If the owner-to-path relation
  is uncertain, run the existing repair. Only skip the speculative search
  for a failed join if no join could be repaired. Keep the final profile
  and source checks in full. On Beijing, each repair had 27 ineligible
  groups out of 28. On Bergamo each had two out of two.
* Test the four edges of each swept cell with the existing batched
  finite containment proof. Include every original crossing, capsule
  and vertex test. Filter cell versus operand boxes in original row
  order, at most 128 cells and 32,768 pair slots per block. Stop at
  the first folded cell after processing its valid predecessors. Retain
  the original pair and cell budgets and cooperative yields. Use the
  original loop if a single row would exceed the scratch limit.
* For consumed paths, keep all station and point classifications. Test
  each block of path chords against exterior edges whose boxes can meet
  the block within the required clearance. In the trial, the block box
  expands by clearance plus 1 micrometre plus 1/16 of its largest chord
  extent. Each edge box expands by 1/16 of its own largest extent. This
  padding only adds candidates. Use the exact original determinant,
  crossing and four endpoint projection checks. For production, guard
  coordinate scale, tiny or degenerate edges, nonfinite intermediates and
  unusual input types with the original exhaustive calculation.

#### C. Stream the edge sweep for larger footprints

Keep the existing small grouped splitter. When both one-axis expansions
are too large, use the smaller actual candidate count and process ordered
ranges in blocks of at most 65,536. Stop before changing any cuts when
there are over 524,288 one-axis candidates or over 32,768 retained
two-axis pairs on this streamed path. Keep the original bounds on
8,192 nonadjacent pairs and 1,024 collinear cases. The original splitter
handles an uncertain result or self-contact in the original diagnostic
order. Use the same narrow intersection calculations and cut ordering.
The extra sweep can also serve a single large polygon and up to 256
operands for splitting only, with 256 to 20,000 edges and the ordinary
coordinate and epsilon guards. Leave interval selection unchanged.

The experimental over-budget sweep only applies at the default
8,000,000-test setting. Bound and account for queries and actual
candidate checks before expansion. Retain the indexed fallback and the
original behavior of custom budgets. In particular, preserve the
diagnostic for deliberately small limits. Never pass partially modified
cuts to a second splitter. The trial reproduced all 2,880 captured
Beijing union results, comparing ordered coordinates and provenance
or exception type and text. It took 26.37 s in the union calls. Historical
capture timings used older code and cannot isolate this change.

#### D. Reject a support curve with a missing interval

A successful cyclic support trial must expose the whole candidate curb
on the exterior. Its normalized exposed length must differ from one by
at most 1e-8. Two exploratory point probes flagged 544 of 604 rejected
trials and none of four accepted trials. Do not rely on those probes.
In particular, a point outside the other polygons on a transverse cap
does not determine the position of its final welded endpoints.

Instead, after the actual union splits and before assembling the loops,
use the **original split intervals** and segment labels. For a curb
label with parameters a and b and split fractions u and v, the most
the interval can contribute is

```text
w = abs(b - a) * (v - u)
```

All weights are nonnegative. Before removing any interval the total
cannot exceed the sum of the original absolute curb parameter ranges,
since each chord has disjoint subintervals inside [0, 1]. Require that
sum to be within 1e-10 of one. If a single interval of weight at least
1e-6 will be discarded, even counting every other interval as exposed
cannot attain the required 1 - 1e-8. Welding and hole removal cannot
restore the original source span. The margin exceeds ordinary double
precision accumulation error for the bounded 40,000 intervals.

Probe up to 24 eligible intervals in source order using the very same
midpoints, owner exclusion, bounding boxes and ray arithmetic as the
grouped selection. Require the same other owner to contain the midpoint
strictly at both the ordinary 1e-7 m tolerance and 1e-5 m. No ambiguous
boundary, absent classifier result or absence of witnesses can reject a
candidate. The trial requires a grouped arrangement with at most 20,000
edges, 64 owners, coordinates within 1e6 m, matching source identity
and complete labels. Use an explicit internal rejection result only
for this speculative audit. Preserve the normal union API and every
test on any potential success, including the full transverse cap test.
Do not enable a shortcut for invalid input or bypass budget errors.
Check the later loop diagnostics on malformed arrangements during
integration. Where diagnostic equivalence is uncertain, keep the full
audit.

Within one support search keep one immutable sampled strip and its
transverse cap per original approach. The approach, support geometry
and settings are fixed for the search. Reuse only if the exact extent
and ordered contact stations are unchanged. Replace the entry when
either changes and discard the cache on return or cancellation.

On Beijing, C plus these two changes took **73.60 s** for planning and
matched the same group, loop and span comparisons. It built 160 strips
and reused 1,837, with 541 early rejections in 608 audits. The reference
had 604 rejected and four successful trials. A comparison of the eventual
plan alone cannot certify every intermediate rejection. D was only
measured on Beijing. The 73.60 s measurement is still above the roughly
39 s planning allowance at the phase 8 surface time. A fresh integrated
measurement is required to assess the combined target.

#### Integration and measurement checklist

1. Integrate B and C independently with the original fallbacks. Cover
   ineligible and eligible native joins, narrow incursions, parallel
   contacts, custom pair limits, cancellation and grid fallback. Compare
   original and optimized diagnostics and retain bounded allocations.
2. Integrate the search-local strip reuse. Instrument D against the full
   audit first, matching every proposed rejection, exception and attempted
   candidate in order. Enable it only in the verified domain. Exercise
   hidden curbs, cap-only failures, coincident owners, holes, invalid loops,
   tiny intervals, tolerance boundaries and qualifying support curves.
3. Rebuild both components from fresh inputs in both schedules. Compare
   all attempts, pavement, grass, UVs and metadata with phase 8. Test
   edited and unchanged Update, measure peak memory, and rerun matched
   synthetic and city cases. Count every fallback. If the combined time
   is still high, investigate the remaining repeated boundary sampling
   and field evaluation on the surface side. Keep the compact selector
   experimental pending coverage and visual checks.

Local diagnostics in `artifacts/streets/junction_layout` include
`phase9_profile.py`, `phase9_plan_b.py`, `phase9_plan_c.py`,
`phase9_replay_c.py` and `phase9_plan_d.py`. They run from the isolated
checkout's tests directory using trusted local recordings. The addon
must not depend on these files or their experimental runtime patches.

### Phase 10 integration and remaining checks

The isolated branch was fast-forwarded to `buildings_gn` at
`bf4a25613369dad34900379796ed5ff26a0462eb`. The backend now implements
the repair eligibility checks, batched mouth and support clearance,
bounded sweep, local strip reuse and the split-interval curb test.
The public union still runs to completion. Only the speculative cyclic
support audit supplies a rejection callback.

The integrated union replay matched all 2,880 recorded outcomes (27.41 s
in the union calls). The local `phase10_shadow.py` diagnostic forced the
complete union after every proposed rejection. Of 608 Beijing audits,
540 rejections lost required curb length and one raised the existing
boundary incidence exception, which also rejects a trial. Of the 67
remaining proposals, three lacked curb length and 64 still needed the
remaining checks. Bergamo 133 had no such probes. Both saved plan
signatures matched. These are correctness checks, not fresh timings.

The focused suite passed 56 tests including the new streamed sweep and
missing-interval tests. The internal angular union suite separately found
a one-ulp mismatch between the translated inner cut and grass crest.
Canonicalizing only roundoff at the shared cut fixed the zero-exaggeration
test. Two exact-polyline tests still fail at junction 500, including the
initial build of the combined edit test. Restoring the previous sweep
eligibility reproduced them. Tracing the initial build found no calls to
the changed bank probes, clearance routines or cyclic support search.

Investigate `test_python_street_internal_unions.network(0)`. The original
jet points outside the retained chain in `SourceCurbConditions._chain_steps`.
The transition retry expects original junction metadata on cycle corners,
but the two owners are ordinary intersection layouts 500 and 501. The
anchor heights observed were 0.0799998681 and 0.0798224564 m with a 0.1
slope limit. Preserve ownership, native contacts, drainage and slope checks
when handling ordinary layouts. Recheck both interpolation modes, edited
and restored builds, then run fresh component comparisons in both schedules
with `phase10_fresh.py` against phase 8 before drawing timing conclusions.

### Phase 11 design for clipped crests and attached separator caps

These are numerical trials on the phase 10 checkout at `bf4a2561`.
The isolated diagnostic `phase11_clipped.py` in
`artifacts/streets/junction_layout` supplies temporary replacements in
memory. The two changes below still need integration. They use independent
physical facts and should be tested separately.

#### Reconcile the generated portion of a mixed chord

In `test_python_street_internal_unions.network(0)`, the shared Section
301 runs between junctions 500 and 501. Two circular corners on each
side meet before reaching their intended contacts with 301. Each retained
outer end has a chord containing both an original offset segment and a
piece of the generated arc. The whole mixed chord was treated as a fixed
anchor. The two anchor samples were on the arcs, already descending
towards the swallowed contacts. On one side the projections of the two
gradients on the inward normals were -1.69e-6 and -1.19e-4. The actual
native contacts are both at 0.07999999821186066 m with zero gradient.

Handle this case locally in `SourceCurbConditions._chain_steps` when
the ordinary direction check would reject the chain. Retain the direction
check and the independent source checks. The retry needs all these facts.

* A closed physical loop, ordinary original junction layouts, no bank
  softening, and a single change of owner within the contiguous generated
  chain. Each original boundary must be the current prepared layout for
  its member, with the original circular corner and current native
  approaches. The clipped arms are opposite ends of one shared claim
  with the corresponding ordered owners. No branch depends on fixture
  IDs, coordinates or sampling counts.
* The two adjacent mixed `SourceCurvePieces` consist respectively of a
  native lead then an unanchored arc, and an unanchored arc then a native
  lead. All records of each lead refer to the same `SourceOffsetRule`.
  Verify the matching tangent phases, side, native half profile, current
  Section and path identity, and contiguous exposed parameter intervals.
  The intervening spans must all be generated pieces of those two arcs.
  Retain every mouth, fixed anchor and original parameter break.
* Both exposed native contacts must have the same actual positive crown
  level and zero gradients. This gives a constant solution of the usual
  quintic interpolation of heights and crossfalls. Rebuild only the two
  mixed rules in the local result, using the original native lead rules
  and a constant, zero-gradient arc over each original arc subinterval.
  Use the resulting endpoints to construct the intervening curb rules.
  Keep cached source rules immutable. If any premise fails, retain the
  previous typed failure and reconciliation path. Do not assign new
  original-junction metadata or introduce a fictitious bank extension.

The diagnostic checked identical breakpoints and sampled both sides
of every mixed piece at nine fractions. All native samples matched
exactly. Test reversed storage, trimmed or stale parents, unequal crowns,
nonzero jets, ordinary unaffected chains and genuine conflicting anchors.
Check that the span map always agrees with the current layout and that
the newly constructed intervals are identical before accepting a retry.

#### Repair a steep grass cap only where necessary

The crest repair exposed an independent failure at the other end of
the same carriageways. On the original 177-quad cap, the worst face
slope was 11.08%. One face with three prescribed boundary vertices
forced a minimum slope of 10.73% regardless of the fourth height. The
existing concentric inset produced an 11.80 edge ratio and failed the
quality guard. The direct five-quad pattern selected a different inset,
kept the complete outer edges and achieved a maximum ratio of 7.524.

In `AttachedAngularPlan.separator`, keep successful caps. Check the
original physical cap and the float32 display reconstruction at the
actual exaggeration (use physical scale one for a zero display).
For a violation use the existing fixed grass solver. Compute
`PublicationSlopeGuard.fixed_gradient_floors` with the original boundary
mask before solving. For unavoidable fixed-corner violations only,
use the existing `direct_quad_layout.inset_cells` choice in both
precisions and replace each offending face with four ring faces and
one central face. Initialize all three coordinates by the same selected
bilinear weights. Preserve existing uses of the planar pattern API.
Require a maximum of 16 such faces, four extra cells per replacement
within the remaining combined budget, identical original boundary edges,
unchanged seam IDs and positive, well-graded quads. This step precedes UV
generation. Avoid dropping existing UV layers on any general mesh path.

Apply `fixed_grass_heights.reconcile` using the explicit physical mesh
and matching display mesh. Retain the corrected physical mesh for
assembly and queries. Recheck physical and stored slopes, drainage,
boundary identity, total cells and assembled topology. Refresh the
reported quality, counts, physical slopes and correction metadata.
Keep the original error on an unsupported or unqualified repair.
Include the changed output policies in the relevant Update signatures.

#### Trial results and next checks

The trial passed all five internal angular union tests, including
the combined edit, equality with a fresh edited build, restoration,
unchanged remote products and anchors, reversal, translated datum and
zero exaggeration. The exact case used one extra four-cell ring at
each of two remote caps. Over ten cap repairs across the tests, the
largest original physical slope was 11.102%, the largest corrected
physical and stored slopes were 9.953% or less, maximum interior
correction was 0.226 mm and the final drainage fill was zero. This
does not measure full-network speed or prove general coverage.

Integrate the two changes and targeted tests in the isolated checkout,
then return to the fresh timing and parity checks in phase 10. Compare
parts and attempt records, investigate any change from the previous
successful cases, and account for failed paths and memory as before.

### Phase 12 integration and fresh component measurements

The development checkout at `bf4a2561` now includes the phase 11
clipped-crest and attached grass cap repairs. The new crest handler is
only called on a rejected direction check. It requires two current
original layouts, contiguous circular fragments and opposite ends of
the same claim. It returns local replacement rules with identical native
breakpoints. Both the surface and separator task policies were advanced.
Physical cap insets preserve the outer edges, initialize the four new
vertices from the chosen bilinear weights and run the fixed grass solver
before UV assignment. The normal and float32 slopes are checked separately.

The 29 tests across clipped crests, direct quad layouts, internal angular
unions, source offsets and curb conditions passed. The cooperative exact
fixture agreed with blocking on coordinates, faces and UVs. The isolated
5 cm edits at Beijing 2755 and Bergamo 3341 each rebuilt 11 tasks and
changed one pavement and two roads. Both schedules matched a fresh
edited build and a repeated Update rebuilt nothing.

The compact layout is still experimental. The numerical benchmark ran
one process at a time with hash seed zero, one OpenBLAS thread and the
1 GiB available-memory reserve. Each run read a new network from its
original input. The working set includes loading the recording and
checking Update. Seconds below exclude UI waits. Combined includes
every fresh junction surface task, including its unsuccessful work,
plus planning and junction grass. Fresh includes the rest of the
numerical network preparation too.

| Component | Schedule | Surface | Planning | Grass | Combined | Fresh | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bergamo 133 | Blocking | 53.395 | 14.578 | <0.001 | 67.974 | 84.168 | 197 |
| Bergamo 133 | Cooperative | 56.685 | 11.781 | 0.001 | 68.466 | 83.967 | 197 |
| Beijing 1 | Blocking | 282.100 | 55.777 | 0.004 | 337.881 | 844.356 | 1319 |
| Beijing 1 | Cooperative | 222.745 | 55.907 | 0.003 | 278.655 | 635.511 | 1319 |

Both schedules matched phase 8 and each other on input hashes, recorded
layout attempts and all part records including owner, material, XYZ,
faces and UVs. Bergamo had 68 surface tasks, 153 parts and 73,172
junction pavement quads. Beijing had 508 tasks, 1,464 parts and 508,832
junction pavement quads. Unchanged Update rebuilt zero tasks throughout.
Both Beijing runs emitted the same three NumPy polynomial rank warnings
seen in phase 8.

The Beijing input matches the archived blocking baseline of 2,564.77 s
surface and 2,911.26 s combined. Against that single run the blocking
ratios were 9.09× and 8.62×. Cooperative ratios of 11.51× and 10.45×
use a different schedule from the baseline. The blocking combined gap
is 46.76 s. The schedule difference affected many owners and varied in
size across the run. Avoid attributing it to scheduling from one pair.

The synthetic divided crossing took 0.490, 0.313 and 0.314 s combined
with the current reference, compact blocking and compact cooperative
policies. The short pair took 0.138, 0.137 and 0.139 s. Parts matched
across the three policies for both. The reference here disables early
subdivision in the current backend. These small fixtures demonstrate
no order-of-magnitude gain.

For the next design, examine the work inside the surviving island
layouts. Bergamo 995 alone took 25.83 and 26.36 s for 13,510 pavement
quads. Beijing 185 took 26.79 and 26.34 s for 16,946. Also investigate
Beijing 691, whose 7,877 quads took 18.26 and 10.69 s. Separate repeated
field evaluation and constraint checks from planar fitting before
choosing how to shorten these paths. Keep the tests for exact retained
contacts, partial chords and fixed grass slopes. A repeatable 10× gain,
matched full-city results, visual review and default policy qualification
remain open. Local diagnostics are `phase12_fresh.py` (one argument per
process, `bg_block`, `bg_coop`, `bj_block`, `bj_coop`),
`phase12_controls.py` and `phase2_edit.py` under the street layout
artifacts folder. Use a new report prefix for subsequent measurements.

### Island junctions and local shape changes, December 17

These are numerical design experiments in the isolated street checkout at
`bf4a25613369` with the phase 12 edits. Keep the compact selector experimental.
Replaying an owner from its saved plan omits fresh planning and other network
tasks. It measures the owner's attempted charts, including retries, rejected
work and any grass constructed inside the surface. The reference for geometry
is the phase 12 blocking component report. Local Python 3.12.14, NumPy 2.3.5,
one OpenBLAS thread and the 1 GiB available memory reserve were used here.

#### Identify the work before choosing the method

A sampling thread recorded the active Python stack roughly every 3 ms.
The times are approximate wall seconds. Nested costs overlap. For example,
the field time for Beijing 185 includes a second query during slope recovery.
The planar chart and surface columns show separate construction steps.

| Owner | Total | Planar chart | Surface on chart | Selected work inside those stages |
| --- | ---: | ---: | ---: | --- |
| Beijing 185 | 31.82 | 11.51 | 19.89 | 10.63 field evaluation, 3.45 planar distribution |
| Beijing 691 | 13.09 | 11.13 | 1.90 | 7.43 fixed-rim fitting including the rotations' fits |
| Beijing 122 | 14.36 | 5.80 | 8.29 | 3.54 field evaluation, 2.87 planar distribution |
| Bergamo 995 | 21.72 | 10.28 | 11.03 | 4.85 fixed-rim repair, 3.06 field evaluation, 2.39 projection |
| Bergamo 1238 | 5.51 | 4.24 | 1.20 | 2.12 shape metrics and gradient alone |

All five reference replays reproduced ordered XYZ, faces and planar UVs
for pavement and available grass. Time varied during the experiments,
especially when system memory was low. Do not compare these numbers
directly with the fresh phase 12 reports.

#### A. Separate the three values of each projected boundary sample

In [surface_fields.py](../way/street_network/python_backend/surface_fields.py),
each query projects onto **every** physical edge. On the four large island
examples only about 0.1–0.6% of sampled projections fell strictly inside an
edge. Retain the nearest-end selection and the existing search and Horner
calculation on interior projections. Split the dense temporary jet into
three contiguous planes for height and the two gradient components. Use
the same dot-product order, clamping, room, hyperbolic tangent and
inverse-fourth-distance weights as the current evaluator. Keep the edge
reduction order. Reuse local arrays after their last read. Never mutate
a field, boundary or caller buffer.

The trial used approximately 24,000 pairs per window and kept the smaller
existing row limit, including one row for a very long rim. Preserve the
ordinary evaluator for short input, low-degree jets and custom fields.
For integration keep temporary storage within the original scratch allowance,
including any per-edge copies. Transposed views can avoid copying whole
rims when the scratch allowance is small. Yield between windows.
On slices of all four recorded fields, 20,000- and 32,000-pair trials
matched every height bit. The faster window size varied between cases.

#### B. Avoid calculating elevations that will be replaced

In [compound_surfaces.py](../way/street_network/python_backend/compound_surfaces.py)
the initial height for every referenced node is immediately overwritten
by its own boundary rule. For a finite, built-in double-precision chart,
evaluate the raw field on the remaining nodes in original order. Keep
the boundary rule calls, including both incident sides at a seam. Retain
the original validation for all XY coordinates. An entrance can override
a height in the assembled boundary data, so its vertex array cannot stand
in for evaluating the rule.

Forward the existing chart sample into initial, deferred, refined, corner,
finite-port and source reconciliation. Beijing 185 queried all 18,757
positions twice against 3,594 edges. The second query had the same field
and identical ordered XY bits. The initial slope recovery had received
no sample. A reuse check needs the same field object, dtype, shape, row
order and every XY bit, including signed zeros. Additionally every
skipped node must still be fixed by the receiving solve. Record the mask
within the 2 MiB limit. If any check fails, evaluate the field again.
Restore fixed XYZ from the current input before solving. Always run slope,
entrance, drainage, source and publication checks.

#### C. Limit a backtracking trial to faces whose coordinates can change

For [quality_correction.py](../way/street_network/python_backend/quality_correction.py)
the ratio and angle losses are squared positive parts. A face contributes
zero gradient if its ratio is at most the **target** ratio and all sines
are at least the **target** sine. Use those targets, which are stricter
than the publication limits. Compute the gradient on the remaining faces
in their original order, preserving the order of the four scatters. Only
unfixed vertices with a nonzero component can move. Recalculate metrics
on **every face incident to those vertices**, including faces previously
within limits. Otherwise a step can create an undetected fold or a new
bad cell.

Keep full ordered ratio and sine arrays. Every trial overwrites the same
moving rows before scoring. Reject a fold or short edge before overwriting
anything. Use the existing full reductions, loss threshold, history, best
iterate, line search and final independent validation. On acceptance rebuild
the moving set from the accepted metrics. Keep trial state local to a single
solver call. A rejected step must never seed a different search. Guard
nonfinite arithmetic, unusual inputs and dense changes with the ordinary
calculation.

Alternating the ordinary and moving-face routines twice each gave these
mean times in seconds for individual corrections. All corrected XYZ bits,
history, accepted steps and reports matched. The comparison includes a
case where the existing fixed-guide subset is already small.

| Owner | Faces | Ordinary | Moving faces | Decision |
| --- | ---: | ---: | ---: | --- |
| Beijing 691 | 7,862 | 1.049 | 0.168 | Try the moving set |
| Bergamo 1238 | 2,971 | 2.502 | 0.516 | Try the moving set |
| Bergamo 995 | 13,510 | 1.940 | 2.648 | Keep the existing fixed-guide subset |

Prefer the existing static subset whenever available. The combined trial
also kept the existing method below 256 faces. These are selection hints,
not changes to acceptance criteria.

#### D. Store the four corners contiguously across faces

In [fixed_rim_descent.py](../way/street_network/python_backend/fixed_rim_descent.py)
gather five rows of vertex indices in corner order, repeating the first.
For each coordinate compute four contiguous edge rows and repeat the first
edge in a fifth row. Shifted views now give both consecutive edges without
a per-face shuffle. Preserve the original numerator and determinant order,
return the energy terms to **face-major contiguous order before summing**,
and keep the exact order of the gradient scatter, violation witnesses and
accepted-edge lengths. A transposed view alone can change a NumPy reduction.
Use the same pinned vertices, backtracking powers and iteration budget.

Two alternating runs of each variant on four recorded fits matched all
coordinates, final energies, boundary errors and step counts. The two
7,862-face fits from Beijing 691 took 1.356 and 1.481 s on average before,
1.024 and 1.003 s with the new arrangement. The smaller 2,010-face fit
went from 0.236 to 0.206 s. The Bergamo 1238 fit went from 0.507 to 0.359 s.
The combined trial uses this layout from 512 faces. Retain the original
fallback for invalid or unsupported inputs. Keep scratch bounded to a fit.

#### Combined diagnostic result

All five candidate replays matched the phase 12 reference and the
instrumented original on the nine meshes, with 57,482 pavement quads and
6,391 grass quads. The comparisons covered bitwise XYZ, ordered face
indices and planar UV coordinates plus the measured ratio, corner sine,
height and slope statistics. These changes leave the quad count unchanged.

| Owner | Initial rows omitted | Rows in reused sample | Candidate wall seconds |
| --- | ---: | ---: | ---: |
| Beijing 185 | 3,622 | 18,757 | 72.48 |
| Beijing 691 | 908 | 8,331 | 30.73 |
| Beijing 122 | 2,220 | 17,263 | 31.35 |
| Bergamo 1238 | 600 | 3,296 | 14.88 |
| Bergamo 995 | 2,668 | 0 | 52.59 |

The 10,018 omitted rows would all have been overwritten. The reuse
column includes hits already available in phase 12. Only Beijing 185
had an additional full duplicate query in the reference captures.
The moving-face trial ran on two corrections. Bergamo 995 retained
the existing correction. The corner-major representation ran on 54 fits.

The later candidate wall times were **higher for all five owners** than
the earlier sampling runs. The sessions differed in instrumentation and
system conditions, with available memory falling below the reserve
between experiments. There was no contemporaneous paired control for
these complete calls. Treat the combined result as a geometry comparison.
Neither an aggregate gain nor the cause of the slowdown is established.
Keep each optimization independently switchable in the diagnostic until
the paired check below.

#### Integration and qualification order

1. Start with B. Cover change of field, one-bit XY edits, permutation,
   removed fixed nodes, masked height replacement, incompatible dtype,
   empty interior, a changed mesh size and the byte limit. Compare a
   retry with its uncached counterpart including rejected candidates.
2. Add A independently. Check both endpoints, project exactly onto a
   knot and either side, include many interior projections, long and
   short rims, a zero elevation range and a small scratch allowance.
   Match the scalar reference at the first and last row of each batch.
3. Add C only for standard validated finite inputs in the sparse regime.
   Test neighbors that become invalid, folded trials, changing touched
   sets, fixed guides, stalled searches and an iteration cap. Retain the
   original evaluator as an oracle. Compare every accepted step, loss,
   history and result. Test closing a paused generator and interleaving
   two independent corrections.
4. Add D last. Test both energy powers, clipped movement, failed line
   searches, strided meshes, pinned holes, witness changes, invalid indices
   and both sides of the size threshold. Compare to the existing descent.
   Measure peak scratch and keep all current cancellation points.
5. Alternate old and new implementations on matched owners under comparable
   load, using fresh processes and the same numerical runtime. Record
   wall and process CPU time, memory, failed attempts, correction calls
   and hits. Use fresh component runs to decide which changes to retain.
   Compare all attempts and part records, both import schedules, unchanged
   Update, edits versus fresh builds and synthetic controls as in phase 12.
   Full-city coverage, visual review and both 10× criteria remain open.

The local files are `phase13_sampling.py`, `phase13_capture.py`,
`phase13_fields.py`, `phase13_shape.py`, `phase13_energy.py` and
`phase13_candidate.py` under `artifacts/streets/junction_layout`.
Run the sampler, capture or candidate from the checkout's `tests`
directory with arguments `bj 185 691 122` or `bg 1238 995`. The candidate
temporarily substitutes numerical methods within the diagnostic process.
It accepts a `TESTS` environment variable selecting the trial letters.
Keep the local scripts and trusted recordings outside the addon.
Use repository test fixtures for permanent coverage.

### Island calculation integration and paired replays, December 17

The development checkout now uses the separate jet components, the
masked chart sample and the moving-face correction from A, B and C.
D remains outside the addon. The four-change prototype slowed Beijing
691, which spends much of its time fitting fixed rims. That comparison
does not isolate D. Qualify it separately before adding another kernel.

The chart sample tracks omitted vertices and counts their mask against
the 2 MiB limit. All skipped rows must still be fixed at reuse. The moving
subset applies to the built-in double-precision correction on meshes of
at least 256 faces with fewer than half the vertices pinned and absolute
XY coordinates at most 100 million. Existing fixed-guide subsets take
precedence. Tests cover a mask change, all-fixed input, the byte limit,
partial and exhausted correction budgets, and comparison with full scoring.

The first prototype timing harness read live source for each substitution.
It stopped before Bergamo 995 when the checkout changed. Discard that
incomplete comparison. The table uses separate processes for the unchanged
pre-integration modules and the integrated code. Each process loaded the
same saved plan. Bergamo ran the previous code first. Beijing ran the
integrated code first. All nine mesh records matched on ordered positions,
quads, planar UVs and measured quality. Wall times are seconds.

| Owner | Previous | Integrated |
| --- | ---: | ---: |
| Beijing 185 | 31.741 | 24.542 |
| Beijing 691 | 12.798 | 13.041 |
| Beijing 122 | 17.001 | 14.083 |
| Bergamo 995 | 24.734 | 28.204 |
| Bergamo 1238 | 9.236 | 5.019 |
| Total | 95.509 | 84.889 |

Process CPU totals were 94.703 and 83.953 s. This one pair saved 11.1%
of wall time across these owners. Recheck the two slower cases, especially
995, before attributing their differences to any individual change.

The divided crossing took 0.565, 0.341 and 0.340 s combined for the
current reference, compact blocking and compact cooperative modes.
The short pair took 0.146, 0.168 and 0.172 s. All parts matched across
modes and unchanged updates rebuilt zero tasks. The 40 focused tests
passed. One NumPy polynomial fit warned about conditioning.

The 5 cm edits at Beijing 2755 and Bergamo 3341 matched fresh builds
in both schedules. Each rebuilt 11 tasks and changed a junction and two
road parts. Local harnesses are `phase14_integrated.py`,
`phase14_controls.py`, `phase2_edit.py` and `phase14_fresh.py` in the
street layout artifacts folder. Use a new report prefix on rerun.

#### Fresh components after integration

Each process rebuilt the component from its inputs with the experimental
compact policy. Surface time includes rejected work and embedded grass.
Combined adds compound planning and separately scheduled junction grass.
Times are seconds. The final column is peak process working set in MiB.

| Component | Schedule | Surface | Planning | Grass | Combined | Fresh | Peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bergamo 133 | Blocking | 54.319 | 13.186 | <0.001 | 67.505 | 85.872 | 196.9 |
| Bergamo 133 | Cooperative | 43.197 | 17.193 | <0.001 | 60.390 | 77.393 | 197.3 |
| Beijing 1 | Blocking | 308.285 | 66.045 | 0.004 | 374.334 | 727.617 | 1317.4 |
| Beijing 1 | Cooperative | 215.259 | 58.100 | 0.003 | 273.362 | 618.728 | 1319.6 |

Both schedules matched each other and phase 12 on input hashes, attempt
records and every part, including XYZ, quads and UVs. Both unchanged
updates rebuilt zero tasks in both cities. Each Beijing run reported three
NumPy polynomial conditioning warnings, as in phase 12.

The historical Beijing blocking baseline gives 8.32× surface and 7.78×
combined for blocking. Cooperative results clear both numerical targets
but the historical baseline used a different schedule. The old Bergamo
selector failed on 995, so no complete matched speed ratio is available
there. The combined Beijing blocking gap is 83.21 seconds.

Beijing 856, 325, 315, 912 and 1051 accounted for about 34 s of additional
blocking work versus phase 12. Replaying those owners alone in blocking
mode took 25.05 s on the previous modules and 23.18 s after integration,
with all meshes unchanged. In particular 856 took 21.10 s during the
fresh blocking run, 6.94 s during the cooperative run and 7.19 s on
isolated integrated replay. The large slowdown did not reproduce on
isolated replay. The cause remains open. Check run-order and machine
variation and record per-stage work and CPU time within matched fresh
runs before attributing the difference to the import mode.

The target still requires a repeatable gain in both measures. Prioritize
a design that reduces the number of complete surface fits and costly
failed attempts while preserving the original acceptance checks. Use 995
and 185 as island controls and keep ordinary owners in the comparison.
Full-city checks, visual qualification, and the decision about enabling
compact generation by default remain open.

### Phase 15. Reusing verified work and reducing flat cores, December 17

These are numerical design experiments in the isolated checkout. They
use the compact selector and saved plans from the same two components.
The addon still runs the phase 14 implementation. The fresh targets
remain open. Saved-plan replays omit planning, preparation and unrelated
tasks and cannot establish either fresh speed ratio.

#### Why the two schedules need paired measurements

In phase 14 Beijing, the 508 surface tasks had identical order. The 25
tasks taking over 2.5 times as long in blocking mode with cooperative
time above 40 ms were concentrated at zero-based positions 19–38 and
115–146 in that order. The isolated test alternated which schedule ran
first for each owner. Both schedules used the same saved plan and ran
to completion without a UI delay. The cooperative wrapper suspended
for just 0.041 s in total. The following times include instrumentation.

| Component | Owners | Blocking wall / CPU (s) | Cooperative wall / CPU (s) | Fits / accepted steps per schedule | Grading search evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beijing 1 | 13 | 115.637 / 114.984 | 113.562 / 112.984 | 249 / 17,291 | 1,781 |
| Bergamo 133 | 4 | 37.347 / 37.125 | 34.870 / 34.672 | 186 / 2,582 | 6,481 |

The order, nesting, failures and recorded work matched in all 17 pairs.
There were 20 radial and 12 planar failures for Beijing and 7 radial
and 4 planar failures for Bergamo in each schedule. All 24 output parts
per schedule matched phase 14 on XYZ, faces and planar UVs. Garbage
collection took 2.05 s blocking and 2.04 s cooperative. This does not
explain the much larger fresh gap. Keep the shared generation path.
Alternate the order of whole runs and record process CPU, wall time and
work counters in fresh builds before assigning a cause to the variation.

#### R. Resume a radial fit after the partition probe

In `CompoundQuadChart._build_with_recovery`, a non-four-sided chart
eligible for longitudinal or reflex cuts can construct radial blocks
with `require_quality=False`, try the cuts, and repeat the same radial
work with quality required. Both routes run the fixed-rim descent.
They first diverge at the rotation check in `LayeredQuadChart._layers`.

Keep the successful local result after fixed-rim improvement and before
rotations. Split out the shared finish function. Pass a short-lived
store explicitly from the one recovery invocation through the probe
and its ordinary retry. Rebuild the partition, ownership, block order
and hole assignments as usual. On an exact hit consume the saved mesh
and resume at the quality check. Repeat every required rotation, failure
path, four-sided fallback, seam, shape, grading and publication check.
Never equate a failed fit with a fitted mesh. Never promote the assembled
probe as a qualified result solely because a block matched.

Match ordered float64 rim coordinates byte for byte, including direction,
first vertex and shape. Keep the same pattern library and all numerical
options, including remaining cell and layer budgets, spacing, inset,
maximum ratio, energy exponent, target and iteration limit. Restrict
reuse to the built-in implementation. Store independent mesh arrays,
seams and metadata before downstream code can change them, in particular
before a hole receives its grass material. Limit the store to 64 entries
and 4 MiB including keys, arrays and overhead. Skip entries that will not
fit. Release all state on completion, failure or cancellation. Avoid
a cache on the chart instance or persistent data shared by Updates.

A shadow check repeated the original fit on every hit. Positions, faces
and metadata agreed for seven blocks across four owners, avoiding 1,494
accepted iterations per pass in the reuse trial. The largest estimated
retained payload was 309,696 bytes. The following totals use two runs
of each version per owner, in reuse, baseline, baseline, reuse order.
They include all attempted constructions within each surface.

| Owner | Hits per run | Steps avoided | Baseline (s) | R (s) |
| --- | ---: | ---: | ---: | ---: |
| Beijing 1539 | 2 | 305 | 8.251 | 6.397 |
| Beijing 1269 | 2 | 585 | 15.004 | 14.774 |
| Beijing 629 | 1 | 300 | 12.046 | 9.434 |
| Bergamo 3341 | 2 | 304 | 10.014 | 10.334 |
| Total from unrounded data | 7 | 1,494 | 45.315 | 40.938 |

The selected total fell by 9.7%. Bergamo 3341 was slower despite
the avoided steps. These cases were chosen for repeated work. Do not
extrapolate that percentage to all intersections.

#### X and Y. Preserve the two values at a curb join

X retains the two original endpoint heights per rule while
`SourceCurbConditions.apply_steps` already has them. Capture starts
before port values replace entries in the vertex array. Capture ends
while checking jumps. An immutable two-row array local to that boundary
needs 16 bytes per rule plus any validity mask. Tie it to the exact rule
tuple. Preserve existing constructors and transition data. In the two
height-only lookups in `CompoundSurfaceBuilder` and `CompoundProduct`,
use the corresponding side only at exact fractions zero and one.
Use the original sample on misses, changed rules or interior fractions.
Keep full gradient queries unchanged. Two rules at a shared vertex can
have different one-sided values within tolerance and different gradients.

Y prefills the existing per-rule endpoint cache in windows of at most
64 rules using the two parameters zero and one in the boundary batch
sampler. Start with smooth native coordinates on one declared piece and
standard profile edges, using exactly the scalar path's profile and
station formulas. Leave Exact miters, knots, ambiguous interval ownership,
specialized rules, unsupported rows, invalid values and small groups on
the scalar path. The trial also sampled some source offset rules. Require
proof of both endpoint station anchors and the same one-sided route
piece before extending batching to those rules. Keep the first rejection
and the existing cancellation opportunities. Avoid speculative exceptions
on unused rules.

On 13 owners X matched 25,840 endpoint heights byte for byte with 360
scalar misses. Y matched 15,172 endpoint heights and gradients. All 17
parts matched XYZ, quads and UVs. A separate kernel comparison alternated
scalar, batch, batch, scalar on 4,712 eligible endpoints in six owners.
Two passes took 1.315 s scalar and 0.229 s batched. The extra endpoint
table construction took 0.005 s across those owners. This is a local
timing. The initial combined XYR trial on eight owners actually took
45.523 s against 40.514 s for the baseline, despite matching geometry.
Qualify R, X and Y separately before enabling any combination.

#### A reusable direct pattern for an ordinary T with a flat core

This is a geometry and mesh-size option. The ordinary direct cases are
already fast. Keep this change separate from timing R, X and Y.

The original corner bands are unchanged. Each approach has one central
Coons block with logical coordinates from zero to h in each direction,
where h is half the band row count. The two edges at zero meet the
guides and the other two meet the neighboring blocks along shared spokes.
For equal rises and a common datum the analytical core is a plane.
Only that plane admits this change without resampling the height field.
Retain the complete outer row of faces against each guide and all its
positions. Preserve every prescribed road profile, curb and corner.

1. For even h of at least eight, retain unit cells in both strips of
   width two along the guides and the four-by-four square at their
   meeting point. In the region starting at (4,4) use stride two.
2. Connect those regions with two-by-two transition tiles starting at
   (4,2) and (2,4). The three faces of a tile use the following local
   lattice points in cyclic order. Mirror every second tile about x = 1.
   Transpose for the other strip and reverse winding on each reflection.

   ~~~text
   (0,0) (1,0) (1,1) (0,1)
   (1,0) (2,0) (2,2) (1,1)
   (0,1) (1,1) (2,2) (0,2)
   ~~~

   Both spokes have the same indices. Use the existing guide, spoke and
   center identities. Construct the quads directly. A 3-to-1 transition
   saved more cells but caused substantially larger edge and angle changes.
3. Compute a reference T once per h using the unit entrances (1,0),
   (0,1) and (−1,0), guide weight 0.75, cubic controls at 0.3 times
   the two unit endpoints, and the mean of the three guide midpoints
   for the hub. Use the same Coons map and weld spokes first. Remove
   the protected first row of faces on each guide from the fit, pin
   the remaining rim and fit the interior of this reference mesh with
   at most 20 shape-correction iterations. Use ratio target 2, limit
   2.2, sine target 0.42 and minimum 0.22. Store only displacement
   vectors and the indices needed to apply each one once.
4. Start the cyclic order immediately after the widest angular gap.
   Require a unique through pair and a compatible ordinary T. Let x and y
   be the separately centered unit and actual entrance points in this
   order. Set a = sum(dot(x,y)) / sum(dot(x,x)) and
   b = sum(cross(x,y)) / sum(dot(x,x)). Add (a dx − b dy, b dx + a dy)
   to each corresponding physical Coons vertex for its stored reference
   displacement (dx,dy). Do not transform the actual guides or elevations.
   Keep the template independent of the first real junction encountered.
5. The diagnostic compared against the dense reference in double precision
   and after float32 publication at unit scale. Require strictly positive
   corner Jacobians above 1e-10, maximum edge ratio at most 8 and
   minimum corner sine at least 0.03. Cap worst and 95th-percentile
   edge ratios at 105% of the original, keep at least 90% of the
   original minimum sine, require no increase in area coefficient of
   variation, cap the 95th-percentile edge length at 110% and the longest
   edge at the greater of the original maximum and requested spacing.
   These are proposed screening thresholds. On any failure keep the
   original construction, including its existing fallback if necessary.

| Component | Direct candidates | Selected T layouts | Original quads, all candidates | Quads saved | Median area variation on selected layouts, before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beijing 1 | 170 | 145 | 241,972 | 45,027 | 0.674 → 0.462 |
| Bergamo 133 | 19 | 18 | 32,820 | 7,485 | 0.749 → 0.484 |

The 52,512 saved quads are 19.1% of the 274,792 candidate quads,
or 9.0% of the two components' 582,004 intersection pavement quads.
The numerical checks included matching directed exterior edges, one
disk with consistent edge incidence, the protected faces and the
original bands, total area, height extrema, maximum physical slope and
planar UV = XY. The longest selected edges reached 0.673 m in Beijing
and 0.660 m in Bergamo at roughly 0.7 m spacing. This changes interior
faces and their UV records. Visual review and terrain testing remain
necessary. Keep the existing path for terrain, non-planar mapping,
unequal profiles, collapsed caps, ambiguous through pairs, non-T
intersections and any unqualified cases. None of the 14 four-way
trials passed the comparative checks. One produced an invalid face.

Independent ten-step fitting on each junction saved only 34,026 quads
under the same checks. In the reusable-pattern run the original direct
builds took 2.39 s in aggregate and constructing and placing the
candidates took 2.83 s, excluding the full comparative audit. The
original build includes work that warmed the second build. Treat the
result as a size saving. Before adopting it, avoid duplicate band work,
bound pattern storage and measure the full cost of screening and
fallback. Keep this option experimental and separate from the speed
comparison until visual quality and fresh cost are established.

#### Next implementation and validation pass

* Integrate R first with cache-off parity tests including a changed
  rim, reordered rim, different remaining budget, failed rotation,
  mutable grass material, byte cap, cancellation and repeated updates.
  Test X independently with a port override, different incoming and
  outgoing heights, transition data, interior fractions and replaced
  rules. Add Y only if scalar parity and its own speed tests pass.
* Do not generally bypass refinement on an initially steep surface.
  Beijing 315 discarded three expensive refinements before reconciling
  its original 3,432-cell chart. Beijing 1051 and 511 use successful
  refinements. A blanket early return changes accepted meshes.
* Isolate the T pattern behind the compact experiment. Test synthetic
  rotations, scale, changed spacing, cyclic ordering and near-degenerate
  input. Compare accepted coverage, physical seams, UV function and area,
  including stored precision. For rejected layouts require unchanged
  output. Check fresh versus edited builds and both schedules.
* Repeat the phase 14 controls and fresh runs. Count rejected work,
  planning and junction grass and track CPU, wall time and peak memory.
  Whole-city benchmarks, visual checks and both tenfold criteria are
  still outstanding. Do not enable the compact policy by default yet.

Local diagnostics in `artifacts/streets/junction_layout` use the trusted
saved plans. They are separate from the addon and are sensitive to source
changes. Run from the isolated checkout's `tests` folder, one process at
a time with one BLAS thread, and archive existing logs before reruns.

| Diagnostic | Arguments or options |
| --- | --- |
| `phase15_paired.py` | `bj 325 856 912 691 315 1051 185 553 122 511 629 1269 1539` and `bg 1238 995 3341 447` |
| `phase15_rad.py` | `bj 1539 1269 629` and `bg 3341` with `OPTIONS=RS` for shadow checks or `OPTIONS=R,base,base,R` for timing |
| `phase15_rad.py` | `bj 1539 325 1269 912 629 856` and `bg 3341 1238` with `OPTIONS=base,XYR` |
| `phase15_jets.py` | `bj 325 856 912 691 185 315 1269 1539 2755 629` and `bg 1238 995 3341` with `OPTIONS=XYS` |
| `phase15_kern.py` | `bj 325 856 912 1269` and `bg 1238 3341` |
| `phase15_fit.py`, `phase15_canon.py` | Each takes `bj` or `bg` |

### Phase 16. Integrated radial retry, source endpoints and experimental T cores

The isolated Python backend now reuses the successful local radial fit
within one recovery invocation. A retry consumes its own copy and still
performs quality checks and rotations. The store is bounded to 64 entries
and 4 MiB with an 8 KiB per-entry allowance for containers and metadata.
Non-default insets bypass reuse. The cache is local to the generator
and is discarded when it closes.

In the integrated R comparison each owner ran with reuse enabled,
disabled, disabled and enabled on the same saved plan. The zero-byte
limit disabled retention. Ordered XYZ, quads and UVs matched phase 14
on all 16 runs. Each column sums two runs per owner in seconds.

| Owner | Disabled | Enabled |
| --- | ---: | ---: |
| Beijing 1539 | 8.802 | 6.727 |
| Beijing 1269 | 17.729 | 16.931 |
| Beijing 629 | 17.349 | 12.582 |
| Bergamo 3341 | 13.225 | 13.139 |
| Total from unrounded data | 57.107 | 49.380 |

The X table keeps native rule heights before port overrides with a
rule-identity check. Interior fractions and all gradient queries retain
the original sampling path. All 21,316 scalar lookups matched a fresh
evaluation byte for byte on Beijing 325, 856, 912, 1269 and 185 and
Bergamo 1238, 3341 and 995. The isolated lookup times were 0.169 s using
the table and 5.052 s replaying the old calls. This excludes building
the table. Y batches only single-record smooth native edges using a
standard Path and Crown, with no internal breaks. Exact paths, route
offsets and general profile rules retain scalar evaluation.

The separate numerical option
`PythonMeshBackend(settings, experimental_flat_tees=True)` enables
the T experiment. Its surface signature distinguishes the experiment
from the standard output. Use only with planar UVs and unit-scale,
terrain-free numerical inputs. There is no UI switch. The default
keeps the existing mesh. The pattern uses the bounded pattern library,
h from 8 through 32, ordinary guide weights of 0.75, equal profile
rises and datums, no collapsed half-profile and gaps within 30 degrees
of a T. The accepted dense mesh provides authoritative guide rows,
bands, fallback and comparative measurements. The candidate selects
logical vertices from the original grid and constructs new quads
directly. The fit runs only when creating a reference pattern.

| Component | Screened | Accepted | Before, all screened | Saved | Additional screening and placement (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beijing 1 | 170 | 142 | 241,972 | 44,661 | 5.248 |
| Bergamo 133 | 19 | 17 | 32,820 | 7,230 | 1.639 |

All accepted candidates retained the exact exterior edges, bands and
protected guide faces, disk topology, maximum slope and planar UV
function. The integrated version retained four more original meshes
than phase 15. The saving is 18.9% of screened pavement quads and
8.9% of the two components' intersection pavement quads. This option
adds work and remains off in timing runs. Review appearance, terrain
and full-component behavior before considering broader use.

The 84 focused tests passed with one polynomial conditioning warning.
Synthetic divided-cross and short-pair outputs matched the reference
in both schedules and unchanged updates rebuilt zero tasks. The control
times were mixed. Local scripts under the street layout artifacts folder
are `phase16_R.py`, `phase16_x.py`, `phase16_tee.py`,
`phase16_controls.py`, `phase2_edit.py` and `phase16_fresh.py`.
Use a fresh output prefix on rerun.

#### Fresh components and Update checks after integration

| Component | Schedule | Surface (s) | Planning (s) | Grass (s) | Combined (s) | Fresh (s) | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bergamo 133 | Cooperative | 38.389 | 11.525 | <0.001 | 49.915 | 65.064 | 197.3 |
| Bergamo 133 | Blocking | 45.479 | 11.386 | 0.001 | 56.865 | 83.715 | 197.1 |
| Beijing 1 | Blocking | 369.502 | 88.865 | 0.005 | 458.372 | 872.871 | 1312.2 |
| Beijing 1 | Cooperative | 224.409 | 91.531 | 0.004 | 315.943 | 677.459 | 1318.4 |

Each process generated a fresh component under the compact policy
with T reduction disabled. Both schedules matched phase 14 and each
other on input hashes, all attempt records and all parts including XYZ,
connectivity and UVs (153 in Bergamo and 1,464 in Beijing). Unchanged
updates rebuilt zero tasks. Both 5 cm edits on the extracted Beijing
2755 and Bergamo 3341 cases matched fresh outputs in both schedules,
rebuilding 11 tasks and changing one junction and two road parts.
Each Beijing run emitted three polynomial conditioning warnings.

Beijing blocking reached 6.94× surface and 6.35× combined against the
historical blocking baseline. The cooperative time clears the absolute
surface threshold but misses the combined target by 24.82 s. Its
schedule differs from the historical reference. Neither result proves
a repeatable tenfold gain. The old Bergamo selector still lacks a
successful matched baseline. These measurements cover components only.

Treat this as a qualification run with variable load. Some numerical
tests ran concurrently with Beijing blocking. The optional T entry
point was added during the series and remained disabled. The first
100 Beijing surface tasks took 247.07 s blocking versus 156.47 in
phase 14, while the next 100 took 64.96 versus 101.16. Even fresh time
outside the combined measure increased from 353.28 to 414.50 s.
Cooperative planning rose from 58.10 to 91.53 s. These results cannot
establish a fresh speed gain from the local optimizations.

Next, isolate planning and the expensive multi-rim owners, especially
185, 122 and 553. Compare interleaved old and new work on identical
inputs, with phase-specific operation counts and time. Seek a larger
reduction in repeated geometrical construction and rejected fits. Run
fresh measurements serially without concurrent checks, on a fixed
source revision. Preserve both schedules, original acceptance gates,
and all rejected work in the accounting. The default selector, visual
qualification, full-city coverage and both tenfold targets remain open.

### Phase 17. Bounded reuse in planning and large junctions

These are numerical design trials on the phase 16 inputs. No production
selector, resolution, quality limit or published mesh changed here.
The planning replay starts with prepared paths and layouts. Its comparison
covers the ordered members of each group, loop XY bytes and ordered source
spans. Full dependency, attempt and output checks still require fresh runs.

#### What to avoid recomputing

In the Beijing 1 planning replay, 2,322 strip proofs included 301 failed
calls (4.15 s) and only 127 exact successful repeats (0.42 s). The 454
other repeated strips had **different boundaries**. Never reuse their
containment results. Of 2,272 ordinary region union calls only 283 exact
successful repeats were seen even without an eviction limit. A separate
608 support probes cost 6.31 s. Timing bins overlap. A replay of interval
construction took 1.50–2.07 s, appreciably less than the sampled stack
suggested. Keep the existing splitter and ordered failure logic for now.

A. Reuse positions, tangents and normals during one planning pass. Only
admit an unmodified Path with a one-dimensional float64 station array of
9–512 values. Key by live path identity and exact station bytes. Make
independent copies when storing and retrieving all three arrays. Never
reuse a frame for a different path, a path subclass, edited controls, a
different array shape or the next Update. Limit the least recently used
entries to 256 and their array and key payload to 2 MiB. Weak references
avoid retaining whole paths. This limit excludes Python object overhead.

Keep this state local to the planning work and out of serialized products.
If implementing dynamic scope, install it only while advancing the planner,
reset it before each yield, and unwind it on close or error. Interleaved
generators must never share state. Bypass uninitialized or mutable geometry
and reconsider this optimization if a path can change during a plan.

B. Reuse the complete-width window proof for a **chain** of source edges.
For a group of at most 128 consecutive edges, use the existing loose edge
bounds and the original intersection, ray and distance arithmetic. Keep
the full polygon for parity. Check both ends of every segment including
the last point of an open chain. Split at every intersection. For each
wrong-side interval require the existing finite capsule certificate.
Below a 1 µm tolerance only the existing 1e-10 m boundary classification
may bypass the scalar test for a wrong-side midpoint. Never square a
negative reduced tolerance. Retain the 32,768-pair bound and a limited
set of prepared loop arrays local to the proof. Limit coordinates,
degeneracy and precision as in strip_windows. Use the ordered original
tests on **any** uncertainty. Only a complete positive result saves work.

Retain the original hidden-curb exposure test and pair budget before
the shortcut, the independent checks on holes inside the original
source polygon afterwards and every original failure diagnostic.
Only occupied or touching hole vertices need the final distance test.
The prototype leaves segment order and all existing yields intact.

C. Assemble unchanged direct quads in runs during prescribed separator
refinement. Preserve the edge incidence, dual graph, parent order, quality
tests, inserted positions, graded cells and existing failure paths. Form
the incidence and template side counts using four ordered integer
neighbors per quad instead of rolling a NumPy array for each face.
For a run of at most 256 unchanged faces with the same four-corner
template and no UV layers, gather nodes in template order. Number the
distinct original IDs by **first occurrence**, apply the inverse to the
template faces, then call the existing assembler with the original vertex
keys. Duplicates inside this run all read the same source coordinate.
Never merge by position. Keep the existing path for split faces, other
templates and UV layers. Bound temporary storage and preserve checkpoints.

#### Measurements and selection

| Isolated replay | Original (s) | Prototype (s) | Matched evidence |
| --- | ---: | ---: | --- |
| Bergamo 133 planning, two orders | 14.222, 12.499 | 10.175, 11.610 | Members, XY and source spans |
| Beijing 1 planning, prototype first | 81.530 | 61.357 | Members, XY and source spans |
| Beijing 553, two orders | 9.978, 10.158 | 9.446, 8.287 | Pavement and island XYZ, faces and UVs |
| Beijing 185 separator refinement, original first and last | 1.589, 1.420 | 0.460, 0.464 | XYZ, faces, seams, vertex map, references and reports |

The first three rows used A and B together. Those trials capped A by
entry count. A second audit added weak references and the byte limit
and recomputed every hit. All three arrays matched byte for byte on
4,906 hits out of 8,084 eligible calls in Beijing and 869 of 1,240 in
Bergamo. Peak payloads were 1,454,880 and 1,565,816 bytes respectively.
Recomputing the hits took 2.498 and 0.656 s. Total lookup, copying and
bypass overhead was about 0.223 and 0.058 s respectively. Use these
local estimates when planning further work. The much larger difference
in the Beijing whole-plan pair cannot be attributed to these changes.

B reduced hidden corner checking from 1.835 to 0.038 s in Beijing and
from 1.814–1.868 to about 0.048 s in Bergamo. At 553 the six one-sided
checks took 2.005–2.088 s originally and 0.483–0.489 s with B, covering
720 batches per run. Of 1,520 synthetic cases including narrow notches,
open endpoints, band limits and translated or rotated polygons, 761
received positive certificates. Both ordered and batched references
agreed in every case. All 663 actual negatives and 96 additional cases
required the original proof. These trials cannot establish equivalence
on arbitrary inputs. Add focused product tests including forced fallback.

C applies to 185 where just 31 of 16,903 original quads required splits.
Both versions produced 16,946 pavement quads. This was an isolated
refinement replay, not an end-to-end timing for the owner.

Keep the Newton arithmetic unchanged. On the first 18 steps for Beijing
185 and 122, the real-component rewrite moved vertices by up to
5.37e-10 and 6.02e-9 m respectively. A shared reciprocal matched these
two seeds but gave inconsistent small savings. Neither justifies risking
changes to subsequent rotations or acceptance decisions.

The isolated experiments use the local phase 16 inputs and the scripts
`phase17_sampling.py`, `phase17_proof.py`, `phase17_windows.py`,
`phase17_shadow.py`, `phase17_counterexamples.py`, `phase17_collect.py`
and `phase17_shape.py` in the street layout artifacts folder. Use the
corrected windows harness for both cities. The earlier trial harness
could not load the one-sided check's relative imports. Timings are local,
single-process numerical replays under the memory reserve.

Next, integrate B and C first, then A with explicit lifetime and
interleaving tests. Preserve malformed-input errors, test memory limits,
compare ordered failures and all parts, and measure serial fresh
blocking and cooperative runs with the same selector and input hashes.
Keep rejected attempts, fallback and planning in the totals. These
savings alone do not demonstrate either tenfold target. The remaining
large costs include height construction, multi-rim fitting, source
strip failures and finding usable cuts. Reassess after integration.

#### Integrated implementation and verification handoff

The isolated checkout on streets_development at buildings_gn base
bf4a25613369dad34900379796ed5ff26a0462eb now includes A, B and C.
The frame cache is local to OwnershipPlan.build_steps and resets before
every yield. It accepts plain NumPy arrays only. ChainProof retains at
most 128 loops and 32,768 loop edges. The unchanged-face batches retain
the original template order and use a maximum of 256 faces per call.
The default selector and Newton updates are unchanged.

All 48 tests passed in the planning_reuse, strip_windows,
conforming_boundary_refinement, cycle_hidden_corners,
one_sided_paired_junctions, paired_source_sampling,
provenance_rim_sampling and compact_island street test modules.
This confirms focused behavior only.

Next run the prepared phase17_fresh.py harness from the isolated tests
directory, one process at a time in order bg_block, bg_coop, bj_block,
bj_coop. Use the same isolated Python environment, one BLAS thread,
PYTHONHASHSEED=0 and the existing memory guard. Each case checks against
phase 16 including all parts, attempts and unchanged Update work.
Check both schedules against one another and run the edited Update and
synthetic controls separately. Never overwrite a prior result. The
fresh component timings and broader qualification are still pending.

#### Phase 17 serial fresh results

The four pending numerical runs above finished with the experimental
compact selector and the memory reserve enabled. Times are seconds.

| Component | Schedule | Surface | Planning | Grass | Combined | Fresh | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Bergamo 133 | Blocking | 41.614 | 10.506 | <0.001 | 52.120 | 71.120 | 196.5 |
| Bergamo 133 | Cooperative | 48.470 | 11.480 | <0.001 | 59.950 | 80.488 | 196.9 |
| Beijing 1 | Blocking | 245.001 | 71.572 | 0.004 | 316.577 | 739.019 | 1314.8 |
| Beijing 1 | Cooperative | 196.676 | 53.695 | 0.003 | 250.375 | 597.956 | 1320.2 |

Both schedules matched phase 16 and each other on input hashes, parts
and attempt records. Bergamo had 68 surface tasks and 153 parts.
Beijing had 508 and 1,464. Unchanged Updates rebuilt zero tasks.
Each Beijing run emitted three polynomial conditioning warnings.
The 5 cm edits on extracted junctions 2755 and 3341 matched across
schedules and against fresh builds, rebuilding 11 tasks and changing
one junction and two road parts each. Both synthetic controls matched
the current reference. Combined reference, blocking and cooperative
times were 0.472, 0.272 and 0.271 for the divided cross and 0.110,
0.113 and 0.139 for the short pair. Local harnesses are phase17_fresh.py,
phase17_controls.py and phase2_edit.py.

The archived Beijing blocking run matched the input hash and task count.
Blocking reached 10.47× surface and 9.20× combined. Another 25.451 s
must come out of combined time to reach 291.126 s on this run. Cooperative
cleared both absolute limits but lacks a matched historical cooperative
baseline. Bergamo improved in blocking and slowed in cooperative versus
phase 16. Timing variability and the missing successful original Bergamo
baseline preclude a repeatable tenfold claim. These are component runs.

Next examine planning and the largest blocking surface owners 185, 122,
691, 1051 and 553 (23.92, 14.47, 12.49, 9.97 and 7.83 s). Seek savings
that also apply to other networks. Keep the existing coverage and quality
checks. Default selection, broader coverage and visual review remain open.

### Phase 18. Scale the planar motion by local distortion

This is a numerical design study on top of phase 17, at checkout base
`bf4a25613369dad34900379796ed5ff26a0462eb`. The prototype runs outside
the addon. The results below are saved-plan surface replays, with the
experimental compact policy. The production selector remains unchanged.

#### Reason for changing the adjustment

Recorded fits from Beijing 1051 accepted 2,400 moves across eight calls.
They requested 7,933 finite and 6,373 infinite energy evaluations including
the initial evaluations. Many infinite results are already cheap because
a previously inverted corner can reject another step. The expensive part
is evaluating all corners at several plausible step sizes on each pass.
At 691 seven consecutive fits on 7,862 quads each took the whole
100-step allowance. Counting only the final successful chart misses work.

Keep the existing fixed-rim energy. Scale each free vertex by its own
curvature, so a nearly collapsed corner takes a shorter step without
forcing the same small step everywhere. This uses one positive scalar
per vertex and no global linear solve. It preserves vertex IDs, edges and
the entire rim during a fit. Later topology choices can still change.

#### Derivation

Use cyclic corner order in each quad. For three consecutive points
A, B, C let e = B − A, f = C − B, J = cross(e,f), N = e·e + f·f,
q = N/J and R(x,y) = (−y,x). Require J > 1e−10 as before. Use the
corner objective q for power one and q²/2 for power two. The latter is
twice the reported q²/4, which scales the gradient and curvature equally.
Continue to report and compare trial costs in the original units.

Let g be the derivative of q with respect to one vertex, j the derivative
of J and k the scalar Hessian of N at this vertex (2, 4, 2 for A, B, C).
J is affine in a single vertex. Therefore

```text
g = (grad N − q j) / J
H(q) = (k I − j gᵀ − g jᵀ) / J
trace(H(q))/2 = (k − j·g) / J = q L² / J²
|g|² = (q² − 4) L² / J²
```

Here L² is |f|² at A, |e+f|² at B and |e|² at C. Half the trace of
the corresponding block of H(q²/2) is (1.5 q² − 2) L² / J².
Sum these contributions from all incident corners into a positive
mass m at each vertex. This is a diagonal approximation to the local
curvature, with the same units as the full Hessian.

For the cyclic edge eᵢ = Pᵢ₊₁ − Pᵢ set wᵢ = 1/Jᵢ for power one or
qᵢ/Jᵢ for power two, and zᵢ = qᵢ wᵢ. The derivative with respect to an
edge combines its two neighboring corners. The negative vertex gradient
is the outgoing edge derivative minus the incoming one.

```text
Gᵢ = 2 (wᵢ + wᵢ₋₁) eᵢ + zᵢ R(eᵢ₊₁) − zᵢ₋₁ R(eᵢ₋₁)
move(P) = sum over faces at P of (Gᵢ − Gᵢ₋₁) / m(P)
```

Scatter the two components and mass once each. Pin both ends of all
edges with exactly one incident face. Check valid incidence and finite
mass before dividing. Preserve Z and the seam arrays exactly. Try
0.85 times the move plus 0.73 times the previous accepted displacement.
On failure halve the unaccelerated step, dropping momentum, with ten
attempts total. After a successful backtrack clear the momentum. Keep
the original signed Jacobian floor and require a strict energy decrease
by the factor 1 − 1e−12. Yield between iterations and backtracks. Skip
already qualified inputs. Once started, run to the short budget or stop
when the search stalls. Reaching a good maximum ratio early says little
about the distribution elsewhere. Never use energy as the final shape,
slope or drainage certificate.

A central difference check on six perturbed grids and 60 vertices per
power gave normalized gradient errors below 5e−8 and relative half-trace
errors below 1.7e−6. Compare the **negative** of the proposed motion
times the mass to the derivative. The first diagnostic used the wrong
sign. The independent check is `phase18_check_motion.py`.

#### Restrict the changed geometry

* C applies to pavement correction on assembled ordinary compound charts
  in `CompoundQuadChart._build_with_recovery`, including assembled
  pavement seed correction in `_build_steps`. Preserve the first complete
  rotation and relaxation pass. Use the scaled method only on later
  rotation passes with a previous history entry. Use 20 sweeps for the
  100-iteration solver and 48 for the 300-iteration solver, power two.
  Exclude grass, initial radial fitting, separate cut families, one-sided
  construction and speculative early policies.
* F applies only to sparse slope refinement of an ordinary pavement.
  Require at least 2,048 original chart quads, and the first subdivision
  must add at most 5% to that count. Decide once per chart and retain
  this decision through its subsequent rounds. Use 32 sweeps for power
  one. Preserve the original projection attempt, refinement decisions,
  re-evaluation of interior heights, coupled fallback and all join checks.
* Both trials require 1,024–8,192 quads in the actual fit. Keep other
  sizes, custom solvers, unsupported budgets, terrain and malformed
  inputs on their established paths for initial integration. Treat these
  limits as measured scope. They do not prove larger charts impossible.
* Pass the mode explicitly from the compact experiment. The scripts use
  frame inspection to distinguish call sites for diagnostics only.
  Keep a per-attempt record of actual use. A failed trial must get the
  original fit from the unmodified input before advancing to a different
  chart family. An accelerated result rejected later in assembly, slope,
  physical ownership or publication needs a clean retry of that original
  route. Keep failed attempts, messages, budgets and timing visible.
  Avoid changing the working copy of the input in a failed trial.
  Never relax hard acceptance checks or trap cancellation.

Why these restrictions matter

* The unrestricted 540 one-sided search changed the rim and took
  74.38 s against 2.34 s. At 405, accelerating a large subdivision
  changed the accepted layout from 1,178 to 1,358 cells and almost
  doubled its longest edge. Both matched the original bytes with the
  restrictions.
* Stopping early at 91 allowed a 12.55 mm local height change. Forcing
  48 sweeps everywhere changed the discarded refinements at 315 into
  an accepted larger mesh. The restricted trial restored the 315 output.
  At 1145 the separate longitudinal route produced a 17.55 mm discrepancy
  when included. It stays unchanged. No production decision depends on
  junction ID, city, world coordinates or timing.

#### Exact-work candidates alongside the scaled method

* D retries phase 13's coordinate-major energy kernel on the original
  descent for at least 512 faces and 100 iterations. Preserve the face-major
  reduction, gradient order, trial rejection and reference fallback.
* V batches visibility candidates starting at the same vertex. Use the
  original distance ordering, eligible endpoint set and cut budget. Limit
  each block to 48 chords and 32,768 edge pairs. Use the original scalar
  direction norms, unchanged determinants and both segment parameters.
  Check collinear candidates with the original routine. Use exhaustive
  midpoint classification on survivors. Consume decisions in the old
  order, including the eight-qualified stopping rule. Keep subclasses,
  oversized inputs and small batches on the scalar path.
* K prepares translated edge components once per visibility kernel.
  Use the same scalar dot reduction for each length and keep the original
  floating-point clipping order. Test equivalence in the target NumPy
  build before enabling it. Bound allocations on large polygons.
* P reuses the phase 17 first-occurrence assembly helper for consecutive
  unchanged four-corner templates in QuadRefiner, up to 128 faces at a
  time. Use only a verified unit template with no new samples. Keep
  split-face field query order, height overrides, seam checks and yields.

On 36 saved split operations from 185 and 122, 2,856 candidate visibility
tests and 1,274 kernel evaluations matched the scalar results, including
rejections. A further 9,967 synthetic visibility tests and 580 kernel
evaluations included translated, very short, collinear and grazing inputs.
The nine paired endpoint replays (Beijing 91, 511, 1051, 691, 315, 1269
and Bergamo 3341, 1238, 778) matched phase 17 XYZ, face order and UVs
with DVKP. Their totals were 84.47 s original and 66.44 s trial.
Timings were noisy, with regressions on 511 and 1051. This does not
isolate the gain of each change. Keep differential tests and measure
the integrated kernel independently of any changes to geometry.

#### Final numerical design trial

The restricted CFDVKP replay included 11 Beijing and three Bergamo
owners. All directed boundary edge sets matched the originals in XY
and XYZ, including the grass. Six pavements changed. The table compares
the two bilinear surfaces at the vertices and quad centers of **both**
meshes using inverse bilinear coordinates. All sample sites were located.
These sampled differences are not continuous error bounds.

| Beijing owner | Original quads | Trial quads | 95th absolute height difference (mm) | Largest sampled difference (mm) |
| --- | ---: | ---: | ---: | ---: |
| 1219 | 1762 | 1762 | 0.347 | 3.645 |
| 1067 | 1229 | 1229 | 0.399 | 2.258 |
| 1051 | 2842 | 2732 | 0.304 | 2.447 |
| 691 | 7877 | 7877 | 0.090 | 3.082 |
| 91 | 2544 | 2530 | 0.131 | 4.602 |
| 511 | 3926 | 3926 | 0.097 | 0.728 |

The other Beijing owners were 315, 405, 540, 1190 and 1145. The three
Bergamo controls were 1238, 3341 and 778. They retained the original
meshes. No Bergamo control entered the changed solver. Across the six
changed pavements, the 95th percentile edge ratio rose at most 4.1%.
The steepest slope at 91 rose from 11.80% to 12.72% within its existing
allowance. Inspect that change and the longer maximum edge at 691
(1.89 to 2.02 m) when reviewing the meshes. Preserve all downstream
checks on stored as well as physical geometry.

Seven owners used the scaled method in 17 fits. Counting face count
times accepted steps for every fixed-rim call on those owners, including
discarded layouts, gives 27,018,102 before and 10,385,236 after (61.6%
less). This count excludes unsuccessful line-search steps and different
per-step costs. It is not a timing metric. The 11 Beijing owners went
from 31,107 to 30,983 pavement quads. This is a solver improvement,
with little change in total mesh size. Do not extrapolate from these
selected calls to a full network.

Local reproduction uses the phase 17 environment and saved plans.
The scripts in the junction layout artifacts folder are numerical
prototypes, not package dependencies. Use fresh output tags on rerun.

* `phase18_counts.py` and `phase18_sampling.py` measure fitting and routing.
* `phase18_visibility.py`, `phase18_visdiff.py` and
  `phase18_check_motion.py` check cut selection and derivatives.
* `phase18_paired.py` uses OPTIONS=DVKP,base and alternating order.
* `phase18_restricted.py` uses OPTIONS=CFDVKP, CAP=48, SNAP=1 and
  TAG=design for the reported run. Use the table IDs plus the unchanged
  controls for each city. `phase18_assess.py` uses the captured meshes
  and base records from the first and fixed series. The earlier series
  are stress tests and include the rejected 540 route.
* The scope of the final replay is limited to the exact input cases
  tested. In particular these are numerical surfaces outside Blender,
  without a fresh plan, terrain, or a full edited-Update comparison.

Next integrate the unchanged-work kernels with differential tests, then
the bounded C and F trials behind the experimental selector. Use explicit
eligibility and retry state, not stack inspection. Check direct quads,
rim ownership, quality in both precisions, slope, drainage, UVs and edit
invalidation. Compare fresh blocking and cooperative runs serially with
all failed attempts and fallback charged. Compare changed owners to the
reference geometrically and both new schedules to each other exactly.
Retain the separate full-coverage, visual, baseline and default-policy
work. The two tenfold targets remain unproven.

### Phase 18 integration handoff

The isolated streets_development checkout and buildings_gn shared commit
bf4a25613369dad34900379796ed5ff26a0462eb at the start of integration.
The working tree includes the preceding experiments. D, V, K and P are
integrated in the normal numerical path. C and F remain opt-in for
planar numerical replay only. In tests/profile_street_quad_layout.py use
both `--compact` and `--scaled-rim` on a fresh engine. The pattern library
holds the selection for that engine. Never toggle it on a live cache.
The ordinary attempt owns a RimTrial, records accepted fits and retries
in scaled_rim_trials, and retries with the original fitter after a
rejection. Individual correction failures retry before chart recovery.
The experimental path is unavailable in the Blender UI.

90 focused tests passed including test_python_street_scaled_rim. The
long descent test checks exact positions and report for both powers.
The other new tests cover visibility, fixed edges and heights, invalid
incidence, cancellation and retry after use. This is local evidence only.

Next run the syntax-checked numerical scripts from the checkout tests
directory, using one process at a time, OPENBLAS_NUM_THREADS=1,
PYTHONHASHSEED=0 and the isolated profile. In the junction_layout
artifacts folder, phase18_integrated.py takes bj or bg and compares all
11 or 3 recorded owners to the restricted design including UV hashes.
Stop on mismatches. Then phase18_fresh.py takes one of bg_block, bg_coop,
bj_block and bj_coop per process. Preserve the memory reserve. The
second schedule checks the first. Inspect outputs even on assertion
failure because they are written before comparison. Changed owners need
separate geometric review. Neither these runs nor full edited Update
and visual qualification have yet been completed for this integration.

### Phase 18 integrated numerical results

The 14 restricted replay owners reproduced all design position, face and
UV hashes. Fresh Bergamo produced 153 mesh parts in each schedule,
identical to phase 17 and to each other. In Beijing blocking mode all
1,464 parts were produced, with unchanged accepted early policies and
seven changed pavement interiors (91, 279, 511, 691, 1051, 1067, 1219).
All completed runs rebuilt zero tasks on an unchanged Update.

| Network / schedule | Phase 17 surface / combined (s) | Phase 18 surface / combined (s) |
|---|---:|---:|
| Bergamo blocking | 41.61 / 52.12 | 45.08 / 55.70 |
| Bergamo cooperative | 48.47 / 59.95 | 44.23 / 55.83 |
| Beijing blocking | 245.00 / 316.58 | 315.63 / 432.05 |
| Beijing cooperative | 196.68 / 250.37 | 187.93 / 246.55 |

Phase 18 full blocking elapsed times were 73.87 s and 814.06 s.
Planning alone rose from 71.57 to 116.41 s in Beijing blocking.
Several costly owners never used the experimental fit (185, 553, 122,
629). The eight owners that used it had mixed changes, including 1051
at 9.97 to 2.69 s. Thus the overall speed regression needs controlled
timing and investigation. The tenfold combined target is still unproven.

The phase18_final_geometry.py replay reproduced the full blocking hashes
for all seven changed pavement interiors in both variants. Each had
exact identical rim coordinates, identical minimum and maximum elevations,
and zero unmatched samples in bidirectional vertex/face-centroid height
queries. Maximum sampled height differences in mm were respectively
4.602, 5.244, 0.728, 3.082, 2.447, 2.258 and 3.645. Quad counts fell
from 2544 to 2530 at 91 and from 2842 to 2732 at 1051. The other five
counts held. Worst edge ratios were all below 8; the 95th percentile
ratio rose slightly at 91, 1067 and 1219. These comparisons do not
establish visual equivalence or comprehensive drainage and terrain
qualification. The first Beijing cooperative process was interrupted
without a report. A fresh serial retry completed in 615.38 s with
58.62 s of planning. It matched blocking mode exactly in input hash,
all part hashes, accepted early policies and scaled fitting trial
records. The cooperative result improves combined time by 1.53%
relative to phase 17 cooperative. The historical matched Beijing
blocking baseline is approximately 2565 s surface and 2911.26 s
combined, making the new blocking ratios approximately 8.13x and
6.74x. The target needs a repeatable, matched improvement in blocking
mode. There is still no matched historical cooperative baseline.

The four complete benchmark reports are phase18_fresh_{bg,bj}_{block,coop}.json.
Next investigate the large cross-run disparity through interleaved
controlled measurements of compound planning and surface tasks with
and without the exact-preserving kernel changes. Determine whether
the cost changes reflect numerical work, scheduling, or cache effects.
Keep the experimental fitter opt-in until the performance and quality
criteria are met. Full visual and edited Update qualification remain
open.

### Phase 19. Investigating the Beijing timing gap

The isolated checkout and its buildings_gn reference still shared
`bf4a25613369dad34900379796ed5ff26a0462eb`. The working tree includes
the phase 18 implementation. These tests run outside Blender.

Both phase 18 reports have the same 508 surface IDs in the same order.
Of the 127.70 s extra surface time in blocking mode, 125.19 s (98.0%)
came from positions 0 through 159 inclusive, ending at site 1085. This
is a retrospective grouping of the observed slowdown. The first 160
took 247.80 vs 122.61 s and the remaining 348 took 67.83 vs 65.32 s.
For tasks taking over 10 ms in both schedules, the median blocking to
cooperative ratio was 1.925 early and 1.032 later. 105 of 118 early
tasks exceeded a ratio of 1.5. Only 20 of 330 later tasks did. The
positions affected differed in phases 14, 16 and 17. The eight owners
using the experimental fitter accounted for only 17.33 s of the gap.
The other 500 tasks accounted for 110.38 s. The same geometry and
attempt records were produced on both schedules.

#### Controlled execution

The local phase19_timing.py harness uses the actual task builders,
fresh per-call pattern libraries, the same saved upstream products and
one OpenBLAS thread. It checks the full input digest, uses the 1 GiB
memory reserve and validates owner XYZ, quad and UV hashes against the
matching phase 17 or 18 full build. The planning control reloads the
upstream products for each call and removes the old plan. It compares
group membership, loop coordinates and ordered span descriptions.
Both schedules run to completion without UI delays. Wall includes
the cost of forwarding checkpoints. Short Python and NumPy controls
and output checks run outside each timer. The performance request is
the addon's own temporary ImportPerformance context, scoped to this
numerical process. This host reported eight logical processors with
the same efficiency class. The earlier hybrid-CPU experiment on a
different system cannot identify the cause here.

On Beijing component 1 the planner took 53.008 s blocking and 53.580 s
cooperative, with 52.719 and 53.344 s of thread CPU respectively.
The cooperative wrapper excluded 0.019 s of suspension. The plan
comparisons passed. Neither schedule used a mesh pattern in the planner.

The phase19_pair.py control reverses variant order on alternating
owners. It traces layout calls, accepted fit steps, failed calls,
nesting and rim hashes. The phase 17 control reinstates scalar
visibility, the earlier clipping arithmetic, the previous descent
layout and unbatched refinement in the diagnostic process. All
variants keep compact selection. All eight phase 17 control and
phase 18 exact-kernel trace signatures paired exactly. The scaled
blocking and cooperative traces also paired exactly, as did their
per-owner pattern cache statistics.

| Beijing owner | Earlier kernels blocking (s) | Current kernels blocking (s) | Scaled blocking (s) | Scaled cooperative (s) |
|---|---:|---:|---:|---:|
| 9 | 1.70 | 1.38 | 1.46 | 1.41 |
| 1051 | 6.66 | 5.24 | 1.77 | 1.80 |
| 553 | 6.20 | 7.21 | 6.46 | 6.47 |
| 91 | 3.94 | 3.05 | 2.15 | 2.57 |
| 405 | 1.89 | 1.52 | 1.64 | 2.94 |
| 691 | 11.94 | 11.96 | 7.06 | 7.75 |
| 122 | 11.44 | 14.50 | 10.24 | 10.34 |
| 185 | 18.51 | 18.39 | 21.64 | 18.40 |
| **Total from unrounded data** | **62.29** | **63.25** | **52.42** | **51.68** |

The three owners using the changed fit in this sample (1051, 91, 691)
went from 20.25 s with current kernels to 10.99 s with scaled fitting.
The other five varied from 43.00 to 41.43 s even though the same
algorithm executed. The aggregate difference of 0.97 s between the
first two columns is too small to establish a gain or loss for the
exact kernels. Avoid extrapolating from these selected inputs.

The scaled pair used 52.20 and 51.52 s of thread CPU. The measured
cooperative suspension was 0.017 s in total. The same eight sites in
the phase 18 full builds took 114.36 and 52.46 s. The synchronous
task drains the same numerical generator that progressive mode forwards.
Neither extra iterations nor a large time subtraction from progressive
execution explain this replay. The full runs lacked processor calibration
during the slowdown. Assigning a specific cause to those historical
seconds is impossible from these records alone. Even with the temporary
performance request active, the fixed Python control after each task
ranged from 9.65 to 18.11 ms and the NumPy control from 4.43 to 9.95 ms.
The OS-reported CPU limit stayed at 794 MHz. The small pilot on 279,
9, 405 and 1051 took 5.43/5.03 s with default scheduling and 4.99/5.09 s
with the performance request (blocking/cooperative). This does not
demonstrate a scheduling cure.

Reproduction from the checkout tests directory uses the existing
isolated numerical environment, PYTHONHASHSEED=0, -B -s -u, and
OPENBLAS_NUM_THREADS=1. Use the scripts in artifacts/streets/junction_layout
with a new result tag in place of each tag below. The per-call JSONL
reports store raw timings, CPU readings, cache statistics and calibration
samples. Work signatures are printed to the console.

* phase19_timing.py bj pilot BS,CS,CSH,BSH 279 9 405 1051
* phase19_timing.py bj plan BSH,CSH 0
* phase19_pair.py bj cross BTO,BT,BST,CST 9 1051 553 91 405 691 122 185

B and C select blocking and cooperative entry points. S enables the
restricted scaled fit, H requests the temporary import preference.
The pair harness always requests it. O restores the earlier kernels
and T records layout traces. The planning argument 0 selects a planner
replay. No fixture identifiers enter the production selector.

#### Decision for fresh qualification

Keep a single numerical path and leave the scaled fit experimental.
The next comparison requires an execution-rate record *during* a fresh
run. Preserve the existing measurement API and ordinary CLI defaults.
In the test harness add optional calibration and the same scoped
performance preference used in Import. Reuse the fixed kernels and
processor readings in tests/street_execution_diagnostics.py. Collect
the results in memory and write once after calculation. Never write a
growing report at each checkpoint. Record Python and NumPy versions,
thread limits, actual policy status and restoration, wall and thread
CPU, cache counters, task order, rejected attempts and peak memory.

Use the progress labels from prepare_steps with cooperative_tasks set
explicitly. Run each calibration while the numerical generator is
suspended outside a task. Sample immediately before and after the
compound plan, before the first surface, at intervals of 16 surface
tasks and after the last surface. Record elapsed time and the associated
task at each sample. Keep the calibration budget bounded. Check the
reported active times with an independent wall clock and record the
cost of all probes separately. Never normalize, drop or rescale a slow
task when deciding whether either target was met. Run a small synthetic
smoke test against the uninstrumented harness, including a failure
path which verifies policy restoration and generator cleanup.

Alternate the order of the next fresh component measurements (cooperative
first for Beijing) in separate serial processes. Use identical input,
settings, compact selection, scaled fitting, one numerical thread and
the system reserve. Compare all part hashes, attempts, changed owner
records and unchanged Update to phase 18 and across schedules. Use
untimed controls to interpret rate changes, then repeat uninstrumented
blocking runs for qualification. Keep the original target of 256.477 s
on surfaces and 291.126 s combined for the archived Beijing component.
The replay evidence cannot replace fresh timings. The original Bergamo
run failed on 995. It needs a successful comparable baseline before a
speed ratio can be claimed. Other components, edited Update, visual
quality, UV and drainage qualification and default adoption remain open.

### Phase 20. Instrumentation and verification

The checkout and reference both pointed to bf4a25613369dad34900379796ed5ff26a0462eb.
The numerical layout profiler now accepts optional `--calibrate` and
`--performance-request` switches (Python keywords `calibrate` and
`performance_request`). Both default to false. The latter uses the
same temporary request as Import, respecting explicit power saving.
The execution report records the status inside and after the scope,
thread settings, software versions, task order, cache and Windows peak
working set. Calibration measures wall and thread CPU times and samples
the existing Python and NumPy kernels between tasks. The sampler uses
the progress labels to set a pending event, waits for the generator to
yield, then runs the probe during that suspension. The independent wall
time includes probes. Fresh active time and task timers exclude them.
Other suspension includes the overhead of driving the iterator.

The two plan probes, up to 64 surface starts and one end probe bound
the total at 67. A simulated label stream for 1, 16, 17, 68, 508 and
10,000 sites produced 4, 4, 5, 8, 35 and 67 probes. Both schedules
matched the uninstrumented short pair and divided cross in input,
attempts, trials and all measured part hashes. The CLI short pair took
1.01715 s wall, 0.86604 s active, 0.15081 s probes and 0.00029 s other
suspension. These times demonstrate accounting only. The 19 tests in
test_street_layout_measurement, test_import_performance and
test_python_street_scaled_rim passed. In a separate injected probe
failure Windows returned from policy masks (1,0) to the original (0,0).

Run the local phase20_fresh.py from the isolated checkout tests directory
using the phase 19 environment and one process at a time. Each case takes
a second argument selecting the output tag. Run bj_coop probe, bj_block
probe, bg_block probe and bg_coop probe. Then run bj_block and bg_block
with repeat1 and repeat2, each without calibration. All runs request
the normal Import preference and retain the memory guard. The runner
reconstructs the Network from trusted local inputs, discards upstream
products and verifies part, policy, trial and unchanged Update parity
against phase 18. It compares task order and cache statistics between
new reports. Check any report written before a failed assertion before
proceeding. Compare the early and late probe costs with the raw task
times. The current instrumentation checks are preparatory. The new
component benchmarks and tenfold qualification remain pending.

The four calibrated runs completed with exact phase 18 and cross-schedule
part, policy, trial, task-order and cache parity. The temporary preference
was active and restored in every run.

| Component / schedule | Surface (s) | Planning (s) | Combined (s) | Fresh preparation (s) | Probes (s) |
|---|---:|---:|---:|---:|---:|
| Beijing cooperative | 203.527 | 64.922 | 268.454 | 674.329 | 1.264 |
| Beijing blocking | 188.982 | 58.447 | 247.432 | 585.471 | 1.182 |
| Bergamo blocking | 34.622 | 9.019 | 43.642 | 57.957 | 0.254 |
| Bergamo cooperative | 34.563 | 9.137 | 43.701 | 57.990 | 0.256 |

The Beijing blocking sample meets both historical absolute timing targets.
The uninstrumented repeats also completed and reproduced all part, policy,
trial, task-order and cache records. An unchanged Update rebuilt zero
tasks throughout. The scoped Windows preference was active and restored
in every test.

| Component / repeat | Surface (s) | Combined (s) | Fresh preparation (s) | Peak working set (MiB) |
|---|---:|---:|---:|---:|
| Beijing blocking 1 | 172.575 | 226.654 | 561.442 | 1314.6 |
| Beijing blocking 2 | 171.970 | 225.401 | 560.769 | 1318.9 |
| Bergamo blocking 1 | 34.735 | 43.762 | 57.943 | 198.3 |
| Bergamo blocking 2 | 34.925 | 44.419 | 58.692 | 196.2 |

Relative to the single archived Beijing blocking component baseline
(2564.77 s surface and 2911.26 s combined), the calibrated blocking
run reaches 13.57x and 11.77x. The two uninstrumented runs reach
14.86x / 12.84x and 14.91x / 12.92x respectively. The two new blocking
repeats agree in combined time within 1.253 s. The historical baseline
was obtained on an earlier implementation without these controls.

Median scalar calibration durations in milliseconds for Beijing were
19.94 blocking and 21.25 progressive, and median NumPy durations were
11.51 and 12.13. Scalar maxima were 34.08 and 29.45 ms, with isolated
slow samples rather than the sustained early factor-of-two disparity
in phase 18. Bergamo had median scalar durations near 19.8 ms and
maxima below 21 ms on both schedules. The reported CPU power policy
was (1,0) during the probes, while the initial frequency limit reading
remained 794 MHz. The cause of the earlier slowdown remains uncertain.
The calibrated runs incurred 0.020/0.175 s other suspension for Beijing
and 0.002/0.018 s for Bergamo (blocking/progressive).

The eight reports are phase20_{probe,repeat1,repeat2}_{bj,bg}_{block,coop}.json
with repeats only for blocking. No performance normalization is applied.
This evidence establishes repeatable attainment of the historical absolute
timing targets on the Beijing component in the experimental selector under
the current benchmark environment. The original Bergamo run failed, so it
still lacks a successful matched speed-ratio baseline. A matched reference
under current execution conditions, wider component coverage, default
integration, visual quality, terrain/drainage and actual edited Update
qualification remain open. Next reassess the experimental selection and
the qualification strategy before changing the production defaults.

### Phase 21. Choosing the first production layout policy

The development branch and its reference both pointed to
`bf4a25613369dad34900379796ed5ff26a0462eb`. The current numerical changes
are in the working tree. This is the decision record for integration.
The selector in the importer still uses sparse layouts at this checkpoint.

#### Verify the real inputs first

An isolated factory Blender 5.2.5 LTS process with NumPy 2.3.4 read each
original OSM extract through Blosm's normal street preparation, including
the Blender controller round trip. The diagnostic intercepted
`PythonMeshBackend.prepare_steps` at entry. It deliberately raised the same
sentinel on each component, verified every resulting report against that
sentinel and compared all Section sets and the ground inventory with the
previous native import. No intersection mesh was generated in these two
runs. They establish the test population only. The first Bergamo run failed while reading the report. Resolving the
stored name to its Blender Text data block fixed the diagnostic. Both
captures then passed.

| Input | Ground components | Sections | Surface tasks from junctions with over two ends | Deferred Sections |
|---|---:|---:|---:|---:|
| `facade_visibility/beijing_center.osm` | 10 | 1,091 | 512 | 11 |
| `aviation/airport_bergamo.osm` | 35 | 2,185 | 1,116 | 90 |

The input file SHA-256 digests match the earlier city reports. Comparing
every field after substituting only the per-import UUID gave exact equality
on all ten saved Beijing solver Networks and on the two available Bergamo
Networks with 133 and 688 Sections. The newly captured inputs include
Bergamo's 1,255-Section component. For each city sort the JSON keys of the
mapping from component key to `input_without_uuid`, serialize with Python
`json.dumps` using the default separators and hash those UTF-8 bytes.
The resulting inventory digests are

* Beijing `baca4fa8b8d9a53005cf015843672e58a85c70033492dbcdd84823b1bb4b6c6c`
* Bergamo `b055540133ca1235f566965bab869d2280f8791937007999baf2a91ac9cc7df7`

#### Separate compact layouts from scaled fitting

Use the existing compact candidate order for products with original source
heights and a physical layout. Keep the existing ordinary retry around the
**whole product**. The first production candidate should leave scaled
fitting, the flat T core and the virtual roller off. The compact route
reduces the number of faces where it changes topology and the measured
quality supports trying it under normal import. The additional scaled
fit changes only seven Beijing pavement interiors in this comparison.
It saves 124 more quads across the 1,075-Section component. The earlier
local speed gain comes with an adverse twist result on one site below.

A separate replay compared every changed pavement in the two measured
components. It re-created and checked the recorded hashes of the physical
vertices, quad arrays and mapped UVs before computing the following
metrics. Count undirected edges to obtain the boundary, require exact
agreement with the seam edges and use those vertices as the only outlets.
For each incoming profile edge take the midpoint derivative across its
quad and subtract its component along that edge. Divide its remaining
height change by the length of the perpendicular XY step. This measures
the entrance longitudinal grade independently of the reported solver
statistics. Recheck the bilinear gradients, quad proportions, diagonal
twist, crown interval and graph spill in physical coordinates and after
float32 storage at 1× and 10×. Remove the exaggeration before measuring
heights. These storage checks use the same physical mesh in both cases.

| Changed compact pavements | Beijing 1 | Bergamo 214 |
|---|---:|---:|
| Pavements / entrance edges | 22 / 1,616 | 3 / 208 |
| Quads before → after | 118,706 → 77,967 | 10,580 → 7,971 |
| Reduction on changed pavements | 34.32% | 24.66% |
| Maximum edge ratio / minimum corner sine | 7.9589 / 0.0692 | 7.8071 / 0.0936 |
| Highest entrance longitudinal grade | 1.3374% | 0.5075% |
| Largest fraction of the surface's slope limit | 96.69% | 71.45% |
| Maximum required spill fill | 0.164 µm | 0 µm |

All 25 stayed inside the crown interval, 3% entrance grade limit, physical
slope limit, 8 edge ratio, 0.03 corner sine and 1 µm spill allowance. No
rim face exceeded both 0.06 normalized twist and 10 mm diagonal gap.
The percentages refer only to changed junction pavements. They do not
measure city-wide density. The grass, separator and render comparisons
are separate work.

#### A missed exterior case in Bergamo

The earlier native progressive import published 34 of 35 components and
stopped at junction 1673 in component 7 (688 Sections). Its saved solver
input matches the new capture. Replaying the saved plan with the current
compact selector still offered no early route. The unsuccessful ordinary
attempt ended in exhausted grading after about 346 s including loading
and diagnostics. Short geometry probes also ran during part of this test.
The 85.27 m² junction has one exterior, no consumed
Sections and a full width proof. A nearly straight pair of outer curbs
creates two 0.520 mm generated leads on a 2 m circle. More short samples
adjoin them. The 694 to 1 step occurs **two bank edges away** from the
contact. The existing steep-contact test looks immediately next to the
contact on claimed compounds. The existing level-bank construction
requires an equal-height median plateau. Neither test describes this case.

An explicit diagnostic first certified the original widths, then sent the
same group through `contact_disk_steps` and complete product assembly.
It took about 0.96 s after the original proof. The result had 901 quads,
48 incoming profile edges, an unchanged 0–80 mm height interval and
zero fill. The highest stored slope was 15.96% against its own 17.60%
limit. The highest entrance grade was below 1%, the largest edge ratio
below 7.37 and the minimum corner sine above 0.217. One face exceeded
0.06 twist with a gap above 1 mm. The largest diagonal gap was 6.30 mm.
The additional projection onto the prepared polyline was at most
0.99911 µm. Together with 0.25 mm prior sampling error this stays below
the 5 mm curve budget. The layout retains original analytical curves,
ordered source spans and the exact entrance profiles. This is a feasibility
result from a saved plan. A rejected baseline earns no speedup ratio.

Use a separate eligibility check for this case in
[source exterior sampling](../way/street_network/python_backend/source_exterior_sampling.py).
Keep the existing compound and plateau rules. In the compact disk
alternative after other eligible policies, consider only a single
width-certified ordinary exterior with no claims, no holes, no previous
normalization and no special source or scope handling. Require a complete
pair of exposed negative auxiliary contacts on one original zero-height
corner. Check both curb sides, source identity, original circular interval,
root and contact knots and order including wraparound. Count the adjoining
run of short curb edges on the corresponding original bank, using the
explicit approach, side and curve ledger. Stop at a mouth, an unrelated
curve, an authored control or a route seam. Limit each walk to 32 short
edges. If it reaches the limit without finding a jump, decline the trial.
Use the existing 5 mm contact scale and require an adjacent length jump
above 64 to 1 at the run's edge. A short edge elsewhere on the exterior
is insufficient.

Return the same `contact_disk_steps` function so its unmodified width proof
continues to run outside speculative error handling. Include the actual
contact records in the result. The forced diagnostic recorded an empty
witness list because it bypassed the claimed-compound selector. That
is insufficient for production. Validate monotone source progression on
consolidated chords, error bounds and exact profile transfer. Preserve
the normalized and final width proofs, the mapped height and gradient rules
and the ordinary retry on a rejected trial. Test an unrelated jump,
missing contact, reversed or partial span, cyclic rotation, plateau and
authored-control counterexamples in addition to the complete case.

#### Drainage on ordinary junctions containing an island

The ordinary Beijing 279 mesh exactly matches the older numerical archive.
It contains a 2.3473 mm trapped depression across nine interior vertices.
The scaled trial still has 1.9109 mm of spill depth and increases the
maximum diagonal gap from 18.94 to 21.16 mm. The number of rim cells
above both twist and gap limits rises from two to three. Leave the scaled
trial disabled. The other six pairs cleared the drainage test.

The ordinary group has no derived physical layout. Neither a slope violation
nor a special source reconciliation triggered a drainage pass. A diagnostic
used the existing [boundary flood](../way/street_network/python_backend/drainage.py)
to assign only the nine trapped vertices their minimum spill elevations.
The boundary, XY positions and topology stayed exact. The stored peak slope
remained 13.6411% under the 14.08% limit. The entrance grade stayed at
0.1763%, the maximum diagonal gap stayed unchanged and the measured fill
fell to zero. The other three groups with holes and no derived physical
layout from the three available plans (Beijing 61 and Bergamo 799, 1129)
already drained and needed no height change.

In `CompoundSurfaceBuilder._grade_chart_steps`, check graph drainage for
these ordinary source-height groups even when the first slope check passes. Use the existing fixed boundary mask. Keep
the original buffers and query for a passing result. For a required fill,
use a new mesh with the same XY and faces, and update the physical
`QuadHeightField` before downstream sampling. Recheck fixed coordinates,
envelope, slope, joins, drainage and float32 publication. If the minimum
fill conflicts with another constraint, use the existing coupled correction
with spill floors and entrance checks. Do not treat interior fixed guides
as outlets. Keep this adjustment separate from the protected source-body
path and qualify the affected downstream separators.

#### Integration and qualification order

1. Enable compact selection explicitly in the source-height product builder.
   Keep the low-level sparse call available for controlled comparisons.
   Advance the `JunctionOwnership.tasks` surface version from
   `6-existing-separator-cuts` to version 7 so old scene manifests cannot
   reuse the previous topology. Both import schedules and Update must use the
   same dispatch. Preserve the standalone builder and its distinct contract.
   Make the default profiler exercise the real product without monkey
   patching. Distinguish an explicit sparse control, all early selection
   disabled and the optional scaled trial. Keep old CLI usage reproducible.
2. Integrate and test the exterior and drainage cases above. Compare
   accepted attempts, both precision checks, hashes and edited Update
   against fresh builds. For 1673 use a new plan as well as the replay.
   Include ordinary small junctions, the short pair, divided cross, terrains,
   cancellation, fallback, visible shading and stored geometry.
3. Run fresh components serially with one numerical thread and the 1 GiB
   reserve. Include all 10 and 35 inputs, starting with the two larger
   unmeasured Bergamo components. Report every failing component separately.
   Preserve test artifacts per component so an interruption does not discard
   other results. Compare the same numerical inputs under both schedules
   and then check actual Blender import and publication.
4. Keep both tenfold targets. The successful archived `bounded_133_block`
   already contains some optimizations. Compared with it the phase 20
   Bergamo repeats reached 6.52–6.55× on surfaces and 6.88–6.98× combined.
   This is a secondary historical comparison. The disabled early selector
   failed at 995 and cannot serve as a successful baseline. A matched
   pre-change execution, default-route timings and complete coverage are
   still needed. Include rejected work. Do not extrapolate component
   savings to an entire city.

The local research scripts and reports are under
`artifacts/streets/junction_layout`. The isolated Blender harness ran
`phase21_capture.py` with `bg phase21_inputs` and `bj phase21_inputs`.
The input collections are `phase21_inputs/bg_inputs.json` and
`phase21_inputs/bj_inputs.json`. In separate
numerical processes the design probes used `phase21_decision.py` with
`bg7 audit 1673`, `bg audit` and `bj audit`, `phase21_contacts.py`
with `bg7 trial 1673`, and `phase21_spill.py` with `bj spill 279 61`
and `bg7 spill 799 1129`. They use trusted local plans and the phase 20
environment. The probes are diagnostic and exclude prerequisite work.

### Phase 22. Compact selection in the source-height product builder

The development checkout and buildings_gn still share bf4a2561. Changes
are in the development working tree. Source-height products with a physical
layout now request compact selection. The surface version is
`7-compact-source-layouts`. The entire product can retry, including
downstream validation. The standalone builder keeps its existing policy.
Scaled fitting, the experimental T core and virtual roller remain off.

The [profiler](../tests/profile_street_quad_layout.py) defaults to real
production dispatch. `--compact` selects that same route. Use `--sparse`
to compare the previous selector and `--reference` to suppress both
early policy and candidate selection. Both controls use current grading.
Historical instructions that assumed sparse selection by default now need
`--sparse`. The controls cannot reconstruct earlier revisions of all
other algorithms.

The additional contact selector requires two complete short bank runs
around an original outer fillet. It checks ordered knots, side, ownership,
a maximum of 32 short edges per side, route and control boundaries, and a
local jump over 64 to 1 on each side. The product checks the original width
before attempting normalization. The normalized route checks increasing
projection along merged chords, the original curve budget, and width
again before and after chart construction. A replay of Bergamo 1673
verified both witnesses, all three width proofs and 901 quads with a
combined sampling bound of 0.251 mm. The selector declined 2581 and 2855.

Ordinary source-height junctions with holes and no derived physical layout
now undergo a boundary flood even below the slope limit. A required fill
updates the physical height query and falls back to coupled correction if
the minimum fill fails slope or entrance checks. Physical and stored
drainage are checked again before the island surfaces are built.
Beijing 279 raised nine vertices by at most 2.3473 mm. Faces and planar
UVs matched the previous mesh. The largest diagonal gap remained 18.94 mm.
This corrects drainage while leaving the existing twist for visual review.

The 29 Beijing owners from the phase 21 comparison and three Bergamo
owners in component 214 replayed successfully. Compact-only reference
hashes for coordinates, faces and planar UVs matched apart from the
intended Z change at 279. Additional replays covered Beijing 61 and Bergamo
799, 1129 and 1673. Saved plans exclude planning and cannot prove city
timings. The focused run passed 79 tests. A five-arm test had assumed a
second correction was always required. The actual first correction reached
an edge ratio of 7.82. The fixture retains the full geometry checks and a
separate test now exercises the forced fallback.

#### Fresh validation handoff

The local diagnostic `artifacts/streets/junction_layout/phase22_fresh.py`
reads phase 21 controller captures, checks their hashes and runs one
fresh component per process from the isolated checkout's tests directory.
Pass city (`bj` or `bg`), component key, schedule (`block` or `coop`),
selector (`production`, `sparse` or `reference`) and a unique alphanumeric
run tag. Use one numerical thread and PYTHONHASHSEED=0. Reuse the tag
across the two schedules to compare all part hashes and attempts. Keep
the 1 GiB reserve and run serially. The smoke run on Beijing 1277
matched both schedules on seven parts, including UVs, without rebuilding
anything on unchanged Update.

Next measure fresh Bergamo 7 and 18, then 214, Beijing 1 and the other
captured inputs. Keep failures and timings separate from successful ratios.
Full matched tenfold measurements, visual and terrain checks, edited Update
and Blender publication remain open.

### Phase 23. Separate the source proof from the visible island rim

The phase 22 fresh blocking run of Bergamo component 7 (688 Sections)
stopped at junction 483 with `Direct quad chart exceeds its layer budget`
after 3,245.77 s of total elapsed work. This includes other tasks. It is
a failed run and supplies no speedup ratio. This junction is a roundabout
where five sites and five consumed Sections surround one connected island.
The contact requirements for an entire finite road can produce much denser
samples than the road needs on the visible part of a bank. The common
Path grid in [compound cycles](../way/street_network/python_backend/compound_cycles.py)
also supports future mouth positions and proves ownership. Keep that grid.

The two original loops had 3,702 and 1,526 edges. Of those, 4,576 were
shorter than one sixteenth of the 0.7 m target spacing. One 34.35 m
portion of the exterior on Section 316 alone contained 1,992 chords.
Analytical sampling retains each knot of a prepared polyline. Transferring
all of them to the surface blocks overwhelms the ordinary island layout.
The 4,096-edge admission limit on the compact layouts is useful.
Apply it to a new, checked set of rendering samples. Leave every existing
admission rule in place.

#### Experimental result

A fresh capture through ownership planning and the earlier saved input
gave identical members, claims, ordered XY and span labels on both loops.
The same numerical prototype run against each produced identical hashes
for the physical pavement and grass vertices, both quad arrays and the
pavement UVs. The probe bypassed normal policy selection. It exercised
the existing product assembly, including height reconciliation. The
results below concern just this junction.

| Measure | Result |
|---|---:|
| Exterior / island before partitioning | 942 / 282 edges |
| Maximum new displacement at matching curb parameters | 0.398 mm |
| Upper bound including the prior 0.25 mm curve approximation | 0.648 mm |
| Increase in exterior area / island area | 0.00026 / 0.00121 m² |
| Pavement before and after the two local refinements | 4,818 → 5,538 → 5,798 quads |
| Grass disk | 737 quads |
| Original entrance edges | 80 |
| Crown range | 0–80 mm |
| Worst entrance grade / steepest face | 1.084% / 16.963% |
| Allowed entrance grade / face slope | 3% / 17.60% |
| Pavement edge ratio at the 95th percentile / maximum | 3.539 / 7.984 |
| Grass maximum edge ratio | 7.078 |
| Minimum pavement / grass corner sine | 0.0559 / 0.1736 |
| Maximum drainage fill | 0 |

Take the worst case over the physical mesh and the float32 buffers at
1× and 10×, measuring heights after removing exaggeration. The first
graded pavement had a peak diagonal height gap of 21.62 mm. Twelve rim
quads exceeded both 0.06 normalized twist and 10 mm gap. With local
refinement the largest gap anywhere was 9.47 mm. No face exceeded both
thresholds. There were still 100 faces exceeding 0.06 with a gap over
**1 mm**. Visual inspection remains necessary. The numerical experiment
took about 13 s after the plan was in memory, including the independent
checks. It ran alongside other diagnostics. This excludes
planning and is unsuitable for a performance comparison.

#### Scope for the first implementation

1. Offer a single additional candidate in
   [direct quad layouts](../way/street_network/python_backend/direct_quad_layout.py)
   when compact selection and source heights are on and there is no
   earlier policy. Require a multi-site, unpaired, width-certified
   original cycle with claims, one exterior and exactly one hole. Exclude
   one-sided preparation, extended pools, special circle or finite-scope
   policies, coupled owners and previously resampled boundaries. Limit
   the initial trial to more than 4,096 and at most 16,384 total edges
   with a majority of short chords (length below spacing / 16) on
   declared native banks. Use geometry and provenance only. In this
   component the condition singles out the observed failure without
   relying on its ID. A broad forced trial on eleven other islands gave
   only four successes. Those trials bypassed the ordinary selector.
2. Follow the [product dispatcher](../way/street_network/python_backend/ownership.py)
   pattern for contact disks. Verify the original full widths outside
   the speculative catch. Keep the physical layout private to the trial
   and never mutate the original ownership plan. Run the existing
   analytical sampler with its 16,384 limit. On each closed loop, group
   consecutive intervals by owner, kind and curve index, including
   wraparound. Copy mouths, supplied joins, corner curves and all contact
   endpoints exactly. Only reduce monotonic banks of `cycle_strip` and
   `cycle_port` polylines with validated `CurbCoordinates` and a declared
   chord bound within the original sampling allowance. Require one side,
   consistent direction and continuous source parameters. Stop at a cap,
   a change of source, a Route seam or an exact polyline control.
   Preserve smooth Path pieces and their parameter breaks in the original
   ledger. Fail closed if continuity cannot be established.
3. Reuse [BudgetedSourceCurb](../way/street_network/python_backend/provenance_rim_sampling.py)
   to choose retained vertices on each eligible run. Keep sharp turns.
   Require every original step to project positively onto its replacement
   chord. Cap the additional displacement at the smaller of 0.4 mm and
   the remaining authored curve tolerance. For every original vertex with
   parameter `t` in the interval `[a,b]`, compare its XY to
   `P(a) + (t-a)/(b-a) * (P(b)-P(a))`. The difference is affine on
   each original chord, so its norm reaches its maximum at an endpoint.
   Include any contact roundoff. Check the combined bound against the
   authored tolerance. Use original `RimSpan` ownership and parameter
   ranges, with at most `min(spacing, 0.5 m)` per new chord. Preserve the
   source polyline and its coordinate records alongside the simplified
   boundary. Verify both loops, relative containment, coverage, original
   mouth coordinates and widths again. Reject a result over 4,096 edges.

4. Factor the part of [region island construction](../way/street_network/python_backend/compact_region_islands.py)
   after its analytical sampler into a helper accepting an already
   sampled group. Reuse bounded source cuts, parity, direct corridor and
   grass patterns, fixed boundary checks and local distribution. Avoid
   running the sampler again because it restores all the original knots.
   The shared surface path must recheck the final widths and grade the
   actual boundary. Record eligibility, original and revised counts,
   displacement, widths, total quads and correction costs.
5. Restrict additional refinement to this candidate. After the first
   physical field evaluation, if any quad exceeds both 0.06 normalized
   twist and 10 mm diagonal gap, mark all movable vertices on faces
   exceeding 0.05 and 6 mm. Pin **both** rims. Reuse the conforming
   binary split in [fan curvature](../way/street_network/python_backend/fan_curvature.py).
   The binary labels change on zero, two or four edges of each quad,
   allowing a direct quad split with shared midpoints. Redistribute new
   vertices and their one-ring neighbors in the bounded incident patch.
   Fit only when necessary. Use the same repair budget through the trial.
   Resample changed and new field positions, keeping every boundary
   reference. Allow at most two passes and cap pavement at the minimum of
   8,192 faces, four thirds of the initial count and the remaining budget
   after grass. Recheck shape, domain, XY and each fixed seam. Carry
   updated mesh, quality and cell totals into normal grading. Reuse a
   field cache only with matching positions. After grading check the
   physical and stored limits, including severe twist on **either** rim.
   A rejected trial at any stage must release its intermediates and
   leave the whole original product retry available.

#### Sensitivity and numerical checks

Changing the additional displacement allowance by ±0.01 mm, or the
maximum chord by ±0.01 m, exposed two different failure modes. These
are deliberate stress tests. Keep the 0.4 mm and 0.5 m production caps.

* One or two physical quads passed but the float32 edge ratio could
  reach 8.21. Apply the existing local `correct_publication_rounding`
  to a physically acceptable fit that fails only in storage. Check both
  sets of coordinates, every pin and the same shape limits. If that
  correction fails, the existing wider patch can still be tried.
* An inserted parameter could land about 1e-13 m beyond a native source
  knot. The coordinate resolver omits intersections of length at most
  1e-12 m, then correctly refuses to extrapolate the preceding piece.
  For a **new interior subdivision only**, use the original knot when its
  metric distance is at most 1e-12 m. Compute XY with the same fraction
  on the replacement chord. Preserve the two original ends, require
  strictly increasing parameters and keep the resolver checks intact.

With both corrections all five probes completed. They produced 5,750–5,830
pavement quads and 721–742 grass quads, with no measured trapped water or
severe rim twist. An interior gap reached 13.65 mm on the 0.49 m trial.
These trials change sampling on one fixed input. Actual centerline edits,
generalization to other layouts, visual review and both import schedules
still need testing.

#### Planning and handoff

The separate fresh plan diagnostic measured 30.52 s before entering the
plan and 555.08 s inside it. Of 3,540 planning stack samples, 3,064
included source-cycle preparation, 1,979 included source-pool clearance,
1,430 included singleton construction and 1,131 included cyclic root
audits. These categories overlap. Inspect repeated envelope candidates
and unchanged operands across closure retries before attempting any
cross-owner reuse. All timings here include diagnostic overhead and
possible contention. No measured improvement on the combined target
follows from the surface result alone.

The local scripts are in `artifacts/streets/junction_layout`. From the
isolated checkout's tests directory use the phase 22 numerical environment.
The fresh plan capture was `phase23_plan.py bg 7 block production trace1`.
It stops deliberately after planning. Its local trusted plan file is
`phase23_trace1_bg_7_production_block.plan.pkl.gz`. The prototype
`phase23_fresh.py .0004_native_.5_6` and the earlier
`phase23_graded.py .0004_native_.5_6` used that plan and the archived
one respectively. The sensitivity probes are in `phase23_near.log`,
`phase23_debug.log` and `phase23_stable.log`. The files are research aids,
with fixed capture names and test-only overrides. Keep them out of the
add-on. The original owner trace uses `phase23_original.py` and writes
`phase23_trace483.json` on exit, including on an ordinary rejection.
Use only non-overlapping rows when attributing that trace's time.

Next implement the guarded candidate with focused positive and negative
fixtures, including explicit control points, rejected joins, both rims,
storage rounding, cancellation, fallback and Update invalidation. Bump
the surface signature. Verify the fresh plan replay first. Then return
to the phase 22 fresh component sequence and serial timing protocol.
Keep both tenfold targets open.

### Phase 24. Production selection for dense single islands

The [dense island candidate](../way/street_network/python_backend/dense_island.py)
is now part of compact product dispatch in the isolated development checkout
based on `bf4a2561`. The surface task version is `8-dense-cycle-islands`.
It keeps the original proof grid and uses a private sampled layout for the
surface. It skips whole bank runs containing exact controls, caps or changes
of Path, side or direction. It preserves entrance and corner samples.
The existing region builder accepts an already sampled group. Both rims
are locked during local refinement. Storage-only correction is opt-in for
the dense candidate. Original width failures remain fatal and speculative
product failures retain the ordinary retry.

The original diagnostic for 483 finished with a layer budget rejection
after 1,726.1 s including setup. Subtracting nested trace times from
their parents gave 875.2 s in fixed-rim fitting and 504.9 s in grading.
The trace includes concurrent diagnostics and failed work. It cannot
serve as a successful baseline.

Using the fresh phase 23 **saved plan**, the production selector offered
the new route only for 483 in component 7. After cancelling a partially
consumed generator, blocking and time-sliced numerical surface builds
took 7.27 s and 7.10 s. Both used 12 of 64 local repairs. Hashes of
the pavement and grass positions, quad connectivity and mapped pavement
UVs matched between schedules. The source width proof was unchanged.
Compared to the prototype the connectivity and grass matched exactly.
The largest pavement coordinate difference was below 6 nanometres.
The 5,798 pavement and 737 grass quads retained all 80 entrance edges.
At 10× storage the entrance grade reached 1.080%, the steepest face
16.963%, the largest edge ratio 7.984 and the minimum corner sine
0.0559. No measured spill or severe rim twist remained.

The 50 focused tests included [dense island tests](../tests/test_python_street_dense_island.py),
compact regions, compact islands, direct layout, fan curvature, source
exterior sampling, compact charts and source coordinates. The local
diagnostic `phase23_normal_parity.py` reproduces the saved-plan check.
It exercises numerical scheduling only. Actual Blender publication,
centerline edits, terrain and visual comparisons remain open.

Resume the phase 22 fresh component sequence using a new tag, starting
with `phase22_fresh.py bg 7 block production phase24a` and the matching
`coop` run. Verify available memory first and run serially. Continue
with component 18 and all other inputs. Report failures separately.
Both tenfold targets still require matched successful fresh runs.

### Phase 25. Fresh Bergamo component 7 reached a two-hole failure

The blocking production run `phase22_fresh.py bg 7 block production phase24a`
failed after 1,962.99 s at junction 821. The physical-hole partition
exhausted compatible cuts with an uncut hole or boundary bridge. This
is elapsed time through failure, including planning and prior tasks.
The run gives no successful timing ratio. See the local artifact
`phase22_phase24a_bg_7_production_block.json`.

The phase 23 experiment for 821 recorded loops of 984, 304 and 78 edges.
Forcing the island trial produced an invalid quad. Keep the single-hole
selector restricted. Replay 821 on the phase 23 fresh plan to isolate
the failing cuts and block shapes before another city run. Use a new
tag for both schedules after repair. The remaining city runs are pending.

### Phase 26. Two islands with a very short curb contact

#### Why the ordinary failure at 821 was misleading

The last partition error describes one exhausted alternative. A valid
partition exists. The original source cycle has eight sites, eleven
consumed Sections, four incoming profiles and two islands. At one
nearly straight contact on the larger island, a 0.476 m bank chord
meets a 0.544 mm corner lead. The adjacent length ratio is about 874.
The prior experiment reduced the samples and produced a folded cell.
Retain all 984 exterior, 304 first-island and 78 second-island edges.
The existing bounded source normals **together with** the island
bridges, cuts attached to existing vertices and even partition sides
gave 24 pavement blocks with the unchanged analytical sampler. There
is no need to invent a cut across an entrance or remove an island.

Two independent numerical problems appeared on those blocks.

1. The first grass disk met the physical shape limits. Two quads failed
   after float32 storage, reaching an edge ratio of 8.19. The existing
   local publication rounding correction in the island fit resolved
   this while pinning the whole perimeter.
2. One pavement corner violated its slope limit only after float32
   storage. At approximately (188, −1158) m, the vertical map coordinate
   has 0.122 mm float32 spacing. Rounding changed the geometry of a tiny
   quad beside that same lead. Its local grade rose from 5.93% to 12.79%.
   The surface limit was 10%. The conservative whole-surface correction
   exhausted its iteration budget. A single projection of the stored
   corner moved only two interior heights, by −0.338 and +1.293 µm.

#### Geometry and dispatch decision

* In [direct quad layouts](../way/street_network/python_backend/direct_quad_layout.py)
  offer a new candidate only under compact source-height dispatch with
  no existing early policy. Require one exterior, two to eight holes,
  multiple sites, actual source claims, original cycle and complete width
  proofs, at most 4,096 total rim edges and **an island** with a positive
  edge length jump above 64 to 1 between consecutive edges, including
  the wraparound pair. Two successive 8 to 1 transitions explain that
  cost signal. Do not select by area, city or IDs. Exclude paired
  interval atlases, one-sided owners, extended pools and native circle
  preparation. The original retained arcs and whole Bundle claims at this
  site are compatible. Preserve them. Keep the dense single-island
  selector unchanged. No other multi-island group in the available
  plans for Bergamo 7 and 214 and Beijing 1 matched the island jump.
  Trying this approach indiscriminately also ran into visibility, grass
  and body failures on other groups. Those were forced experiments,
  not failures of their normal dispatch.
* Use a private copy of the physical layout to keep speculative width
  proofs off the original plan. Call the regular analytical sampler and
  [region island builder](../way/street_network/python_backend/compact_region_islands.py)
  with the existing caps, parity, grass bands, width certification,
  grading, retained body and complete product retry. The prototype
  called `_sampled_steps` with no paired intervals and rounding enabled.
  Propagate the same rounding option to the grass fit for this candidate
  only. The ordinary pavement and grass builders should remain unchanged.
  Record real measurements and correction flags in the trial metadata.
* Allow one local trial before the existing global publication solve
  only for this candidate, with projection enabled and a valid physical
  mesh. Pass an explicit option through the surface and publication
  routines. Do not infer this option from scene names. Use the actual
  fixed mask, entrance checks and all combined height slabs. Require a
  positive display scale and a stored slope violation. Give up early
  on a dense violation set, an infeasible projection or a failed check.
  Leave the unmodified global path available on the original input.

#### One local projection

Use [corner matrices](../way/street_network/python_backend/slope_projection.py)
of the rounded physical buffer. For the offending quad corner, let
`M` be its 2 by 4 gradient matrix and `z` its four rounded physical heights
relative to datum. Zero fixed vertex columns of `M` to obtain `A`.
Compute the eigenpairs of `A Aᵀ`. Reuse `SlopeProjection.project` with
`z, M, A`, those eigenpairs and a trial radius of `0.999 × limit`.
The result minimizes the local squared height displacement subject to
the gradient norm bound. Apply only the resulting **difference** to the
unrounded physical heights. Never copy rounded XY back. This margin
applies only to candidate construction. Preserve the existing acceptance
thresholds. For an initial bounded implementation handle at most 16 bad
corners, with disjoint movable supports. Decline conflicts and nonfinite
values. Keep changes microscopic, for example at most 10 µm. A single
offending corner suffices for the measured case.

Recheck the complete physical and stored meshes, including unchanged
XY, faces and every fixed vertex, datum, crown, slopes, drainage, joins,
body constraints and the unchanged material and UV contracts. Rebuild
the accepted height query from the corrected geometry. Keep the current
physical slab tolerance and the source-body check. On this test the
physical slab violation was zero. Evaluating the same coefficients on
heights after float32 storage gave 3.70 to 5.66 nanometres of residual.
Use physical heights for the rim twist audit, including every hole.
`CompoundSurface.mesh` already contains display exaggeration at return.
Use `physical_mesh` there or audit before display scaling. Bump the
surface task version for Update.

#### Evidence and limitations

The prototype used the isolated phase 23 saved plan with the normal
product assembler and test-only overrides. The 1× and 10× builds
completed. After removing display exaggeration the worst figures were

| Measure | Result |
|---|---:|
| Pavement / grass quads | 5,889 / 997 |
| Exact shared pavement and grass vertices on each island | 308 / 80 |
| Incoming profile edges | 64 |
| Maximum longitudinal entrance grade | 0.260% |
| Maximum physical / stored slope | 7.534% / 9.990% |
| Crown range / maximum drainage fill | 0–80 mm / 0 |
| Maximum pavement / grass edge ratio | 7.911 / 7.726 |
| Minimum pavement / grass corner sine | 0.0530 / 0.0388 |
| Largest diagonal height gap | 11.103 mm |

No rim cell exceeded both 0.06 normalized twist and 10 mm diagonal
gap. Six cells exceeded 0.06 and 1 mm. Planar UVs were finite. The
10× display heights matched the scaled physical heights exactly. The
product experiment took about five seconds after loading and sampling.
The 1,963 s failure covered the whole run through 821. These times
cannot be used to calculate a speedup.

As a precision stress test, shift the saved **already fitted** pavement
over an 8 by 8 grid of offsets within one float32 step on each
map axis. Forty placements failed the earlier stored shape test, and would
need refitting or rejection. For all 24 already shape-qualified placements
the local slope projection passed the slope, drainage and physical slab
checks with at most 2.065 µm height change. This experiment does not
exercise true centerline edits or prove all translations will build.

The local research files under `artifacts/streets/junction_layout` are
`phase26_inspect.py`, `phase26_test.py`, `phase26_fit.py`,
`phase26_peek.py`, `phase26_product.py`, `phase26_ex10.py`,
`phase26_offset.py`, `phase26_selection.py` and `phase26_multi.py`.
They use the isolated tests environment and trusted saved plans only.
The height projection probe overwrites its own local diagnostic capture.
The product and 10× scripts are standalone probes using temporary
overrides. They are not production code.

Next integrate the opt-in candidate and test fixed nodes, invalid inputs,
rounding, failed trials, cancellation, full retry and actual 1× and 10×
production dispatch. Verify the saved plan first and resume the fresh
serial protocol with a new tag. Full city coverage, matched tenfold
measurements and visual and editing validation remain open.

### Phase 27 — Production dispatch for uneven island boundaries

The new surface task version `9-uneven-cycle-islands` invalidates old
surface results. The [compact region builder](../way/street_network/python_backend/compact_region_islands.py)
uses a private copy of the group for eligible width-proved multi-site
cycles with two to eight holes and an adjacent length jump above 64 on
an island. It keeps the analytical sampler and shared boundary samples.
Other configurations and rejected trials retain the existing retry path.

The [publication guard](../way/street_network/python_backend/publication_slopes.py)
can correct up to 16 isolated offending corners with independent movable
vertices. The local trial caps height changes at 10 µm, fixes boundary
coordinates and checks slopes before and after storage, height bounds,
joins, body constraints and drainage. A failed trial leaves the input
untouched. Rim twist is evaluated at physical height even when the display
is exaggerated.

The isolated test run passed 97 tests across 13 modules including
`test_python_street_uneven_holes`. Saved Bergamo component 7 replays
used the trusted Phase 23 plan in the local junction_layout directory.

* `phase26_integrated.py` exercised junction 821 at 1× and 10×. After
  cancellation at 250 yields, blocking and cooperative generation matched
  the direct candidate byte for byte at each scale for pavement and grass
  coordinates, quad indices and pavement UVs. Both grass seams matched
  exactly. The source width proof was unchanged. The result had 5,889
  pavement and 997 grass quads. Maximum entrance grade across 64 edges
  was 0.260% rounded up. The stored peak slope dropped from 12.7861%
  to 9.9900% with at most 1.30 µm of adjustment. Drainage fill was zero.
* `phase26_dense10.py` checked junction 483 at 10×. Direct and blocking
  results matched, with 5,798 pavement and 737 grass quads, zero drainage
  fill and maximum entrance grade 1.080% across 80 edges. Peak slope
  16.963% was within this junction's own limit. Neither replay had a rim
  quad exceeding both 0.06 twist and 10 mm gap. The tighter 1 mm gap
  diagnostic still flagged 6 quads at 821 and 100 at 483 across the
  pavement. Visual review remains necessary.

These replays exclude planning and cannot establish a speedup. Next run
`phase24_serial.py phase27a` from the isolated tests directory with the
existing memory reserve and a fresh tag. Count all attempts, planning
and grass. The previous fresh component 7 run failed at 821 and is not
a successful baseline. Full city coverage, matched speedups, visual
review and Blender Update checks remain open.

### Phase 28. Tapered grass strips before pavement

The fresh blocking component 7 run in the isolated checkout at reference
`bf4a2561` advanced past 821 and failed at 903 after 1,872.20 s. See
`phase22_phase27a_bg_7_production_block.json` and `phase27a_retry.log`.
The last ordinary chart exhausted grading. A subsequent owned-normal
alternative also failed. This is time through failure, not a baseline.

The saved Phase 23 plan reproduces the four-site group with two narrow
closed separators. Their original areas are 0.987 and 6.294 m². With the
ordinary compact blocks the pavement alone qualifies, but the first grass
disk has edge ratio about 40. The two adjacent bank intervals at one
grass tip differ by a factor of 17. Repeated generic smoothing is a poor
way to handle the mismatched intervals. Neither island is a residual void.

**Prototype only.** Prepare the matching rim before constructing pavement.

1. Select width-certified cycles with consumed sources and no earlier
   compact policy. Apply the exclusions and input bounds of the uneven-hole
   route, but use a different geometry test. All inner loops must be narrow
   two-bank polygons. Look for two turns within 0.2 radians of a reversal,
   strict forward progress on both banks along the tip chord and transverse
   extent at most one eighth of length and at most twice mesh spacing.
   Bound individual rim sizes and pairing work. Reject invalid or collapsed
   geometry. No identifiers or city coordinates enter the decision.
2. Keep the original width check outside retry, as in the dense route.
   Work on a private analytical sample. Use the existing dense smooth-bank
   reduction **only on the exterior**. Keep exact corners, mouths and all
   hole edges. Check each hole inside the exterior and recertify all consumed
   widths and prefixes. Count unchanged holes toward the total rim budget.
   At 903 the exterior goes from 2,040 edges to 1,337, with a combined
   error bound of 0.649 mm. Keep the existing dense single-island behavior.
3. After the usual bounded normals, partition and even-side splits, take
   each inner rim in grass order. In each pass trisect chords longer than
   four times the shorter neighbor, on the same segment. Bound to eight
   passes with checks before allocating. At 903 this changes 110 and 170
   samples to 118 and 178. Use the existing capped fibre builder with
   actual spacing, then the banded disk audit against the **ungraded**
   partition boundary. This preserves every prior sample and orders new
   ones on its chords. Both original tips stay in place.
4. Insert the exact additional grass points into the partition edges
   **before** sampling shared cuts or assembling quads. Align the cyclic
   starts explicitly, including insertions on the wrap edge. Interpolate
   BoundaryRef fractions within each original BoundarySpan. Rebuild the
   split edge IDs, forward and reverse block traversals and ordered loops.
   CompoundPartition.sample already handles the resulting parity. Keep
   the original group, cuts, exterior and existing nodes. Validate the
   partition budget, rim references, channel direction, actual coordinates,
   total cells and reversed seam equality. Reuse the prepared disks.
5. Apply compact corridor construction, existing local repair and dense
   twist refinement with every rim fixed. For this branch only allow the
   refinement budget up to min(16,384, remaining cells, 4/3 seed size).
   Keep the existing limits for other branches. A single pass added 98
   pavement faces. Check stored and physical rims, joins, slopes, drainage,
   source heights and proofs. Retain normal retry on speculative failure.

| Saved-plan diagnostic | Pavement quads | Grass quads | Largest diagonal height gap |
|---|---:|---:|---:|
| Original exterior, no twist refinement, rejected | 12,596 | 476 | 25.10 mm |
| Original exterior with refinement | 12,722 | 476 | 9.24 mm |
| Reduced exterior with refinement | 10,302 | 476 | 8.91 mm |

The last trial took about 8 s after loading the saved plan. It retained
112 mouth edges, maximum join grade 0.535%, peak slope 16.56%, no required
drainage fill, maximum edge ratio 7.83 and minimum pavement corner sine
0.200. There were 23 quads above both 0.06 twist and 1 mm gap. None
exceeded both 0.06 and 10 mm. The grass disks passed 48 rotated and
cyclically shifted trials. The shape filter selected only this group
among the width-certified cycles in the three saved plans checked.
This does not establish edit behavior, schedule parity or fresh timings.

Local research scripts in `artifacts/streets/junction_layout` include
`phase28_banks2.py`, `phase28_graded.py`, `phase28_adaptive.py reduce refine`,
`phase28_sel.py` and `phase28_sens.py`. They use the isolated tests working
directory, trusted local plans and temporary overrides. The diagnostic
`phase28_twist.py` deliberately recorded a rejected chart. Never disable
the final twist check in production. The prototype uses temporary metadata
and hard-coded probe settings. Implement with a dedicated policy, normal
input budgets, explicit exceptions and a new surface version. Test
cancellation, retry, malformed requests, both storage scales and numerical
schedules before resuming the fresh sequence under a new tag.

### Phase 29. Integrated tapered separators

The [tapered island builder](../way/street_network/python_backend/tapered_islands.py)
now implements Phase 28 in the isolated streets_development checkout at
reference `bf4a2561`. Surface version `10-tapered-cycle-islands` invalidates
earlier results. The policy runs after the existing compact choices decline.
It requires multiple holes and a certified cycle. Each hole must pass the
two-tip and monotone bank checks before and after partitioning. The builder
keeps the island samples during exterior reduction, grades and pairs the
two banks, audits the resulting grass disks and inserts their samples into
the directed partition edges before assembling pavement. The 16,384-face
refinement ceiling applies only to these tapered layouts. The ordinary
fallback still sees the original group. Original width failures remain fatal.

The [new tests](../tests/test_python_street_tapered_islands.py) cover selection,
orientation, chord grading, budgets, seam wraparound, fraction mapping,
invalid insertions and recovery. All 103 tests in 14 modules passed.
The local `phase29_integrated.py` replay used the saved Phase 23 component
7 plan. It cancelled a partial build after 250 yields at each exaggeration.
Direct, blocking and cooperative production builds matched byte for byte
within each scale for both meshes and mapped pavement UVs. Both grass
seams matched exactly in 3D. The original source proof was unchanged.

| Exaggeration | Blocking | Cooperative | Stored peak slope | Maximum entrance grade |
|---|---:|---:|---:|---:|
| 1× | 8.456 s | 9.143 s | 16.555% | 0.537% |
| 10× | 8.910 s | 9.761 s | 16.555% | 0.537% |

Both had 10,302 pavement and 476 grass quads, 112 entrance edges,
no drainage fill and no severe rim twist. The stored edge ratio peaked
at 7.832 and the minimum corner sine was 0.2003. The tighter diagnostic
still flagged 23 faces above 0.06 twist and 1 mm gap. Maximum gap was
8.908 mm. These measurements exclude fresh planning and Blender publication.

Next run `phase24_serial.py phase29a` with the isolated tests working
directory, a writable junction_layout output directory, single-thread
OpenBLAS, fixed hash seed and the existing memory guard. Preserve the
traceback on failure. Fresh matched city timings, actual Blender editing
and visual review remain open.

### Phase 30. Dense outer curbs around multiple unchanged islands

Fresh component 7 passed 903 and failed at 1579 after 1,750.82 s in
`phase22_phase29a_bg_7_production_block.json`. This includes the preceding
tasks and is not a successful speed measurement. In the separate saved-plan
replay the original 18,099-quad pavement had seven corner slopes over the
limit after storage. Enabling independent local correction alone did not help.

The original mesh's physical maximum was 10.05714%, just within its limit.
Storage raised it to 10.06562%. The first conservative correction satisfied
the slopes but needed 0.04521 mm of spill fill. The second pass imposed four
floor constraints. After 1,000 iterations the maximum slope was 9.61782%
and the stored maximum 9.63310%, both below the physical limit. The body
and entrance constraints still had 0.04521 mm violation and drainage still
needed 0.06270 mm of fill. The small final iteration step is no reason to
accept that result. Keep the existing slope, source-height and spill checks.

**Saved-plan design experiments, not integrated yet.** The 4,335 raw edges
exceed the 4,096 compact rim cap. The analytical sampler returns 4,370.
Reducing all three loops left 2,164 edges. Patch fitting then returned
at iteration zero with a single 8.017:1 face because total loss was below
0.002. Requiring every face to pass before that exit allowed the trial
to advance. However, the resulting body required a 12.22% slope on one
fixed stencil. That triggered a failed 1,000-step solve and local remeshing.
The eventual 8,778-quad pavement and 2,480 grass quads took about 23.8 s.
This alternative does not justify changing the shared fitter for this task.

Keeping both inner rims unchanged, reducing only the outer bank runs, and
using the **unmodified** fitter took 11.56 s on the same saved plan.
The rim counts were 1,435, 946 and 222. Combined exterior approximation
error was bounded by 0.649 mm. All 2,477 body targets fitted with no
infeasible stencil. The first body solve finished in one iteration.
Final storage correction used 20 iterations. All 80 entrance intervals
remained. No hard-height, slope or drainage tolerance was relaxed.

| Saved group | Surface seconds | Pavement | Grass | Peak stored slope | Peak entrance grade | Max edge ratio |
|---|---:|---:|---:|---:|---:|---:|
| 1579 | 11.56 | 9,630 | 3,215 | 9.892% | 1.110% | 7.780 |
| 1625 | 8.90 | 8,233 | 965 | 10.054% | 0.853% | 7.969 |
| 1967 | 4.91 | 5,385 | 674 | 9.693% | 0.594% | 7.857 |

These are single probes of the candidate after loading the saved plan.
They exclude the original-width precheck, normal dispatch, planning and
publication in Blender. Both 1× and 10× stored buffers of the 1× solutions
had zero spill fill and no severe rim twist. The tighter 1 mm twist
diagnostic counted 21, 13 and 26 faces respectively. Maximum diagonal
gaps were 9.40, 11.72 (interior) and 9.52 mm. The three stored minimum
corner sines were 0.1185, 0.1724 and 0.0786. Full rebuilds at 10×,
visual inspection and edited updates remain necessary.

#### Implementation handoff

* Offer one dedicated policy only when the earlier compact policies and
  normal early policy decline. Select 2–8 actual holes, multiple members,
  consumed claims, a nonempty full-width certificate, a source cycle and
  at most 16,384 raw edges. Exclude paired routes, extended pools,
  one-sided layouts, normalized source rims, native circle overrides,
  coupled owner routes and special finite scopes. Do not select by ID.
  Group 318 has an extended pool and failed the visibility cuts in the
  exploratory trial. Keep that route separate.
* Require a real source_cycle_proofs dictionary. It may be empty because
  compound_cycles builds one entry per fully consumed shared-site Bundle.
  An empty dictionary on 1967 is distinct from a missing cycle or width
  proof. Leave existing tapered and uneven eligibility unchanged. Require
  a majority of exterior edges shorter than half the spacing on typed
  cycle banks using dense_island._bank. Counts are 2,449/3,172,
  1,050/1,886 and 412/754. The reduction itself still checks every run's
  source coordinates and eligibility. Preserve retained fillets and joins.
* Follow the dense original-width precheck in ownership outside retry.
  Use a private layout and the normal analytical sampler capped at 16,384.
  Use dense_island._reduce_steps with exterior_only=True, enforcing the
  existing 4,096 post-reduction total including every unchanged inner rim.
  Recertify all widths, original claims and finite prefixes. Feed the
  sampled group to compact_region_islands._sampled_steps with pavement
  and grass rounding enabled. Reuse the normal bounded cuts and exact
  seam checks. Keep slope correction and rim guards for physical and
  stored coordinates. Use the same capped two-pass curvature refinement
  as tapered islands (16,384 maximum and 4/3 growth subject to remaining
  budget). Use dedicated metadata and bump the surface task version.
* Keep ordinary retry for a declined trial. Test eligibility, invalid
  proofs, cancellation, fallback, seam identity, both display scales,
  UVs and numerical scheduling. Then rerun the serial city benchmark
  using a new tag. The original solver's rejection and the experimental
  local timings cannot establish either full-city tenfold target.

Local scripts in `artifacts/streets/junction_layout` include
`phase30_ordinary.py capture local`, `phase30_reason2.py`,
`phase30_fit.py`, `phase30_clock.py`, `phase30_outer.py outer`,
`phase30_multi.py 1625 outer` (also 1967), `phase30_choice.py` and
`phase30_keys.py`. These use trusted local plans and temporary overrides.
The capture mode overwrites its own diagnostic. The all-loop experiment
changes the fit exit temporarily. The selected exterior-only experiment
does not. Do not copy the temporary metadata or hardcoded diagnostic
slope values into the production solver.

### Phase 31. Integrated exterior reduction with fixed islands

The [dense exterior policy](../way/street_network/python_backend/dense_island.py)
now follows earlier compact choices in streets_development, based on
`bf4a2561`. The surface task version is `11-dense-exterior-islands`.
It uses the Phase 30 majority test and checks original widths before
speculation. Only exterior banks are reduced. The approved inner loops
count toward the same post-reduction budget. The surface builder checks
both stored and physical rim twist and enables the bounded local rounding
trial. The shared fitter and slope tolerances remain unchanged.

The local numerical replay `phase31_integrated.py` used the saved Phase
23 plan, with normal scheduling and direct candidate checks. After
cancelling a partial build at 250 yields, the direct, blocking and
cooperative results matched at each scale for physical pavement and grass
positions, quad indices and mapped pavement UVs. Both grass seams were
exact. Each original width proof was unchanged. All six stored surfaces
passed entrance, slope, rim twist and drainage checks. Phase 30's tighter
twist diagnostic counts remain. The 107 tests across 14 modules passed,
including [selection, cancellation and fallback cases](../tests/test_python_street_dense_island.py).

| Junction | Pavement + grass quads | Blocking 1× | Cooperative 1× | Blocking 10× | Cooperative 10× |
|---|---:|---:|---:|---:|---:|
| 1579 | 9,630 + 3,215 | 12.081 s | 10.914 s | 11.548 s | 13.311 s |
| 1625 | 8,233 + 965 | 8.186 s | 8.691 s | 9.002 s | 8.633 s |
| 1967 | 5,385 + 674 | 5.037 s | 5.065 s | 5.368 s | 5.084 s |

These individual saved-plan measurements exclude fresh planning and
Blender publication. Next run `phase24_serial.py phase31a` with the Phase
29 precautions, a writable report directory and full log capture.
Matched city measurements, live Blender inspection and edited Update
checks remain open.

### Phase 32. Single island with an abrupt change of exterior edge length

The fresh Phase 31 blocking run passed the preceding sites and stopped
at Bergamo junction 2622 after 1,837.73 s of component work. The failure
is recorded in `phase22_phase31a_bg_7_production_block.json`. That elapsed
time includes planning and other surfaces. It cannot establish a speedup.

In the saved-plan diagnostic, the ordinary route took about 83 s just to
reach the publication check. Its 2,683 pavement quads had a physical
maximum slope of 17.6000% against the 17.6% limit. Storing coordinates
as float32 raised 21 corner gradients above the allowed slope, with a
maximum of 19.5557%. Several violations shared a face. Five boundary
quads already exceeded both twist thresholds before storage. Independent
correction of a few isolated vertices cannot address all of these
conditions. The tiny steps in the failed global solve do not prove
feasibility.

The raw exterior contains a 0.429 mm prepared corner interval next to a
200.57 mm bank interval. The ratio is 467.37. Only 264 of 570 exterior
edges are short typed banks, below the earlier multi-island majority
threshold. The inner rim must remain intact.

#### Design experiment in an isolated numerical replay

Use the existing compact exterior construction and a focused variant of
the two allowed refinement passes. Keep the corner and hole samples.
The analytical sampler changes 570 exterior and 143 interior edges to
572 and 144. The certified exterior reduction leaves 504 and 144.
Added bank displacement is at most 0.395 mm, with combined error below
0.645 mm. Recheck full widths and the partition's widths as usual.

The standard broad marking exceeded the 4/3 growth cap on the second
pass. Marking only faces with twist above 0.06 and diagonal gap above
10 mm respected this cap, but left one interior diagonal gap of 15.34 mm
after grading. Two observations explain this.

* A binary edge split changes a side only when its two endpoint labels
  differ. Activating all four corners of an isolated interior face can
  subdivide the neighbors while leaving the offending face intact.
* A face with only 3.88 mm of gap on the initial boundary field can
  develop a much larger gap when the original street profiles are imposed.
  Checking the source-body seed between passes found this risk in advance.

For the selected experiment, set the free vertices of severe faces active
and keep every seam inactive. In stable face order, for each fully active
severe interior face clear the two alternating labels at positions 0 and
2. Reuse the conforming binary bisection and the existing redistribution,
fit and sample checks. On pass two, take the union of severe faces from
the boundary field and from the seed produced by
`source_body_heights.prepare_steps` on the first refined chart. Use the
seed only to select faces. Keep the physical boundary and original field
for the normal grading pass, and recompute all body constraints on the
final topology. Check the actual graded result because adjacent marks
can interact. No increases in the growth, repair or iteration budgets
were needed.

The saved-plan prototype `phase32_look.py 2622 outer target allpasses`
in the junction_layout artifacts ran with temporary overrides on the Phase
23 plan. The initial 2,125 pavement quads grew to 2,388 and then 2,418,
plus 349 grass quads. The grass seam matched exactly and all 48 entrance
intervals remained. The normal publication correction changed heights by
at most 0.384 mm. There was zero spill fill. The stored edge ratio peaked
at 7.810 or less, with a 95th percentile of 3.495 or less and a minimum
corner sine above 0.0627.

| Display scale | Surface trial | Stored slope | Entrance grade | Max diagonal gap | Severe faces above 10 mm |
|---|---:|---:|---:|---:|---:|
| 1× | 2.53 s | 16.952% | 1.527% | 8.814 mm | 0 |
| 10× | 2.77 s | 16.952% | 1.527% | 8.814 mm | 0 |

The tighter diagnostic with a 1 mm gap still flags 117 faces. These are
individual numerical trials without fresh planning, the original-width
precheck, normal dispatch or actual Blender publication. Visual review,
edited updates and matched fresh city measurements remain open.

#### Implementation handoff

* Extend the existing dense exterior policy for a single physical island
  only when no earlier candidate applies. Preserve the existing multi-hole
  tests. Require the same certified unpaired source cycle, valid geometry,
  claims, multiple members, width proofs, exclusions and bounds. For one
  hole use an adjacent exterior length ratio above 8² at a typed cycle
  bank adjoining a prepared corner, with the bank on the longer side.
  Require finite positive lengths. Do not select by site or city. Leave
  partial Bundles with a partial width proof or a prepared-neighbor guard
  on their existing route. At 2998 a 4,091-fold jump and partial Bundle
  exposed a separate stored fit failure. Adding geometric subdivisions
  alone also failed to preserve the inner-bank transition. This is a
  rejection of the exploratory candidate only. The ordinary route still
  needs coverage in the fresh run.
* Keep the original proof check outside speculation and work on a private
  copy. Preserve the exterior-only sampling ledger, grass and pavement
  rounding checks, final width proof, 4,096 reduced rim cap, growth cap,
  repair budget, retry path and cancellation points. Record the selection
  reason, maximum jump and both refinement counts in metadata.
* Scope focused marking and one extra body prediction to this new case.
  Pass the context into refinement and apply the same body guide limits
  as final grading, allowing for grass. Use the chart's boundary references
  and partition group. Discard temporary guide arrays after building the
  mark mask. Keep the existing slope, join, drainage, UV and publication
  checks. Check both seam and interior severe twists in physical and
  stored buffers on this new route. Bump the surface task version.
* Add tests for selection and exclusion, alternating marks, proof and
  seam preservation, rejection, cancellation and fallback. Adapt the
  Phase 31 integration replay for both scales and both scheduling modes,
  then resume the serial fresh benchmarks under a new tag. The local
  experiments used trusted saved plans with a 1 GiB memory reserve.
  No production changes were made in this design phase.

### Phase 33. Integrated abrupt exterior corners

The surface task version is now `12-abrupt-exterior-corner`. The
[exterior policy](../way/street_network/python_backend/dense_island.py)
selects the Phase 32 single-hole case after previous choices decline.
It preserves the original proof and uses the existing per-build strip
proof cache when predicting retained body heights. The final physical
and stored twist tests cover the entire pavement for this case.
Partial Bundles and guarded prepared neighbors retain their usual route.

The isolated replay `phase33_integrated.py` used the Phase 23 Bergamo
component 7 plan. It cancelled a build after 250 yields at each scale.
Direct, blocking and cooperative builds then matched at each scale for
physical pavement and grass coordinates, quad indices and pavement UVs.
The original width proof remained unchanged. The seam matched exactly.
All 48 entrance intervals remained, with zero spill fill, a 16.952%
peak stored slope and an 8.814 mm maximum stored diagonal gap.
The refinement counts were 2,388 and 2,418 plus 349 grass quads.

| Scale | Direct | Blocking | Cooperative |
|---|---:|---:|---:|
| 1× | 3.084 s | 2.540 s | 3.234 s |
| 10× | 2.386 s | 2.455 s | 2.325 s |

These are individual saved-plan measurements. All 12 tests in
[test_python_street_dense_island.py](../tests/test_python_street_dense_island.py)
passed. Collect the broader regression run before starting
`phase24_serial.py phase33a` with the Phase 29 precautions. Fresh
city timings, matched reference comparisons, visual inspection and
edited Update qualification remain open.

The broader suite passed all 132 tests in 260.361 s. The fresh blocking
run reached junction 2740 after 1,777.86 s in Bergamo component 7.
`junction_bank_transitions.py` rejected a mixed generated chain lacking
declared original junctions. See `phase33a.log` and
`phase22_phase33a_bg_7_production_block.json`. Inspect the chain and
its source ownership on the saved plan before changing transition rules.
The serial run stopped before cooperative and Beijing measurements.

### Phase 34. Mixed-height corner on a single junction with advanced mouths

The Phase 33 fresh failure at Bergamo 2740 also occurs on the saved
Phase 23 component 7 plan. The owner is the intersection itself. It has
one exterior, three original approaches, one footprint, no claims and no
islands. Ordinary mouth clearance advanced the mouth on Section 1371
from 0.25 to 0.60365349 m while keeping the original contacts. Its
physical layout is a shallow copy with a summary of the corrections.
The individual footprint still has the detailed clearance record. The
original pre-clearance layout in the context has different mouth stations.
Do not require those layouts to be the same object or add cycle metadata.

The failure is in the treatment of the curb. The 2 m circular corner
joins the zero outer bank of Section 1367 to the 80 mm plateau of 1371.
The tangent stations, measured outwards from the junction, are +20.03613 m
and −19.30478 m. The second contact lies on the straight auxiliary
extension **inside** the junction. The actual street starts at station
zero. A negative station on this construction has no native street body.
The prepared corner arc is 0.344 m long. The two sampled edges covering
it span 0.534 m, so even a linear rise of 80 mm there exceeds the 10.057%
physical slope limit. The current retry expects declared cycle corners
and rejects this ordinary owner. Both the angular fan and the ordinary
chart reach this rejection. An unrelated singleton at 2993 with a
negative plateau contact already succeeds without a retry.

#### Measured alternative and selection

Keep every XY point, rounded curve, incoming profile and original street
sample. On a failed mixed chain only, borrow the shortest sufficient run
of complete auxiliary spans from the high side. Use the existing quintic
blend between the original low contact and flat plateau. For crossfall
magnitudes k0 and k1, k = max(k0, k1), physical slope limit S and height
change h, require S > k and length at least
`1.875 abs(h) / sqrt(S² − k²)`. This bounds the combined gradient since
the peak derivative of quintic smoothstep is 1.875 and the normal
component remains between its endpoint values.

The required length is 3.58014 m here. The numerical experiment chose
12 additional spans and ended at station −15.94472 m. An edge straddles
the low tangent. Keeping its first 33.34 mm native leaves 3.70340 m of
usable transition. On the raw loop, before analytical resampling, the
native portion is 166.80 mm and the selected length is 3.64467 m.
Sampling the native portion at 15 fractions reproduced its original
height and gradient to 1e-12. The peak transition gradient was 9.143%.
A shorter trial using polynomial extrema alone increased fan faces from
1,301 to 1,373. Extending to the last all-negative chord spread the
change over 19.49 m. Prefer the conservative length and exact contact.

| Saved-plan trial, 1× | Seconds | Quads | Stored slope | Entrance grade | Max edge ratio | Max diagonal gap |
|---|---:|---:|---:|---:|---:|---:|
| Angular fan | 0.679 | 1,301 | 10.0311% | 0.3407% | 7.166 | 4.570 mm |
| Ordinary | 0.754 | 980 | 10.0355% | 0.2994% | 4.913 | 9.834 mm |

Both retained 48 mouth intervals, the original crown ceiling and zero
spill fill. Neither had a severe rim twist. The tighter 1 mm diagnostic
flagged one ordinary face and no fan faces. These single isolated trials
use temporary rule substitutions and exclude fresh planning, dispatch
and Blender. They establish feasibility only. The local harness is
`phase34_clipped2.py 2740 raw trace` under the junction_layout artifacts.
Related diagnostics are `phase34_inspect_chain.py`, `phase34_arms.py`,
`phase34_scope.py` and `phase34_aux.py`. Use only trusted saved plans.

#### Implementation handoff

* In [reconcile_steps](../way/street_network/python_backend/junction_bank_transitions.py)
  keep the successful baseline exit. Before the missing-junction rejection
  try a dedicated helper for a closed, sole original intersection with
  one complete physical exterior and a successful baseline whose generated
  CurbEdge gradient exceeds the limit. No anchor, direction or other
  original error can be swallowed. Keep all other cases on the current
  path, including cycles. Do not globally classify SourceOffsetRule as
  generated. Do not give a negative station a native bank report.
* Authenticate the sole owner, current original End set, profiles, native
  Route pieces, actual radius and circular corner. Reuse
  ordinary_mouth_clearance._eligible and original_corner. Check the
  footprint's ordinary clearance policy, original site and preserved
  contacts, and shared curve identity on the effective physical layout.
  Exclude clipped, merged, absorbed and synthetic approaches. Check that
  this one BoundaryCurve is complete and ordered, allowing cyclic wrap.
  Verify endpoint parameters, source side, phase, signed contacts and
  matching lead ancestry. No selection by coordinates, ID or edge count.
* Require unanchored generated arc fragments from that curve between
  native SourceOffsetRule leads. The high side must be a true positive
  flat half-profile peak with zero derivative and a negative contact.
  The low side has a nonnegative contact. Walk towards the high side in
  either orientation, staying on this same lead and side, checking
  contiguous monotone stations from the actual contact outward. Stop
  at the first adequate whole chord. Never cross station zero, a mouth,
  a different curve, or another transition. Decline insufficient length,
  a shared span, inconsistent provenance, nonfinite data or a changed
  source. Retain the existing work bounds and yield on longer walks.
* For a straddling low chord, recover its native subinterval with
  resolver.derived_rule on the original lead up to the exact tangent
  phase. Use that rule's contact jet. Reduce the chord length by its
  native fraction before calculating transition stations. Build CurbEdge
  rules with the local unit tangents, inward alignment check, physical
  station lengths and common quintic. Wrap the split chord with
  SourceCurvePieces in boundary order, preserving native internal breaks.
  Check gradient_maximum on each generated piece **before** wrapping,
  since that checker returns zero on non-CurbEdge wrappers.
* Substitute into a private copy of the baseline. Keep the source cache
  immutable. Reject incompatible mixed retries and retain independent
  continuity, envelope, slope, drainage and publication checks. Bump
  the surface task version. Use explicit runtime checks, never the
  exploratory script's assertions.
* Test mirrored high sides, cyclic wrap, both lead and contact-only edges,
  stale ownership, missing proofs, insufficient negative length,
  unmodified successful chains, cancellation and fallback. Replay 2740
  with both layouts at 1× and 10× and check scheduling, UVs and Updates.
  Before repeating the long serial benchmark, preflight later compound
  sites including 2998 on the saved plan. A previous speculative layout
  failed there and the normal route has yet to be verified. Preserve
  fresh, fully counted measurements for the actual city comparison.

### Phase 35. Integrated auxiliary lead transition

The [ordinary corner helper](../way/street_network/python_backend/auxiliary_corner.py)
implements Phase 34 on streets_development at reference bf4a2561.
Surface version `13-auxiliary-corner` invalidates older cached products.
The helper only replaces the over-limit rules in a private baseline copy.
The existing fallback remains responsible for unresolved chains.

All 61 related tests passed, including the [mirrored and split chord
tests](../tests/test_python_street_auxiliary_corner.py). The isolated
`phase35_guards2.py 2740` replay rejected missing clearance and changed
per-end radii, cancelled inside reconciliation and rebuilt 1,301 quads.
Changing only the default radius has no effect when per-end values exist.
Site 2993 did not enter this retry.

The saved-plan replay `phase35_replay.py 2740` matched physical positions,
quad indices and mapped pavement UV hashes between schedules for each
layout and scale. The ordinary route was exercised directly. The angular
fan was selected by normal dispatch. Each retained 48 entrance intervals,
zero spill fill and the Phase 34 slope and twist results.

| Layout | Quads | Blocking 1× | Cooperative 1× | Blocking 10× | Cooperative 10× |
|---|---:|---:|---:|---:|---:|
| Angular fan | 1,301 | 0.671 s | 0.652 s | 0.709 s | 0.776 s |
| Ordinary | 980 | 0.839 s | 0.763 s | 0.797 s | 0.896 s |

These are saved-plan numerical trials. The 26 later group owners were
preflighted separately by `phase35_later.py`. The normal route at 2998
succeeded with 5,118 pavement quads in about 33 s. Mixed generated chains
failed at 2745 and 2835. Site 2745 shares Section 1368 with 3079 and
has no physical layout. It cannot inherit the single-owner proof.
The output between 2821 and 2835 also included a quad grading budget
failure. The middle of that output was truncated. Recheck 2821 and 2831
with explicit per-site logging before assigning the failure. Inspect
the shared chain and its actual offset domains before changing ownership
checks. A fresh serial run, edited Updates, visual review and the matched
performance comparison are still outstanding.

### Phase 36. Two original footprints and a small dense exterior

The separate Phase 36 logs resolve Phase 35's ambiguous output. On the
trusted Phase 23 Bergamo component 7 plan, 2821 with 2943 exhausted the
finite grading correction budget in 131.208 s. Site 2831 succeeded with
4,003 quads in 19.785 s. Preserve the latter path. The two mixed-chain
failures, 2745 with 3079 and 2835 with 2977, have no physical layout.
Each is a union of two actual intersection footprints with one consumed
Section and one exterior. No synthetic junction identity is needed.

#### Where the height change belongs

Reuse the [ordinary helper](../way/street_network/python_backend/auxiliary_corner.py)
after the existing successful-baseline and excessive-gradient tests in
[reconcile_steps](../way/street_network/python_backend/junction_bank_transitions.py).
Keep the Phase 35 singleton policy and the cycle rules unchanged.

* Identify the local owner from the first **generated** edge. The loop
  origin can belong to the other site. Match owner, curb kind and curve
  index together on every edge of the complete cyclic 0 to 1 run, both
  native flanks, the generated chain and all added intervals. Require
  one strictly increasing, continuous occurrence. Decline clipped curves,
  even where the samples at the clip coincide. Other curves can be clipped.
* Require exactly the two distinct original member footprints, no carriers,
  no physical layout or hole, one real overlapping claim with matching
  first and last owners, native Ends, mouth trims and Section. Check the
  actual layouts against the context footprint products and each original
  site's complete End set. Reuse ordinary_mouth_clearance._eligible,
  original_corner, the current Section checks and the exact BoundaryCurve
  and corner identities. Do not copy clearance or cycle records. Reject
  changed profiles, scope cuts, merged approaches and stale paths.
* Keep the original low-side tangent split, native jets, aligned directions,
  finite checks and continuous gradient extrema. Borrow only a contiguous
  flat high inner bank with the correct side, exact plateau and zero
  gradient. Do not touch the road mesh, mouth, radius, contact or XY.
  Use private replacements and reject overlapping changes. Leave other
  error handling and successful baselines intact.
* For a negative high tangent, take complete high lead spans strictly
  within the auxiliary domain through station zero at most. At 2745 the
  original 1367 to 1364 corner has contacts +7.67968 and −6.54223 m.
  The high lead stays negative. Shared Section 1368 remains unchanged.
* For a nonnegative high tangent, require the unconsumed native Section
  on a single original Route piece with the correct orientation. Verify
  the unique original corner on the opposite side of **that same arm**,
  its End and both contacts. Stop by the earliest of its opposite contact,
  the unchanged mouth and the native piece end. Use the same physical
  domain principle as OriginalJunctionBankDomain, without granting cycle
  authority. At 2835, Section 1418 is shared. The corner joins its end 1
  at +0.14163 m to the inner bank of 1406 at +0.13828 m. The opposite
  contact at 10.28827 m precedes the 10.53827 m mouth.
* At positive stations stop at an existing high lead map knot. Given
  (arm, parameters, cumulative, offset) from curve.leads[high], the
  curve fraction is `(begin + cumulative[k]) / curve.length`, with begin
  zero for the first arm or curve.lengths[2] for the second. Traverse in
  increasing outward station order. Accumulate physical XY chord length,
  prorating the last chord by its covered parameter fraction. If the
  knot lies inside it, use SourceCurvePieces with resolver.derived_rule
  for the untouched high tail, mirrored for high side zero. Verify native
  identity, direction and jets there. Avoid zero-length pieces and
  repeated scans of a whole knot table per span. Preserve the low native
  fraction even if the available arc is short. Report the positive native
  interval from actual tangent to knot, reversed into the native path
  frame as required, alongside the bound, owner, mouth and slope. Return
  reports through reconcile_steps even for a private baseline replacement.
  Never label negative extensions as real body intervals.

For these pairs the hard minimum is still the Phase 34 slope length.
Also prefer enough distance to resolve the change on the mesh. The
quintic smoothstep has maximum absolute second derivative 10/√3.
For an absolute rise H, nominal spacing h and a 10 mm chord-error target,
prefer length `h sqrt((10/√3) H / (8 × 0.010 m))`. This follows from
the one-dimensional linear interpolation error bound. It is a selection
heuristic, not a proof of quad twist. Take the first legal endpoint
reaching both lengths. Keep the first slope-safe one as a fallback if
the preferred extent cannot fit. Never cross a protected interval or
accept a shorter than slope-safe transition. Retain the actual final
mesh checks. Yield during bounded walks and keep all trials cancellable.

With H = 80 mm and h = 0.7 m the preferred length is 1.682 m. At 2745
the fan used 1.80801 m. At 2835 the ordinary layout used 1.73521 m,
ending at station 1.73828 m. Ending at the first slope-safe knot instead
gave a 12.57 mm worst diagonal gap on that ordinary layout and 15.72 mm
on the fan. The longer transition reduced those gaps to 6.50 and 7.61 mm.
Prefer the ordinary layout for the positive case. It also had a lower
entrance grade and shorter measured time here.

#### Layout selection and width proofs

1. For a physically merged source region with complete internal fragment
   width evidence, keep all current angular authority, precision and rim
   bounds. Allow a second **cost** signal for two members and one claim
   when the 256 nominal area-cell threshold alone would exclude a dense
   exterior. Require at least 256 raw edges and a worst neighbouring
   length jump above 16 in either direction. At 2821 the respective
   values are 220.36 nominal cells, 260 edges and 18.10. Preserve the
   original area rule for other callers. Certify the layout including
   the consumed Section and real approach prefixes before the new trial
   and on its partition. Both proofs used 558 cells in the experiment.
2. For an original pair without a physical layout, offer a dedicated
   speculative angular policy in CompoundProduct.build_steps only for
   source heights, the existing large disk cost and precision gates, and
   an authenticated short mixed arc (length below the mesh spacing) with
   a negative high plateau contact and nonnegative low contact. At 2745
   this arc is 0.489 m long. Use compact_fan_steps with angular cuts.
   Retain the ordinary fallback and account for all rejections. Never
   relax the general angular or cycle authority checks for missing layouts.
3. For that original pair prove the complete shared strip plus each
   unconsumed approach from the farther of its two original tangent
   contacts or zero to its mouth. Intersect the interval with each Route
   piece using trims at both ends, preserving direction and disjoint
   ranges. Use source_strip_containment.certify_intervals_steps on the
   original and partition loops. Keep the existing claimed-width check.
   At 2745 both proofs used 44 cells. Do not manufacture a physical
   layout. The extra diagnostic extending every unclaimed rectangular
   strip all the way to the node failed on 1364. Its opposite edge
   projects 218 mm beyond original curb 3 in the final 0.24 m near the
   node, already inside the rounded junction. This is present on both
   outlines, well inside the last 5.327 m contact. The claimed road
   itself and the actual approach up to its contacts pass. Do not claim
   a full node-to-mouth prefix proof for this ordinary union.

#### Isolated design trials

| Owner | Proposed layout | Time | Quads | Stored slope | Entrance grade | Max edge ratio | Max diagonal gap |
|---|---|---:|---:|---:|---:|---:|---:|
| 2745 | Angular | 0.693 s | 1,252 | 17.247% | 0.532% | 6.010 | 5.873 mm |
| 2821 | Angular | 0.390 s | 958 | 15.732% | 2.155% | 7.800 | 4.478 mm |
| 2835 | Ordinary | 0.310 s | 1,003 | 17.452% | 0.598% | 7.228 | 6.505 mm |

Each retained the 0 to 80 mm envelope, zero spill fill and no severe
10 mm rim or interior twist at 1×. The tighter 1 mm diagnostic flagged
five faces at 2835 and none in the other two. These are isolated
numerical experiments using temporary substitutions and manual layout
selection. They exclude fresh planning, normal dispatch and Blender.
They are **not** release timings or evidence of the full 10× goal.

Local diagnostics under the junction_layout artifacts include
`phase36_preflight.py`, per-site JSON logs, `phase36_near.py`,
`phase36_sweep.py`, `phase36_neg.py` and `phase36_choices.py 2745 2821 2835`.
Use only trusted saved plans. The exploratory assertions, direct policy
calls and fixed experimental rise must not enter production.

Next implement the above in the isolated checkout, bump the surface
version and cover mirrored and wrapped chains, conflicting owner indices,
clipped and stale data, positive tail jets, cap and knot exhaustion,
width failure, fallback and cancellation. Recheck 2740, 2831 and the new
cases at 1× and 10× under both schedules with UVs and Updates. Retain the
fresh counted runs and visual comparisons as separate acceptance work.

### Phase 37. Integrated pair layouts and a separate entrance failure

Surface version `14-original-pairs` integrates Phase 36 in the isolated
checkout. The [pair checks](../way/street_network/python_backend/original_pair.py)
verify original membership, trims, contact domains and complete shared width.
The [angular selector](../way/street_network/python_backend/angular_fans.py)
also accepts a dense, abruptly graded two-member physical union with
existing fragment proofs and recertifies its approach prefixes.

Saved-plan production dispatch on Bergamo component 7 matched quad indices,
physical positions and mapped UV hashes between blocking and cooperative
evaluation separately at 1× and 10×. Each replay cancelled an initial
attempt before rebuilding. Times include the selected surface path only.

| Site | Quads | Range over four runs | Maximum stored diagonal gap |
|---|---:|---:|---:|
| 2740 | 1,301 | 0.853–0.878 s | 4.570 mm |
| 2745 | 1,252 | 0.516–0.571 s | 5.874 mm |
| 2821 | 958 | 0.380–0.427 s | 4.478 mm |
| 2831 | 4,003 | 5.791–7.279 s | 6.089 mm |
| 2835 | 1,003 | 0.281–0.304 s | 6.505 mm |

Use the local phase36_integrated.py harness with site and mouth count
(48, 80, 64 or 80 respectively for 2740, 2745, 2821 and 2835) and
phase36_control.py for 2831. The phase36_guards37.py checks at 2745
and 2835 exercised wrapped and clipped curves, wrong owners, stale claim
trims and cancellation during reconciliation. Injecting a width refusal at
2745 retained the reason and returned the ordinary 2,003-quad surface.
At 2835 the recorded Section 1406 interval is 0.13828 to 1.73828 m.

The nine-module suite passed 74 of 75 tests. The outstanding case is
test_python_street_attached_angular.AttachedAngularTests.test_tighter_entrances_retain_whole_source_curbs_and_profiles
in mode 0. The phase36_why200.py diagnostic reproduces it with both
new selection routes and pair reconciliation disabled. Site 200 is a
singleton with a physical layout. Its baseline already failed with
SourceJetDirectionError before the auxiliary retry could apply.
Inspect the retained corner direction and contact sampling on curb 1
(generated edges 9 through 19). Preserve the source direction guard.
This needs a separate geometric decision before fresh benchmarking.
Edited Updates, city timing comparisons and visual review remain open.

### Phase 38. Retain the full circular rise and the original Bundle ports

The tight entrance test at radius 20 m, exact mode, exposed two successive
problems. Both can be reproduced without Blender or a city plan by calling
`source_network(0, radius=20.)` in
[test_python_street_attached_angular](../tests/test_python_street_attached_angular.py).
The local numerical probes are in the junction_layout artifacts, using
the isolated checkout at bf4a2561 with the Phase 37 edits.

#### A contact inside an edge is not a new tangent

Junction 200 has an ordinary full-width clearance record. The original
corner between Sections 101 and 17 survives intact with both leads. At
the other end, 210 has the mirrored case. Exact miter normals require the
original station intervals. Consequently the first and last chords on
200's corner 1 are SourceCurvePieces containing both a native lead and
a piece of a generated circle. The first 4.75 mm and last 40.09 mm of
the circular rise lie in chords 8 and 20. The eleven intervening chords
9 through 19 are generated rules on that **same** arc.

The original arc runs from fraction 0.0382498261 to 0.4738493216.
At the start of chord 20, height is 79.99781 mm. Its gradient still
contains tangential rise. Projecting it on chord 19's inward normal
gives −0.00001022, tripping the direction guard at −0.000001.
The actual native slope projections at the two tangent contacts are
+0.06399995 and zero. Restarting a second quintic on the middle chords
would replace the original along-curve derivative by a crossfall.

Use the existing analytical law across the complete arc. The two
mixed rules already evaluate it and preserve the original lead breaks.
Only restore the interior rules. In
[SourceCurbConditions._chain_steps](../way/street_network/python_backend/source_curb_conditions.py),
after the clipped crest alternative and before raising the direction
error, allow a narrowly certified recovery.

1. Require a closed, unsoftened chain with a finite positive slope limit.
   Authenticate the singleton with
   [auxiliary_corner._original_curve](../way/street_network/python_backend/auxiliary_corner.py),
   including current Ends, preserved radius and contacts, ordinary
   clearance, complete cyclic coverage and source boundary identity.
   Require distinct flanks on the same curb and nonnegative contacts on
   the original approaches. Decline any gap, clip, owner change, stale
   proof, composite or unrelated join. Leave whole_original_curve and
   the normal successful path unchanged.
2. On each mixed flank use the actual SourceCurvePieces records. Read
   from the lead towards the arc, reversing records on the far flank.
   Require one native SourceOffsetRule (possibly many station intervals)
   on the correct original arm and side, and one unanchored _SourceRule
   adjacent to the interior with its entire local range. A flank at the
   exact contact may instead be a matching native rule. The offending
   projection must be at a mixed flank. Require the complete ordered arc
   pieces, including those on both flanks, to tile exactly the original
   phase from curve.lengths[1:3]/curve.length. Match each interval to
   its rim label and each rule to the same phase, length, original
   heights and inward crossfalls. Require the correct tangent endpoints
   and gradients from the native rules. Check actual native projections
   against the first and last arc-piece inward normals and the physical
   chord normals with the existing tolerance. A real wrong-way native
   gradient remains an error. Traverse in cyclic order with bounded yields.
3. For each chord spanning label interval [a,b], let the metric be
   `norm(xy_next - xy) / (b - a)`. Use the smaller of the minimum
   metric and curve.length, multiplied by the arc phase width, for L.
   Require `hypot(1.875 abs(z1 - z0) / L, max(k0, k1)) <= limit`.
   This conservative bound covers both parameterizations. The height is
   monotone and the interpolated inward crossfall stays between k0 and
   k1. Here the circle is 2.84707 m long and the conservative L is
   2.84514 m, giving 8.292% against 10%. Explicitly check this bound
   because gradient_maximum handles CurbEdge only.
4. On success assign `rules[i] = source_rules[i]` for the middle
   indices and continue. Keep the two original mixed rules and every
   native station, height, normal, position and breakpoint. Do not edit
   the shared rule cache. On failed proof retain the existing failure
   and recovery path. No new bank extent, slope waiver or sampling
   change is involved.

#### Single ordinary sites on a curved Bundle

After restoring the arc, the generic separated plan failed because its
two inner boundaries actually cross. The two original inner member
terminals at 200 and 210 are represented as one-site CompoundProducts
for ordinary mouth clearance. Neither consumes a Section. The blanket
compound_owners exclusion in
[AttachedAngularPlan.build](../way/street_network/python_backend/bundle_angular_attached.py)
prevents the existing angular union from being tried. The outer member
terminals at 201 and 211 have no such plan owners.

Keep compound_owners unchanged for all other consumers. Allow an
exception only at this angular entry point. Keep the old dispatch for
no owners. For nonempty owners require two complete single-Section
members with distinct real multi-arm terminals, no internal or merged
ports, and account for every reported owner at a member terminal.

* Require each affected group to be a genuine single intersection with
  one full physical exterior, one area footprint, no holes or claims,
  an authenticated ordinary mouth clearance record in the footprint,
  original corner, incidence and profile evidence, and no swallowed,
  derived or scope approaches. Validate current native paths and
  profiles, the footprint's detailed proof and actual product. Use
  ordinary_mouth_clearance._eligible and original_corner. A physical
  layout can be a shallow copy. Do not require the context's original
  pre-clearance layout to be the corrected layout.
* Resolve each visible End and use separator_ports.bind_physical_port.
  Require a unique unmerged original alias with matching owner, site,
  approach, orientation, current Path, station and whole mouth count.
  For the affected terminals verify every outward u through the
  CompoundProduct port_points map. The ordered nodes in increasing u
  traverse consecutive rim edges backwards, modulo rim length, each
  labelled mouth. Compare physical_rims XYZ with Path.point at the
  mouth and the original crown, reversing q at native end 1. In the
  trial both eight-interval profiles matched exactly. Reuse existing
  binding errors for invalid published records.
* Preserve separated successes. For this new exception require a
  visible overlap between non-overlapping ends. On the common angular
  interval from domain.head to domain.tail, evaluate the signed inner
  gap on the two inner rays' combined knots and the endpoints, as in
  bundle_angular_open_islands.gap_intervals. Use bounded batches. Here
  both terminal gaps are +5.71131 m and the minimum is −2.05494 m.
  The two crossings occur at angular stations −21.048 and +21.048 m.
  Require clear signs with tolerance. Decline unproven eligibility via
  the existing AxialChartUnavailable path. The normal angular body
  still computes the exact intersections at its own cuts.
* Use existing cap_parities, from_domain, original profile bridges,
  cap assembly and all final checks. Never suppress the road meshes
  until their replacement qualifies. No general relaxation for true
  compound owners. Update junction surface and Bundle plan versions.
  Preserve local Update dependencies and the physical surface stamps.

#### Numerical evidence and handoff

The isolated probes used temporary in-memory substitutions. They establish
the geometric choices. They are not integrated timings or coverage of all
the proposed admission checks. `phase38_inspect.py 0 20` captures the
original inconsistency. `phase38_plan.py 0 20` traces the subsequent
angular rejection. `phase38_auth.py 0 20 test` runs the original tight
entrance test in both modes including its nine samples per whole edge.
Both passed. `phase38_evidence.py 0 20 1` measures the overlap and metric.
The exact network also passed the mesh and profile checks at display
scales 0 and 10. Smooth mode had no new ownership exceptions.

| Exact site | Quads | Stored slope at 10× | Max edge ratio | Max diagonal gap |
|---|---:|---:|---:|---:|
| 200 | 317 | 8.564% | 6.813 | 4.583 mm |
| 210 | 311 | 6.947% | 7.429 | 4.240 mm |

Both had zero spill fill. The other two sites were below 10% and 8:1.
The original test checks shared separator edges, both islands, entrances,
furniture and exact or smooth curb distance. It must remain unchanged.
Implement the isolated recovery and qualified angular dispatch. Add
negative cases for stale or clipped ownership, mismatched native jets,
real outward directions, excessive slope, merged or incomplete mouths
and absent overlap. Check mirrored contacts, cancellation, unchanged and
edited Updates including restoration, physical heights at zero display,
cooperative and blocking parity, and the Phase 37 suite. Then return to
the fresh serial benchmarks if no other geometric issue remains.

### Phase 39. Integrated circular rise and ordinary angular entrances

The isolated streets_development checkout at reference bf4a2561 now
uses surface version `15-intact-circular-rise` and Bundle plan suffix
`3-ordinary-angular-ports`. The [contact check](../way/street_network/python_backend/intact_corner.py)
retains the original arc pieces on a proven complete rise. The
[port check](../way/street_network/python_backend/ordinary_angular_ports.py)
requires whole published profiles and an actual overlap between
separated ends. Existing compound ownership elsewhere stays unchanged.

The original tighter-entrance test passed without changes in both modes.
The Phase 37 suite plus source offset rules and boundary batches passed
83 tests in 136.481 s. The five additional
[contact and Update tests](../tests/test_python_street_intact_corner.py)
passed in 11.130 s. They cover both mirrored contacts, rejected stale
or clipped data, invalid native gradients and heights, cancellation,
missing or merged ports, overlap signs, zero display, unchanged Update,
and matching mesh coordinates, quad indices and UVs for a width edit, fresh
rebuild and restoration. The independent suite times are regression
evidence only.

Next run the existing local junction_layout/phase24_serial.py harness
with a new tag (phase39a is unused at handoff) from the isolated tests
directory, OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0. It uses the
captured phase21_inputs, the guarded phase22_fresh.py worker and one
process per component and schedule. No new city trial has started.
Check both aggregate targets against matched reference runs, including
all attempts, failures and fallback costs. Full visual review and the
10× performance claim remain outstanding.

### Phase 40. Fresh Bergamo run reached junction 4557

The guarded phase24_serial.py phase39a worker exited with failure after
1,795.977 s in Bergamo component 7, blocking mode, 688 Sections.
The report is phase22_phase39a_bg_7_production_block.json under the
junction_layout artifacts. NumPy warned about a poorly conditioned fit.
The boundary polynomial check in surface_fields.py rejected junction
4557. The cause is unconfirmed. Reproduce the site on the captured
component plan and inspect the failing interval before another city run.
The cooperative and Beijing runs did not start. Retain the failed time
and use a new tag after correction.

### Phase 41. Smooth approaches through a change in street dimensions

The failure at Bergamo 4557 is reproducible on the retained component 7
plan. The three-arm junction uses a boundary chart. On the way out of the
junction, Section 2278 (4 m wide) continues into Section 1346 (2 m wide)
at station 4.409955018666225 m. The intersection owns the width change
at connection 147. The mouth is at 8.509955018666224 m and both contacts
are on the near side of the change. JunctionTransitions._extend uses
the terminal 2 m profile throughout both offset leads. Its reach has
already been certified on the smooth source pieces.

SourceOffsetRule excludes this approach from native sampling, correctly.
The first piece's own width would halve the required crossfall there.
The remaining evaluator misses the underlying route and cubic joins.
Its 0.1 mm finite difference also straddles them. In particular the
positive bank edge from 0.2218387711533273 to 0.23709683446404617
has a final lookup interval from stations 4.356208358767539 to
4.4157703034069975 m. The Section join lies 5.815 mm inside its far end.

| Diagnostic on the original plan | Result at the existing 1e-8 tolerance |
| --- | --- |
| Original rule | Degree 20 rejected with error 7.9451e-7 |
| Analytical normal alone | Degree 20 rejected with error 7.9446e-7 |
| Declare route and cubic joins alone | First split passes narrowly, next cubic join rejected at 1.3697e-7 |
| Both changes | All 170 affected prediction pieces fit at degree 5 |

The combined diagnostic used one-sided frames from the selected piece.
The largest error in an additional 257-point check per affected piece
was 8.843e-12. Its gradients agreed with the independently sampled
outward route normals scaled by the terminal profile derivative to
2.78e-17. The original surface builder completed with 1,283 quads and
a measured maximum physical slope of 0.174843. Local diagnostic files
in junction_layout include phase41_inspect.py, phase41_join.py,
phase41_ablate.py, phase41_twosides.py (4557 breaks) and
phase41_compare.py (4557 both). These alter the evaluator only in the
diagnostic process. The saved plan bypasses preparation, so this gives
no fresh performance ratio.

#### Integration decision

* Add a separate domain for the ordinary smooth dimensional transition
  in [SourceOffsetRule](../way/street_network/python_backend/source_offset_rules.py).
  Follow the existing paired domain's interface. Keep native false.
  Require the plain Approach and Route produced by the transition
  builder, a real absorbed seam, terminal mouth piece and matching
  oriented terminal width, offset and profile. Check the original
  route stations, directions and canonical smooth Paths against
  context resources and matches_current_section. Keep derived fields,
  owned-prefix subclasses, Exact miters and paired entrances on their
  existing paths. Preserve the builder's reach and ownership checks.
  Never infer authority over a whole curve from this prediction rule.
* Declare the actual route stations including zero and all internal
  polynomial knots of each piece. Map each interior knot with
  Path.station, reverse with length minus station where required,
  then add the piece's outward start. Use the actual Route.stations
  for endpoints to avoid roundoff duplicates. Reuse the lead's
  increasing or decreasing lookup inversion and exact station anchors.
  Keep all existing lookup cuts. Leave the physical rim, mouth, corner
  and closest-edge projection unchanged. Retain the branch budget.
* Choose the piece by the interval midpoint, check its full interval
  and query stations, and evaluate its outward Piece.frame normal
  including both endpoints. Allow only roundoff at the ends. For a
  wholly negative tangent extension the normal is constant at zero.
  Reject a query spanning an undeclared join. With transverse coordinate
  q, outward unit normal N, terminal width W and profile h, the gradient
  is 2 h'(q) N / W. The constant-offset smooth bank tangent is parallel
  to the centreline and the transverse derivative of position is W N / 2.
  The certified reach keeps this frame regular. Retain the approach's
  datum and h(q). Avoid the native batch shortcut, which reads the
  individual Section width and profile. Keep the existing fit tests,
  slope and publication guards. Advance the surface task version.

Next integrate and add synthetic tests for both bank directions,
reversed pieces, different width and rise, negative extensions, a
smooth interior knot, stale resources, invalid mouths, skipped joins
and unchanged ineligible routes. Compare scalar and batch settings,
blocking and cooperative output, cancellation, Update and restoration,
including physical heights and UVs. Rebuild 4557 with production code
and rerun the Phase 39 regressions before resuming the matched fresh
city trials under a new tag.

### Phase 42. Integrated smooth transition prediction

The isolated streets_development checkout at reference bf4a2561 uses
surface task version `16-smooth-transition-jets`. The new
[transition domain](../way/street_network/python_backend/transition_jet_domains.py)
supplies outward cuts and the analytical terminal gradient to
[SourceOffsetRule](../way/street_network/python_backend/source_offset_rules.py).
The route remains non-native for batching. Existing physical sampling,
polynomial tolerance, ownership and slope checks remain in place.

The [three focused tests](../tests/test_python_street_transition_jets.py)
passed in 2.767 s. They cover both banks, reversal, changes of width and
rise, an interior knot, tangent extension, stale resources, invalid width,
skipped cuts, scalar and batch settings, cancellation and fresh versus
edited and restored meshes including UVs. The Phase 39 suite plus paired
source jets and junction transitions passed 101 tests in 148.355 s.

The local phase41_parity42.py 4557 replay on the retained component plan
cancelled an initial build and compared blocking and cooperative generation
at 1× and 10×. Physical geometry, quad indices and planar UV hashes agreed
between schedules at each scale. Each produced 1,283 quads and 48 entrance
edges. Maximum longitudinal join grade was 0.788%, maximum stored physical
slope 17.505% within the profile limit, and drainage fill zero. Eleven
quads exceeded both the diagnostic twist threshold of 0.06 and diagonal
gap of 1 mm. The maximum gap was 6.32 mm. No boundary quad exceeded both
0.06 and 10 mm. Review these visually with the full scene. The isolated
1.59–1.74 s range includes diagnostics and excludes planning.

Next run junction_layout/phase24_serial.py phase42a from the isolated
tests directory with OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0.
The tag was unused at handoff. Keep the memory guard and record failures.
Compare both complete cost totals against matched reference runs.
The full fresh city timings and visual acceptance remain outstanding.

### Phase 43. Fresh Bergamo run reached connection 253

The guarded phase24_serial.py phase42a run exited with failure after
1,888.555 s on Bergamo component 7 (688 Sections, blocking). See
junction_layout/phase22_phase42a_bg_7_production_block.json.
The new failure is seam_layout:253. The dimensional transition search
in transitions.py exhausted its candidates with a quad edge ratio
above 8. Reproduce the actual connection and available spans on the
component input and inspect candidate row spacing and cross sections
before changing the construction. Retain the quality guard. No
cooperative or Beijing worker started. Keep this failed elapsed time
separate from completed timings and use a new tag for the next run.

### Phase 44. Sharing a short exposed Section between two surfaces

Reproduced connection 253 from the retained component 7 plan after
matching its input hash to phase21_inputs. Section 71 is 7 m wide and
Section 12 is 3.5 m wide. Both are smooth. Intersection 23 sets the
opposite mouth on Section 12 at station 0.19818587354 m. The existing
clearance rule reserves 0.175 m of unmodified carriageway. This leaves
0.02318587354 m for the narrow end of the taper. Its two even ownership
rows are only 0.011592 m long beside a 0.21875 m transverse step.
All five original and five refined candidates failed the 8:1 check on
the same 32 quads. Increasing the other trim from 7 to 28 m cannot
lengthen those edges. This is a spacing problem at the ownership row.

#### Decision for integration

Keep the current physical intersection mouths, Section dimensions,
curvature proofs, real ownership row, even counts on both sides and
all current admission checks. Keep every accepted ordinary or refined
solution. Only after the smooth transition search fails on edge ratio,
allow one additional bounded search with a different allocation of
the positive space before the opposite mouth. This changes the preferred
clearance policy for failed cases. It never uses the junction interior.

For the affected end let r be the nearest remaining distance in
[TransitionClearance.build](../way/street_network/python_backend/transitions.py)
and g the usual min(0.25 m, 0.05 times width). For g < r < 2g,
a cap r minus g gives the taper less space than the unchanged road.
Both require two rows at the same transverse pitch near this mouth.
Maximizing the smaller nominal row length, min(d, r minus d) / 2,
gives d = r / 2. Use min(0.4 times source length, r / 2) as the new
cap only if this increases the original constrained limit. The regular
search can use less. Keep the unmodified strip at least r / 2 long.
Use the normal source orientation at either end and the tightest
explicit opposite mouth. Keep all other caps. Continue rejecting
consumed spans and handling absorbed sites before this search.

* Restrict the retry to actual neighboring footprint constraints in
  the two-ended layout path. Keep custom solver clearances binding.
  Exclude Exact and mixed paths. Use a typed ratio rejection or explicit
  failure flag. Avoid matching error text. Prevent recursive retries
  and retain the original failure if there is no eligible improvement.
* Check the retained road rows at their real stations in both numerical
  and stored coordinates. Use the existing RoadSampling and road grading
  checks with the actual profile and orientation. Preserve the final
  inferred-width, overlap, slope, rim, UV and publication checks.
  Record preferred and effective clearance, trim bounds and actual
  retained length. Update the layout task version and the clearance
  formula in STREETS_PYTHON_GEOMETRY.md. Preserve the neighboring
  footprint dependencies used by Update.
* Check both directions, near and far ends, unchanged ordinary layouts,
  multiple constraints, exhausted and insufficient space, custom limits,
  cancellation, edited junction arms and restoration. Include a short
  synthetic T with the same width change and a mouth leaving about
  0.20 m. Compare blocking and cooperative meshes, UVs and placements.
  Run the existing transition and junction regressions. Screen the other
  two-ended layouts on the saved plan before another long fresh run.

#### Evidence from the isolated geometry probes

Local phase44_inspect.py and phase44_scope.py identify one such
constrained case among seven dimensional transitions in this component.
phase44_full.py varied the short trim fraction. At 30% the stored
transition ratio reached 7.365. At 70% the retained road reached 7.392.
At 50% the trims were 7 and 0.09909293677 m. The 512 transition quads
had a maximum stored ratio of 4.424 and minimum corner sine above 0.907.
The 32 short road quads had a maximum stored ratio of 4.434. The taper
had maximum stored physical slope 8.573% under its 10.057% limit and
maximum entrance grade 0.0109%.

phase44_separation.py checked the transition and both road bodies,
4,224 quads together. They passed overlap checks in double and float32
coordinates. Both seams matched exactly after float32 storage. Projected
on the tangent at the new trim, the nearest vertex of the planned
intersection 23 rim was 0.098748 m beyond the outermost taper control.
The quintic control hull and ruled interpolation stay on the taper side
of that plane. These probes substitute a candidate cap in memory only.
Production integration, full network validation and timing remain open.

### Phase 45. Integrated short-span clearance retry

In streets_development at reference bf4a2561 the two-ended layout task
uses version `2-short-transition-clearance`. The [transition solver](../way/street_network/python_backend/transitions.py)
retries a failed smooth fit only for an eligible neighboring mouth and
a quad ratio refusal. The [geometry notes](STREETS_PYTHON_GEOMETRY.md)
describe the cap and retained strip. The original solver still honors
explicit clearances.

The local phase44_screen45.py 253 probe on the input-matched component
plan rebuilt all 102 two-ended layouts after removing each cached layout
in the diagnostic process. All passed. Connection 253 left 0.099093 m
of unchanged road. Maximum stored ratios were 4.4234 on the transition
and 4.4335 on the short road. Both transition seams matched at float32
precision. Overlap checks passed on 4,224 quads from both roads and
the transition in double and stored coordinates.

The extended Phase 42 suite including Exact, smooth, mixed, fitted,
uniform mixed and ordinary transitions passed 156 tests in 209.518 s.
The [four focused tests](../tests/test_python_street_short_transition.py)
passed in 6.773 s, including a rejected retained strip, explicit limits,
reversed ends, competing mouths, cancellation and neighboring edits with
matching fresh and restored meshes, UVs and placements.

Next run junction_layout/phase24_serial.py phase45a from the isolated
tests directory with OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0.
The tag was unused at handoff. Preserve the memory guard and all failed
attempts. The saved plan does not establish full import success, either
fresh timing target or visual acceptance.

### Phase 46. Fresh Bergamo run reached separator 8

The guarded phase24_serial.py phase45a worker exited with failure after
2,140.047 s in component 7, blocking mode, 688 Sections. The report is
phase22_phase45a_bg_7_production_block.json under junction_layout.
At separator 8, CompoundProduct._cap_points could not find a single
curb chain avoiding other mouths. The fallback in bundle_compounds.py
line 193 reported that the exposed curbs do not reach one transverse
Section bank. Reproduce the separator against the retained plan and
inspect both actual member rims, intervening mouths and bank ownership
before choosing a correction. The root cause is open. The cooperative
and Beijing runs did not start. Keep the failed elapsed time separate
from completed timings and use a new tag for the next run.

### Phase 47. Two grass arms beside an open ground-road handoff

This is a numerical design result in the isolated checkout at reference
bf4a2561. Production still stops at separator 8. The cause is the topology
of the median. No radius, crown, terminal road row or scope change is
needed. The user selected a small rounded opening in the grass.

#### Diagnosis and eligibility

The saved component 7 plan agrees with the phase21 input hash. Replaying
the 15 relevant junction surfaces produced two pairs of visible runs of
the separated Bundle. At the start of the first pair the exposed curbs
from Sections 840 and 1283 reach opposite sides of **the same end** of
Section 843 at physical owner 468. The ordinary transverse cap requires
opposite ends. Joining the two mouths across their owner would put
grass over about 74 m of a 2 m service road. Its unattached ground end
is a scope boundary. The original source continues as a parking aisle
in a building passage, way 77470499. The tunnel remains excluded.
The other end of the pair uses the ordinary transverse bank of Section
1367. The other pair uses its other bank and a free end. Its independent
replay passed with the existing method and 1,986 quads.

Keep the successful cap paths. Handle only a unique, same-owner pair
of opposite curb parameters at a single verified physical mouth, with
two available continuous published banks of an unbundled ground road.
Verify the actual incident owner including absorbed sites, the free
scope end, its lack of other incidence, bank direction and exact contact
with both source curbs. Keep ambiguous, interrupted, overlapping or
excluded spans out of this path. Normalize a fork at either end and
either source orientation. No city or Section identifiers select it.

The task graph currently omits road 843 from separator 8. Its logical
junction 1684 is inside the expanded owner. Declare the additional
eligible road inputs before evaluation, check for dependency cycles,
and include the actual consumed road and its source/physical dependencies
in the separator signature. Inspect hydration after a saved Update.
An owner digest alone cannot witness an edit at the far scope end.
Use the published road sampling including any fitted width. Recover
the physical boundary independently at nonunit exaggeration including
zero. Retain the existing transverse cap's direct-incidence guard.

#### Construction

1. Walk the first curb and its road bank to the scope end. Connect the
   endpoints A and B of the final asphalt row on the side beyond the
   road with a grass-only semicircle. Put M = (A+B)/2, D = (B-A)/2
   in XY and choose the perpendicular N of length |D| pointing along
   the outgoing tangent. Use M - D cos(t) + N sin(t) for t from 0 to
   pi, with exact endpoints and the common edge datum. Continue back
   along the opposite bank and the reversed second curb. The probe
   used 12 chords at radius 1 m. Respect spacing and parity by choosing
   the sample count on this private connector. The asphalt profile
   has 15% crossfall and cannot itself be a grass boundary at 10%.
   Do not generate any road cap or tunnel mesh.
2. Connect each endpoint to the nearest visible source vertex on the
   corresponding outer bank. Check cuts for intersections and containment.
   On each arm use the normal to its closing cut, directed toward that
   cut, as the station axis. Split the arm outline at its minimum station.
   Require strictly increasing station on both resulting banks. Both
   ends then reach the same final station. Use median_terminals.graded_cut
   with the two interval counts and terminal_panels with the explicit
   axis. Its usual first-bank chord fails on both arms here. Keep the
   original axis for ordinary terminals. The measured member indices
   were 41 and 95. The arm charts had 1,851 and 5,413 quads.
3. Skip body stations inside the fork. Use the first section beyond
   both cuts and the entire opening. In this example body_sections
   split 2 worked, at 40.55 m. The two cuts, arc, member subchains and
   the section form a 108-edge loop. The layered FixedRimSeparator chart
   gave 1,233 quads. Continue with ordinary body panels and the existing
   reverse terminal. Join only declared cut and sample identities.
   Use one 50,000-cell budget and certify the entire assembled disk,
   its original whole edges, stored geometry and overlap.
4. Reconstruct physical heights after welding. The ordinary projection
   reached 10.0439% after 1,000 iterations. A bounded feasibility step
   on the varying part of rounded_heights solves this case. Keep this
   experiment local to the new shape until independently qualified.

#### Height calculation in the successful probe

Start with the existing plateau extension and two rings. Keep artificial
outlets at crown height and all original fixed vertices unchanged. Let
G be each bilinear corner gradient matrix from slope_projection, and
a_j the norm of its column for a movable vertex j, zero for locked
vertices. With S = sum(a_j) use weight w = 1 / S² when S is positive.
Omit the zero rows from the update and include them in the final check.
For each free vertex accumulate D_j = sum(w S a_j) over incident corners.
This diagonal bounds the weighted quadratic form by Cauchy-Schwarz.

Minimize the weighted half squared distance from each gradient g = G y
to a disk of radius L. The trial used L = max(0.094, f + 0.2 (0.1 - f))
with f the fixed gradient floor, after checking feasibility. Sum
w Gᵀ g (1 - L / |g|) for corners with |g| > L. Subtract this sum divided
by D_j from y_j wherever D_j is positive, then clip to the datum/crown
box and restore all fixed heights. Call the result x. Extrapolate from
x by (k - 1) / (k + 2) times its change from the previous x, starting
at k = 0 with both buffers equal. Clip again and pin the same vertices.
Recompute the full gradient maximum before accepting y. The probe
stopped at 0.0999 or below within a cap of 128 evaluations. Apply the
existing minimum graph spill fill, then retain fixed_grass_heights.reconcile
and the whole-mesh physical and publication checks. Never return an
uncertified iterate. Budget scratch arrays and yield between batches.

#### Measured evidence and next step

Local numerical probes under junction_layout use the trusted saved
plan and phase47_bg8_rims.pkl.gz. The replay strips unrelated geometry.
phase47_armsC.py, phase47_centB.py and phase47_join.py isolate the
panels. phase47_sol.py exercises the height proposal. The 7,032 active
faces reached the trial target after 81 steps in about 0.11 s for the
iteration alone. Filling 0.000001947 m removed the residual depression.
The unchanged reconciliation needed zero projection iterations.

At unit exaggeration the joined first region had 17,550 vertices,
16,697 quads, all 1,704 boundary edges, heights 0 through 0.08 m,
maximum physical and stored slopes 9.965% and 9.959%, and edge ratios
7.777 and 7.776. Both drainage fills were zero. Overlap checks with
the 1,696 road quads passed. This is diagnostic evidence only. Integrate
the dependency and geometry paths, then test reversed ends, ambiguous
or obstructed openings, scope edits, restored inputs, UVs, nonunit and
zero exaggeration, cancellation and both scheduling modes. Check all
neighboring meshes on a fresh city run. Neither full-city timing target
is established by this probe.

### Phase 48. Open handoff implementation and initial replay

The development branch matched buildings_gn at bf4a25613369dad34900379796ed5ff26a0462eb.
[scope_medians.py](../way/street_network/python_backend/scope_medians.py)
implements the two arms and opening from phase 47. The separator task
declares potential unbundled roads with one open scope end. Its signature
selects road digests through the physical owners of the Bundle and the
compound spans of the original dependencies. Road metadata supplies the
accepted longitudinal stations and fitted edge insets even after release
of a mesh. The road task already depends on the Section, path, profile
and clearance peers. The new dependency is downstream of the Bundle plan.

The local phase47_prod48.py 8 harness under junction_layout uses the
same trimmed plan and rim inputs as phase 47. Run it from the isolated
tests directory with OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0.
The first production CompoundBundleBuilder.raw_surface replay included
road 843 in the task dependencies, matched both pavement banks exactly
and generated 18,683 grass quads over both regions in about 7.5 s.
The first region measured 9.963% maximum physical slope and 9.957%
after storage. Overlap checks with the road passed. The harness
substitutes an empty port index at the proven free end. It does not
exercise full scheduling, cache restoration or a city import.

Rerun after the subsequent compound span check, continuation signature
and published drainage check. Add independent regression fixtures for
the cases listed in phase 47 and check Update against fresh output.
Run the Bundle, median, scope, separator and progressive regressions.
Check the overhead of broad potential handoff dependencies on large
networks. No fresh benchmark has been restarted.

### Phase 49. Regression checks for open handoffs

The final phase47_prod48.py 8 replay passed after the three checks above.
Both median regions contributed 18,683 grass quads. The first region
reached 9.963% physical slope and 9.957% stored slope. The combined
overlap check including the service road covered 20,379 quads.

All seven [focused tests](../tests/test_python_street_scope_medians.py)
passed. They cover both orientations, parity refinement, ambiguity,
endpoint and width changes from released road metadata, dependency
selection, physical reconstruction at E0 and E10, cancellation, UVs,
and insufficient space. The tests supply a physical source for the
display runs and simulate ownership and edit digests. A fresh import
and full saved Update remain separate checks.

phase47_graph49.py counted potential road dependencies before removing
duplicates with existing dependencies. Over the saved phase21 components
the upper bounds were 284 edges in Bergamo and 88 in Beijing. This is
a graph size measurement only.

The broader suite spans 34 modules and 164 tests. After 40 passes
the 1 GiB system reserve stopped the first worker. The guarded
phase47_resume49small.py runs only cases without a recorded pass in
phase49_tests*.log under junction_layout. Use this resume mechanism
only against the unchanged source. Inspect the active worker and log
before launching another copy.

The second worker also exited at the memory reserve. The two logs
contain 52 distinct passes, no reported failures and 112 pending cases.
No worker remains active. Resume from tests with OPENBLAS_NUM_THREADS=1
and PYTHONHASHSEED=0 once headroom allows. Keep the 1 GiB reserve.

### Phase 50. Broader suite reached two failure groups

The guarded continuation completed all 112 outstanding tests. Combined
with the first 52 passes, 159 of 164 test methods passed. See
phase49_tests1797850166363721000.log in junction_layout. Three methods
in test_python_street_finite_scope_spurs reported five errors including
subtests. Junction surface 1 rejects an original curb without an explicit
finite lead/core domain. Two test_python_street_wholly_owned_bundle
methods failed assertions about dispatch and original exception identity.
Inspect the numerical source domain and blocking/cooperative dispatch
before deciding whether the defects precede phase 48. No worker remains.
Run both modules independently first. Use fresh logs after source edits.
Full city runs have not restarted.

### Phase 51. Diagnosis of both regression groups

The isolated branch and buildings_gn still share bf4a25613369dad34900379796ed5ff26a0462eb.
The numerical probes ran from the isolated tests folder with one
OpenBLAS thread, PYTHONHASHSEED=0 and the normal 1 GiB reserve.
phase51_repro.py used the working tree. phase51_ref.py imported the
committed numerical package and tests from an in-memory Git archive.
Both reproduced five errors across three finite-scope spur test methods.
This fixture has no Bundle and fails before separator generation.
The committed version passed all five wholly owned Bundle tests. The
working tree failed the two dispatch assertions. No addon or tests
were modified by the diagnostic runs.

#### Finite scope spur at the end of a ground road

The [producer](../way/street_network/python_backend/finite_scope_spurs.py)
uses ScopeCurbLead in two ways. The source height resolver currently
declines this type at the generic lead/core guard. Handle it explicitly
in SourceCurbConditions._source_rule with owner, index and source layout
available. Preserve the guard for unknown types. Validate the single
FiniteScopeSpurPort, its actual wide approach, side, scope incidence,
finite outward stations and current source Path/profile resources.
Use original station coordinates and preserve all XY samples.

* The main layout has a proxy corner between the wide approach and
  the finite cut. For wide first the side is -1 and the lead runs from
  wide_station to cut_station. For wide second the side is +1 and
  the stations reverse. The inner endpoint of the port is opposite
  port.outer_side. Require the exact positional join, equal edge levels
  and stationary physical gradient at the inner endpoint. Give
  _SourceRule the common level at both ends. Use the magnitude of
  wide.physical_gradient(port.wide_station, side) at the wide mouth and
  zero at the cut, in the actual traversal order. The existing quintic
  interpolates the inward derivative on the complete parameter domain.
  The base fixture has stations 21.17147866 and 13.92147866 m,
  a 4.5714% wide-mouth crossfall and a level curb.
* The scope_ground_support footprint has an empty finite_scope_ports
  tuple. Its port lives on the group's physical layout. Both proxy arms
  are that same wide approach. Index 0 is side +1 from 0 to wide_station.
  Index 1 is side -1 in reverse. These original bank fragments need
  SourceOffsetRule with approach=wide, parameters=[start,finish],
  cumulative=[0,curve.length], length=curve.length and the true offset
  wide.offset + side*wide.width/2. This maps the producer's affine station
  parameter exactly and preserves native Route seams and Exact jets.
  Do not assign zero crossfall to the support footprint.

phase51_orient.py substituted these two height rules in memory. All four
finite_scope_spurs tests passed in 8.700 s, including the reflected,
reversed, Exact and edited sources. The trial is a numerical demonstration.
Add provenance guards, negative tests for wrong side, station and owner,
and compare blocking and cooperative updates. Review SOURCE_HEIGHT_POLICY
in ownership.py when integrating. Keep all existing join, publication,
profile and drainage checks.

#### Wholly owned Bundle dispatch

Both scheduler modes now reach CompoundBundleBuilder.build_steps.
The four test patches still intercept the old synchronous build wrapper.
phase51_dispatch.py changed only the patches in memory to target
build_steps and used _python_street_package.prepared_steps('old success')
for the successful return. All five dispatch module tests passed in
3.126 s, including preservation of the original exception object and
propagation of fatal failures. Retain the assertions and the current
production dispatch. Integrate both corrections before starting the
broader suite with fresh logs. No process remains active.

### Phase 52. Integrated finite scope rules and dispatch tests

The isolated branch matched buildings_gn at bf4a2561. The source curb
resolver now distinguishes both ScopeCurbLead uses as described above.
The source height policy is 12-finite-scope-lead. The wholly owned
Bundle tests exercise build_steps with the existing exception assertions.
The two affected modules passed all 11 methods in 14.161 s, recorded
in phase52_1797851697968854200.log. The new tests reject incorrect
owners, sides and stations, verify the stationary endpoint, and compare
task fingerprints, coordinates, quads and UVs between scheduling modes.
Git diff --check passed on the four edited Python files.

Next run junction_layout/phase53_suite.py from the isolated tests folder
with OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0. It uses fresh phase53
logs, includes the open median tests, and resumes only recorded passes
on the same source. No worker is active. After a clean suite run
phase24_serial.py phase53a with the same environment and memory guards.
The focused checks establish no city-wide timing or coverage claim.

### Phase 53. Regression pass and Bergamo separator 14

The fresh phase53_tests1797853033746436600.log records 173 tests
passing in 218.796 s with no errors or failures. The guarded serial
phase53a benchmark started with Bergamo component 7, blocking, 688
Sections. It advanced past separator 8. After 1954.233 s it failed at
separator 14. See phase22_phase53a_bg_7_production_block.json.
The initial atlas failed quad validity and the rounded terminal fallback
reported "Rounded median end is not monotone along both banks".
Inspect the actual cap and both banks in the component 7 replay before
choosing a station axis or split. The serial process exited with status 1.
No cooperative run or Beijing run started. Use a fresh tag for the next
benchmark. This failed elapsed time cannot establish either speed ratio.

### Phase 54. A local quad patch for a median end that turns back

The saved component 7 plan matched the phase21 input hash. In the
isolated checkout at reference bf4a2561 the diagnostic rebuilt physical
junctions 1435, 1713 and 2634. Bundle 14 has one visible pair. Its first
end closes on owner 1435, and its other end follows the published inner
bank of Section 722 between owners 1713 and 2634. Both long banks pass
body_sections. The first terminal also passes the existing strip method.

On the other terminal, project the samples onto the longitudinal unit
vector of the first long bank. The 66 cap intervals change direction at
samples 24, 27 and 53. The projected station drops from 198.01276 to
198.00616 m between samples 24 and 27. The physical outline is valid.
Normals to the cap chord and body cut, both local bank directions and
their average each still give three turns. Keep the actual curb, source
samples and station tolerances intact.

#### Recommended change

* At the failed monotonicity check in median_terminals.terminal_panels,
  allow a single layered chart for an ordinary rounded end. Restrict it
  to the default axis path. Keep explicit-axis scope arms and successful
  monotone strips unchanged. Use a direct conditional or a typed refusal
  so unrelated errors still propagate. The prototype intercepted the
  existing error only for the experiment.
* Use the already selected final_rim, directed left to right. Find each
  endpoint exactly once in its corresponding oriented bank. Take both
  prefixes up to and including those indices. Form the ring from the
  left prefix, final_rim, reversed right prefix and reversed cap with
  the usual _join, dropping the repeated endpoint. Require a simple
  positive-area domain after orienting counterclockwise, even parity,
  bounded sampling and the existing cell limit. Preserve every whole
  external edge. Avoid any new cut through the carriageway.
* Use the existing LayeredQuadChart on this local XY ring at the original
  spacing with quality_iterations=100. Check fixed-gradient feasibility
  and both numerical and stored quad quality. Use the same terminal
  panel interface with the single outer marker cap[:1] and unchanged
  final_rim. The reverse terminal already swaps seam order. Retain the
  50,000-cell total, complete disk/overlap and edge checks, and run the
  existing rounded_heights on the assembled mesh. The seam is internal.
  Do not pin its height to the crown or add a new drainage outlet.
* Test both ends and reversed orientation, translated coordinates, E0,
  E1 and E10, exact seam samples, invalid cuts and preservation of the
  normal strip branch. Keep the Update, cancellation and scheduling
  checks. Run the unpatched production path on the saved plan before
  another fresh city run.

#### Numerical evidence

Under junction_layout, phase54_capture.py 14 saved a trimmed rim snapshot
for diagnostics. phase54_plan.py 14 and phase54_end.py 14 measure the
geometry. phase54_join.py 14 substitutes the proposed end in memory
only. Run from the isolated tests folder with OPENBLAS_NUM_THREADS=1
and PYTHONHASHSEED=0. At E1 the 172-edge terminal produced 1,419 quads
in about 0.067 s with maximum stored ratio 6.088. The assembled median
had 9,332 quads in 15 panels and maximum edge ratios 7.867 in double
precision and 7.861 after storage. Maximum physical and stored slopes
were 8.277% and 8.279%. Both drainage fills were zero. Overlap checks
including the available member and transverse road meshes passed across
18,516 quads. This was an isolated numerical probe. Production integration,
regressions and both full-city speed measurements remain open.

### Phase 55. Integrated local end patch

At reference bf4a2561 the ordinary nonmonotone path in
[median_terminals.py](../way/street_network/python_backend/median_terminals.py)
uses the local patch from phase 54. On the trimmed component 7 replay,
phase54_production55.py 14 used the unpatched BundleProvider entry points.
Blocking and cooperative calls took 9.168 and 8.176 seconds respectively,
including earlier chart attempts. Both produced identical coordinates,
9,332 quads and identical planar UVs. Maximum stored slope was 8.279%
and the physical drainage fill was zero. The 18,516-quad overlap check
passed. These local calls exclude city preparation and scheduling.

The rounded and scope median modules passed 10 tests in 4.586 seconds
in phase52_1797855695498149500.log. The first reversed test fixture
had incorrect winding. Reversing travel requires exchanging banks and
reversing the cap samples as well. The corrected test covers both ends,
translation, whole edges and E0, E1 and E10 height checks. The other
checks cover invalid cuts, explicit-axis rejection and ordinary strips.

Next run junction_layout/phase56_suite.py from the isolated tests folder
with OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0. This starts fresh
logs for the new source. If clean, run phase24_serial.py phase56a with
the same settings and memory guards. No worker remains active.

## Phase 56 regression and fresh Bergamo run

All 175 tests passed in phase56_suite.py. The phase56a blocking run
for Bergamo component 7 (688 Sections) advanced beyond separator 14
and stopped at separator 16 after 1855.55 s with “Partial Bundle curb
continuation has competing Bundle ownership”. See junction_layout/
phase22_phase56a_bg_7_production_block.json. This failed attempt cannot
establish a speedup. The serial runner exited before cooperative mode
or Beijing. Inspect the competing curb claims in a focused replay before
rerunning with a fresh tag. No worker remains active.

## Phase 57. Which side of the road supplies the grass boundary?

The fresh failure at Bergamo separator 16 is reproducible with the saved
component 7 ownership plan. Its input hash excluding the UUID matches the
phase21 capture. The numerical replay rebuilt the five adjacent junction
products and inspected both ends of the single visible pair of runs.
The development and reference branches were both at bf4a2561. These
are design measurements, not timings or acceptance of a new provider.

### A different Bundle on the far side of the road

At the free end of Section 1426, the opposite member (805) arrives at
junction 1609. Its exposed curb leads to the start of 804, which belongs
to Bundle 15. The existing Section-wide exclusion in bundle_partial_caps
rejects the walk before determining which bank is used. But 15 uses the
inner half-profile edge at q = −1, adjoining the curb toward 801. The
curb from 805 reaches the outer edge at q = +1 at the datum. These are
disjoint edges. The road remains wholly owned by its original provider.

The existing finite free plane intersects that outside bank once. The last
inside vertex is 0.051 m from the plane on a 0.311 m crossing chord.
The grass needs two whole road edges spanning 0.563 m, leaving 32 edges
before the next physical junction. Both edges match the published road
exactly. No new sample, encounter with the next junction, added pavement
or change to the original half profile is required.

A safe exception would apply only to a bounded original walk stopped by
a physical junction, with the opposite end genuinely free in the network.
Require one distinct foreign owner of the actual lateral member, an
ordinary separated road with matching half profile, the opposite bank
from that owner's median, and a unique verified curb leading to it. Check
the orientation in the source coordinates, including reversed traversal.
Admit a strict prefix of this published bank, ending before the next
junction. Reject own or ambiguous ownership, interior roads, union or
consumed spans, unsupported clearances, cuts or additional mouths.
Keep the existing successful unowned terminal rules first.

The task already depends on the path, profile and road of 804 and the
two layouts. Include foreign membership and eligibility in the signature
if consulted. A projected profile digest alone does not identify a
Bundle. Use road metadata, including actual stations, after mesh release.
Check the materialized edge identity when available. Preserve E0 and E10
physical reconstruction and existing fixed-rim height reconciliation.

### Opposite end of the same pair

The longer member reaches 1625 via 874. The shorter one reaches 1610
via 805. The two exposed corner chains lead to different Sections (824
and 806). Neither chain crosses the opposing mouth plane, so the existing
staggered cap cannot close the median. Both roads meet at 1647. Walking
them all the way around would enclose 3,697.36 m², including the block
beyond the paired carriageways. That measurement is a footprint only.

An alternative stops the grass at the last full cross-section of the
shorter member. Its inward half-plane cuts the longer member's published
inner boundary once, inside the existing continuous curb at owner 2855.
Vertex 75 is 0.127 m inside on a 0.498 m chord. A grass-only connector
of 14.19 m closes the 495.03 m² paired extent. This leaves 92 m of
unpaired carriageway beyond the connector, measured end to end. Both
original pavements, all memberships and the longer half profile remain
intact. No new road endpoint or source junction is introduced.

The local construction in junction_layout/phase57_clip.py used the
observed separated mode for 15 and the existing region and reconciliation
routines. All 330 rim edges matched, with 1,250 direct quads, a maximum
stored edge ratio of 7.397, a maximum stored physical slope of 9.941%
and zero drainage fill. Overlap checks with the local roads and junctions
covered 26,435 quads at both precisions. This did not include a complete
neighboring separator or whole-network validation. The plot is reproducible
from phase57_plot.py using the same numerical witnesses.

### Next implementation and qualification

Start with the outside-bank proof, which is common to both footprints.
In bundle_partial_caps.build retain the ownership error except for the
proved one-road outer-bank prefix. Check membership in the two complete
lateral source paths, using signed side (1 for role 0 or −1 for role 1)
times traversal direction. The borrowed coordinate must have the opposite
sign and be at the datum. The current two member ends must identify the
same requesting Bundle. Require an unambiguous original physical incidence
and the actual published edge chain. Do not rely on a nearest-edge test
or a list of example IDs. RoadSpan without terrain stations cannot prove
a separated continuous bank. Forbid a fallback into another junction.
Record the owner, signed coordinate and consumed edge count. Include
membership changes in the local Update signature. Rerun the rejection
cases for same-side, clipped, cyclic, merged, missing and ambiguous inputs.

For option A, leave existing successful caps first. Only the distinct
outgoing roads case after the staggered curb test can request a cut on
the actual opposite run. Require the original two complete members,
authored external termini at distinct physical junctions, no intervening
break, and one unambiguous cut. Use the existing inside_vertex test
on the ordered opposite rim toward the proposed end. Recheck that the
connector points out of the pavement on both banks, that the whole paired
rim is simple, and that neither member runs back across the plane.
Keep source paths and original endpoints for identity and disjointness
checks. Crop only a local copy of the grass rim and evaluate parity on
that copy. Do not shorten any road, junction, shared cap or cached run.
Store the original crossing index, orientation and numerical proof in the
cap record. Use the same restriction when reconstructing physical inputs
in rounded_medians and finite_free_heights, including after mesh release.
For option B a separate decision on an explicit two-road continuation
and additional dependency closure at the far owner would be required.

For either option, compare true production blocking and cooperative paths,
E0, E1, E10, stored quality and slopes, drainage, UVs and overlaps.
Exercise edits that move the plane, reverse orientation and remove
eligibility. Run remaining component separators (17, 19, 20) locally
before waiting for the next fresh city rerun. No worker remains active.

## Phase 58. Production provider for paired grass extents

Implemented the outside-bank check and option A in the isolated checkout
at bf4a2561. Option A is a working assumption pending explicit preference.
The requested continuation must reach a distinct Bundle's outside bank,
follow a strict prefix of published rows and stop before another physical
junction. Ownership enters the local separator signature. The original
curb-only staggered cap takes priority over an opposite-run cut. A unique
cut applies only to local copies of the grass banks, with parity computed
after trimming. The finite height reconciliation replays this restriction
at physical scale. No additional pavement, new source ends or changed
profiles are required.

The guarded phase57_production58.py 16 replay used the saved local
junction rims and the previously checked separated mode for 15. Production
blocking and cooperative builds matched exactly in XYZ, quads and UVMap.
The result used two outside edges and vertex 75 on the long bank, with
1,250 quads, maximum edge ratio 7.397 and stored slope 9.941%.
The 27 focused tests passed in 191.006 s, including the previous finite
free E0/E10 fixture. A final simple-loop check and signature adjustment
landed during the test run. The local production replay passed again.

Next run phase59_suite.py with the existing isolated tests environment
and fresh logs. Check separator 16 at E0/E10 with real owner hydration,
Update and overlap validation, and replay the remaining separators before
the fresh city runs. No new whole-city speed measurement yet. No active
worker remains.

## Phase 59. Broader suite and remaining Bergamo separators

The fresh phase59_suite.py run passed 178/178 with no errors or failures
(log phase59_tests1797863426247217300.log). The local replay under
junction_layout/phase57_replay59.py 17 rebuilt owner 1625 and returned
no separate grass in either mode. phase57_coverage59.py 17 verified both
complete spans (823 at 8.429 m and 813 at 33.036 m) belong to 1625.

The same guarded numerical harness with argument 19 rebuilt eight local
junction owners including 2998 and obtained a separated plan. Blocking
generation failed at CompoundBundleBuilder.regions with unequal visible
runs. WhollyOwnedBundleDomain requires single Sections but this pair
has one and six. This is a focused failure, not a fresh city benchmark.
Check run counts, original incidences, ownership and any join tasks
before designing a partition. Run from the isolated tests directory with
OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0. Cache the eight surfaces
for focused study if helpful. Bundle 20 and the additional 16 checks
remain pending. No worker is active.

## Phase 60. Opposed traversal and a densely sampled median bank

This is design evidence in the isolated checkout at bf4a2561. No product
code changed in this phase. The following two changes are needed together.
The phase59 failure is reproducible with the unmodified component 7
network. There are no adjoining separator tasks for Bundle 19.

### Pair the original ends before computing profiles

The independent dominant-coordinate direction test in way/item/bundle.py
can point two neighboring Streets in opposite directions near a diagonal.
Street 1296 has chord (80.28, −113.37) m. Street 2989 has chord
(−69.86, 66.38) m. Both were classified as reversed. The normalized dot
product of the two supplied traversal directions is −0.981. This makes
the second half profile rise at its outside curb. Its four outside side
roads then split the inferred inner bank into five visible runs opposite
one. Pairing those five fragments by distance would follow the wrong
physical edge. The ownership of the consumed Section 1499 is correct.

The original terminal incidences give a stronger test. Neither declared
end pair shares a transverse Section. The two opposite pairs each have
one distinct direct unbundled crossroad, 1405 and 1403, between explicit
original junctions. Reversing the second path (reverse its visits and
invert all traversal booleans) gives one unique positive left-to-right
order under bundle_scope._common_fibres. Reversing only the first fails.
The corrected common axial interval is 95.907 m with a minimum centerline
gap of 6.471 m. The transverse control polylines span 44.43 and 26.79 m.

Recommended implementation:

* Derive a local numerical Network before provider tasks and source
  fingerprints in PythonMeshBackend.prepare_steps. Keep the saved source
  controls, authored Street direction, IDs, section membership, original
  serialized input, widths and rises intact. Never change the incoming
  object or the benchmark captures. Use dataclasses.replace. All providers
  including profiles, footprints, plan, carriageways and separators need
  the same derived traversal. Correcting only the separator is too late.
  Report the derivation and source IDs. Check projected Update signatures
  and first Update after reopening. Recompute from the source each time.
* Only consider two complete, unscoped lateral members without interior
  inventory, with opposed traversal chords and four distinct original
  terminal junctions. Check continuity throughout both visits. Require
  neither declared pair to have a direct connecting Section and both
  crossed pairs to have exactly one each. Check both ends of each such
  road by identity, not proximity. Reject repeated, ambiguous, excluded,
  owned or clipped transverse roads. Require a unique one-member reversal
  with strict finite common fibres and positive lateral gap. Require its
  longitudinal overlap to exceed **both** crossroad control lengths.
  This last guard distinguishes a long divided corridor from an enclosure
  whose purported transverse roads are longer than its shared run.
  Leave all other inputs on their existing path. Do not select by city,
  ID, global axis, number of side roads or sample density.
* phase60_shape.py inspected all 20 Bergamo and 44 Beijing Bundles. Only
  Bergamo 19 and 20 had opposed chords or a full crossed pair. For 20,
  overlap is only 15.85 m, minimum lateral gap 24.08 m and the cross
  roads measure 36.82 and 37.60 m. Preserve the existing junction 1579
  and verify it explicitly. Test both orderings, rotations, reflections,
  reversed original source directions, unmatched and repeated crossroads,
  short enclosures, centerline contact, unchanged inputs and idempotence.

### Grade only the difficult body panel

The 28-Section local experiment phase60_reduced.py 19 retained the 11
incident junctions and six Section connections, then rebuilt the network
with only the second traversal reversed. The same six neighboring
compound groups resulted. It reached a single run on each side and two
ordinary transverse caps at the original 1405 and 1403 banks. The initial
mesh still failed. The saved ring is simple, encloses 591.30 m² and has
1,422 edges, including longitudinal banks of 172 and 918 intervals. The
shortest published chord is 3.52 mm. Preserve every one of these edges.

phase60_probe.py found both existing median terminals and the first three
body panels acceptable. Only the last body panel failed all existing
charts. It has 23 intervals opposite 461. In rounded_medians.build_rounded
keep the ordinary body construction when successful. For a typed
SeparatorChartUnavailable use the following bounded local fallback.
Do not catch fatal errors, drop any banks or suppress existing checks.

1. Keep both existing end cuts and all published bank samples. Project
   both ordered banks onto the same first-bank axis used by body_sections.
   From the coarser bank take every third interval endpoint strictly
   inside this panel. Find the opposite original bank sample nearest in
   axial station within the same panel, using monotone search. Require
   forward progress and ordered disjoint station intervals. Retain the
   original left/right order for construction. Bound panel count, total
   cells and attempts. Avoid an unbounded retry of the full chart search.
2. Use median_terminals.graded_cut between anchors. Choose interval parity
   relative to the original front cut (i+j plus initial cap interval
   count modulo two). Both test caps have even parity, but this is not
   universal. Do not change the final cut. Assemble each subring via
   _join, orient CCW, require even size and a valid simple region.
3. Use LayeredQuadChart at ordinary spacing with quality_iterations=100,
   require_quality=False only to allow the existing bounded _correct
   after a failed _qualified check. Require _qualified at both precisions
   before accepting. Yield the same front, back, mesh triples used by
   terminal_panels. Retain seam welding, 50,000 cell cap, rounded_heights,
   stored slope and drainage checks and certify_panels on the complete disk.
   Retain cooperative checkpoints, physical E0/E10 reconstruction and UVs.
   Do not use the scaled display as a source of physical heights.

The phase60_design.py last trial in junction_layout preserves ordinary
successful charts and changes only the failed panel. The eight subpanels
use 1,359 quads. The full assembly of 34 panels passed with 8,056 quads,
7.8341 maximum stored edge ratio, 9.975% maximum stored physical slope
and zero drainage fill. About 4.52 s for this isolated design trial
excludes planning, original failed attempts and production dispatch.
Trying short panels on **all** body segments failed grading at the
first one. Keep the previous successful branch. phase60_small.py also
qualified the isolated last panel with two- and one-interval steps.
Any optimization to avoid expensive doomed attempts needs a measured
eligibility guard and matched comparisons.

### Resume

The diagnostic scripts in artifacts/streets/junction_layout run with
OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0 from the isolated tests
directory. phase60_capture.py 19 uses the trusted local numerical plan
and stores the eight local rims. phase60_inspect2.py 19 reads them.
phase60_reduced.py 19 uses an explicit reversal for design only. Use
sn=local(False) instead for production verification and require the
complete preparation to succeed, since this diagnostic catches failures
to retrieve geometry. Test the final integrated solver against fresh
unmodified inputs, including the main component and unaffected Bundle 20.
Additional Bundle 16 checks, broad regressions and full speed comparisons
are outstanding. No worker remains active.
## Phase 61. Integrated alignment and local median fallback

Implemented phase 60 in bundle_scope.aligned_network, backend.prepare_steps,
median_terminals.graded_body_panels and rounded_medians. Derivation precedes
task signatures and is reported in timings.bundle_alignments. Normal charts
remain first choice. Only SeparatorChartUnavailable triggers subdivision.
Progressive execution now yields between panels and forwards region steps.

phase60_survey61.py derived only Bergamo 19 across 20 Bergamo and 44 Beijing
Bundles. No further changes on reapplication. The initial local 28-Section
case reached overlap validation but omitted junction 3005 between 1503 and
1402. phase60_wide61.py 19 closes the sample under shared junctions and
Section connections (31 Sections, 13 junctions, 7 connections). Using original
traversals it passed overlap checks, with 8,056 median quads, UVMap, maximum
physical slope 9.9712%, edge ratio 7.834 and zero tasks rebuilt on unchanged
Update. The 78.198 s script clock includes diagnostic setup, not a benchmark.
That process loaded the solver before the final cooperative yield refactor.
After that refactor six tests in test_python_street_median_alignment and
test_python_street_rounded_medians passed. Next rerun wide61 with blocking
and cooperative paths and compare geometry, UVs and metadata including
stored slope and drainage. Check cold Update, E0/E10, 16 and 20, broader
regressions and full component/city runs. No speed claim. No active workers.
## Phase 62. Regression checks after the cooperative changes

At bf4a2561 with the isolated working changes, phase60_suite62.py started
from zero and passed 181/181 (phase62_tests1797866118052623000.log).
phase60_par62.py 19 compared all 38 mesh products on the 31-Section sample.
XYZ, quads, named UV buffers and separator metadata matched across blocking,
cooperative and restored-manifest runs. A repeated Update rebuilt nothing.
This is numerical manifest restoration, not Blender scene reopening.
phase60_scale62.py 19 checked E0 and E10. Both retained identical median XY,
quads and UVMap, 8,056 quads, zero drainage fill and stored physical slope
below 0.09975. phase57_replay59.py 20 rebuilt owner 1579 with 9,630 quads.
Neither schedule generated extra grass. phase57_coverage59.py 20 confirmed
full ownership of 44.472 m and 17.480 m. These concurrent local checks are
not speed measurements. The next fresh blocking run uses phase22_fresh.py
bg 7 block production phase62a. Retain the same code for matched runs.
The fresh run completed successfully. phase22_phase62a_bg_7_production_block.json
records 688 Sections, 853 parts, 675.48 MiB peak working set and zero rebuilt
tasks on unchanged Update. Fresh 1989.400 s, surfaces 1528.267 s, planning
382.288 s, grass 0.002 s, combined 1910.557 s. Surface 27 alone took
734.618 s (longitudinal recovery rejected for no visibility kernel).
318 took 189.12 s without a recorded rejection and 23 took 186.17 s
(compact fan exceeded layer budget). Together about 72.6% of surface time.
Rejection messages do not time the failed branch separately. Separate
successful and rejected costs before choosing decomposition and early
rejection. Investigate planning independently. No complete comparison yet.
No active process. Remaining work includes matched schedules and references,
other components, Beijing, synthetic benchmarks and Bundle 16 checks.

## Phase 63. Where Bergamo spends time before accepting a mesh

**Design experiments only.** The checkout and reference both point to
bf4a25613369dad34900379796ed5ff26a0462eb, with the existing isolated street
edits. Phase 62 remains the serial, fresh production measurement. These
component 7 diagnostics share a machine and run with instrumentation.
They use a prepared plan or its prerequisites. They do not measure an
end-to-end import or establish the tenfold target.

Run numerical scripts from the isolated checkout's tests directory using
the same Python as phase 62, -B -s -u, OPENBLAS_NUM_THREADS=1 and
PYTHONHASHSEED=0. All research files below live in the local
`artifacts/streets/junction_layout` directory. They use trusted local
inputs, a one GiB available memory reserve and a scoped performance request.
Use fresh output names for another trace. The phase 23 script took a
fresh plan with arguments `bg 7 block production phase63`. Surface probes
use this plan, check the network input hash and apply the Bundle alignment.
Compare pavement XYZ and face array hashes to the fresh phase 62a production
report. Matching those arrays alone does not establish UV, Update or
cooperative parity.

### Planning and the exposed curb test

In the plan trace, 3,071 stack observations covered compound planning.
86.7% included the source cycle search, 51.4% included region construction,
34.9% included a cyclic root audit, 9.0% included strip certification and
8.5% included contact seeds. These percentages overlap.

`phase63_audit.py` ran a second calculation alongside the ordinary one
and asserted identical source interval IDs, fractions and rejection
decisions. All 3,616 comparisons passed, including 3,128 early rejections.
After normal construction all 75 groups matched the first plan in members,
loop counts, spans and exact XY. The script always returned the existing
decision. The comparison covered the following costs.

| Work in this instrumented run | Seconds |
|---|---:|
| Ordinary grouped splitting, intervals and curb test | 146.11 |
| Source-only splitting and curb test | 19.55 |
| Avoidable work on declined candidates, estimated | 121.58 |
| Extra work on candidates needing the full check, estimated | 1.85 |

These nested timings exclude part of the assembly and input preparation.
The shadow run repeated work and took 661.17 s. A recorded count of 2,930
repeated geometric signatures is exploratory. The key omits information
needed to reuse an audit decision safely.

**Design.** Only for the cyclic root audit in
[cyclic_root_support.py](../way/street_network/python_backend/cyclic_root_support.py),
provide the original candidate region to the grouped split path. Keep
the original sorting, eligibility, bounds, sweep, self-intersection and
pair budget checks. Share the pair arrays with the ordinary split.
Require an upper bound of edges + 2 times valid pairs + 4 times collinear
pairs at most 20,000 before attempting the shortcut. Use the existing
scalar collinear arithmetic in original pair and orientation order. Only
accumulate cuts incident to the source region, form the same intervals
on its edge slice and restore the global edge indices. Run the existing
weighted curb test with all owners and both tolerances. An unambiguous
loss can decline that speculative corner. Otherwise run the complete
ordinary path. Never accept a physical corner from this test. Preserve
custom budgets, scalar fallback, validation errors and cancellation.
Keep the cap checks on holes. Afterwards the hole test can be done once
per loop before iterating spans. Check exact source slices, collinear
edges in both directions, holes, ambiguous boundaries, unsupported sizes,
budget fallback and matched full plans.

### Elongated single intersections

Surface 23 has one 836-edge exterior, three incoming widths of 3.5, 3.5
and 14 m, and spans about 76 by 14 m along the principal axes. The prior
plan trace (`phase63_prevB.py old 23`) reproduced phase 62a geometry.
The fan declined, the radial fit failed, then the longitudinal construction
accepted four mapped and four radial blocks. None of its expensive
individual block repairs survived. Time was 286 s under instrumentation,
including about 230 s in longitudinal recovery. On the freshly captured
plan, `phase63_direct23.py` skipped those local repairs. Applying the
sparse budget to the final correction also failed. Keeping the full
assembled fit passed in about 6.7 s with the same XYZ and faces, 4,179
quads, maximum edge ratio 7.336, minimum corner sine 0.0749 and maximum
physical slope 9.839%.

**Design.** Keep the compact fan first. If it declines on a certified,
complete single exterior with an ordinary source prefix, no native
prefix, no claims, full ports and a principal span at least four times
its width, try the longitudinal construction without individual fixed-rim
repairs. Keep positive radial failures available for full assembly.
Do not turn off `_repairable_leaf`. Keep the full assembled correction,
`_finish_steps` and all surface checks. Use a candidate-local option,
with the normal route intact on rejection. In the non-native prefix
survey (`phase63_gates.py`) only 23 met both the elongated and fan
criteria. Another elongated prefix, 2581, already uses longitudinal cuts.

### Multi-junction exterior with a certified source union

In the fresh-plan production trace (`phase63_traceC.py new 27 318`),
owner 27 combines three original intersections, two consumed Sections,
seven approaches and a single 2,540-edge physical exterior. The first
longitudinal trial declined after 1.04 s with no visibility kernel.
Two later fixed-rim partitions spent 70.24 and 73.27 s respectively,
also failing for lack of a kernel. Source-normal cuts alone took 199.19 s
to build 27,183 quads and failed the 65.08 s assembled correction.

The accepted [source and reflex cuts](../way/street_network/python_backend/source_reflex_atlas.py)
combine original road normals with the bisectors of concave curb turns.
Of 573.15 s building these blocks, 563.17 s went to 25 discarded local
repair attempts. Only five of 30 blocks offered to the repair function
used its output. The other blocks could use the radial construction.
Skipping every local repair produced a different 22,698-quad mesh in a
separate test. Keep inexpensive repairs.

`phase63_seeds.py` inspected the unmodified positive block grids.
`phase63_trace_mixed.py fast 27` instead tried just the combined layout,
prechecking each mapped grid before any iterative cell repairs. It kept
the same five locally repaired blocks and all 48 final blocks matched.
The ordinary instrumented path took 1,189.30 s including the rejected
longitudinal candidate. The single experimental attempt took 223.27 s
under different load. Its layout took 9.23 s, the complete assembled
correction 63.48 s and the height and publication stage 149.76 s.
The input to the assembled correction had 21,495 quads. The final
21,647 quads and XYZ matched both the production trace and phase 62a
exactly. Only attempt history and policy metadata differed. Maximum
edge ratio 7.914, minimum corner sine 0.03320, maximum physical slope
9.7025% and stored slope 9.7434%. No visual or UV comparison in this probe.

**Design.** For compact mode try one additional candidate after a
declined longitudinal policy on a certified, fully profiled single
exterior with actual claims, a source union and no hole. Reuse the
longitudinal aspect test, full source proof and source/reflex eligibility.
The survey in `phase63_union.py` selected just one of 12 filled compounds
with claims in this plan. No place names or IDs belong in dispatch.
Add a cooperative build path to the combined construction. Pass a local
collar budget only to this trial. For each mapped seed use the existing
double and stored shape cost and sparse defect test. Require at most
min(16, 5% of the grid rounded down) defective cells, no cell cost over
2, and at most 64 admitted defects across the candidate. A cost of 2
permits attempting a repair, never publishing an out-of-spec cell.
Use the normal full repair of those cells. On a declined seed continue
to the next mapping or radial alternative. Keep all normal assembled
correction, height, ownership, slope and publication checks. Keep the
existing unrestricted route on failure. Preserve original-width errors
outside speculative rejection handling and keep candidate state local.
Use the supplied trial budget for metadata. No runtime patching.

**Separate opportunity.** The first height pass exhausted its 1,000
iterations at 0.10112448 slope. Coupled recovery reported zero planar
iterations and matching failed projection statistics before the strict
feasible retry. Test for an identical solve before reusing its last
candidate. Require the exact XYZ, quads, seams, fixed mask, solver
options, initial floors on free vertices, target and bounds. Compare the
two input buffers and results directly in a diagnostic first. A reused
failure would still go through every coupled feasibility and spill check.
Do not reuse across a changed chart, active directional constraints,
raised floors or a publication target. The current trace alone proves
no equivalence of arbitrary repeated solves.

### Original corridor with multiple islands

Owner 318 has ten members, twelve consumed Sections and two islands.
The production trace took 312.27 s. Its first original corridor was
correct. The initial 22,299-quad fit failed after 15.79 s. The two
[energy retries](../way/street_network/python_backend/source_cycle_atlas.py)
took 60.80 and 108.61 s including their corrections. Both failed. The
existing fixed-rim repair then succeeded on the first rejected mesh.
Height and publication work took 107.63 s, including 60.79 s spent
qualifying the stored coordinates.

In `phase63_islands.py` a repair of the raw assembly failed after about
55 s. After the first ordinary correction two conflicting boundary
vertices touched only three faces. Applying the same fixed-rim repair
immediately then took about 5 s and 34 iterations. The experiment took
216.50 s including the raw failure, diagnostic capture and loading. Final
pavement (22,311 quads) and grass (4,597 quads) both matched the fresh
phase 62a XYZ and face hashes. Pavement metadata matched the production
trace exactly. Physical and stored slopes were 15.024% and 15.075% under
the existing 17.6% limit for this input. The maximum incoming crossfall
was 16%. The grass was level. A diagnostic file named
`phase63_raw318.pkl.gz` was subsequently overwritten during another
correction call in this experiment. Use the script to recapture the
initial state if needed. The script uses temporary overrides only.

**Design.** Keep measured pool admission, complete width checks and
the longest original corridor first. Where the source-corridor policy
already has hole bridges and at least two genuine physical holes, try
the existing bounded fixed-rim repair on the first failed assembled
pavement candidate before the two energy retries. Only a typed grading
failure with a positive candidate and actual conflicting fixed edges
qualifies. Propagating the eight-to-one edge bound across the existing
faces gives a reason to try adding local quads. This test cannot prove
that a different topology would fail. Retain the full energy search
and ordinary downstream recovery on rejection. Keep the candidate
speculative through island attachment, source coverage, final grades,
drainage, publication and ownership. No shortcut on raw assemblies or
grass. No change to corridor selection, slope limits or island contours.

### Handoff

Implement each change separately in the isolated checkout. Start with
the source-only rejection test and the two single-exterior candidates,
then the measured pool ordering. For each, check an accepted and a
declined input, alternate scheduling and cancellation. Compare full
surface, grass, seam and UV data, cold and edited Update, exaggeration
0, 1 and 10, memory and elapsed cost including failed work. Keep changed
diagnostics separate from changed geometry. Repeat serial fresh runs
on matched Beijing, Bergamo and synthetic cases. The timings above do
not establish full-network speedups. Height work, overall quad reduction,
Bundle 16 and the matched end-to-end comparisons remain open.
Both production traces and all diagnostic workers have exited.

## Phase 64. Integrated early rejection and layout selection

The isolated streets_development checkout was synchronized with buildings_gn
at bf4a25613369dad34900379796ed5ff26a0462eb. Local edits were preserved.
The source-only curb witness now runs inside the existing grouped split,
after validation and within the original interval bound. A positive
witness discards only the proposed corner. The full split still runs
on uncertainty. The same collinear calculations handle both directions.

The compact product path now offers three additional constructions.
The ordinary search remains available on failure of the complete product.
Selection uses geometry, profile and coverage information. The identifiers
below identify test cases only. An updated compound surface signature
invalidates previously saved compound surface products once on Update.

| Bergamo owner | Selected policy | Pavement quads | Grass quads | Diagnostic seconds |
|---|---|---:|---:|---:|
| 23 | assembled_longitudinal_steps | 4,179 | 0 | 8.62 |
| 27 | mixed_source_steps | 21,647 | 0 | 195.69 |
| 318 | first_corridor_steps | 22,311 | 4,597 | 148.89 |

The local script `phase63_integrated64.py` ran from the isolated tests
directory with arguments `23 27` and `318`. Each call used the phase 63
plan and production surface dispatch. All four XYZ arrays, face arrays
and named UV arrays from planar mapping matched phase 62a hashes exactly.
The first two calls include rejected fan and longitudinal work respectively.
At 27 the preflight allowed six local repairs. At 318 the first corridor
let the existing partitioner repair conflicting edges after the first
assembled fit. No slope or mesh quality thresholds changed.

These probes ran concurrently with other work. They exclude upstream
preparation, Blender publication and scene editing. The surface signature
change came after the probes started. It affects incremental invalidation,
outside those direct surface calls. No fresh full-import factor follows
from the table.

Fresh planning with `phase23_plan.py bg 7 block production phase64`
took 381.297 s under concurrent load. `phase63_compare64.py` verified
all 75 groups and 96 loops against phase 63, including members, claims,
spans and bitwise XY. The serial phase 62a plan took 382.288 s. A
planning speedup remains unproven. The focused suite passed 82 tests.
Use `python -B -s -m unittest` in the isolated tests directory with
the following modules.

```text
test_python_street_grouped_regions
test_python_street_cyclic_root_support
test_python_street_regions
test_python_street_region_pairs
test_python_street_direct_quad_layout
test_python_street_source_reflex_atlas
test_python_street_compact_quad_charts
test_python_street_source_reflex_recovery
test_python_street_source_pool_atlas
test_python_street_source_cycle_atlas
test_python_street_source_pool_budget
test_python_street_compound_chart_recovery
test_python_street_partial_bundle_cache
test_python_street_progressive_dispatch
test_python_street_progressive
```

All workers exited. Next run the phase 22 harness serially with new
tags, starting with `phase22_fresh.py bg 7 block production phase65a`
and `phase22_fresh.py bg 7 coop production phase65a`. Keep the memory
guard, compare parts to phase 62a separately from policy diagnostics,
and verify both execution modes. Continue matched Beijing, Bergamo and
synthetic measurements, changed Update, exaggeration and full quality
checks. The tenfold objective and quad reduction remain open. The
repeated height projection idea in phase 63 remains unimplemented.

## Phase 65. Local height projection and direct junction construction

See the [junction construction study](STREETS_JUNCTION_CONSTRUCTION_STUDY.md)
for the measured cost of owners 27, 318 and 23, a projection strategy
that matched all three reference surfaces and a faster experimental
layout with measurable local differences. Start with the projection
changes. Keep the alternative layout experimental pending visual
and geometric qualification. The Phase 64 production code is unchanged.

## Phase 66. Integrated local height projection

The isolated `streets_development` checkout and `buildings_gn` were at
`bf4a25613369dad34900379796ed5ff26a0462eb` with the existing local street
work preserved. This phase implements section 1 of the
[junction construction study](STREETS_JUNCTION_CONSTRUCTION_STUDY.md).
The faster experimental planar layout and alternative height targets
remain outside production.

[Sparse projection](../way/street_network/python_backend/sparse_projection.py)
now certifies consecutive groups of sweeps, including the directional
constraints in [height slabs](../way/street_network/python_backend/height_slabs.py).
The local sweep works on private corner, slab and height-box corrections.
A failed certificate retries from the last certified state with more
rows. The original slab corrections remain untouched. Small slab-free
meshes retain a single group and the 96-row limit. Larger trials use
at most 1,536 rows and 4,096 affected faces, a maximum of 32 attempts
and a total sweep budget of three times the original iteration limit.
The solver reserves additional space for the trial and yields between
sweeps and inside large row batches. A declined trial starts the dense
path from the original mesh.

[The slope solver](../way/street_network/python_backend/slope_projection.py)
performs the same final whole-mesh checks and raises the same bounded
iteration failure with its last candidate. [Compound surfaces](../way/street_network/python_backend/compound_surfaces.py)
can reuse the first slab-free projection or its bounded failure in
the immediate coupled retry with identical geometry, fixed mask,
solver settings, limits and datum floors. The original feasibility
retry and all drainage and join checks still apply. The reuse is local
to the call. It does not survive an edit or require an Update key change.

### Measured results on the Phase 64 Bergamo plan

| Owner | Previous surface | Current surface | Previous projection | Current projection | Quads |
|---|---:|---:|---:|---:|---:|
| 27 | 121.499 s | 51.222 s | 75.400 s | 2.948 s | 21,647 |
| 318 | 98.909 s | 47.303 s | 49.149 s | 3.331 s | 22,311 plus 4,597 grass |
| 23 | 5.877 s | 5.172 s | 0.068 s | 0.042 s | 4,179 |
| Total | 226.285 s | 103.697 s | 124.617 s | 6.321 s | |

One fresh surface call per owner included the internal failed work.
The calls for 27 and 318 each avoided one repeated projection. All
four products matched the Phase 62a hashes for XYZ, quads and named
planar UV arrays. The comparison uses the instrumented Phase 65
baseline with its capture overhead. Timings vary with machine load.
The combined 2.18× surface speedup excludes upstream planning and
Blender publication. Planar correction alone still took 33.70 s at 27.

The separate projection replay disabled the dense fallback and matched
all 22 captured outputs, including reports, iteration counts and the
three exhausted attempts at 27. The replay and surface timings differ
because the replay exercises each repeated call independently.

### Verification and next measurements

Use the isolated checkout's tests directory, Python `-B -s -u`,
`OPENBLAS_NUM_THREADS=1` and `PYTHONHASHSEED=0`. The two local probes
under `artifacts/streets/junction_layout` used the same trusted inputs
as Phase 65 and the 1 GiB available memory guard.

- `phase66_replay.py 27 318 23` tests individual projections.
- `phase66_live.py production 23 27 318` uses production dispatch.
  Use a fresh tag in place of `production` when repeating it.

The following modules passed 80 tests together. One additional test of
the feasibility retry after reusing an exhausted projection passed
separately. Run with `python -B -s -m unittest`.

```text
test_python_street_sparse_projection
test_python_street_height_projection
test_python_street_height_slabs
test_python_street_cyclic_projection_recovery
test_python_street_directional_entrances
test_python_street_drainage
test_python_street_entrance_slopes
test_python_street_publication_entrances
test_python_street_deferred_drainage
test_python_street_progressive_dispatch
test_python_street_progressive
```

Next run the matched fresh planning and surface harnesses from Phase 64
with fresh tags on both cities, including blocking and progressive
parity, edited Update, Blender's NumPy build and memory measurements.
Keep the full tenfold targets separate from this local improvement.
No conclusions about reduced quad counts follow from an unchanged mesh.

## Phase 67. Fresh city measurements after local projection

The Phase 66 working tree on streets_development was aligned with
buildings_gn at bf4a2561. No backend changes were made in this phase.
The numerical inputs match both Phase 21 inventory digests. Measurements
include rejected work inside completed tasks. Fresh time includes other
network tasks and checks. It excludes OSM parsing and Blender scene
publication. Cooperative mode exercises the progressive task scheduler
without Blender UI delays. Times below are single runs in seconds.

| Successful inputs | Schedule | Surface | Planning | Grass | Combined | Fresh | Peak process MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Beijing 10/10 | blocking | 216.377 | 63.291 | 0.004 | 279.672 | 724.469 | 1270 |
| Beijing 10/10 | cooperative | 223.291 | 59.060 | 0.004 | 282.356 | 658.615 | 1302 |
| Bergamo 34/35 | blocking | 589.784 | 338.774 | 0.004 | 928.561 | 1066.457 | 656 |
| Bergamo 34/35 | cooperative | 748.891 | 365.448 | 0.004 | 1114.343 | 1245.951 | 676 |

Across each matched pair the part records including XYZ, faces and named
UV hashes, input hashes, surface task order and attempt diagnostics agreed.
Unchanged Update rebuilt nothing. Beijing covered 1,091 Sections, 512
surface tasks, 1,484 products and 2,825,510 quads. NumPy warned about a
poorly conditioned polynomial fit on component 1 in both runs. Bergamo's
successful subset covered 930 Sections, 451 surface tasks, 1,149 products
and 1,605,649 quads. Neither the totals nor the peaks for Bergamo include
the incomplete component. Do not extrapolate them to a city total.

**Blocking failure.** Bergamo component 18 has 1,255 Sections and 665
intersection inputs. Its fresh run stopped after 476.622 s on
`junction_surface:113` with `Direct quad chart exceeds its cell budget`.
The trace also records a four-sided layout rejection and an inapplicable
ordinary retry. The cooperative run for that component was skipped.
Isolate the attempted layouts and layer counts at 113 on a fresh component
18 plan. Check whether a local transition or different partition can
preserve the actual rim and fit the existing budget. Do not silently drop
the owner. Repeat the two fresh builds with new output tags after repair.

**Matched historical comparison.** Bergamo component 7 blocking matched
all 853 Phase 62a part records. Surface time went from 1,528.267 to
540.911 s (2.83×), combined from 1,910.557 to 848.493 s (2.25×), fresh
from 1,989.400 to 944.741 s. This comparison includes intervening layout
selection changes. The cooperative run matched the same geometry and
took 699.585 s for surfaces and 1,031.749 s combined. The slowest surface
was 468 (53.66 s blocking, 86.19 s cooperative), followed in blocking
mode by 27 and 318. Planning alone still exceeds a tenth of the previous
combined time. Neither tenfold goal has been demonstrated.

**Synthetic coverage.** The short pair, divided cross and merging Bundle
matched in both schedules. Increasing the short pair's connecting length
from 6.00 to 6.05 m rebuilt 20 tasks. The junction mesh and roads 4 and 5
changed. Incremental and fresh builds agreed, including across schedules,
and the repeated edit-free Update rebuilt nothing. The profiled corridor
crossing failed in compound planning with no concave local turn. The
same failure reproduced in the skew cap ownership test and independently
on the committed numerical backend extracted in memory at bf4a2561.
This predates Phase 66 and remains an open regression against the gallery.

**Evidence.** In the Phase 66 environment under
`artifacts/streets/junction_layout` use `phase22_fresh.py` for bg 7,
`phase22_progress.py` for bj 1 and `phase67_cities.py` for the remaining
components. Each schedule ran sequentially under the memory guard with
tag `phase67a`. Preserve the existing reports and use fresh tags for
reruns. Inspect `phase22_phase67a_bg_18_production_block.txt` for the
failure chain. Run `phase67_aggregate.py` and `phase67_compare.py block coop`
to check the reports. Synthetic probes used `phase67_synthetic.py test1`,
`phase67_edit.py test1` and `phase67_snapshot.py`. All workers exited.

## Phase 68. Graded cuts and bounded local work

See the [construction study](STREETS_JUNCTION_CONSTRUCTION_STUDY.md#phase-68-where-a-different-construction-helps)
for the numerical prototypes, formulas, measured cross section, costs of
rejected candidates and integration order. The experiments used the
isolated working tree with Phase 66 projection changes and made no
production changes.

- Bergamo 113 returned 8,891 quads with the same 2,680 partition rim
  vertices. The capped cut spacing added four internal samples. The
  50,000-cell limit and the physical slope checks were retained.
- Bergamo 27 took 48.17 s in the current surface call and 21.89 s with
  the proposed direct layout, local refinement, shape pass and local
  rounding repair. Boundary XYZ matched. Interior positions, indices
  and UVs changed. The 16,000 common analytical probes improved while
  the two meshes still differed locally by up to 30.06 mm.
- Speculative one-ring repairs reduced 468 from 55.42 to 37.92 s and
  2568 from 24.50 to 5.93 s with unchanged geometry and UV hashes.
- Applying the same changes to all construction paths is unsafe.
  Preserve the 318 island route, the banded alternatives at 468 and
  the full ordinary fallback. Keep a single budget for speculative
  retries. The unrestricted layout diagnostic was stopped after more
  than four minutes without a product.

Resume with capped cuts in the existing longitudinal retry, then
bounded speculative collars. The Phase 68 study explains the remaining
integration steps. The full component 18 result beyond 113, the synthetic
crossing issue, both city comparisons, planning time, Blender publication
and the two tenfold goals remain open.

## Phase 69. Shared blocks, cut spacing and bounded local work

The development checkout at Python backend version `0.1.0.dev139` implements
the [Phase 68 construction](STREETS_JUNCTION_CONSTRUCTION_STUDY.md#phase-68-where-a-different-construction-helps).
The version participates in Update fingerprints. All choices use the source
geometry, prior failure and available budgets. No owner IDs enter selection.

* A failed single-exterior longitudinal partition can retry with graded cuts
  after the previous budget and core recovery choices are exhausted. See
  `CompoundPartition.sample` in `partition.py`. Each shared cut keeps its
  endpoints and parity, with at most sixteen additional intervals. The
  longitudinal variant uses a factor of 3 and enforces the spacing ceiling.
* The ordinary physical source product allows 64 speculative four-sided
  face repairs across its nested atlas choices. Each tries two one-ring
  patterns under a 16-cell cap. Existing band and layered constructions
  remain available. If this trial changed the search and the product fails,
  `CollarTrial` replays the ordinary product once without this restriction.
  Already limited calls retain their own budgets. The trial is scoped to
  each generator advance and close.
* Within the existing source-certified mixed single-exterior family, try
  `shared_block_steps` before `mixed_source_steps`. Failed products, including
  late height failures, retain the previous source atlas and ordinary
  recovery. The pre-existing longitudinal attempt is still counted.
  `shared_quad_blocks.py` shares and tapers computational cuts with fixed
  counts (factor 7.3), selects direct maps or layered quads, welds before
  correction, rotates disjoint pairs, then adjusts only free vertices.
  Provisional shape defects are internal to this trial. Acceptance requires
  a conforming disk and both physical and stored quality. The provisional
  assembly is limited to 30,000 cells and the configured cell ceiling.
* `shared_block_refinement.py` subdivides marked interior edges into thirds
  with cached quad patterns. It preserves boundary IDs and checks the actual
  welded edges. The parabolic transverse estimate applies to full crowns.
  The final source, entrance and height checks still apply to every profile.
* `PublicationSlopeGuard` tries a joint repair on this new route only when
  independent corner correction fails. Use the actual float32 display
  transform and physical coordinates on every sweep, at most 96 active
  corners per grid and three rounds. Keep the rim and pinned body heights,
  limit movement to 10 micrometres and verify slopes, slabs, drainage and
  entrances on both grids. A rejected correction leaves the original
  full projection available. The initial slope at 27 on the stored grid
  was 10.08387% against a 10.05714% limit. Two rounds produced 10.05692%
  with at most 5.89 micrometres of motion.

### Measured surface calls

Single observations on the same recorded, input-verified Bergamo plans as
Phase 68. Times include retries inside `JunctionOwnership.surface`. They
exclude plan preparation, unrelated tasks, UV application and Blender.
The results below use the development code without substituting a solver
or stopping the fallback path. The earlier reference was measured separately.

| Owner | Phase 68 baseline | Phase 69 blocking | Factor | Output |
|---|---:|---:|---:|---|
| 27 | 48.170 s | 17.996 s | 2.68× | 19,855 quads, down from 21,647 |
| 468 | 55.419 s | 36.738 s | 1.51× | 13,097 quads, 48 local attempts |
| 2568 | 24.499 s | 5.410 s | 4.53× | 1,048 quads, 17 local attempts |
| 113 | Failed at the 50,000-cell cap | 18.797 s | — | Recovered 8,891 quads |

The three previously successful calls together took 60.14 s versus 128.09 s
(2.13×). At 468 and 2568 the output XYZ, faces and named planar UV hashes
matched the previous production records. A trial limit of 32 changed the
mesh at 468 and was discarded. At 113 all three hashes matched the capped
Phase 68 trial. This new recovery comes after the existing retries, which
cost extra time relative to the 9.78 s diagnostic that changed cuts upfront.

At 27 the cooperative call took 18.097 s. Its longest interval between
numerical yields was 0.388 s, down from 0.801 s before splitting the final
checks. The remaining longest interval occurred during source containment.
These measure Python generator advances, not Blender frame times. Both
execution modes exactly reproduced the XYZ, faces and named planar UVs
of the Phase 68 preferred layout. See the [measured comparison](STREETS_JUNCTION_CONSTRUCTION_STUDY.md#phase-68-where-a-different-construction-helps)
for the preserved exterior, changed interior, 30.06 mm maximum local
difference, better sampled analytical agreement and remaining review needs.

### How to resume

All 78 focused tests passed in 105.093 s. From the isolated checkout's
`tests` directory, use Python with `-B -s -m unittest` and the following
module names. Prefix each name with `test_python_street_`.

`graded_cuts`, `early_layouts`, `uneven_holes`, `source_reflex_atlas`, `finite_scope_charts`, `budget_reflex_chart`, `compound_chart_recovery`, `source_normal_energy`, `longitudinal_charts`, `direct_quad_layout`, `sparse_projection`, `publication_coordinates`, `publication_entrances`, `progressive`.

The new tests are in `tests/test_python_street_graded_cuts.py`.
The isolated numerical records and runners use the `phase69_` prefix under
`artifacts/streets/junction_layout`. From the isolated checkout tests
directory use `phase69_inspect.py <fresh-tag> 27 2568 468` and
`phase69_bg18.py <fresh-tag> 113` for blocking and
`phase69_gap.py <fresh-tag> 27` for cooperative sampling. Use only locally
trusted plans and distinct tags. The records above use `jsave` and
`isave`. The built-in comparisons at 27 are against the old topology.
Compare both new records to `phase68_otherDsave_27.json` separately.

Next verify the complete component 18, the synthetic crossing failure,
both city runs including planning and junction grass, output coverage,
Update and Blender appearance. Inspect full mapped textures and lighting
around the larger height differences before merging. Keep multi-island
owners such as 318 off the shared single-disk path. Fixed-rim descent still
dominates 468 and 2568. Neither tenfold target has been demonstrated.

## Phase 70. Component 18 recovery and partial timing evidence

With backend dev139 and the unchanged Phase 21 Bergamo input, the fresh
blocking replay of all 1,255 Sections in component 18 passed the previous
failure at 113. It started that surface at 407.418 s and started 115 at
423.861 s. The run later stopped at the 1 GiB system reserve with 261
as the last reported surface. No final product record was emitted.
This is partial coverage evidence only. Do not count this as a completed
city or infer that 261 alone used the missing memory.

The largest completed intervals between progress labels were 236
(307.756 s), 102 (147.117 s), 125 (136.988 s) and 43 (79.754 s).
These include work between labels. Use isolated measurements to identify
actual causes. The raw trace is
`phase22_phase70a_bg_18_production_block.log` under the junction layout
artifacts. Use a fresh tag for the next run to avoid appending to it.
Available memory fluctuated below 1 GiB even after the benchmark exited.
Retain the system reserve, monitor process working set separately and
wait for a stable starting margin before retrying.

The follow-up isolated surface call at 261 succeeded in 89.900 s with
13,786 pavement and 3,306 grass quads. Peak working set reported by the
last periodic sample was 348 MiB. Of 2,792 stack samples, 941 were in
slope projection and 668 in fixed-rim descent. This excludes planning
and other network products. See `phase70_owners.py` and `phase70_b_261.json`.

The short pair, divided crossing and merging Bundle matched between
schedules. The edit test rebuilt 20 tasks and changed the expected
junction and two roads. The profiled crossing still failed. The terminal
exception in `phase70_turn.py` identifies Section 9 side −1 and Section 1
side +1 at station zero. The turn is +0.0000150464 degrees, inside the
0.0001-degree exclusion for circular contacts. Section 9 continues
Section 1's terminal chord. Check the original offset endpoints and
coverage before choosing a straight continuation. Do not force a
concave fillet or suppress errors for real gaps. Recheck the other end
of this corridor and the skew-cap ownership test after any correction.

Run the next matched benchmark after addressing this planning failure.
Use fresh tags and preserve the original inventory hashes. Component 18
requires explicit runs in both modes alongside the other city jobs.

## Phase 71. A straight curb across unequal profiles

The profiled corridor now completes in the isolated Python backend
`0.1.0.dev140`. Section 9 continues the terminal chord of Section 1.
The offset endpoints coincide and the two directed analytic endpoint
tangents agree. The small positive angle reported in Phase 70 came from
finite secants. The full crown supplies 5.926% inward slope at the common
outer edge and the half crown supplies 2.963%. Both meet at the same
datum. Skipping the failed fillet alone still failed the height anchors.

`SourceBankDiscovery.straight_profile_site` checks the native path
identities, original junction and ends, ownership, cut flags, full/half
pair, equal widths and datum, actual zero banks and directed offset
tangents. Center and edge positions must agree within 1e-8 m and unit
directions within 1e-10. A straight join has no angle to round. Actual
turns still go through the existing radius rules. Both real corners of
the repaired junction keep the strict 2 m radius.

On an anchor conflict, `junction_bank_transitions.py` uses only verified
native spans on the exterior, within half a road width of the contact,
reserving a native anchor on each side. The existing quintic curb rule
interpolates the inward crossfall over cumulative chord distance. With
normalized distance t the weight is t³(10 − 15t + 6t²). The curb stays
at datum. The gradient magnitude remains between the two supplied
crossfalls. Each interval is recorded as `STRAIGHT_OUTER_CROSSFALL`.
The original body checks exclude protected profile ranges. Insufficient
samples, missing proof or a conflicting domain still reject the repair.

At resolution 1 the transition spans 4.165 m. Measured physical maximum
slopes of junction 3 at resolutions 1 through 4 were 6.518%, 6.396%,
6.494% and 6.716% against a 10% limit. The crossing built all 13
Sections and 19 mesh products. Blocking and cooperative output matched
including XYZ, connectivity, named UV hashes, attempts and task order.
Unchanged Update rebuilt zero tasks. Blocking surface and combined times
were 0.924 s and 1.299 s. Cooperative times were 0.810 s and 0.912 s.
These are individual numerical runs on a previously failing input.

All 32 tests passed in the four `test_python_street_` modules
`straight_crossfalls`, `bank_reconciliation`, `junction_bank_transitions`
and `skew_caps`. From the isolated checkout tests directory use the
artifact runners `phase71_crossing.py <fresh-tag>` and
`phase71_resolution.py 1 2 3 4`. The two final schedule records are
`phase71_final_profiled_corridor_crossing_*.json`.

Next run fresh matched city checks with a stable memory margin, serial
workers, the existing reserve and separate peak process measurements.
Include component 18 explicitly. Profile the expensive 236, 102, 125
and 43 owners with failed attempts included. This crossing fix does
not establish either aggregate speed target or Blender appearance.

## Phase 72. Expensive junctions and construction order

See the [measured comparison and construction design](STREETS_PHASE72_CONSTRUCTION.md)
for the matched longitudinal trial at 102, the direct block breakdown at
27 and the different remaining costs at 43, 125, 236 and 261.

## Phase 73. Dense ordinary three-way junctions

The implementation follows [the Phase 72 design](STREETS_PHASE72_CONSTRUCTION.md).
The isolated development checkout uses numerical backend 0.1.0.dev143.
The designated reference and development HEAD were both bf4a2561. All
work here remains local. The aggregate targets remain open.

### Selection and fallback

* In direct_quad_layout.py keep angular fan precedence. For ordinary band
  layouts with corrected mouths, one member, one footprint, one exterior,
  three approaches and no claims or special source preparation, consider
  a longitudinal layout before radial fitting. Require at least 1,024 rim
  vertices, a median edge below 0.35 times spacing, and principal extents
  satisfying L ≥ max(2W, 8h). These are cost filters. Keep the existing
  exact profile, analytical sampling, incidence and height checks.
* If the ordinary longitudinal policy accepts the aspect (at least 6),
  try its tapered internal cuts first. Then try the all-noses partition.
  Rejection at any stage of a product, including after height fitting or
  entrance assembly, restores the ordinary fallback. Each speculative
  attempt has its own 64-collar trial, scoped to a generator advance,
  without a second unrestricted speculative pass. Ordinary recovery
  retains its original retry. Surface task version 17 invalidates old
  Update results. No owner numbers or timings participate in dispatch.
* On the tapered route, evaluate up to 4,096 interior edge midpoints by
  descending length × (1 + 8 |Δz| / profile rise). If any sample differs
  from its chord by over 5 mm, mark errors above the smaller of 1.5 mm
  and 2% of profile rise. Share the existing selective-thirds construction.
  Check both neighbours before splitting an edge, keep rim vertex IDs,
  weld shared thirds, enforce the unchanged cell budget and recheck
  Jacobians and shape in both precisions. The probes estimate curvature.
  They do not prove a global 5 mm bound.
* Version 143 adds a final check on both physical and stored grids for
  both early policies. Recheck shape, corner slopes, flood fill and actual
  profile joins on the output after refinement. Zero display exaggeration
  uses the 1× grid for this check.

### Isolated results

Measured from the component 18 plan after restoring the owner's mouth layout.
Single blocking surface calls with diagnostic instrumentation. Timings
include earlier rejected attempts. They exclude planning, UV hashing,
import and Blender publication. The dev142 times precede the extra final
checks of dev143. Do not mix those two builds in a matched comparison.

| Owner | Ordinary control | dev142 | Quads before → after | XYZ, faces and planar UVs |
|---|---:|---:|---:|---|
| 102 | 126.399 s | 5.564 s | 6,169 → 6,169 | identical |
| 125 | 160.971 s | 16.95 s | 8,698 → 7,716 | changed interior |
| 236 | 184.578 s | 25.88 s | 17,803 → 17,803 | identical |
| 113 | 18.797 s (earlier Phase 69) | 9.49 s | 8,891 → 8,891 | identical |
| 1386 | angular control | 2.32 s | 3,673 → 3,673 | unchanged angular route |

For 102, 125 and 236 together the observed ratio was about 9.75×.
The three full controls use phase72_full records. The version 141
all-noses route matched all three controls exactly but cost 54.97 s
at 125. Its 8,698-cell projection expanded from 771 to 1,584 rows,
exceeded the 1,536 sparse budget and took 945 iterations. Publication
then started with 5,837 rows and used the full 1,000 iterations. Those
two calls took 40.3 s. Changing the internal cuts and refining the
long and steep chords avoided both dense solves. The alternative
graded short-aspect trial at 236 worsened the median edge ratio and
sampled error. Retain the original successful all-noses mesh there.

At 125 the 1,970 boundary edges have identical XYZ endpoints. On 16,000
fixed interior XY queries (seed 314159) the bilinear mesh deviation
from the boundary height field dropped from 0.796 to 0.193 mm RMS,
3.661 to 0.901 mm at p99 and 17.404 to 2.597 mm maximum. Samples above
5 mm fell from 106 to zero. Longest edges alone left 218 such samples
at a 1 mm marking threshold. The unrefined tapered trial left 430.
The old and new meshes differ by up to 17.247 mm at vertices and face
centers in a two-way comparison. Physical maximum slope increased
from 15.79% to 17.11% within the 17.60% allowance, reflecting the
steep incoming profile. Median edge ratio improved from 2.06 to 1.74,
worst from 7.75 to 7.22 and minimum corner sine from .043 to .172.
A visual review of this changed mesh is still appropriate.

The dev143 final check applied separately to the saved dev142 meshes of
102, 113, 125 and 236 passed at 1× and 10×. Maximum measured entrance
slope across these checks was 0.489% under 3%. This is a replay of
physical coordinates, not a Blender session. Earlier tests passed
33 cases across dense_bands, graded_cuts, early_layouts and progressive.
All seven dense_bands tests passed after adding midpoint coverage.

### Resume with matched validation

Use the isolated tests working directory, single BLAS thread, hash seed
zero and one guarded worker. Local scripts and results are in
C:/dev/workspace/artifacts/streets/junction_layout. Use fresh alphanumeric
tags. The diagnostic runner requires trusted local plans. No runner is
part of the addon.

1. Run phase73_profile.py v143save 102 125 236 113 1386 and repeat with
   v143coop. Check nonempty parts, attempts, quads and UV/face/XYZ hashes
   against v142save and across modes. The runner records errors in JSON
   even if it exits successfully. Use phase73_compareprobe.py v143save 125
   for the physical comparison against coopsave. The Phase 73 trials used
   the tags capture, coopsave, tapersave, midsave, finesave and targetsave.
   The final dev142 hashes at 125 matched targetsave exactly.
2. Run focused regressions including dense_bands, graded_cuts, early_layouts,
   progressive, direct_quad_layout, longitudinal_charts, sparse_projection,
   publication_entrances, bank_reconciliation and straight_crossfalls.
   Recheck the synthetic builds and changed and unchanged Update.
3. Before further algorithm changes, obtain fresh city timings and locate
   remaining slow or failed owners. Include Bergamo 18 explicitly. The
   old phase70_cities runner skips it. Preserve the 1 GiB system reserve,
   log process peaks separately and include failures and all schedules.
   Measure planning and grass alongside surfaces. Do not extrapolate these
   selected improvements to city speed or to the unchanged compound at 27.

## Phase 74. Matched checks with final admission enabled

The dev143 runs used the Phase 73 profile script and tags v143save
and v143coop. All five owners returned nonempty parts. XYZ, connectivity,
named UV hashes, selected policy, rejected policies and collar trials
matched dev142 and each other. These are isolated numerical surface calls
on the input-verified component 18 plan, including failed attempts.

| Bergamo owner | Blocking seconds | Cooperative seconds | Longest observed yield interval, seconds |
|---|---:|---:|---:|
| 102 | 6.298 | 6.752 | 0.259 |
| 125 | 14.380 | 16.083 | 0.245 |
| 236 | 27.324 | 29.294 | 0.463 |
| 113 | 12.401 | 10.997 | 0.181 |
| 1386 | 2.734 | 2.470 | 0.069 |

The first three blocking calls took 48.002 s versus 471.948 s for
the recorded full controls (9.83×). This excludes ownership planning,
Blender publication and UI scheduling. The yield intervals measure
generator advances and can still be noticeable during interaction.
The dev143 comparison at 125 repeated the 0.193 mm RMS analytical error
and 2.597 mm maximum on 16,000 samples. No sampled point exceeded 5 mm.

All 78 tests passed in the ten modules listed above. The Phase 70
synthetic and Phase 71 crossing scripts with tag v143 matched both
schedules for the short pair, divided crossing, merging Bundle and
profiled crossing. The short-pair edit rebuilt 20 tasks. The changed
parts were junction_mesh:1, road:4 and road:5.

The phase74_cities.py runner checks the component inventories, includes
component 18 and runs phase74_progress.py serially. The latter records
system availability and process working set separately, checks dev143
and keeps the 1 GiB reserve. Use phase74_aggregate.py to count only
completed, matched pairs under tag phase74a. Inspect failures separately.
An incomplete pair cannot support a full-city speed claim.

## Phase 76. Early source cuts on small, densely sampled three-way disks

See [Phase 75](STREETS_PHASE75_CONSTRUCTION.md) for the construction study.
The development checkout and buildings_gn both pointed to bf4a2561 before
this change. Backend dev144 uses surface task version 18 to invalidate
prior Update results. No input contract or street profile changed.

### Construction

- For a certified three-way singleton with multiple footprints, one exterior,
  no claims and an admitted original source union, consider the prefix
  atlas early. Keep prior angular and compact fan priority. Restrict this
  trial to 32–512 rim points, shortest edge below spacing/128, longest
  above 64 times shortest, median below spacing/4. These are cost filters.
- Use the existing authenticated prefix axes in their original order.
  At cadence 1, skip a single-axis cut that leaves only one sampled block.
  Spend one block-fitting attempt on the first actual split. Native half
  profiles remain excluded as computational axes. Retain the width,
  range, ownership, profile, height admission and publication checks.
  Computational rejection, including late assembly failure, continues
  with the previous policies. Existing native authority errors remain fatal.
- The trial has its own 64 local repairs, scoped to a generator advance.
  Each local collar has one ring and at most 16 cells. Unrestricted
  refinement of rejected leaf patches took 110 s at 731 in an earlier
  trial. Avoid it. On assembled faces only, reserve up to 64 additional
  correction steps if an otherwise valid collar fails after conversion to
  float32. Recheck both coordinate grids. At 1979 the two observed cases
  took seven and nine steps. Additional rotations did not resolve this.

### Diagnostic evidence

The dev143 blocking and cooperative fresh runs on Bergamo component 18
matched, including 1,814 parts and no rebuild on unchanged Update. Some
local probes ran concurrently with the cooperative baseline. Treat its
elapsed time as a loaded observation. Subsequent phase74a children use a
frozen dev143 package, verified by phase76_freeze.py with source digest
6dff56ec46b7e5cc31b0b95fb108c0a7ac25fb148af3db12088c59a30b8ad10a.

Single blocking observations in seconds. The first column is a surface
task in the phase74a fresh run. The second is an instrumented isolated
surface replay using the input-verified component 18 plan, including
rejections and excluding planning, UV hashing and Blender publication.
The replay overlapped the baseline city campaign. No matched speed claim.

| Owner | dev143 fresh task | dev144 replay r144 | Pavement quads | Selected |
|---|---:|---:|---:|---|
| 1979 | 72.675 | 3.691 | 911 | Second axis |
| 731 | 58.659 | 5.083 | 1,236 | Third axis |
| 712 | 18.214 | 2.691 | 558 | First axis |
| 40 | 9.705 | 3.830 | 1,004 | First axis after fan rejection |
| 57 | 0.603 | 1.961 | 1,252 | Compact fan unchanged |
| 2394 | 0.608 | 1.485 | 1,181 | Ordinary unchanged |

All six matched XYZ, face order and named UV hashes. The four selected
calls total 159.253 s versus 15.296 s. The two unchanged controls were
slower. Repeat both versions serially with identical instrumentation
before interpreting speed. This does not address the other expensive
families at 27, 43, 261 or 958.

### Next checks

Use the isolated tests working directory, single BLAS thread, hash seed
zero and trusted local plans as above. Phase 74 is the dev143 baseline.
Check the existing worker and aggregate before starting another city run.
Use phase76_profile.py with a fresh tag for blocking and a tag containing
coop for cooperative. Pass owners 1979 731 712 40 57 2394. For a matched
control, load the frozen package before importing profile_street_quad_layout
and check dev143 instead of dev144. Exclude first144 and rotate144, which
were superseded trials. Verify nonempty outputs, exact hashes, mode parity,
yield gaps, memory, fresh and unchanged Update. Re-run the Phase 74 tests
plus split_prefix and ordinary_source_prefix_atlas. Recheck both cities
with a new tag and the new version before making aggregate claims.

## Phase 77. Regression and matched timing protocol

The dev144 numerical source digest from phase76_freeze.digest is
07e9ae39370ce963ca0c7805ff8c009da33349655324b5e2b5e071c13f91f202.
All 92 tests passed in the ten Phase 74 modules plus split_prefix and
ordinary_source_prefix_atlas. The v144 runs of phase70_synthetic.py and
phase71_crossing.py matched v143 on input and all published parts for
four synthetic networks in both schedules. Unchanged Update rebuilt
nothing. The edited short pair matched the previous edit record including
20 rebuilt tasks and changed parts junction_mesh:1, road:4 and road:5.

Use the Phase 74 environment. Run phase77_profile.py with tags v143block,
v144block, v144coop and v143coop in that order, each with arguments
1979 731 712 40 57 2394. The same script checks the appropriate digest
before importing the numerical package. Run phase77_compare.py to verify
the output against fresh phase74a and check selection parity. Run
phase77_cities.py and phase77_aggregate.py for the separate dev144
fresh component measurements. Keep timing campaigns serial. The earlier
phase74a city campaign overlapped some tests and diagnostic work, so it
cannot by itself support precise wall-time comparisons.

### Results and regression handoff

All workers finished. phase77_compare.py verified both versions and schedules
against the dev143 published parts for the six isolated calls. The four
targeted owners took 208.336 → 7.699 s blocking and 183.413 → 7.880 s
cooperative. The unchanged controls together took 1.515 → 1.310 s and
1.319 → 1.320 s respectively. The longest observed dev144 cooperative
interval on these six calls was 137 ms. One run per version and mode.

phase77_aggregate.py and phase77_verify.py checked all 10 Beijing and
35 Bergamo components. All dev144 pairs matched across schedules including
input, task order, parts, attempts and unchanged Update. Times in seconds
are sums of fresh numerical component calls. Combined includes planning
and junction grass. Max sampled working set was 1,421 MiB.

| Network and schedule | dev143 surfaces | dev144 surfaces | dev143 combined | dev144 combined | dev144 fresh |
|---|---:|---:|---:|---:|---:|
| Beijing blocking | 227.970 | 205.514 | 293.409 | 258.269 | 632.148 |
| Beijing cooperative | 192.054 | 207.178 | 246.008 | 262.824 | 625.498 |
| Bergamo blocking | 1224.674 | 1054.314 | 1608.600 | 1445.479 | 1789.971 |
| Bergamo cooperative | 1479.991 | 1010.349 | 1875.917 | 1393.980 | 1724.215 |

Hold promotion. Beijing only tried the new branch at 2383 and declined it.
All Beijing parts matched dev143. In Bergamo 7 the trial at 1673 exhausted
grading and fell back to the original contact disk (0.88 → 14.28 s blocking,
0.92 → 11.78 s cooperative). At 2984 the early split added 92 quads
(1136 → 1228) and time in both modes. This was the only changed part.
Appearance equivalence is unverified. Keep 2568 as a positive control
(5.68 → 2.02 s, identical output) alongside the four component 18 cases.
Next compare partition and grading signals on these cases before changing
dispatch. Preserve the baseline on cheap inputs. Other slow blocking
owners include 958 (76.95 s), 261 (66.88 s), 43 (59.38 s), 318 (44.67 s)
and 468 (41.68 s). Planning alone consumed 391.16 s in Bergamo. The
aggregate objective remains open.

## Phase 78. Wait for evidence of an expensive fit

The isolated checkout at Python backend `0.1.0.dev145` keeps the geometrical
eligibility rules from Phase 77. A short rim edge alone predicted two
expensive false positives. After the cheap fan has had its turn, inspect the
first actual radial mesh of the ordinary or contact disk before relaxation.
Try the split only for at least 2,048 faces with at least one third above
8 in longest to shortest edge ratio. The probe makes one decision per
attempt. Time, object names and IDs play no role.

The original producer stays suspended during the separate, bounded
source-normal trial. A geometric rejection resumes the original fit with
its input and allowance intact. Success or cancellation closes the producer.
Authority failures propagate. The internal probe never reaches the UI.
See [selection](../way/street_network/python_backend/direct_quad_layout.py),
[scheduling](../way/street_network/python_backend/ownership.py) and
[regressions](../tests/test_python_street_split_prefix.py).

On the local input-verified Bergamo plans, all nine numerical replays
matched the Phase 74a XYZ, ordered faces and named UVs of every published
part in both schedules. Times below include the attempts inside the
surface call. These are isolated observations in seconds.

| Owner | Initial faces above 8 / total | Selected layout | Blocking | Cooperative |
|---|---:|---|---:|---:|
| 1673 | 222 / 901 | Original contact disk | 0.837 | 0.881 |
| 2984 | 314 / 1,136 | Original ordinary | 1.469 | 1.590 |
| 2568 | 1,088 / 2,235 | Split | 1.555 | 1.569 |
| 1979 | 2,846 / 3,485 | Split | 2.313 | 2.184 |
| 731 | 1,874 / 2,685 | Split | 2.125 | 2.082 |
| 712 | 8,829 / 9,426 | Split | 0.846 | 0.803 |
| 40 | 3,206 / 4,980 | Split | 1.948 | 1.844 |
| 57 | — | Compact fan | 0.521 | 0.549 |
| 2394 | — | Original ordinary | 0.764 | 0.690 |

The longest observed cooperative interval was 215 ms at 2984. The
split-prefix and graded-cut suites passed 19 tests. For reproduction use
`phase78_replay.py` from the tests working directory with component 7,
a fresh tag and owners 1673 2984 2568. Repeat for component 18 with
1979 731 712 40 57 2394. Put `coop` in the tag for cooperative scheduling.
Use the Phase 77 environment. Whole-city parity and timing remain open.
The [Phase 79 experiments](STREETS_JUNCTION_CONSTRUCTION_STUDY.md#phase-79-choosing-where-to-spend-the-work)
are separate from this version.
