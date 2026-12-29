# Faster construction of large street junctions

## Phase 153. Integrated shared curb reservations and terminal grass correction

The isolated Python backend now applies the Phase 152 decisions.
The contact calculation is shared between the forecast and the
actual fillet. The forecast prepares no wedges. Update uses
`6-reserve-shared-circular-contacts` and the Bundle plan suffix
`-4-terminal-grass-slopes`. The latter invalidates existing Bundle
plans once. Terminal grass correction spends only the cell budget
remaining after pavement and prefix grass.

All 33 tests passed across the five `test_python_street_` modules
`retained_contacts`, `retained_arc_fillets`, `ordinary_ports`,
`terminal_prefix_plan` and `physical_port_bindings`. These include
the fixed evaluation rim and grass slopes at display scales 0, 1
and 10, and the negative contacts now run the generator.

The integrated planner returned one complete compound with radii
0.8192, 0.8192, 0.8192 and 2.4 m for the original fixture and both
Phase 152 rigid transforms. The original full build produced 3,394
junction pavement quads with a maximum measured physical slope of
7.0542%, 59 grass quads and four roads. Source records stayed
unchanged. This check used no solver overrides.

### Fresh regression and synthetic results

Backend digest
`0b818eac948e626763fbbd460135fff5f7d4ed9c2ac09251f877abbf417f075a`.
All 1,703 Python street tests passed in 2,539.845 s.

The same three synthetic networks ran in eight alternating fresh
historical and current process pairs. Each process evaluated both
blocking and cooperative schedules. The table shows medians of the
three-network task sums and the ratio of those medians.

| Schedule | Measure | Historical | Current | Speedup |
|---|---|---:|---:|---:|
| Blocking | Intersection surfaces | 3.389274 s | 0.264152 s | 12.83× |
| Blocking | Surfaces, compound planning and junction grass | 3.622339 s | 0.312221 s | 11.60× |
| Cooperative | Intersection surfaces | 3.410199 s | 0.268841 s | 12.68× |
| Cooperative | Surfaces, compound planning and junction grass | 3.636601 s | 0.318726 s | 11.41× |

All eight pairs exceeded 10× on both measures in both schedules.
The checks passed for identical parts between schedules, historical
reference fingerprints, present-day junction and Bundle fingerprints
against Phase 142, original inputs, retry and fallback counters, and
unchanged Update. See `phase153_order_J*` in the junction layout
artifacts. Run `phase153_bench.py J old,dev 8 0` from the isolated
checkout's tests directory.

### Fresh Beijing import and reopened scenes

Both modes covered the original 10 components, 512 surfaces and
1,479 generated parts. Independent reopen audits passed, and the
modes matched at the level of ordered faces, vertices, normals,
materials and UVs. Both produced 2,164,640 quads, a reduction of
158,850 from Phase 142. Road meshes account for 158,726 of the
reduction. One Bundle pavement accounts for the other 124. Two
junctions changed positions, normals and UVs with unchanged face
counts. See junctions 35 and 365 and Bundle pavement 2 in the
saved blocking scene for visual comparison.

| Mode | Surface tasks | Surfaces, compound planning and junction grass | Import | Peak sampled private memory |
|---|---:|---:|---:|---:|
| Blocking | 144.677 s | 183.579 s | 634.904 s | 1,814 MiB |
| Progressive | 143.801 s | 183.028 s | 685.031 s | 2,042 MiB |

Against the accepted historical blocking timing, the matched blocking
speedups were 21.25× and 19.07×. The timer includes retries and
fallback inside each task. The scene save emitted a thumbnail-write
warning in both modes. Both scene files reopened successfully.

The reports and scenes are in `phase153_controlled_bj_*` and
`phase153_check_controlled_bj_*` under the junction layout artifacts.
### Fresh Bergamo import and reopened scenes

Both modes covered 35 components, 1,116 surfaces and 2,963 parts.
Both reopened scenes passed the independent mesh audit and matched
each other. Each contained 3,685,329 quads, a reduction of 185,464
from Phase 142. All non-road mesh fingerprints matched Phase 142,
including roundabout 483. The changes affected 1,566 road parts.
Across the road parts, the median of each part's worst edge ratio
fell from 4.956 to 3.592. In Beijing it fell from 5.073 to 2.779.

| Mode | Surface tasks | Surfaces, compound planning and junction grass | Import | Peak sampled private memory |
|---|---:|---:|---:|---:|
| Blocking | 588.469 s | 791.699 s | 1,492.321 s | 3,017 MiB |
| Progressive | 590.690 s | 795.877 s | 1,693.294 s | 2,996 MiB |

Both saves emitted the same thumbnail-write warning as Beijing.
The reports and scenes are in `phase153_controlled_bg_*` and
`phase153_check_controlled_bg_*`. The accepted historical run
ended at roundabout 483, so a full-city historical speedup cannot
be computed for either timing measure. The Phase 146 decision to
keep the existing historical measurements applies.

### Visual and Update checks

Compared the qualified Phase 142 and Phase 153 blocking scenes in
640 px overhead views using the published materials and worn PBR
asphalt. The six cases were Beijing junctions 35 and 365, Bundle
pavement 2 and road 209, plus Bergamo roundabout 483 and road 2712.
No visible changes in curb outlines, separator openings or texture
joins appeared in these views. The mean absolute channel difference
was below 0.02 on the 8-bit scale in all 12 pairs. These top views
cover the sampled areas at their rendered scale. The full stored
mesh audits and the focused slope and drainage tests provide the
separate geometry checks. See `phase153_visual_*` in the junction
layout artifacts.

Blender 5.2.5 passed all ten fixtures in `check_street_uv.py` on
the Phase 153 build. These checks cover no-op and cold Update,
a moved control and width edit, the matching fresh build, both
terrain placement modes, named corner maps and save and reopen.
See `phase135_phase153_uv/checks.json`.

On the matched Beijing and synthetic workloads, the speedup exceeds
10× for both timing measures. Bergamo establishes coverage and
parity and has current absolute timings. Its incomplete historical
reference remains a limit on the speedup claim. Tests and saved
reports apply to the isolated `streets_development` worktree.

## Phase 152. Geometry decisions for the remaining regression cases

These are isolated numerical experiments on the Phase 151 source.
The repairs still need to be integrated. Keep the
Phase 146 measurements and the missing Bergamo
full-city ratios. Historical processing stopped at roundabout 483.
No continuation benchmark is planned.

### Leave room for both ends of a retained circular curb

The ordinary port fixture has six sites and eleven Sections. The
first fit on the outer loop is 2.4 m. Three auxiliary fillets share
the three original clockwise arcs around the inner loop. Those
original circles have radii of 2, 3 and 2 m. The existing greedy
fit chooses 1.024 m and 0.65536 m, then runs out of space. On the
first parent the first fillet takes parameters [0.35112, 0.72714].
Even the last fillet's smallest candidate needs [0.26325, 0.36332].
The intervals overlap. The original source corners are valid.

Reserve the minimum necessary interval on a shared parent for each
later adjustable join. The following argument applies to two
internally tangent circles on the same crossing branch as
`retained_arc_fillets.prepare_pair`. Let the parent radii be
`R` and `S`, their centre distance `d` and the fillet radius `r`.
The angle at the first centre relative to the line of centres obeys

```text
cos θ(r) = (d² + (R − r)² − (S − r)²) / (2d(R − r))
d cos θ(r) / dr = (d² − (R − S)²) / (2d(R − r)²) > 0
consumed fraction = (θ(0) − θ(r)) / |parent sweep|
```

The inequality follows from the existing intersection condition
`|R − S| < d < R + S − 2r`. Swapping the parents gives the same
monotonicity on the other arc. A larger fillet consumes a superset
of the smaller one's interval, anchored at the same original
crossing. If even the minimum overlaps an earlier choice, that
choice cannot lead to a complete fit. This also explains why all
previously successful sequences should keep their radii.

1. Preserve existing reservations and the single STRICT preflight
   before any STYLE decisions. Keep the original order and owner keys.
2. Index joins by original owner and curve index. For a later STYLE
   join sharing a parent with an earlier STYLE join, calculate its
   lower bound once using the last allowed candidate (currently
   0.5 m). Reuse the analytical contact and phase calculations from
   `prepare_pair`, including prepared circle bounds and the crossing
   nearest the sampled join. Keep both original curve and corner
   identities. Only the two parameter intervals are needed. Skip
   speculative pruning if the bound cannot be established reliably.
3. For each STYLE candidate, check actual reservations first. Then
   check only later bounds on its shared parents. Preserve the
   required original arc gap of more than 1e-7 m. Record which
   later join forced a decline. Continue in the existing descending
   order. Keep the 17 candidate, 16 pair and two batch limits.
4. A lower bound never authorizes construction. Every selected pair
   must pass the original finite arc, chord, radius, union, contact,
   complete profile, support and topology checks. Leave unrelated
   joins, single-pair recovery and hard errors alone. Version
   `SOURCE_ARC_POLICY` for Update.

The diagnostic used the angle formula independently. Its maximum
difference from the actual consumed parameters was 1.2e-14.
Exhaustive enumeration of the three inner joins found 64 compatible
triples out of 100 individually feasible combinations. For all 24
orders of the four joins the look-ahead matched the first compatible
combination in that order. All eight orders that already succeeded
kept their choices. Enumeration is a test oracle only.

In the original order, only the first 1.024 m choice had to be
excluded in advance. The three resulting inner radii were 0.8192 m
each. Planning retained one hole and four complete external profiles.
It returned the same radii after rotations of 0.713 and 3.2 radians
with translations of (1200, −1800) and (−11, 24) metres. A full
Python build at the original position produced 3,394 junction
pavement quads, 59 grass quads and four roads. The inputs were
unchanged. City qualification remains open.

### Limit grass slopes before joining the terminal Bundle

The bad quad is number 230 in the grass remainder, 266 after
assembly (zero based). A bound on the continuous plateau extension
does not bound the tangent planes of a skewed bilinear quad.

| Fixture | Pavement peak | Longitudinal peak | Grass before | Grass after | Largest Z change |
|---|---:|---:|---:|---:|---:|
| Original, display ×1 | 3.9231% | 2.9474% | 16.6876% | 9.9707% | 8.352 mm |
| Reversed and transformed, display ×0 | 3.9249% | 2.9497% | 16.6949% | 9.9718% | 8.365 mm |

The table gives upper bounds rounded up over physical and stored
measurements. The ×10 display test also stayed below 9.971%.
One round of `fixed_grass_heights.reconcile` moved three interior
heights. All 142 boundary vertices including the evaluation seam,
all XY coordinates and quad indices stayed fixed. The complete
assembly passed the overlap checks and had zero stored drainage fill.

In `bundle_terminal_unions.py`, check the physical grass remainder
and its publication buffer after `BundleProvider.region` and before
joining it to the prefix. Reconcile only a failing remainder, using
the actual datum, ceiling, display exaggeration and physical mesh
even at zero exaggeration. Use the returned physical mesh for
assembly. Keep the prefix fixed and include the correction proof
with the initial height extension metadata. Account for the existing
whole plan cell budget. Keep the final 10% slope and 3% pavement
longitudinal limits, stored checks, seam incidence, drainage and
overlap tests. Refresh the relevant Bundle task version for Update.

### Run the retained contact generator in the tests

Both negative tests in `test_python_street_retained_contacts.py`
created the generator returned by `_local_corners` without executing
it. Draining it inside each exception assertion passed all three
tests, including both orientations and the STYLE and STRICT cases.
Keep exception inspection inside the corresponding subtest. Existing
runtime checks already reject the invalid connections.

The diagnostic scripts are `phase152_minimum.py`,
`phase152_options.py`, `phase152_arc.py`, `phase152_prepare.py`,
`phase152_terminal.py` and `phase152_grass.py` under the street
junction layout artifacts. They use temporary instrumentation.
The next step is to integrate the changes and run focused regressions
before repeating discovery, matched timings, publication and visual
checks.

## Phase 151. Integrated compact roads and remaining geometry failures

The isolated backend digest is
`276ee0c446aeac2d49098fbcf1fd8eca55e5a37cc7b314caa3d710662d7c40b7`.
The road task version is `7-balanced-road-rows`. The
`compact_rows_v1` metadata now carries version 2. Unversioned records
still reconstruct the original twelve-interval rows and their station
fractions. Both the road builder and the independent Blender UV check
now implement the Phase 150 layout.

The replay compared the integrated builder against the Phase 150
prototype using the stored city frames. It reproduced every selection
decision, ordered quad, position, UV and reconstructed vertex station
and bank position within 1e-10 m for numerical values. Face indices
matched exactly.

| City | Compact roads | Quads on those roads | Saved against regular rows |
|---|---:|---:|---:|
| Beijing | 882 | 1,291,574 | 661,162 |
| Bergamo | 1,507 | 1,894,452 | 862,668 |

The counts exclude unchanged roads. Phase 150 gives the totals
including unchanged roads. This replay measures geometry only.
The Phase 146 timing qualification and Bergamo limitation still apply.

The road layout, core, terrain, partial Bundle caps and transition
suites passed 46 tests together. Blender 5.2.5 passed all ten UV
fixtures, including width and control edits, matching a fresh build,
terrain projection, save, reopen and unchanged Update. See
`phase151_replay.py` and `phase135_phase151_uv/checks.json` under
the street junction layout artifacts. The Blender check ran without
rendering.

Two stale test expectations were repaired. The physical binding
test now checks the current angular port task suffix under both
policies. The root fixture intercepts `prepare_required_steps`,
the entry point used by the shared execution path. All twelve
tests in these two modules passed, including the four previously
blocked during class setup.

### Next geometry investigation

The focused rerun reproduced the following issues from the earlier
discovery run. See `phase151_remaining.log` for the tracebacks.
The setup failure in that log was repaired and rechecked afterwards.

- Both terminal prefix plan variants fail the physical slope guard
  in `bundle_terminal_unions.py`. Identify the material, failing
  face, physical and stored slopes and longitudinal bounds before
  changing construction. Preserve the 10% and 3% checks.
- The ordinary port fixture raises a retained arc reconciliation
  error during the partial compound profile test.
- The retained contact tests unexpectedly accept the internal 1649
  and undeclared cross-site cases. The absent exception also causes
  a secondary test error. Check actual ownership and radius authority
  before deciding whether the new acceptance is valid.

Repeat discovery, matched timings, publication and visual checks
after those repairs.

## Phase 150. A compact road transition with a bounded profile error

**Design decision for the next implementation.** Use ten intervals
inside qualifying stretches of a road at resolution 1. Keep all 16
at the two mouths and in the cells directly touching them. The
prototype runs outside the add-on. The isolated backend is still the
Phase 149 build. The Bergamo timing limitation in Phase 146
still applies. The accepted historical run ended at roundabout 483.
The full-city speedup is unknown for both timing measures. Keep those
measurements and omit the proposed historical continuation.

### Why change both directions of the grid

On the 40 m by 6 m straight road the current panel joins a 1.379 m
long edge to a 0.244 m transverse one. Its four-to-two pattern was
turned through 90° in a strip too narrow for doubling the station
pitch. Dropping the panels alone would require 720 faces and leave
poorly proportioned cells at the transitions.

| 40 m straight road, R1 | Quads | Median longest / shortest XY edge | Maximum | Faces at or above 2 |
|---|---:|---:|---:|---:|
| Original regular grid | 928 | 1.839 | 1.839 | 0 |
| Phase 149 compact grid | 616 | 2.299 | 5.659 | 432 |
| Proposed grid | 616 | 1.082 | 1.902 | 0 |

This keeps the existing test threshold in `test_python_street_core`.
It applies to that fixture. On a 2 m wide road at the same station
pitch, the fixed first and last cells already have a ratio of 5.517.
The new maximum there was 5.532. The test swept 15 widths from 2 to
20 m. The 15 and 20 m samples kept the ordinary grid.

### Recreate the geometry

Use the [Phase 134](#phase-134-fewer-road-quads-with-the-same-junction-boundaries)
eligibility, mouth, bank, precision, UV and validation rules. In
particular, exclude Exact paths, fitted road widths, nonuniform
transverse sampling, custom spans and refined curvature sampling as
before. Define $d=W/16$ in metres. Let $h$ be the physical rise in
metres and $k$ the crown's half flag in $\{-1,0,1\}$. Measure $x$ from
one curb in units of $d$. The exact elevation and its quadratic
coefficient are

$$
K=\frac{h}{64(1+|k|)^2},\qquad
F(x)=z_0+h-K\bigl(x-8(1+k)\bigr)^2 .
$$

1. Before finding runs, require each station step $s$ to satisfy
   $s\geq\max(0.8d,100K)$ in addition to the normal-change bound
   $0.675d\,\lVert\Delta n\rVert\leq0.00425$ m. Lock the two
   end intervals. Use runs of at least ten qualifying intervals and
   at most 64 runs per part. Each run keeps its two full bounding
   rows. This excludes short steps through tight curves where a
   transition could introduce a visible change in longitudinal grade.
2. On each reduced row use the cuts
   `[0, 1.2, 2.9, 4.6, 6.3, 8, 9.7, 11.4, 13.1, 14.8, 16]`.
   Keep the exact heights at 0, 8 and 16. Use $F(x)+0.64K$ at the
   other eight new samples. Apply display exaggeration afterwards.
   The addition is 0.8 mm for a full 80 mm crown and 0.2 mm for a
   half crown. Keep the analytical profile used for attachments, all
   original full rows and both physical edges unchanged.
3. Match the eleven cuts to full-row indices
   `[0, 1, 3, 5, 6, 8, 10, 11, 13, 15, 16]`. The four intervals
   starting at 0, 5, 10 and 15 connect one to one. Each group of
   five full vertices starting at 1, 6 or 11 connects to its three
   reduced vertices using the existing six-quad tile. For A B C D E
   on the full row, M N O on the reduced row and P Q R inside,
   the faces are ABPM, BCQP, CDRQ, DEOR, MPQN and NQRO.
4. The P Q R cuts are respectively `[2, 2.9, 3.8]`,
   `[7.1, 8, 8.9]` and `[12.2, 13.1, 14]`. Their station fractions
   from the full row toward the reduced row are `[0.53, 0.41, 0.53]`
   for each group. At each cut, interpolate the two original XY
   frames and the UV station. Use **exact** $F(x)$ at these nine
   vertices. Reverse the winding at the far end. Each transition
   costs 22 quads. A run of $L$ steps saves $6L-24$ quads before
   reducing longitudinal samples.
5. For each existing group of four affine steps inside the reduced
   rows, test columns $j=0,1$ in this order on one side and mirror
   the selection on the other. The candidate transverse pitch $p$
   is $1.2d$ or $1.7d$ respectively. Use the first satisfying
   $s\leq0.75p$ and $p\leq2.4s$. Otherwise keep all ten cells per
   step. As in Phase 134 keep all outer columns and use only rows
   0, 2 and 4 inside the two rotated tiles. At stations 1, 2 and 3
   place the auxiliary vertices at fractions `[0.50, 0.35, 0.50]`
   from the outer to the inner line of the tile. Interpolate the
   entire existing planar strip including height and UV. Each group
   saves a further $12-4j$ faces. Never skip curb stations.

### Why the height correction is bounded

Sampling the parabola exactly at all ten-interval cuts increased
the error of Blender's smooth normals near the curbs. At 6 m width
on a 100 m straight road, the area-weighted RMS angle rose from
0.0389° on the regular grid to 0.0583°. The correction moves the first chord slope
closer to the curb tangent. A full crown's physical curb chord on
the 6 m example changes from 5.00% on the regular grid to about
5.11% inside the reduced rows. The analytical tangent is 5.33%.
This is a bounded approximation of the original profile. It does
change the heights of new interior vertices relative to exact samples.
The original first cell at each mouth keeps its original slope.

For any convex interpolation weights in a face, let $X$ denote the
cut coordinate with those weights and $b$ the added elevation. Then

$$
E[F(X)+b]-F(E[X])=E[b]-K\,\mathrm{Var}(X).
$$

All lateral spans are at most 1.7. The variance is at most
$1.7^2/4=0.7225$, and $0\leq b\leq0.64K$. Interpolation therefore
stays within the original $0.7225K$ limit on either diagonal. In a
rotated panel use the two parent chord endpoints for this argument.
The first corrected cut is at least 1.2 units from any crown peak,
so $0.64K$ cannot raise it above the crown. The taper triangles
implicit in the four tangent planes give a largest absolute station
derivative of $1.981652K/s$ rounded up, below 2% under the step rule.
This is a derivative in station and offset coordinates. Continue
checking the actual world-space tangent planes as well.

### Evidence on captured city roads

The comparison uses the Phase 134 station frames. Charge unchanged
roads at their original size. The normals comparison uses the same
890 Beijing and 1,564 Bergamo roads in both columns, including roads
that revert to regular sampling. Blender 5.2.5 measured the angle
against the analytical normal using the same area quadrature as
Phase 134.

| City | Regular road quads | Phase 149 road quads | Proposed road quads | Regular → proposed RMS angle |
|---|---:|---:|---:|---:|
| Beijing | 2,012,480 | 1,510,044 | 1,351,318 | 0.05118° → 0.04210° |
| Bergamo | 3,125,792 | 2,448,584 | 2,263,124 | 0.05816° → 0.04820° |

The candidate changed 882 and 1,507 roads respectively. Across those
roads the stored median edge ratio was 1.643 and 1.595 respectively.
The corresponding 95th percentiles were 4.644 and 4.660. All 665,180
boundary samples on those roads matched, including XY, Z and UV.
Every checked edge paired after closing the outline, Euler counts
matched, and both coordinate precisions passed the shape and slope
checks. There were no reversed transverse gradients in the stored
station and offset coordinates. The largest measured absolute
station slope was 1.969%, the largest physical face slope 15.36%
on narrow roads within their own crossfall allowance, and the XY
interpolation plus rounding bound stayed below 4.42 mm. No road's
peak vertex or sampled normal error increased over the regular grid.
The largest individual increase in surface RMS was 0.00012° rounded
up. The worst two Bergamo faces above 6:1 remained in unmodified
full rows on Section 1389, outside the compact runs.

These are isolated design experiments. They establish neither a new
import time nor acceptance of the integrated backend. The guarded
Blender run used `phase150_more.py city3 qualified m` with
`phase150_city3.py` and `phase150_shape5.py` under the street
artifacts directory. The formulas above define the construction
independently of these temporary drivers.

### Implementation and outstanding tests

Version the road task and distinguish this recipe in the saved
metadata. Preserve interpretation of unversioned `compact_rows_v1`.
Store full rows first, then reduced rows with 11 vertices, then nine
auxiliary samples per transition in the stated order, then panel
vertices. As before, remove unused interior vertices on odd panel
rows. Use the new fractions for station recovery in `row_layout` and
the independent UV check in `tests/check_street_uv.py`. Exercise old
and new recipes, the 6 m shape regression, varying widths, both half
profiles, the short-step fallback, terrain, partial Bundle caps,
Update, save and reopen, and both scheduling modes. Retain the full
grid on failed safety checks.

The discovery run began before the Phase 149 changes. It ran 1,691
tests in 2,755.217 s with ten failures and six errors, including subtests
and one class setup error. Phase 149's focused rechecks covered six
of those reports. In addition to the compact road case, independently
recheck the following modules on the integrated build.

- `test_python_street_ordinary_ports` rejected a retained-circle fillet.
- `test_python_street_physical_port_bindings` expected the previous
  task suffix in two policy variants.
- `test_python_street_retained_contacts` expected rejections in
  two cases. One missing rejection also caused a secondary error.
- `test_python_street_source_root_templates` failed setup on a missing
  `group` key, so its four tests did not run.
- `test_python_street_terminal_prefix_plan` reported two physical
  slope failures, including the reversed and transformed case.

The discovery traceback is in `phase147_discovery_tail.log` in the
same artifacts directory. The suite needs a fresh run after repairs.

## Phase 149. Integrated guide correction and physical mesh restoration

The isolated backend digest is
`7517e00a025bae97b5abb5375975da6904c9d7b383a9b0075f04cea6e403e9a0`.
[Corner tips](../way/street_network/python_backend/corner_tips.py)
implements Phase 148 on assembled standalone junctions with collapsed
bands. The new surface task version is `22-corner-tip-angles`. The
planar seed stays unchanged. Each proposal checks both coordinate
precisions and every incident face before writing shared XY coordinates.

The integrated crop replay matched the prototype to 1e-11 m at both
Beijing sites, all four resolutions and both exaggerations. All 16
cases kept the original face indices, boundary coordinates, vertex
heights and peak slopes. The smallest stored corner sine was 0.03218.
Stored spill depth was zero. In double precision the largest residual
was 4.45e-16 m or less. Use the Phase 145 launcher with
`bp tipcheck b` and a fresh tag for repeats. The reference
`phase149_base.npz` was produced with `bp tipref base` on Phase 142.
The integrated report is `phase149_b.json`.

A released compound pavement formerly rebuilt with the default height
policy, producing coordinate differences up to 9.36e-9 m in the paired
fixture. The private physical rebuild now uses the fresh surface task's
dispatcher, including the original source heights. All 18 tests across
corner tips, merged hydration and progressive preparation passed.

The older dimensional reserve fixture now uses STRICT to reach that
fallback. A separate STYLE test checks the earlier local width solution.
The strict recipient test verifies both exact 2 m arcs and the original
rejection when the arc pair is unavailable. The 12 tests in dimensional
mouth reserve, dimensional recipient leads and bank arc pair passed.

### Remaining regression and qualification work

The broader discovery run began before these edits. Its 40 m straight
road with 6 m width failed the existing edge ratio below two in
`test_python_street_core`. On this fixture the regular layout uses
928 faces and peaks at 1.839. Compact rows use 616 faces but the median
ratio rises to 2.299 and the maximum to 5.659. Of the 616 faces, 432
reach or exceed two. The worst cell pairs a 1.379 m longitudinal edge
with a 0.244 m transverse edge in a rotated panel. The effect also
occurs on other widths. Investigate the transverse spacing, transitions
and rotated panels together. Retain the quality assertion and compare
quad savings at equal mouth and curb sampling.

Full-city timing, visual checks, UVs and schedule parity still refer
to the earlier build. Repeat qualification after the remaining fixes.
Keep the historical Bergamo limitation in Phase 146.

## Phase 148. Opening a pinched corner without moving the road edge

**Design experiment on the unchanged Phase 142 backend.** The first
quad of a collapsed half-profile spans two curves with a common tangent.
The first interior guide vertex and the first curb vertex nearly
coincide. A low angle remains possible even when all four edges have
similar lengths. At Beijing 35 the angle at the tip itself is below
the target with the guide fixed. Moving only an interior point of the
band cannot change that angle. Moving the first guide point alone
can pinch the next cell at higher resolutions.

The proposed correction moves a few **shared internal** samples across
the long diagonal. The band and core refer to each guide point by the
same assembled vertex index. The tip, actual road edges, approach rows,
crown anchors, heights, winding and connectivity stay fixed. Vertex
heights still belong to their original parametric samples. The small
change in spatial interpolation is measured below.

### Compute one displacement per affected tip

Use assembled, non-planar corner bands and their cyclic Coons blocks.
Test the first quad at a collapsed end, reversing its order at the last
end so the tip is A and the first guide point is D. A double cap has
one such quad in each half. Also test the first core cell at the
common anchor of two guides. Keep passing cells unchanged. Trigger at
a minimum signed corner sine below 0.03 in either ordinary or published
coordinates. Only positive original cells qualify.

1. For the tip cell ABCD take a unit normal $n$ to AC in the XY plane,
   pointing toward D. In a band with $N$ rows use $r=Nt$ from the
   first end or $r=N(1-t)$ from the last end. The transverse weight
   is $v$, zero at the physical boundary and one at the guide.
   In a core with $H$ rows use $r=H(u+v)$ and transverse weight
   $(v-u)/(u+v)$, zero at the origin. This separates the two guide
   samples symmetrically.
2. Multiply the transverse weight by
   $\max(0,\min(r,1,(4-r)/2))$. The resulting weight $w_i$ vanishes
   at the anchor and from row four onward. Reject any proposal touching
   a protected sample. Map weights to welded vertices. Include **all**
   incident faces, including those in the adjoining block.
3. Move each participating vertex by $h w_i n$. For consecutive directed
   edges $e,f$ let $a,b$ be the corresponding end minus start weight
   differences. With the planar cross product, the new determinant is
   $J+hG$, where $J=e\times f$ and $G=b(e\times n)+a(n\times f)$.
   There is no quadratic term because both displacements are parallel.
4. For lengths $L=|e|$, $M=|f|$ and target $s=0.032$, require
   $J+hG \ge s(L+h|a|)(M+h|b|)$. For each corner below the target
   form $c=sLM-J$, $d=G-s(L|b|+M|a|)$ and $k=s|ab|$.
   Use the largest of the small roots
   $2c/(d+\sqrt{d^2-4kc})$. Decline a nonpositive $d$, negative
   discriminant, nonfinite value or motion above 5% of the shortest
   local edge. The formula also covers $k=0$.
5. Check every touched cell again, including corners originally above
   the target. Require positive determinants, actual sine at least 0.03
   and edge ratio at most eight in both precisions. Keep the existing
   physical slope checks. The trial also restricted the patch slope to
   the larger of its previous peak and 1% and limited the product of
   displacement and the larger slope to 0.5 mm. An unsupported proposal
   leaves the original geometry intact. Do not send an otherwise valid
   standalone junction into an unrelated compound fallback.

### Numerical results

The numerical crop used the Phase 147 source closure and Blender's
bundled Python. The original resolution 1 vertex and face hashes matched
the saved city. At each exaggeration, 26 cells were below 0.03 across
the eight input meshes. All passed after the change. The table uses
published float32 coordinates converted back to metres at exaggeration 1.

| Site | Resolution | Original minimum sine | Adjusted minimum sine | Largest XY shift | Largest sampled height change |
|---|---:|---:|---:|---:|---:|
| 35 | 1 and 2 | 0.01268 | 0.03255 | 3.04 mm | 0.0155 mm |
| 365 | 1 and 2 | 0.00662 | 0.03227 | 5.93 mm | 0.0577 mm |
| 35 | 3 | 0.00241 | 0.03293 | 3.13 mm | 0.0107 mm |
| 365 | 3 | 0.00297 | 0.03231 | 4.51 mm | 0.0263 mm |
| 35 | 4 | 0.00094 | 0.03240 | 2.52 mm | 0.0068 mm |
| 365 | 4 | 0.00179 | 0.03218 | 3.54 mm | 0.0138 mm |

At resolution 1, each junction moved 18 internal vertices and affected
34 quads. At resolution 4 the core correction was also needed at 365.
Boundary coordinates, all vertex heights and face indices matched
exactly. Peak slopes were unchanged and the drainage check found zero
spill depth. Each affected face supplied a 7 by 7 bilinear grid for
height queries in both directions. The largest change in the direction
of a stored quad's diagonal-cross normal was 0.097° or less at 1× and
0.945° or less at 10×. This is a geometric diagnostic. Rendered shading
and UV publication still need checking after integration.

Reproduce from the isolated tests directory with the Phase 145
environment and `phase144_launch.py bp tip a` using an unused final tag.
The driver `phase144_tip.py` and report `phase148_a.json` are under
`artifacts/streets/junction_layout`. The prototype compares numerical
surfaces before downstream Bundle processing. It measures no city timing.

### Integration decision

Use this direct correction on eligible standalone junctions. Keep the
planar seed and physical footprint solvers unchanged. Collect candidate
face indices during assembly, skip ordinary passing tips cheaply and
limit work to a bounded neighborhood. Modify shared guide samples once,
before UVs, slope metadata and the height query are built. Version the
junction surface task for Update. Exercise both cap orientations, double
caps, the core, unchanged controls, rejection, transforms, small edits,
resolutions 1–4, publication precision and both import schedules. Check
the resulting city meshes against Phase 142. Retain the Phase 146
historical timing decision.

## Phase 147. Checking the shape of stored corner bands

The Phase 142 source digest still matches the isolated checkout. The
four reopened-scene reports passed and recorded complete ground coverage.
The two schedules agree on all recorded part fields for 1,479 Beijing
parts and 2,963 Bergamo parts, including normals, materials and UVs.

A positive determinant and a longest-to-shortest edge ratio below eight
can still allow a very thin diamond. In the stored XY plane, for every
pair of consecutive face edges compute the signed determinant divided
by the product of their lengths. Compare the smallest result in each
quad to the 0.03 threshold used by the compound chart solver.

| Junction pavement | Quads inspected | Below 0.03 | Lowest sine | Maximum edge ratio |
|---|---:|---:|---:|---:|
| Beijing | 508,168 | 4 | 0.006616 | 7.959 |
| Bergamo | 1,256,260 | 0 | 0.032983 | 7.986 |

Beijing 35 and 365 each have two such faces. Both meshes have identical
position and face hashes back to Phase 98. They share Section 14. A crop
with the two sites, the incident Bundles and their connected Sections
reproduces both published meshes exactly. Stop after the two pavement
products because the crop lacks the remote Bundle junctions.

The four affected bands all use guide weight 1 at collapsed ends.
Each lower existing weight in the menu inverts at least one quad.
An isolated trial forcing the general chart fallback raises the minimum
sines to 0.368 and 0.151 but changes the boundary sampling. At 365
a shared XY boundary point changes height by 13.53 mm and the peak
slope rises from 11.22% to 13.00%. Keep that trial out of production.
Investigate a local change to the cells at the collapsed end while
retaining the complete profile, exterior and adjacent sector seams.

Diagnostics in `artifacts/streets/junction_layout` use the Phase 142
environment. Run `phase147_launch.py read bg_a bg` and
`phase147_launch.py read bj_a bj` with fresh output tags for a repeat.
The existing reports are `phase147_bg_a/angles.json` and
`phase147_bj_a/angles.json`. Run `phase147_bands.py` from the isolated
tests directory for the numerical comparisons.

## Phase 146. What the 10× measurements establish

**The Bergamo full-city speedup is unknown for both intersection
measures.** Keep the accepted historical record and the completed
measurements below. The decision was to leave the historical solver
unchanged and forgo a supplementary benchmark that would continue
past rejected intersections.

| Fresh workload | Current surfaces | Current surfaces, planning and junction grass | Surface speedup | Combined speedup |
|---|---:|---:|---:|---:|
| Beijing, blocking | 197.77 s | 251.11 s | 15.54× | 13.94× |
| Bergamo, blocking | 613.56 s | 864.14 s | Unavailable | Unavailable |
| Three synthetic networks, median | 0.30654 s | 0.36610 s | 11.06× | 10.13× |

These are Phase 142 task sums. Both measures count retries and fallback
inside the original task clocks. Beijing uses one completed dev138
blocking reference (3,073.745 s and 3,501.486 s). The synthetic figures
compare medians over eight alternating fresh process pairs. Six of
eight combined pairs exceeded 10×. The separate end-to-end import
times and progressive measurements are in Phase 142.

### Why there is no Bergamo ratio

The accepted [Phase 97 reference](#phase-97-accepted-historical-reference-for-bergamo)
is **8,707.83 s of elapsed numerical work until failure**. The historical
solver stopped at roundabout 483 in component 7. That component contains
688 of the city's 2,185 Sections. Its log includes work outside the two
timing measures and ends before completion. It supplies neither historical
task sum. Dividing 8,707.83 by either current task sum would mix different
workloads and clocks.

The [Phase 143 comparison](#phase-143-comparing-the-completed-part-of-the-bergamo-run)
shows a 19.12× improvement over the completed interval from the first
plan to the start of surface 483. This interval includes 32 completed
surface tasks and intervening work. It cannot be extrapolated to all
1,116 surfaces. Seven other archived Bergamo imports labelled dev138
had partial coverage and differed from the accepted Beijing implementation
fingerprint.

The current solver completed all 35 components and published 2,963 parts
and 3,870,793 quads in each Blender mode. The reopened blocking and
progressive scenes agreed. Phase 145 also reproduced all 853 parts of
component 7 with Blender's bundled Python, including ordered faces,
positions and UVs. These checks establish current coverage and parity.
The 10× target remains **unverified for Bergamo**.

A separate seven-Section diagnostic at junction 1673 reproduced the
current city's 988 vertices, 901 ordered quads and UVs. The archived
solver reached the same 194-point input loop. Its diagnostic was
stopped without a result. Neither crop contributes to the table.

## Phase 145. Replay using Blender's Python distribution

The full replay passed. All 853 parts and 899,941 quads matched both
saved import modes in every checked field. This accounts for all 22
topology differences seen with the standalone runtime. It includes
the grass at 147, the separator at 8 and the pavements at 318 and 468.
The unchanged Update rebuilt zero tasks. The worker used 670.77 MiB
peak resident memory and completed 5,040 tasks. Surface tasks took
359.51 s and the total including planning and junction grass was
521.31 s. The full numerical preparation took 609.89 s. Use these
times for this runtime only. The accepted historical Bergamo run
failed before the full component completed.

The report is `phase22_phase145a_bg_7_production_block.json`.

The Phase 144 launcher runs the numerical backend with the bundled
Python 3.13.13 and NumPy 2.3.4. The phase144_parity.py worker uses
the Phase 143 preparation and memory guards. Its observer reads the
fresh result after the unchanged Update and hashes the arrays in
Blender's storage formats at one scene unit per metre. The comparison
covers counts, float32 XYZ, int32 loop indices, quad sizes and all
float32 UV layers. The Phase 142 scene audits cover Blender-specific
properties such as corner normals and materials.

Component 2233 passed all five checks for all four parts and 3,644
quads in both Blender import modes. Independent in-memory changes to
each field, an omitted part and an extra part were detected. The
verifier checks the two reference files by SHA-256, input identity,
backend digest, task order, timing totals and unchanged Update.

Use the Phase 143 environment and isolated tests directory. The control
is already recorded. Run the first command to check it. For the large
component use a fresh output tag, then pass its suffix to the verifier.
Keep the verifier output if any differences appear.

```powershell
& $py -B -s "$o/phase145_check.py"
& $py -B -s -u "$o/phase144_launch.py" bp parity bg 7 block production phase145a
& $py -B -s "$o/phase145_check.py" 145a
```

The large replay covers 5,040 tasks and 853 parts. Phase 143 remains
the paired numerical timing environment for the historical comparison.

## Phase 144. Sensitivity of the initial mesh to the numerical runtime

The Phase 143 comparison used Python 3.12.14 with NumPy 2.3.5 and
SciPy OpenBLAS for the numerical replay. Blender 5.2.5 supplies Python
3.13.13 and NumPy 2.3.4. Both used the Phase 142 backend digest. The
two Blender schedules matched exactly. Comparing Phase 143 to Blender,
831 of 853 parts matched counts and face indices, 11 differed in counts
and another 11 differed in ordered face indices alone. The total rose
from 898,566 to 899,941 quads across those environments.

### Controlled replays

Of the 20 affected pavement owners, 16 reproduced the stored Blender
face order using Blender's bundled Python on the same standalone Phase 64
plan. These include 27 and 483. Junctions 597 and 4607 required fresh
upstream geometry. Three incident Sections sufficed at 597. At 4607,
include connection 141 and Section 1294 to obtain the four
Sections used for this crop. Both cropped replays matched their respective full
runtime face orders. The remaining saved-plan discrepancies are 318
and 468. The grass at 147 and separator 8 also need fresh verification.

At 2054 the two initial 601-quad charts differed in **one coordinate**
by 2.27e-13 m. After 300 fixed-rim iterations the maximum component
difference was 55 mm. Repair accepted 601 faces in the standalone
environment. Blender's runtime used a 430-face alternative. Substituting
only the starting XYZ from the bundled runtime into the standalone fit
made the subsequent three fitted XY results and final faces identical
to Blender's. The largest residual XYZ difference was 2.78e-17 m.

In an isolated experiment, expanding two-dimensional dot products in
both scalar and batched RadialTransition into two multiplies and an
addition reproduced Blender's connectivity for 27, 147, 476, 483, 1688,
1710, 2054 and 2581. The ninth trial, 597, still differed. Its initial
rim already differed by 1.14e-12 m between the two fresh crops.
Changing the arithmetic inside the chart alone has limited reach.
These experiments isolate numerical sensitivity. Several runtime
components change together, so attributing it to a particular BLAS
implementation would require further controls.

### Physical samples on four affected pavements

These are maxima across both directions of vertex and bilinear
face-centre comparisons using street_surface_comparison.py. The p95
column gives the larger directional percentile. Angular values use
geometric corner normals. All samples located successfully. The
largest sampled outline deviation was below 1e-8 mm and the drainage
test found zero spill depth on each mesh.

| Junction | Standalone quads | Bundled quads | Height p95 (mm) | Height max (mm) | Normal max (degrees) |
|---|---:|---:|---:|---:|---:|
| 597 | 1,902 | 1,902 | 0.04 | 1.02 | 0.32 |
| 4607 | 1,614 | 1,614 | 0.19 | 1.58 | 1.10 |
| 2054 | 601 | 430 | 1.68 | 5.03 | 3.17 |
| 2581 | 2,501 | 4,562 | 1.35 | 9.61 | 8.08 |

### Reproduction and next comparison

The diagnostic files live beside the Phase 143 artifacts. From the
isolated tests folder run `phase144_launch.py bp local 2054 2581 483 27`
using the Phase 143 host interpreter. Select `py` for the standalone
runtime. Use `py job explicit 2054 2581 483 27` as the arguments to
the same launcher for the arithmetic trial. The local seed records
are `phase144_seed_{py,bp,pybp}_2054.npz` and
`phase144_seed_{py,bp}_2581.npz`. Use `phase144_crop_{py,bp}_597.npz`
and `phase144_subset_{py,bp}_4607.npz` for the fresh crop pairs.
The larger crop includes the connected Section. Use fresh output
tags when collecting new seed or crop data.

Keep the historical timing comparison on its matched Phase 97 and 143
runtime. For Blender parity, replay the complete Phase 21 inputs in
the bundled Python interpreter using phase144_launch.py, first 2233
then 7. Use the existing Phase 143 worker's memory and timing guards.
Register the bundled blender.crt and blender.shared DLL directories
before importing NumPy, as in phase144_base.py. Check every part against
both stored Blender schedules using published float32 XYZ, UVs,
int32 face indices and vertex and face counts. Retain the full list
of differences. This comparison should use the original arithmetic
of the Phase 142 checkout. Any change to production fitting requires
fresh geometry and performance qualification.

## Phase 143. Comparing the completed part of the Bergamo run

The completed numerical worker on component 7 recorded 347 surfaces
and 853 parts. The exact input and task sequence passed verification.
Peak resident memory was 666.84 MiB. The unchanged Update rebuilt zero
tasks. Fresh preparation took 536.06 s, of which 307.30 s were surface
tasks and 460.80 s included planning and junction grass.

| Progress window | Historical seconds | Current seconds | Elapsed ratio |
|---|---:|---:|---:|
| Plan 0 to surface 23 | 2,735.960 | 153.552 | 17.82× |
| Surface 23 to surface 483 | 3,071.602 | 150.133 | 20.46× |
| Plan 0 to surface 483 | 5,807.562 | 303.685 | 19.12× |

Historical surface 483 failed after 2,859.05 s. The current surface
task completed in 7.31 s and produced 5,798 quads. The verification
against Blender failed. A diagnostic comparison with the blocking
Blender run found 22 of 853 parts with different vertex or quad counts
or ordered face indices. For example, Blender produced 5,810 quads at
483. Investigate these differences before treating the elapsed ratios
as qualification evidence. The full-city historical ratio remains
unavailable because dev138 stopped at 483.

The Phase 97 dev138 blocking record for component 7 covers 688 Sections.
Its last progress event starts surface 483. The direct quad chart then
exhausted its layer budget. Preserve the accepted 8,707.83 s elapsed
reference and both original files. No further dev138 city run is needed.

For the Phase 142 backend, all 35 Phase 21 Bergamo inputs round-tripped
with their original normalized hashes. Full serialized hashes matched
the Phase 95 blocking records. The provider order before and after
Bundle alignment agreed with Phase 95 blocking and both Phase 142
Blender schedules. Phase 97 previously checked dev138 against Phase 95.
The 34 historical progress labels exactly match the first plan and
first 33 surface starts in component 7. The component has 347 surface
tasks in total. Matching labels alone say nothing about mesh equality.

### Historical elapsed intervals for the next numerical replay

| Start | End | Elapsed seconds | What was observed |
|---|---|---:|---|
| Plan 0 | Surface 23 | 2,735.960 | Planning and preparation of the first mouth |
| Surface 23 | Surface 483 | 3,071.602 | 32 completed surface tasks with intervening work |
| Plan 0 | Surface 483 | 5,807.562 | Both preceding intervals together |
| Surface 483 | Exception | 2,859.048 | Failed attempt and exception handling |

These are differences of elapsed timestamps rounded to milliseconds.
The first 41.217 s precede the plan. The intervals include intervening
work such as grass, mesh assembly, mouth preparation and callback overhead.
The two completed intervals, their sum and the failure must remain
distinguishable. Do not double count the sum. A comparison of these
intervals cannot certify either whole-city intersection timing target.

Use a fresh blocking process with the Phase 97 environment, input,
performance request, progress filter and memory guards. Load the
Phase 142 backend from the isolated checkout and verify its digest.
Use new report names. Check component 2233 first, then run component 7
to completion including the unchanged Update. Require the exact ordered
historical prefix and full Phase 95 task order. Compare completed work
at the same starts. Record the start of junction_grass:483 in memory as
the first checkpoint after the successful surface. Report elapsed time
through this point alongside historical time through failure, with each
outcome explicit. Retain the current task clocks separately. Do not
divide historical elapsed intervals by Blender task timers.

Evidence under `artifacts/streets/junction_layout` (SHA-256):

* `phase22_phase97a_bg_7_production_block.log` — `11df2baa0508f46727da52fccfd6674a55c037b48a403bf4467feb56c9413684`
* `phase22_phase97a_bg_7_production_block.json` — `4d217fab70152db9d197707f283bcc4d2840f4462f4cce3b53284c6bb34ab15a`
* `phase21_inputs/bg_inputs.json` — `2100b80013774fb0c74f1496ec86ee63f1723e211844bc7a872fac7f89d30d8f`
* `phase97_run.py` — `55047303c99d41ef3aada1133efb650b0fe09d60d4307f4f33d31a46940783a5`

### Driver and control result

The new worker and verifier are in the same artifact directory.
Component 2233 passed. Its junction 4468 had identical historical
and current position, face and UV hashes. The three roads went from
3,232 to 2,636 quads in total. All four current parts matched both
Phase 142 Blender schedules in vertex counts, quad counts and ordered
face indices. The Blender comparison checks connectivity only. The
verifier rejected independently altered input hashes, task order and
road connectivity in memory.

Use the Phase 97 Python environment from the isolated tests directory.
The control already exists. The first command verifies it. Run the
second command only once with an unused output tag and no other worker
running. The last command checks the control and the large component.
The verifier takes the numeric tag suffix, including its final letter.

```powershell
& $py -B -s "$o/phase143_check.py"
& $py -B -s -u "$o/phase143_run.py" bg 7 block production phase143a
& $py -B -s "$o/phase143_check.py" 143a
```

Here `$o` is the junction_layout artifact directory and `$py` is
the Python 3.12.14 executable. Use hash seed zero and one thread each
for OpenBLAS, MKL and OpenMP. The worker refuses existing reports
and progress logs. Keep unfinished logs and inspect the process before
considering another attempt.

## Phase 142. Integrated curb ownership and direct evaluation

The isolated checkout now implements Phase 141 with a validated chord
type and source height policy `15-visible-native-leads`. Backend digest
`9b1cb1bae85646f2a453ef67ab6ef6f861b73abac13e098f1a256827e1703717`.
The original branch and development branch shared commit bf4a2561.

The integrated replay matched every stored float32 coordinate and
ordered face of the five Phase 132 junctions in the next section.
All 30 tests in ordinary construction, compound routes, native curb
conditions and boundary jet pieces passed. Two polynomial tests emitted
NumPy conditioning warnings. Coverage includes reversed lead intervals,
construction extensions, collapsed chords, a mixed-height hole, an
overridden port, full resolver agreement and fresh versus Update.

Series I repeated the three synthetic networks in eight alternating
fresh process pairs with the Phase 141 input and fingerprint checks.
Each table entry uses the median of the three-network sums in seconds.

| First evaluation | dev138 | Integrated | Ratio of medians | Median paired ratio |
|---|---:|---:|---:|---:|
| Surface tasks | 3.38966 | 0.30654 | 11.06× | 11.01× |
| Including compound planning and junction grass | 3.70908 | 0.36610 | 10.13× | 10.11× |

Six combined pairs exceeded 10×. The range was 7.30× to 10.31×.
All runs count, including the slow sixth pair. The median for all
fresh generation work fell from 4.62815 to 1.14694 seconds (4.04×).

### Beijing city qualification

| Import mode | Surfaces (s) | With planning and junction grass (s) | Full import (s) | Peak private MiB |
|---|---:|---:|---:|---:|
| Blocking | 197.77 | 251.11 | 811.76 | 1,882.62 |
| Progressive | 182.15 | 239.96 | 901.82 | 2,071.41 |

Both modes passed the independent reopened-scene audit and produced
identical output fingerprints. Each processed 512 surface tasks and
published 1,479 mesh parts across 10 components, with 2,323,490 quads.
The blocking output matched Phase 139 for every part except junction
1982, whose intended curb profile was restored. Against the accepted
dev138 Beijing blocking reference, the two task totals improved by
15.54× and 13.94×. The blocking log reported NumPy conditioning and
thumbnail-write warnings.

### Bergamo city qualification

| Import mode | Surfaces (s) | With planning and junction grass (s) | Full import (s) | Peak private MiB |
|---|---:|---:|---:|---:|
| Blocking | 613.56 | 864.14 | 1,618.09 | 3,059.50 |
| Progressive | 607.36 | 815.45 | 1,768.11 | 3,022.32 |

Both modes passed the independent reopened-scene audit and matched
output fingerprints. Each processed 1,116 surface tasks in 35 components
and published 2,963 parts with 3,870,793 quads. Compared with Phase 139,
only junctions 1436, 1852, 2125 and 2794 changed. The restored profile
at 2125 added 20 quads. The progressive save reported a thumbnail-write
warning. The full-city dev138 run failed on Bergamo, so these results
establish current performance and coverage with no historical city ratio.

The four run directories, their independent audit directories and
`phase142_series.log` preserve the evidence under the street artifacts
directory. Both imports stayed below the 3.25 GiB process limit.

Evidence in `artifacts/streets/junction_layout` includes
`phase142_scope.log`, `phase142_bench.py I old,dev 8 0` and
`phase142_order_I*.json`. Use a new letter when repeating the benchmark.
For city qualification run `python -u -B -s phase142_series.py bj bg`
with the absolute script path from the isolated checkout's tests directory
and the Phase 140 environment. The driver checks the digest, uses the
isolated factory profile, reserves 1 GiB and caps Blender at 3.25 GiB.
It reopens each saved file, audits geometry and compares both schedules.
Inspect any incomplete output folder before a restart.

## Phase 141. Preserve exposed curbs and reuse exact boundary samples

**Design experiment.** The checkout still has the Phase 139 backend
(`0288c157c355aaeed85b8979728f533bab31e55b0ee80f64b0660acd397939ab`).
The following changes ran in separate Python packages under the street
artifacts directory. The five city replays used the actual prepared groups.
The timing experiment used three complete synthetic networks.

### Which internal profiles survive

A connecting street can lose both transverse entrances to a combined
junction and still contribute a visible length of curb. Removing its
crossfall then changes the interior of the junction even when the rim
coordinates are identical. Conversely, counting the short construction
extension beyond the tangent points would reintroduce a phantom crown
on the close pair of T-junctions.

For an ordinary group with no rebuilt physical layout, augment the
visible Section set in `consumed_profiles` before deciding which whole
Routes can be suppressed.

1. For each original approach, take the largest of zero and the stations
   of its two corner contacts. Call this distance $s_{\max}$ measured outward
   along the approach. Exclude displaced mouths and absorbed approaches
   from this evidence. Keep the existing rules for rebuilt layouts.
2. For each retained curb span, multiply the two label parameters by the
   length of its own boundary curve. Intersect the interval with each
   original approach lead on that curve. Skip intersections of length
   at most 1e-10 m. Use the lead's cumulative distance table to interpolate
   both station values, then sort them as $a,b$ so the test works in
   either direction. A circular arc by itself gives no evidence.
3. If $\min(b,s_{\max})-\max(a,0)>10^{-8}$ m, keep every Section on that
   Route visible. Continue to require all existing ownership, overlap,
   complete coverage and ordinary source checks before suppressing any
   other Route. Feed the same decision to the slope allowance, direct
   resolver and full resolver. Version the source height policy on integration.

| Junction | Retained Section(s) | Longest retained lead per Section (m) | Replayed quads |
|---|---|---|---:|
| Beijing 1982 | 989 | 3.42536 | 711 |
| Bergamo 1436 | 719 | 0.06486 | 394 |
| Bergamo 2794 | 1398 | 0.46425 | 733 |
| Bergamo 1852 | 925 | 3.95233 | 815 |
| Bergamo 2125 | 1060, 1064 | 21.75342, 0.98763 | 4,785 |

The control replay matched all five Phase 139 Blender extracts. With
the new rule, all five matched the saved Phase 132 float32 coordinates
and ordered quad indices exactly. The last row recovers the earlier
refinement and costs 20 quads. This resolves the 22.20 and 23.44 mm
local changes at 1982 and 2125 in the experiment. Keep the 6, 10 and
10.47 m close-pair controls, including split and reversed Sections.
Raising an entirely consumed profile on these controls must leave the
mesh unchanged. The prototype passed the Update and fresh comparison,
the single-owner prefix cases and the direct versus general comparison.

### Recommended construction changes

* Carry the hidden Section set into the ordinary native resolver.
  Preserve the distinction between an original corner fragment and a
  span awaiting a replacement gradient. Use the existing
  `generated_fragment` predicate for the latter. Keep the unchanged
  tests for raw runs, anchor heights, equal crossfall magnitudes, inward
  gradients, continuity, finite values and the vertical envelope.
  Uncertain chains still go to the full transition solver.
* A closed hole with no ports can take the direct path when all its
  generated rules are anchored native corner rules at exactly one
  height with zero slope on both ends. Retain the full solver for
  missing anchors or mixed levels. The divided fixture's 48 edges all
  had height 0.08 m and zero slope. Handling only the hidden connector
  deferred the full resolver import to this hole. Handling both avoided
  that import for the three synthetic networks.
* Reuse the port's authoritative samples for native profile endpoints
  only where the edge computes precisely the same two transverse
  coordinates. Keep the original one-sided sampling for other edges.
  Use the gathered endpoint heights in run checks when available.
  Never read an uninitialized entry for a suppressed rule.
* Normalize physical chord vectors together in the existing bounded
  windows. Keep the original chord parameters, finite and nonzero
  length checks, and scalar replay on ambiguity. Use a typed internal
  result for validated tangents in production. The experimental
  single-element tuple was only a way to pass them through the driver.
  For a batch of constant native corner jets, broadcast the same
  heights and oriented gradients at every sample. Retain the original
  polynomial fit and its independent error and slope tests.
* Keep the field formula and query windows. Changing the batch cap or
  evaluating tanh without the mask did not reliably save time. Leave
  every disk diagonal, drainage, slope, UV and publication check in place.

### Timing and decision

Series H used four fresh interpreter runs per version. It alternated
blocking first and progressive first and reversed the version order.
Each process used one package directory. The historical solver was the
verified dev138 snapshot. The prototype included the changes above.
The driver checked input hashes, attempts, scaled trials, unchanged
Update work, the complete part inventory and scheduling parity. The
prototype also had to match every current synthetic part fingerprint,
including XYZ, face order and UVs. No result or import was moved out of
the measured tasks. The table gives ratios of medians of network sums
in seconds, including failed attempts and fallback.

| Scope | dev138 | Phase 139 | Prototype | dev138 / prototype |
|---|---:|---:|---:|---:|
| First surfaces | 3.44841 | 0.33220 | 0.30274 | 11.39× |
| First surfaces, planning and junction grass | 3.77204 | 0.39032 | 0.36309 | 10.39× |
| Second surfaces | 3.26863 | 0.24343 | 0.24004 | 13.62× |
| Second surfaces, planning and junction grass | 3.48960 | 0.28180 | 0.28008 | 12.46× |

The four first combined ratios were 9.93×, 10.03×, 9.88× and 10.77×.
Their median was **9.98×**. The first combined improvement over Phase
139 was about 27 ms by the table's estimator. The warm difference was
under 2 ms. Treat the combined result as borderline. A separate earlier
four-run experiment with only the ownership and two resolver changes
reached 9.40× combined. Run-to-run variation prevents assigning the
difference between those series to any single optimization.

**Next step.** Integrate the guarded changes with focused tests for
the native lead interval, mirrored and split routes, constant holes,
fallback, endpoint overrides and near-degenerate chords. Repeat fresh
paired measurements with balanced version order, then run guarded
city qualification on the integrated digest. The five local replays
cannot establish city-wide speed or coverage. Keep the historical
Bergamo failure explicit when reporting speedups.

The local evidence under `artifacts/streets/junction_layout` includes
`phase141_bank.py`, `phase141_guard.py`, `phase141_scope.py c`,
`phase141_c/` (four experimental modules), `phase141_single/` (one
complete candidate package), `phase141_equal.py H old,single,dev 4 0`
and `phase141_order_H*.json`. Use the Phase 140 environment, the isolated
checkout's tests directory and a new series letter for fresh measurements.
The complete experimental package digest was
`2065750d98fe978f04a33d33331ce18a68ddf339c30214265103995c14f20669`.

## Phase 140. Saved junction comparisons and fresh timing

The source digest is unchanged from Phase 139. The numerical driver
ran from the isolated tests directory with one OpenBLAS, MKL and OMP
thread, Python hash seed zero and the same performance request as
Phase 132. Four alternating fresh interpreter pairs compared the
verified dev138 snapshot with this checkout. Each process evaluated
the short pair, divided crossing and merging Bundle in both schedules,
alternating which schedule went first. All retries remain charged.
The table reports ratios of medians of the three-network sums.

| Scope | dev138 seconds | Phase 139 seconds | Speedup |
|---|---:|---:|---:|
| First surfaces | 3.31055 | 0.34189 | 9.68× |
| First surfaces, planning and junction grass | 3.63407 | 0.40324 | 9.01× |
| Second surfaces | 3.20879 | 0.24546 | 13.07× |
| Second surfaces, planning and junction grass | 3.44128 | 0.28512 | 12.07× |

**The fresh target remains open.** Compared with Phase 132, the current
first combined median fell by about 1.6 ms while the historical median
fell by about 427 ms. The current build needs to save about 40 ms on
the matched first combined measurement. Each pair checked inputs,
attempts, scaled trials, unchanged Update work, part inventory and
schedule parity. The previous synthetic fingerprints remain checked
except for intentionally compacted road and Bundle meshes and the
short pair's XYZ changes. Exact parity between schedules covers those
parts too.

Two additional import traces saw 67–70 ms of Python module loading in
the measured first tasks. The short pair alone accounted for 62–64 ms,
including 19 ms for source_curb_conditions, 13 ms for native_curb_rules
and 4 ms for consumed_profiles. The warm profiler attributed 1.4 ms
to six calls to consumed_profiles. Consider supporting hidden fragments
in the native resolver, with the same checks as the full resolver.
Avoid shifting import costs outside the timer. Other measured costs
include field evaluation, boundary samples and quad ring construction.

### City timing attribution

The same task keys occur in both generations. In Beijing blocking,
449 of 512 surface tasks ran longer. The one changed junction accounted
for only 0.21 s of the 38.52 s increase. In Bergamo blocking the four
changed surfaces together became about 2.4 s faster, despite the
53.67 s total increase. Bergamo component 7 accounted for 25.5 s of
the 26.2 s increase in blocking planning. In progressive runs, Beijing
185 and Bergamo 318 alone increased by 21.48 and 44.43 s respectively.
This comparison localizes time differences. One measurement per build
and mode cannot establish whether those tasks would repeat them.

### Geometry of the five changed junctions

The guarded reader reopened both generations of the blocking scenes
at 1×. The complete sets of stored XYZ boundary vertices match exactly
for every pair. Bidirectional sampling at vertices and quad centres
missed no points. UV differences at centres were below 4e-13, and
graph depression fill was zero before and after. Normals below are
calculated from the stored quads. Height differences are absolute.

| City and junction | Height p95 / max (mm) | Max normal change | Peak slope before / after |
|---|---:|---:|---:|
| Beijing 1982 | 6.98 / 22.20 | 3.60° | 17.38% / 17.38% |
| Bergamo 1436 | 2.72 / 12.44 | 3.16° | 17.52% / 17.52% |
| Bergamo 2794 | 4.74 / 13.24 | 1.63° | 9.98% / 9.99% |
| Bergamo 1852 | 3.98 / 7.44 | 0.74° | 9.49% / 9.96% |
| Bergamo 2125 | 3.85 / 23.44 | 2.25° | 9.83% / 5.81% |

The first two have 16% incoming crossfall and retain their 17.6%
allowance. At 2125 the earlier projection reported a depression and
required refinement. The new surface passed without that extra step,
saving 20 quads and reducing the peak edge ratio from 7.87 to 7.75.
The significant local height differences at 1982 and 2125 warrant
review of the physical profile evidence before visual sign-off.

Evidence under `artifacts/streets/junction_layout` includes
`phase140_bench.py A old,dev 4 0`, `phase140_order_A*.json`,
`phase140_order_T*.json`, `phase140_profile.log`, `phase140_times.py`,
`phase140_read.py`, `phase140_compare.py` and
`phase140_geometry/compare.json`. Use a new output tag for a new run.

## Phase 139 city results

The guarded Blender 5.2.5 Beijing runs passed full ground coverage,
reopening, independent mesh audit and progressive versus blocking parity.
The driver checked all 10 components, 7,839 tasks, 512 junction surfaces
and 1,479 published parts. Both scenes have 2,323,490 quads. Times are
seconds for one fresh import per mode. Combined includes surface tasks,
compound planning and junction grass.

| Beijing | Surfaces | Combined | Import | Peak private MiB |
|---|---:|---:|---:|---:|
| Blocking | 198.45 | 249.27 | 846.82 | 1,883 |
| Progressive | 223.19 | 279.65 | 949.13 | 2,130 |

Against the accepted dev138 Beijing blocking reference this gives
15.49× and 14.05× for surfaces and combined work. Both times increased
relative to Phase 133. The comparison does not isolate a cause.
The 503,900 fewer quads break down into 502,436 from 890 roads and
1,464 from one Bundle. The only changed junction part was 1982, with
the same 711 faces and UVs and changed vertex, normal and prepared
height fingerprints. Both modes reported NumPy polynomial conditioning
warnings and a failed thumbnail write. The saved files reopened with
identical scene fingerprints. Evidence is in the Phase 139 driver’s
`controlled_bj_*` and `check_controlled_bj_*` directories.

| Bergamo | Surfaces | Combined | Import | Peak private MiB |
|---|---:|---:|---:|---:|
| Blocking | 738.48 | 976.04 | 1,832.03 | 2,993 |
| Progressive | 765.53 | 1,052.53 | 2,123.41 | 3,029 |

Both Bergamo modes passed the same coverage, scene, audit and parity
checks. The driver exited successfully after checking 35 components,
15,976 tasks, 1,116 junction surfaces and 2,963 parts per run. Both
scenes contain 3,870,773 quads. Both saves reported the thumbnail
warning. The historical solver failed on this extract, so a full-city
speedup cannot be calculated. Phase 133 used less time for both
surface and combined work in both modes.

Compared with Phase 133 blocking, 1,566 roads saved 677,324 quads.
Junctions 1436 and 2794 in component 7 and 1852 in component 18
changed vertex, normal and prepared height fingerprints only.
Component 18 junction 2125 went from 4,785 to 4,765 quads. Check
the five changed junctions across both cities against the earlier
geometry before drawing a visual equivalence conclusion. Use
`phase139_controlled_bg_*` and `phase139_check_controlled_bg_*`
for the Bergamo reports. The fresh matched synthetic benchmark and
an assessment of the timing increases are still outstanding.

## Phase 139. Integrated compound profile ownership

The isolated Python backend now uses `consumed_profiles.py` with
`SOURCE_HEIGHT_POLICY` set to `14-consumed-profiles`. Its source digest is
`0288c157c355aaeed85b8979728f533bab31e55b0ee80f64b0660acd397939ab`.
The original layouts establish the pair of endpoints and complete interval
coverage. The final rim establishes visibility. The builder excludes only
proven hidden profiles from its retained crossfall calculation. Affected
ordinary unions take the full curb resolver, which keeps the external
lead and interpolates across the hidden fragments. Existing source-cycle
and retained-body policies remain in force.

The first numerical run passed 34 tests across compound routes, boundary
conditions, retained source height products and bank transitions. A second
run passed 20 tests across compound routes, absorbed profiles, source cycles
and offset rules. These runs overlap. The new compound route test compares
both Update and fresh generation after changing an internal rise from
80 to 500 mm for 6, 10 and 10.47 m connectors in both orientations.
All six matched the original XYZ and quad arrays exactly. The last case
has only 30 mm of overlapping trims.

The reports are `phase139_focus.txt` and `phase139_coverage.txt` under
`artifacts/streets/junction_layout`. The guarded city driver is
`phase139_series.py bj bg` in the same folder, launched from the isolated
checkout's tests directory. Check all import and reopen records and
the driver's parity comparisons before claiming city qualification.
Phase 133 timings apply only to that earlier build.

## Phase 138. Which profiles control a compound junction

**Design experiment on the unchanged Phase 137 backend.** A road can
determine a junction's width and corner positions even when none of its
transverse profiles survive. In that case the internal crown must have
no effect on the generated height field. An actual retained body or bank
still contributes its physical crossfall. These decisions belong after
grouping and width certification. They leave the street graph and all
shared ownership records intact.

### Two failures with the same cause

In `compound_seam_fixture`, two T junctions consume a connecting street
with a Section split. All four external crowns rise 80 mm. With a 6 m
connector split in the middle, one computed mouth falls at x = 5.25 m
on the other Section. The final rim has no such mouth. The straight curb
from one footprint assigns 5.333% crossfall. The next 140 mm of lead
from the other footprint demand 33.333% when the internal rise is 500 mm.
Both curb heights are zero. The apparent conflict comes from a temporary
profile used to place a corner.

With a 10 m connector split at 2 m and a 6.4 m second Section, the
replacement exterior has just four physical approaches. The 500 mm
internal crown nevertheless raises the slope limit from 10% to
`1.1 × 4 × 0.50 / 6.4 = 34.375%`. One quad reaches 10.44085% before
storage and 10.44089% after float32 conversion. Rounding accounts for
very little of the excess.

### Proposed rule for the Python backend

1. Restrict this policy to ordinary full crowns, one simple exterior,
   original junction layouts, ordinary boundary curves and known route
   maps. Exclude source cycles with a full-width proof, retained body
   targets, Bundle profiles, holes, special bank or terminal constructions,
   mixed source pieces and ambiguous ownership. Preserve the existing
   checks on datum, opposite junction, deferred profile reserves and
   complete source width.
2. Trace the existing oriented Route pieces between **distinct** original
   member incidences. Match the far endpoint in the original layouts.
   Require a real overlapping claim for that pair and full interval
   coverage on every Section by those two members together. Use
   `CompoundSourceCoverage.fully_owned` and the original mouth stations.
   A prefix can be fully owned by only one member. Reject any route whose
   Sections also supply a visible mouth, including aliases. For an
   exterior rebuilt across an absorbed seam, require the entire route
   absent from the physical approaches. Work locally on the member
   layouts and reuse the result within one surface attempt.
3. On an ordinary union, keep the curb XY and all entrance rules. Treat
   the covered arm's offset lead and the generated corner fragments
   incident on that arm as a continuous generated curb between the
   surviving anchors. Keep the opposite external lead. Classify both
   constant and variable generated fragments identically, even when
   neighboring slopes happen to match. Use the existing length-based
   quintic `CurbEdge` interpolation and preserve the original source
   rules for audit. Leave genuine anchor conflicts and inward-direction
   checks in force. The numerical probe lets the native shortcut decline
   such raw groups and uses the full resolver. No global softening is
   needed.
4. Exclude only the proven hidden Sections from the retained crossfall
   maximum. Use the same decision for admission, construction and
   metadata. Keep the 10% floor, the 1.1 margin on incoming and genuinely
   retained slopes, the 3% entrance limit and all grading, drainage,
   storage and rim checks. Version `SOURCE_HEIGHT_POLICY` on integration.
   Never change the authored profiles or remove claims from the plan.

Requiring every point of the lead to be inside **both** owners proved
too restrictive. A 10.47 m connector has just 30 mm of overlapping
trims. The entire route is covered and neither mouth remains. The stricter
test left a 34.40% slope. Replacing the complete curb with the exterior
interpolant also worked geometrically but changed stored samples on
unrelated spans. The local rule preserved the stored reference geometry.

### Numerical evidence and remaining checks

The reference for a hidden-rise edit holds the layout fixed and assigns
an 80 mm internal crown. Peak slopes below use float32 coordinates and
physical heights. Each row uses a 500 mm hidden crown.

| Connector | Phase 137 | Local rule | Quads |
| --- | ---: | ---: | ---: |
| 6 m, equal widths, split at 3 m | Anchor conflict | 7.25255% | 682 |
| 10 m, equal widths, split at 2 m | 34.39905% | 6.33082% | 690 |
| 10.47 m, equal widths, split at 2 m | 34.39825% | 6.17383% | 708 |
| 6 m, no split | 34.83010% | 7.25255% | 682 |
| 10 m, second width 6.4 m, datum 0 m, 1× | 10.44089% | 9.99988% | 554 |

The 6 m split case matched the local 80 mm reference exactly in double
precision for rises 40, 120, 180, 260 and 500 mm in Exact and Smooth
modes. For the unsplit case the same held for 0, 40, 180 and 500 mm.
The 6 and 10 m equal-width cases also matched at resolutions 2 and 4.
All four wide cases at datum 0 and 37 m and exaggerations 1× and 10×
stayed under 10% after storage, with unchanged XY and quads and less
than 0.065 mm of physical Z correction. The retained triangle control
kept its 16% crossfall allowance.

The temporary numerical experiment and log are
`artifacts/streets/junction_layout/phase138_profiles.py` and
`phase138_profiles.txt`. Run the probe from the isolated checkout's
`tests` directory with Python and NumPy. The control failure is
intentional. The probe substitutes methods in memory. It does not
modify the backend or run Blender.

Next, integrate the policy and add regression tests for visibility,
reversed routes, partial ownership, real retained banks, edited input
and restoration. Run the compound route, boundary condition, body
height and transition suites. Check the original Beijing retained
profile case and the matched synthetic and full-city benchmarks, with
Update and progressive versus blocking comparisons. No new city timing
or production qualification follows from this experiment.

## Phase 137. Strict radius repair integrated

The Phase 136 design now runs in the isolated checkout through
bank_arc_pair.py, ordinary_singleton_sources.py and source_curb_conditions.py.
The ordinary planning policy is version 17. The source digest is
`bc4b82e99eaa7b7e68adba6544c53441a2da4ece2d4517a3bde7cf3d1051391b`.
All 18 Phase 136 cases passed on the actual backend. The 6.4 m case
retained the strict 2 m radius and generated 488 quads on the affected
junction, with maximum edge ratio 7.368 and peak slope 6.695%.

The focused suite passed 29 tests across test_python_street_bank_arc_pair,
test_python_street_local_geometry, test_python_street_road_layout,
test_street_terrain and test_street_uv. Coverage includes reversed and
rotated inputs, invalid contacts and cooperative Update versus fresh
blocking generation. Blender 5.2.5 passed the complete check_street_uv.py
run including the 40 cm width edit, forced rebuild and restoration,
terrain, UV layers and reopening all ten fixtures. See
`artifacts/streets/junction_layout/phase135_phase137_full/checks.json`.

A separate run of test_python_street_compound_routes reproduced the
two failing methods recorded in Phase 132. See phase137_routes.txt.
Exact and Smooth equal-width splits with rises 0.18, 0.26 and 0.50 m
hit adjacent anchor conflicts. A 10 m fixture with a split at 2 m and
0.50 m internal rise reaches 10.441% after float32 publication at
nonzero exaggeration. Investigate physical profile ownership and the
unrounded slope before choosing a repair. Keep the 10% check, rim,
XY and topology requirements. Repeat matched synthetic and full-city
performance and parity runs after the geometry fixes.

## Phase 136. Two equal-radius arcs for a failed width edit

**Design experiment only.** Phase 135's backend is unchanged. The issue
appears in junction planning before the road mesh exists. Reproduce with
`fixture_networks(model)[-1]`, exaggeration 1 and Section 1 widened from
6 to float32(6.4) metres. At intersection 1, the corner from Section 2
to 1 has a strict 2 m radius and a positive turn of about 6.59°. Its
tangent stations are −1.913874 m and 1.786574 m. Extending the narrow
curb to that first contact leaves the actual wide endpoint
(0.318412, −3.184119) outside the footprint by 184.119 mm. Resampling
the same circle cannot recover this width. The later union correctly
rejects an exposed construction seam. The other end of the same road
passes its checks and needs no change.

### Construction for a finite width change

Use the existing fallback in ordinary_singleton_sources.build_steps only
after ExposedPreparationSeam and the existing local width repairs fail.
Restrict this additional candidate to ordinary full crowns with matching
edge datum, centered native Smooth arms, no median cap, opposite-facing
approaches and a positive circular sweep. The narrower bank contact must
be behind its endpoint, the other at a nonnegative station on the wider
arm that actually failed the source-width proof. Preserve the requested
strict radius R on **both** arcs. A negative station alone does not
establish clipping. Keep successful layouts unchanged.

Orient the boundary from the first mouth to the second. Its unit tangent
T is the negative outward tangent on the first bank and the positive
outward tangent on the second. At each station P is the original bank
point, on side −1 for the first arm and +1 for the second. Use
`right(x,y) = (y,−x)`. The subscripts w and n mean wide and narrow,
independent of traversal order.

1. Keep the wide contact at its actual endpoint. Set
   `Cw = Pw(0) − R right(Tw(0))`.
2. On the finite narrow bank set `Cn(s) = Pn(s) + R right(Tn(s))`.
   Solve `||Cn(s) − Cw||² − 4R² = 0` between zero and the existing
   narrow mouth. Require a negative value at zero and a positive one at
   the mouth. The experiment used 48 bisections. Bound the work and
   check the final distance residual. No extension into the next road
   is needed. Use a valid continuous offset tangent throughout.
3. The common contact is `J = (Cn + Cw)/2`. The two radius vectors there
   are opposite and the two turns have opposite signs, so the tangents
   agree. Compute each signed sweep in traversal order with atan2 of
   cross and dot products. The narrow turn is negative and the wide turn
   positive. Require magnitudes between 1e−6 and π/2 and verify both
   endpoint tangents. Decline an unsupported candidate without relaxing
   the original error or changing any other corner.
4. Retain the LocalBank pieces between the two mouths and contacts.
   Give the pair a single arc-length domain with two CircularCurb pieces
   and a mandatory sample at J. Use a noncircular proxy with the actual
   bank stations and a distinct fit policy. Keep one continuous height
   and crossfall rule across the **whole pair** in
   SourceCurbConditions.derived_rule. Restarting the interpolation on
   each arc creates a crossfall discontinuity at J. Use the actual curb
   heights and native contact slopes. Exact miter tangents, mixed banks
   and derived ports require their own certificates.
5. Keep the original mouth planes, identities, paths, profiles and radius
   metadata. Run both existing source proofs through
   ordinary_mouth_clearance._canonical_candidate_steps and preserve the
   genuine failure on rejection. Record the replaced stations, contact
   stations, both centers and signed sweeps, radius and proof through
   record_width_transition. Version the planning policy. Keep the
   cooperative generator and blocking path identical.

### Numerical evidence and next checks

The failing case now has narrow contact (−1.111329, −3), join
(−0.495962, −3.097022), and the unchanged wide endpoint above. The
sweeps are −17.91967° and +23.63026°. The prototype's first junction
had 488 quads, maximum edge ratio 7.368, minimum corner sine 0.1536,
height range 0–80 mm and peak measured slope 6.695% under a 10% limit.
The generated curb included both contacts and J at zero height. The
second junction used its existing 1,836 quads.

The temporary experiment in `artifacts/streets/junction_layout/phase136_pair.py`
exercised the numerical backend with the candidate injected at runtime.
All 18 fresh cases produced both junctions. At a 2 m middle-control Y,
the widths were 5.4, 5.6, 5.8, 5.9, 5.95, 6, 6.05, 6.1, 6.2, 6.4,
6.6 and 7 m. At width 6.4 m, additional Y values were −2, 1, 1.65,
3, 4 and 6 m. The existing routes handled the equal-width and 1 m
cases. The new pair handled the other 16, including reversed width
order and a reflected bend. These experiments establish the geometry
for the port. They do not qualify the production backend.

After integration, test the guard failures, rotated and reversed inputs,
both complete source proofs, the analytical join, UVs and fresh versus
incremental results. Rerun the unmodified Blender check_street_uv.py,
including the width edit, under the isolated profile. Retain the Phase
135 compact road and Phase 132 timing and city qualification work.

## Phase 135. Integrated road layout and width-edit blocker

The Phase 134 pattern now runs through CarriagewayProvider in the isolated
checkout. The numerical source digest is
`d986cecba3b43579e57a8d5719d2bd5dff807aafa1d92b41386b3924d2a0a262`.
The road task version changed. Metadata `compact_rows_v1` stores the
transition ranges and rotated panel groups. The terrain corridor and
partial Bundle bank checks reconstruct vertex stations and bank indices
through road_layout.row_layout. Older regular layouts still use the
original repeat count.

Replaying the compact builder on the Phase 134 captured frames at 1×
reproduced 890 changed Beijing roads and 1,564 Bergamo roads, saving
502,436 and 677,208 quads respectively. These are isolated part checks.
Full fresh import costs, city parity and memory still need measuring.
The focused numerical suites passed 85 tests including the new topology,
Update and fallback checks in test_python_street_road_layout.py.

Blender 5.2.5 check_street_uv.py generated ten fixtures. In
verify_edits, increasing the width of Section 1 of bent_two_intersections
by 0.4 m failed before road generation. The original issue is
SourceStripContainmentError in source_strip_containment.py for Section 1.
The subsequent compound recovery raises ExposedPreparationSeam at
compound_cycles.py when an internal fillet becomes exposed. Disabling
compact construction entirely gave the same failure. Preserve both
geometric guards when investigating the planner. Keep the width edit
in the main test.

The local phase135_lifecycle diagnostic omitted only that width-edit
block. The other edits, terrain checks, resolution change, unit checks,
UV publication, save, reopen and unchanged Update passed. The diagnostic
report records width_edit as false. See phase135_uv, phase135_dense
and phase135_lifecycle under artifacts/streets/junction_layout.
Rerun the unmodified test including the width edit after fixing the
planner, then repeat the matched timing and publication checks.

## Phase 134. Fewer road quads with the same junction boundaries

**Design decision, tested outside the add-on.** Use a 16-to-12 transition
inside eligible roads at resolution 1. On straight runs, turn the same
four-to-two pattern through 90° to remove alternate interior rows.
Keep both complete end profiles, their first incident cells, every curb
sample and the analytical centerline. This addresses the largest share
of the Phase 133 meshes. Road parts alone account for 2,012,480 Beijing
quads and 3,125,792 Bergamo quads. Junction and grass geometry stay fixed.

| Saved input | Changed roads | Road quads saved | Projected scene total | Scene reduction |
|---|---:|---:|---:|---:|
| Beijing | 890 of 975 | 502,436 (25.0%) | 2,324,954 | 17.8% |
| Bergamo | 1,564 of 1,943 | 677,208 (21.7%) | 3,870,909 | 14.9% |

These are counts from reconstructed road parts with all other parts
charged at their original size. The prototype did not run a fresh city
import or measure a solver speedup. The backend remains at the Phase 132
digest. The overall 10× timing goal and the outstanding quality cases
from Phase 132 still require separate evidence.

### Recreate the pattern

Use the original station array, width W, lateral offset, unit normals
and crown. Begin with ordinary Smooth roads at resolution 1 with 16
uniform transverse intervals. Retain the existing grid for Exact paths,
width fitting, nonuniform transverse grids, computational subintervals,
special local curvature refinement and unsupported inputs. Use the
original mesh on any failed guard. No source or city identifiers enter
the decision.

1. Write d = W/16 in metres. An interval i can change when
   `0.675 d ||n[i+1] - n[i]|| ≤ 0.00425 m`. Lock the first and last
   intervals. Use maximal runs of at least ten qualifying intervals.
   Limit the prototype to 64 runs per part. For a run [a,b) retain full
   rows a and b. Reduce rows a+1 through b−1. Use one transition at
   each end, reversing the winding at the far end.
2. In units of d from the left curb, use cuts
   `[0, 0.8, 1.9, 3.2, 4.7, 6.3, 8]` and reflect about 8.
   Where `6 × 0.8 d < 0.70 m` and the largest actual station step
   exceeds `5.85 × 0.8 d`, substitute 0.94 and 1.94 for 0.8 and 1.9.
   This avoids skinny curb cells on long narrow streets while keeping
   finer curb sampling on short streets. Copy the original curb and
   center values bit for bit.
3. Pair full-row indices `[0,1,2,3,5,7,8,9,11,13,14,15,16]` with the
   13 reduced vertices. Vertex ranges 3–7 and 9–13 each make one tile.
   All eight other intervals connect one to one. Each tile has five
   full vertices A B C D E, three reduced vertices M N O and three
   auxiliary vertices P Q R. Place P Q R at 40% of the station step.
   For each of B C D, move its lateral coordinate 40% toward its
   corresponding position on the piecewise linear map from A C E to
   M N O. Evaluate XY by interpolating the two station frames at that
   lateral coordinate, evaluate the exact crown there, and retain
   station and lateral offset as UV coordinates.
4. Emit six quads directly in each tile. In cyclic order they are
   `ABPM`, `BCQP`, `CDRQ`, `DEOR`, `MPQN`, `NQRO`. The entire transition
   therefore costs 20 quads. A run of L intervals saves 4L−16 quads
   before any longitudinal thinning.
5. Starting at a+1, take disjoint groups of four reduced intervals
   wholly between the two transitions. Require that both curb rows
   including height and UV at all five stations equal affine subdivision
   of the endpoints to 1e−10 m. For station pitch s, take the first
   column j from 0 to 3 with pitch p satisfying `4s ≤ 5.75p` and
   `p ≤ 4s`. Leave j outer columns unchanged on each side. In the next
   column on either side use the rotated tile with A–E running along
   the street and M N O at stations 0, 2 and 4 on the inner side.
   Place P Q R halfway across their original planar strip at stations
   1, 2 and 3, interpolating the linear chord height as well as XY and UV.
   Use only rows 0, 2 and 4 inside these tiles. The group saves another
   16−4j quads. Otherwise keep all reduced rows.

### Accuracy and tradeoffs

With station fraction t and lateral position v the XY map in one
interval is bilinear. Linear interpolation on either display diagonal
differs from it by the covariance of t and v times the change in normal.
The magnitude is bounded by one quarter of the lateral span times that
change. The old span is d and the new maximum is 1.7d. This gives
(1 + 1.7)/4 = 0.675 in step 1. Rotated strips span only affine frames.
Add the float32 rounding allowances of both grids, bounding each by the
maximum vertex XY rounding distance plus absolute V rounding and absolute
U rounding times the largest curb speed per metre of station. Require
the total below 5 mm. The largest estimated bound was 4.56 mm rounded up.
For a parabolic crown of rise h and half flag k the maximum chord error
is bounded by `h × (1.7 / (16 × (1 + |k|)))²`. It stays below 0.904 mm
at h = 80 mm. Guard this bound when accepting other profiles or rises.

The test reconstructed the Phase 133 blocking scenes from the Phase 21
inputs and the published station records. Float32 position and face-corner
UV hashes matched for 975 Beijing and 1,933 Bergamo roads. Two width fits
and eight other nonmatching Bergamo grids stayed unchanged. Six additional
Bergamo trials exceeded the edge ratio limit and kept their full grids.
Both windings of every shared edge paired exactly after closing the outline.
The disk Euler counts, positive XY corner Jacobians, UV orientation and
all 696,212 original boundary positions and UVs passed. Check double and
stored coordinates, aspect ≤ 8, corner sine ≥ 0.1 and physical slope
≤ max(0.10, 4h / (W × (1 + |k|))) + 1e−8. The measured maximum slope
was 15.23% rounded up on narrow streets with larger profile allowances.

| Selected roads | Median edge ratio before → after | 95th percentile | Area-weighted RMS normal error |
|---|---:|---:|---:|
| Beijing | 2.229 → 2.032 | 5.593 → 5.601 | 0.05118° → 0.04913° |
| Bergamo | 2.203 → 2.024 | 5.598 → 5.629 | 0.05816° → 0.05591° |

Blender 5.2.5 evaluated smooth corner normals on isolated road meshes.
Compare their interpolated directions with the crown derivative along
the interpolated unit normal. Use three symmetric quadrature points per
display triangle, weighted by station-offset area. Display tessellation
is only used for shading measurements. No road increased its peak
vertex error. Individual roads increased by up to 0.00294° in area RMS,
0.00464° at the worst sampled point and 0.01894° in unweighted vertex
RMS. The latter weights curb vertices more heavily as interior vertices
disappear. The longest straight panels have larger areas. The 99th
percentile area rose from 0.589 to 1.510 m² and 0.459 to 0.975 m².
Using 40% across the rotated tile would save 91,060 more faces but
worsened median proportions. Keep the midpoint for that tile.

### Implementation handoff

Build indexed row and tile templates directly. Avoid constructing a
discarded full grid in the fast path. Version the road task signature.
Record a deterministic layout description sufficient to reconstruct
per-vertex station values, end seams and both bank index arrays. Keep
the original terrain station list and mouth resolution. Replace the
fixed row assumptions in terrain/corridor.py and bundle_partial_caps.py.
Exercise terrain drape and corridor placement before admitting any
thinning there. Keep full sampling when a terrain constraint needs
interior rows. Check UVs, publication, Update, Bundle caps, all schedules,
fallback, memory and fresh timings before promoting this change.

The local experiment is under `artifacts/streets/junction_layout`.
The selected rows use `phase134_compare7` strict and `phase134_topo7`
strict, with the short narrow cases taken from `phase134_areas` mid and
`phase134_topology` mid. Those 14 and 81 replacements produced identical
buffers with the tighter rotation guard. The rules above suffice to
recreate the design without the temporary experiment files.

## Phase 133. Full-city checks of the Phase 132 build

The Phase 132 series completed with exit code zero using Blender 5.2.5
and the digest below. Each row represents one fresh import in seconds.
Combined includes surface tasks, compound planning and junction grass.
The import time excludes saving and the independent audit.

| City and mode | Surfaces | Combined | Import | Quads | Peak private MiB |
|---|---:|---:|---:|---:|---:|
| Beijing blocking | 159.93 | 205.41 | 719.27 | 2,827,390 | 2,043 |
| Beijing progressive | 161.48 | 206.85 | 824.93 | 2,827,390 | 2,319 |
| Bergamo blocking | 684.81 | 896.18 | 1,737.53 | 4,548,117 | 3,215 |
| Bergamo progressive | 716.87 | 936.28 | 2,231.98 | 4,548,117 | 3,247 |

Both schedules matched per city on component hashes, settings, part
records, task order and scene fingerprints. All four saved files reopened
and passed independent audits. The runner verified complete ground
coverage with 512 Beijing and 1,116 Bergamo junction surface tasks.
Beijing emitted polynomial fit warnings. Bergamo progressive came within
about 81 MiB of the 3,328 MiB process cap. Keep the 1 GiB system reserve.

Against the accepted dev138 Beijing blocking times of 3,073.75 and
3,501.49 seconds, surfaces improved 19.22× and combined tasks 17.05×.
The historical Bergamo failure at 995 still prevents a citywide ratio.
Compared with Phase 118, city totals fell by only 6,503 and 3,229 quads
respectively. Substantial citywide face reduction remains open, together
with the mixed-rise and publication cases below. Recheck the reports in
artifacts/streets/junction_layout with phase132_series.py bj bg.

## Phase 132. Integrated ordinary construction

The Phase 131 paths are in the isolated streets_development checkout.
HEAD and buildings_gn both pointed to bf4a25613369dad34900379796ed5ff26a0462eb.
The numerical source fingerprint is
`09664d6ccf395fa07073653d52b89a32d1d7cde9b01ca1f9eb182d04731cb0b3`.
The experiment label dev158 identifies this digest. The add-on still
reports 0.1.0.dev155. Use the digest to select the actual code.

The native and general resolvers now share NativeCurbRules. The port
predicate lives in compounds and remains accessible through the original
planner API. The isolated-region sweep and field projections retain
bounded work and fall back for ambiguous boxes and strided arrays.
The production admission checks additionally exclude all-generated
loops, modified approach methods and non-native nested pieces.

Four alternating fresh interpreter pairs gave the following medians
for the same three synthetic networks as Phase 131, including retries.

| Scope | dev138 seconds | Integrated seconds | Speedup |
|---|---:|---:|---:|
| First surfaces | 3.7128 | 0.3444 | 10.78× |
| First surfaces, planning and junction grass | 4.0607 | 0.4048 | 10.03× |
| Second surfaces | 3.6101 | 0.2601 | 13.88× |
| Second surfaces, planning and junction grass | 3.8308 | 0.3020 | 12.69× |
| All first numerical tasks | 4.9750 | 1.2052 | 4.13× |

Individual first combined ratios were 10.30×, 8.80×, 9.42× and
10.94×. The median barely clears the target. All 24 selected saved-plan
surfaces matched dev157 fingerprints. Both schedules agreed on the
synthetic edit from 6 to 6.05 m, rebuilding 20 tasks and changing
junction_mesh:1 and roads 4 and 5.

The focused suite passed 87 tests. Four new tests in
`test_python_street_ordinary_construction` passed, including comparison
with forced general construction. Of 54 additional tests, two methods
in `test_python_street_compound_routes` reproduced the Phase 117
failures. Six equal-width mixed-rise cases rejected disagreeing anchors
and four float32 publication checks found up to 10.441% slope against
10%. Neither test nor tolerance was relaxed.

Run from the checkout tests directory with the Phase 131 environment.
Evidence under artifacts/streets/junction_layout includes
`phase132_bench.py A old,dev 4 0`, `phase132_real.py dev158 comp 1 7 18`,
`phase70_synthetic.py p132A`, phase132_focus.log and phase132_extra.log.
Use distinct labels for new runs.

**Next qualification.** Run `phase132_series.py bj bg` in that artifacts
directory with the isolated tests directory as working directory. This
driver completed the four imports recorded in Phase 133.
It uses the guarded factory Blender launcher with two threads, 3.25 GiB
private memory cap and 1 GiB system reserve. It verifies source hashes,
independently reopens each scene, checks recorded topology, UVs and
coverage, then compares per-component parts and task order across
schedules. Inspect an incomplete existing destination before retrying.
Use the Phase 118 historical Beijing reference and retain the limitation
on the failed historical Bergamo owner 995.

## Phase 131. Shorter paths for ordinary compounds

**Decision for the next implementation.** Keep the compact quads and
height model from dev157. For ordinary intersections, prove once that
the original road profiles and widths can be retained. Assemble boundary
heights and gradients directly when the existing transition policy would
leave them alone. Also use bounded array operations for boundary queries
and simple polygon checks. Keep the general solver for every unresolved
case. The prototype ran in an isolated Python overlay on the Phase 130
backend digest. The checkout still runs dev157.

### What the measurements establish

Series F used four fresh interpreter pairs with the historical dev138
baseline and the complete prototype (`npf`). Each interpreter built
the short pair, divided crossing and merging Bundle in both schedules,
alternating which schedule and which variant ran first. Every measurement
uses a new engine. The second schedule reuses loaded Python modules. The
table divides medians of the three-fixture totals. Required imports,
rejected attempts and retries stay in their original task measurements.

| Scope | dev138 seconds | Prototype seconds | Speedup |
|---|---:|---:|---:|
| First surfaces | 3.3690 | 0.2855 | 11.80× |
| First surfaces, planning and junction grass | 3.6830 | 0.3410 | 10.80× |
| Second surfaces | 3.2410 | 0.2268 | 14.29× |
| Second surfaces, planning and junction grass | 3.4556 | 0.2641 | 13.08× |
| All first numerical tasks, including street bodies | 4.6000 | 1.0831 | 4.25× |

The first combined ratios ranged from 10.67× to 10.93×. The complete
prototype matched the Phase 127 compact parts including UVs across both
schedules. The harness also checked input hashes, attempt counts, scaled
trials and the unchanged Update result. These are synthetic timings.
They exclude Blender publication and do not establish citywide speedups.

For comparison, series E tested the first two changes (`np`) alone
and reached 9.49× on the first combined median. Machine speed varied
between series. Series H therefore compared dev157, `np` and `npf`
together with six runs per variant, rotating the first fixture and
alternating schedule order. The first combined medians were 434.1,
384.3 and 348.6 ms, respectively. All six full prototype runs beat
dev157 by factors of 1.16–1.28. One slow `np` run took 526 ms and is
included. The additional array changes are measured together. The
difference between E and F cannot be attributed entirely to them.

The 22 Beijing and two Bergamo surfaces rebuilt from **saved ownership
plans** matched dev157 exactly in mesh fingerprints, physical positions,
quad indices, seam arrays, UVs and boundary height and gradient arrays.
Of 25 boundary loops, 22 used the direct path. Beijing 562, 1044 and one
loop of 61 used the general solver. This checked surface construction
only. The ordinary planning shortcut still needs city and failure tests.

### Implementation contract

1. **Ordinary ownership plans (`p`).** After preparing finite scopes
   and merged entrances, admit at most 64 original `JunctionLayout`
   objects. Decline prepared or merged groups, absorbed transitions,
   deferred profile reservations and mapped crossings. Build the original
   groups once. Require distinct original membership, complete ports,
   ordinary claims, at most 2,048 spans per group and no coupled Bundle
   candidates. Reuse the same incomplete-port predicate in normalization,
   deferred planning and port planning. Keep the consumed-width proof,
   original external mouth inventory, standalone layout checks and final
   prepared-neighbor validation. Require a single exterior where the
   terminal audit does. If anything needs correction, pass the untouched
   raw groups to the original ordered pipeline. Keep all diagnostics,
   cooperative yields and costs of unsuccessful work. A late rejection
   must not reuse mutable products from the attempted shortcut.
2. **Direct boundary conditions (`n`).** Keep the original mouth data
   and physical slope limit including retained crossfall. Share one set
   of native rule types and helpers with the full resolver. Restrict the
   direct path to 8–1,024 spans on ordinary original intersections. Reject
   derived layouts, custom rules, modified evaluators, non-native offsets
   including nested pieces, continuation curves and ambiguous anchors.
   Use native chord parameters in the same 128-span windows. Evaluate
   one-sided endpoint heights and gradients on the declared polynomial
   pieces in the same 64-edge windows. Require height and gradient
   magnitude agreement within 5e-8 at adjacent anchors. Decline generated
   runs whose end heights differ by more than 1e-10. Fill an unanchored
   interval only between equal endpoint heights and equal crossfall
   magnitudes with both gradients facing inward. Keep the original chord
   lengths, per-edge normals and profile overrides. Preserve endpoint
   cache eligibility, jumps, elevation envelope and all downstream mesh,
   drainage, slope, diagonal and publication checks. Replay any uncertain
   loop with the full source resolver and original transition logic.
3. **Field and single polygon work (`f`).** Store the two coordinate
   columns and endpoint planes contiguously for up to 1,024 edges. Use
   flat indices for strictly interior projections on C-contiguous query
   and output arrays. Keep the strided branch, polynomial order, branch
   knot ownership, zero-room result, query batches and summation order.
   For a single ordinary region with 24–1,024 edges and default pair
   budget, sweep the original epsilon-expanded segment boxes. Cap the
   sweep at 12 candidate pairs per edge in total. Only return the existing
   ordered isolated loop when every nonadjacent pair is separated and its
   weld proof succeeds. Touching boxes, custom budgets, callbacks, probes
   and ambiguous cases continue through the full splitter.

Factor shared checks into the existing modules or small dependencies
loaded where first needed. The prototype copies selected functions to
test a design. The production version should have one implementation of
each proof. Preserve relative imports and measure actual first use.

### Reproduction and remaining work

The development drivers are in `artifacts/streets/junction_layout`.
Run them from the isolated checkout's tests directory with Python
`-B -s`, one OpenBLAS, MKL and OpenMP thread, and PYTHONHASHSEED=0.
The overlays require the Phase 130 digest. Use new labels for timed runs
because the driver reuses existing records. The saved commands were

```text
phase131_make.py np npf
phase131_bench.py E old,dev,np 4 0
phase131_bench.py F old,npf 4 0
phase131_bench.py H np,npf,dev 6 0 rotate
phase131_real.py dev comp 1 7 18
phase131_real.py npf comp 1 7 18
```

The overlay builder and city driver require unused output names. Keep
the original reports. Port the three changes with differential tests for
admission and fallback, including broken portals, width conflicts, mixed
source curves, endpoint rules, strided arrays, near self-contact and
cancellation. Recheck the integrated build against the historical solver,
fresh city planning, changed Update, both import schedules, memory limits
and actual Blender output. The historical failure at Bergamo owner 995
still prevents an unqualified citywide comparison.

## Phase 130. Plan-local union reuse in dev157

The isolated streets_development checkout and buildings_gn reference
both point to bf4a25613369dad34900379796ed5ff26a0462eb. The numerical
backend digest with the changes below is
`225845c13a4bb87232395aba0423fa08e3160ff5b56c8b805ec65b17387b8ae8`.

The ownership planner now uses the Phase 129 exact repeat cache, local
interval decisions, dense-leaf guard and unique endpoint matching.
The previous mask and bounded cache belong to one set of planning frames.
An attempt publishes only after successful loop construction. Probes and
callbacks bypass reuse. The separate exhaustive arithmetic and area
experiments remain outside the implementation.

All 122 focused tests passed. Run the Phase 128 modules plus the following
from the isolated tests directory with Python -B -s -m unittest.

```text
test_python_street_compact_quad_charts
test_street_planning_unions
test_python_street_planning_reuse
test_python_street_grouped_regions
test_python_street_regions
test_python_street_region_classification_bounds
test_python_street_region_pairs
test_python_street_planning_contacts
```

### Bergamo

The two complete ownership replays matched the saved 75 and 113 groups,
all claims, vertex arrays and spans, and the 79 and 50 recorded stage
outcomes including failures. Component 7 took 197.24 s on the dev156
control and 184.49 s integrated. Both used stack sampling without union
capture. Separate tests ran during portions of the comparison. The
sampled union share fell from about 84 to 60 seconds. Component 18 took
62.61 s integrated. Its prior capture had extra overhead, so there is
no matched speedup estimate for it.

In separate same-process tests of the recorded multi-region inputs the
ordinary and integrated paths agreed on every ordered boundary and span.
Component 7 took 40.56 vs 17.70 s for 505 inputs (2.29×). Component 18
took 5.34 vs 3.82 s for 285 inputs (1.40×). These ratios describe only
the selected union work.

### Historical synthetic comparison

Four fresh interpreter pairs alternated variant and schedule order.
Each schedule includes the short pair, divided crossing and merging
Bundle. The second schedule reuses loaded modules. Both schedules matched
the Phase 127 compact parts including UVs, attempt counts and unchanged
Update behavior. Ratios divide the medians of the three-fixture sums.

| Scope | dev138 seconds | dev157 seconds | Speedup |
|---|---:|---:|---:|
| First surfaces | 3.759 | 0.356 | 10.56× |
| First including planning and grass | 4.103 | 0.463 | 8.85× |
| Second surfaces | 3.463 | 0.282 | 12.29× |
| Second including planning and grass | 3.686 | 0.326 | 11.29× |

First combined ratios ranged from 6.51× to 11.84×. Two additional
first-use traces attributed 55 ms to module loads in surface tasks and
42–49 ms in planning. These include required work. Do not shift it
outside the timer. The first combined median needs another 53 ms saving
at this baseline. Investigate a shorter construction path for simple
compounds that avoids preparing unused complex-case geometry and its
dependencies. Preserve curb provenance, clearance and fallback behavior.
The 10× goal remains open. Fresh city, Update, Blender publication and
whole-network schedule checks are still required. Historical Bergamo
owner 995 remains a baseline failure.

The artifact drivers in `artifacts/streets/junction_layout` are
`phase129_integrated.py 7 dev plain` (repeat with 18 and a new label),
`phase129_integrated_replay.py 7 600` and `18 400`, and
`phase129_synthetic130.py A old,dev 4 0` or `T dev 2 1`.
Use new series labels to avoid reading prior measurements.

## Phase 129. Reusing verified footprint decisions during compound planning

**Design experiment on dev156.** The numerical backend still has the
Phase 128 digest. All changes to the geometry code in this experiment
were in temporary Python processes. The production version still needs
implementation and tests.

The full Phase 118 Bergamo run spent 260 and 100 seconds planning two
components. To investigate those costs, start each from its saved numerical
prerequisites and run the complete ownership planner, including failed
attempts. Component 7 called the union builder 8,253 times. In the 505
distinct captured multi-region unions without callbacks, 189 retained
the same owners and changed just one operand from the previous call. An entrance often moves
along one street while a large set of other road outlines stays fixed.
Changing the construction of the final pavement alone misses this work.

### What can safely be reused

Keep the original group detection, candidate order, clearance and contact
search. The reuse belongs inside a single ownership plan. Associate it
with the existing planning frames, exposed only during a call to `next`.
Carry attempt state in local variables. Do not retain it in a long-lived
solver, a suspended caller's context, or a cache shared by Update calls.

1. For a repeat with identical input, reuse a successful, immutable result.
   Limit eligibility to the built-in union, ordinary physical regions with
   immutable finite double coordinates, and standard owner keys. Sort by
   owner and compare all coordinate bytes, keys, epsilon and both budgets.
   Bypass probes, rejection callbacks, custom types, repeated owners,
   boundary-only inputs and all failures. Yield on a cache hit. The prototype
   charged up to 8 MiB for 64 entries, with a 4 MiB limit per entry.
   These charges are estimates. Account for keys and Python objects as well
   as arrays and release all references at completion or cancellation.
2. On changed input, **always split again**. Keep the existing self-contact,
   overlap, pair and interval limits. The only previous classification
   required is one successful, vector-classified arrangement. Restrict
   comparisons to the same sorted owners and epsilon, at most four changed
   operands, 3–64 regions and 384–20,000 intervals. A different number
   of edges may shift global indices. Compare each unchanged source using
   its local segment index and the exact bits of both cut fractions.
   Revisit the whole source if its interval count changed.
3. For each changed target, exclude every midpoint in either its old
   or its new expanded box from reuse. Use the existing per-axis expansion
   of epsilon plus 32 machine epsilons times the larger of one and the
   maximum absolute bound on that axis. Both positions matter. A retreat
   can expose a previously hidden edge. Outside both boxes this target
   contributes neither a crossing nor a boundary tie in the classifier.
   All other operands and their tie order are identical. Reclassify every
   uncertain row, then restore source order. Skip partial reuse if less
   than one fifth of the rows qualifies.
4. Preserve fallback dispatch. A smaller query could fit where the
   original would have reached a scalar leaf. Guard against this before
   reusing a mask. With finite inputs within the vector limits and valid
   edge lengths, bound the number of segments covering any query Y by
   1,024. Use closed ranges expanded by the classifier's maximum reach
   and count overlaps conservatively in monotone bins. Then a 64-row
   leaf fits the 65,536-pair cap, and 64 owners fit the slot cap.
   A failed bound or a declined vector leaf returns to the original path.
5. For changed input, rebuild the ordered endpoints and the loops.
   A direct permutation is possible only when every start has exactly
   one end in the same grid cell, each pair differs by at most half
   epsilon per axis, and distinct pairs cannot compete for a weld.
   Use the existing four-grid-corner separation proof and coordinate
   limits. Copy the first encountered point in the original order,
   keep source spans, rotate each ring to its lexicographic minimum and
   preserve hole ordering. Any ambiguity uses the ordinary welder.
   Keep the existing yield and memory bounds when aggregating batches.

The trial also split exhaustive distance calculations into X and Y
arrays, preserving the original two-term sums and nearest-edge tie order.
It evaluated hole status once per loop in source-cycle preparation.
These are independent changes. The first 50 large unions with just the
endpoint and arithmetic shortcuts took 6.10 s against 6.29 s before.
Give priority to repeated classification and exact repeats.

### Evidence and limits

| Bergamo component | Observed dev156 plan | Prototype plan | Groups | Recorded calls | Failed calls |
|---|---:|---:|---:|---:|---:|
| 7 | 213.77 s | 137.63 s | 75 | 79 | 14 |
| 18 | 85.65 s | 49.35 s | 113 | 50 | 4 |

Both full replays reproduced group membership, claims, loop counts,
source spans and vertex arrays in the saved plans, plus the reference
order and success or failure of all 129 recorded stages. The prototype
found 442 multi-region and 389 single-region exact repeats in component
7, and 135 and 144 respectively in component 18. The two plans reused
1,486,462 and 54,247 interval decisions respectively.

Treat these as diagnostic times. Both runs sampled stacks and the
baseline also collected union inputs and extra counters. The conservative
Y occupancy guard was added after the two full replays. The following
separate test included it. Each row compares the original and trial in
that order in one Python process using distinct recorded multi-region
unions without rejection callbacks. Fingerprints include all ordered XY
bytes, owner keys, local edge indices and the two double cut fractions.

| Component | Distinct unions | dev156 | Guarded trial | Speedup | Reused intervals | Matching digest prefix |
|---|---:|---:|---:|---:|---:|---|
| 7 | 505 | 30.985 s | 13.434 s | 2.31× | 1,169,710 | `76916ce8898be9fd` |
| 18 | 285 | 4.847 s | 3.304 s | 1.47× | 54,247 | `f4b348b5360d340d` |

All 790 fingerprints agreed. The density guard admitted all 243
instances of partial reuse in these inputs. Cover deliberate guard
rejection separately. These are selected calls, including expensive
retries, so the ratios apply only to the recorded subset.

The experiment drivers are under `artifacts/streets/junction_layout`.
From the isolated checkout tests directory, set `PYTHONHASHSEED=0`
and a single BLAS thread. Use the dev156 tree, the saved Phase 23
prerequisites, Phase 21 source fingerprints and Phase 119 reference events.
Keep the 1 GiB free memory reserve and 1,600 MiB process guard. For a
new comparison, use fresh series labels. The plan driver refuses to
overwrite prior outputs. The replay driver reads the original A captures.

```text
python -B -s phase129_plan.py 7 C plain
python -B -s phase129_plan.py 7 D trial weld area flat mask memo guard
python -B -s phase129_replay.py 7 600 weld area flat mask memo guard
python -B -s phase129_replay.py 18 400 weld area flat mask memo guard
```

Repeat both plan commands for component 18. The temporary driver uses
process-local instrumentation and is unsuitable for production caching.

### Implementation handoff

Integrate the bounded, plan-local paths separately so their marginal
costs remain measurable. Add paired tests for a changed port, changed
owner length, a retreat exposing hidden edges, holes, matching and
opposed coincident edges, conflicting endpoint matches, custom budgets,
a dense leaf, callbacks, cancellation and interleaved generators.
Verify that a separate Update never inherits these decisions. Compare
fresh uncaptured plans in alternating order and include the full
planning cost in the end-to-end timings. Repeat the synthetic and city
checks, including both schedules, meshes, UVs and peak memory.

These results concern geometry preparation. They do not measure mesh
construction or establish the overall 10× target. The last full city
runs predate this change. The historical failure at Bergamo owner 995
still precludes a whole-city baseline ratio.

## Phase 128. Integrated compact divided rings in dev156

The isolated streets_development checkout now uses the Phase 127 design.
The development and reference branches both pointed to
`bf4a25613369dad34900379796ed5ff26a0462eb`. The uncommitted numerical
backend digest is
`0ecfef6ba347fe3802a71ced91b003475e0b60553e6e880e5a61311e253c89d7`.

The ordinary product owns the speculative attempt. Compact charts use
the original partitioner with a direct route through the chart builder.
A failure discards that attempt before ordinary chart recovery. Replay
uses unchanged sources and retains the older disk and radial alternatives.
Long lead sampling counts the removed samples against the original budget.
Oversized mixed rims return to the ordinary probe. The surface signature
now uses `13-compact-divided-rings`. The downhill and entrance proof is
local to the two-precision band check. Public projection reports and
the full flood remain available.

The 76 focused tests passed, including forced late rejection on both
the divided crossing and merging Bundle, the previous disk path tested
in isolation, changed and unchanged Update, pattern reuse, duplicate
entrance ownership, flat and depressed surfaces, near-limit grades and
progressive dispatch. Both schedules matched the Phase 127 synthetic
part fingerprints, including UVs. The short pair, divided crossing and
merging Bundle have 682, 1,116 and 515 pavement quads respectively.

Saved preparation for 22 Beijing and two Bergamo owners gave 17,424
pavement quads before and 11,761 after, including the two original
outputs reproduced at Beijing 677 and 1041. The 22 changed surfaces
reproduced the Phase 127 physical comparison extrema, including zero
observed spill and a largest sampled height change of 4.302 mm.
These checks do not cover the complete cities or final Blender UVs.

### Fresh synthetic timing

Four pairs alternated the historical and integrated implementations
and swapped blocking and cooperative order. Each variant started a
fresh interpreter. Each schedule built a fresh numerical engine per
fixture, including retries. The second schedule shared loaded modules.
Numbers are medians of the three-fixture sums in seconds.

| Scope | dev138 | dev156 | Speedup |
|---|---:|---:|---:|
| First surfaces | 6.584 | 0.683 | 9.64× |
| First including planning and grass | 7.041 | 0.851 | 8.27× |
| Second surfaces | 5.818 | 0.606 | 9.60× |
| Second including planning and grass | 6.223 | 0.692 | 9.00× |

The first dev156 combined sum varied from 0.768 to 1.357 s. The last
pair overlapped the focused test run. The separate initial dev156
smoke run took 0.493 s combined. Do not mix the faster standalone time
with the slow historical series. Neither this run nor the warm design
probe establishes a 10× combined speedup.

From the isolated checkout tests directory the artifact drivers are
`phase127_integrated.py B old,dev 4 0` (use a new series letter to
remeasure) and `phase127_real.py x 1 7 18`. Results are stored under
`artifacts/streets/junction_layout` in the phase128 order series, city
and test logs. Run the tests with Python -B -s -m unittest and the
following modules.

```text
test_street_compact_rings
test_street_ring_disk
test_street_local_shortcuts
test_street_layout_measurement
test_python_street_drainage
test_python_street_local_pavement
test_python_street_progressive_dispatch
test_python_street_sampling
test_python_street_piecewise_curb_sampling
test_python_street_divided_crossings
test_python_street_radial_probe
test_python_street_direct_quad_layout
test_python_street_fixed_rim_bands
test_python_street_compact_quad_charts
```

Next isolate the remaining cold setup and construction costs without
moving work out of the measured tasks. Consider the high cost of the
two large Bergamo planning tasks recorded in Phase 118 before spending
another full import cycle. Fresh guarded imports, independent saved mesh
and UV checks, and matched city schedule comparisons are still required.
The historical Bergamo failure at 995 still prevents a whole-city ratio.

## Phase 127. Fewer rings for divided approaches and a cheaper drainage proof

**Design experiment only.** The checkout still runs dev155, with the
same digest as Phase 126. The experiments below ran in separate Python
processes using temporary variants under the street artifacts directory.
No Blender imports or interactive edits were performed in this phase.

### Why the first schedule is slower

Each fresh interpreter built all three controls, with both schedules
run on a new numerical engine per network. Rotating which network and
which schedule went first moved most of the excess time to the first
run. The short pair took about 174 ms blocking first and 72 ms blocking
second. It took about 177 ms cooperative first and 72 ms cooperative
second. A second series of four fresh pairs per version recorded the
outermost Python module loads reached from inside a timed task. In
dev155 these cost 42–45 ms in planning and 54–59 ms in surface work
per three-control sum. The combined first sum was 484–500 ms compared
with 361–390 ms for the second. Both schedules reproduced their respective Phase 126
output fingerprints. Cold qualification must
still charge first imports, discarded work and replay in full. Preloading
the solver outside the timed interval would obscure the actual cost.

### Layout to take forward

Keep the Phase 121 indexed rings and the existing direct 1-to-1 and
3-to-1 transitions. Do not copy fitted shapes between junctions.
The following selection heuristics concern work saved. They cannot
certify the geometry.

* Enter only the first ordinary source-height attempt with standard
  boundary ownership cuts, native junction layouts, unmodified approaches,
  ordinary Crown profiles and no physical layout. Use at most eight
  footprints and two loops. Exclude specialized cuts, piecewise or local
  rows, repair budgets and four-sided charts. Retain the Phase 121 margin
  on incoming crossfall. With width w and rise z, require
  1.1 × (2 for a half crown or 4 for a full crown) × z ≤ 0.10 w.
* For a single footprint with both half and full profiles and one loop,
  require outer compactness 4πA/P² ≥ 0.64 on the initial footprint.
  A is enclosed area and P is perimeter. Require one block, 32–256
  samples and a shortest sampled edge at least h/8 for mesh spacing h.
  Use at most ten scaled fixed-rim steps.
* For multiple footprints with only half profiles, require outer
  compactness at least 0.4. Keep every original boundary and cut sample,
  assemble at most eight blocks and use the direct placement without
  descent. Check all blocks as one pavement, including the seams.
  Trying this route on full profiles had little value. The short pair
  kept its existing 682 faces in the final proposal.
* Start with k = max(4, ceil(0.75 × sqrt(Aᵢ/π) / h)), where Aᵢ is each
  block's area. Before allocating any faces, run the integer count rule
  from Phase 121. Increase k to the first admissible count ending at
  eight, never beyond 20. Use the existing immutable pattern cache
  and retain the cell and memory limits. This recovered five of six
  initially infeasible cores on the city sample. Reject folded seeds.
  An experimental 2.5-to-1 count cap produced a smaller divided crossing
  but worsened worst edge ratio from 6.16 to 7.42. Keep the existing
  transition policy.

### Preserve curves when thinning long straight leads

Only consider the mixed, single-footprint case. A 2 m corner can force
the adjacent 19.6 m straight approach to use intervals of about 28 cm,
even with a 70 cm mesh spacing. Keep the original curve, fitted contacts,
all arc samples, both samples straddling a change of curvature, and all
mouth samples. Apply the original sampler and contact limits first.

1. Restrict changes to one uninterrupted native circular boundary with
   a lead of length at least 8h. Use only a smooth affine Path or a
   native Route containing that single Path, with the exact constant
   velocity proof from Phase 125. Skip custom evaluators, knots requiring
   a sample, exact miters, continuations and uncertain station maps.
2. Select the first and last existing sample wholly on that lead.
   For N original intervals over length L, set M = ceil(L/(0.70 h)).
   Remove 2 floor((N−M)/2) intervals only if at least eight go away.
   Retain both endpoints and distribute the remaining parameters
   uniformly over the original native parameter interval. Evaluate
   the actual curve again. Require old and new points to be strictly
   ordered on the same line within 10⁻⁹ m, and new chords longer than
   10⁻⁷ m and no longer than h. Guard each check against nonfinite data.
3. Rebuild labels and boundary conditions from the retained parameters.
   The weighted boundary field can change slightly with fewer collinear
   samples. Preserve the native profiles and compare physical heights and
   normals independently. The larger trial step h caused a folded seed
   and a costly fallback on the merging Bundle. The 0.70 h step retained
   158 of 218 perimeter vertices, with no change to the polygon in plan.

### Keep the physical acceptance tests

Require the existing disk shape limits on actual and stored coordinates,
including ratio ≤ 7.5 and corner sine ≥ 0.10. Reject extra source-body
constraints, changed topology, unplanned refinement, excessive raw slope
or an unsupported field. Check both Blender diagonals against the
analytical field at their shared XY, with the full 5 mm error limit.
Verify slopes, entrance grades and drainage at physical and publication
precision, including the 1× check when exaggeration is zero.

The additional checks erased much of the speed benefit in an initial
trial. Use a sufficient test for the common case in the two-precision
band check. First retain the normal mesh validation, Boolean outlet and
budget checks. Mark each fixed vertex. For each undirected quad edge
with unequal endpoint heights, also mark its higher endpoint. If every
vertex is marked, each free vertex has a strictly lower neighbor. A walk
that always takes such an edge cannot revisit a vertex in a finite mesh.
It must reach an outlet, proving zero spill and no isolated minimum.
Check physical and stored arrays separately. A plateau, unmarked vertex
or inconclusive test goes to the existing full flood and join checks.

For the fast Boolean entrance test, match fixed XY coordinates exactly
and uniquely. Sort the undirected codes min(i,j) × vertex_count + max(i,j)
of all fixed-to-fixed face sides. Require exactly one match per entrance
edge. Batch the original bilinear derivatives at the midpoint of each
matched face side, preserving its orientation, solve the two-component
height gradient and project onto the incoming longitudinal direction.
Use the shortcut only below the limit by more than 10⁻¹⁰. Fall back on
missing or duplicate keys, uncertain arithmetic, small determinants or
any near-limit grade. Keep the public numerical projection report intact.
The prototype limited these batches to 8,000 faces, 32,000 vertices and
2,048 fixed vertices or port entries.

Keep all eligibility and provisional state local to a single product
attempt. In production, let the original curb probe observe its original
sample count, preserve immutable inputs, and return straight to the
unmodified product on refusal. Avoid running unrelated chart recovery on
a modified rim first. Restore all proof state and allow the ordinary
dev155 disk attempt on replay. A planar success is provisional until
the full product is certified. Version the affected Update signatures.

### Evidence and limits

The three synthetic controls changed only the two expected junction
pavements. All other part fingerprints including grass matched. The
new parts matched between schedules. The unchanged Update rebuilt
nothing. Each paired run used the same loaded interpreter with fresh
engines and alternating variant order.

| Synthetic control | dev155 pavement quads | Trial quads | Median surface ms before | Median surface ms after |
|---|---:|---:|---:|---:|
| Short pair, original construction | 682 | 682 | 57.28 | 61.04 |
| Divided crossing | 1,584 | 1,116 | 148.56 | 142.61 |
| Merging Bundle | 827 | 515 | 95.94 | 68.55 |

This is 3,093 → 2,313 quads (25.2% fewer). Across eight warm pairs, the
median of sums went from 308.32 to 271.24 ms on surfaces and 356.68 to
313.76 ms including planning and grass. The median paired savings were
27.37 and 26.85 ms. Six pairs improved on both measures. Two were slower.
The short pair used the same algorithm throughout. Its spread helps
show the scheduling noise. Earlier attempts without the fast proof
lost about 13 ms on the divided crossing even though it had fewer faces.

The saved-plan experiment used 22 Beijing owners and two Bergamo owners
selected by layout, with UUID-independent input checks. It is an
exploratory sample, not a citywide performance estimate. The count rule
and layout alone passed 22 of 24. Beijing 677 and 1041 failed the shape
test and reproduced the original pavement fingerprints including UVs
and seams. With both fallbacks, pavement counts changed from 17,424 to
11,761 (32.5% fewer). The 22 changed pavements were checked in both
directions at vertices and face centres. The largest observed physical
height difference was 4.302 mm at Bergamo 2669. The largest normal
difference was 1.535°. Maximum diagonal loss against the candidate
field was 4.158 mm or less. Peak slope was 8.65%, maximum entrance
grade was 1.04%, maximum edge ratio was 7.081 and minimum corner sine
was 0.1198. Reported physical spill was zero. Distances to the other
outline were below 10⁻⁸ mm. The independent UV check used a planar
mapping proxy. Final material UVs still require a Blender check.

With the fast proof included, four alternating city replays gave median
sums of 2.293 s for the baseline and 2.220 s for the trial. Paired
savings were +28, +128, −354 and +117 ms. A reliable speedup on the
city sample is unproven. In particular Beijing 61 saved 1,572 quads but
the extra diagonal queries against a long boundary were expensive.
The sample excludes fresh planning, junction grass and publication.
Fresh-process synthetic timings also varied too much to attribute a
speed ratio to the design. These measurements do not establish the
10× goal against dev138.

### Resume at implementation

Port the bounded variant behind an internal trial with complete replay.
Use a shared integer ring-count helper to prevent cache and admission
rules from diverging. Keep the existing backend selectable internally
for paired qualification. Compare both precision paths to the original
checks on flat plateaus, actual basins, duplicate owners, collapsed
faces, near-threshold grades and zero exaggeration. Test a late refusal
after thinning a straight lead and after joining several blocks.
Check fresh versus edited output, boundary contacts and smooth curves
at other spacings, progressive parity, final UVs and quality in Blender.
Measure cold dev138, dev155 and integrated runs including failures before
deciding which cases to enable. Revisit expensive long-boundary cases
if the additional field evaluations outweigh the shorter construction.

The optional experiment files are under
`artifacts/streets/junction_layout`. From the isolated checkout's tests
directory use single-threaded NumPy and Python with `-B -s`.
`phase127_order.py` reproduces the setup diagnostic with a fresh series
name and `dev,old 4 1`. The construction experiment is in
`phase127_combined.py` with options `lh`. It transforms imports only in
the experiment process. Use `phase127_warmp.py 8 <new-series>` and
`phase127_matchp.py lh 4 <new-series>` for paired timings. The warm
driver reads the two W0 reference fingerprints. The numerical mesh
comparisons used `phase127_ctfinal.py lh 1 7 18` plus the seven
previous refusals in `phase127_ctcore.py lh 1 7 18`. The latter adds
only the integer count correction. These are development diagnostics,
not dependencies for the backend or its tests.

## Phase 126. Guarded construction integrated in dev155

The isolated streets_development checkout now uses the Phase 125
guarded construction. The sampler returns the duplicate-check points
locally, re-evaluating the curve after parity insertion. No mutable
sampler cache or deferred module loading was introduced. Both topology
checks share the edge counter. Straight bank prediction, affine Gauss
integration, radial scoring and two-branch jet lookup retain the
fallbacks described in Phase 125. This change preserves face counts.

The reference and development HEAD were both
`bf4a25613369dad34900379796ed5ff26a0462eb`. The uncommitted numerical
backend digest is
`518be1031ddba975ab11d644b49be7720ac10b5d3ff0244c8aa9a49e613dee45`.

Three alternating dev138 and dev155 pairs used the Phase 125 protocol,
including first-use imports, retries and fallback. Median sums in
seconds cover the short pair, divided crossing and merging Bundle.

| Scope | dev138 | dev155 | Ratio |
|---|---:|---:|---:|
| Blocking surfaces | 3.44206 | 0.36909 | 9.33× |
| Blocking with planning and grass | 3.77089 | 0.45315 | 8.32× |
| Cooperative surfaces | 3.38627 | 0.28680 | 11.81× |
| Cooperative with planning and grass | 3.60929 | 0.32990 | 10.94× |

The blocking combined candidate ranged from 0.4334 to 0.4944 s.
One focused unittest run overlapped the last timing pair. Repeat
under quiet conditions for qualification. The short pair alone cost
0.16356 s blocking versus 0.06587 s cooperative including planning.
It runs first and pays first-use costs. The remaining blocking gaps
are 24.9 ms on surfaces and 76.1 ms combined. Investigate how much of
the difference is setup versus geometry before choosing the next
optimization. Keep all first-use costs in the comparison.

The synthetic fingerprints, attempts and scaled trials matched,
including a 5 cm Update versus fresh preparation and no rebuild for
unchanged inputs. The separate profiled corridor matched both schedules.
All 38 saved-plan city pavement fingerprints matched across 28,371
quads. The city replay excludes fresh planning and Blender publication.

Of 92 focused tests, 91 passed and one failed for four internal crown
rises in `test_python_street_conditions`. The external height ceiling
passed. The test also expects identical geometry across rises. Replaying
the pre-change modules reproduced all four failures. XYZ and face
hashes for the base and four variants matched their respective
pre-change results exactly. Preserve this discrepancy for review.
Another 24 tests passed, including progressive dispatch, Bundle and
separator progress and the four new local shortcut tests. A NumPy
polynomial fit emitted a conditioning warning.

In `artifacts/streets/junction_layout`, use `phase126_pair.py` with
`A old,dev 3 report` to read the timing series from the checkout's
tests directory. Use a fresh series letter to rerun. The other drivers
are `phase126_bench.py c 2` and `phase126_city.py`. Full fresh city
imports, independent Blender checks and further face reduction remain
open.

## Phase 125. Exact local shortcuts for radial blocks and boundary heights

The working version remains dev154. These are design experiments in
separate Python processes. The recommended approach preserves each
block's own contact samples, cuts, visibility centre and greedy choices.
The divided crossing has four similarly sized blocks but their rim
indices start at different places. The short pair has visibly different
boundaries. Copying the selected faces from a neighbouring block could
change ties, ownership or the clearance of the inner quads.

### Construction decisions

* **Retained curves.** The last successful duplicate check already
  evaluates the entire parameter array. On an ordinary, deterministic
  `BoundaryCurve` with native approaches, use those XYs to choose
  the interval for a parity split. Reuse them for the output only if
  parameters have not changed. After inserting a midpoint, evaluate
  the complete new array. Return the parameters and points together
  internally and keep the public sampler API. Never reuse a previous
  curve's output. Continuations, custom curves and overridden evaluators
  keep their existing calls.
* **Contact evaluation.** A scalar station on a circular boundary
  selects a single lead or arc. Preserve both endpoint comparisons,
  zero-length leads, the one-element interpolation and the original
  trigonometric operations. The two sides of an ownership change still
  evaluate their own original curves. Allow chord batches to include
  the contacts only if each lead receives at most one sample and no
  chord belongs wholly to a lead. Keep the scalar fallback.
* **Straight banks.** For a smooth Path with cubic pieces
  `P(u) = p + u(a + u(b + uc))`, require finite positive chord lengths
  `L`, exactly zero `b,c` and identical velocities `v = a/L` on all
  pieces. With a native Crown and a station interval contained in a
  single directed Path, the right normal is `(v_y, −v_x)/|v|`.
  Each original offset rule then has constant height and gradient
  `profile.derivative(side) × normal / (width/2)` along that bank.
  Preserve the oriented side, profile, datum, native station breaks,
  terminal jets and fit residual checks. Limit the proof to 128
  pieces per Path and cache it within a prediction batch only.
  Exact miters, auxiliary extensions, modified approaches, other
  profiles, bends and uncertain intervals use existing evaluation.
  For affine speed integration reuse the eight Gauss products with
  their original reduction order. Keep the Newton steps, right-hand
  knot choice and end-of-leaf tests. A constant CurbEdge needs just
  its constant coefficient when both heights and both inward slopes
  match exactly and the station range is valid.
* **Radial layers.** Lay out candidate positions with vertex and
  coordinate axes first, then inset and window. Score the same
  eight-node, four-quad template, all three insets and all corner
  determinants. Preserve 64-window slices, rounding, tie order and the
  small-window scalar path. For a six-point closing ring gather its
  six rotated index pairs once. Score them together and keep the same
  first minimum. Maintain the independent layer and cell budgets.
* **Bounds and topology.** A visibility clip can pass straight through
  when every current vertex is inside and the deduplication pass would
  keep every cyclic edge. After any removal, perform the full pass
  again. Keep the numerical clearance test on the final centre.
  Validate all four successive edge determinants in XY. For validated
  indices and an int64-safe vertex count `N`, count undirected edges
  via `min(i,j) × N + max(i,j)`. This is injective because the second
  term is strictly less than `N`. Keep Euler, multiplicity and seam
  count checks on both ordinary and refined assemblies.
* **Elevation field.** A jet with at most two branches has a direct
  branch choice. At equality select the right branch. Longer tables
  retain binary search. Gather the same coefficients, evaluate Horner
  in descending order and preserve the original physical edge weights
  and summation order. Reuse query work arrays only after their last
  read. Keep the original query batch sizes, scratch bounds and
  cancellation checkpoints. All grade, drainage and publication tests
  still apply.

The guarded prototype discards the speculative norm test near
conflicting anchors and the wider change to simple-loop validation.
It retains the existing anchor comparisons and the full region union.
It also avoids storing a second copy of the complete coefficient table.

### Selection and measurements

Series B compared the historical solver, dev154, the guarded prototype
and a separate experiment that deferred loading specialized helpers.
Each ran three times, reversing order on the middle pass. Medians
below sum the short pair, divided crossing and merging Bundle per
process in seconds. Every attempt and fallback is charged. Combined
adds compound planning and junction grass. Each network runs blocking
before cooperative, so the first blocking task pays for first-use
imports. Peak sampled numerical working set for the guarded candidate
was 65.64 MiB.

| Scope | dev138 | dev154 | Guarded | Guarded vs dev138 | With deferred loading |
|---|---:|---:|---:|---:|---:|
| Blocking surfaces | 3.81333 | 0.57518 | 0.39372 | 9.69× | 0.41533 |
| Blocking combined | 4.14787 | 0.69078 | 0.48713 | 8.51× | 0.50853 |
| Cooperative surfaces | 3.62615 | 0.50976 | 0.34190 | 10.61× | 0.41995 |
| Cooperative combined | 3.85326 | 0.56787 | 0.38798 | 9.93× | 0.48698 |

Select the guarded construction alone. Deferring helpers did reduce
first-use time in a trace, but its end-to-end benefit was inconsistent.
Keep the current module boundaries. Timing variation is substantial.
The guarded blocking combined sums were 0.484, 0.487 and 0.877 s.
The historical sums were 4.148, 4.131 and 4.985 s. The earlier, less
guarded series A reached 8.62× and 11.44× combined. Use the complete
series B for this design. The remaining combined gaps at its medians
are 72.3 ms blocking and 2.7 ms cooperative. The 10× goal remains open.

Both guarded variants matched prior synthetic part fingerprints,
including vertices, face order and UVs, attempts and scaled trials.
The 5 cm edit matched fresh preparation and the previous edited result
under both schedules. An unchanged Update rebuilt nothing. The
profiled corridor matched separately under both schedules and stays
outside the sums because dev138 could not build it.

The guarded geometry **with the optional loading experiment** matched
all 38 Phase 123 saved-plan pavement fingerprints including seams and
any UV layers. Beijing component 1 contributed 10,979 quads and
Bergamo components 7 and 18 contributed 7,436 and 9,956. Earlier
variants without the loading experiment also matched. These are local
construction comparisons. They do not measure fresh city planning or
Blender publication. Recheck the integrated version without deferred
loading. This design deliberately keeps the face count unchanged.

### Implementation handoff

The isolated checkout and reference both resolved to
`bf4a25613369dad34900379796ed5ff26a0462eb`. The uncommitted dev154
backend digest remains
`9268ec12459cf0ae560c3f6bc0f80b2e2673129b785ae77b2b35e82e34bb63a4`.
Use the Phase 123 environment. From the isolated checkout's tests
folder, run the diagnostic `phase125_pair.py` with arguments
`B old,dev,scpfrnh,scpfrnhl 3 report` to read the records in
`artifacts/streets/junction_layout`. Use a new series letter to repeat.

The process-local variants are in `phase125_changes.py` with
`phase125_field.py`, `phase125_ring.py`, `phase125_native.py` and
`phase125_guarded.py`. The last file supersedes earlier shortcuts.
Use the final `scpfrnh` transformation as a reference. Port the
mathematics to ordinary Python functions. Keep the import hooks, source
transformations, optional loading and experimental fast checks outside
the add-on. The drivers `phase125_bench.py` and `phase125_city.py`
compare synthetic controls and saved-plan cases respectively.

Add focused comparisons for forward and reversed paths, changing
profiles, exact miters, nearly straight cubics, knot ownership, scalar
and vector stations, arc contacts, duplicate removal, parity insertion,
custom curves, nearly coincident visibility edges and radial ties.
Include multi-branch jets, tiny scratch budgets, singular and inverted
faces, both assembly checks, cancellation and unchanged Update.
Repeat the paired timings after integration, then assess further
savings using the remaining cost distribution. Fresh guarded Blender
imports and independent checks of both cities remain outstanding.

## Phase 124. Integrated shared construction in dev154

The isolated Python backend now uses the local changes from Phase 123.
The partitioner shares the existing separation proof with region welding.
Ordinary native curves reuse their own chord and profile calculations.
Station interpolation groups identical maps within a prediction window
and restores original Path row order. Radial transitions keep the three
insets and independent block budgets. The slope diagnostic still checks
all nine tangent pairs in batches of 1,024 faces. No cross-block
speculation or global geometry cache was added.

The reference branch and development HEAD both resolved to
`bf4a25613369dad34900379796ed5ff26a0462eb` before editing. The numerical
package including the uncommitted changes has digest
`9268ec12459cf0ae560c3f6bc0f80b2e2673129b785ae77b2b35e82e34bb63a4`.

### Checks and timing

The two focused suites passed 71 and 37 tests. One NumPy polynomial
fit emitted a conditioning warning. The checks include progressive
dispatch and cancellation, source offsets, ownership, radial fallback,
contacts and the new `test_street_shared_construction` comparisons.
These cover ordered welding, split and nearby rims, identical slopes
across a batch boundary and an interior singularity.

Three alternating dev138 and dev154 runs used the Phase 123 protocol.
Times in seconds are medians of network sums and include failed attempts.
The first blocking task pays for first-use module loading.

| Scope | dev138 | dev154 | Speedup |
|---|---:|---:|---:|
| Blocking surfaces | 4.05676 | 0.49813 | 8.14× |
| Blocking with planning and grass | 4.60018 | 0.60399 | 7.62× |
| Cooperative surfaces | 3.84050 | 0.41627 | 9.23× |
| Cooperative with planning and grass | 4.09166 | 0.46458 | 8.81× |

The blocking combined measurements ranged from 3.979 to 5.308 s for
dev138 and 0.571 to 0.635 s for dev154. Treat the ratios as local
measurements. The earlier series used a different timing window.
The three timed candidate networks peaked at 64.52 MiB in numerical
processes. This does not measure a Blender import.

Both schedules retained dev153 part hashes, face order, UVs and attempts
on all three networks and the separate profiled corridor. A 5 cm edit
matched fresh preparation and the previous edited parts. Unchanged Update
rebuilt nothing. All 38 Phase 123 saved-plan pavement fingerprints matched
across 28,371 quads. The new artifacts are in the same junction_layout
folder. Use `phase123_pair.py B old,dev 3 report` for the timing table,
`phase71_v154p124_*` for corridor records and `phase123_integrated.py`
for the saved-plan comparison.

### Remaining work

The 10× target still requires about 144 ms less blocking combined
time and 55 ms less cooperative combined time in this series. The
divided crossing alone took 232 and 231 ms respectively, including
planning. Investigate sharing more of the boundary field calculation
and direct construction across independently indexed blocks. Preserve
distinct contacts, every one-sided slope and the original seam order.
Avoid relying on exact rotational symmetry or changing the historical
reference. New full-city Blender imports, published mesh and material
checks, memory, Update and schedule parity remain open.

## Phase 123. Sharing construction work inside ordinary junctions

The selected prototype keeps the dev153 topology. It shares the work
needed to build a single ordinary rim, sample its original profiles and
choose each radial transition. The geometry decisions below are ready
for implementation. They are still experiments outside the add-on.

### Which work can be shared

1. **Partition vertices.** Reuse the separation test in
   `regions._isolated_loop` across the concatenation of all physical
   loops. Here the representation must keep the original points, order
   and loop offsets. Admit only finite double XY, 12 to 4,096 vertices,
   even loops of at least four points and cuts ending at exact existing
   vertices. Use the same epsilon range and coordinate bound. Hash the
   four corners of each cell of width `1024 * epsilon`. Four distinct
   keys per point across the whole set exclude close neighbors even
   between different loops. Check separately on each loop that
   `a + (b - a)` differs from `b` by at most `epsilon / 8` per
   component. Its Euclidean error is then below the weld tolerance and
   no other original vertex can match. The registry starts with those
   points and their ordinary epsilon buckets. Each original span uses
   its two known indices. Keep all cut intersection, weld, visibility,
   area, hole and provenance checks. The predecessor of a half-edge at
   a degree-two vertex is always the other neighbor. Sort higher degrees
   as before. On any failed precondition run the ordinary partitioner.

2. **Native curb and entrance conditions.** Dispatch exact native
   `BoundaryCurve` records only after excluding derived or specially
   owned curves, generated areas, terminal ports, free caps and explicit
   bank ledgers. Reuse the same complete-source proof and subdivision
   at lead contacts. Cache the original endpoint heights, crossfalls and
   contact fractions per live curve during one assembly. Evaluate the
   two parameters of each ordinary arc chord together in windows of at
   most 128 spans. Use that curve's own endpoints. A shared loop vertex
   may belong to another curve. Keep continuations, contact-straddling
   chords and special rules on their original evaluation paths. Defer
   failed speculative samples to the original ordered evaluation.

   Interpolate native offset stations together only within one existing
   prediction window and for identical parameter and cumulative arrays
   and length. Restore exact one-sided station anchors before evaluating
   a route piece. Preserve the original ordering of rows within each
   Path batch. A native full entrance with exact terminal parameters can
   supply the endpoint gradients for its adjacent curb chains from the
   same port evaluation. Key that reuse by the actual port. Keep scalar
   checks on discrepancies and overrides. For a finite constant-height,
   constant-slope curb the along-curve derivative vanishes, leaving only
   the original inward normal times the slope. Validate the original
   profile envelope before replacing any provisional rule.

3. **Radial layers.** Share next-neighbor indices and evaluate chord
   lengths in bounded windows using the existing double dot-product
   convention where available. Keep the scalar path for unsupported
   types, overrides and threshold ambiguity. Evaluate the four edges
   of each of the three actual inset candidates directly. Preserve
   positive Jacobians, Python rounding to seven places, first winning
   inset and cyclic edge order. A byte per occupied edge suffices for
   nonoverlapping 3-to-1 transitions. Each block keeps its own start,
   seam IDs, repair path and remaining cell budget.

4. **Slope checks.** Form the three derivatives in each parametric
   direction once per quad and broadcast the two triples to the same
   nine tangent-plane tests. Keep the singularity check at every pair,
   the physical exaggeration conversion and the original maximum.
   Reduce chunk length as needed to respect the existing scratch budget.
   The four-corner alternative is unnecessary for this change.

5. **First-use overhead.** Defer specialist imports until their original
   eligibility conditions require them. Share the actual tests between
   callers and specialists, especially for original pairs, certified
   pools, longitudinal cuts and source bank neighbors. Avoid duplicating
   thresholds or moving timed work into an earlier unmeasured task.

### Why independent blocks remain preferable

The divided crossing had four 102-vertex block rims. After rotation and
a cyclic shift their maximum coordinate differences were below
`5e-15` m, yet the indexed face lists differed. The short pair's two
82-vertex rims differed by 0.422 m after the best quarter-turn alignment
and cyclic shift. They generated 338 and 344 quads. Copying one fitted
block would change the surface or its seams.

A separate experiment gathered transition windows across blocks at the
same layer. Six alternating runs with modules loaded gave median block
assembly times of 98.7 ms for dev153, 81.8 ms for the local changes and
71.3 ms with cross-block batching. Other timings also varied. The added
coordination would require speculative work, failure replay and shared
budget accounting. Leave it out of the first implementation. These
diagnostics preceded entrance reuse and are separate from the series
below.

### Fresh numerical comparison

Three alternating series used dev138, the unmodified dev153 checkout
and the selected in-memory candidate. Each process built the short pair,
divided crossing and merging Bundle in order with blocking followed by
cooperative preparation for each. Thus the first blocking measurement
also pays for lazy imports. The timing scope includes failed work and
fallback. Combined adds compound planning and junction grass. Values
are medians of the three network sums in seconds. The profiled corridor
remains a coverage control outside the matched historical sum.

| Schedule and scope | dev138 | dev153 | Prototype | vs dev138 |
|---|---:|---:|---:|---:|
| Blocking surfaces | 3.57898 | 0.63787 | 0.44329 | 8.07× |
| Blocking combined | 3.91817 | 0.75155 | 0.53874 | 7.27× |
| Cooperative surfaces | 3.74853 | 0.51702 | 0.38190 | 9.82× |
| Cooperative combined | 3.98539 | 0.56396 | 0.42666 | 9.34× |

For the blocking combined target the prototype would need to save
another 147 ms, about 27% of its remaining time. No speedup is claimed
for the whole city imports. The historical solver's Bergamo failure
still prevents a matched full-city speedup there.

All timed candidate part fingerprints, including XYZ, face order and
UV layers, matched dev153. Attempts and scaled trials matched. The 5 cm
short-pair edit matched the fresh and prior edited results under both
schedules. Unchanged Update rebuilt nothing. The profiled corridor
matched separately under both schedules.

Saved-plan replays compared exact pavement array fingerprints, including
any UV and seam arrays present on the part. Beijing component 1 had 13
cases and 10,979 quads. Bergamo components 7 and 18 had 11 and 14 cases
with 7,436 and 9,956 quads respectively. All 38 matched, including four
multi-member groups. This checks the selected local construction only.
The saved plans do not exercise fresh city grouping or Blender publication.

### Handoff

Use Python 3.12.14 and NumPy 2.3.5 for comparison with this series,
with the thread limits and performance request from Phase 122. The
backend digest remains
`e00389d6fbdfb8eedf835841b0d85c81cea9ce6e630f6a04f165d0ec86d99c60`.
Diagnostic scripts and outputs are in
`artifacts/streets/junction_layout`. From the isolated checkout's
`tests` folder, the script `phase123_pair.py` with arguments
`A old,dev,dpmqbe 3 report` summarizes the saved comparison. Use a
fresh series letter for new runs. `phase123_city.py` selected the
saved-plan cases. The candidate options refer to dispatch, partition,
nine-point slope checks, radial windows, native batches and entrances.
The scripts transform source only in an isolated test process. Implement
the guarded methods directly in the package.

Before accepting the port, add comparisons around weld, parity, length,
inset, singularity and station thresholds. Include reversed routes,
partial profiles, custom curves, cut crossings and conflicting source
anchors. Exercise late failures, cancellation, Update and both schedules.
Repeat the matched timings on integrated code. Keep full Beijing and
Bergamo Blender checks, including UVs, publication, drainage, separators,
memory and visible road coverage, open for the final candidate.

## Phase 122. Integrated selective rings in dev153

The ordinary source-height route can now offer the Phase 121 disk once,
after the visibility centre is known. The shared PatternLibrary byte
budget bounds immutable topology and unit parameters. The length penalty
uses the actual spacing. An early refusal continues the radial builder.
A late refusal retries the ordinary product with the disk disabled and
the existing local pavement trial available. The Update version changed.

The 57 focused tests passed, including the new test_street_ring_disk
module. Forced construction and final verification failures reproduced
the original output fingerprints. A 5 cm terminal edit to the merging
Bundle matched fresh builds under both schedules and repeated Update
rebuilt nothing. Of the nine synthetic comparison records, only the
merging Bundle junction mesh changed relative to dev152. Its count fell
from 1,460 to 827 quads. The profiled corridor remains a coverage control.

Three alternating fresh dev138 and dev153 numerical pairs gave these
median sums over the short pair, divided crossing and merging Bundle.
Both schedules matched output fingerprints. These are seconds, including
failed work within the measured tasks. Combined adds planning and grass.

| Schedule and scope | dev138 | dev153 | Speedup |
|---|---:|---:|---:|
| Blocking surfaces | 3.5800 | 0.6138 | 5.83× |
| Blocking combined | 3.8903 | 0.7278 | 5.35× |
| Cooperative surfaces | 3.8964 | 0.4871 | 8.00× |
| Cooperative combined | 4.1292 | 0.5345 | 7.72× |

The Bundle alone reached 14.03× and 12.96× blocking, 16.87× and
16.02× cooperative. Blocking combined speedups on the short pair and
divided crossing were 1.99× and 3.96×. They still dominate the gap.
The timing build preceded a defensive check for other chart types
that store an integer block count. The final build reproduced all six
timed candidate mesh records in a separate replay.

Final integrated replays against the same code with the shortcut
disabled kept exact vertices and quads on Beijing 2237, 1025, 1204,
301, 562 and 1077. The 13 selected Bergamo cases in components 7 and
18 used 8,513 instead of 11,324 quads. Largest sampled height change
was 3.561 mm rounded. These are saved-plan junction replays. Full
city runs, Blender publication checks and the overall target remain open.

Next investigate a shared construction for the repeated boundary and
partition work on ordinary multi-block junctions. Preserve exact profile
samples, hole seams and source identities through grading. The Phase 121
trial showed that indiscriminately replacing these blocks with separate
disks costs about as much as the existing method and risks late replays.
Keep the dev138 historical reference and both timing scopes.

## Phase 121. Selecting a direct quad layout for difficult radial fits

This is a design experiment on dev152. The Python backend is unchanged.
Use a single disk of indexed quad rings as an optional shortcut for an
ordinary, difficult radial block. Keep the existing solver for easy
blocks, steep approaches, multiple blocks, holes and special source
layouts. The unrestricted experiment below explains this choice.

### How to choose the block

Start with the ordinary source-height product and its existing
BoundaryOwnershipCuts partition, sampled exactly as today. For the
first integration require a single block, one exterior, no holes, no
special physical layout or source-body constraints, no four-side
strategy and no competing repair or profile experiment. Accept only
native JunctionLayout footprints with standard Crown approaches.
For width w and rise H the peak crossfall is 4H/w on a full crown
and 2H/w on a half crown. Skip the shortcut if the usual slope margin
times any such crossfall exceeds the ordinary physical limit. Check
the actual retained crossfalls and entrance gradients again at grading.

In the existing radial builder, after validating the simple rim and
finding its visibility centre C, let a and b be consecutive rim points,
e = b − a, h the requested chart spacing and

    s = cross(a − C, e) / (length(e) × max(length(a − C), length(b − C))).

Offer the disk once if any edge is at most h/8 long or if any positive
s is at most 0.20. The latter corresponds to a radial step with at most
one fifth of its length perpendicular to the edge. For all other blocks
continue directly with the existing layers. This avoids computing the
visibility kernel twice. A missing strict kernel still uses the existing
recovery. The thresholds are routing heuristics. The geometric tests
below determine whether a candidate may be used.

### Reusable topology and physical positions

Use an even rim count n in [32, 256]. With A the positive polygon area,
set k = ceil(sqrt(A / pi) / h) and require 4 through 20 rings, including
the rim. Keep the smaller of the remaining chart budget and 3,000 cells.
Cache only immutable index arrays and dimensionless parameters, keyed
by n, k and pattern revision. Twelve entries sufficed in the probe.
Use a byte limit too and keep the cache with the existing pattern library.
Never cache a physical rim, field, trial outcome or fitted coordinates.

1. For a ring of m vertices with d more rings inside it, the target
   count is 8 for d = 1, otherwise max(8, 2 × round(7d/2)), using nearest
   even tie rounding for round(). Cap it at m. If the first target is
   less than n/2, limit every coarsening to a factor of 1.8 by requiring
   at least 2 × ceil(5m/18) vertices. Otherwise require at least
   2 × ceil(m/6). The innermost count must be exactly eight.
2. With the chosen next count u and T = (m − u)/2, map inner index j
   to outer index j + 2 × floor(jT/u + 1/2), including the wrap at j = u.
   Consecutive differences are 1 or 3. One outer edge gives one quad.
   For an outer walk a, b, c, d opposite inner points p, q, introduce x, y.
   Emit (a,b,x,p), (b,c,y,x), (c,d,q,y), (x,y,q,p) directly.
   Join every other vertex of the last octagon to the centre to make
   four quads. There is no triangulation or triangle merging.
3. Translate the XY origin to the first rim vertex. B(t) walks the
   piecewise linear rim with equal parameter intervals per edge and
   period one. Let M be its integral over one period. For ring index
   i from 0 to k−1, set r = (k−i)/k and R = r + 0.2r(1−r).
   Start each ring parameter at j/m. For interior rings mix 75% of that
   parameter with 25% of the corresponding parameter on the previous
   ring. Position the vertex at

       M + R × (mean of B over [t−a, t+a] − M),   a = 0.11(1−R).

   Evaluate the mean from the periodic primitive of the linear chords,
   including the integral for each whole turn. The centre is M. Place x
   and y at 43% of the distance from b and c to the one-third and
   two-thirds points on pq respectively. Restore the original XY of
   every rim point bit for bit after translating back.
4. Reject a folded seed immediately. For a positive seed, spend at most
   ten accepted fixed-rim steps using the existing scaled descent with
   power one. Suppress its early exit on an already passable shape.
   The short pair previously skipped one block and produced a 12.30%
   uncorrected slope on a skewed cell. An eight-step trial on both
   blocks reduced that peak to 6.44% without height projection.
5. For each oriented cell edge with squared length L add
   0.65 × max(0, L/h² − 1)² to the shape energy. With u = L/h² − 1,
   the extra gradient along e is 4 × 0.65 × max(0,u) × e/h².
   Where u > 0 its contribution to the half trace of the Hessian at
   each endpoint is 4 × 0.65 × (2u+1)/h². Include incoming and outgoing
   terms and the penalty in the backtracking objective. Leave other
   callers of scaled descent unchanged. The probe used 0.7 m for this
   penalty. Production must pass the actual spacing and test other scales.

### Acceptance and recovery

Require positive cells, edge ratio at most 7.5 and corner sine at least
0.10 before assembly, and check stored XY as well. Keep the exact source
sampling, rim identities, curve labels, datum, crowns and physical height
field. Reject a raw slope over the ordinary limit before spending work
on projection. Reject a changed topology, unplanned source-body correction
or unsupported height model. Retain all publication checks. Reuse the
two-precision checks in CompoundSurfaceBuilder._check_band_steps for
slope, shape, entrance grades, isolated minima and flood depth, including
the 1 micrometre fill limit. Check physical heights at zero exaggeration
with the 1× buffer too.

Compare the two linear diagonal heights of each quad at their common XY
to the original analytical boundary-jet height at that same point. Reject
if either difference exceeds 5 mm. This is a conservative screening choice
for the shortcut. Errors elsewhere on the face can be larger.
The earlier experiment with no accuracy test changed one narrow Beijing
approach by up to 11.48 mm and reached a different refined rim count.
A valid shape and a slope under the limit alone were insufficient.

Keep this trial local to one ordinary product. A planar refusal continues
the already-started original radial construction. A later refusal must
replay the original product once with only the new shortcut disabled,
preserving existing local pavement fallback, restoring any layout proof
and discarding provisional state. Protect the original radial probe from
reusing a rejected seed. Preserve cancellation and cooperative numerical
slices, including the field queries. Use a distinct report for the trial.
Do not change the meaning of corner-band metadata. Bump the relevant
Update signature if this route ships.

### Evidence and limits

Three synthetic controls were deliberately tried without the cost gate.
Each kept an identical rim, including heights. The last column compares
physical meshes in both directions at vertices and face centres.

| Control | dev152 quads | Trial quads | Peak physical slope | Largest height change |
|---|---:|---:|---:|---:|
| Short pair | 682 | 526 | 6.56% | 2.64 mm |
| Divided crossing | 1,584 | 1,404 | 2.86% | 1.02 mm |
| Merging Bundle | 1,460 | 827 | 7.26% | 1.84 mm |

The merging Bundle used to take 193 fixed-rim fitting steps. Its peak
physical slope rose from 5.83% while remaining under 10%. Its 95th
percentile edge ratio improved from 4.55 to 2.94. The short pair and
divided crossing had only one or two original steps per block. Their
timing gains were negligible or inconsistent. Only the merging Bundle
is targeted among these three by the proposed route.

Two warm, alternating pairs per schedule, with fresh numerical engines
and the ungated trial, gave these mean sums in milliseconds. Both
schedules matched part fingerprints within each variant. Unchanged
Update rebuilt nothing. The diagnostic wrappers run inside the same
Python process and do not reproduce the cold history benchmark.

| Scope | dev152 | Trial |
|---|---:|---:|
| Blocking surfaces | 530.4 | 413.8 |
| Blocking surfaces with planning and grass | 568.5 | 453.0 |
| Cooperative surfaces | 637.2 | 498.6 |
| Cooperative surfaces with planning and grass | 693.6 | 545.7 |
| Blocking merging Bundle surface alone | 253.5 | 127.7 |

City exploration used saved preparation from Beijing 1
and Bergamo 7 and 18, checking the input hashes without UUIDs. The
first sample took 36 owners per component spaced over prior cost among those
with 200–3,200 quads and prior times above 35 ms through 650 ms.
Ten of 108 used the disk. In a second selection of seven larger ordinary
candidates per component, two of 21 used it. The two late refusals,
Bergamo 368 and Beijing 1077, missed the profile screen at 5.47 and
10.94 mm. Replay restored the original vertex and face arrays exactly.

Across those 14 attempts, two warm paired replays summed to a mean
2.095 s before and 2.070 s after, including both expensive retries.
Five of the 14 meet the proposed geometric cost test. Their respective
totals were 1.081 and 0.791 s with 5,323 and 3,882 quads. These are
retrospective selections. In particular Bergamo 2091 had 300 original
steps and went from 245 to 111 ms. Its 95th percentile edge ratio
increased from 3.11 to 3.74 even as its worst ratio fell from 7.68 to 5.90.

A further screening of 66 ordinary candidates outside
those two selections flagged 21. Thirteen failed early and eight passed
all surface checks. Some had appeared in earlier exploratory probes.
The eight used 4,631 quads instead of 6,001. Their individual times
were mixed. Across the 13 accepted cost-selected examples, all in
Bergamo, pavement totals fell from 11,324 to 8,513 quads. All retained
exact boundary XYZ. The largest sampled height difference was 3.57 mm
or less, with no missed samples. The worst stored edge ratio was 7.39,
minimum sine 0.272 rounded, peak stored slope 7.72% or less and peak
entrance grade under 0.86%. Both precisions reported zero flood fill.
Planar UV comparisons used the surface comparison helper. End-to-end UV,
edited Update, stored Blender output and whole-city performance still
need integrated checks.

This shortcut alone cannot meet the overall 10× objective. It addresses
a subset of expensive ordinary fits. The many advanced junctions, the
cost of source conditions and the planning and grass tasks remain
separate opportunities. Do not extrapolate warm replays to cold imports.

The disposable diagnostics are in artifacts/streets/junction_layout,
with prefix phase121_. The topology and candidate helpers are rings,
trial, balance, taper and policy. The experiments are ab, cities, larger,
route, strategy, inventory and gate. They depend on the dev152 snapshot
and earlier replay inputs. The design above is the durable reference.

## Phase 120. Integrated checks and dev152 measurements

The Python backend now uses the Phase 119 linked runs, verified outside
endpoints, isolated ring shortcut, plan-local retry memo, deferred paired
imports, native port and curb sampling, and batched radial parameters.
The version change invalidates prior Update signatures. Scalar and ordered
paths remain for ambiguous cases. Existing cell and pair limits apply.

All 91 focused tests passed. NumPy emitted a polynomial conditioning
warning. The 42 slow Bergamo checks took 0.531 s in one production replay
with no ordered fallback. The generated differential set matched 300
acceptances and 300 rejections. Both planning replays matched all 188
groups and 129 event outcomes, including failures, with identical claims,
outline coordinates and spans. Component 7 took 186.97 s and component
18 took 62.80 s. These use saved prerequisites and include a sampling
thread. They do not measure a fresh Blender import.

All nine Phase 118 synthetic controls matched, including edited outputs,
unchanged Update behavior and part fingerprints for both schedules.
Three alternating dev138 and dev152 pairs produced these median sums
in seconds over the three historically supported networks.

| Schedule and scope | dev138 | dev152 | Speedup |
|---|---:|---:|---:|
| Blocking surfaces | 3.6722 | 0.8456 | 4.34× |
| Blocking combined | 4.0073 | 0.9526 | 4.21× |
| Cooperative surfaces | 3.4870 | 0.7593 | 4.59× |
| Cooperative combined | 3.7279 | 0.8085 | 4.61× |

The blocking combined budget for 10× is 0.401 s. The merging Bundle
alone costs 0.392 s and the short pair costs 0.289 s. Further changes
must reduce surface work itself. Investigate a shared construction for
the repeated boundary and quad layout work across blocks, preserving
physical source ownership and independent quality checks. Both cities
still need fresh Blender runs and stored scene audits on the new code.

The Phase 119 planner driver used tag `prod120` and digest
`223d78f34abd3727e586cdec759621ff6161b509942d9f2bc68729c5d6dd641e`.
Only a docstring and the version changed after those replays.
The final dev152 digest is
`0c2711b0d4e7205226451c08c2ffc5758448dc82ea7e0f8eb054ce7d4106b5a4`.
The Phase 119 production replay script takes this digest as its argument.
`phase120_controls.py` and `phase120_pairs.py` ran from the isolated
checkout's tests folder. The pairs driver creates new files, so use a
fresh tag for another series.

## Phase 119. Faster checks during compound planning and quad layout

These are in-memory experiments against the Phase 118 code. The add-on
and its city measurements are unchanged. The first implementation should
target complete street width checks, then single outlines, corner contact
reuse and boundary work. Keep all existing topology and quality gates.
No optimization below depends on an OSM ID, city or fixture.

### Proving the full street width

A proposed compound must contain the entire owned road strip. A segment
can follow several small edges of a rounded outline. When more than eight
intervals remained unresolved after testing one or two edges, the checker
restarted the expensive ordered proof for the strip. This was the main
remaining reason for slow checks in Bergamo component 18.

1. In `strip_windows._edges`, retain one original cell endpoint that
   fails both parity and distance. Only the complete strip caller can
   use it, and only for one exterior with no holes. Reclassify that point
   against the whole exterior with the original band. If outside and
   beyond the band, report the existing exterior clipping error with
   the same Section ID. The ordered checker tests all edges before
   interior depth, so there is only one possible edge error here. Keep
   the existing boolean contract for `prove_steps` and `ChainProof`.
   Use ordered replay for ambiguity, holes or any declined proof.
2. In `_cover`, before declining on the eight-interval limit, group
   candidate outline segments by interval. A capsule is an edge with a
   disk of radius `tolerance - 1e-7` swept along it. Each capsule covers
   a convex interval on the source line. For each adjacent pair in the
   same interval, project the shared vertex onto the source segment and
   clamp its parameter to that interval. Link the pair only when this
   point lies in the shared vertex disk. Break runs at every missing
   edge, interval change or failed link. Each linked run covers one
   connected interval. If its capsules contain both ends, it covers
   everything between them, even if the projections run backwards.
   Never combine endpoints across runs. Keep the 32,768 pair cap, exact
   capsule fallback, depth tests, original tolerance and cooperative yields.

The first replay covered Bergamo components 7 and 18. The ordered checker
confirmed all 570 and 463 early rejections respectively, including reason
and Section. All 188 groups retained the same members, claims, outline
coordinates and spans. All 129 recorded planning events kept their order
and outcomes. The added run proof was then tested on component 18.
It resolved all 3,549 difficult intervals, gave 483 confirmed rejections
and left five ordered checks involving holes. All 113 groups and all 50
recorded events still matched. These are overlapping runs.

On 42 deliberately selected slow checks without holes in that component,
both variants used the endpoint test. With the original cover routine
the two replays took 11.365 and 11.292 s. With linked runs they took
0.424 and 0.448 s in an A/B/B/A sequence, including array reads.
That is **about 26× for this selected subset**. Both accepted 22 and
rejected 20. A further 600 generated cases varied orientation, offset,
winding start, narrow excursions and proximity to the tolerance. Both
checkers agreed on 300 successes and 300 failures. A new complete city
measurement is required to quantify the overall effect.

### Single outlines and repeated corner searches

Keep the existing self-intersection split, budgets and validation in
`RegionUnion._build_steps`. For one ordinary Region with no added cuts
or interval callback, a simple loop can bypass the general weld graph
when every vertex is isolated. The first grid test matched all original
output bytes and spans on 4,995 of 6,947 eligible attempts. The rest
used the original path. Prefer this more effective test from the second
component 18 replay, which covered 1,854 of 2,012 attempts.

- Use 12 to 8,192 vertices, epsilon in [1e-12, 1], finite doubles and
  coordinate magnitudes at most `epsilon * 2**40`. Check that every
  reconstructed edge end differs from its input successor by at most
  one eighth epsilon per coordinate.
- Give each vertex the four corners of its grid cell of side
  `1024 * epsilon`. Pack each corner as `x * 2**32 + y` in signed
  64-bit integers. All 4n codes must be distinct. Any two vertices
  close enough to weld would occupy the same or adjacent cells and
  share at least one code. This deliberately declines some safe loops.
- Preserve the first point inserted by the original welder at each
  vertex, including its rounding. Use the first edge at parameter zero
  and preceding edge ends elsewhere. Preserve source spans, rotation
  to the lexicographic minimum, area check and read-only coordinates.
  Use the original procedure on any uncertainty.

In `planning_contacts.ContactMemo.solve`, a plain failed contact search
can inherit the exception already being handled by its caller. On entry
capture that exception for identity comparison. Admit an inherited
context only when it is the very same exception. Keep the existing
signature, bounds and exact plain error checks. Exclude new internal
exceptions, explicit chains, suppressed contexts and custom errors.
Cache only a message and raise a fresh exception on reuse. Never retain
exception objects in the memo. The trial observed 535 extra insertions
with an ambient context. Its 2,101 failure hits include normal hits.
Test independent errors, cancellation, Update and changes of context.
Avoid caching whole compound results across changes in neighbor ownership.

### Boundary and quad layout decisions

Use the authoritative port evaluation to avoid duplicate scalar samples
only for an ordinary, unmodified `Approach` with a native `Crown` when
the actual port parameter exactly equals the rule's first parameter.
Keep custom and derived entrances, discontinuities and singular frame
diagnostics on the original path. Extend the existing 64-rule endpoint
prefill for native `ProfileEdge` and constant height and slope
`_SourceRule` entries. Preserve the original parameter interpolation,
including rounding at the last endpoint. Keep scalar recovery in chain
order. All 1,152 profile and 382 constant-rule endpoint evaluations
checked in the four controls agreed with their scalar values.

For six to 64 ordinary radial transition windows, batch the existing
`_parameters` arithmetic with NumPy double dot products. The scalar path
remains available for unsupported NumPy versions without `vecdot`,
unusual data, overrides and near-threshold decisions. Keep visibility,
length, angle, candidate order, quality scores, seven-place ties and
all three insets unchanged. The batch probe agreed on all 2,761 accepted
fixture rows. An additional 33,643 generated windows stressed the length,
lower radius, inset gap and near-parallel thresholds. All decisions and
all four output fields on the 13,190 accepted rows matched on this host.

The 28 synthetic builds below retained the Phase 118 part fingerprints,
including positions, quads and UVs. Each fixture used a comparison pass
and three timed pairs. Both arms included the preliminary planning
shortcuts. The median times in milliseconds isolate boundary and radial
work. They cannot establish a fresh network speedup.

| Fixture | Boundary before | Boundary trial | Layers before | Layers trial |
|---|---:|---:|---:|---:|
| Short pair | 36.27 | 20.04 | 27.81 | 23.65 |
| Divided crossing | 80.15 | 59.18 | 65.85 | 62.65 |
| Merging Bundle | 48.76 | 36.95 | 151.85 | 144.17 |
| Profiled corridor | 219.67 | 151.58 | 291.48 | 259.96 |

Also measure deferring the paired preparation imports in
`source_companions.prepare` until a unique candidate actually exists.
The cold short pair profile attributed about 35 ms to loading
`paired_junction_preparation`. Keep the dependency mock in
`test_python_street_source_companions` effective. Count all imports
required for the result on the original clocks.

### Reproducing the design probes

The local diagnostic scripts under `artifacts/streets/junction_layout`
use Python 3.12 and NumPy 2.3.5 from the isolated checkout's tests
directory, with one numerical thread and `PYTHONHASHSEED=0`. The
backend digest D was
`b52620e0f72c2ac7150cee8e6c037f4be4c0b047b5d1f7c9f6a48a995e841808`.
Use a fresh alphanumeric tag for each planner replay. Only use trusted
local Phase 23 captures. The planner verifies the raw network against
Phase 21 and uses saved prerequisites. It measures preparation alone.
Shadow runs deliberately repeat reference work and cannot measure gains.

- `phase119_plan.py COMPONENT TAG D observe` for component 7 or 18.
  Replace `observe` with `trial ambient shadow` for the first comparison.
  Append `neighbor chains` for the revised grid and linked runs.
- `phase119_runs.py D pair` uses the 42 stored cases from
  `phase119_plan.py 18 TAG D trial ambient rare`.
  `phase119_bands.py D` exercises the generated boundary variations.
- `phase119_synth.py D TAG` profiles the four controls.
  `phase119_blocks.py D timing` compares boundary and layout variants.
  `phase119_thresholds.py D` exercises radial decisions.

Port the algorithms as normal backend code with focused regression tests.
Keep inspection and monkey-patching confined to the experiments.
Recheck exact mesh and UV output, fallback diagnostics, dependency
invalidation, cancellation and both schedules before repeating Phase 118.
The overall 10× goal remains open, especially for small fresh inputs.

## Phase 118. Controlled dev151 measurements

Four fresh sequential Blender 5.2.5 imports used the Phase 117 source
fingerprint and isolated factory profile. Each city used the same OSM
file and settings for both schedules. Times below are seconds from
one run per row. Combined sums whole junction surface, compound plan
and junction grass tasks including retries and fallback. Import excludes
saving and inspection. The guard enforced a 3.25 GiB process limit and
1 GiB system reserve.

| City and mode | Surfaces | Combined | Import | Quads | Peak private MiB |
|---|---:|---:|---:|---:|---:|
| Beijing blocking | 198.516 | 259.621 | 851.54 | 2,833,893 | 2,003 |
| Beijing progressive | 196.808 | 257.184 | 896.82 | 2,833,893 | 2,265 |
| Bergamo blocking | 779.048 | 1,165.932 | 2,060.44 | 4,551,346 | 3,204 |
| Bergamo progressive | 817.974 | 1,231.262 | 2,551.50 | 4,551,346 | 3,207 |

All four scenes reopened with matching fingerprints and passed the
independent stored mesh and UV audit. For each city the two modes
agreed on task order, settings, part records and component hashes.
All 512 Beijing and 1,116 Bergamo junction surface tasks were included
across 10 and 35 ground components respectively. The 2,963 Bergamo
part records matched Phase 115. The Beijing output matched Phase 117.
Thumbnail writes failed and Beijing emitted polynomial fit warnings.

Against the accepted dev138 Beijing blocking reference of 3,073.75 s
and 3,501.49 s, blocking speedups were **15.48× and 13.49×**. The
input network is the same. The new crossing policy changes part ownership
and pavement as documented below. The failed historical Bergamo run
cannot establish a citywide ratio. Bergamo blocking spent 386.87 s on
compound planning. Two tasks accounted for 259.8 and 100.4 s. The five
most expensive surface IDs were 261, 318, 468, 147 and 274. Progressive
added 491.07 s to total import, of which 65.33 s was inside combined tasks.

The nine synthetic control records, including the edit, matched.
Three alternating historical and current pairs yielded the following
median sums over the short pair, divided crossing and merging Bundle.
The profiled corridor crossing passed current schedule parity, but the
historical solver could not build it. It is excluded from both timed sums.

| Schedule and time in seconds | dev138 | dev151 | Ratio |
|---|---:|---:|---:|
| Blocking surfaces | 3.6956 | 0.9202 | 4.02× |
| Blocking combined | 4.0355 | 1.0782 | 3.74× |
| Cooperative surfaces | 3.6186 | 0.7628 | 4.74× |
| Cooperative combined | 3.8825 | 0.8316 | 4.67× |

Individual blocking combined speedups were 1.47×, 3.16× and 7.00×.
The combined blocking budget for 10× is about 0.404 s. The short
pair alone consumed 0.402 s. Reducing the shared cost of small
intersections is essential alongside Bergamo planning work.

Evidence in `artifacts/streets/junction_layout` uses
`phase117_controlled_{bj,bg}_{blocking,progressive}` and the matching
`phase117_check_controlled_*` inspection folders. From the isolated
checkout's tests folder, `phase118_series.py bj bg` verifies these
recorded imports. `phase118_controls.py` and `phase118_pairs.py` use the
Phase 70 and 71 fixtures. Choose fresh output tags for a new series.

## Phase 117. Divided crossings and local centerline fit

The [crossing design and tests](STREETS_DIVIDED_CROSSINGS.md) explain the
two Beijing island sources and the through-width rule. The
[short-jog construction](STREETS_PYTHON_LOCAL_SMOOTHING.md) covers the
separate interpolation problem. Version `0.1.0.dev151` carries original
logical crossing metadata from the import. Use a fresh OSM import to
exercise the added policy. The older City Phase 21 inputs alone cannot
replay it.

The Beijing blocking import completed all ten components with 2,833,893
quads. The run measured 233.434 s for surface tasks, 293.265 s including
compound planning and grass, and 845.600 s end to end. Peak sampled
private memory was 1,954 MiB under the 3.25 GiB cap with a 1 GiB system
reserve. Unit tests ran concurrently for part of the import. Treat the
times as integration evidence only. Retain the existing historical
baseline. A controlled comparison must include all attempts and use
the new logical evidence in the candidate.

The changed crossing owners account for 7.52 s of the surface total
compared with 1.24 s across the three old owners in Phase 115. The rest
of the timing difference includes unrelated, geometrically identical
junctions. Do not assign the whole time difference to the new policy.
The numerical comparison also found 18 changed mesh buffers and five
removed parts across the city. Crossing 4401 now owns two internal roads,
the second physical group and the central separator. The separate grass
mesh at 4399 is gone.

The reopened scene matched the saved file fingerprint and passed the
independent mesh and UV audit across all ten components. The import
reported numerical conditioning warnings and a Windows thumbnail write
failure. The scene itself saved and reopened successfully. See the
[measurements from the saved meshes](STREETS_DIVIDED_CROSSINGS.md#measurements-from-the-saved-beijing-scenes)
for the before and after comparison.

The synthetic divided crossing tests compare saved source round trips,
progressive and blocking mesh buffers, width edits and restoration.
The retained Beijing subset checks a 5 cm move of a Street 209 control,
an independent fresh build and undo. Whole-city progressive parity and
the wider 10× target still need qualification. Keep the two older
`test_python_street_compound_routes` failures visible. Six equal-width
mixed-rise cases reject differing source anchors and four publication
checks report slopes up to 10.441%. A second run against the exact
pre-change numerical tree reproduced all ten subcases and values.

Generated evidence is under `artifacts/streets/junction_layout` in
`phase117_bj_block`, `phase117_check_bj` and the Phase 117 diagnostics.
The launch scripts check their source version, use the isolated factory
profile and keep memory reserves. Regenerate the source fingerprint before
replaying against a later version. Keep historical captures unchanged.

## Phase 115. Complete city series and saved-surface review

All four imports completed with full ground coverage. Independent
reopening and quality checks passed. Each city's schedules agreed
on the scene fingerprint, controller outputs, settings and task order.
The guard kept a 1 GiB reserve and a 3.25 GiB process limit. Blender
reported thumbnail write failures. Both Beijing runs emitted NumPy
polynomial conditioning warnings. Generated scenes are under
`artifacts/streets/junction_layout/phase115_{bg,bj}_{block,prog}`.

| City and mode | Surfaces s | With planning and grass s | Import s | Quads | Sampled peak private MiB |
|---|---:|---:|---:|---:|---:|
| Bergamo blocking | 779.43 | 1161.52 | 2044.46 | 4551346 | 3210 |
| Bergamo progressive | 819.17 | 1201.51 | 2463.63 | 4551346 | 3176 |
| Beijing blocking | 180.56 | 242.41 | 815.25 | 2826994 | 1990 |
| Beijing progressive | 191.77 | 250.66 | 893.71 | 2826994 | 2259 |

phase115_totals.py validated the Beijing blocking comparison against
the single saved dev138 run. Its 3073.75, 3501.49 and 4879.93 s yield
17.02×, 14.44× and 5.99× respectively. These are individual runs.
The citywide intersection target remains unproven for Bergamo and the
synthetic comparison is below target.

### Changes from Phase 110

phase115_delta.py and phase115_review.py compare used both blocking
scenes. Only two Beijing pavements changed (691 and 1051). Across
43,710 directed samples the maximum height change was 3.08 mm or less,
with no missed samples. For Bergamo 589 of 283,771 samples changed
by more than 5 mm. No face centres were missed. Three old vertices
at 285 and five at 2581 were outside the new query footprint. Maximum
sampled outline deviations there were 0.068 and 0.042 mm respectively.
All 17 changed meshes had zero measured drainage fill, unchanged
material lists and maximum sampled UV error below 6e−13.

The Phase 115 detail renders compare the published material at 2581,
274, 1717, 2998 and 285, with worn asphalt also checked at 2581 and
2998. No obvious new break was visible in these top views. A dark
crease just above the grass at 2998 was visible in both versions.
Plan views do not resolve all elevation changes.

**Open quality concerns.** At 2581 the 95th percentile edge ratio
rose from 4.58 to 7.00, 479 samples changed by more than 5 mm,
the maximum was 20.83 mm and the 95th percentile normal difference
reached 1.30°. At 274 the maximum height change was 22.52 mm across
a layout with 64 samples over 5 mm. Investigate partition selection
and profile preservation before accepting these changes. Use general
geometry criteria and retain the original retry. Avoid dispatch by ID.
The saved comparisons are phase115_diff_bg and phase115_diff_bj
under junction_layout, with paired renders in phase115_bg_view_110
and phase115_bg_view_115. No Blender worker is needed for review of
the JSON and PNG files.

## Phase 115. Bergamo blocking import

The full blocking import completed, saved and passed the independent
reopen, fingerprint, ground coverage and quality checks. Blender failed
to write a thumbnail. The scene contained 4,551,346 quads. Peak resident
memory was 3,048 MiB and sampled peak private memory was 3,211 MiB.
The numerical comparison below uses phase115_delta.py bg with the
previous completed Phase 110 run. Both used the same inputs and settings.

| Seconds | Phase 110 | Phase 115 |
|---|---:|---:|
| 15 surface tasks with changed pavement | 224.07 | 107.90 |
| Remaining 1,101 surface tasks | 806.80 | 671.53 |
| All surface tasks | 1,030.87 | 779.43 |
| Planning | 404.73 | 382.08 |
| Surfaces, planning and junction grass | 1,435.62 | 1,161.52 |
| Entire import | 2,476.76 | 2,044.46 |

Only 15 of 2,963 output records changed. All were junction pavement.
The 15 tasks ran 2.08× faster in aggregate. The other tasks also ran
faster, so attributing the entire reduction to the new algorithm would
overstate the evidence. Neither run supplies a matched dev138 ratio.
The city's maximum recorded edge ratio remained 7.994. Junction 2581
grew from 1,837 to 4,562 quads while its task fell from 16.60 to
3.74 seconds. This single change exceeds the net city increase of
1,790 quads. Inspect its layout and surface before accepting the trade.
The most expensive remaining tasks are 261, 318, 468 and 147.

## Phase 115. Final local correction checks

The backend digest was
`1c4b263a8dc2bbfe46806d054ec51a96cb5ffed4aa026af4de518aadd9db046c`.
From the isolated tests folder, phase114_curb.py with tag verify
replayed component 7 (1717, 2998) and 18 (1841) serially. Surface
times were 10.78, 17.26 and 5.70 s. These repeated the Phase 114
mesh measurements, including peak height deviations, no sample misses
and identical grass. No product replay was needed. The single-run
times vary considerably. Avoid extrapolating them to a city.

The phase115_controls.py checks matched all nine Phase 110 control
records against the same earlier controls. phase115_edit.py edit
matched the Phase 94 Beijing 1014 edit records in both schedules,
including fresh versus incremental moves and width adjustments, undo,
unchanged updates, 10× display and forced late profile rejection.
The isolated factory Blender 5.2.5 run of phase115_launch.py verify
crop483 matched all seven parts and the Phase 109 numerical references.
The 483 task took 7.36 s blocking and 7.97 s cooperative. Pavement
and grass retained 5,810 and 737 quads, with zero measured spill.
Switching schedules did not rebuild unchanged parts.

### Three alternating fresh pairs against dev138

phase115_pairs.py sums each run across the short pair, divided cross
and merging Bundle before taking medians. The historical solver cannot
complete the separate profiled corridor crossing. That case participates
in the current control checks only. All times are seconds.

| Schedule | Measure | dev138 | Phase 115 | Speedup |
|---|---|---:|---:|---:|
| Blocking | Surface tasks | 3.5657 | 0.9198 | 3.88× |
| Blocking | Including planning and grass | 3.9039 | 1.0730 | 3.64× |
| Cooperative | Surface tasks | 3.4984 | 0.7597 | 4.60× |
| Cooperative | Including planning and grass | 3.7417 | 0.8251 | 4.54× |

Both schedules remain below target. The blocking combined median
would need to fall to 0.3904 s. The individual combined speedups were
1.59×, 2.97× and 6.40× blocking and 2.93×, 2.95× and 6.74× cooperative.
The local correction addresses larger charts. These smaller fixtures
still need work on common per-junction costs.

Run phase115_series.py bg bj for the separate full Blender comparisons.
The driver checks complete ground coverage, matching input records,
reopening, saved mesh quality, all task counts, and exact parity of
part records and task order. Each import or inspection has a 3.25 GiB
cap and a 1 GiB system reserve. Reuse an existing run only after its
guard and audit pass. A failed historical Bergamo component remains
unsuitable for a citywide ratio.

## Phase 114. Reversible local correction in the Python backend

The ordinary source-height product now owns a PavementTrial with four
attempts across partitions. Its short relaxation and local patch share
the existing shape kernels. A declined fit continues with the original
mesh. If a qualified chart later fails the product checks, the producer
restores the width proof and rebuilds once without the trial. Closing
the producer restores the proof without replay. The ordinary curb probe
is reused so the alternative split can be offered only once. The prefix
probe and experimental rim trials stay separate. The surface cache
signature now includes local-pavement-v1.

| Bergamo | Phase 113 baseline s | Production replay s | Pavement quads | Maximum sampled height change |
|---|---:|---:|---:|---:|
| 1717 | 28.18 | 8.67 | 5,156 | 7.97 mm |
| 2998 | 30.14 | 13.21 | 5,086 | 6.42 mm |
| 1841 | 19.69 | 4.55 | 6,725 | 1.66 mm |

These are individual numerical surface replays from saved plans.
They exclude planning and Blender. Other tests overlapped part of the
first series. Both grass meshes were identical, neither direction of
the comparison missed samples, and the maximum stored pavement ratios
were 7.84, 7.87 and 7.59. No drainage spill was measured.

The first series used phase114_run.py with tag first. At 1841 it
returned the unchanged original mesh in 17.99 s because the output
comes from the single-site curb probe with no physical layout. The
second series included that route and added a one-shot replay test.
From the isolated tests directory use phase114_curb.py with a fresh
tag followed by either 7 1717 2998 or 18 1841. This driver authenticates
the Phase 114 backend digest and input and runs the production path.
The first two rows still require a repeat on that final digest.

All 70 focused tests passed across local pavement, profile refinement,
compound chart recovery, ownership, physical holes and recovery,
radial probes, scaled rims, direct layouts, curb sampling and rotations.
Next compare the final digest on the same saved plans and control
cases, then verify the saved Blender surfaces around the Phase 113
height differences. Fresh city timings, both schedules, Update and
the synthetic performance shortfall remain open. The Phase 113 native
profile reuse experiment is independent and has not been integrated.

## Phase 113. Short shape relaxation followed by local correction

**Design and numerical probes only.** The checkout and buildings_gn
both pointed to `bf4a25613369dad34900379796ed5ff26a0462eb`. The uncommitted
backend was the Phase 110 digest. No addon code changed in these probes.

The 15 slowest surfaces in the Phase 110 Bergamo blocking import took
478.24 of 1,030.87 surface seconds. Planning took a further 404.73 s,
including 272.2 s in component 7 and 98.0 s in 18. Accelerating a few
outliers alone cannot close the city gap.

### Why a different correction helps

At 2998, after rotations six cells in a 5,003-quad pavement were over
the 8:1 bound. The original correction accepted 1,977 steps, made
22,979 line search evaluations and stalled with two bad cells. At
least one pair of fixed side lengths made the ratio impossible on
the original connectivity. A test on this seed without adding cells
still had two violations after 32 local steps. Splitting just the
conflicting cell into five quads let the same patch solver pass in six
steps. At 1717 the first seed had 32 bad cells and no proven conflict.
It needed 15 local steps and no extra quads. The original search
stalled after 1,756 accepted steps. Keep the two cases distinct.

### Proposed construction

1. Start with a positive assembled pavement before heights and UVs.
   Keep the existing early return for already qualified geometry.
   Try up to six passes of the existing disjoint two-quad rotations.
   After each successful pass, use 24 steps of the power-two scaled
   descent from `scaled_rim._bounded_steps`. Keep the best measured
   ratio as in `QuadEdgeRotations`. Decline unsupported inputs.
2. Verify that every physical boundary vertex is accounted for by
   the seams using `local_quad_grading._fixed_rim`. Internal cuts can
   move. Apply `_collars` only to cells that both violate the limits
   and touch a vertex from `_conflicting_nodes`. Keep the existing
   maximum of 64 selected cells and the overall cell budget. A collar
   adds four quads and retains the original four sides and vertex IDs.
3. Factor out the existing local correction loop in
   `shared_quad_blocks._fit_steps`, keeping its current callers'
   settings and compaction unchanged. For the new path target edge
   ratio 7.0 and sine 0.12 with initial damping 0.02, up to 65 steps
   and 16 inner iterations. Keep the four-ring focus after step eight
   for fewer than 300 defects. Include every face incident to a movable
   vertex, guard positive turns and use the existing float32 correction.
   Skip final compaction for this variant. Recheck all physical and
   stored faces, exact pinned coordinates, manifold seams and budgets.
4. In a speculative chart, if a provisional grass disk has a 95th
   percentile edge ratio above 8 before its own repair, prefer the
   next ordinary partition. This is a selection heuristic. Every
   published grass quad must still meet its individual limits.
   At 1717 one such disk had a percentile of 150.6. Completing that
   branch produced a grass percentile of 6.39 versus the original
   3.80. Skipping it restored the identical original grass mesh.

### Paired surface replays

Each row compares a fresh numerical surface from the saved plan using
dev150 and an in-memory prototype. Times include retries inside the
surface. They exclude planning, component assembly and Blender. These
single observations use separate processes and have timing noise.

| Bergamo | Current s | Trial s | Pavement quads before / after | 95th percentile edge ratio before / after | Maximum sampled height difference |
|---|---:|---:|---:|---:|---:|
| 1841 | 19.69 | 3.92 | 6,749 / 6,725 | 7.31 / 7.00 | 1.66 mm |
| 1717 | 28.18 | 8.68 | 5,156 / 5,156 | 5.38 / 4.57 | 7.97 mm |
| 2998 | 30.14 | 12.57 | 5,118 / 5,086 | 4.03 / 3.89 | 6.42 mm |

Both grass meshes matched exactly. The stored pavement ranges stayed
at 0–80 mm with no measured drainage fill. The three stored peak slopes
were 5.03%, 9.96% and 16.27%. The maximum edge ratios at 1717 and 2998
increased slightly to 7.84 and 7.87. Vertex and cell-centre comparisons
in both directions had no misses. Sampled outlines agreed within
1e−9 mm and planar face-centre UV differences were below 5e−13.
These comparisons use numerical meshes. Recheck saved Blender output,
especially the six samples above 5 mm near (−264.403, −984.924) at
1717 and one near (−926.612, −999.341) at 2998. No visual acceptance
or citywide timing claim follows from these replays.

### Integration limits and recovery

* Start with ordinary source-height products only. Limit the trial to
  the standard CompoundQuadChart with BoundaryOwnershipCuts and one
  exterior, or its standard four-sided PhysicalHoleCuts child with
  one hole. Use exact types, the standard 100 or 300 iteration settings
  and initially 2,048–8,192 pavement cells. These are exploratory
  bounds. Keep derived chart classes, custom policies, multiple holes,
  experimental rim trials and independent grass solvers unchanged.
* The broader prototype applied to a 22,299-cell original corridor
  at 318 passed planar tests but failed later in height projection
  and station repair. Do not relax those checks. At 261 a two-hole
  variant failed on the first partition and made the full replay
  slower (56.97 versus 54.15 s). Deferring the failed partition gave
  52.41 s but changed heights by up to 13.81 mm. Exclude both families
  from the first implementation. No fixture IDs belong in dispatch.
* Give each ordinary product its own explicit trial state, passed
  through the surface builder to the qualifying charts only. Bound
  attempts across partitions. A declined local solve must leave the
  input intact. Resume the original correction on that input. If an
  accelerated chart was used and no valid product emerges, restore
  the shared source proof and replay the **whole** ordinary product
  once without the trial, including late failures. Keep the existing
  probe, collar and profile retry contracts. Avoid shadowing a
  cancellation or leaving mutable trial state across producers.
  Update signatures must invalidate old surface products. Test
  retries after planar success and after publication rejection.

### Native profile reuse for smaller fixtures

The independent `phase113_ports.py` probe skipped the initial scalar
sample overwritten by the vector port calculation. It used the vector
port values to populate the resolver's one-sided endpoint cache only
for an ordinary Approach with a Crown and a ProfileEdge at the exact
same parameter. Compute the second endpoint with the rule's original
arithmetic, including subtraction and addition. A near match is
insufficient. Never infer the station from the port alias. Do this
only within the original boundary build or immediate handoff of the
freshly computed port data. Do not trust caller-replaced boundary
arrays. Derived approaches and unmatched parameters keep their own
sampling, singular-frame errors and one-sided gradients.

| Network | Median boundary time in ms before / after |
|---|---:|
| Short pair | 34.66 / 22.84 |
| Divided cross | 75.07 / 42.88 |
| Merging Bundle | 48.18 / 36.14 |
| Profiled corridor crossing | 214.54 / 152.99 |

Three runs per variant after a separate check matched all four stored
part records. The 21 city boundary probes matched all 2,720 eligible
endpoint values and gradients and bypassed 32 derived endpoints.
This optimization alone cannot reach 10× on the synthetic networks.
Check both schedules, changed and unchanged Update, fallback, memory
and complete fresh clocks after integration.

Local diagnostic drivers under the street `junction_layout` artifacts
use the Phase 110 numerical environment and the isolated tests working
directory. `phase113_profile.py` measures synthetic task costs.
`phase113_planar.py` captured correction inputs. `phase113_local.py`
tests individual patches. `phase113_tight.py tight 18 1841` and
`phase113_tight.py tight 7 1717 2998` produced the table. Use fresh
tags for repeats. The wider probes are `phase113_accelerate.py` and
`phase113_select.py`. `phase113_cityports.py` checks the same-port
identities. The design probes patch a numerical process in memory.
Do not use these diagnostic patches in the addon.

## Phase 112. Beijing blocking repeats

Two serial fresh imports using the Phase 110 launcher, unchanged dev150
and factory Blender 5.2.5 passed independent reopening and audit. Use
`phase110_totals.py` with both candidate and check folder suffixes
changed from `bj_block` to `bj_repeat1` or `bj_repeat2`. Both matched
the original dev150 fingerprint and 2,827,014 quads. Peak private
memory sampled in the repeats was 1,987 and 2,025 MiB. Polynomial
fit warnings persisted and Blender reported a thumbnail write error.

| Run | Surface seconds | Combined seconds | Import seconds |
|---|---:|---:|---:|
| dev138 reference | 3073.75 | 3501.49 | 4879.93 |
| dev150 original | 285.06 | 367.22 | 961.12 |
| dev150 repeat 1 | 216.53 | 290.67 | 876.67 |
| dev150 repeat 2 | 204.22 | 269.82 | 873.17 |
| Reference / dev150 median | 14.20× | 12.05× | 5.57× |

Two of three combined runs cleared 10×. The slowdown did not repeat.
Its cause remains unknown. The reference is a single run. Next
investigate the synthetic shortfall and Bergamo construction costs.

## Phase 111. Timing variation and initial visual review

Keep the Phase 97 Bergamo reference fixed. For Beijing, compare
`phase{108,110}_bj_{block,prog}/candidate.json` by controller and
`junction_surface:` task key. Both schedules recorded 512 surfaces
per run. Among tasks above 50 ms in Phase 108, 222 of 281 slowed in
blocking mode (median time ratio 1.412). The largest increase, 10.15 s
at 553, explains only 12% of the 86.11 s total increase. Progressive
had 147 of 280 slower and a median ratio of 1.003. These observations
do not establish a cause. Repeat identical blocking runs serially
before choosing another optimization based on this difference.

The Phase 110 blocking views of Bergamo 483 and 210 under low-angle
sun showed no obvious pavement breaks with the published and worn
materials. The dark shading near the narrow link at 483 warrants
a closer comparison. These plan views cannot establish height or UV
equivalence. Reproduce with `phase110_launch.py read visualsbg bg 483 210`
using a fresh output tag under the junction_layout artifacts folder.

## Phase 110. Production check for a low-loss edge violation

### Full Blender results

All four imports, saved-scene fingerprint checks and independent audits
passed. Both schedules matched in each city. Times are seconds, with
combined including planning and junction grass. Blender could not write
thumbnails and Beijing emitted polynomial fit warnings.

| City | Schedule | Surfaces | Combined | Full import | Quads |
|---|---|---:|---:|---:|---:|
| Bergamo | Blocking | 1030.87 | 1435.62 | 2476.76 | 4549556 |
| Bergamo | Progressive | 983.21 | 1381.73 | 2582.61 | 4549556 |
| Beijing | Blocking | 285.06 | 367.22 | 961.12 | 2827014 |
| Beijing | Progressive | 219.73 | 281.95 | 1002.73 | 2827014 |

Compared with Phase 108, only the pavement and grass at Bergamo 483
and pavement at 210 changed. Task 483 fell from 292.27 to 9.37 s
blocking and from 288.77 to 12.48 s progressive. Pavement 210 went
from 1,958 to 1,574 quads. Include both in visual review.
Beijing part records were unchanged. The matched blocking comparison
with dev138 gave 10.78× surfaces, 9.54× combined and 5.08× full import.
Combined missed the target by 17.08 s. The variation since Phase 108
requires repeat measurements before attributing it to a code change.
The incomplete Bergamo historical reference still supplies no city ratio.

### Local results

The local fixed-rim solver now uses the squared edge lengths from the
linearization to check the 8:1 bound before stopping for low loss.
No new fit budget or relaxed acceptance limit is needed. The isolated
8.01 test failed before the change. Both 7.95 and 8.00 still stop
immediately. The patch convergence, compact island, compact region,
dense island, tapered island, island warp and quality correction suites
passed all 50 tests.

The ten-Section Blender 5.2.5 crop at 483 ran the production backend
without instrumentation or solver substitutions. Surface task times
were 7.650 s blocking and 7.800 s cooperative. All seven part records
and task order matched. A warm Update after switching schedules rebuilt
and removed nothing. Pavement and island vertices, faces and UVs
matched the Phase 109 experiment exactly. The stored pavement had
5,810 quads, maximum ratio 7.984, peak slope 16.963% and zero measured
fill. Grass had 737 quads and zero slope. These crop times exclude
the other city tasks. They do not measure a full-city speedup.

Beijing 1014 also matched the Phase 94 edit records. A 5 cm move
and width change matched fresh results, restoration reproduced the
original, and 10× display exaggeration preserved faces and UVs.
Both schedules agreed. An injected late rejection retried successfully
without refinement.

### Synthetic controls

All nine control records matched Phase 94 including the short-pair
edit. Three fresh pairs alternated solver order without a concurrent
city benchmark. Median sums for the three networks that completed in
both versions are in seconds. The historical solver could not build
the fourth, the profiled corridor crossing. Current schedules matched
on its 19 parts.

| Schedule and clock | dev138 | Current | Speedup |
|---|---:|---:|---:|
| Blocking surfaces | 4.0158 | 0.8934 | 4.49× |
| Blocking combined | 4.3941 | 1.0493 | 4.19× |
| Cooperative surfaces | 3.6526 | 0.7654 | 4.77× |
| Cooperative combined | 3.9162 | 0.8286 | 4.73× |

The blocking combined ratios were 1.59× for the short pair, 3.20×
for the divided cross and 6.85× for the merging Bundle. All remain
below target. The improvements compare the entire current solver
to dev138. They do not isolate the effect of this patch.

Local drivers in junction_layout are `phase110_launch.py verify roundabout`,
`phase110_controls.py`, `phase110_pairs.py`, `phase110_edit.py edit1`
and `phase110_series.py bg bj`. Use the isolated tests directory,
the Phase 108 memory guards and fresh output names. Backend digest
`59d95078a6b1e67ea798e8680d94f28c958b49251ef1d5744af6707a8bbf330a`.

## Phase 109. A premature stop on the island at Bergamo 483

### Completed Phase 108 benchmarks before the proposed change

All four fresh Blender 5.2.5 imports saved, reopened, reproduced their
scene hashes and passed the independent mesh audit. The queue exited
successfully. Blocking and progressive matched for each city, including
task order, settings and part records. Thumbnail writes failed and
Beijing emitted polynomial fit warnings. The following clocks are
seconds including rejected attempts within each task. Combined includes
compound planning and junction grass. Import excludes saving and auditing.

| City | Mode | Surfaces | Combined | Import | Peak import resident MiB |
|---|---|---:|---:|---:|---:|
| Bergamo | Blocking | 1,189.13 | 1,583.83 | 2,532.46 | 2,949 |
| Bergamo | Progressive | 1,203.81 | 1,588.25 | 2,753.46 | 3,160 |
| Beijing | Blocking | 198.95 | 259.60 | 805.91 | 1,928 |
| Beijing | Progressive | 197.71 | 258.12 | 914.85 | 2,238 |

Bergamo covered 35 networks, 1,116 surface tasks and 4,564,238 quads
including 1,269,405 junction pavement quads. Maximum stored edge ratio
was 7.994. Beijing covered 10 networks, 512 surface tasks and 2,827,014
quads including 512,751 junction pavement quads. Maximum ratio was
7.986. The matched Beijing blocking comparison in `phase108_totals.py`
gave **15.45× surfaces, 13.49× combined and 6.06× import** versus dev138.
The historical Bergamo 8,707.83 s until failure on component 7 remains
a practical reference only. It cannot supply either matched city ratio.

### Cause and experimental repair

At 483 the production dense island attempt failed in
`dense_island.refine_steps`. The accepted PhysicalHoleCuts fallback
raised the total surface task to 292.27 s blocking and 288.77 s
progressive. The ten-Section crop uses only the five member junctions
and their incident Sections. Its standalone Python 3.12 / NumPy 2.3.5
run reproduced Phase 95a pavement position and face hashes. Blender
Python 3.13 / NumPy 2.3.4 rejected the compact attempt both on that
crop and on the earlier saved component plan. Both Blender replays
matched through the failing patch. All three used identical input
and reduced XY loops. The initial fit seeds differed across runtimes
by at most 4.1e-12 m, with larger differences after iterative fitting.
No single runtime library has been isolated as the cause.

In Blender, refinement left **one** quad at 8.007579 physically and
8.009601 after storage. Both the four-node and expanded 19-node fits
returned after zero iterations. In
[fit_patch_steps](../way/street_network/python_backend/fixed_rim_quad_repair.py)
the sum of squared residuals was 0.001594, below the 0.002 stopping
threshold. A single ratio violation can cost as little as
`log(8/7.7)² ≈ 0.001461`. A small aggregate loss therefore cannot
establish that every face meets the hard edge bound.

The diagnostic changes only this early exit. Given squared edge lengths
already computed in the linearization, require every face maximum to be
at most 64 times its minimum before stopping for low loss. Keep the
iteration budget, pinned rim, physical and stored checks, and fallback.
One additional step on 12 incident faces qualified the compact path.
This is an experimental substitution in the diagnostic process only.

| Mesh | Pavement quads | Grass quads | Peak stored slope | Drainage fill |
|---|---:|---:|---:|---:|
| Phase 108 Blender fallback | 17,206 | 3,639 | 16.94% | 0 mm |
| Standalone compact crop | 5,798 | 737 | 16.96% | 0 mm |
| Blender compact experiment | 5,810 | 737 | 16.96% | 0 mm |

The local slope limit is 17.60%. Maximum stored pavement ratio in the
experiment was 7.984 with minimum corner sine 0.0564. From product entry
to pavement capture took about 10.45 s under instrumentation. This
excludes planning and is not a matched replacement for the city clock.

The float32 comparison sampled vertices and face centres both ways.
Against the standalone compact crop the pavement rims matched exactly,
all samples matched in XY and the maximum height change was 4.43 mm.
Against the Blender fallback the maximum sampled rim shift was 0.443 mm,
no centre missed and 2,315 of 49,210 pavement samples were unmatched
vertices. Of the shared samples, 443 differed by over 5 mm. The maximum
was 23.6 mm near **(-1342.637, -617.599) m** beside the island. Inspect
this location under grazing light. Common centre UV differences were
below 1e-12 units. Drainage here treats rim vertices as outlets.

Local diagnostics in junction_layout run from the isolated tests folder
on the Phase 108 backend. `phase109_read.py pycrop crop` runs standalone.
Use `phase109_launch.py read blplan plan`, `read blbase crop` and
`read blfix crop repair` for the two baseline probes and the experiment.
The baseline probes stop deliberately at the rejection. Use
`phase109_launch.py inspect extracted` and `phase109_compare.py` for
the saved fallback comparison. These names refer to existing captures.
Use fresh output names on rerun. Next implement a regression for the
low-loss violation and a passing control, then test the unmodified
production path on the crop and verify downstream quality and parity.

## Phase 108. Separate import and independent validation

Phase 107 blocking Bergamo completed 35/35 ground networks and
4,564,238 quads in 2,739.425 seconds. The subsequent in-process audit
hit the 3.25 GiB limit before saving the scene. The incomplete audit
does not establish mesh acceptance or either intersection clock.

The new harness saves the imported scene and candidate task inventory
after clearing runtime caches, then exits Blender. A second isolated
Blender process checks the reopened scene and component fingerprints
against the import before running the same independent mesh audit.
Both processes retain the 3.25 GiB cap and 1 GiB system reserve.
Replaying the Phase 100 Beijing blocking file in `phase108_replay`
reproduced the entire quality report exactly across 10 components
and 2,827,014 quads. Peak sampled private memory was 1.73 GiB.

Run `phase108_series.py bg bj` in the local junction_layout artifacts
from the isolated tests directory. The solver digest is unchanged from
Phase 107. Each import folder contains the scene, mode and task report.
The corresponding `phase108_check_*` folder holds the independent audit.
Require both successful guards and the matching audit before accepting
a scene. The series checks parity between schedules for each city.
Use `phase108_totals.py` for the Beijing blocking comparison and
`phase108_read.py` through the isolated launcher for visual review.

## Phase 107. Selection-cut seam in production

`curb_layout._selection_mouth` implements the Phase 106 target of 7 for
a straight two-control Section on a single-piece approach. It only acts
at a marked selection cut, before constructing the finite boundaries.
The routine checks both contacts, the minimum mouth reserve, row spacing
and the proposed grid. An equal-width straight back curb is eligible.
Width continuations and half-profiles retain their previous policy.

The production run of `phase106_tails.py` matched all expected part
hashes, including UVs. The terminal mouth, scope boundary and source
support suites passed 36 tests. The new synthetic test covers both source
directions and interpolation modes, extension into a normal road span,
then cooperative restoration of the original geometry and UVs.

The full-city queue is `phase107_series.py bg bj` in the local
`junction_layout` artifacts, run from the isolated checkout's tests
directory. Backend digest
`21cca1ec127f923e908030b004870b7f39211c7dc736ba3b5223bc9e80cb787d`.
The local checks alone do not establish city-wide results.

## Phase 106. Straight road cut just beyond a junction

The Phase 105 Blender queue stopped after the first blocking import.
Bergamo committed 34 of 35 networks in 2,288.66 s. Component 4 failed
the stored edge ratio limit on road 391. This partial import is excluded
from speedup and parity claims. No later queue entries ran.

The diagnostic `phase106_tails.py` in the local `junction_layout` artifacts
uses the captured Bergamo input for Sections 152, 153, 391, 392 and 393.
It reproduced the Phase 95a full-component vertex, face and UV hashes for
road 391 and junction 781. That standalone build did not test publication.
The junction leaves 11.991 mm to the selection cut. All 32 road quads
have two rows of about 6 mm against a transverse pitch of 337.5 mm.
The maximum ratio is 56.29 before float32 conversion and 56.60 after it.

### Design experiment before the Phase 107 implementation

Keep the selection cut open and fixed. Retain the existing circular
contacts, radii, sweeps and profiles. Move the internal seam back toward
the junction within the straight lead after both contacts. For transverse
pitch p and two longitudinal intervals over remaining length g, the
long-to-short ratio for a very short straight tail is 2p/g. When g is
below p/4, target g = 2p/7 to leave headroom under the 8 limit. Recheck
the candidate grid in physical and stored coordinates. Keep the final
scene guard at the actual publication scale.

Use the initial footprint after corner resolution and before constructing
the boundary curves. Do not change the general outward-only mouth
extension policy used by later contact and ownership searches. Require
a straight final span, an explicit outer selection cut, full profile,
room beyond both contacts and all required reserves, and no seam crossing.
Leave free-end absorption, through connections, occupied ends, grade
handoffs and width continuations alone.

| Tested seam | Stored road ratio | Stored junction ratio | Combined quads | Peak slope | Max sampled height change |
|---|---:|---:|---:|---:|---:|
| Original | 56.603 | 7.258 | 1,117 | 6.58% | — |
| Half remaining distance from contact | 5.158 | 7.365 | 1,173 | 9.20% | 2.82 mm |
| Target 5 | 5.006 | 7.220 | 1,191 | 7.14% | 2.47 mm |
| Target 6 | 6.004 | 7.458 | 1,109 | 6.89% | 5.11 mm |
| **Target 7** | **7.008** | **7.402** | **1,109** | **6.76%** | **2.67 mm** |

Target 7 moves the seam by 84.44 mm, the least of the tested repairs.
The cut row and circle parameters matched exactly. All 17 vertices
of the new seam coincided exactly with the junction. The joined pair
needed zero drainage fill. Sampling vertices and face centres in both
directions found no missed centres and at most 0.51 mm height difference
at the 99th percentile. The maximum sampled outline change was 3.88 mm.
These comparisons use the physical mesh. The ratio columns use float32
at unit scale. Only the road and junction part hashes changed in this crop.

Run `phase106_tails.py` from the isolated checkout's tests directory.
The Phase 105 digest runs the experimental comparison once. On a new
digest the script runs the unmodified backend and compares all crop
part hashes against the saved target-7 experiment in `phase106_tails.json`.
The comparison requires the local Phase 21 inputs and Phase 95a report.
Production tests should also cover both source directions, Exact and
Smooth, unchanged valid spans, Update, and both scheduling modes.
Full city publication, coverage and performance remain unverified.

## Phase 105. Local repair in the production solver

The production solver now offers a local repair for 1–256 stretched
cells on a failed positive chart with a verified tiny auxiliary contact.
It preserves the original rim. Above 256 the dense repair is unchanged.
Only a product trial can use the new path. Acceptance is tracked
separately from the collar allowance. If later construction fails, the
ordinary trial can replay without the speculative repair. A failed
local fit continues to the existing sampling alternatives.

The sparse contact, source exterior sampling, quality correction, early
layout, graded cut and split prefix suites passed all 50 tests. The
isolated Blender 5.2.5 run of `phase105_launch.py read crop` used the
96-Section input from Phase 103 with no solver substitutions. Blocking
and cooperative builds matched all 120 part records and the task order.
Switching schedules on each committed engine rebuilt and removed zero
tasks. Junction 2685 took 6.466 and 6.692 seconds respectively. Its
pavement contained 2,436 quads and separator 8 contained 18,699.

The full-city queue is `phase105_series.py bg bj` under the local
`junction_layout` artifacts. Run from the isolated checkout's tests
directory. Backend digest
`649ce0320adebcc9766d0a216c25eb485e8ee80005472984751b27a17e3d86b7`.
The crop does not establish city-wide coverage, speed or parity.

## Phases 102–104. Preserve the junction rim before changing a separator

**Design result, tested in a separate process only.** A bounded local
repair of a failed pavement layout let the existing median construction
finish in Blender. Production still has the Phase 101 dispatch. Do not
count the diagnostic as a complete city or a production benchmark.

### Why the separator differed

The Phase 102 worker rebuilt the same original input in both runtimes.
The 93-Section crop reproduced the Phase 101 failures on the second
fixed-rim panel, down to the 25.826 and 26.831 edge ratios. The crop
also cut off a junction needed for final overlap validation. Phase 103
therefore kept adding all arms of any junction with at least two arms
already selected, and completing Section connections, until stable.
The result has 96 Sections and 42 intersections. Its standalone
separator matched the 18,683-quad Phase 95 component record.

Junctions 2685 and 2691 form one compound. Compare the initial
`base0.npz` meshes in `phase103_trialbg` (Blender 5.2.5, Python 3.13,
NumPy 2.3.4) and `phase103_trialnum` (Python 3.12, NumPy 2.3.5).
The 2,404 face records and all 340 exterior vertices matched exactly.
Interior coordinates already differed by up to 3.51 mm per axis.
This does not isolate a particular library or instruction as the cause.

After ordinary correction, standalone had 281 faces over the ratio
limit and Blender had 138. In `CompoundQuadChart._build_with_recovery`
only counts above 256 admitted the independent-vertex repair for tiny
generated contacts. It reduced the standalone defects enough for local
grading and retained the 124-vertex separator input. Blender skipped
that repair AND sparse grading, then took a long sequence of retries.
It accepted 1,410 pavement quads and a different 112-vertex panel rim.
The latter contains two 2.824 mm intervals next to approximately 0.485
and 0.664 m intervals. The standalone chart algorithm also rejected
this Blender rim. The disagreement occurs before the separator.

### Two alternatives tested

1. Phase 103 appended a last-resort 2× interior spacing to the refined
   separator strategy. The Blender crop passed with 537 panel quads
   and 17,508 quads in the assembled separator. This alone leaves the
   expensive pavement retries intact. The same panel did not consistently
   pass after rotation, translation or small moves. A separate numerical
   test of a 2× layered seed, the existing grass shape correction and
   `local_quad_grading.grade_steps` in place of anisotropic refinement
   passed 13 placement/edit probes with 507 quads. Retain this as a
   contingency only. It has not been qualified on an assembled median.
2. **Preferred.** Phase 104 offered `grade_steps` on the existing
   unsuccessful pavement candidate for 1–256 ratio failures, retaining
   `grade_dense_steps` above 256 and the same original-source guards.
   The unchanged local grader checked angular and stored defects too
   (139 initial defects), added 32 interior quads and kept the exact
   original rim. This restored the same 124-vertex XYZ panel input as
   standalone. No change to separator code was needed.

In the Phase 104 Blender crop, the 2,436-quad pavement had maximum
physical/stored ratios 7.9171/7.9132 or lower and minimum stored
corner sine 0.0599. The maximum measured slope was 17.185% against
its sourced 17.6% allowance. The separator had 18,699 quads. Its open
median run had 9.958% maximum stored slope and zero drainage fill.
A separate unchanged four-sided run measured 13.201% in all three
diagnostics. Do not infer a 10% bound for that separate run.
The network passed final overlap validation. The owner build took
6.6 s versus about 90 s in Phase 103. The two processes experienced
different loads and this comparison is diagnostic only.

### Implementation handoff

Keep the dense branch unchanged. For the sparse case preserve the
same filled single exterior, claims and `tiny_auxiliary_edges` checks.
Attempt the existing resumable local grader before replacing the
sampling. Retain all original recovery paths on rejection. Protect
against late failures as well. Use the existing product-scoped
`CollarTrial` with a separate flag for an accepted sparse repair, so
ordinary construction can retry once without that speculative branch
on a later failure. Do not consume the collar count for this purpose.
The trial state must remain local across cancellation and suspension.
Test the 256 boundary, no witness, failed repair, late failure and
both schedules. Preserve physical and published checks.

The diagnostic drivers live in the local `junction_layout` artifacts.
`phase104_import.py` injects the trial using source substitution. Do
not use that injection to validate production. Use its crop function
with depth 2 and a fresh isolated launcher, without the substitutions,
and compare both schedules. Use the source input in
`phase21_inputs/bg_inputs.json`, component key 7. Recheck all cities
using a new digest and output folders. Phase 101 stopped before the
progressive run. The post-fix checks for full-city parity, performance,
appearance, Update and synthetic controls remain open.

## Phase 101. Stable overlap validation order

Reopening the Phase 100 Beijing scenes confirmed identical manifests
across all 10 components and 7,839 task fingerprints. Every mesh
record matched. The strict scene comparison still detected two copies
of one difference, the Bundle 5 overlap batch count on the separator
and pavement. Both checked 6,867 quads, 12,041 index entries and
19,087 candidate pairs, with 21 vs 22 separating-axis batches.
See `phase100_bj_diff/diff.json` and `phase100_bj_sat/guard/stdout.log`.

The external cap assembly appended junction meshes in set order.
The spatial validator forms batches from consecutive faces. Sorting
the owner keys before assembling the input keeps the order reproducible.
The new fixture failed under hash seed 1 with [201, 202, 100] before
the change and passed with [100, 201, 202] afterward. All eight tests
in the hydrated external run, assembly and Bundle plan suites passed
under seed 0. No validation counters or checks were removed.

The new `phase101_series.py bg bj` queue uses backend digest
`0e5cf7aff743b7ce5c8e71096331521cdda076e905a4d71179fdd6c5fc61a053`.
**Bergamo blocking failed.** Blender committed 34 of 35 components
in a partial import (2,936.59 s in the console). The queue exited
before progressive Bergamo or either Beijing job. No Blender worker
remains from this series. See `phase101_bg_block/mode.json` and
`guard/stdout.log` inside that folder. Do not count this as an
accepted import or a speed measurement against the historical solver.

The reported component 4 failed at `separator:8`. In the captured
inputs Bundle 8 belongs to the component keyed by minimum Section ID 7
(688 Sections). The layered attempt reported edge ratio 25.826 and
partition block 1 reported 26.831. No fallback passed. The Phase 95
standalone blocking report `phase22_phase95a_bg_7_production_block.json`
has 18,683 grass quads for that separator. The first step is to isolate
the failing fixed-rim input and compare its ordering, coordinates,
settings and branch decisions across Blender and standalone execution
before considering changes to chart construction. Keep existing coverage
and quality checks. Use new output directories for fresh runs.

The unexecuted `phase101_read.py` is a visual review driver for
successfully audited scenes only. Update its input location for the
next successful series. Review Bergamo 483, 510, 1673, 2581 and 2857
and Beijing 215, 486, 912, 1014 and 1145 in the isolated profile.

## Phase 100. Stable Update fingerprints across imports

The two ordinary prefix signatures now omit the random network UUID.
The runtime scopes and Update coordinator still enforce network ownership.
Old affected records can be invalidated once when their signatures change.
The 28 tests in the ordinary source prefix atlas, split prefix and junction
bank transition suites passed. The native signature unit test supplies a
controlled inventory to isolate the signature from chart construction.

Replaying Beijing 1014 with the two saved UUIDs now gives identical task
digests. Switching schedules rebuilt zero warm tasks in both directions.
Restoring each manifest recalculated 15 internal tasks and replaced no
published parts. Each updater rejected the other network.

The fresh Blender series uses `phase100_series.py bj bg` in the local
`junction_layout` artifacts with backend digest
`75b1631ab2ff709fe67bfdae7282bfd586c78333755d00314342b9c7f5fb2b22`.
### Beijing blocking results

The fresh blocking run passed the independent mesh audit and completed
all 7,839 tasks, including 512 surface tasks. Against Phase 92 dev138,
surface work dropped from 3,073.745 to 228.483 s (13.45×), combined
intersections from 3,501.486 to 307.481 s (11.39×), and full import
from 4,879.928 to 900.111 s (5.42×). Compound planning took 78.992 s
and junction grass 0.006 s. Use `phase92_totals.py` with the candidate
directory set to `phase100_bj_block`. This was a single pair. Short
synthetic runs and profiling overlapped part of the current import.

All 1,484 part records, task order and settings matched Phase 98 blocking.
The output contains 2,827,014 quads including 512,751 junction pavement
quads. The worst edge ratio was 7.986. Peak resident memory was
2,149.95 MiB and sampled peak private memory was 2,287.45 MiB.
NumPy emitted polynomial fit warnings. The scene saved despite a failed
thumbnail write. Progressive import passed the mesh audit in
1,050.959 s, with 196.565 s for surfaces and 266.725 s combined.
See Phase 101 for the remaining metadata discrepancy. The Phase 100
queue stopped before Bergamo.

### Post-fix edits and synthetic controls

`phase100_edit.py edit1` reproduced the Phase 94 results for Beijing
1014. Both schedules matched after a 5 cm move, a 5 cm width change,
restoration and 10× display exaggeration. The move and width edits
matched fresh builds. Unchanged updates rebuilt nothing. An injected
late failure replayed the same construction without refinement and
recovered the previous 1,755-quad junction.

`phase100_controls.py` matched all nine Phase 94 control records,
including the short pair edit. In `phase100_pairs.py`, three fresh
process pairs alternated solver order. The table gives median seconds
for the sum of the three completed networks per run. These are
exploratory timings because the Blender city job ran concurrently.
Do not treat them as isolated benchmarks. Check inputs, output keys,
within-solver schedule parity and unchanged Update before comparing.

| Three synthetic networks | dev138 | dev150 with stable signatures | Ratio |
|---|---:|---:|---:|
| Blocking surfaces | 4.7997 | 1.1976 | 4.01× |
| Blocking combined | 5.2290 | 1.3956 | 3.75× |
| Cooperative surfaces | 4.7092 | 1.0535 | 4.47× |
| Cooperative combined | 5.0177 | 1.1363 | 4.42× |

The short pair, divided cross and merging Bundle all remain below
10× in this sample. The fourth fixture, the profiled corridor crossing,
completed with 19 parts in both current schedules. Historical blocking
failed during compound planning with “The two original banks have no
concave local turn”. Exclude it from both timing totals.

### Cost distribution in the four controls

Run `phase100_profile.py` from the isolated checkout's tests directory.
The first pass wraps just the three types of task in the combined clock
with cProfile. The second counts identical station and profile arguments
on the same Approach object. Both compare output hashes against the
unmodified control. Percentages are inclusive diagnostic samples, so
do not sum overlapping functions or use them as speedup measurements.

| Fixture | Partition with recovery | Boundary conditions | Gradient calls | Distinct inputs |
|---|---:|---:|---:|---:|
| Short pair | 28.1% | 37.7% | 226 | 89 |
| Divided cross | 45.2% | 32.4% | 461 | 185 |
| Merging Bundle | 55.5% | 20.6% | 162 | 63 |
| Profiled crossing | 30.4% | 30.9% | 991 | 392 |

Across the four controls, 1,111 of 1,840 calls repeated the same
Approach identity, station and lateral argument with the same shape,
dtype and bytes. Reuse requires stable approach state and must preserve
the distinction between native and derived profiles. In the merging
Bundle, fixed-rim fitting alone accounted for 28.1% of the combined
clock under profiling. Eliminating duplicate gradients alone cannot
close the gap on these controls.

## Phase 99. Cause of the Beijing Update fingerprint mismatch

The two imports assigned different network UUIDs to the same Beijing
inputs. In component 1, the 16 affected junctions use the two prefix
signatures in [ordinary_source_prefix_atlas.py](../way/street_network/python_backend/ordinary_source_prefix_atlas.py).
Ten junctions use complete profiles and six include native half profiles.
Both `_complete_profile_signature` and `signature` in dev150 include
`context.network.uuid`. That value identifies the imported instance.
It has no effect on the positions of the vertices.

The read-only replay extracted both manifests from the saved scenes,
recomputed the compound plan in Blender and reproduced the blocking
fingerprints. Substituting only the other UUID in the returned prefix
tuples reproduced the progressive fingerprints for all 16 mouth layouts,
16 surfaces and two nearby seam layouts. All 18 changed tasks with no
changed parent were in this set. Every other difference was reachable
through changed dependencies (152, then 81, then one). Source
fingerprints and dependency lists were identical. The other nine
components had no manifest differences. See `phase99_inspect.py`,
`phase99_read.py` and `phase99_roots/matched.json` in the local
`junction_layout` artifacts.

The Phase 94 crop of Beijing 1014 reproduced five different task
fingerprints across the two UUIDs with identical mesh records. With a
fixed UUID, switching schedules on the warm engine rebuilt zero tasks
in both directions. Restoring each manifest and hydrating published
part identities and metadata recalculated 15 internal tasks and
replaced no published mesh. Both engines refused a different network.
This was a numerical Update check on one crop. There is no evidence
here of unnecessary same-network replacements in the full city.

**Next change.** Omit the UUID from the two persisted prefix signature
tuples only. Keep the network checks in both scope validators and the
Update coordinator. Retain the physical tokens, original source
records, ranges and all dependency digests. The changed tuple format
will naturally invalidate affected old entries once. Cover both
profile families, changed inputs and cross-network rejection. Keep the
strict full-scene fingerprint comparison and repeat the native imports
in new output directories. Do not mix the dev150 archive with new
results. The previous timing evidence remains specific to dev150.

## Phase 98. Native Blender validation of dev150

**Beijing mesh parity passed. Stored Update signatures differ.**
Progressive import took 777.707 s, with 172.233 s of surfaces,
224.348 s of combined intersection work and 2,299.51 MiB peak resident
memory. Both schedules completed the independent geometry audit.
The progressive and blocking imports produced identical settings,
ordered task keys and mesh records for all 1,484 parts. Do not infer
a scheduling speedup from one pair.

The strict scene comparison stopped the queue before Bergamo.
Reopening the two saved scenes with `phase98_inspect.py` found 268
different task fingerprints in the controller manifests. This includes
16 mouth and 16 junction surface records, with no different compound
plan fingerprint. The other compared fields, including source data,
output metadata and transforms, matched. See
`phase98_bj_diff2/diff.json` for the breakdown. Check the first
divergent task signature inputs before changing cache invalidation.
Do not drop fingerprints from the comparison. The saved files support
replay. The effect on an actual Update remains unverified.

The Beijing blocking import passed the independent stored geometry
audit in Blender 5.2.5 LTS, build `5f2fd03c4701`, NumPy 2.3.4. The
Phase 92 historical measurement and this run agree on the source
checksum, scoped inventory, exclusions, component inputs, settings,
7,839 ordered tasks, 1,484 output keys and resource limits. Both ran
from fresh inputs. Every task was rebuilt. The earlier solver was
timed separately. Treat these numbers as a single observed pair.

| Beijing blocking | Historical dev138 | dev150 | Ratio |
|---|---:|---:|---:|
| 512 surface tasks | 3,073.745 s | 223.886 s | 13.73× |
| Compound planning | 427.733 s | 62.065 s | 6.89× |
| Junction grass | 0.00755 s | 0.00681 s | 1.11× |
| Combined intersections | 3,501.486 s | 285.957 s | 12.24× |
| Entire Import action | 4,879.928 s | 937.927 s | 5.20× |

The stored scene contains 2,827,014 quads including 512,751 junction
pavement quads. Maximum edge ratio was 7.986. Peak resident memory
was 2,191.86 MiB and peak private memory was 2,357.30 MiB. Relative
to the native dev149 scene only junction pavements 215, 486, 912,
1014 and 1145 changed. NumPy emitted polynomial fit warnings.
Writing a thumbnail failed in both runs, including with a profile-local
home. Both scenes saved and reopened. Lighting and material review
remain separate.

The local drivers are `phase98_launch.py`, `phase98_import.py` and
`phase98_series.py` under `artifacts/streets/junction_layout`. The
blocking scene is `phase98_bj_block/bj_blocking_dev150.blend`.
Use the Phase 92 totals check with `after` set to `phase98_bj_block`.

## Phase 97. Accepted historical reference for Bergamo

Use **8,707.83 seconds (2 h 25 min 8 s)** as the agreed practical
historical reference. The recovered dev138 blocking run on component 7
of Bergamo (688 Sections) exhausted the direct quad chart layer budget
at roundabout 483. The queue stopped there. Preserve the failure record
in `phase22_phase97a_bg_7_production_block.json`. No historical repair
or further historical city run is planned for this benchmark.

This is elapsed numerical build time up to failure, including work
outside intersections. It cannot establish a full-city or intersection-only
speedup. Phase 95 dev150 completed both numerical schedules. Its blocking
surface task for 483 took 6.77 s and produced 5,798 pavement quads.
Keep that task time separate from the historical component time.

Next, qualify the current solver in Blender on both cities. Check ground
coverage, both timing measures, memory, schedule parity, local edits and
visible surface quality. Prioritize 483 and 1673 in Bergamo and the
changed Beijing profiles. Keep the synthetic controls.

The historical package read all Phase 21 inputs. Its reserialized
network hashes and ordered provider tasks matched both Phase 95
schedules for every component. Run `phase97_inputs.py` from the same
environment as the workers to reproduce this check. It constructs
the dependency graphs only. The counts below are per schedule and
include tasks with no mesh output.

| City | Components | Sections | All tasks | Surface tasks |
|---|---:|---:|---:|---:|
| Bergamo | 35 | 2,185 | 15,976 | 1,116 |
| Beijing | 10 | 1,091 | 7,839 | 512 |

The recovered dev138 package with the Beijing overrides ran on Bergamo
component 2233. Its three Sections, task order, input hash, four parts,
positions, quads and UVs matched dev150. Repeating Update rebuilt no
tasks. This small blocking run checked the harness. Its one surface
took 0.016 s and the combined time was 0.175 s. The corresponding
Phase 95 times were 0.025 s and 0.136 s. These short intervals cannot
establish city performance.

The drivers live alongside the Phase 96 evidence in the street
artifacts directory. Use the isolated Blosm tests directory as the
working directory. Use Python 3.12.14 with NumPy 2.3.5, hash seed zero
and one thread each for OpenBLAS, MKL and OpenMP. Run with `-B -s -u`.

* `phase97_load.py` checks the archive and loads the effective historical
  package before the profiler imports any backend code.
* `phase97_run.py bg 7 block production phase97a` is the initial large
  run. Never start a second copy while a worker is alive. The runner
  checks the normalized input, monitors a 1 GiB system reserve and
  limits sampled resident memory to 1,600 MiB. The progress log records
  task starts. It does not establish completion.
* `phase97_series.py --follow` waits for the initial report, checks it
  and runs the rest serially. After a successful initial report the
  same driver without the flag can continue an interrupted series.
  Investigate any partial logs or failed reports first. Preserve failed
  attempts. Never count them as completed components.
* `phase97_compare.py` checks matched settings, task order, ownership,
  materials, input, task totals and unchanged Update against Phase 95.
  It lists changed parts for geometric review. The two versions were
  measured at different times. Repeat matched pairs on the same host
  before using a timing threshold for qualification.

## Phase 96. Is 10× still feasible?

**Beijing has one successful timing comparison. Bergamo is still open.**
The Phase 92 Blender measurements were 15.16× for surface tasks and
13.49× including planning and grass. They compare the historical
integrated dev138 with dev149. Phase 95 measured dev150 numerically.
The goal also requires final quality and coverage checks. These figures
do not establish a tenfold speedup for the Import button.

### Bergamo and the comparison version

At the Phase 95 blocking times, the earlier implementation would have
to spend at least 7,730.84 s on surfaces and 10,918.97 s combined to
demonstrate 10× at the current speed. These are thresholds, not timings
from the older solver. The old 34-of-35 run rejected junction 1673.
That run used **no test module overrides**. The saved Beijing reference
used 16 overrides, eight with changed content. Its performance and
coverage in Bergamo are unknown. The first complete city comparator,
dev143, already includes extensive changes. Against that later version,
a further 6.31× surface and 6.79× combined improvement over dev150
would be necessary for 10×. Keep those comparisons separate.

The historical numerical sources have now been recovered. The local
`junction_layout/phase96_dev138.zip` contains 298 backend Python files,
the 16 overrides, the source fingerprint code and a manifest of 1,078
source hashes. It is a numerical test fixture, not an installed addon.
Reconstruction used the November 28 R6 snapshot, the tested intermediate
source sets, the two December junction fixes, the reference at
`d223fa6e` and the saved module overrides. Recovered portions include
the paired slope retry and the fixed-rim publication correction.
The full signatures match the December 2, 4 and 9 controls and the
December 10 and 11 measurements. The two final signatures are obtained
by appending either no overrides or the sorted module names and their
byte digests to the installed signature as in `qualify_city_dispatch_full.py`.

* Archived ZIP SHA-256 `85cdffe7e069ad404317b6c5e0e863f81710bf75e805025be815c6a086f75ceb`.
* Saved Beijing signature `6add049c9a46c1457de677700889bed561014ff030b0fdd8a88e52d830ea58c1`.
* Effective numerical package after applying overrides, using the Phase 76
  Windows relative-path digest, `773b856f09a4e54c7e7c67271a53c758316f0c22757a5b888110fefe43c56aea`.

### Where the current time goes

The 33 junction pavements with at least 5,000 quads accounted for
466.83 of 773.08 surface seconds and 42.8% of combined time in the
Phase 95 blocking run. Eight used `PhysicalHoleCuts` and accounted for
204.34 s. Holding every other cost constant, making the 33 instantaneous
would improve current surface time by at most 2.52× and combined time
by 1.75×. Even making all planning instantaneous as well only raises
the combined bound to 3.57×. These bounds concern **additional**
improvement over dev150. They do not limit the gain over dev138.

Disjoint timers on a separate replay of the 33 surfaces charged 397.91
of 565.57 s to layout within accepted products. This includes nested
attempts. Height initialization took 56.74 s, grading 36.61 s, boundary
conditions 22.12 s, repair 20.72 s and publication correction 16.92 s.
Unsuccessful whole product attempts accounted for 11.31 s. This last
number excludes internal rejections in successful products. All
pavements and any junction grass reproduced the Phase 95 position,
quad and corner UV hashes. These diagnostics have overhead. Never
add their times to the full-city run.

A second replay measured the interior fit with the rim held fixed
on Bergamo 122, 147, 261, 274, 318, 468 and 1841. All seven repeated
the same output hashes. Of 262.80 s, 116.28 s went to 981 fits.
The 599 fits that accepted their full iteration allowance cost 114.73 s.
A repeated input XY, connectivity and solver setting within the same
site accounted for only 1.86 s in aggregate after the first call.
The 185,085 proposals returning infinite energy cost just 3.93 s.
Finite evaluations took 56.34 s and gradient calculations 34.90 s.
At 122 one 37,480-face chart tried ten scales per iteration for all
300 iterations. Reaching a limit does not prove that earlier stopping
is safe. Check intermediate worst edge ratio, corner sine, positive
area, rim, eventual acceptance and the cost of subsequent retries
before proposing a different fit. A whole-fit cache has little upside.

| Component | Groups | Planning replay | Construct outlines | Finalize clearances |
|---|---:|---:|---:|---:|
| 7 | 75 | 253.34 s | 176.13 s | 71.85 s |
| 18 | 113 | 99.98 s | 25.68 s | 71.01 s |

Group membership, claims, boundary spans and XY matched the saved
plans. Near 318, two rejected outlines of six and seven members took
17.02 and 17.54 s. The ten-member outline took 40.58 s. In component
18, 2,200 of 4,130 samples during finalization were inside a source
strip containment check. Samples locate calls and do not measure
elapsed time. Count identical proof inputs before adding reuse.
A wider or differently bounded group can invalidate an earlier proof.

### Next comparison

1. From the isolated tests directory run `phase96_evidence.py` in
   `artifacts/streets/junction_layout` to check the archive, the two
   numerical package digests and the aggregate figures. The detailed
   diagnostics there are `phase96_plan.py`, `phase96_surfaces.py` and
   `phase96_descent.py`. They read trusted local captures.
2. In a separate temporary numerical package under artifacts, load
   `installed/` with the same-named modules from `overlay/` taking
   precedence. Check the effective digest before import. Load this
   package as `tested_python_streets` before the profiler and use
   production dispatch. The current profiler's `--reference` option
   does not run this historical solver.
3. Check identical effective input and timing fields on a small
   component first. Then prioritize component 7 including 1673.
   Use fresh processes, one numerical thread, identical power policy,
   seed zero and the existing memory guards. Compare the same 35
   components in each schedule, including all rejections and fallback.
   A failed reference still supplies no citywide ratio. Record failures
   individually. Label any necessary coverage repair as a separate
   comparator. Keep the saved original immutable.
4. Compare task and part inventories, generated ground coverage and
   geometry before interpreting timing ratios. Continue Phase 95
   visual, Update and Blender checks separately.

## Phase 95. Full numerical replay of dev150

All 45 component pairs passed. Both schedules generated identical
part hashes, ownership, materials, UVs, task order, policy records and
refinement decisions. Repeated unchanged Update rebuilt zero tasks.
These are cold Python builds from prepared inputs. They exclude OSM
parsing, Blender publication and GUI waiting. Each component ran in
its own process. Times are sums in seconds. Combined includes all
surface work, compound planning and separate junction grass, charging
failed attempts and fallback inside the corresponding tasks.

| City and schedule | Surfaces | Planning | Grass | Combined | dev149 combined | Peak worker MiB |
|---|---:|---:|---:|---:|---:|---:|
| Beijing blocking | 177.381 | 54.202 | 0.004 | 231.587 | 223.805 | 1,325.2 |
| Beijing cooperative | 188.436 | 54.642 | 0.004 | 243.082 | 212.243 | 1,324.0 |
| Bergamo blocking | 773.084 | 318.805 | 0.008 | 1,091.897 | 1,054.774 | 1,421.1 |
| Bergamo cooperative | 784.216 | 326.260 | 0.009 | 1,110.485 | 1,150.471 | 1,424.5 |

Beijing covered 1,091 Sections, 512 surface tasks and 1,484 parts.
The five expected changes brought total quads from 2,825,510 to
2,827,420. Bergamo covered 2,185 Sections, 1,116 surface tasks and
2,963 parts. Its three changes brought total quads from 4,550,107 to
4,551,529. All eight changed pavements reproduced Phase 94 XYZ, face
and UV hashes. All other part records matched dev149. In blocking
mode the five Beijing tasks took 10.477 s against 9.028 s previously.
The three Bergamo tasks took 7.518 s against 14.673 s. Unchanged
work varied substantially across runs. Single observations cannot
isolate the overhead of refinement or the effect of scheduling.

Against the early bounded Beijing blocking run described in Phase 92,
the numerical speedups are 14.48× for surfaces and 12.59× combined.
This historical comparison is indicative. The prior native Blender
measurements belong to dev149. Against the already optimized Phase 74a
Bergamo blocking run the factors are 1.58× and 1.47×. The incomplete
original Bergamo import still supplies no valid ratio. Avoid mixing
the two baselines or extrapolating these numbers to a whole import.

For Bergamo, 33 pavements with at least 5,000 quads took 466.83 s
of blocking surface time and 472.67 s cooperative. The largest
blocking calls were 261, 318, 274 and 468. Components 7 and 18 also
spent 203.60 and 88.60 s in blocking compound planning. Profile
these separately before changing geometry. The missing coverage-matched
historical baseline, material and grazing-light review, residual errors
and native Blender qualification remain open.

The local drivers in `artifacts/streets/junction_layout` were
`phase95_cities.py` with `phase95_progress.py`, followed by
`phase95_audit.py --final`. Use the Phase 94 source digest, isolated
tests directory, Phase 21 inputs, one numerical thread, hash seed zero
and the Phase 90 memory checks. Keep the 1 GiB system reserve.
Use fresh names for reruns. The audit compares the Phase 95a reports
against Phase 90a and writes `phase95_bj_audit.json` and
`phase95_bg_audit.json`. Separately compare the changed part hashes
with `phase94_sites2.json` and verify the backend digest after the run.

## Phase 94. Local profile recovery in dev150

The [two-pass refinement](../way/street_network/python_backend/profile_refinement.py)
is integrated into the isolated Python solver. The previous Beijing
timings below still refer to dev149. **No fresh full-city speedup has
been measured for dev150.** This change addresses profile accuracy at
a bounded local cost.

### What changes in production

* Only the early longitudinal and compact reflex attempts with source
  heights can opt in. A single disk before UV mapping, positive relief
  and at most 30,000 initial cells are required. Skip holes, one-sided
  layouts, and charts already using the earlier selective thirds path.
* Use the Phase 93 decision rules in physical metres. A peak interior
  midpoint miss above 5 mm activates two passes. The second pass
  examines only edges with a newly inserted endpoint. No rim splits
  or triangle construction occur. Each pass considers up to 4,096
  edge probes, 4,096 affected cells per sweep and 16,384 pattern
  attempts including subsets over at most 12 sweeps. The first pass
  also allows 4,096 diagonal probes. Pattern tests yield every 32
  attempts. Both passes together may add up to 40% of the starting
  chart's cells before grading, subject to the existing global limit.
  This cap applies to selective thirds, not any later grading repair.
* Resample the field and rebuild the planar chart and height query.
  Repeat the physical and stored-buffer checks on refined disks,
  including slope, drainage, entrance grade and shape.
  [CompoundProduct](../way/street_network/python_backend/ownership.py)
  retries the same policy with a fresh builder on a recoverable trial
  rejection, including a failure after grading. Restore the original
  shared width proof on rejection or cancellation. A declined probe
  does not duplicate ordinary grading. Source failures before the
  trial, cancellation and memory errors retain their prior handling.
* Surface task version 21 and backend dev150 invalidate earlier Update
  signatures. The [profiling driver](../tests/profile_street_quad_layout.py)
  records accepted additions and recoveries in `profile_refinements`.
  Both attempts remain inside the original surface timer.

### Targeted regression evidence

| Check | Result |
|---|---|
| Beijing 912, 215, 1014, 1145, 486 | Full precision coordinates, quads and rim indices matched the Phase 93 prototype exactly. |
| Beijing 794 and 68 | No refinement. Coordinates, faces and planar UV hashes matched dev149. |
| Bergamo 2581, 2857, 510 | 2,501, 5,840 and 3,146 quads. Counts and peak slopes matched the prototype to 1e-12. Its full meshes were unavailable for an exact comparison. |
| Blocking and cooperative numerical builds | All ten matched on XYZ, connectivity, rim order and corner UV hashes. UVs equalled XY at every corner. |
| Four synthetic networks and short-pair edit | Nine records matched dev149 on the compared geometry, ownership, UVs, selection and Update checks. None of the four networks activated the new refinement. |

A crop of Beijing 1014 using Sections 71, 507 and 508 reproduced the
city replay's original XYZ hash. Both schedules rebuilt the edited
meshes identically to fresh preparation. Repeated Update rebuilt zero
tasks. Moving the middle point of 507 by +5 cm in X changed the selected
layout from longitudinal to compact fan and the count from 2,343 to
2,622. The fan was chosen without calling profile refinement. Disabling
the trial gave identical moved geometry. The policy change can still
redistribute quads and needs visual review. Increasing 508's width by
5 cm from the original gave 2,393 quads. Restoring the original input
restored every part hash. At 10× display height, faces and UVs matched
1×. Injecting a late product rejection restored the same longitudinal
policy with the dev149 mesh and UV hashes (1,755 quads).

The [new tests](../tests/test_python_street_profile_refinement.py) cover
activation, probe scope, mark selection, budgets, retry and cancellation.
109 targeted tests passed across 16 modules, including dispatch,
projection, early layouts and grading. The compact layout retry fixture
now supplies the empty loop list needed by the prefix selector.

### Reproduction and next measurements

Under `artifacts/streets/junction_layout` the local drivers were
`phase94_sites.py sites2`, `phase94_edit.py edit2`, `phase94_move.py`
and `phase94_controls.py` (tag v150b). Use the isolated checkout's
tests directory, the Phase 90 numerical environment and trusted local
captures only. Keep the guards and use new output names. The edit
driver compares to the first run's records. The backend digest is
`5de8e5b98b2653c954dfe924618e26e08a60e70a5d095ecbcf32109b3b139837`.
The site driver times prepared surface calls. Those checks cannot
establish a fresh whole-city speed ratio.

Next repeat the guarded Phase 90 inventory with the new digest,
version and fresh report names. Compare all 10 Beijing and 35 Bergamo
components under both schedules. Charge every retry, check selected
layouts, meshes, UVs, Update and memory. Keep the native Blender
comparison separate. The Phase 93 residuals at 1014 and 510, textured
views, remaining changed surfaces and the missing original Bergamo
baseline still need attention.

## Phase 93. Recovering the profile between sparse rows

**Design decision.** Test two local, conforming refinement passes before
grading the early longitudinal and compact reflex layouts. Keep the
fast partition, the entire physical rim and the original height solver.
At Beijing 912 the display surface crossed a steep rise in a single
row. The trial restored that rise with 4,112 quads, compared to 3,776
in dev149 and 9,279 in the older scene. This is a numerical prototype
with Blender measurements. The installed backend and dev149 remain
unchanged. No city speedup is claimed for the trial.

![Measured height from the curb at junction 912](STREETS_JUNCTION_PROFILE_912.svg)

The line starts at the closest point of the dev149 curb and passes
through the Phase 92 witness at XY (2086.733398, 301.840668) m. It
extends 2.4 m, sampled every 5 mm plus the exact witness. At 0.841 m
the earlier pavement and the physical boundary prediction are both
67.77 mm high. Blender's dev149 surface is 36.13 mm high. The trial
is 67.73 mm high. This is one point, not the maximum error.

### Why the sign of a change matters

The reference here is the [boundary field](../way/street_network/python_backend/surface_fields.py)
constructed from the incoming profile heights and derivatives, curb rules
and crown limits. It predicts unconstrained heights. Retained road
bodies, prescribed contact heights, slope limits, joins and drainage
can require a different result. Do not prescribe this field blindly or
use distance to it alone as a release criterion.

I reopened both saved scenes and read the actual Blender display
diagonals on all 27 changed pavements. A separate local comparison used
the common source plan, the analytical curb sampler and the boundary
field. At 68, the earlier surface was 25.91 mm at a point with a
64.08 mm prediction. The dev149 surface was 63.65 mm. An old quad ran
from the curb to near the crown. At 1145 the same diagnosis explains
the large positive change. Reverting those two surfaces would bring
back the earlier error. At 912 and 215 the long chord instead appears
in dev149. At 1014 the new layout also requires a large correction to
a vertex to stay below the physical slope limit.

A second check used the exact pre-grading charts of the five study
cases. Replaying dev149 reproduced the full precision XYZ and faces in
the Phase 90 numerical reports and the Blender XYZ after float32
conversion. All five trial meshes kept the dev149 rim coordinates
and vertex order. The extra rim point at 486 sits on the original
circular corner. The old chord misses it by 4.76 mm. Against 4,609
samples of that source curve the maximum distance to either stored rim
was 4.807 mm, within the 5 mm curve tolerance. This sampled check does
not replace analytical certification.

### Construction tested

1. Start after boundary and interior heights are sampled and before
   slope projection. Use the existing [selective thirds machinery](../way/street_network/python_backend/shared_block_refinement.py).
   Keep one undirected edge list for both incident faces. Never split
   a rim edge. For each pass, test at most 4,096 eligible edges in
   descending order of length times (1 + 8 times absolute height jump
   divided by profile rise), with a stable tie break. Skip a flat field.
2. The edge error is the absolute difference between the field at the
   midpoint and the mean of the two endpoint heights. Mark edges over
   2.5 mm. A face can also miss the profile across its interior. For
   an unmarked face with at least one tested edge error of 1.5 mm or
   more, evaluate the field at the XY crossing of its two diagonals.
   Interpolate height on each diagonal separately at this crossing.
   If either differs from the field by over 4 mm, mark the eligible
   opposite pair with the larger sum of squared edge errors. The test
   only predicts display error. It creates no triangles.
3. For each affected face obtain a [direct quad pattern](../way/street_network/python_backend/patterns.py)
   with one or three intervals on each side. Check it in double
   precision and after conversion to Blender coordinates. If it fails,
   inspect subsets of the selected sides in descending order of
   retained squared edge error. Keep the first admissible subset.
   Clear rejected marks on both sides. Recheck neighbouring faces
   until stable within the existing 12-round limit. At 1014 a
   three-side pattern failed. Clearing all three also discarded a
   28.3 mm error. The two opposite marked sides were admissible.
4. Insert paired third points once per edge, evaluate the field at
   new points and preserve every original rim identifier. Make one
   further pass with a 1.5 mm threshold only on interior edges with
   a new endpoint. No diagonal promotion on this pass. Repeat the
   normal physical grading, including original body constraints, slope
   projection, join, publication and drainage checks. Do not reuse a
   height query object belonging to the unrefined mesh.

The thresholds are experimental at the tested 0.7 m spacing, 80 mm
rise and resolution 1. They express physical metres independent of
display exaggeration. No source ID, coordinate, input filename, runtime
or historical mesh is needed to choose a pattern.

### Measurement on the stored Blender meshes

The test reads the actual display triangles and interpolates Blender's
smooth corner normals. It also checks that publishing the controls
reproduces the saved 1× diagonals and normals. The 10× display uses the
same physical surfaces with scaled heights. Dev149 and the trial start
from full precision, the historical control from the saved coordinates.
This checks display geometry, not an independent import at 10×.

Each local window is 2.8 m square with a 5 cm grid centred on the
Phase 92 witness. A separate 14 cm grid covers the common pavement
footprint of each pair. The table gives absolute height errors against
the same physical field at 1×. The local column is the 95th percentile
and the whole column is the largest sampled error. All heights are mm.

| Beijing | Local dev149 → trial | Whole dev149 → trial | Quads dev149 → trial |
|---|---:|---:|---:|
| 912 | 26.88 → 0.79 | 31.53 → 3.11 | 3,776 → 4,112 |
| 215 | 18.76 → 1.44 | 23.21 → 4.23 | 2,575 → 2,859 |
| 1014 | 23.40 → 1.28 | 30.10 → 5.16 | 1,755 → 2,343 |
| 1145 | 9.66 → 1.72 | 23.90 → 4.16 | 3,697 → 4,289 |
| 486 | 5.44 → 2.15 | 6.72 → 3.99 | 1,280 → 1,390 |

On the 119,644 whole-footprint samples, counts over 5 mm fell from
1,874 to two. The historical control had 1,046. On the separate
12,709 local samples, counts fell from 4,406 to zero. A third check
tested every stored vertex, edge midpoint and display diagonal crossing.
It found 428 of 54,721 above 5 mm before and four of 62,361 after.
All four remaining samples are at 1014. The largest is 5.75 mm below
the prediction. The 5 mm screen identifies areas for inspection.
It is neither a global bound nor a change to the quality requirements.

At 912 the local 95th percentile normal difference from the predicted
surface fell from 3.39° to 0.24° at 1× and from 21.01° to 1.65° at 10×.
This uses central differences 5 mm either side of the sample and only
locations where the predicted gradient lies within the physical limit.
The trial's worst edge ratio was 7.946 and minimum corner sine 0.0513.
No isolated minimum or drainage fill was measured. Maximum entrance
grade was 1.271%. All five stayed within their own sourced limits. Planar
UVs matched XY at every face corner. These checks cover untextured
geometry. Actual material rendering and edited Update remain open.

### Cost and portability

The five trials used 14,993 quads in total, 14.6% above dev149 and
33.7% below the earlier 22,618. An unrestricted second pass at 1.5 mm
following a 3 mm first pass used 16,189 and left one whole-grid sample
over 5 mm. The selected local rule without the diagonal test used
14,913 and left six. The diagonal test improved 486 with 60 more quads
there. The five timed grading replays took 3.44 s in dev149 and 4.65 s
in the selected trial. These single observations include the extra
grading checks. They exclude the planar partition, publication and
whole-import work. They cannot be subtracted from the Phase 92 budget
as certified city costs.

All three other early longitudinal calls in the two city inventories
are in Bergamo. Their baseline replays matched Phase 90 position and
face hashes. Here the sample is the original set of quad centres, using
bilinear queries. Treat the results separately from Blender measurements.

| Bergamo | Maximum error in mm | Centres over 5 mm | Quads | Grading seconds |
|---|---:|---:|---:|---:|
| 2581 | 18.48 → 2.67 | 53 → 0 | 1,819 → 2,501 | 0.37 → 0.79 |
| 2857 | 19.19 → 2.75 | 42 → 0 | 5,584 → 5,840 | 7.20 → 1.43 |
| 510 | 13.88 → 6.48 | 52 → 1 | 2,662 → 3,146 | 0.75 → 1.11 |

At 2857 the initial 5,366-quad chart had required later refinement
in the control. Treat its especially large timing change as provisional.
At Beijing 794 the unconditionally refined reflex control increased
from 4,285 to 4,329 quads for an unchanged peak of 4.35 mm. Its worst
midpoint error was 3.31 mm. Retain the existing 5 mm activation test
on maximum initial interior midpoint error when integrating. This
proposed gate would keep 794 unchanged. The other eight trials
exceeded it. Do not select by case number.

### Integration handoff

* Restrict the first version to the two measured early policies
  `recover_longitudinal_steps` and `compact_reflex_steps` on a single
  disk with a supported positive rise. Leave other construction paths
  and existing callers of selective thirds unchanged. Keep boundary
  proofs and the generated ownership plan. Separate pure edge marking
  from pattern admission so the decision is shared by blocking and
  cooperative evaluation.
* Bound added faces and mark work. The largest measured growth was
  37.5% at 2581. A proposed initial ceiling is 40% of the pre-grading
  face count, subject to all existing cell and memory limits. Count
  every attempted subset, keep deterministic tie order and yield
  during selection, rebuild and checks. The research loop is synchronous.
  Recheck the actual stored surface at the selected exaggeration.
* Keep the unrefined attempt available. On a recoverable trial failure,
  including late product rejection, retry that same original policy
  from clean operands before the ordinary fallback. Count both attempts.
  Preserve strict source errors and cancellation. Version affected
  task signatures so old manifests rebuild. Check unchanged Update,
  small moves through activation thresholds, and edits to road widths.
* Check the remaining errors at 1014 and 510 and inspect the other
  changed families. Separate risks include 68, 317 and 784, where the
  numerical replay matched the Phase 90 output but did not reproduce
  the saved Blender buffers exactly. Keep the two runtime environments
  distinct. Compare 1× and 10× views with grazing light and textured
  asphalt and follow the [full visual contract](STREETS_PERFORMANCE_PLAN.md#5-correctness-and-generalization-contract).
  Rerun both city clocks with fallback, Update and scheduling parity.
  The historical Bergamo gap described in Phase 92 remains open.

### Repeating the study

The diagnostic drivers and outputs live in
`artifacts/streets/junction_layout`. Use the isolated checkout's tests
directory, the Phase 90 environment, one numerical thread and the
memory guards. Only load trusted local replay captures. Allocate fresh
output names and change dependent paths before rerunning the drivers.

* `phase93_scene.py` read the Phase 92 scenes through
  `phase93_launch.py scene native`. `phase93_base.py` and
  `phase93_maps.py` compared actual stored heights to a common profile
  prediction. The general screen is in `phase93_patches2`.
* `phase93_capture.py` produced `phase93_operands2`. The standalone
  serialized charts were insufficient for grading because the source
  checks require object identity. `phase93_prep.py` recreated the charts
  and serialized them with their full context, retaining those checks.
  `phase93_trial.py` and `phase93_marks.py` isolate the dropped marks.
* `phase93_choice.study` ran the five sites. Use tuple `(2.5,-1.5,14)`
  for the selected diagnostic in `phase93_cross`. The negative value
  restricts the second pass to new endpoints and 14 encodes the 4 mm
  diagonal check. `phase93_family.py carry4 4` tested the four
  additional cases. These encodings are confined to the experiments.
* `phase93_launch.py display check` and
  `phase93_launch.py display chords diagonals` used the isolated Blender
  process. `phase93_eval.py` generated the matching points and reports
  for both sets, with `diagonals` before the site numbers on the second
  invocation. Use `phase93_edges.py` for the additional per-face probes,
  `phase93_rim.py` for analytical curve distances and
  `phase93_figure.py` for the measured cross-section.

## Phase 92. Historical timing and stored surface comparison

**Beijing exceeded 10× on both intersection clocks in one comparison.
Visual preservation remains open.** Three junctions have local height
changes over 30 mm even allowing either Blender display diagonal.
Bergamo still lacks a complete original reference. The active target
covers fresh intersection generation in both cities. It does not
require or establish a tenfold speedup for the entire OSM import.

### Beijing in Blender

The saved dev138 scene came from the integrated test configuration with
its historical overlay. The other scene is a new, offline dev149 import
from the isolated development checkout without that overlay. Both used
blocking import, Blender 5.2.5 LTS build `5f2fd03c4701`, two Blender
threads, one numerical thread, no performance request in the guard, a
3.25 GiB process limit and a 1 GiB system reserve. Ground streets were
imported at resolution 1, 0.7 m spacing and physical height, with no
terrain. The historical time is the original saved measurement. This
is a single pair separated in time. Reopening the file verifies its
contents and stored timings without rerunning the historical solver.

| Measured work | Earlier seconds | dev149 seconds | Speedup | Seconds available before 10× limit |
|---|---:|---:|---:|---:|
| All 512 surface tasks | 3,073.745 | 202.799 | 15.16× | 104.576 |
| Compound planning | 427.733 | 56.768 | 7.53× | — |
| Separate junction grass | 0.00755 | 0.00596 | 1.27× | — |
| **Combined intersections** | **3,501.486** | **259.573** | **13.49×** | **90.576** |
| Entire Import action | 4,879.928 | 805.489 | 6.06× | — |

The first three rows add to the combined clock, including rejected work
and fallback within each task. Bundle planning alone took 163.56 s
and separator tasks took 91.28 s in the new import. Whole import also
includes other construction, validation and publication. The independent
audit, saving and comparison ran after the Import timer stopped.

The original scene fingerprint and task totals matched the original
records on reload. Both scenes match the OSM checksum, inventory,
effective source data for each of the ten components, settings, all
7,839 ordered task keys and 1,484 output keys. The only input identity
ignored was the generated network UUID. Every task was rebuilt. Both
cover the same 1,091 ground Sections. Blosm reports partial coverage
because 11 elevated Sections remain excluded by design.

| Stored data | Earlier | dev149 |
|---|---:|---:|
| All quads | 2,884,963 | 2,825,104 |
| Junction pavement quads | 558,550 | 510,841 |
| Largest physical edge ratio | 7.9900 | 7.9857 |
| Peak resident MiB | 2,119.46 | 2,214.14 |
| Maximum sampled private MiB | 2,407.41 | 2,401.95 |

The independent checks passed on stored quads, the crown envelope,
sourced slope limits where reported, UV data, material slots and
overlaps within each component. The polynomial fits issued three
conditioning warnings. The optional thumbnail write failed. The saved
scene reopened and its meshes were compared successfully.

The standalone dev149 run in Phase 91 had 406 more quads than this
Blender run. Counts differed at pavements 435, 629, 845, 1051, 1190,
2588, grass 691 and Bundle pavement 20. The numerical runtime used
NumPy 2.3.5 and Blender used 2.3.4. The cause is still unknown. Keep
the numerical and Blender comparisons separate. Agreement between
the two numerical schedules does not prove Blender schedule parity.

### Do the surfaces still match?

The [scene comparator](../tests/compare_street_intersection_scenes.py)
matched all stored mesh fields on 1,445 parts including positions,
face order, smoothing, corner normals, relief, material assignments
and UVs. Changes affected 27 junction pavements, three junction grass
meshes and nine separators. Owners and material slot names matched.
[Physical sampling](../tests/street_surface_comparison.py) compared both
sets of vertices and face centres at the same XY in both directions
using the inverse bilinear quad map. These counts describe samples,
not areas. No face centre was missed. The 154 unmatched vertices are
excluded from height statistics and reported separately.

| Changed parts | Samples | Missed vertices | Maximum sampled rim distance | Maximum absolute height difference |
|---|---:|---:|---:|---:|
| Pavement | 480,612 | 87 | 4.7623 mm | 38.177 mm |
| Junction grass | 45,155 | 50 | 0.0501 mm | Below 0.001 mm |
| Separators | 215,860 | 17 | 0.2731 mm | Below 0.001 mm |

The rim test measures vertices and boundary edge midpoints against
the other mesh's boundary segments. The largest displacement is at
486. Review its original analytical curve before deciding whether the
sampling changed the intended shape. Common UVMap coordinates at face
centres differed by less than 1e-12 UV units. The largest sampled
difference between interpolated Blender corner normals was 5.55° at
68. Treating every rim vertex as an outlet, the largest fill depth on
changed dev149 pavements was below 0.001 mm. The old surface at 279
had a 2.347 mm depression by this diagnostic. It would be undesirable
to copy all old heights blindly.

Of 480,525 shared pavement samples, 1,479 differed by over 5 mm.
Here 5 mm selects places to inspect. It is not a new acceptance limit.
At each sample on a convex quad, all nonnegative corner weights that
sum to one and reproduce XY form a line segment. The two endpoints
give the extreme possible interpolated heights, covering either
display diagonal. At a sampled vertex the source height is fixed.
Taking the distance between old and new height intervals still leaves
1,210 samples over 5 mm. The signed differences below are new minus
old. The last column reports the largest gap between intervals found
at a sampled location, with its sign.

| Junction | Old → new task seconds | Largest bilinear change | Change guaranteed at a sample for either diagonal |
|---|---:|---:|---:|
| 68 | 69.13 → 0.70 | +38.18 mm | +36.78 mm |
| 1145 | 135.34 → 5.23 | +34.97 mm | +34.77 mm |
| 912 | 149.00 → 2.30 | −32.12 mm | −31.64 mm |
| 1014 | 84.71 → 1.33 | −27.22 mm | −24.58 mm |
| 215 | 13.01 → 0.82 | −20.98 mm | −20.20 mm |

**Decision.** Keep the faster layout as a test candidate. First locate
where the reference profile or transition changes at 68, 1145 and
912. Compare the authoritative road contacts, constraints and
cross-sections before changing height construction. Test local height
correction with fixed seams and crowns in both slope directions. At
the measured costs, replacing those three fast tasks with their old
times alone would add 345.25 s and reduce the two speedups to about
5.61× and 5.79×. This is a sensitivity calculation, not a measured
fallback. The combined clock allows 90.58 s of additional work across
the entire city, including unsuccessful trials. Preserving that margin
requires a cheaper correction or a different direct layout.

Check the remaining changed parts, near-boundary misses and the four
Bergamo surfaces below. Compare views at physical and 10× heights,
including textured asphalt, slope, drainage and small edits. Follow
[the visual contract](STREETS_PERFORMANCE_PLAN.md#5-correctness-and-generalization-contract).
These diagnostics do not establish visual parity or authorize release.

### Which Bergamo comparisons are valid?

The earlier Blender jobs did not finish all 35 components. Failures
included 821, 995, 1579, 1625 and 1673 on different revisions. A run
also stopped at the system memory reserve. An incomplete import has no
valid city speed ratio. Keep its failure on record. The current
`--reference` flag only switches off early layout selection. It cannot
recreate the original backend.

The table uses fresh **numerical** builds from prepared inputs. Both
columns charge failed attempts and fallback. Combined also charges
compound planning and separate junction grass. Each pair uses the same
source data after accounting for the generated network UUID. The early
bounded runs already enabled some new constructions and lack the later
environment records. Treat these ratios as indicative. The schedules
were timed independently, so differences between them do not measure
the cost of enabling progressive import.

| Scope and earlier run | Schedule | Surface seconds → dev149 | Ratio | Combined seconds → dev149 | Ratio |
|---|---|---:|---:|---:|---:|
| Beijing, all 10 components, early bounded | Blocking | 2,568.94 → 171.98 | 14.94× | 2,916.63 → 223.81 | 13.03× |
| Bergamo 214, 133 Sections, early bounded | Blocking | 227.54 → 28.58 | 7.96× | 305.50 → 36.21 | 8.44× |
| Bergamo 214, same inputs | Cooperative | 307.90 → 28.10 | 10.96× | 401.28 → 35.77 | 11.22× |
| Bergamo 7, 688 Sections, Phase 62a | Blocking | 1,528.27 → 348.91 | 4.38× | 1,910.56 → 551.93 | 3.46× |
| Bergamo 18, 1,255 Sections, Phase 74a | Blocking | 771.19 → 359.48 | 2.15× | 860.83 → 442.47 | 1.95× |
| Bergamo, all 35 components, Phase 74a | Blocking | 1,224.67 → 745.03 | 1.64× | 1,608.60 → 1,054.77 | 1.53× |
| Bergamo, all 35 components, Phase 74a | Cooperative | 1,479.99 → 831.34 | 1.78× | 1,875.92 → 1,150.47 | 1.63× |

Do not add rows across releases. Phase 74a (dev143) was the earliest
complete paired city run found in this series. It already incorporated
substantial optimizations. Use it for regression checks. It does not
replace the original baseline. The 35 paired inputs have 2,185 supported
Sections, 90 deferred, 1,116 surface tasks and 2,963 parts. The task
order, part keys, owners and materials match dev143. Four part records
changed, all junction pavements (27, 43, 54 and 261). The remaining
2,959 match, including positions, quads and UVs. These comparisons
do not qualify the four changed surfaces.

At the current Bergamo blocking times, a successful original run would
need at least 7,450.26 surface seconds and 10,547.74 combined seconds
to demonstrate 10× today. There is no evidence for assigning those
times to the incomplete import. To close the evidence gap, preserve
the original failures and build a separately identified comparison
version with the minimum repairs needed to complete the same workload.
Report its changes and timings separately. Use alternating fresh
processes on the same host, build, thread limits, power policy and
coverage. Keep the two schedules separate and charge all retries.

### Where further work can change the result

In Bergamo component 7, junction 27 fell from 734.62 to 12.90 s since
Phase 62a. Junction 318 fell from 189.12 to 35.42 s and 23 from 186.17
to 4.85 s. The ten most expensive tasks now account for 36.24% of
Bergamo blocking surface time. Eliminating their cost entirely would
improve this clock by at most 1.57× relative to dev149. Components
7 and 18 account for 94.28% of the combined time. Profile both
components by construction family, separating rejected work, accepted
layout, height fitting and planning. Count only disjoint intervals.
With planning alone at 309.74 s, a strategy limited to fitting surfaces
cannot bring the combined clock below that value.

For a short repeatable diagnostic, component 214 needs another 5.83 s
of surface savings and 5.66 s combined against its early blocking run.
Junction 995 accounts for 13.59 s. Saving 43% there with unchanged
planning and other task costs would meet both budgets for this component.
It contributes under 4% of the city combined time. Do not select an
implementation by that result alone.

### Evidence and reproduction

The archived inputs and reports are under `artifacts/streets`.
The original is
`beijing_bergamo_fixes_20261114/dec03_controller_inputs/beijing_generated_scene/beijing_generated_streets.blend`.
The candidate is `junction_layout/phase92_bj149/beijing_dev149.blend`.
The comparison used the Phase 90 numerical digest. The historical
integrated source signature was
`6add049c9a46c1457de677700889bed561014ff030b0fdd8a88e52d830ea58c1`.
The fresh import signature was
`71ef4b59ea8be6694add7c5840b91e00b60d5935bec73bf80048bc72adbe5bc2`.
A checkout of the underlying commit alone does not recreate either
working tree.

1. From the isolated checkout's tests directory, use
   `python -B -s -m unittest test_street_surface_comparison`. All three
   controls passed, including displaced and missing coverage, unequal
   grids, known height, normal and UV changes, and a local basin.
2. In an isolated factory-startup background Blender, use
   `--disable-autoexec --python-exit-code 1 --python compare_street_intersection_scenes.py -- ORIGINAL.blend CANDIDATE.blend REPORT.json --buffers PAIRS`.
   Use new destinations and retain the memory guard. Only run this on
   trusted fresh imports with physical world-space meshes. The tool
   compares the saved controller inputs. The separate read and import
   checks also read the actual source objects.
3. The local drivers in `junction_layout` were `phase92_launch.py` with
   `read ref2`, `import bj149` and `inspect cmp1`. The latter two use
   the prior outputs by name. Use new labels and adjust those paths
   before repeating. The original qualification harness and city inputs
   are required to repeat the offline import. The two Blender scenes
   suffice for the repository comparison tool.
4. `phase92_totals.py` reconciles the Blender timing records and
   `phase92_ledger.py` checks the archived numerical comparisons.
   `phase92_cmp1/delta.json` contains per-part measurements.
   `phase92_bounds.py` uses its saved pairs to compute
   `phase92_cmp1/diagonal_bounds.json`. Preserve the original reports
   and use a fresh destination for any repeat.

## Phase 91. Fresh dev149 city comparison

**All 45 component pairs matched.** The 90 numerical builds used the
Phase 90 source digest, one numerical thread and the 1 GiB free-memory
guard. The final audit passed for 10 Beijing and 35 Bergamo pairs.
The archived reports are `phase90_bj_audit.json` and
`phase90_bg_audit.json` under `artifacts/streets/junction_layout`.

Seconds include unsuccessful attempts and fallback. Combined covers
surfaces, ownership planning and separate junction grass. Fresh includes
the wider numerical build from prepared inputs. Cooperative exercises
the progressive schedule without Blender publication, UI waits or OSM
parsing. Peak is the largest worker working set in MiB.

| City | Schedule | Surface | Planning | Grass | Combined | dev148 combined | Time change | Fresh | Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Beijing | Blocking | 171.983 | 51.819 | 0.004 | 223.805 | 214.079 | +4.54% | 542.764 | 1320.5 |
| Beijing | Cooperative | 163.918 | 48.321 | 0.004 | 212.243 | 246.314 | −13.83% | 524.855 | 1324.3 |
| Bergamo | Blocking | 745.026 | 309.740 | 0.007 | 1054.774 | 1164.057 | −9.39% | 1361.062 | 1420.0 |
| Bergamo | Cooperative | 831.339 | 319.124 | 0.008 | 1150.471 | 1384.071 | −16.88% | 1474.490 | 1421.5 |

Input hashes, ordered task lists, attempts, scaled trials and output
records including XYZ, ordered faces and UVs matched dev148 and agreed
between schedules. Unchanged Update rebuilt zero tasks. Beijing had
512 surface tasks, 1,484 output parts and 2,825,510 quads across all
parts. Bergamo had 1,116 tasks, 2,963 parts and 4,550,107 quads.
The synthetic edits are covered in Phase 90. No visual inspection in
Blender was performed during this numerical comparison.

Planning fell by 21.27% blocking and 36.13% cooperative in Bergamo.
Component 7 alone went from 273.24 to 203.01 s blocking and from
380.66 to 204.03 s cooperative. Beijing planning fell by 4.83% and
1.12%. Its blocking surface time rose by 12.36 s, exceeding the
planning saving. Each result is one run compared with an earlier
campaign. Alternating runs are needed to distinguish variation from
a regression. Surface construction remains the largest cost. The
slowest individual surfaces in both schedules were Beijing 185 and
Bergamo 261.

### Qualification still required

Both Beijing results lie below the original absolute surface and
combined budgets. A tenfold speedup requires matched reference and
candidate runs. Resolve input identity, coverage and the historical
Bergamo failure at 995 before interpreting ratios. Preserve the original
failure record if a separate reference with coverage repairs is needed.
Compare both clocks and inspect the stored Blender meshes. See
[Phase 89](#phase-89-repeated-corner-calculations-and-narrow-strips).

## Phase 90. Planning reuse in dev149

**Bergamo component 7 took 25.8% less planning time in one paired replay.**
The full-city 10× goal remains open. This comparison covers ownership
planning on the same captured prerequisites for 688 Sections, including
unsuccessful searches. It excludes surface construction and publication.
The isolated checkout was synchronized with `buildings_gn` at
`bf4a25613369dad34900379796ed5ff26a0462eb`.

| Version | Wall seconds | Main thread CPU seconds | Peak process MiB |
|---|---:|---:|---:|
| dev148 | 289.610 | 284.078 | 486 |
| dev149 | 214.846 | 214.313 | 487 |

Both runs used `phase90_plan.py` with one numerical thread in separate
processes, dev148 first. The dev148 worker imported the affected modules
before editing began. Peak includes loading the saved comparison plan.
Both matched all 75 ordered groups, members, claims, loop counts, source
spans and XY coordinates. Repeat with alternating order for a stable
estimate. No separate effect size for either optimization is implied.

### What changed

* [The contact cache](../way/street_network/python_backend/planning_contacts.py)
  reuses only raw numerical contacts and plain reproducible failures.
  The current approaches receive a new corner and a copy of the centre.
  The caller still checks its own policy, including strict overrides.
  Keys use weak references to immutable prepared paths and exact station,
  profile, dimension and direction values. Extensions outside the supported
  types bypass reuse. The cache is local to one ownership plan with the
  [same lifetime as path frames](../way/street_network/python_backend/paths.py).
  Limits are 2,048 entries, 32 pieces per route and 2 MiB of variable
  payload accounting, excluding container and object overhead.
* [Projected cyclic support](../way/street_network/python_backend/cyclic_root_support.py)
  shares up to 1,024 projections and 2,048 negative audit results within
  one fixed search. No sharing across distinct searches or crest-dependent
  operands. [The envelope solver](../way/street_network/python_backend/compound_root_envelopes.py)
  always checks curvature before looking up a rejection by exact stations
  and final polynomial control points. It records only a completed false
  audit and still counts and yields on every trial.

### Targeted checks

`phase90_recovery.py` alternated the order of the two versions of the
projected search, toggling only its memo. Every site matched on the
ordered sequence of base controls, outward displacements and minimum
radii. Rejections matched type, message and cause text. The success
matched polygon bytes, segments, stations and serialized report.

| Bergamo | Envelope trials each | Patches off → on | Seconds off → on | Outcome |
|---|---:|---:|---:|---|
| 2857 | 653 | 571 → 217 | 8.388 → 3.153 | Rejected |
| 4607 | 486 | 461 → 182 | 12.028 → 3.246 | Rejected |
| 597 | 136 | 102 → 102 | 1.297 → 1.189 | Rejected |
| 1683 | 128 | 122 → 122 | 1.092 → 1.085 | Accepted |

`phase90_controls.py` matched dev148 for all four synthetic networks
under blocking and cooperative scheduling, including part records,
attempts, scaled trials, task order and unchanged Update. The 6.05 m
edit rebuilt 20 tasks. The changed parts were junction 1 and roads 4
and 5. The two schedules matched the fresh edited geometry.

All 73 focused tests passed. The [new tests](../tests/test_python_street_planning_contacts.py)
cover independent corner copies, changed operands, caller acceptance,
strict radii, interleaved generators, cache limits and certification
before rejection reuse. Reproduce in the checkout's tests folder with
`python -B -s -m unittest` and the following modules.

* `test_python_street_planning_contacts`
* `test_python_street_planning_reuse`
* `test_python_street_corner_radii`
* `test_python_street_corner_precision`
* `test_python_street_corner_seed`
* `test_python_street_compound_contacts`
* `test_python_street_cyclic_projection_recovery`
* `test_python_street_cyclic_root_support`
* `test_python_street_ownership`
* `test_python_street_progressive`
* `test_python_street_progressive_dispatch`
* `test_street_junction_search`

### Next measurement

The dev149 numerical source digest is
`95e762bba2b4628a4f5871236e5d225bba8b1149f6950c5b79f027a3d10a4f19`.
The Phase 90 runners are in `artifacts/streets/junction_layout`. From the
isolated checkout's tests directory use the same Python as Phase 88
with `-B -s -u`, `PYTHONHASHSEED=0` and one thread for OpenBLAS, MKL
and OpenMP. Run `phase90_cities.py` serially for both schedules. Use
`phase90_audit.py` for partial checks, then `phase90_audit.py --final`
after all 45 pairs finish. Investigate any stopped worker before retry.
These runners compare dev149 with dev148. Separate matched historical
runs and Blender quality checks are still required for the goal.

## Phase 89. Repeated corner calculations and narrow strips

**Design decision.** Reuse identical corner calculations within a single
ownership plan. Keep the existing surface construction. A faster quad
layout at junction 318 moved the pavement vertically by almost 24 mm.
These experiments were isolated from the add-on. The development branch
and its reference were at `bf4a25613369dad34900379796ed5ff26a0462eb`
with the existing dev148 development changes.

### How close is 10×?

The target compares both costs with the original generator on the same
workload. In the Phase 88 Beijing blocking run the margin below the
historical budget was 147.75 s for surfaces and 136.07 s combined.
The combined time could grow by about 64% before exhausting that budget,
assuming the historical reference time holds. The original run used
Blender. A matched comparison is still required. These figures say
nothing about a tenfold reduction in total OSM Import time.

At the current blocking times, a tenfold Bergamo result would require
a successful reference taking at least 7,706 s for surfaces and
11,641 s combined. The [earlier reference failure at 995](STREETS_DIRECT_LAYOUT_DESIGN.md)
gives no such timing. First run reference and candidate on the same
prepared inputs, versions of Blender and NumPy, machine and settings.
Compare coverage, geometry settings and ordered inputs directly before
treating runs with different network IDs as equivalent. Alternate fresh
processes and include all rejected work in the two measured totals.
If the original selector fails, report common successful cases separately
and keep the full-city ratio open. Label any reference with coverage
fixes as a separate version. Do not extrapolate a successful subset.

### Planning in Bergamo component 7

Rebuild the ownership plan from the recorded prerequisites for 688
Sections. Use a single numerical thread and the 1 GiB free-memory guard.
Compare with the saved plan after the timer stops. The four runs all
matched 75 ordered groups, their members and claims, loop counts, source
spans and XY coordinates. The comparison does not cover every report
field, final surfaces, UVs, publication or Update.

| Instrumented replay | Elapsed seconds | What was reused |
|---|---:|---|
| Original trace | 307.351 | Existing planner only |
| Envelope trial | 269.571 | Root projections and completed rejections |
| Policy trial | 197.469 | Envelope trial plus eligible complete corner decisions |
| Numerical trial | 181.703 | Envelope trial plus raw two-approach contacts |

Each row is a single observation. Instrumentation differed, especially
in the original trace. The elapsed differences do not isolate the effect
of either optimization. The last two trials are alternatives. The
numerical trial reused 1,893 successful contacts and 2,032 failures,
computed 1,382 misses and bypassed 167 calls. The policy trial could
not safely reuse ten complex results, which took 22.67 s to produce.
Keeping the policy outside the cache also allows each caller to apply
its own reach, coverage and acceptance checks.

The original trace spent 31.42 s and 26.16 s in failed cyclic support
searches at 2857 and 4607 respectively, across multiple calls. Replaying
one captured search per site in alternating order gave the following
results. A logical trial still counts when a repeated patch is skipped.

| Site | Trials | Patches before → after | Seconds before → after | Decision |
|---|---:|---:|---:|---|
| 2857 | 653 | 571 → 217 | 14.297 → 7.378 | Same rejection |
| 4607 | 486 | 461 → 182 | 11.880 → 3.124 | Same rejection |
| 1683 | 128 | 122 → 122 | 1.236 → 1.139 | Same accepted patch |
| 597 | 136 | 102 → 102 | 1.187 → 1.180 | Same rejection |

The success matched polygon bytes, segments, stations and serialized
report. Rejections matched exception type, message and cause text.
Across the full numerical planning trial there were 4,022 logical
envelope trials, 2,249 repeat skips, 455 reused root projections and
1,409 constructed patches. Some trials fail before patch construction.

### Implementation constraints for the next step

1. Reuse the numerical result of
   [the contact search](../way/street_network/python_backend/intersections.py)
   inside a single immutable planning pass. Use the lifetime of
   [planning_frame_steps](../way/street_network/python_backend/paths.py).
   Reset the context before every cooperative yield and on error or close.
   Never reuse entries across Update, cancellation or interleaved plans.
   Bound retained bytes as well as entry count. The prototype allowed
   2,048 contact entries.
2. Preserve the order of the approaches. Include original path and source
   identity, authored endpoint coordinates, route pieces and orientation,
   exact stations, interpolation, end, width, offset, length, profile,
   origin and direction, radius, continuation angle, side and median cap.
   Use exact numeric keys, including signed zeros. Bypass extensions,
   unusual types and any mutable or unverified operands. Rebuild a fresh
   corner bound to the current approaches, copying its centre. Only
   replay ordinary contact failures with reproducible diagnostics. Keep
   radius selection, retry, support and caller acceptance outside the
   cache. Keep explicit overrides strict.
3. Restrict negative reuse to the projected, crest-free style search in
   [cyclic root support](../way/street_network/python_backend/cyclic_root_support.py).
   Given identical stations, base controls and outward displacement,
   [the envelope](../way/street_network/python_backend/compound_root_envelopes.py)
   has the same geometry. The displacement uses the factor
   `64 u³ (1 − u)³`. Its root projection is independent of the trial
   radius. A different radius can change curvature eligibility and
   reach. Always apply both gates and retain trial order and counts.
   Skip only a previously completed negative geometry audit. The
   prototype looked up the rejection before envelope construction.
   In production look it up **after** the curvature check. Never transfer
   a curvature failure, an exception or an accepted result to another
   trial.
4. Start within one search. Sharing across searches additionally
   requires identical owner, ordered original approaches, donor,
   support contacts and stations, root points, spacing, tolerance and
   actual ordered region data. Distinguish support from external regions
   and include boundaries, shape, dtype and coordinates. Bypass uncertain
   matches. Recheck retries, diagnostics, fresh outputs, progressive
   yields, cancellation and edits with both caches disabled individually
   and together.

### Why keep the current surface?

At 318, 2,281 of 2,786 initial shape failures lay in narrow strips of
at least 16 rows. The trial replaced three adjacent columns of length
`L` with `L − 2` broad quads and two four-quad ends. The perimeter
stayed fixed. Each accepted strip used `L + 6` direct quads in place of
`3L`. The prototype used a total width below 0.68 m, edge ratio below
7.65 and minimum corner sine above 0.08 for new faces.

| Bergamo 318 surface replay | Existing | Strip trial |
|---|---:|---:|
| Pavement quads | 22,311 | 19,193 |
| Elapsed seconds | 36.36 | 31.83 |
| 90th percentile edge ratio | 7.305 | 5.191 |
| Peak slope | 15.024% | 15.020% |

The oriented XYZ rim matched and all 4,597 grass quads matched including
UVs. Sampling both surfaces at both sets of vertices and face centres
gave 86,174 valid comparisons. Absolute height differences were 0.532 mm
at p95, 1.815 mm at p99 and **23.865 mm at worst**. Of the original
vertices, 82 changed by over 5 mm and 41 by over 10 mm. Preserving the
rim and maximum slope alone does not preserve the interior.

A second diagnostic considered only already graded strips at 318, 147,
261, 468, 274, 958 and 27. Fit a plane through one vertex by least
squares, require every old vertex to be within a vertical tolerance of
it, and place the new interior vertices on it within the old height
range. With an unchanged footprint and nonnegative interpolation weights
reproducing XY, both surfaces stay within that tolerance of the plane.
Their vertical difference is then at most twice the tolerance in exact
arithmetic. This observation does not bound changes after another solve.

| Plane tolerance | Remaining quads out of 94,648 | Reduction |
|---|---:|---:|
| 0.25 mm | 94,402 | 0.26% |
| 0.50 mm | 94,182 | 0.49% |
| 1.00 mm | 93,784 | 0.91% |

This particular late simplification saves little geometry and pays for
the original fit in full. Neither strip variant should be enabled.

The diagnostic files are under `artifacts/streets/junction_layout`.
The original trace is `phase89_trace.py`. The three planning variants
are `phase89_plan.py`, `phase89_contacts.py` and `phase89_numeric.py`,
with observations in `phase89_plan_7_trial*.json`. The strip studies
use `phase89_ribbon.py`, `phase89_surface.py`, `phase89_diff.py` and
`phase89_affine.py`. They rely on trusted local diagnostic captures.

## Phase 88. Fresh city comparison for dev148

**All 45 component pairs matched. The 10× goal remains unverified.**
The Phase 87 commands completed serially with one numerical thread, fresh
processes and the 1 GiB free-memory safeguard. See `phase87_bj_audit.json`
and `phase87_bg_audit.json` in the street layout artifacts directory.

Seconds include rejected attempts and fallback. Combined sums surface,
compound planning and separate junction grass. Fresh covers the wider
numerical build from prepared inputs. Cooperative runs exercise the
progressive schedule without Blender publication, UI waits or OSM parsing.
Peak is the largest worker working set in MiB.

| City | Schedule | Surface | Planning | Grass | Combined | dev147 combined | Change in time | Fresh | Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Beijing | Blocking | 159.625 | 54.450 | 0.003 | 214.079 | 224.357 | −4.58% | 527.436 | 1319.2 |
| Beijing | Cooperative | 197.443 | 48.867 | 0.004 | 246.314 | 247.651 | −0.54% | 563.986 | 1321.6 |
| Bergamo | Blocking | 770.604 | 393.445 | 0.008 | 1164.057 | 1174.081 | −0.85% | 1502.779 | 1423.8 |
| Bergamo | Cooperative | 884.455 | 499.608 | 0.008 | 1384.071 | 1197.260 | +15.60% | 1718.900 | 1443.3 |

Bergamo component 7 alone rose from 662.95 to 786.30 s cooperative,
including planning from 283.83 to 380.66 s. Component 18 rose from
468.05 to 532.26 s. Treat this as a possible regression. Repeat both
versions in alternating order under controlled load before attributing
it to the changes. Each entry above is one observation.

### Output checks

Beijing had 10 components, 512 surface tasks, 1,484 parts and 2,825,510
quads across all parts. Bergamo had 35, 1,116, 2,963 and 4,550,107
respectively. Both schedules matched dev147 on input fingerprints,
task order, trials, attempts and part records including XYZ, ordered
faces and UVs. Unchanged Update rebuilt nothing. The four synthetic
controls passed in both schedules. The 6.05 m edit rebuilt 20 tasks,
changing junction 1 and roads 4 and 5. Both schedules matched fresh
output and the repeat edit was a no-op. No Blender visual review was
performed in this campaign.

### What the target means

The [original Beijing budgets](STREETS_VIRTUAL_ROLLER.md#two-clocks-for-the-same-change)
are 307.37 s surface and 350.15 s combined. Both numerical schedules
fall below them. The historical dev138 measurement came from Blender.
Repeat with matched reference and candidate environments before claiming
a ratio. Establish a successful matched Bergamo reference separately.
The dev147 comparison measures the latest change alone.

In blocking runs the slowest ten tasks consumed 39.03% of Beijing
surface time and 36.83% of Bergamo surface time. Even eliminating them
would give only 1.64× and 1.58× respectively over dev148. For a further
10× surface improvement with a 20× replacement, summing raw task seconds
in descending order to 18/19 of the total takes at least 229 tasks in
Beijing and 320 in Bergamo. This is a coverage diagnostic, not a new
baseline. Planning alone takes 25% and 34% of combined time.

Prioritize a shared construction strategy across ordinary and complex
layouts. Measure early rejection and reuse during planning separately
from direct quad layout and fitting. Include failed work in both clocks
and retain the Phase 87 checks.

## Phase 87. Pruning and source reuse in dev148

**Ten real surface replays matched the dev147 geometry and UVs.** The
10× goal is still open. Fresh city timings, cooperative parity, synthetic
controls and Blender review are separate checks. The isolated development
branch includes reference commit `bf4a25613369dad34900379796ed5ff26a0462eb`.
The numerical package digest for these checks is
`1b44c56eee3baf6ea256c7cfb6c3d93838b21f692601544d61734b6b35609853`.

### Implementation

* [Visibility decomposition](../way/street_network/python_backend/decomposition.py)
  tests the larger side first. It clips a bounding box against a subset
  of outward-relaxed planes. Only an empty result rejects the side.
  If one side fails, the other can contribute only a partial cut with
  known area and chord score. Avoid evaluating that side when it cannot
  improve the result. All surviving full cuts use both original ordered
  centre calculations, the original clearance threshold and tie order.
  No approximate centroid enters ranking or the mesh.
* [Source offset rules](../way/street_network/python_backend/source_offset_rules.py)
  share up to eight native lead maps with at most 4,096 anchors each per
  [boundary assembly](../way/street_network/python_backend/source_curb_conditions.py).
  The keys include path, approach and profile identity, dimensions and
  the two input arrays by value. Binary search selects an interval and
  restores declared anchor order. Endpoint evaluation batches only
  eligible smooth pieces and retains one-sided knots. No table is
  reused across Update operations.
* [Corner search](../way/street_network/python_backend/corner_search.py)
  shares coordinate differences between intersection and distance tests.
  It selects the nearest samples by partition with stable ties. The
  analytical contact solve and radius policy remain unchanged.

Neither the altered rim sampling nor approximate height contributions
from Phase 86 are enabled. The mesh quality checks and construction
fallbacks remain in place.

### Targeted checks

The replay rebuilt each surface from a captured plan, including retries.
The following times in seconds exclude planning and subsequent hash checks.

| Component | Owners in execution order | Surface seconds, same order |
|---|---|---|
| Beijing 1 | 15, 1772, 1269, 1539, 1051, 354 | 1.677, 0.110, 3.598, 1.853, 4.297, 2.708 |
| Bergamo 7 | 318, 27 | 34.423, 12.221 |
| Bergamo 18 | 236, 1841 | 20.575, 14.481 |

Total time was 95.94 s. The same ten original calls in Phase 86 took
121.28 s. Different instrumentation and run times preclude attributing
the entire difference to this change. The screen rejected 734 of 935
tested sides. After applying planar mapping, every pavement and attached
grass part matched the Phase 85 XYZ, ordered face and named UV hashes.

[Focused tests](../tests/test_street_junction_search.py) cover stable
distance ties, transformed and ambiguous visibility cases, forward and
reversed source maps, Exact and Smooth endpoints and a modified station
array. These four tests passed. Of 89 additional tests, one initially
looked for a width transition in an empty mouth boundary list. The same
fixture gave identical XYZ with the shortcuts disabled. The corrected
[curb lead test](../tests/test_python_street_curb_leads.py) checks the
actual root-anchored source transition and retains the independent
curvature, radius, incoming profile and stored-mesh checks. Both tests
in that module passed on rerun.

### Resume the fresh comparison

Use the [Phase 81 controls](#phase-81-fresh-city-comparison) from the
isolated checkout's tests directory. The diagnostic scripts are under
`artifacts/streets/junction_layout`. Run serially. The package digest,
input inventories and previous reports are pinned for this campaign.

1. Run `phase87_controls.py` for the four synthetic fixtures in both
   schedules and the 6.05 m edit. Compare with dev147.
2. Run `phase87_cities.py` with no arguments for the 45 components
   in both schedules. Each process runs `phase87_progress.py` with tag
   `phase87a`. Check a live worker before retrying an incomplete run.
3. Run `phase87_audit.py` for partial comparisons and pass `--final`
   only after both cities finish. It checks matching inputs, ordered
   tasks, decisions, all parts and unchanged Update against dev147.
   Report both elapsed-time metrics, including failures and fallback.
   Reassess the [larger construction changes](#decision-for-the-next-implementation)
   with the new timing distribution.

## Phase 86. What would tenfold faster generation require?

**The current optimizations cannot deliver 10× on their own.** A new
construction path has to cover both ordinary and compound intersections.
Most of the work must disappear before expensive fitting begins. A faster
individual solver remains useful, but a tenfold speedup in one solver
does not transfer to the whole calculation.

These are design experiments outside the add-on. The numerical package
remains dev147. Use [the last complete city runs](#phase-85-fresh-city-comparison-for-dev147)
as a scale for the work still required. The table shows what a **further**
tenfold reduction from those blocking runs would mean. It does not reset
the comparison baseline or report new fresh city times.

| City | Surface seconds now → budget | Combined seconds now → budget | Required planning speed if surfaces improve 15× |
|---|---:|---:|---:|
| Beijing | 173.17 → 17.32 | 224.36 → 22.44 | 4.70× |
| Bergamo | 797.23 → 79.72 | 1,174.08 → 117.41 | 5.87× |

With surface time S, planning time P and unchanged separate grass G,
the available seconds for planning are (S+P+G)/10 − S/r − G for surface
speedup r. At exactly 10× on surfaces, planning and grass together also
need 10×. At 15× on surfaces the corresponding cooperative planning
requirements are 4.37× and 5.94×. Charge every retry to the path that
caused it. A 20× alternative covering a fraction p of the old surface
time costs p/20 + (1−p) before extra rejection overhead. It needs at
least 94.74% coverage by **old elapsed time** to reach 10×.

### Where the surface budget goes

These counts classify the Phase 85 blocking task times by actual
ownership in the recorded plans. A body has a physical layout with a
full-width source-cycle proof. Other overrides have a physical layout
without that proof. A plain union has no such layout. Absorbed members
do no independent surface work. Quads here count junction pavement only.

| Owner | Beijing component 1, count / s / quads | Bergamo components 7 and 18, count / s / quads |
|---|---:|---:|
| Standalone | 371 / 51.05 / 344,177 | 690 / 156.88 / 680,963 |
| Body | 28 / 78.94 / 98,997 | 69 / 450.85 / 294,291 |
| Other override | 27 / 23.96 / 29,990 | 101 / 126.10 / 154,778 |
| Plain union | 22 / 18.53 / 35,668 | 18 / 19.62 / 26,212 |
| Absorbed | 60 / <0.01 / 0 | 134 / <0.01 / 0 |

The inventory covers 508 of 512 and 1,012 of 1,116 tasks respectively.
Even the calls taking at most a quarter second cost a total of 31.93 s
and 52.60 s in these components. Keep the existing cheap successful
band path. Study common failures that leave it, as well as the long
compound calls. A policy based only on the final quad count would
miss the work discarded before a mesh is accepted.

### Reject broad resampling

A trial on 19 selected owners computed both existing and piecewise
analytical curb samples, substituting the latter when the number of
intervals fell by at least 12%. The trigger was per eligible circular
curve. The experiment included retries inside each surface. The two
sums were 109.81 s originally and 147.62 s with the trial, using the
individual times rounded to milliseconds. The original ran first.
Two owners never used a replacement. Results varied sharply.

| Site | Seconds | Pavement quads | Largest absolute height change at common queries |
|---|---:|---:|---:|
| Beijing 1539 | 2.45 → 37.00 | 3,349 → 1,430 | 11.81 mm |
| Beijing 15 | 2.63 → 44.92 | 2,347 → 9,730 | 15.57 mm |
| Bergamo 1841 | 21.86 → 5.05 | 6,749 → 3,397 | 6.70 mm |
| Bergamo 2414 | 2.94 → 0.15 | 1,195 → 448 | 2.60 mm |

Queries used vertices and bilinear centres of both meshes. Changed
outlines left 259, 483, 461 and 47 queries outside one mesh respectively.
Do not infer comparable quality from the fast examples. Preserve the
established physical sampling and avoid a second unbounded layout search.

### Two changes that preserved the measured meshes

The numerical test ran both variants from the same prepared plan.
It rebuilt the whole surface task, including the existing failed paths,
then applied the planar UV mapping. It checked XYZ, ordered quad and
named UV hashes for pavement and any attached grass against Phase 85.
All ten owners matched in both variants.

| Operation | Original s | Trial s | Speed factor |
|---|---:|---:|---:|
| Visibility during cut selection | 4.285 | 0.702 | 6.10× |
| Source curb chains | 7.306 | 3.342 | 2.19× |
| Entire ten surface tasks | 121.275 | 108.895 | 1.11× |

The two changed operations saved 7.55 s. Unmodified fixed-rim fitting
alone varied from 50.50 to 47.49 s. Do not attribute the entire elapsed
difference to the trial. At 27 the total rose from 13.29 to 13.59 s. At
318 it fell from 41.09 to 37.96 s. The trial ran first on Bergamo 318
and 27 and second on the other eight owners. These are single paired
observations with shared preparation, not fresh measurements.

1. In [visibility cut selection](../way/street_network/python_backend/decomposition.py)
   start from the local bounding box. For each vertex of the surviving
   convex polygon, find the most violated inward unit half-plane among
   **all** original sides. Clip only by the distinct offending planes.
   Every linear constraint attains its minimum on a convex polygon at
   some vertex. Once every vertex passes every plane, the omitted ones
   cannot cut away additional area in exact arithmetic. Retry an empty
   basis with outward slack, recompute the centroid and test its clearance
   against all sides for a positive result. The trial caps this at ten
   passes, 72 vertices and 65,536 distance entries, using the scalar
   reference on small, large or uncertain cases. On the 909 captured
   decisions at 318, all classifications agreed. The maximum difference
   between returned centres was 5.38 × 10⁻¹² m. This does not guarantee
   identical ranking near a tie. For production use the original clipping
   order for both sides of any fully scored cut, any nonzero clearance
   threshold that could change the decision and any ambiguous empty
   certificate. Keep the original centre for actual mesh construction.
   The stricter replay cost remains to be measured.
2. In [source offset rules](../way/street_network/python_backend/source_offset_rules.py)
   prepare the monotone station map and native knots once per eligible
   lead. Binary-search the slice for each new original interval. Keep
   exact endpoints and one-sided station anchors, including exact knot
   ties. Use [the existing batch evaluator](../way/street_network/python_backend/boundary_jet_batch.py)
   on the first and last declared pieces in windows of 64 rules.
   The experiment recorded 43 preparations, 4,645 reuses and 8,502
   endpoint evaluations. Scope the production table to one source
   assembly, bind it to immutable original arrays, orientation, offset,
   length, current path and profile, and retain ordered tie resolution.
   Keep the scalar path for Exact miters and unsupported domains.
   Test duplicate stations, reverse direction, altered widths, fresh
   and repeated Update, failures and disposal on cancellation.

### Approximate distant height contributions without changing the boundary

[BoundaryJetField](../way/street_network/python_backend/surface_fields.py)
blends one prediction per curb or entrance edge using its length divided
by distance to the fourth power. The trial leaves the actual edges,
stations, mouth constraints and connectivity untouched. For the initial
height estimate only, group consecutive edges with compatible tangents
and height gradients. Replace a distant group of three or more edges
by two weighted evaluations. Near contributions still use the original
pieces, including the original projection and polynomial breaks.

For each group take edge-midpoint arclengths centred on their length-weighted
mean. Let m₂ and m₃ be the weighted second and third moments,
normalised by total group length L. Choose the two roots a < 0 < b of

```text
s² − (m₃ / m₂) s − m₂ = 0
weight(a) = L b / (b − a)
weight(b) = −L a / (b − a)
```

This two-point rule integrates the discrete arclength moments through
degree three. Origins, edge vectors, endpoint heights and endpoint
gradients use their weighted linear fit at a and b. The actual field
contains clamping, closest-point projection, tanh and inverse distances.
Moment matching is therefore an approximation with no general error
guarantee. Retain the original calculation for degenerate groups.
In the diagnostic, use up to 24 edges and 2 m of arclength, 0.25 rad
direction change and 0.018 maximum change in a jet component. The
height and gradient components have different units, so these empirical
thresholds need separate calibration. The trial expands a group within
2L of its first proxy. A production trial should use a conservative
distance to the whole group and check both proxies. Preserve the scratch
limit when expanding dense batches.

| Bergamo | Queries × original edges → proxy edges | Field only, s | Final pavement change p99 / max | Max face normal difference, 1× / 10× |
|---|---:|---:|---:|---:|
| 27 | 17,008 × 2,540 → 696 | 2.30 → 0.84 | 0.066 / 0.249 mm | 0.055° / 0.543° |
| 318 | 20,726 × 3,126 → 668 | 3.27 → 1.02 | 0.044 / 0.428 mm | 0.122° / 1.202° |

The field times include grouping, evaluation and nearby corrections.
The separate complete surface trials kept all pavement XY, rim XYZ,
ordered quads and UVs. Grass at 318 matched in full. Pavement had
19,855 and 22,311 quads respectively. Maximum slope stayed at 10.057%
and 15.024% to three decimals. The final surface calls took 12.51 s
and 40.65 s. They used the original evaluator below eight million
query-edge pairs or 1,024 edges. The face comparison used the cross
product of the two quad diagonals at the indicated vertical scale.
It does not replace checking actual Blender shading at both scales.
This remains an experiment. A smaller field evaluation cannot by
itself make either intersection ten times faster.

### Planning. Change one operand at a time

Instrumented plan replays took 60.25 s for Beijing component 1 and
318.46 s for Bergamo component 7. Both matched their reference groups
(77 and 75), claims, loop spans and XY. This is a partial equivalence
check. Plans were built from captured prerequisite products. The times
include observation overhead. A sampler found
[source-cycle construction](../way/street_network/python_backend/compound_cycles.py)
on the stack in 57% and 83% of plan samples respectively. The samples
are indicative and include nested work.

| Component and kind | Calls | Total s | Same geometry, calls / s | One change, calls / s | Repeated operand pairs |
|---|---:|---:|---:|---:|---:|
| Beijing full union | 2,272 | 14.45 | 284 / 0.86 | 1,294 / 8.04 | 73.7% |
| Beijing support probe | 608 | 3.31 | 0 / 0 | 508 / 2.81 | 77.9% |
| Bergamo full union | 8,533 | 85.76 | 5,609 / 26.95 | 2,222 / 40.79 | 86.8% |
| Bergamo support probe | 3,616 | 36.16 | 2,808 / 31.41 | 690 / 4.14 | 96.1% |

A repeated geometry has the same sorted owner names, lengths and XY
digests as an earlier call of that kind. A one-change call is new,
with one polygon changed from the last call with that owner list.
The pair count includes self-pairs, before box pruning. It counts
potential repetition, without testing the probe policy, ownership
labels, budgets or actual overlap. No saved time is implied. Even free
unions and probes would leave roughly 42.5 and 196.5 seconds of other
planning. On the Bergamo replay 1,204 matching successful strip-proof
inputs accounted for only 4.81 s of work on repeat calls.

The next design should keep the original ordered candidate search,
including all unsuccessful alternatives. Split the work of
`source_cycle_group_steps` into the initial per-approach contact
solutions and the obligations introduced by each retry. A new root
obligation invalidates the affected pair, support tests depending on
it, both endpoint station maxima and all dependent source strips.
Recompute the original global member and Bundle checks. A change to
membership, approach order, candidate policy or a shared seam can
invalidate more than two adjacent corners. Reuse geometry only when
the full inputs of the subproblem agree. In particular, keep the
source strips and the exposed-interval labels of a support probe in
its key. Do not equate repeated polygon coordinates with an accepted
source-width certificate.

A separate [corner seed](../way/street_network/python_backend/corner_search.py)
trial matched all **2,160 ordered seed lists**. It used the same sample
axes and transverse intersection formulas, keeping X and Y in separate
arrays. For the few nearest point pairs, select the kth squared
distance by partition. Stably sort the strictly smaller entries and
fill ties in original flat-index order. Leave final seed sorting,
deduplication and the exact contact solve intact. Alternating the
order on 720 input pairs per component gave 5.873 → 3.726 s in total
(1.58×). These are geometry probes at radii of 4 and 2 m on real
approaches from components 1, 7 and 18. They do not measure the
frequency of using those radii or speed up every contact solve.

### Decision for the next implementation

Keep the geometry and acceptance checks as the reference. First test
the exact or independently certified changes to cut selection, native
lead reuse and contact seeds. Keep the two-point height approximation
separate. It needs a bound on near corrections, full fallback on failure,
both precision checks and independent shading review. A failed trial
must resume the previous construction with its own inputs and logical
limits. Do not retain diagnostic state across tasks.

The larger design should assign the work **before** constructing a
candidate mesh.

* For ordinary junctions record the first reason for leaving the cheap
  band builder, then the accepted layout and time spent on discarded
  layouts. Keep successes on their original path. For a failed band
  use a single direct candidate with a work limit based on rim size.
  Measure the hit rate weighted by old time, including the cost of
  every failure. Avoid paying for the general fitter on a speculative
  candidate before its entrance widths, corner orientation, integer
  seam counts and interior visibility have been checked.
* For compound owners, keep an immutable ordered list of source curves
  and intervals for the accepted plan. Partition only where the complete
  street cross-section changes owner, contacts another original body,
  meets a hole or loses monotone bank correspondence. Reuse regular
  station rows on spans proven to have a single unchanged profile.
  Use the [corridor construction](#phase-82-choose-the-construction-by-the-extent-of-the-defect)
  inside each irregular portion. Assign one seam sample sequence to
  both neighbours. Keep physical and computational seams distinct.
  Recheck every merged product for coverage, orientation, profiles,
  height, slope, drainage, UVs and storage precision. A dense change
  in correction footprint is a reason to change construction before
  fitting, not to truncate a running solve.
* For planning, reuse only stationary geometric results within a search.
  Key each pair by the exact ordered operands, shape, dtype, owner,
  numeric policy and tolerance. Record the original pair budget even on
  a hit. Recompute the local cuts and ownership on each changed segment.
  Adding a third polygon can split either side of an unchanged pair.
  Repeat exposure, coincidence, tie order, incidence, hole and full-width
  checks on the assembled intervals. Discard all tables on cancellation
  and Update. First measure the byte cost and hit rate after box pruning
  and the time actually removed. If that still leaves planning above
  budget, the remaining work is to reject whole unsuccessful candidate
  families earlier using original width and contact witnesses.

Use the Phase 85 fresh controls in both schedules and the synthetic
regressions for each production decision. Require unchanged Update to
do no work and edited Update to agree with fresh output. Preserve the
1 GiB system reserve and bounded cooperative operations. No production
switch, Blender qualification or new whole-city speed claim follows
from the experiments above.

### Reproducing the numerical study

Local diagnostics are under `artifacts/streets/junction_layout`. Run
the Python files there from the isolated checkout's tests directory
using the Phase 81 environment. They import the existing local benchmark
helpers and load trusted local replay files. Never load an untrusted
pickle. The surface scripts use the prepared plans and compare against
the Phase 85 blocking reports. The planning scripts start one step
earlier from the numerical prerequisites.

| Script | Arguments |
|---|---|
| `phase86_inventory.py` | Each of `1 inv`, `7 inv`, `18 inv` |
| `phase86_screen.py` | `1 0.88 1539 15 1063 405 1772 1051 1269`, `18 0.88 1841 122 1824 1325 4127 2125`, `7 0.88 4316 2084 1710 2414 2651 4557` |
| `phase86_witness.py` | No arguments, recorded visibility inputs at 318 |
| `phase86_pair.py` | `1 01 15 1772 1269 1539 1051 354`, `7 10 318 27`, `18 01 236 1841`. The two digits set execution order, 0 original and 1 trial. Result logs append on repeat. |
| `phase86_capture.py`, `phase86_gauss.py`, `phase86_gs.py` | In order, `7 cap`, no arguments, `7 proxy`. Uses the existing 318 field and accepted mesh. |
| `phase86_plan.py`, `phase86_planbig.py`, `phase86_analyse.py`, `phase86_deltas.py` | In order, `1 profile`, `7 profile`, `1 7`, `1 7` |
| `phase86_seeds.py` | Each of `1 eval`, `7 eval`, `18 eval` |

## Phase 85. Fresh city comparison for dev147

**All 45 component pairs matched. The 10× target remains open.** Each
component ran in a fresh process in both blocking and cooperative mode.
The benchmark used the captured networks and [Phase 81 controls](#phase-81-fresh-city-comparison).
All times are seconds. Surface tasks include failed attempts and fallback.
Combined adds planning and separate junction grass. Fresh includes the
rest of numerical street preparation, excluding parsing, Blender publication
and pauses between interactive updates.

| City | Progressive | Surfaces dev146 → dev147 | Planning dev147 | Grass dev147 | Combined dev146 → dev147 | Fresh dev147 | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Beijing | Off | 186.50 → 173.17 | 51.19 | 0.003 | 235.30 → 224.36 | 553.20 | 1,320 |
| Beijing | On | 190.46 → 196.84 | 50.81 | 0.004 | 247.85 → 247.65 | 625.97 | 1,322 |
| Bergamo | Off | 856.77 → 797.23 | 376.85 | 0.008 | 1,229.23 → 1,174.08 | 1,505.14 | 1,424 |
| Bergamo | On | 866.80 → 805.13 | 392.12 | 0.008 | 1,256.77 → 1,197.26 | 1,528.55 | 1,424 |

With progressive import off, combined time fell 4.65% in Beijing and
4.49% in Bergamo. With it on, Beijing surface time rose 3.35% and combined
time barely changed. Bergamo combined time fell 4.74%. These are single
observations against an earlier run. Machine load varies, so a change
of a few percent needs repeated paired runs before attribution.

The audit matched inputs, task order, recorded attempts and every part
including material, owner, XYZ, ordered quad and UV hashes. Beijing had
512 surface tasks and 1,484 parts with 2,825,510 quads. Bergamo had
1,116 tasks and 2,963 parts with 4,550,107 quads. Unchanged Update rebuilt
nothing. No separate Blender visual or responsiveness test was performed.

### Where further reductions must come from

Bergamo 27 fell from 16.77 to 13.09 s off and 16.25 to 13.88 s on.
Junction 468 fell from 43.02 to 30.11 s off and 36.86 to 33.20 s on.
The most expensive remaining blocking tasks were 261 and 318 in Bergamo
(46.63 and 38.35 s) and 185 in Beijing (16.07 s).

In all four runs the slowest 50 tasks accounted for 72.4–72.5% of
surface time. Even making those tasks free would improve surface time
by at most 3.64× relative to dev147. Sorting unrounded task times in
descending order, the first 90% required 171 and 169 tasks in Beijing
and 177 and 178 in Bergamo (off and on). Planning alone consumed 20.5–32.8%
of combined time. A design aimed at 10× must address both common surface
operations and planning. Profile representative mid-cost cases alongside
the largest ones, including work repeated across candidate layouts.

The completed reports are `phase84_bj_audit.json` and
`phase84_bg_audit.json` in the local benchmark directory below. The
final audit used all 90 reports, including the six earlier smoke runs.

## Phase 84. Shared checks and provisional cores in dev147

**The first implementation passed targeted numerical checks. The full
city speed target is still open.** The checkout is `streets_development`
with reference commit `bf4a25613369dad34900379796ed5ff26a0462eb`.
The digest of the numerical package used for the fresh component checks
is `5fe2ad1f9fed9052dcf9428799f7a59c59f8e822f852bfcf3789a529b2fff095`.

### What changed

* [Projection checks](../way/street_network/python_backend/compound_surfaces.py)
  index only sides whose two endpoints are fixed. Every incident owner
  still counts. The local minimum test uses the full graph.
* [Drainage](../way/street_network/python_backend/drainage.py) uses sorted
  directed integer codes, a downhill path certificate and a priority flood
  from its frontier. The residual flood reads native array views. Small
  graphs and graphs with empty adjacency rows start from all fixed outlets.
  Protected-height retries recompute the downhill paths.
* [Source contacts](../way/street_network/python_backend/source_body_heights.py)
  work in batches of up to 96 cells, bounded by the operand count.
  [Shared block refinement](../way/street_network/python_backend/shared_block_refinement.py)
  and grading reuse only cell/foreign-polygon incidence. The chart-local
  cache compares ordered XY bytes, selected operand indices, cell coordinates
  and clearance. It has a 1 MiB accounting allowance including an overhead
  estimate. Each hit charges the receiving work budget. Current road
  geometry, interval clipping, witnesses, profile constraints and mesh
  certification are still evaluated on the current inputs. No cache
  survives a chart build or an edit.
* [Curb sectors](../way/street_network/python_backend/source_curb_sectors.py)
  can defer a high-contrast core under the Phase 83 thresholds.
  [Native contact surfaces](../way/street_network/python_backend/native_contact_surface.py)
  run all assembled mesh, height, tangent, drainage and publication checks.
  A geometry rejection after deferral retries once without deferrals.
  Other failures propagate. The broad planner cache, reduced smoothing
  cap and changed rim sampling remain experimental.

### Evidence and limits

The focused suite passed 138 tests across 18 modules, including
[the new equivalence and rollback tests](../tests/test_street_surface_fast_paths.py).
The short pair, divided cross, merging Bundle and profiled corridor
crossing matched dev146 in both schedules. Editing the short pair to
6.05 m rebuilt 20 tasks. The changed parts were junction 1 and roads 4
and 5. Both schedules matched fresh output and the repeated Update
rebuilt nothing.

Saved-plan surface replays matched the dev146 XYZ, ordered quad and
named UV hashes at Bergamo 27, 54, 147, 261, 274, 318 and 468 and
Beijing 122, 185 and 691, including grass where present. After integration,
a separate instrumented replay confirmed 28 cache hits at 27 covering
2,112 cells and 7,712 charged pairs, with 352,016 bytes accounted.
At 468 exactly three cores deferred. These two replays retained 19,855
and 13,097 pavement quads and took 16.04 and 37.17 s respectively.
They exclude planning and cannot establish a fresh network speedup.

Fresh blocking and cooperative runs on Beijing component 1277 and
Bergamo components 666 and 2036 matched the recorded attempts and all
99 parts (62,917 quads, 34 surface tasks per schedule). Some elapsed
times exceeded the historical control. A same-process blocking diagnostic
alternated the earlier calculations and dev147 in A–B–B–A order.
The surface sums were 4.52, 4.30, 4.08 and 6.15 s. Combined sums were
5.01, 4.63, 4.45 and 6.79 s. The last control was particularly slow.
The diagnostic restores the earlier kernels within the current code.
Timing variation and the small sample prevent a city-level conclusion.

### Reproduce the fresh measurements

Run the optional local `phase84_cities.py` from the isolated checkout's
`tests` directory using the Phase 81 environment. It starts one fresh
component process at a time, skips completed reports, checks the pinned
digest and retains a 1 GiB system reserve. Run `phase84_audit.py` to
compare available components against Phase 81. The `--final` option writes
new summary files exclusively. Omit it when rechecking the completed run.
Reports, scripts
and logs are in `artifacts/streets/junction_layout`. If a log exists
without a report, check the worker before retrying. Do not mix builds
under the same tag. Measure responsiveness, memory and Blender visual
quality separately before release.

## Phase 83. Preserve the accepted surface and avoid failed work

**Start with height and drainage checks shared by many junctions.**
In five numerical replays, four operations took 12.065 s on the original
path and 5.491 s in the experiment. The entrance checks alone ran about
8× faster. At Bergamo 468 a separate change avoided 5.81 s of work on
three difficult blocks. The original XYZ, ordered quad indices and named
UV arrays matched in both experiments, including attached grass where
present. These are **times for parts of the calculation**. The 10× goal
for fresh city runs is still open. The Python backend remains at dev146.

### Comparing the same input twice

The experiment called both versions on each arriving input, original
first. It checked the result before passing the candidate on. A full
surface replay then compared its output to the archived fresh run.
This controls for different workloads and retries. The second version
can benefit from warm data. The harness executes extra work and does
not measure the latency of a normal import.

| Surface | Contact tests | Entrance checks | Drainage graph | Spill elevations | Sum in seconds |
|---|---:|---:|---:|---:|---:|
| Bergamo 27 | 2.665 → 1.764 | 1.341 → 0.150 | 0.920 → 0.379 | 0.865 → 0.167 | 5.792 → 2.460 |
| Bergamo 54 | 0.420 → 0.333 | 0.417 → 0.040 | 0.243 → 0.064 | 0.195 → 0.035 | 1.275 → 0.472 |
| Beijing 185 | 1.897 → 1.553 | 0.727 → 0.109 | 0.447 → 0.162 | 0.418 → 0.069 | 3.489 → 1.892 |
| Beijing 122 | 0.424 → 0.334 | 0.263 → 0.043 | 0.245 → 0.094 | 0.238 → 0.032 | 1.171 → 0.503 |
| Beijing 691 | 0.169 → 0.133 | 0.043 → 0.008 | 0.072 → 0.017 | 0.054 → 0.008 | 0.338 → 0.164 |
| **Total** | **5.575 → 4.116** | **2.792 → 0.350** | **1.927 → 0.715** | **1.771 → 0.310** | **12.065 → 5.491** |

Totals use the recorded values before rounding the displayed cells.
Entrance and drainage together fell from 6.490 to 1.375 s (4.72×).
Do not add the independent contact reuse estimate in Phase 82 to these
savings. The larger batches already make each reused call cheaper.

1. In [projection_checks](../way/street_network/python_backend/compound_surfaces.py),
   build the face and side lookup only for edges with both endpoints
   fixed. The entrance search resolves both vertices from the fixed set,
   so an omitted edge could never be a hit. Keep all occurrences, face
   order, missing and duplicate edge errors, the full neighbor minimum
   and the original midpoint derivative. Do not equate all fixed edges
   with the exterior.
2. In [BoundaryDrainage](../way/street_network/python_backend/drainage.py),
   encode both directions of every quad side as `i * vertex_count + j`
   in int64. Sorted unique codes recover the same ordered neighbors by
   quotient and remainder. Check indices, the overflow bound and the
   temporary memory budget first. Preserve isolated rows and the normal
   mesh validation. A graph may be shared only while connectivity and
   vertex order are unchanged.
3. For each free vertex choose a strictly lower neighbor of minimum
   elevation if one exists. Fixed outlets and local minima point to
   themselves. Replace each pointer by its parent's pointer until stable
   or after ceil(log₂ N) steps. A chain ending at an outlet certifies
   the original elevation as the exact spill. Every path includes its
   start, and this one has no higher vertex. Initialize the usual priority
   flood on solved vertices adjacent to unsolved ones. Every path out of
   the remainder must cross that frontier. Leave equal-height plateaus,
   basins and all ambiguous paths to the flood. Keep the error for a
   component without an outlet. Recompute the certificate after **every**
   height or outlet change, including protected-height recovery.
   The paired check also matched ordered adjacency and all spill heights
   on 144 synthetic grids with flats, bowls, ridges, random levels and
   different outlet masks. Bound temporary storage and provide a small
   graph fallback. The diagnostic used Python lists for the residual
   queue traversal. Account for their memory before adopting that choice.
4. In [source influence](../way/street_network/python_backend/source_body_heights.py),
   batch consecutive source cells in groups of up to 96 instead of eight.
   Keep the existing per-polygon pair cap, continuous fallback and
   row-major witness order. All tested reports and work counters matched.
   Split batches further if required by the cooperative time budget.
   Add the single-attempt reuse described in Phase 82 independently.

### 468. Stop spending time on a temporary seam

A short curb segment beside a much longer one can make an isolated
block expensive to fit. A computational cut can move once the blocks
are assembled. The [sector builder](../way/street_network/python_backend/source_curb_sectors.py)
already retains a positive provisional mesh for this purpose, but can
try four more band counts and another fixed-rim construction first.

The trial retained all sector blocks and the initial four-sided and
layered attempts. Before the first band attempt, defer a remaining
block only if there is a positive candidate with the exact rim, more
than 100 quads, and a pair of adjacent rim lengths whose smaller value
is below spacing / 32 and whose ratio exceeds 8^(3/2), about 22.6.
These are cost heuristics. They do not prove that a later band would
fail. The size test spared a 74-quad provisional block where the normal
search found a different, valid 130-quad result.

| Rim vertices | Provisional quads | Existing search, s | Defer to assembly, s |
|---:|---:|---:|---:|
| 46 | 122 | 0.398 | 0.111 |
| 78 | 252 | 1.708 | 0.120 |
| 80 | 311 | 4.099 | 0.173 |

All three produced the same provisional positions and quads as the end of
the original search. The paired replay compared the four high-contrast
blocks in alternating order and ran the 42 unaffected blocks once.
For all 46 cores, the sums were 20.965 and 15.158 s, a 28% saving.
The final pavement matched all 13,097 quads, XYZ and named UVs. Keep
the original assembled correction and all entrance, grade, drainage
and storage checks. If an attempted shortcut fails any later check,
discard the trial and resume the original search once. Measure that
retry cost and test near each threshold before widening eligibility.

### Why the other shortcuts are unsafe

* **27 and 318.** Combining almost collinear curb samples at a nominal
  0.25 mm tolerance cut 27 from 19,855 to 16,102 quads and 318 from
  22,311 to 18,578. The physical rims changed. In a two-way comparison
  at both meshes' vertices and bilinear centers, 439 of 74,109 queries
  at 27 and 379 of 84,409 at 318 lay outside one surface. Among common
  samples the 95th percentile and maximum height differences were
  1.27 and 22.34 mm at 27, and 1.11 and 31.13 mm at 318. At 318 the
  maximum slope rose from 15.02% to 17.06%. Small plan-view error
  alone is insufficient. A different experiment restored every original
  rim vertex with direct 3:1 patterns but produced inverted quads in
  both cases. Reject both approaches.
* **147, 261, 274 and 318.** On intermediate planar candidates, restarting
  the local shape correction with sparse edge rotations cleared the
  remaining violations in four trials. This cannot predict success after
  grading. At 147 a full trial needed more retries and produced different
  rims and up to 15.78 mm of height difference on common samples.
  At 318 a 12-step relaxation cap repeatedly rebuilt the 22,299-face
  candidate. The run was stopped after four large rotation calls.
  No final time or acceptance is claimed. Keep the existing fitter.
* **468.** Substituting cheap positive charts throughout the interior led
  to incompatible entrance height bounds. Changing only the assembled
  fit also failed downstream. Keep the narrow deferral separate from
  both of these experiments.

### Planning and the next release test

The planning experiment reused identical corner and region operations
within a component, including support probes and successful strip proofs.
The three plans matched ordered groups, claims, loop spans and XY.
The largest Bergamo component avoided 4,181 repeated union calls, 3,343
corner calls and 2,246 support probes. Results varied elsewhere.

| Component | Groups | Phase 81 fresh planning, s | Separate reuse replay, s |
|---|---:|---:|---:|
| Bergamo 7 | 75 | 260.09 | 199.99 |
| Bergamo 18 | 113 | 83.93 | 115.47 |
| Beijing 1 | 77 | 48.33 | 71.26 |

These observations came from different runs with substantial timing
variation. They do not establish an overall planner speedup. Test
paired calls with immutable keys and a real memory limit before enabling
reuse. Include policy, type, ordered geometry, dtype, shape, tolerances,
ownership, proof scope and logical budgets. The local diagnostic's
estimated 32 MiB key/value limit omits Python overhead. Do not ship
its callback inspection or depend on object identity across edits.

**Implementation order.** First isolate and test the four shared
operations individually. Then add the narrow sector deferral behind a
bounded rollback. Compare uninstrumented, fresh blocking and cooperative
runs in alternating order on both networks and the synthetic controls.
Include retries, memory, maximum time between yields, unchanged Update,
an edit followed by a fresh rebuild, coverage and all geometry and UV
checks. Report surface time separately from surfaces plus planning and
separate grass. Keep the [Phase 81 controls](#phase-81-fresh-city-comparison)
until both measures have been rerun. No Blender inspection or new
whole-city benchmark was performed in this study.

For diagnostic reproduction use the Phase 81 environment and verified
component plans. The optional local experiments in
`artifacts/streets/junction_layout` are `phase83_ab.py` (component,
`dual`, then IDs), `phase83_abcore.py` (7, `pair`, 468),
`phase83_graphproof.py`, `phase83_compare.py` and
`phase83_planning.py` (component, `pool`). They run from the isolated
checkout's tests directory. Only use trusted local replay files.
The numerical experiments do not change the installed add-on.

## Phase 82. Choose the construction by the extent of the defect

**Start by distinguishing local defects from a poor fit across a whole
road width.** The slowest five blocking calls account for 22% of Bergamo
surface time and 27% of Beijing surface time. Even removing all five would
leave 669 and 135 seconds respectively. The 10× target requires changes
to common work, including planning. See the [complete measurements](#phase-81-fresh-city-comparison).

### New measurements

The first time is the uninstrumented fresh blocking surface task. The next
two columns describe separate cProfile replays of dev146 on verified
Bergamo plans. Cumulative calls include descendants. The numbers within a
row overlap. Generator resumptions are not separate construction attempts.
Each replay reproduced the fresh pavement and any attached grass in XYZ,
ordered quads and named UVs. Re-run the numerical benchmark for performance.

| Junction | Fresh s | Profiled s | Where the time went in the replay |
|---|---:|---:|---|
| 27 | 16.77 | 21.86 | 15.73 s building on the planar mesh, including 8.28 s grading, 2.71 s source influence across stages and 2.60 s evaluating boundary heights |
| 468 | 43.02 | 47.22 | 27.69 s constructing cores within the sectors, 22.15 s of fixed-rim fitting across the call |
| 318 | 40.99 | 53.33 | 33.49 s constructing the corridor, 20.00 s building on that mesh |
| 147 | 26.95 | 34.76 | 26.46 s partitioning, including 17.37 s in pavement correction |
| 261 | 48.62 | 64.63 | 44.92 s partitioning, including 41.01 s in primary sampling with its nested chart builds |
| 274 | 28.01 | 36.16 | 31.34 s partitioning, including 17.84 s in pavement correction |
| 54 | 6.51 | 9.66 | 4.37 s native split, 4.70 s building on that mesh |

### 27. Carry the original road contacts forward

[Refinement](../way/street_network/python_backend/shared_block_refinement.py)
and [height preparation](../way/street_network/python_backend/source_body_heights.py)
both classify original road cells against the other footprints. The 27
replay used nine source references and 21 footprints. Computing the first
classification took 0.783 s. Reusing the interval ranges and witnesses
avoided a second classification of 2,112 cells and 7,712 candidate pairs.
The experimental call took 14.44 s and reproduced XYZ, faces and named UVs
exactly. Compare the avoided operation separately from run-to-run variation.

Pass one immutable record through the chart attempt. Bind it to the same
context, ordered source paths, intervals, stations, role membership, operand
geometry, contact bounds, representation and tolerances. Match keys in order
and rebind results to the current source references. Replay work charges
against the receiving budget. Discard on mutation, cancellation, retry with
changed inputs or task exit. Recompute mesh masks, strip certification,
boundary incidence, height constraints and all checks after refinement.
Never reuse the final projected heights for a different XY mesh.

**Bounded distance screening is a secondary option.** The large field call
used 17,008 points and 2,540 edges, or 43,200,320 pairs. For each consecutive
group of 16 edges, enclose both endpoints in a box. With total length S
and nearest and farthest box distances d and D, the weight lies between
S/max(D², 10⁻²⁰)² and S/max(d², 10⁻²⁰)². Sort by increasing upper bound.
For discarded upper sum U and retained lower sum L, the maximum change in
the weighted mean is H·U/(L+U), where H is the full crown range. This follows
by writing the full mean as a convex combination of the two means.
Use outward-rounded bounds for a production proof.

At 0.01 mm the count study retained 59.9% of pairs, at 0.05 mm 44.3% and
at 0.2 mm 32.1%. Screening alone took 0.25 s. This measures possible work
reduction only. No approximation was published. Even at 0.05 mm, a different
midpoint decision or a new spill path could matter. Keep exact values near
thresholds and at constrained rows. Prefer exact reuse first.

### Check the additional long split before widening eligibility

At 54 the new long split reduced 8.44 s to 6.51 s but increased 8,918
quads to 9,952. Disabling only that dispatch reproduced the old XYZ and
faces. Physical boundary edges matched exactly. At 38,882 samples across
both sets of vertices and bilinear face centres, absolute differences
were 2.71 mm at the 95th percentile and 13.20 mm at maximum. Peak slopes
were 9.26% and 9.79%. These are differences between meshes, not errors
against an analytical reference. Hold this change for visual and original
profile review. Prefer the earlier route on cheap well-graded inputs,
using measured initial distortion and projected cell cost to distinguish
them from 43. Do not select by ID.

### Decide before the first expensive rotation

Measure the initial longest/shortest edge ratio and minimum corner sine.
Mark faces above 7.93 or below 0.04 respectively. Grow five rings by
vertex adjacency, counting each face once. These observations refer to
intermediate meshes entering [rotation](../way/street_network/python_backend/quad_rotations.py),
including retries. The last column times the unmodified rotation with its
nested fits. It is an opportunity estimate, not the saving.

| Junction | Input faces | Marked | Five rings | Fraction | Rotation s |
|---|---:|---:|---:|---:|---:|
| 468 | 13,073 | 24 | 1,700 | 13% | 5.61 |
| 318 | 22,299 | 2,823 | 14,737 | 66% | 12.36 |
| 147 | 10,511 | 1,200 | 6,836 | 65% | 4.70 |
| 147 | 9,395 | 462 | 3,385 | 36% | 4.03 |
| 261 | 15,283 | 2,399 | 9,401 | 62% | 7.38 |
| 261 | 13,750 | 1,238 | 8,279 | 60% | 7.15 |
| 274 | 9,735 | 1,594 | 6,264 | 64% | 4.39 |
| 274 | 6,899 | 576 | 3,005 | 44% | 2.77 |

1. **Sparse defects.** For at most one third of the faces and at most
   4,096 faces, extract the marked region plus its rings. Lock physical
   boundaries, holes and every vertex incident to an omitted face. Verify
   directed cycles and split disconnected patches, rejecting touching
   or branched boundaries. Try the existing local correction, then
   reassemble and check the whole surface. At 468 also screen each
   [remaining core](../way/street_network/python_backend/source_curb_sectors.py)
   before fitting. The 80-point core spent 3.58 s exhausting seven
   alternatives before assembled correction. Other cores needed 8, 16
   or 24 bands. Build cut lists first, reject invalid parity and crossed
   cuts, share identical ordered subrings with identical budgets, and
   retain the first positive seed. Never skip all bands by rim size.
2. **Widespread defects.** For a corridor with two visible opposing
   chains, split at changes of visibility, hard entrances and branch
   ends. Test monotone cross sections inside the actual pavement,
   excluding holes. For each longitudinal interval choose the transverse
   count nearest width / spacing, bounded by the fixed end counts.
   Rank compatible adjacent counts by predicted worst edge ratio and
   then by total faces. Use one shared integer per computational seam.
   For a four-sided block with side counts a,b,c,d, require even
   a+b+c+d. A two-count change can use an all-quad transition with
   equal longitudinal counts. Odd differences require a matching parity
   change in the other pair or a different cut. Never insert an extra
   physical point to fix computational parity.
3. **Direct placement.** Use the [pattern library](../way/street_network/python_backend/patterns.py)
   for topology. For opposing chains A,B and end curves C,D, place each
   unit point (u,v) at (1−v)A(u)+vB(u)+(1−u)C(v)+uD(v) minus the
   bilinear interpolation of the four corners. Parameterize to hit every
   prescribed sample and copy all shared coordinates verbatim. Check all
   corner Jacobians in physical and stored coordinates before grading.
   Reject crossings, folds, missing area or excessive counts immediately.
   Test the sparse correction once if a few bad cells remain. At 261 and
   147 instrument each failed construction separately. A nested recovery
   time includes successful work and cannot all be saved.
4. **Planning.** Independently instrument the current source-cycle search.
   Within a single search, separate stationary support polygons from
   the moving donor and changing strips. Reuse stationary edge boxes
   and pair intersections in original pair order. Recompute every pair
   with a changed operand, then reassemble intervals and repeat the full
   exposure, cap, width and incidence checks. Preserve logical pair
   limits and ordering. The existing strip cache and early missing-curb
   rejection already save work. Measure additional hits before integration.

Run one bounded trial per eligible input, in stable order with cooperative
yields and a memory cap. Discard its scratch state before ordinary fallback.
Keep authority failures fatal. Compare complete output against the original
profiles, including midpoint rise, storage, slope, drainage, UVs and seams
at 1× and 10×. Test cheap disks, islands, tapered separators and representative
Beijing owners 185, 122 and 691 before promoting any dispatch. Repeat both
city schedules including planning and unchanged and edited Update. The
prototypes were isolated from the add-on. The 10× target remains open.

Optional diagnostics under junction_layout are phase82_cost.py,
phase82_patches.py, phase82_reuse.py and phase82_bound.py. The replay
drivers require local trusted saved plans and run from the tests directory
with arguments `7 trace 27 468 318 147` or `18 trace 54 261 274`.
The reuse trial takes `7 trial` and supplies the distance study input.
Use fresh networks for final qualification.

## Phase 81. Fresh city comparison

All 45 numerical networks completed in both schedules on dev146. Each component
started in its own process with a fresh build. The 10 Beijing and 35 Bergamo
inputs match dev143 and dev144. Times in seconds include rejected attempts and
fallback within each task. Combined adds compound planning and separate grass
tasks to surfaces. Fresh covers the whole numerical preparation from captured
networks, excluding OSM parsing, Blender publication and interactive waiting.

| Network | Schedule | Surfaces dev144 → dev146 | Planning dev146 | Grass dev146 | Combined dev144 → dev146 | Fresh dev146 |
|---|---|---:|---:|---:|---:|---:|
| Beijing | Blocking | 205.51 → 186.50 | 48.80 | 0.004 | 258.27 → 235.30 | 588.77 |
| Beijing | Cooperative | 207.18 → 190.46 | 57.39 | 0.004 | 262.82 → 247.85 | 607.81 |
| Bergamo | Blocking | 1054.31 → 856.77 | 372.45 | 0.008 | 1445.48 → 1229.23 | 1574.41 |
| Bergamo | Cooperative | 1010.35 → 866.80 | 389.96 | 0.010 | 1393.98 → 1256.77 | 1590.47 |

These are single observations. No new targeted path ran in Beijing, so do
not attribute its timing difference to those changes. The five Bergamo
blocking calls reproduced the isolated XYZ, faces and UVs at 27, 43, 261,
277 and 958 in 16.77, 10.86, 48.62, 0.39 and 22.85 s respectively.

Both schedules matched input, task order, recorded attempts, materials,
XYZ, ordered quads and UVs. No unchanged Update rebuilt work. Beijing
had 512 surface tasks and 1,484 output parts totalling 2,825,510 quads.
Bergamo had 1,116 tasks and 2,963 parts totalling 4,550,107 quads.
All Beijing parts match both controls. Against dev143 the only changed
Bergamo parts were junction pavements 27 and 261 (heights), 43 and 54
(also topology and UVs). Against dev144, 2984 also reverted to its dev143
mesh. The four synthetic controls matched dev144 in both schedules.
The 6.05 m edit rebuilt 20 tasks, changed junction 1 and roads 4 and 5,
matched fresh output, then rebuilt nothing on repeat. Blender visual
inspection and complete exaggerated builds remain separate checks.

Reproduce with [measure_network](../tests/profile_street_quad_layout.py)
in production mode, performance request on, hash seed zero, one worker,
Python 3.12.14 and NumPy 2.3.5. OpenBLAS used one thread. The new runs also
set OMP and MKL threads to one. Peak process working sets were 1,320 MiB
and 1,434 MiB respectively, with a 1 GiB system reserve. Optional records
are phase81a and phase81_{bj,bg}_audit.json in junction_layout. Backend
digest was `3578b6d1970d8f3aa6c08003b29bd1e56ea47fcac9a3a8fb422987b57e8f9e30`.

**[Phase 80](#phase-80-integrating-the-five-constructions)** records the
Python implementation, measurements and remaining verification work.

**[Phase 79](#phase-79-choosing-where-to-spend-the-work)** compares five slow Bergamo junctions and proposes an implementation order. The results include local mesh and height checks, along with two faster paths that preserved all published geometry and UVs.

The earlier [Phase 68 findings](#phase-68-where-a-different-construction-helps) cover graded internal cuts, bounded repairs, direct quad blocks and profile-aware refinement. See the [measured cross section](illustrations/junction-27-profile.png).

## Phase 80. Integrating the five constructions

The isolated `streets_development` checkout at reference `bf4a25613369`
now uses backend `0.1.0.dev146` and surface task version
`20-certified-rim-trials`. None of the choices uses an owner ID or location.

| Bergamo owner | Earlier blocking, s | Integrated blocking, s | Cooperative, s | Longest cooperative interval, s | Pavement quads |
|---|---:|---:|---:|---:|---:|
| 277 | 39.097 | 0.757 | 0.644 | 0.137 | 1,585 |
| 958 | 84.836 | 23.958 | 20.731 | 0.262 | 9,011 |
| 43 | 58.954 | 9.733 | 10.043 | 0.530 | 16,393 |
| 27 | 17.923 | 14.582 | 14.947 | 0.524 | 19,855 |
| 261 | 72.367 | 49.444 | 51.161 | 0.727 | 13,786 |

These are individual surface calls on input-verified saved plans, including
their failed attempts. The earlier observations used different tracing.
The blocking sum fell from 273.18 to 98.47 seconds, about 2.77× for this
selection. Planning, subsequent UV application, other owners, Blender and
standalone grass task times are outside this comparison. Both schedules
produced identical XYZ, ordered quad and named UV hashes including attached
grass. These measurements were collected as the paths landed. Repeat both
schedules from fresh networks on a frozen revision before reporting city gains.

### Construction and rollback

- [Ordinary curbs](../way/street_network/python_backend/direct_quad_layout.py)
  suspend the original producer after sampling at least 1,024 points on an
  unclaimed single footprint. The independent piecewise sampler can spend
  at most a quarter of that count. Real reflex cuts, parity, height checks
  and complete product assembly must succeed. On a declined trial the original
  producer resumes with its own samples. Cancellation closes both producers.
- [Single islands](../way/street_network/python_backend/island_quad_charts.py)
  keep specialist priority and require an eligible certified source union
  with consumed sections. A median outer to inner edge ratio of at least
  eight, at least 64 inner points and at most 4,096 total points offer
  existing-vertex cuts with energy continuation. Original width failures
  stay fatal. Both trials reproduced the earlier published meshes and UVs.
  A survey across all 35 Bergamo and 10 Beijing components found one
  eligible split and one island in Bergamo, none in Beijing. It inspected
  760 and 374 individual junctions and 23 and 7 island groups respectively,
  using saved plans for Bergamo components 7 and 18. This is a dispatch
  survey, not a complete mesh benchmark.
- [Long mixed-profile roots](../way/street_network/python_backend/local_prefix.py)
  use one admitted native split with the existing bounded collar allowance.
  A rim with 513–4,096 samples and an axis ratio above six can enter the trial.
  Local rows are confined to irregular leaves. The assembled patch at 43
  contained 1,109 of 14,247 faces and 306 fixed vertices. Five rings of
  neighbouring faces surround the suspects. Corrections must keep patch
  size, shared vertices, omitted faces, directed incidence, area and all
  physical seams. Midpoint-driven thirds and final profile checks are
  mandatory. At the western tip, a transverse cut through the largest
  sampled change showed peak error against the profile guide falling from
  34.40 to 1.75 mm. A small crease remains visible beside the cut in a
  10× numerical shading diagnostic. Check normal shading in Blender.
- [The initial roller](../way/street_network/python_backend/sparse_projection.py)
  applies only to shared, single-rim source charts of at least 4,096 quads.
  It is bounded by the projection memory, cell, corner and sweep budgets.
  The existing solve handles raised spill floors and directional constraints.
  A rejected grade or stored check restores the ordinary grading path.
  At 27 the maximum vertex change was 1.606 mm.
- [Publication](../way/street_network/python_backend/publication_slopes.py)
  checks a copy at iteration 64 of a costly dense projection with body
  constraints. The normal sparse path and nearest-height calls are unchanged.
  A rejection resumes the pending sweeps with all correction history.
  At 261 the stage took 2.43 seconds and maximum height change was 0.103 mm.
  Yielding through a nested exterior resampling retry reduced the longest
  observed cooperative interval from 36.09 to 0.73 seconds.

At 27 and 261, XY, faces and UVs stayed identical. At 43, 27 and 261 the
exterior vertices matched exactly. Repacking each physical result at 1×
and 10× passed topology, slope, shape, entrance and drainage checks. Full
regeneration at both scales is still required.

### Verification handoff

Use the isolated tests directory and one numerical worker. The new
regressions are `test_python_street_early_rims`, `test_python_street_early_grading`
and `test_python_street_local_prefix`. The two targeted suites and local
patch cases passed 170 tests in total. Rerun after any changes.
The optional numerical records in the streets artifacts folder under
`junction_layout` have stems `phase79_b80`, `phase79_s80r`, `phase79_s80`,
`phase79_yield80coop`, `phase79_L82` and `phase79_L81coop`. The saved
cross-section is `phase80_profile43.png`. These files are development
diagnostics only. Use [the benchmark](../tests/profile_street_quad_layout.py)
for fresh measurements.

Next measure the complete input inventories using the two sums defined
in Phase 79, including planning, grass, failures and fallback. Compare
mesh and UV hashes between schedules, verify both unchanged and edited
Update, inspect the western tip at 43, and rank remaining time by family.
The full 10× objective remains open.

## Phase 79. Choosing where to spend the work

**Start with the cases that reproduced the published output exactly.** Give the
piecewise curb and the existing-vertex island layout an earlier opportunity.
Next, preserve close agreement with the existing surface by checking publication
feasibility early. Introduce the new radial construction separately. Keep the
current interior spacing for large compounds until grading improves.

These are design experiments on the [dev145 baseline](STREETS_DIRECT_LAYOUT_DESIGN.md#phase-78-wait-for-evidence-of-an-expensive-fit).
The Python add-on has no Phase 79 changes. Identifiers below refer to Bergamo
owners. An owner may cover several intersections and absorbed road lengths.

| Owner | Dominant cost | Original surface, s | Experimental surface, s | Pavement quads before → after |
|---|---|---:|---:|---:|
| 277 | Fitting a layout later discarded | 39.10 | 0.58 | 1,585 → 1,585 |
| 958 | Five failed layouts and repeated fitting | 78.72–84.84 | 18.75 | 9,011 → 9,011 |
| 43 | Whole-mesh fitting for defects in four blocks | 58.95 | 8.88 | 19,461 → 16,393 |
| 27 | Several stages, including heights and profiles | 17.92–20.80 | 14.12 with the same XY, 14.48 with wider interior spacing | 19,855 → 19,855 or 16,538 |
| 261 | Layout retries and final stored-height adjustment | 69.21–72.37 | 60.78 with joint adjustment | 13,786 → 13,786 |

The 261 recommendation below uses a different, closer-fitting variant measured
only at the final adjustment. The 60.78 s observation includes the more
aggressive joint adjustment. It shows how much layout work remains.

Each time is a single blocking numerical call on a saved, input-verified plan.
Ranges show separate baseline observations with different instrumentation.
Times include attempts inside the selected call, excluding planning, comparison,
subsequent UV generation and Blender. Experiments selected specific strategies
in the test process. Production dispatch, fallback frequency and end-to-end
savings still require measurement. A failed experiment is never a successful
timing. Every baseline reproduced the Phase 74a parts.

### 277. Sample each lead and arc before committing to a large disk

The ordinary sampler produced 2,234 boundary points at a median interval of
30.2 mm. A 17,096-quad disk consumed 32.70 s in unsuccessful shape correction
alone. The final product used a different, already available construction.
[Piecewise sampling](../way/street_network/python_backend/sampling.py) bounds
the approximation of each straight or curved lead and circular arc separately.
It produced 230 points at a median spacing of 574 mm. Its ordinary route took
1.28 s. Going directly to the split at inward turns took 0.58 s. Both reproduced
XYZ, ordered faces and named UVs exactly. The discarded dense polygon and the
adopted polygon differ. Both describe the same analytical curb.

**Proposed dispatch.** Keep the scope of
[`_piecewise_ordinary`](../way/street_network/python_backend/partition.py).
Require a single local footprint without a physical override, claims or holes.
At a costly disk, compare certified interval counts before fitting. As a
starting filter, try a split only for a reduction of at least fourfold,
with a legal reflex cut and valid parity. Use the existing curve error budget,
contact checks, mouth stations and profile nodes. Make the attempt yieldable.
If it is declined, continue the suspended ordinary producer. Retain the current
priority for small disks. Screen the threshold against ordinary junctions in
both cities before enabling it.

### 958. Reuse the rejected mesh for the next correction

The ordinary alternatives first failed with 15,270, 15,109 and 19,787 faces.
The next three 9,005-face attempts had identical hashes for the input XYZ,
connectivity and concatenated rim indices. They also produced identical
rejected coordinates and faces. Each of the three corrections took about
seven seconds. Only the last one continued to the successful energy repair.
It produced 9,011 pavement and 1,445 grass quads after attachment.

The exterior median spacing was 149 mm, the island median 17.8 mm. Early
[certified source-normal recovery](../way/street_network/python_backend/physical_hole_recovery.py)
with `energy_first=True` produced identical pavement and grass XYZ, faces
and UVs in 18.75 s. This route still runs the ordinary correction once and
uses its failed candidate. An unrestricted trial at 261 failed to find cuts.

1. Prefer one producer with an optional continuation after verification of
   the source ranges. Preserve any alternative that changes the geometry,
   precision, authority, available repair allowance or proof obligation.
   A face count alone is insufficient. Avoid retaining exception tracebacks.
2. Separately test early dispatch for one fully certified island with consumed
   sections, no higher-priority specialist and a large difference between
   outer and inner sampling. An eightfold ratio of median edge lengths is
   an initial cost signal. Only 958 had this combination in the two plans
   surveyed. More positive and negative examples are needed.
3. Keep the original and final strip proofs, both mesh precision checks, the
   grass attachment and full height admission. Release temporary buffers
   after the attempt. Any new cache belongs to one surface evaluation.

### 43. Recover the regular grid after three local rows

The footprint extends approximately 274.5 m along its long axis. Four of
the 28 blocks contained all 4,905 faces whose initial edge ratio exceeded 8.
Together those faces covered only 3% of the area. A 4.3 mm rim interval
in a block roughly 13 m wide restricted the inward step around the entire
block. The existing assembled correction took 47.32 s, including the first
failed pass and the energy retry.

The experimental design keeps every rim vertex. It uses the existing direct
3-to-1 quad patterns on the same rays from the visibility centre. For the
first three rows, let $r_i^0$ be the original radius of surviving ray $i$,
$r_i$ its current radius, $s_i$ the shorter of the two incident front edges,
$h$ the spacing and $k$ the next row number starting at one. Use the largest
original radius among the surviving rays in each row.

$$
f = \min(0.30,h/\max_i r_i^0),\qquad
r'_i=\max\left((1-f)^k r_i^0,\ r_i-\min(4s_i,0.45r_i,1.4h)\right).
$$

On row four return to $r'_i=(1-f)^4 r_i^0$. Later rows contract together.
With $R=\max_i r_i$, the fractional step in the experiment was

$$
\min\left(0.30,h/R,\max\left(\min_i(3s_i/r_i),0.75h/R\right)\right).
$$

Keep the existing small-core and transition tests. Require strict inward
movement, positive Jacobians and valid radial order on every new front.
Unrestricted independent advance sometimes produced a collapsed core.
The initial screen used at least 48 rim points, minimum length below $h/20$
and upper quartile above $0.4h$. Apply it only to eligible leaves after
source admission. Never use individual site, axis or block numbers to select it.

After assembly, 134 suspect faces remained. Mark ratios over 7.93 and
corner sines below 0.04, then expand by five vertex-sharing rings. The
existing correction on this patch touched a domain of 1,109 faces, with its
306 boundary vertices pinned. It took about 0.4 s. Pin every physical rim
and every edge shared with an omitted face. Retain unchanged face indices
where possible. Require a valid patch boundary, opposite interior incidences,
no loose vertices, the correct Euler characteristic and exact external seams.
If the patch is too large or ambiguous, retain the previous route.

**Shape alone missed a visible height error.** Some first rows on untouched
four-sided blocks spanned 1.8–2 m from the curb. The 14,247-face version
passed the usual constraints but lost profile accuracy. The existing
[midpoint test](../way/street_network/python_backend/shared_block_refinement.py)
identified steep transitions and restored selective thirds on both sides of
each marked edge. With this refinement the surface took 12.16 s. Giving the
admitted native prefix construction first priority took 8.88 s and produced
the same refined XYZ, faces and UVs. Test that priority on elongated single
junctions with mixed profiles, over 512 outline points and an axis ratio
above six. Preserve the native source inventory and exclusive use of eligible
full-profile axes. Rebuild the height constraints on the refined mesh.

### 27. Use the roller only where slopes actually fail

This is a 4,796 m² compound with three original intersections, seven
approaches, two absorbed sections and 48 blocks. In a 17.92 s trace,
0.95 s went to a rejected longitudinal partition, 3.61 s to the successful
planar construction and 12.97 s to building the surface on it. The latter
includes sampling the height field, refinement, slope recovery, original
profile constraints and publication. About 43 million point–edge pairs
entered the first analytical field sample alone. Making just the successful
planar construction instantaneous would leave over 14 seconds.

Start with the existing XY layout. The first projection exhausted 1,000
iterations and a subsequent feasible solve took 269 more. The alternative
began with just 76 offending corner gradients. For a face with height vector
$z$, the existing matrix $A_c$ gives the two gradient components at corner
$c$. Project free entries of $z$ onto $\lVert A_c z\rVert_2\leq L-0.001$
only when the gradient exceeds the physical limit $L$. Use the current
corner projection with its correction history reset on each visit. This
seeks a feasible seed. It makes no claim to minimize total displacement.

- Start with the violating rows and keep their union as new violations appear.
  Discarding earlier rows repeatedly reintroduced defects. Visit rows in
  deterministic corner and face order. Pin exact heights and enforce the
  height box on every sweep. Try 8, 16, 32 and then at most 64 sweeps per
  round, with 12 rounds and 768 rows as limits. Recheck all gradients at
  the end of each round. Honor the existing memory budget before allocating.
- Restrict the trial to the initial slab-free solve with an unchanged datum
  floor and enough headroom above the immutable gradients. Keep the original
  solver for raised floors and directional constraints. Never accept a slope
  pass as the final surface. This example still needed drainage reconciliation.
- If the full candidate fails, discard its scratch data and resume from the
  original heights and limits. Retain the old nearest-height route for
  contracts that require it.

On the original layout this took 14.12 s for the surface. The isolated
initial solve took about 0.30 s. The largest final change at an original
vertex was 1.606 mm. The analytical comparison below supports this first
step. Replacing just the target of the existing projection took 16.86 s.

**Separate mesh experiment.** Keep all 2,596 exterior samples. Increase
only the spacing of computational cuts and their interior charts from $h$
to $1.25h$. Use both the retained-crown test and the steep-edge midpoint
test before confirming shared thirds. Prefer the already admitted shared
blocks when a longitudinal split cannot supply visible leaves. Apply the
same roller and keep the active corners of each precision across publication
rounds. The resulting 16,538 faces used 16.7% fewer quads. This option
improved sampled elevation accuracy but worsened typical aspect ratios and
took about as long as the original mesh with local smoothing. Hold it for
further grading work. At $1.5h$, the crown-only variant took 19.92 s with
63 samples over 5 mm. The planar assemblies at $1.75h$ and $2h$ failed.

### 261. Check for an acceptable stored mesh before exhausting the solver

The first height pass took 0.18 s. A later stored-coordinate correction took
24.61 s, including 23.98 s in a projection that exhausted its 1,000 steps.
Its stricter internal target was about 8.74%. The actual physical slope limit
was 10.05714%. Test the same complete acceptance predicate at an earlier
iteration, keeping the tighter search target and the ordinary continuation.

| Publication experiment | Stage time, s | Largest height difference from original | Maximum stored physical slope at 1× |
|---|---:|---:|---:|
| Original | 24.61 | — | 8.9221% |
| Inspect at 32 steps | 1.47–1.81 | 0.1104 mm | 9.1367% |
| Inspect at 64 steps | 2.09–2.52 | 0.1026 mm | 8.9346% |
| Joint local adjustment | 1.18 in the full replay | 4.2342 mm | 10.0571% |

**Prefer a checkpoint at 64 steps.** The isolated experiment used the
existing exhausted-candidate checks with a shortened budget. In production,
inspect a copy of the iterate and keep the solver state, corrections, floors
and slab history alive. Reject the checkpoint if any constraint fails and
continue the same solve up to the original limit. A global cap would fail
other cases. Eight steps failed here, and even 128 steps failed on the
wider, adaptively refined 27 mesh.

The alternative joint trial corrected only 6.97 µm of pre-publication
height at 261. The original solver moved some heights by 4.24 mm, which
explains the larger difference between final surfaces. The experiment
widened the **trial eligibility** threshold from 1% to 2% of the slope
limit, held the actual limit fixed and accumulated near-limit rows
separately on both grids. The wider threshold is unnecessary for 27.
Retain the original eligibility at first. Test the accumulated rows at 27,
where two rounds corrected the new mesh with at most 3.83 µm of movement.
Keep the 96-row per-grid limit, three rounds and 10 µm movement bound.

### Surface evidence and decisions

The common samples use the [Phase 68 method](#how-to-interpret-the-surface-comparison).
At each location, compare bilinear mesh height to the unprojected analytical
guide including original road influence. The 16,000 samples per owner are
the same across its alternatives. A constrained road can legitimately
depart from that guide. The last column compares the two surfaces directly.

| Owner and variant | RMS to guide, mm | 99th percentile, mm | Peak, mm | Over 5 mm | Peak change from original at common samples, mm |
|---|---:|---:|---:|---:|---:|
| 27 original | 0.6041 | 2.910 | 7.443 | 15 | — |
| 27 roller, unchanged XY | 0.6037 | 2.910 | 7.443 | 15 | 0.952 |
| 27 wider spacing, crown test | 0.6018 | 3.104 | 6.671 | 12 | 7.256 |
| 27 wider spacing, both tests, accumulated rows | 0.3274 | 1.438 | 4.261 | 0 | 7.256 |
| 43 original | 1.0021 | 3.616 | 33.828 | 43 | — |
| 43 local rows only, rejected | 1.3986 | 3.603 | 25.687 | 109 | 33.152 |
| 43 local rows and selective thirds | 0.2779 | 0.952 | 15.104 | 4 | 33.678 |

The last 43 variant differed by up to 34.84 mm at the new face centres.
The old and new layouts each have local outliers. Inspect the acute tip and
the first row along long curbs before accepting visual equivalence. There
were only eight retained-profile area probes at 43 and forty at 27. Add
explicit transverse sections, entrance tangent and rendered comparisons.

The alternative pavements at 27, 43 and 261 passed a separate edge incidence,
rim identity and Euler check. Repacking each at 1× and 10× passed the
physical and stored shape, slope, drainage and entrance checks in
[`_check_band_steps`](../way/street_network/python_backend/compound_surfaces.py).
These tests repacked the same physical solution. Full generation at each
setting and Blender inspection remain outstanding. At 261, the 32 and 64
step observations cover the stored adjustment alone.

| Geometry | 90th percentile edge ratio | Minimum corner sine at 1× | Peak diagonal height gap, mm |
|---|---:|---:|---:|
| 27 original | 3.279 | 0.0747 | 9.762 |
| 27 roller, unchanged XY | 3.279 | 0.0747 | 9.717 |
| 27 wider spacing with both tests | 3.711 | 0.0425 | 7.030 |
| 43 original | 4.272 | 0.0523 | 25.289 |
| 43 local rows with selective thirds | 2.753 | 0.0456 | 13.203 |

The diagonal gap measures the difference between linearly interpolated
heights on both diagonals where they cross in plan. Check its distribution
as well. The 99th percentile grew from 2.12 to 2.25 mm at 27 and from
1.09 to 1.28 mm at 43 with changed topology.

### Order of work and city targets

1. **Avoid discarded work.** Implement the two early trials at 277 and 958
   independently. Prefer suspension and continuation over caching meshes.
   Run the same accepted input through the existing complete product path.
   A late failure must restore the ordinary layout and its own budgets.
   Treat invalid or stale source authority as fatal. Require byte-identical
   XYZ, ordered faces and named UVs for these two regression fixtures.
2. **Preserve height fidelity.** Try the 64-step publication check, then the
   local initial roller with unchanged topology. Keep separate counters for
   failed trials, continued iterations and full recovery. Exercise raised
   floors, dense violations, immutable rows and actual float32 storage.
3. **Change topology in an isolated trial.** At elongated native layouts use
   a bounded number of transition rows, local correction and mandatory
   residual-based refinement. Rebuild source constraints, attach every
   island, recheck both coordinate grids and compare the resulting surface
   visually. Keep the existing spacing for compounds like 27. Review original-corridor
   layouts at 318 and separator bands at 468 separately. Neither has been
   shown to admit the new disk construction.
4. **Address the remaining cost across the networks.** In the last complete
   dev144 blocking reports, the ten slowest surfaces accounted for 438.9 of
   1,054.3 s in Bergamo and 84.3 of 205.5 s in Beijing. Even eliminating
   those ten calls would leave most surface work. Rank the remaining time
   by construction family and failed work, including Beijing 185, 691 and
   122. Record the same counters on cheap ordinary junctions.
5. **Profile compound planning separately.** It consumed 391.2 s in Bergamo
   and 52.8 s in Beijing. At those proportions, even free surfaces would
   leave combined times above a tenth of the dev144 figures. First measure
   how many source edges, bounds and ordered candidate pairs are identical
   between successive searches. Reuse an immutable ordered edge table only
   within a plan. Recompute affected pairs when membership, geometry, order,
   clipping, tolerances or endpoint identities change. Compare claims,
   ownership, loops, source proofs and seam coordinates before accepting
   reuse. Do not cache accepted decisions by intersection ID.

Keep sum of fresh surface tasks and sum including plan and junction grass as
separate metrics. Use a matched baseline with identical instrumentation,
one worker, both schedules, both networks and synthetic controls. Charge all
failures and fallback. Require cancellation cleanup, the system memory
reserve, bounded temporary arrays, UV and material checks, unchanged Update
and a localized edited Update. Version any change affecting generated output.
No tenfold city result follows from these experiments.

### Reproducing the numerical experiments

The [Phase 78 checkout](STREETS_DIRECT_LAYOUT_DESIGN.md#phase-78-wait-for-evidence-of-an-expensive-fit)
uses the working changes on `streets_development` based on `bf4a2561`.
The local probes under `artifacts/streets/junction_layout` ran from the
checkout's `tests` directory with Python `-B -s -u`, one OpenBLAS thread,
hash seed zero, a scoped performance request, a 1 GiB available-memory
reserve and a 1,600 MiB process guard. Use trusted local captures only.
The Phase 64 component 7 and Phase 68 component 18 plans are checked against
the Phase 21 inputs before surface replay. These diagnostic scripts make
temporary substitutions inside a test process. They are outside the add-on
and are unnecessary for normal imports.

| Local probe | Recorded arguments or purpose |
|---|---|
| `phase79_trace.py` | `7 a 27`, `18 a 958 261` and `18 a 277` for nested timings, failures and stack samples |
| `phase78_capture.py`, `phase79_rims.py` | `18 base145 43` for baseline, then `18 43` and `7 27` for individual blocks |
| `phase79_p277.py` | `18 piece 277` and `18 reflex 277` for certified sampling and the direct cut |
| `phase79_attempt.py`, `phase79_pub.py` | `18 repeat 958` for repeated inputs, `18 pub1 958` for direct recovery |
| `phase79_p43b.py`, `phase79_p43c.py`, `phase79_p43d.py` | Component 18, tags `e_4_3_0.75_5`, `band_4_3_0.75_5`, `front_4_3_0.75_5`, owner 43 |
| `phase79_p27s.py`, `phase79_p27c.py`, `phase79_p27v.py` | Component 7, tags `roll2_0.001`, `size_0.001_1.25`, `union_0.001_1.25`, owner 27 |
| `phase79_pubraw.py`, `phase79_pubclose.py`, `phase79_p261.py` | `18 pubraw1 261` captures the input, `32 261` and `64 261` test early acceptance, `18 joint 261` tests the complete alternative |
| `phase79_cmp.py`, `phase79_shape.py` | Component followed by owner and variant tags for area samples, or by `owner=tag` pairs for mesh checks |

Use fresh output names and an isolated copy of the probes for reruns.
Some captures use fixed filenames. Compare the actual part hashes and
check the return status before using timings. Preserve the reference
inputs and avoid overlapping timing campaigns.

## Phase 65 baseline

The following experiments predate integration of the local projection. They ran outside the add-on.

**Start with height projection on the existing mesh.** On the three Bergamo junctions, that change alone cut the combined diagnostic time from 226.3 to 103.4 seconds. All pavement and grass positions, quad indices and named UV arrays matched. Keep the new planar construction experimental until its local height differences are resolved.

## What was measured

The numbers identify compound owners in Bergamo component 7. A single owner can contain several OSM intersections and the intervening sections of road. Owner 27 contains three intersections, two absorbed sections and seven approaches. The profile includes rejected candidates encountered inside each measured call.

| Owner | Current construction | Same mesh, local projection | New layout and local fitting | Current / new layout |
|---|---:|---:|---:|---:|
| 27 | 121.50 s | 49.56 s | 20.52 s | 5.92× |
| 318, two islands | 98.91 s | 48.90 s | 35.15 s | 2.81× |
| 23, elongated exterior | 5.88 s | 4.91 s | 2.56 s | 2.30× |
| Sum | 226.29 s | 103.37 s | 58.22 s | 3.89× |

These are single instrumented runs of `JunctionOwnership.surface` with a common, freshly recorded Phase 64 plan. They rebuild surfaces including the island products. They exclude parsing, network preparation, compound planning, later provider tasks, Blender publication and the separate planar UV hash check. The current-construction trace also recorded intermediate buffers for replay, which adds overhead to its enclosing times. Individual solve timers exclude the capture writes. Machine load varied. Do not treat these ratios as release benchmarks or compare them to concurrent Phase 64 timings.

The last column uses one combined experimental strategy on all three owners. The 318 run counts both the failed first geometry and the successful rebuild. It does not charge abandoned research variants to that strategy. The previous tests of 27 and 318 exposed failures that would have triggered expensive fallback. Timings for those rejected variants are excluded from the table. The new path must retain ordinary fallback, with its time included in qualification.

### Where the current time goes

| Owner | Pavement quads | Planar correction | All height projection calls | With local projection only |
|---|---:|---:|---:|---:|
| 27 | 21,647 | 30.33 s | 75.40 s in 7 calls | 4.05 s |
| 318 | 22,311 | 19.99 s | 49.15 s in 13 calls | 3.28 s |
| 23 | 4,179 | 2.87 s | 0.068 s in 2 calls | 0.037 s |

The last column measures only projection calls. Planar correction is the sum of the instrumented chart correction calls. At 318 there is further work to assemble and repair the island layout. Do not add a nested chart or publication timer to its parent.

At 27 only 56 of 86,588 corner constraints failed initially. The first 1,000 sweeps changed 164 vertices. The coupled grading pass then repeated that unsuccessful solve from the same input with an equivalent floor on free vertices. Publication used another 1,000 sweeps. At 318 the last eight projection calls walked through successively smaller margins for storage precision. At 23 the largest opportunity is fitting the planar quads.

## 1. Preserve the current result while skipping idle constraints

Extend [sparse projection](../way/street_network/python_backend/sparse_projection.py) inside the existing [slope solver](../way/street_network/python_backend/slope_projection.py). The current trial has a 96-row cap, excludes directional slabs and falls back on exhaustion. Increasing the cap alone misses two of the expensive cases.

For a corner with four heights $z$ and the existing two-by-four derivative matrix $A$, require $\lVert A z\rVert_2 \le L$. Dykstra projection carries a correction for each constraint. A row with zero correction acts as the identity while its input remains feasible. A row with nonzero correction must remain in the solve even if the present slope is small.

1. Complete ordinary validation, initial gradients and the original face colouring. Start with violating corners. Include out-of-range vertices, every vertex of a directional or profile constraint and the fixed mask. Keep the same colour, corner and face order, followed by the same directional projections and height clamping.
2. Run short groups of sweeps, initially 4, then 16, 64, 256 and the remaining budget. Checkpoint the heights and all corrections at the start of each group. Record each vertex's minimum and maximum after every shared write, including the directional and box steps. A proposed stopping point also ends a group.
3. For each omitted corner incident on a changed vertex, bound both gradient components over all intermediate heights. For component $k$, sum the smaller and the larger of $A_{ki}l_i$ and $A_{ki}h_i$ separately over the four vertices. Call the sums $a_k,b_k$ and set $u_k=\max(|a_k|,|b_k|)$. Skip the row only when $\lVert u\rVert_2$ plus the existing roundoff margin is at most $L$.
4. On uncertainty, add the affected rows in their original order, restore the checkpoint and replay only this group. Newly included rows start with zero correction because all earlier groups certified them as identities. Existing rows retain their previous corrections. Never omit an already active row on the basis of its final height.
5. Check full gradients, fixed positions, bounds, slab residuals and the original stopping condition. If the iteration limit is reached, propagate the same typed failure, last candidate and diagnostics. Only the existing caller can decide whether a feasible retry or an independently checked final candidate is allowed.

All **22** recorded solves matched heights, iteration count and success or failure on the test NumPy build. This includes all three exhausted calls at 27. The final products also matched the Phase 62a production hashes. The measured projection speedups were 18.6× at 27 and 15.0× at 318. The whole surface tasks still cost considerably more.

**Implementation limits.** The experiment allowed 1,536 active rows, 4,096 affected faces, 32 attempts, a work guard near three iteration budgets and a provisional 16 MiB scratch allowance. Derive and enforce actual memory and operation bounds in production, including the current trial, scalar row objects, local indices, checkpoint and slab buffers. Guard before each allocation and retry. Yield inside long sweeps and scans. Release trial storage before dense fallback, rebuild the slab state and restart from pristine inputs. Keep dense fallback on unsupported arithmetic, budget overflow or uncertain validation. Verify scalar and vector reduction order on Blender's NumPy build.

A second, independent optimization can carry an unchanged projection result or failure into the immediate coupled retry. Compare mesh positions and topology, fixed mask, effective bounds including floors, targets, slab order and coefficients, solver settings and stopping mode. Recreate the result on the current mesh with its own metadata. Do not memoize mutable exception objects or use a junction ID as a cache key. The 49.56 s and 48.90 s measurements do not depend on this optimization.

## 2. Build the planar mesh with fewer global iterations

Preserve the source-normal and reflex cuts, shared seam parity, port profiles, ordered outer and island rims, analytical curb samples and the existing initial direct quad blocks. Keep every accepted elementary face positive. The experiment changes the assembly fit, without triangulation or triangle merging.

The first screen used only local edge-ratio and angle repair. It satisfied planar checks but failed publication at 27 and retained-profile constraints at 318. A valid flat mesh alone is insufficient.

The better construction alternated two passes of existing two-quad edge rotations with eight damped smoothing steps each. For two consecutive edges $a,b$ with positive turn $d=\det(a,b)$, use the inverse mean-ratio energy $q=(\lVert a\rVert^2+\lVert b\rVert^2)/d$. Holding the other vertices fixed makes $d$ affine in each vertex. With numerator $n$ and $t=\nabla d$, the independent two-dimensional Newton block uses

$$
g=\frac{\nabla n-q t}{d},\qquad
H=\frac{\nabla^2 n-g t^T-t g^T}{d}.
$$

Sum contributions at each movable vertex, solve each two-by-two system, damp the simultaneous displacement by 0.8 and backtrack until all turns stay positive and total energy falls. Decline ill-conditioned or non-finite steps. This replaced up to eight 100-step global fits in the probes.

Then use the fixed-edge length conflict test and add a ring of four quads around a central quad only on the implicated cells. Fit logarithmic edge ratios and corner sines where they approach a limit. Include every incident face of every moved vertex. Reduce dangerous displacements locally before line search so that one tiny face cannot slow the whole patch. As residuals shrink, concentrate on adjacent failing cells. Check every face in physical and stored coordinates. If only storage fails, estimate a local displacement on the rounded grid, apply the displacement to the unrounded mesh and recheck both. Keep physical rims immutable throughout.

The diagnostic used internal targets of 7.35 and 0.16 for a single loop, 7.60 and 0.08 for multiple loops. They are search parameters. The acceptance limits remain edge ratio at most 8, corner sine at least 0.03 and positive turns. A future dispatch rule should use measured shape, fixed-edge conflicts, sampling and the expected cost of failure. Diagnostic mesh hashes were used only to isolate the same input for comparisons.

## 3. Detect impossible profile fits before solving for heights

At 318, three proposed quads had all four heights prescribed by a retained carriageway. Their maximum unavoidable corner slopes were 23.45%, 31.77% and 25.22% against a 17.60% limit. More height iterations cannot help these faces.

Use the current [native stencil test](../way/street_network/python_backend/native_body_stencil_refinement.py) and [fixed gradient floor](../way/street_network/python_backend/publication_slopes.py) earlier. For immutable vertices $I$ and free vertices $F$, a lower bound is

$$
\min_{z_F}\lVert A_I z_I + A_F z_F\rVert_2
=\lVert (I-A_F A_F^+) A_I z_I\rVert_2.
$$

Eliminate only proven single-unknown equalities tied to immutable anchors. Never freeze a blended guide, a general directional inequality or an approximate profile. A lower bound above the limit certifies the current arrangement is unsuitable. Passing that test alone cannot prove feasibility.

The prototype raised the minimum corner sine target to 0.16 on the three offending quads, with a 142-face support patch. It moved interior vertices by at most 52 mm, kept every rim point and all connectivity, then calculated the original profile again. The largest lower bound dropped to 16.28%. A single edge rotation could repair only one of the three. Simply demanding still larger angles worsened neighbouring slopes in a local screening experiment.

The prototype rebuilt the surface once, costing 10.33 s for the rejected first pass. In production, separate the XY-dependent source classification and exact guide targets from the blended seed heights. Screen after assembling the XY mesh and before sampling the full elevation field. Reuse unchanged coverage proofs only when their inputs match. After any motion recompute affected ownership, profile targets, field samples and join constraints. Rerun the complete verification. The existing recovery requires a genuine iteration failure. Give an earlier geometric rejection its own typed result.

## 4. Separate feasibility from precision correction

When a caller explicitly seeks feasibility, the combined experiment used an inner target $L-0.1(L-L_{fixed})$ and stopped only on satisfaction of the real limit $L$, heights and directional constraints. This was needed after the local repair at 318. Keep the nearest-displacement mode for callers relying on that objective. The exact-output strategy in section 1 preserves the original objective in both modes.

For publication, try correcting the actual offending corners in physical and float32 coordinates first. Alternate local slope projections, restore exact profile heights and directional bounds, and raise floors only for verified drainage traps. Check the original and the actual rounded geometry, including the corresponding rounded port coordinates, crown, slopes, drainage, fixed boundary and joins. On uncertainty, return to the existing full publication path.

On the original layouts, four corners at 27 and eleven at 318 initially exceeded the stored slope limit at unit exaggeration. The local corrections moved heights by at most 2.9 and 6.5 micrometres respectively. At 318 two vertices needed a spill-floor correction. Those are changes from the pre-publication meshes. They do not measure agreement with the previous final output.

## 5. What still prevents adopting the faster layout

The combined strategy passed construction for all three owners. Every physical outer and hole boundary edge matched in XYZ, including grass. All pavements retained the 0 to 80 mm profile envelope. The interior topology, positions and UV arrays changed.

| Owner | Pavement quads before → after | 99th percentile height difference | Largest sampled difference | Maximum physical slope before → after |
|---|---:|---:|---:|---:|
| 27 | 21,647 → 21,507 | 1.33 mm | 17.01 mm | 9.70% → 9.98% |
| 318 | 22,311 → 22,311 | 2.83 mm | 32.30 mm | 15.02% → 17.58% |
| 23 | 4,179 → 4,161 | 1.58 mm | 15.81 mm | 9.84% → 9.91% |

Both meshes were queried at each other's vertices and bilinear face centres using [QuadHeightField](../way/street_network/python_backend/surface_query.py). This gives 88,906, 92,410 and 17,524 unweighted samples respectively. The maxima are sampled values. Grass remained flat at 318 with 4,597 quads. At 318 the 90th percentile edge ratio rose from 7.31 to 7.53 and the 10th percentile corner sine fell from 0.279 to 0.165. A passing maximum ratio does not establish equivalent appearance.

**Next design constraint.** Keep regular rows inside retained carriageways aligned with their original station and lateral coordinates. Restrict changes to transition strips and grade to the local profile curvature. Across an edge of length $h$ with directional second derivative bounded by $K$, the linear interpolation error is at most $Kh^2/8$. Use the bound to size candidate edges across the crown and allow longer edges along low-curvature directions. It does not bound a complete warped quad. Check the two-dimensional surface against the same authoritative profile and original transition field at independent locations. Inspect the largest deviations, slope changes and material mapping before enabling the new layout. No new visual tolerance has been approved.

Quad reduction needs a separate change to the initial blocks. In the radial constructor a single very short rim interval can restrict the inset of the entire ring. Grade those intervals into a local band first, then use the existing direct three-to-one transition patterns where the core admits them. Preserve every shared rim and profile point. Test strip counts, parity, local distortion and profile error before height fitting. The measured savings here come primarily from doing less work per mesh.

## Order of implementation and qualification

1. Integrate the exact local projection with the existing validation, failure and cancellation paths. Add paired tests of exhausted and successful outcomes, slabs, floors, changing masks, tiny cells, multiple islands, overflow and fallback. Test reuse of consecutive equivalent solves separately.
2. Add the immutable-gradient screen, bounded local remeshing and stored-coordinate repair as individually measurable candidates. Compare the entire product on every trial. Enable alternative feasibility only for explicitly eligible callers.
3. Keep the planar constructor behind an experimental option. Improve the retained carriageway strips and reject candidates with inferior grading or visible deviations. Preserve a deterministic ordinary fallback. Keep Update signatures and dependencies correct when geometry can change.
4. Repeat serial cold builds on both cities and synthetic inputs with diagnostic captures disabled. Include all rejected work, grass and upstream planning. Compare blocking and progressive results, edited Update, exaggeration 0, 1 and 10, saved Blender meshes, UVs and peak memory. Retain the system reserve. No whole-network 10× claim follows from these three owners.

Planning also needs independent attention. In the Phase 64 planning trace, 2,037 of 2,441 sampled stacks inside compound planning included the source cycle search. Of those same 2,441 samples, 1,393 included source union. These counts overlap. A practical next experiment is to reuse unchanged ordered source edges, bounds and spatial candidates across searches. Preserve endpoint identities, pair budgets, tolerances and deterministic ordering. Compare decisions, claims, loops and seam coordinates to the unmodified calculation before reusing any final classification.

## Reproducing the design measurements

Use the isolated `streets_development` checkout at `bf4a25613369dad34900379796ed5ff26a0462eb` with the Phase 64 working changes. See [the layout history](STREETS_DIRECT_LAYOUT_DESIGN.md) for the preparation and reference traces. Artifacts are local research aids under `C:/dev/workspace/artifacts/streets/junction_layout`. They are outside the add-on. Load only trusted captures created locally.

The probes ran from the checkout's tests directory with Python `-B -s -u`, `OPENBLAS_NUM_THREADS=1`, `PYTHONHASHSEED=0`, a scoped performance request and a 1 GiB available-memory reserve. The scripts verify the input against the Phase 21 network, use the Phase 64 plan, align the Bundle network and compare to Phase 62a. They temporarily substitute methods inside the test process. No saved scene, profile or add-on is modified.

| Local script | Arguments used | Purpose |
|---|---|---|
| `phase65_capture.py` | `base 27 318 23` | Original production dispatch and projection buffers |
| `phase65_window.py` | `318 23 27` | Replay each solve including rejected candidates |
| `phase65_bound.py` | `height 23 27 318` | Original layout with local projection |
| `phase65_drain.py` | `27,6 318,5 23,1` | Isolate the pre-publication correction |
| `phase65_feas.py` | `bothG 318 27 23` | Combined construction with the 318 replay |
| `phase65_compare.py` | `bothG_318 bothG_27 bothG_23` | Two-way geometry and height comparisons |
| `phase65_detail.py` | `27 318 23` | Locations and stored slopes for the combined run |

Use fresh tags and a separate output directory when repeating the study. The replay helpers expect the recorded `base` seed names. Preserve those inputs and avoid overwriting prior evidence. The implementation and qualification steps above remain open.

## Phase 68. Where a different construction helps

This investigation used the Python working tree on `streets_development`, aligned with `buildings_gn` at `bf4a2561`. Its diagnostic programs substituted methods inside a test process. No changes were made to the add-on in this study. The [Phase 65 experiments](#what-was-measured) used an older baseline. The current backend already includes the Phase 66 projection changes.

### Three different bottlenecks

The ten slowest surface tasks account for 343.9 of 540.9 seconds in Bergamo component 7 and 84.3 of 215.7 seconds in Beijing component 1 in the Phase 67 blocking records. Quad count alone is a poor predictor of time. A Bergamo junction with just 1,048 final quads costs about half as much as another with more than 21,000.

The following are fresh, isolated `JunctionOwnership.surface` calls using a saved, input-verified plan. The baseline outputs matched the Phase 67 part records. Each timer includes attempts made inside its call, including an unsuccessful longitudinal construction at 27. The diagnostics use the existing Python numerical package, single-threaded BLAS, a scoped performance request and a 1 GiB system reserve. Times exclude planning, other tasks, OSM parsing, Blender, subsequent UV mapping and diagnostic comparisons. Each number is one observation. The alternatives were measured separately, with no city-wide dispatch policy in place.

| Bergamo owner | Current | Experimental | Speedup | Result |
|---|---:|---:|---:|---|
| 27 | 48.170 s | 21.885 s | 2.20× | Direct blocks, shape adjustment and selective refinement, 21,647 → 19,855 quads |
| 468 | 55.419 s | 37.921 s | 1.46× | Identical XYZ, faces and named UV arrays, 13,097 quads |
| 2568 | 24.499 s | 5.926 s | 4.13× | Identical XYZ, faces and named UV arrays, 1,048 quads |
| 113 in component 18 | No surface | 9.781 s | — | Recovered the full 2,680-point partition rim, 8,891 quads |

The tenfold objective remains open. Count failures and fallback time in every future benchmark. One unrestricted substitution ran into repeated recovery attempts and was stopped after more than four minutes without a product. The successful 27 experiment applies the new layout only inside the existing source-normal and reflex partition. Its diagnostic harness stops on a failed new candidate before the ordinary fallback. A failed trial in that harness is incomplete and cannot be counted as a speedup.

### 1. Grade the shared cuts in long approaches

At 113 the first radial construction had spent 49,885 cells after 75 layers with 608 intervals still on the active front. The 2,666-point perimeter encloses about 2,149 m² and extends roughly 173 m along the X axis. Increasing the global cell limit would spend more work on the wrong shape.

The longitudinal alternative already divides this surface into 11 blocks. On the third block, two opposite banks have 40 and 282 intervals. A parity split leaves a 43.9 mm edge at one end. The adjacent internal cut starts with 626 mm. Putting these two edges in the same quad forces a ratio of at least 14.26. The limit is 8. Local smoothing with both edges fixed cannot solve this conflict.

**Construct each internal cut once for both neighbours.** For a cut of length $L$ with requested spacing $h$, start with the current parity-compatible interval count $n$. Let $a$ and $b$ be the shorter incident physical edge lengths at its endpoints. Use infinity at interior endpoints. For $i=0,\ldots,n-1$ the experiment uses

$$
c_i = \min(h,\; f a g^i,\; f b g^{n-1-i}), \qquad
\ell_i = \min(c_i,\lambda), \qquad \sum_i \ell_i = L.
$$

Increase $n$ by two if the sum of capacities is too small. Bound the number of additions and total points. Solve for the common ceiling $\lambda$ by bisection. Use cumulative lengths along the original segment, copy endpoints exactly and traverse the same IDs in reverse on the other block. Preserve physical edge and profile samples, hole boundaries, cut geometry and point budgets.

At 113, $f=3$ and $g=2.4$ added four internal samples. Ten blocks used direct four-sided grids and the eight-point remainder used 17 radial quads. Maximum physical edge ratio was 7.47 and minimum corner sine was 0.222. The maximum stored slope was 9.906% at both 1× and 10× after converting back to physical height, below the inherited 10.057% limit. Heights stayed between 0 and 80 mm. A first, fixed-count experiment used 8,711 quads in 8.478 s but could exceed the requested interval spacing. Prefer the capped variant for the longitudinal retry.

At 318, tapering all cuts caused a large block to exhaust its layer budget. Keep the existing island construction available. Try cut grading only where a specific fixed-edge conflict or measured sampling disparity motivates it. Never propagate a failed experimental layout into unrelated constructors.

### 2. Bound the work on a single bad quad

In an instrumented replay at 2568, three failed fixed-rim constructions took 18.11 of 23.03 seconds. One rejected four-vertex face took 11.86 seconds. At 468 the sector constructor processed 46 cores. It used the banded layouts successfully on several of them and spent 12.43 seconds in a failed collar search on one 80-point core. Removing all banded and fixed-rim alternatives failed on a 202-point core.

Use the existing small first pass in [conforming boundary refinement](../way/street_network/python_backend/conforming_boundary_refinement.py) for speculative repairs in [finite scope charts](../way/street_network/python_backend/finite_scope_charts.py). A collar is a ring of quads inside a fixed face. Test a single ring at factors 1 and 0.5, with a 16-cell cap and at most 64 shape iterations per candidate. Validate world-space float32 coordinates as well as double precision. The trial retained all banded choices and left the fallback paths elsewhere unchanged. It accepted 13 local repairs and deferred four at 2568, and accepted 41 and deferred seven at 468. The resulting mesh and UV hashes matched the baseline in both cases.

For integration, keep a positive provisional block for assembled correction where the caller already permits this. If the resulting full surface fails, retry the ordinary policy once with its original budget. Preserve the original input and record the reason. A cheap failure does not prove a complete collar search impossible. Do not retry the same rejected family through nested callers.

### 3. Treat temporary seams as interior geometry at 27

The current layout at 27 spends most of its time making a valid planar mesh. In the new baseline trace, 929 of 1,489 stack samples were inside assembled correction. There were 48 blocks, seven approaches and two absorbed sections. The initial 21,495 pavement quads covered 4,796 m². Only 387 quads exceeded the ratio limit, but eight rounds of relaxation affected the whole assembly. In one block a 1.2 mm curb interval met an approximately 691 mm computational interval. A local chart treating both as immutable had a ratio over 570.

The experimental design keeps the [source ownership and reflex cuts](../way/street_network/python_backend/source_reflex_atlas.py). Its decisions depend on geometry and the kind of partition. Owner IDs occur only in the diagnostic commands.

1. Sample each computational cut once. The exploratory version kept the original count, used $f=7.3$ and $g=2.4$ and let the middle intervals grow. Keep this policy separate from the capped longitudinal retry at 113. An ungraded control reached a positive planar mesh but failed the physical slope solve after 33.90 s.
2. Build each block directly from the first six admissible four-sided corner choices. Retain the first qualified map. When all four turns of each quad are positive, allow a small number of provisional shape failures at temporary cuts. Estimate downstream cost using quad count plus four times the number of cells close to a limit. The trial admitted a provisional map only below a ratio of 160, above a sine of 0.018 and with fewer than 22% of its cells exceeding 7.5 or below 0.08. These are exploratory search parameters, never output limits. Use a positive radial seed for the remainder. For the 48 blocks this gave 20 qualified maps, 15 provisional maps and 13 radial seeds.
3. Weld by cut vertex identity. Only the complete physical rim stays fixed. Run two rounds of noninterfering edge rotations with eight damped inverse mean-ratio steps each. Insert collars only at proven fixed-edge conflicts. Apply the local logarithmic length and angle correction described below, with the original physical and float32 checks. The initial 18,293 quads needed three collars. The accepted 18,305-quad planar mesh took about 2.2–2.7 s from the sampled partition. This time excludes source preparation, the optional shape adjustment and elevation. The preferred trial made three further local passes targeting an edge ratio of 3.1 and sine of 0.36. It pinned borderline faces, reduced any interfering displacements locally and verified every face at both precisions.
4. Sample the analytical field and spend extra quads where it bends. A long first cell from a zero-height curb to near crown height can miss most of the transition. A uniform reduction of the mesh would make that error worse.
5. On non-boundary edges longer than $1.1h$ with endpoint height difference greater than 27% of the rise $H$, compare the analytical midpoint height with the linear midpoint. Select edges with a residual above $0.04 H$. The trial bounds the query count at 1,800. This screening estimate cannot detect every ridge between equal-height endpoints.
6. Also protect full-crown portions of retained original streets. For the existing parabolic profile $z=z_0+H(1-q^2)$ and a straight transverse chord, the exact midpoint interpolation error is $H(\Delta q)^2/4$. With width $W$ and local normal $n$, the estimate is $H(\Delta x\cdot n/W)^2$. The trial used 0.23 mm as a refinement trigger in a neighbourhood of the retained portions. This is a search parameter. A single tangent is only an estimate on a curved street. Recompute the actual ownership and exact profile constraints after any changes. Paired half-crowns need their own coordinate map.
7. Split selected interior edges into thirds, using [the existing quad patterns](../way/street_network/python_backend/patterns.py) on both incident faces. Make each new edge point once. If a parent would produce poor children in either precision, cancel its splits on both sides and recheck adjacent parents. Preserve old vertex IDs, all rim samples and shared-edge incidence. Sample only the new points. Reject an invalid or over-budget candidate. Rebuild the height constraints, test joins and drainage and run the complete physical and stored-coordinate checks.

The extra work on the retained crown matters. With midpoint refinement alone, the largest residual at 40 common hard-profile probes increased from 0.399 to 0.504 mm. Including the transverse test brought it down to 0.291 mm. On the combined trial, 489 interior edges across 615 parents contributed 1,550 additional quads. No triangles were constructed or merged.

![Measured cross section at Bergamo junction 27](illustrations/junction-27-profile.png)

The two mesh crops use the same physical extent. The orange line is the four-metre section. Its marker is the largest baseline residual among the 16,000 area samples. The profile uses 252 queries along the line. The analytical height guide is the unprojected boundary field on this line. It is an independent measure of interpolation, subject to the final constraints elsewhere.

### How to interpret the surface comparison

Use the same physical sample locations for all meshes. Seed 314159 generated 90,000 XY positions uniformly in the 27 footprint bounding box. Keep the first 16,000 strictly inside. Compare the bilinear mesh height to the pre-projection analytical guide including the original road influence. The guide is a target, with additional physical restrictions on slope, drainage and joins. The diagnostic evaluates extra point queries in temporary arrays only. The mesh products contain no loose query points. This test measures interpolation error with respect to the guide. It cannot certify visual equivalence, a global worst case or satisfaction of the other constraints.

| 27 layout | Time | Quads | RMS error | 99th percentile | Largest error | Samples over 5 mm |
|---|---:|---:|---:|---:|---:|---:|
| Current | 48.170 s | 21,647 | 1.215 mm | 4.707 mm | 28.332 mm | 143 |
| Direct blocks | 19.739 s | 18,305 | 1.259 mm | 4.620 mm | 31.175 mm | 132 |
| Also refine bent edges | 17.473 s | 18,837 | 0.628 mm | 2.996 mm | 8.826 mm | 18 |
| Also protect crowns | 18.912 s | 19,791 | 0.620 mm | 2.962 mm | 8.826 mm | 16 |
| Also improve shape and repair rounding locally | 21.885 s | 19,855 | 0.604 mm | 2.910 mm | 7.443 mm | 15 |

The last row is the design I would carry forward. It keeps the original XYZ boundary edge set, every source sample and a 0–80 mm profile. The 90th and 99th percentile edge ratios improve from 3.37 and 6.87 to 3.28 and 6.46. The count above 5 falls from 790 to 434. The worst ratio rises slightly from 7.914 to 7.967. The minimum corner sine improves from 0.033 to 0.075, while the 10th percentile decreases from 0.520 to 0.348. The version without the extra shape pass has 1,208 quads above 5. The quickest trial is less accurate in the retained crown regions.

The maximum physical slope rises from 9.702% to 10.057%, essentially the permitted limit. Measured on the stored mesh at 1× and 10×, it stays just below that limit. The limit here follows the incoming profile. Require a clearance check for each scene scale in production. A direct mesh-to-mesh comparison at both sets of vertices and face centres gives a 99th percentile absolute difference of 4.21 mm and a maximum of 30.06 mm over 85,602 samples. Most of the marked discrepancy in the figure corrects an undersampled transition. The interior topology and UV arrays changed. Inspect shading, the other large differences and material continuity in Blender before enabling this route generally.

### 4. Keep a storage-rounding problem local

Making quads more uniform can change the cost of the final height check. With the extra three shape passes and ordinary publication the same layout took 59.20 s. Of 2,003 stack samples, 1,321 included publication correction. Eleven corners just exceeded the slope limit when rounded to Blender precision. A dense height solve is expensive for such a small problem.

Use both physical and stored XY derivative matrices and project only offending or near-limit corners. Keep the rim and proven exact single-unknown profile heights fixed. Apply directional constraints, enforce the height box and retain floors for detected drainage traps. Recompute the actual quantized result each round. The prototype accepted the second local attempt after about 0.15 s of numerical correction. Its largest height adjustment was 0.0059 mm. The existing limit was unchanged.

For production, bound the correction count, working memory, rounds and displacement. Fall back if dependencies cannot be proved, if more than 0.01 mm displacement is needed in this trial, or if any full height, slope, slab, join, topology or drainage check fails. Preserve the existing projection for callers requiring its minimization objective. The diagnostic stops on a failed local correction. It does not measure a failed local correction followed by ordinary publication.

### Integration order

1. Recover long divided or ordinary approaches with the capped shared cuts in the existing longitudinal retry. Preserve initial successful owners. Add tests for cut orientation, parity, tiny edges, excess capacity, unsplittable profiles and exact rim retention.
2. Bound speculative local collars while keeping the banded and ordinary alternatives. Reuse an existing positive chart only when its input and caller contract allow it. Share the total work budget across nested retries.
3. Add the joint physical and stored-coordinate repair before dense projection. Delay publication until both representations pass. Keep the current fallback on a separate unchanged input. Measure time on successes and rejections.
4. Introduce the provisional direct blocks only for the existing source-certified single-loop partition. Keep multi-island cases on their own policy. Validate after welding, after selective refinement and after the full height pass. Bound work in small cooperative steps, check cancellation, invalidate changed Update dependencies and preserve blocking/progressive parity.
5. Verify the remaining 318 and 1717 costs separately. At 318 the ungraded planar prototype reached 22,368 cells with poor grading and a 90th percentile ratio of 7.59. It does not qualify as a 3D solution. For 1717, 587 of 803 baseline stack samples included shape correction or fixed-rim descent. Neither owner should inherit the 27 policy without evidence.
6. Re-run matched city and synthetic builds with the old fallback enabled, including Bergamo component 18 past 113. Verify the saved meshes in Blender with UVs, materials, exaggerations and edited Update. Report both full metrics. Include compound planning and junction grass in the broader one. The new surface design leaves the separate planning cost untouched.

### Diagnostic evidence

All Phase 68 programs and generated records are in `artifacts/streets/junction_layout` outside Blosm. The maintained design is here. The numerical harnesses substitute test methods and read trusted local captures. They are unsuitable for shipping. Recreate plans from verified inputs if the working tree or source ownership changes. Reuse no untrusted pickle files.

| Script or record | Purpose |
|---|---|
| `phase23_plan.py bg 18 block production phase68`, `phase68_probe.py 113`, `phase68_probec.py 113` | Reproduce the cell limit and inspect the cut structure |
| `phase68_prof.py` with `basesave` records | Matched component 7 reference including hashes and sampled stacks |
| `phase68_gate.py` with `track`, `phase68_spar.py` with `smallsave` | Time the failed block attempts and try the small repair |
| `phase68_long.py`, `phase68_captest.py` | Fixed-count and spacing-capped longitudinal alternatives |
| `phase68_stage.py`, `phase68_adapt.py`, `phase68_adaptcore.py`, `phase68_adaptshape.py` | Successive layout, midpoint, crown and shape trials |
| `phase68_adaptd.py otherDsave 7.3 16 1.1,0.27,0.04,0.00023 27` | Preferred geometry probe with local two-precision repair. Pass the comma-separated thresholds as one quoted argument in PowerShell |
| `phase68_compare.py`, `phase68_oracle.py`, `phase68_brieforacle.py`, `phase68_dmetrics.py` | Boundaries, bilateral samples, fixed-position analytical comparison and mesh metrics |
| `phase68_sliced.py`, `phase68_figured.py` | Measured profile and diagram for the preferred trial |

Use fresh output names on reruns. Timers, work budgets and the actual production qualification must remain independent of owner identifiers.
