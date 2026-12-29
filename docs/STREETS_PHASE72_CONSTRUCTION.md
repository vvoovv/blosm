# Phase 72. Choose the topology before spending the fitting budget

This is a design study on the isolated streets_development checkout after Phase 71.
All owner IDs below identify measurements only. No selection rule uses an ID, city or timing.

## Different costs require different decisions

A numerical replay uses the saved ownership plan, verifies the input digest
without the UUID, aligns the network, builds the surface and separately computes
the planar UV hashes. Wall times exclude planning, import, UV hashing and
Blender publication. Stack samples are approximate and nested percentages must
not be added. These diagnostics cannot establish a fresh network speedup.

### Bergamo 27, a compound with seven entrances

The component 7 replay took 19.582 s. XYZ, quad indices and named UV hashes
matched Phase 69 exactly. The comparison printed by the harness is against the
older Phase 67 topology. Component 18 has no such owner.

* The 48 leaf constructions took 0.465 s for 18,293 provisional cells.
  The final disk has 19,855 quads. Caching all leaf construction for free
  would save only 2.4% of this call.
* Thirteen leaves with mean area below 0.12 m² account for 6,125 provisional
  cells on 497.54 m² of 4,796.05 m². On the final mesh the first two layers
  touching a boundary vertex cover 5,172 cells on 422.76 m².
* The three boundary evaluations paired 18,795 queries with 2,540 edges,
  or 47,739,300 query-edge pairs in bounded batches. These calls took 2.47 s.
  Slope projection appeared in about 20% of samples. The entire surface build
  on the selected chart accounted for 72%. Replacing a single solver cannot
  deliver the target.

### Other sizes matter

Recounting the previous Phase 67 blocking records by published pavement plus
junction grass gives the following distribution. Exclude no-output aliases.
The Bergamo row omits failed component 18 and cannot stand for the full city.

| Input | Below 1,000 quads | 1,000–4,999 | At least 5,000 |
|---|---:|---:|---:|
| Beijing | 242 owners / 55.7 s | 205 / 103.8 s | 5 / 56.9 s |
| Bergamo completed subset | 194 / 54.3 s | 132 / 149.3 s | 18 / 386.2 s |

Only seven Beijing owners published junction grass. Beijing 185 and 122
were the two slowest at 18.71 and 11.84 s. Even eliminating the five largest
owners leaves 159.5 s of Beijing surface time. Keep a separate workstream
for ordinary junctions and planning. On the earlier Bergamo component 7
comparison, 307.58 s outside surface calls already exceeded the entire
191.06 s combined target relative to Phase 62a.

## Early longitudinal construction

The first component 18 replay lacked the post-plan mouth layouts. It
measured the rejected primary construction up to the first missing
dependency at 236, 102 and 125. Discard these as complete timings.
At 43 the ordinary native prefix route succeeded in 68.536 s with 19,461
quads and 80% of samples in fixed-rim descent. It has seven footprints
and requires its own source proofs.

The corrected replay builds the owner's mouth layout with
`JunctionOwnership.layout` before timing. The alternative experiment
substitutes the existing all-noses longitudinal recovery at the entry
to ordinary chart construction for a single physical band layout with
one footprint, one loop, one member and no claims. It retains upstream
attempts and runs downstream surface grading. The substitution is confined
to the diagnostic process and has no ordinary fallback of its own.

| Bergamo | Input rim | Median edge | Rejected primary prefix only | Longitudinal first | Published pavement |
|---|---:|---:|---:|---:|---:|
| 102 | 1,646 | 88 mm | 131.41 s | 5.465 s | 6,169 quads |
| 125 | 1,680 | 196 mm | 85.68 s | 57.87 s | 8,698 quads |
| 236 | 3,782 | 31 mm | 149.79 s | 27.44 s | 17,803 quads |

Only 102 has a matched full comparison. The corrected ordinary run took
126.399 s. The alternative was 23.1× faster with identical XYZ, face
and named UV hashes. Single observations with stack sampling and fit
instrumentation. The earlier partial run varied in timing. Do not divide
the incomplete times in the table by the trial times.

At 102 eight rotation fits spent 100.299 s on 34,490 provisional quads.
The first began with 8,794 ratios above 7.5. After 2,400 iterations
9,138 still exceeded 7.5. Maximum ratio went from 65.56 to 66.85.
At 236 the successful longitudinal route also used eight fits, but
the count went from 2,577 to 282 and the maximum from 63.85 to 14.38
before further correction. A cap on iteration count alone penalizes
the latter. At 125 about 75% of samples were in slope projection,
including both initial and float32 publication work.

## Construction decisions for the next implementation

1. **Dispatch before building the radial mesh.** In the ordinary chart
   path after mandatory source checks, try the existing all-noses longitudinal
   recovery for an elongated band singleton as above. Start with three
   approaches, no holes, no protected special preparation, a positive
   exterior, at least 1,024 rim edges and median length below 0.35 times
   spacing. These are trial thresholds. Let LongitudinalCuts enforce its
   own aspect, intersection and cut constraints. Preserve ownership,
   sampling, all entrance rows and physical height checks. On failure,
   including a late height failure, restore the pristine trial state and
   run the established ordering. Do not swallow source errors. Reuse an
   identical failed trial only with equal sampling, policy and budgets.
   Count all attempts. Test a compact negative control, an elongated
   negative control, and threshold-crossing edits. This is the first
   implementation to pursue.
2. **Distinguish stagnation from productive repair.** At each outer pass
   record the number of cells above the target, maximum ratio and minimum
   signed corner sine on both grids. If two successive passes improve
   neither the defect count nor the worst violation materially, defer
   that candidate and try an independent layout. Start by testing 5%
   relative improvement as the cutoff. Keep the best state and remaining
   budget for fallback. Once the defective faces and their two surrounding
   layers cover under a quarter of the chart, try localized relaxation.
   Freeze their outer ring, include every incident face of each movable
   vertex and check the whole mesh before accepting. At 43 apply this
   inside the certified native prefix atlas. Never reinterpret it as a
   simple three-way junction.
3. **Reduce inherited density at 27.** Keep every exterior sample and
   matched internal cut. On long dense runs, construct an inward collar
   with cached three-edge to one-edge transitions. Three outer edges,
   one inner edge and two side edges form an even six-edge patch for
   two quads where convexity permits. For straight runs use a deeper
   template with matched extra side intervals and interior vertices if either quad would be degenerate.
   Test both turn directions, physical and stored Jacobians, local feature
   clearance, and the same aspect and sine gates. Reserve full density
   at entrances, tight turns, contact anchors and pinned body stations.
   Keep the shared cut counts identical on both sides. Stop coarsening
   at nominal spacing or earlier if midpoint, crown or normal errors grow.
   Fill the reduced core by direct blocks. Retain the original leaf when
   a collar cannot fit. Benchmark the 13 densest leaves first. Even a
   perfect collar cannot eliminate the cost on the remaining area.
4. **Avoid repeat global height work.** For 125 and the earlier 261,
   record active corner counts, affected vertices, sparse decline reason,
   slab count and publication rounds. Where sparse projection declines,
   try a vectorized working set in the existing color and corner order.
   Revisit every row with a nonzero correction and every row incident to
   a changed vertex before its next scheduled visit, including changes
   from slab and box projections. A row is skippable only if previously
   feasible, unchanged and carrying zero correction. Recheck all gradients
   and movement before acceptance. For a small number of float32-only
   failures, test joint local rounding under the existing displacement,
   pin, slab, entrance, drainage and two-grid checks before full projection.
   Do not automatically extend island permissions to a different proof.
5. **Ordinary calls and planning.** Profile the medium Beijing population
   separately. Measure repeated boundary compilation, path sampling,
   validation and planning by exact input key. Share immutable compiled
   boundary rules, incidence tables and paired sampling within one build.
   A failed layout may reuse proofs only for unchanged dependencies.
   Include source revisions, settings, geometry and precision in keys,
   bound memory, release owner scratch, and distinguish Update from fresh
   generation. Keep the same generator and deterministic decisions for
   both schedules. No wall-clock cutoff should select geometry.

## Reproduction and release checks

Under the street artifacts directory in junction_layout, use the isolated
checkout tests directory as the working directory. Use Python with -B -s,
one BLAS thread, hash seed zero, trusted local plans only, fresh tags and
a 1 GiB system reserve. Run serially.

* phase72_blocks.py TAG 27 uses the Phase 64 component 7 plan.
* phase72_inventory.py and phase72_rims.py report geometry and spacing.
* phase72_replay.py TAG 102 125 236 uses the Phase 68 component 18 plan.
* phase72_route.py TAG 102 125 236 runs the experimental ordering.
* The recorded tags are max, full and first respectively for the timed
  scripts. Ignore phase70_max72_27 from the wrong component. The earlier
  phase70_max72 records for 102, 125 and 236 are incomplete.

Before promotion compare full ordinary controls at 125 and 236, verify
identical output where possible, and inspect changed meshes at matched
physical points including the Phase 68 guide samples. Check stored
coordinates, gradients, profile and join tolerances, no new depressions,
drainage, body retention, analytical rim accuracy, topology, UVs and
appearance. Include large and small negative controls, synthetic edits,
fresh and unchanged Update, schedule parity, memory peaks and yield gaps.
Repeat complete city benchmarks including failures and planning. No
production policy or release qualification changed in this study.
