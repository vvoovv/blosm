# Phase 75. Reduce work before fitting a junction

Development backend dev143. No production dispatch changed. See [Phase 72](STREETS_PHASE72_CONSTRUCTION.md) for prior controls. IDs select diagnostics only.

## Where the fresh time went

Bergamo component 18, 1,255 Sections, phase22_phase74a_bg_18_production_block.json.
Fresh 1089.38 s, surfaces 771.19 s, planning 89.63 s, junction grass 0.005 s.
The seven rows account for 434.22 s of surface calls (56.3%). Attempts are inside these times.
The geometry columns come from the earlier input-checked Phase 68 plan for the same component. Verify actual post-layout loops on replay.

| Owner | Seconds | Pavement quads | Footprints | Outer samples | Inner samples |
|---|---:|---:|---:|---:|---|
|958|86.74|9011|34|950|620|
|261|72.80|13786|28|1572|552 + 130|
|1979|72.68|911|7|198|none|
|43|66.77|19461|7|1490|none|
|731|58.66|1236|6|392|none|
|277|40.71|1585|unclassified| | |
|274|35.86|6977|18|1060|286|

The first diagnostic should split time by attempt, planar fitting, height projection and validation at 1979, 731 and 958. Record iterations, failed cells, pinned vertices, displacement and active constraints at powers of two. A missing rejection record does not establish a first-pass success. Classify 277 from its actual provider. Do not infer the cause at 731 from 1979. The 1979 contact disk exhausted correction, while 261 rejected a local island fit. Of earlier stack samples 1716/2135 at 43 were in fixed_rim_descent. At 261 slope_projection accounted for 941/2792 and fixed_rim_descent 668/2792.

## Construct less, solve locally

1. **Small multi-footprint disks** (1979, 731, 712). Before solving, intersect the fixed entrance rows and offset envelopes in boundary order. Protect source prefix strips. Form a graph of remaining free runs between protected anchors. Try a short visible cross-cut across a throat only if both resulting polygons are simple and the cut stays clear of protected strips. For a disk with N even exterior edges and a chain of m edges on one side, use k cut intervals with k congruent to m modulo 2. Both children then have even perimeter. Pick the nearest feasible count to length/spacing, share one array of cut IDs, and reject slivers by testing the first row on both sides. Prefer balanced children with similar opposite counts. Fill via existing four-sided blocks. Trial precedes the expensive correction only after measuring the actual expensive branch.
2. **Island domains** (958, 261, 274). The 23.7 m² hole at 958 has median edge length 18 mm. Orient all loops with pavement on the left. Grow short transition strips into pavement on dense runs. Split the remaining annulus by two disjoint visible bridges between rims, using the same parity test on each resulting disk. For multiple holes recompute visibility after each split. Preserve hole identity and grass seams. Stop before opposing offsets meet. Leave narrow channels at their original density. Reject crossed strips, incompatible anchor counts or changed coverage. Never fill an island as a performance shortcut.
3. **Fixed-rim fitting** (43). Measure defects after 8, 32 and 128 accepted steps. When concentrated, solve connected defect patches plus two rings with a frozen perimeter. Include all incident quads in energy and line search, update the global energy by their delta, and rescan globally after each pass. On stagnation try a different cut before more iterations. Preserve native prefix proofs. For height projection keep nonzero dual corrections and wake all incident rows after any change including slab and box updates. Preserve order and run the complete stopping test. A speculative rejection must retain the existing fallback.
4. **Common cost**. Even eliminating the seven rows leaves 337 s of surface work. At 10× relative to this run the combined budget would be 86.08 s, already below planning alone. Separately time spatial candidate enumeration, exact contact predicates and repeated profile sampling. Cache immutable samples per build by source revision, range, direction, settings and precision. Bound the cache, invalidate on edits, and compare the candidate sets and topology against exhaustive controls.

## Component 7, owner 27

Use phase69_isave_27_junction_mesh.pkl.gz, the topology matched by phase72_max_27.json.
Of 19,855 published quads, 8,794 below 0.12 m² cover 363.77 of 4,796.05 m².
Only 4,137 of those touch the first two vertex-connected layers. Address internal cuts as well as the exterior. Leaf construction took 0.465 of 19.582 s. The largest two individual sampled modules were sparse_projection (97/561) and surface_fields (79/561). Precomputing leaves alone has little leverage.

### Tested local template

In tangent and inward normal coordinates, use A B C D along the rim at x = 0,1,2,3 and y = 0.
R=(3,1), E=(3,3), F=(0,3), L=(0,1), P=(1.3,1.15), Q=(2.1,0.6).
Emit ABPL, BCQP, CDRQ, PQRE, PEFL directly. The straight unit template has maximum edge ratio 2.588 and minimum corner sine 0.654. It replaces three outer intervals by one inner interval. This saves two intervals in subsequent rows. Actual face savings depend on the layout it replaces.

On the directed published mesh boundary start at the smallest vertex index. Average the two adjacent edge lengths at each endpoint to set its shared side depth. Use normalized sums of adjacent unit tangents and left normals. Place L and R one local depth inward and F and E three depths inward. Offset B by (0.3,1.15) and C by (0.1,0.6) in their local frames times mean triple length. Require longest/shortest input edge ≤ 1.5. Advance three on success and one otherwise, skipping wraparound. Require ratio < 4 and sine > 0.4 in float64 and after float32 conversion.

| Maximum outer edge | Eligible trials visited | Locally accepted triples |
|---|---:|---:|
|80 mm|79|75|
|120 mm|212|204|
|200 mm|615|596|
|300 mm|671|644|

These are independent scans. The 596 triples cover 1,788 of 2,596 published boundary edges before anchor exclusions. They do not prove global non-overlap. Test maximal runs with shared side vertices, compatible two-interval end caps, mirrored templates and unmodified entrance rows. Reject any intersection with other patches or retained stations. Compare actual net cell count including transition costs. Avoid adding collars where the existing mesh already coarsens faster.

### Height evaluation

Keep the full field as oracle. Avoid fixed nearest-edge truncation. For a spatial tree node with total edge length L and lower distance bound r, omitted inverse-fourth weight is at most L/max(r²,1e-20)² in unscaled units. For evaluated weight W and summed omitted bound U the height error is bounded by (ceiling − datum) U/(W+U), since each clipped prediction stays in the envelope. Traverse in deterministic batches, descend until below the seed tolerance or evaluate all. Use consistent scaling, conservative rounding and exact final checks. Benchmark the overhead against NumPy batches. Approximate seeds cannot certify slopes or drainage.

## Promotion gates

Run matched fresh controls including failures and fallback, separate cold planning from Update, preserve the memory reserve and cooperative yields. Compare physical and published Jacobians, sine and aspect distributions, welded seams, protected source widths, slopes, drainage, UVs and matched surface samples including normals and curvature. Check both schedules and edit invalidation on synthetic fixtures and both cities. No full-city speedup or release qualification follows from this study.
