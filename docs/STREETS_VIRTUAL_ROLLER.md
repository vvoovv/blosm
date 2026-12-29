# Faster intersection generation with a virtual roller

**Design for the Python street backend, 14 December 2026.** The [prototype checkpoint](#prototype-checkpoint-14-december-2026) records the first numerical comparisons. No city-wide speedup or visual equivalence has been demonstrated.

The aim is at least **10× faster intersection generation on a fresh import** with the same geometry settings and visual quality. The roller adjusts pavement heights on an existing quad mesh. Planning the footprint and fitting the quads have their own time budgets. The [street performance plan](STREETS_PERFORMANCE_PLAN.md) governs visual comparison and the [progressive import contract](OSM_PROGRESSIVE_STREETS_REQUIREMENTS.md) governs scheduling.

## What to optimize

The saved Beijing run used Blender 5.2.5 LTS, the Python backend dev138 with the integrated junction test modules, and Progressive Import off. It covered all supported ground streets. It took 4,879.93 s to import and published 2,884,963 quads across all output types. The following breakdown joins controller task times to pavement objects by key. Face counts come from the audit of the published meshes.

| Work in the saved run | Tasks | Pavement quads | Seconds |
|---|---:|---:|---:|
| Direct corner bands and Coons patches | 172 | 243,760 | 4.88 |
| Surfaces built on planar quad layouts | 280 | 314,790 | 3,068.87 |
| Other surface tasks with no separate pavement | 60 | 0 | <0.001 |
| All `junction_surface` tasks | 512 | 558,550 | 3,073.75 |
| Compound planning | | | 427.73 |
| Separate junction grass tasks | | | 0.008 |

Leave the direct band method alone. The 280 more general layouts account for **99.84%** of surface time. This is the time of the entire construction path, including failed attempts, XY layout, island work, heights, checks and product assembly. The timing does **not** isolate the cost of smoothing.

The ten most expensive surface tasks took 1,930.12 s. Even eliminating the cost of the slowest 50 would leave 411.50 s. The design must work across ordinary and difficult layouts. In particular, 15 surfaces with nonempty protected street interiors account for 1,402.70 s. Skipping those cases makes the target unreachable.

### Two clocks for the same change

| Clock | Beijing reference | 10× target |
|---|---:|---:|
| All surface tasks including retries and fallback | 3,073.75 s | ≤307.37 s |
| The same tasks plus compound planning and separate junction grass tasks | 3,501.49 s | ≤350.15 s |

Use unrounded times for the ratios. These scopes reproduce the previous timing report. Also report footprint preparation, mouths, Bundle work, mesh publication, the independent audit and whole Import separately. Charge any work moved out of a timed scope back to it. A faster kernel alone does not qualify. With planning unchanged, even instantaneous surfaces would give at most **8.19×** on the combined clock.

An initial engineering budget assigns 40 s to planning, 120 s to XY layout including islands, 65 s to heights, 55 s to checks and assembly, 5 s to the existing fast paths and 60 s to all retries and fallback. These are allocations for deciding where to work, not forecasts. An unchanged 460 s fallback on a single junction would exceed the entire budget.

## What the roller can move

Work on one physical pavement at a time, including all its connected computational patches. Start after a valid direct-quad layout is available and before constructing the all-boundary height field in [CompoundSurfaceBuilder](../way/street_network/python_backend/compound_surfaces.py). Keep the original inputs intact for fallback.

1. Reuse the actual physical loop references, [boundary conditions](../way/street_network/python_backend/conditions.py), source curb rules and body eligibility proofs. Work in physical metres before terrain placement and display exaggeration.
2. Lock every rim XYZ, including each incoming profile, rounded low curb and island rim. Keep genuine raised and varying separator rims at their prescribed heights. A computational cut inside the pavement is continuous. A consumed internal entrance creates no physical seam.
3. Prepare the [retained street profiles](STREETS_SOURCE_BODY_HEIGHTS.md) before smoothing. Lock their certified core heights. Keep their soft transitions only on the already authorized source ranges. Maintain two masks. The physical rim supplies drainage outlets. The union of that rim and the internal hard targets supplies the immovable heights.
4. Only free Z values can move. XY, quads, ownership, declared seams, materials and UVs stay fixed for this experiment. Keep the original policy for special constructions with extra constraints until their complete constraints can be expressed. Time every bypass.

## A roller that preserves a crown

A weighted average flattens a crown even when the street is already perfect. Instead, estimate what the height at the middle should be **after accounting for the intended curvature**. Smooth the difference from that estimate.

### 1. Build local weights once

For each free vertex $i$, take its cyclically ordered **edge** neighbors on the pavement. With $d_{ij}=x_j-x_i$ in XY, let $\theta_j$ be the angle from edge $ij$ to the next edge around $i$. Use mean value coordinates

$$
w_{ij}=\frac{\tan(\theta_{j-1}/2)+\tan(\theta_j/2)}{\lVert d_{ij}\rVert},
\qquad p_{ij}=\frac{w_{ij}}{\sum_k w_{ik}}.
$$

On a valid interior fan these weights are positive, sum to one after normalization and satisfy $\sum_j p_{ij}d_{ij}=0$. A tilted plane therefore stays a plane even on irregular spacing. Check cyclic incidence, finite weights and the weighted first moment. Reject singular fans. Never connect points by proximity across an island, a narrow gap or a different pavement.

### 2. Carry the intended crossfall into the junction

For a straight constant-width street, [Crown](../way/street_network/python_backend/profiles.py) uses rise $r$, width $W$, half-profile flag $a\in\{-1,0,1\}$ and lateral coordinate $y$ with $q=2y/W$. Its height and positive downward curvature matrix are

$$
z(y)=D+r\left[1-\left(\frac{q-a}{1+|a|}\right)^2\right],
\qquad K=\frac{8r}{W^2(1+|a|)^2}\,nn^T ,
$$

where $n$ is the unit vector across the street. Reversing $n$ leaves $K$ unchanged. Use the actual effective profile. A flat plateau contributes zero curvature. For a varying or derived profile, use an available certified local transverse derivative of second order or omit that contribution. Never replace a derived Bundle profile with an assumed full crown.

Seed the curvature from actual port samples and eligible retained street strips. Use a single distance-ordered expansion along pavement edges from these seeds. Propagate the nearest seed by physical path length, resolving ties by stable source key and sample order. In the initial trial, fade its influence to zero over one local carriageway width using $1-(6t^5-15t^4+10t^3)$ with $t$ clamped to $[0,1]$. Respect shorter source support and keep certified constant-profile regions exact. Blend the three independent matrix entries across competing fronts with two local passes of the positive weights. Keep the seeds fixed and normalize competing influences. Adding the full curvature of every incoming street would produce a hump in a crossing.

On the first interior row, also use the actual one-sided rim height and gradient. For an incident rim edge, evaluate the source rule at the projection onto its finite segment, respecting map breaks. At offset $d$ from that sample the local estimate is

$$
t_i=z_b+g_b\cdot d-\tfrac12 d^T K_b d .
$$

Use the quadratic term only where supported. Combine incident predictions by normalized edge length and keep the result within the height envelope. This is a soft guide. It cannot change a fixed height or extrapolate an original Section beyond a certified domain. Keep distinct one-sided rules at branch endpoints. No interior vertex needs to evaluate every boundary segment.

### 3. Roll across the free vertices

Precompute $b_i$ once. A sweep reads the previous heights and writes a separate buffer.

$$
b_i=\tfrac12\sum_j p_{ij}d_{ij}^T K_i d_{ij},
\qquad m_i=\sum_j p_{ij}z_j+b_i ,
$$

$$
z_i^{new}=\operatorname{clip}_{[D,H]}
\left((1-\omega)z_i+\omega\left[(1-\lambda_i)m_i+\lambda_i t_i\right]\right).
$$

$D$ is the common datum and $H$ is the highest exposed incoming crown. Start with $\omega=0.7$ and $\lambda_i=0.5$ on the first row, zero elsewhere. Use the existing source-body soft blend once when seeding, without recursively reapplying it. Restore locked values exactly. All tuning values here are experiment parameters.

**Worked example.** On an 8 m wide road with an 80 mm full crown, the transverse curvature is $0.01\,\mathrm{m}^{-1}$. On a 0.5 m square grid, each transverse neighbor of the crown is 1.25 mm lower. The two longitudinal neighbors are level. Averaging the four would lower the center by 0.625 mm. The correction adds exactly 0.625 mm.

More generally, on a straight quadratic patch each neighbor satisfies $z_j=z_i+g_i\cdot d_{ij}-d_{ij}^T K_i d_{ij}/2$. The linear part cancels in the weighted sum and $b_i$ cancels the quadratic part. This gives an exact fixed point when the local curvature and guides match. It does not prove a smooth or draining surface where profiles compete.

### 4. Move broad slopes without hundreds of sweeps

Start free heights from the closest locked height along pavement edges, then apply the local entrance estimates and the authorized body seed. No long-range tangent extrapolation is necessary. A few local sweeps alone can leave a wide junction dependent on that initial guess. Use a coarse system **on the same graph** to remove long-range errors. No second pavement mesh is required.

Before clipping, the undamped free equations have the form $z_i=f_i+\sum_j C_{ij}z_j$, where $C_{ij}=(1-\lambda_i)p_{ij}$. Move locked contributions into $f_i$ together with $(1-\lambda_i)b_i+\lambda_i t_i$. Omit the guide term when its weight is zero.

- Choose an independent set of free nodes with at most four current neighbors in stable index order. Keep the entrance row. Eliminate those rows simultaneously. For removed $k$, add $C_{ik} f_k$ to $f_i$ and $C_{ik}C_{kj}$ to the retained coefficient $C_{ij}$. Remove the self term by dividing the remaining row by $1-C_{ii}$.
- Save the removed rows for reverse evaluation. Skip an unsafe reduction if a divisor approaches zero, the next graph would exceed the scratch budget or the reduction removes too few nodes. Trial caps are four levels, at least 15% reduction per level and at most twice the original directed edge count across retained work buffers.
- Use up to 12 sweeps on the smallest system, interpolate back through saved rows and apply two sweeps per restored level. Clip on reconstruction and finish on the original graph. Coarse couplings represent paths through pavement. They are never edges for the slope, overlap or drainage checks.
- Compare with 5, 10 and 20 fine-only sweeps. Keep the coarse stage only if it improves **total** time or materially reduces rejections. Clipping and fixed slope limits make this a starting estimate, not an exact solution of the constrained problem.

### 5. Correct local violations and check the whole surface

The current [slope projection](../way/street_network/python_backend/slope_projection.py) seeks a close admissible height vector. For the trial, use a cheaper local correction whose aim is feasibility. Reuse the precomputed corner matrices, edge incidence, entrance rows and physical anchors.

For a violating corner let $g$ be its two-component gradient and $A$ the columns of its gradient matrix belonging to movable heights. Split $g$ into $g_{\parallel}=AA^+g$ and $g_{\perp}=g-g_{\parallel}$, with $A^+$ the pseudoinverse. With physical slope limit $L$, the available radius is

$$
R=\sqrt{L^2-\lVert g_{\perp}\rVert^2},\qquad
\Delta z_F=A^+\left[\left(\frac{R}{\lVert g_{\parallel}\rVert}-1\right)g_{\parallel}\right].
$$

Apply this only when the movable norm exceeds $R$. For full rank, scale the entire gradient. For rank one, the immutable component consumes part of the allowance. An immutable violation or numerically ambiguous rank leaves the fast path. Use the existing rank convention and bounded batches of two-by-two systems. The correction reaches the limit for **one** corner before clipping. Other corners can be disturbed.

For an entrance row $a^Tz$ outside $[-J,J]$, move only its free entries by $(\operatorname{clip}_{[-J,J]}(a^Tz)-a^Tz)a_F/\lVert a_F\rVert^2$. A violating row without movable coefficients needs fallback. Use the actual bilinear midpoint rows for compound entrances and the applicable stricter checks on other paths. Preserve the active slope policy, including retained crossfall. With current defaults, $J=0.03$ and $L=\max(0.10,1.1s_{incoming},1.1s_{retained})$.

Process nonconflicting rows in deterministic batches. Clip to the permitted box, retain the hard constraints and rescan modified faces and incident rows. Check the entire mesh before acceptance. Start with eight correction sweeps in total and two drainage repair attempts. Stop on success or lack of progress. Never select geometry based on elapsed time.

1. Run [boundary drainage](../way/street_network/python_backend/drainage.py) on the original pavement edges. A level pool can have no isolated minimum and still trap water. Require the existing spill test to a real rim. Use its protected-height repair when a required interior sample would be raised. Recheck slopes and drainage after every repair.
2. Run the independent physical checks, including original body targets, full incoming rows, crown bounds, quad orientation and grading. Reproduce Blender float32 storage at the requested exaggeration. Keep the [publication guard](../way/street_network/python_backend/publication_slopes.py) and independently inspect the stored result. No new tolerances replace a current check.
3. Build the physical query from the accepted heights using [QuadHeightField](../way/street_network/python_backend/surface_query.py) and the existing body-aware query where required. Generate grass from the exact shared rim. Retain the physical query even with display exaggeration zero.
4. On rejection discard scratch state and run the reference path on the original inputs, including any needed chart retry. Record the first cause, work spent and final outcome. Cancellation, invalid source data and resource failures follow the normal importer rules. Never hide them behind a geometry retry.

## Getting the rest of the 10× improvement

First measure **exclusive** time in the existing path. Instrument each active generator advance, subtract nested phases and exclude UI suspension. Record rejected attempts too. Report the sum against the original outer task clocks. A chart label identifies the winning layout, not where the time went.

| Phase | First optimization to investigate if over budget |
|---|---|
| Ownership and planning | Index conservative swept bounds for source spans and candidate contacts. Preserve exact geometric predicates, deterministic order and all candidates whose bounds are uncertain. On a pool expansion, invalidate the changed owners and dependent neighbors. Retain the global ownership and deferred-profile checks. |
| Layout and holes | Count rejected partitions, repeated block fits and grading passes. Use actual hole count, concave turns, paired source intervals and compatible side counts to try eligible existing cut families early. Reuse unchanged block results only with matching rim coordinates, sampling, constraints and budgets. Keep all physical curves and direct quads. |
| Height preparation | Reuse immutable physical samples, source proofs and incidence within a single unchanged chart. Run the roller before expensive boundary-field compilation and repeated global projections. Invalidate after any change to layout, fixed nodes, source interval, profile or settings. |
| Publication and validation | Batch repeated face operations in NumPy. Share immutable XY data while independently testing final physical and stored heights. Retain checks against the actual Blender buffers. |

For a measured replaceable fraction $f$ accelerated by $s$, the optimistic overall gain is $1/(1-f+f/s)$. If unchanged work already uses the budget, redirect design effort to that phase. A 20× faster path can leave only about 5% of the original time on unchanged work to reach 10× overall, even before paying for failed attempts.

Use the same yielding implementation for blocking and progressive imports. Yield between bounded batches, keep temporary arrays local to the current job and discard them on cancellation. Use the current memory guards and 1 GiB system reserve. Avoid dense vertex-by-boundary arrays. A fine sweep takes work linear in the number of directed pavement edges. Include graph setup, distance propagation, correction and fallback in timings. Version the surface policy in both owner and standalone task signatures before enabling any new output in Update.

## First experiment and decision criteria

1. **Establish the baseline.** Freeze identical source and implementation fingerprints, test modules, Blender version, resolution, terrain, material, thread and scheduling settings for both sides, with only the intended candidate change. Archive a clean reference per case. The saved Beijing run used implementation fingerprint `6add049c9a46c1457de677700889bed561014ff030b0fdd8a88e52d830ea58c1`. Its integrated junction modules were loaded for the test. A Git commit alone does not identify that runtime.
2. **Measure before changing the algorithm.** Split planning, XY attempts, boundary preparation, field evaluation, source guides, slope projection, drainage, publication, grass and remaining assembly. Use the same input immediately before XY construction for end-to-end replay, and the same pre-height layout for the isolated roller comparison. Never feed an already corrected final mesh to one side as its starting point.
3. **Check invariants.** Include tilted planes, straight full and half crowns, unequal rises, skewed quads, opposing gradients, a flat-bottomed basin, a low protected interior, a narrow gap across an island and a float32-sensitive entrance. Check the six fixture families, the divided T and cross that showed ditches and bumps, and translated, rotated, refined and slightly edited variants.
4. **Exercise different costs.** Start with Beijing 553, 794, 122, 185, 912, 856, 1145, 1014, 784 and 1229 plus ordinary layouts and direct-band controls. Include Bergamo 483, 821, 995 and 1673. Record an unavailable XY layout separately. A height method cannot repair a missing or invalid quad layout. IDs select diagnostics only.
5. **Compare appearance.** Compare corresponding physical positions, profiles, heights, slope changes, smooth normals, seams, UVs and terrain contacts. Report area-weighted percentiles and maxima, per entrance and per junction. Plot the incoming crown and both wheel paths through the join. Inspect side, top and grazing views at exaggerations 1 and 10 with neutral shading and textured asphalt. A shallow visible dip can drain correctly and still fail. Require unchanged protected geometry and the [visual checks](STREETS_PERFORMANCE_PLAN.md) before adoption.
6. **Qualify complete runs.** Compare paired fresh imports with alternating order and report medians, variability, peak memory, longest callback, first preview and fallback time. Require the same supported coverage, stored mesh audit, progressive and blocking output parity, cancellation cleanup, Update and restoration. Keep elevated roads explicitly out of scope. Use a successful matched reference for speed ratios. A failed or partial Bergamo import is an open coverage issue and cannot serve as a successful timing baseline.

The first decision is whether the roller saves enough height work while preserving the original appearance. The release decision depends on both complete clocks and the quality gates. Report measured gains even if they fall below the target.

## Prototype checkpoint, 14 December 2026

The [numerical prototype](../way/street_network/python_backend/virtual_roller.py) is opt-in through the [comparison harness](../tests/profile_street_roller.py). No provider imports it during normal Import or Update. The solver works on a copy of the pre-height layout. The experiment does not authorize publishing a trial mesh.

The first version uses the fine graph, mean value weights, full and half crown curvature at supported ports, one-sided first-row estimates, hard source targets, local correction and protected drainage. The initializer continues a rim gradient from the nearest reachable rim along the pavement graph and saturates its rise with the same bounded hyperbolic tangent used by the reference field. Copying the nearest height alone put the interior of the short pair as much as 71.9 mm below the reference at ten sweeps. The gradient initializer reduced the maximum difference to 8.37 mm.

The radial correction targets 97% of the movable gradient radius to leave room for neighboring changes and float32 rounding. The final physical and stored slope limits stay unchanged. A stored slope violation rejects the experiment. The prototype does not implement the optional coarse system, a full publication retry, a new ownership planner or automatic production dispatch.

### Reproduce the numerical comparison

From the checkout's `tests` folder, run with Python and NumPy.

```text
python -B -m unittest -v test_python_street_virtual_roller
python -B profile_street_roller.py
python -B profile_street_roller.py --network PATH_TO_ONE_NETWORK.json --site OWNER_ID
```

The last form takes a single serialized solver Network. It rebuilds the selected task's prerequisites using the checkout being tested. Record its revision and any test modules separately. A direct-band or non-owning task has no general chart to compare. Pass a prepared context to `replay(context, site)` to measure a single physical owner without its prerequisites.

Each row reports reference timings in seconds and separate 5, 10 and 20 sweep experiments. Compare only common phases. The trial starts from the reference chart, so its duration excludes planning, failed chart attempts, XY layout, final product assembly and Blender publication. The height differences use matching vertices and the angle differences use physical bilinear face-corner normals. They are diagnostics, not area-weighted visual acceptance. A changed planar mesh is reported as incomparable. A rejected candidate earns no speedup.

### Findings

| Fixture | Maximum difference, 5 sweeps | 10 sweeps | 20 sweeps |
|---|---:|---:|---:|
| Short junction pair | 7.90 mm | 8.37 mm | 9.43 mm |
| Divided compound cross | 5.78 mm | 6.13 mm | 7.39 mm |
| Unequal crowns | 6.96 mm | 6.62 mm | 6.40 mm |
| Short pair at +12.5 m | 7.90 mm | 8.37 mm | 9.43 mm |

On a separately captured Beijing 553 layout with 5,463 quads, the five-sweep candidate exhausted the correction budget. Ten and twenty sweeps passed the prototype checks but differed from the reference by 21.80 and 19.67 mm respectively, with maximum corner normal changes of 5.91° and 5.75°. This is insufficient evidence of visual equivalence. Keep the existing solver. A separate 784 capture paired with a different archived context failed the original Path ownership check before height comparison. Do not mix captures or relax that check.

### Where time went in the numerical replays

These are single diagnostic runs from older 1,072-Section Beijing inputs with the integrated junction test modules. They start after planning, and some ran alongside other numerical work. Use them to identify mechanisms, not as current full-city speed measurements. The original timing grouped grading with layout. The current harness splits out the two iterative grading routines. Sum the layout and relevant grading intervals when comparing versions.

| Physical owner | Published pavement quads in replay | Active task time | Layout stage | Layout share |
|---|---:|---:|---:|---:|
| 912 | 3,776 | 71.53 s | 65.66 s | 91.8% |
| 794 | 7,225 | 323.79 s | 291.29 s | 90.0% |
| 122 | 23,111 | 267.06 s | 115.93 s | 43.4% |

The three layouts together took 472.88 of 662.38 seconds. Even eliminating every other operation would give only **1.40×** on these three tasks together. The saved city has 9,279 pavement quads at 912, so its replay is a different geometry revision. The archived full 553 owner failed the reference source curb condition and is excluded from the timing totals. Its separate pre-height chart comparison above remains useful.

The additional function profile on 912 recorded 80,439 calls to `QuadEnergy.evaluate`, 9,735 to `QuadGradient.evaluate` and 78,633 to `QuadShapeCorrection.evaluate`. The two iterative fitting routines spent roughly 66 and 23 seconds respectively under profiling. Those figures include profiler overhead. All three roller trials on 912 exhausted the correction budget, with 16, 14 and 15 corner violations remaining. The normal reference solver is still needed.

Owner 122 has a different cost distribution. Source-body preparation consumed 69.35 s over three calls, boundary field evaluation 32.39 s and slope projection 24.50 s. The current prototype still needs the source-body proofs. Do not count this entire time as removable by faster smoothing.

**Next decision.** Prioritize reducing repeated planar fitting and failed layout attempts while maintaining the fixed rim, direct quads, curve sampling, hole ownership and existing quality guards. Separate unchanged work from invalidated source proofs on 122. Identify which proposals can be rejected cheaply before optimizing them. Run matched pre-layout and pre-height captures from one current revision before claiming a speedup. Defer a coarse height solver until the measured costs justify it.
