# R1-1: reusing outer-layer fits by stencil pattern

Status (2026-12-16): implemented in patch 0009 (`ghost.outer_fit_patterns`, default 1), option A; dictionary limit in 0013 (section 7). Checked bitwise at np = 1 and 8 on the Threadripper (section 6) and at np = 96 on the cluster (with 0014). Section 8 (patch 0020): Bubble-wall, where the patterns hardly repeat. Section 9 (R1-1b, patch 0024, 2026-12-22): faster weighted sums and lighter new-pattern fits, bitwise identical. Line numbers in sections 1–2 refer to the baseline snapshot `384edbf`.

## 1. What the outer-layer fits are

The ghost-fluid method needs velocities on both sides of an interface. In the cells on the far side (inside the bubble, outside the drop), the velocity is not solved for, but the stencils that read velocities near the interface (the level-set advection in its tube, the advection terms) reach several cells across it. So the code fills a band of `LAYERS` = 6 layers of non-fluid cells beyond the cut cells with extrapolated velocities.

- **Layer 0** sits next to the fluid and cut cells; layer L sits next to layer L − 1. `GhostCellIdentification` labels the layers in `pmask` (fluid and cut cells 1–20, layer L cells 100 + L).
- **For one layer-L cell**, the code takes every cell in the 7 × 7 × 7 box around it (`stencil` = 3) whose value is already known: fluid and cut cells, plus cells of layers 0 … L − 1 (pmask 1–20 for layer 0, 1 … 99 + L for layer L; `ghostVelocity::inOuterLayerStencil`). These are the N stencil cells, N ≤ 342.
- **It fits one quadratic velocity field to their u, v, w values by least squares** (`ghostVelocity::LS_Third_Order`, `ghostVelocity.cpp:1596`).
  - u and v each have 10 coefficients (1, x, y, z, x², xy, y², xz, yz, z²).
  - w has 6 coefficients of its own (1, x, y, x², xy, y²). Its z-dependence is taken from the u and v coefficients so that the fitted field is divergence-free: ∂w/∂z = −(∂u/∂x + ∂v/∂y).
  - That makes 26 unknowns and 3N equations (u, v and w at each stencil cell). Positions are offsets from the cell centre in units of dx, so they are small integers on these grids. The least-squares row weights are all 1 (`exp_ = 0` in `computeLSQWeights`).
- **The ghost velocity is the fitted field at the cell centre**, that is, the three constant coefficients (u: coefficient 0, v: 10, w: 20).
- **The layers are filled in order**, with a halo exchange between layers (`stencil` ghost cells deep), because layer L uses the layer L − 1 values just computed.

**How the solve works.** The u and v blocks share one 10-column matrix (the Vandermonde of the offsets). The code first reduces them with a QR factorization of that N × 10 matrix (`reduceSharedVandermondeUV`, `ghost.reduce_uv = 1`). It then solves the reduced least-squares problem, of (2·min(N, 10) + N) rows × 26 columns, with a second QR factorization (`leastSquares`).

**The fit weights.** The fitted coefficients are a fixed linear function of the stencil data. So each of the 3 ghost values is a weighted sum of the 3N stencil values:

  u_ghost = Σᵢ (w_uu,i · uᵢ + w_uv,i · vᵢ + w_uw,i · wᵢ), and the same for v_ghost and w_ghost.

That is 3 outputs × 3 inputs × N = **9N fit weights per cell**. u_ghost depends on v and w data too, because of the divergence-free coupling. The weights depend only on the matrix, never on the velocities. They are computed in closed form from the two QR factorizations (`leastSquares::coeffWeights` plus the Vandermonde reflectors) and applied by `ghostVelocity::applyCachedFit`.

## 2. What is stored and what is recomputed

A "geometry" lasts from one interface move to the next: 2 per time step (one per RK stage). Within a geometry the fits are evaluated in several passes: the first after the move, then in the prediction, correction, post-correction and RK stage-2 phases.

| | today (A4 cache, `ghost.outer_fit_cache = 1`) | R1-1, option A (chosen) | R1-1, option B (not chosen) |
|---|---|---|---|
| **Stored** | per cell: the N stencil cells and the 9N fit weights; discarded at every interface move | per pattern (dictionary on each rank, kept across moves): the 9N fit weights and the N stencil offsets; per cell: which pattern it has | as A, plus per pattern the two QR factorizations (N × 10 Vandermonde reflectors and the reduced (2k + N) × 26 factorization) |
| **First pass after a move, every cell** | stencil search (342 mask tests), offsets, matrix (3N × 26), both QR factorizations, solve, closed-form weights; the cell value comes from the direct solve at np = 1 and from the weights at np > 1 | pattern from the masks (342 tests, no arithmetic) and a dictionary lookup | as A |
| **…cell with a known pattern** | (no such shortcut) | no fit at all: gather the 3N stencil velocities, 9N multiply-adds | build the right-hand side, apply the stored reflectors, back-substitute with the stored QR: the same operations as today's direct solve |
| **…cell with a new pattern** | (every cell is new) | the full fit once; weights stored under the pattern; the value from the weights | the full fit once; factorizations and weights stored; the value from the direct solve |
| **Later passes, every cell** | gather the 3N velocities, 9N multiply-adds | same | same |
| **Layer order and exchanges** | layer by layer, exchange between layers | same | same |
| **Bitwise against** | — | np > 1: the existing baselines; np = 1: a new baseline with `ghost.outer_fit_distribute = 1`, which makes the first pass use the weights as np > 1 already does | every existing baseline, np = 1 included |
| **Memory** | 84N bytes per cell (about 12 KB at N ≈ 150), for every layer cell | 84N bytes per pattern (weights and offsets); per cell one cache entry pointing to its pattern (about 64 bytes) | about 5 times A's dictionary |

**Why it is bitwise.** Two cells with the same pattern give the solver exactly the same input numbers: the same offsets in the same order, the same row weights (1), the same matrix. They therefore produce the same weights, operation by operation. Applying weights to data is the operation every np > 1 run already uses in every pass, and every run uses it in later passes. A cell that reuses a pattern's weights gets exactly the value it would have got from its own freshly computed weights.

**What makes the offsets exact.** An offset is (x_neighbour − x_cell) / dx, with x = prob_lo + dx·(i + ½). It is an exact small integer when dx is a power of two and prob_lo is a multiple of dx/2: true for Bubble-Drop (512³: dx = 1/32, and 1/64 on the fine level; 64³: 1/4 and 1/8) and Bubble-wall (dx = 1 on the base level, halved per level). The implementation checks this per level (`incFSI::outerFitOffsetsExact`) and falls back to the old path where it does not hold.

## 3. Expected gain

From the counting mode (patch 0007), local 48³ run, np = 1, first 5 geometries: 125,056 layer cells per geometry, 28,040 distinct patterns in the first geometry, then 0, 0, 0 and 520 new patterns. With the dictionary, the full fits per geometry drop from 125,056 to 28,040 at the start and to a few hundred afterwards, for as long as that rate holds over a longer run. The real `drop-small` and `drop-medium` counts will come from runs with `ghost.outer_fit_pattern_stats = 1`.

What remains per cell in the first pass is the pattern test (342 mask reads) and one weighted sum. The first pass of the outer layers was 49.6 % of the single-rank run (435 s at 117 µs per fit).

## 4. Implementation (patch 0009)

- **Switch:** `ghost.outer_fit_patterns` (default 1). It takes effect only with the A4 cache on (`ghost.outer_fit_cache = 1`, third order) and only on levels where `incFSI::outerFitOffsetsExact` holds. Elsewhere, and with 0, the code takes exactly the path it took before.
- **New geometry** (`incFSI::assignOuterFitPatterns`, called where the A4 cache starts a new geometry): for every layer cell, the pattern bits are built from the masks with the rule of `setOuterLayerData`, in the bit order `distributeOuterFitWeights` uses, and looked up in `outer_fit_patterns_`. That map is per rank, keyed by the pattern bits, and kept for the whole run. A new pattern gets its weights the way a helper rank of the distribution computes them: a label box with the pattern, zero velocities, `setOuterLayerData` + `fillOuterLayerVelocityWithWeights`. Its offsets are stored next to the weights. The cell's cache entry then points to the pattern.
- **Every pass** applies the weights with `ghostVelocity::applyCachedFitOffsets`: the same products, summed in the same order, as `applyCachedFit` and the remote evaluation. Same-layer cells are never in each other's stencils, so evaluating a layer cell by cell on the owner gives the same values as the remote path, which reads all of a layer's inputs first.
- **np > 1:** the distribution and the remote evaluation are skipped when patterns are on. Each rank computes the fits of its own new patterns: all of them in the first geometry, then a few per geometry. No communication is added.
- **Dictionary size:** not capped in 0009; the counting mode reports it (`its dictionary` in the log line). Since 0013 it is limited (section 7).

## 5. Local checks (patch 0009)

32³ variant of `drop-small` (blocking factor 16, max grid size 16; dx = 1/2 and 1/4, so offsets exact), 4 steps with a regrid at step 4, against the 0008 build:

| run | checkpoints | `Data.dat` | per step: 0008 → 0009 | total |
|---|---|---|---|---|
| np = 1, option A inputs | identical | identical | 22.4 s → 10.3 s | 101 s → 49 s |
| np = 2, default inputs | identical | identical | 12.8 s → 6.1 s | 57 s → 28 s |

- **Patterns at 32³:** 54,296 layer cells in the first geometry with 20,724 distinct patterns. Over 9 geometries (4 steps plus the start): 20,780 fits in all, against 488,000 without the dictionary.
- **Peak memory** (np = 1): 2.56 GB → 2.07 GB.
- **Fallback:** at 48³ (dx = 1/3, offsets not exact) the guard keeps the old path, and the results are identical to 0008.
- **The counting mode** on or off gives identical results.

## 6. Your checks and profiles (Threadripper, 2026-12-11)

**Results.**
- **np = 1** (`small-np1-p0009`, option A inputs) against `small-np1-A-a`: both checkpoints and `Data.dat` identical byte for byte.
- **np = 8** (`small-np8-p0009`) against `post0708np8_temp`: data identical in both checkpoints (only the order of the FABs in the files differs), `Data.dat` identical.

**np = 1, 496 s.** Phases from the profile, against the baseline profile (877 s, `docs/baseline-profiles.md`):

| phase (inclusive) | baseline | 0009 |
|---|---|---|
| Outer-layer fits, first pass after each move | 435 s | 10.3 s |
| — of which reading patterns and computing new ones (`assignOuterFitPatterns`; 4,952 new patterns over 16 moves) | — | 5.8 s |
| Cut-cell velocity fits, first pass | 149 s | 179.6 s |
| Pressure Poisson step (`R_correction`) | 74.5 s | 81.7 s |
| Level set (`MI_levelset`) | 48 s | 52.5 s |
| Cut-cell pressure fits, first pass (`FillInGhostCLS` in `MoveInterface`) | 28 s | 31.6 s |

- The first geometry, before the time loop, computed 38,570 patterns in 6.2 s.
- **The totals are not comparable across days.** The phases 0009 does not touch ran 10–20 % slower than in the baseline run, and the baseline run was itself about 1.9 times slower than the re-check of 2026-12-10 (469 s, same results). Run at the speed of that re-check, 0009 would take roughly 265 s at np = 1. The likely cause is two runs sharing one core (OpenMPI pins runs of 1 or 2 ranks to core 0); `PROGRESS.md` has the open item. Phases within one profile compare safely.

**np = 8, 113.8 s** (177 s for the np = 8 baseline):

| item | time per rank | share |
|---|---|---|
| Cut-cell fits: weights computed by all ranks (`distributeCutFitWeights`) plus evaluation on helper ranks (`remoteEvalCutFits`) | 30.8 + 11.6 s | 37 % |
| Modal analysis on one rank while the others wait (`SpHModalAnalysis`, maximum) | 25.5 s | 22 % |
| Pressure Poisson step (`AMGPressurePoisson`) | 17.8 s | 16 % |
| Outer-layer fits, all passes | 6.6 s | 6 % |

- The waiting for the modal analysis lands in `FillBoundary_finish` (minimum 1.1 s, average 13.3 s), the end-of-step time reduction (18.4 s on one rank) and the copy during regrid (maximum 6.3 s).

**Memory.** TinyProfiler's memory table counts only memory allocated through AMReX's arenas. `assignOuterFitPatterns` shows 87,044 allocations with a 9.6 KB peak: two small label boxes per new pattern. The dictionary itself (a `std::unordered_map`) does not appear. By a rough estimate (about 150 stencil cells per pattern, 84 bytes per stencil cell) it holds about 0.5 GB at np = 1 for 43,522 patterns.

**What is left.** The cut-cell fits are now the largest item at both rank counts (R1-3).

## 7. The dictionary kept growing (patch 0013)

A 60-step local run (32³, np = 1, option A inputs, counting mode on, memory log from 0011) showed that the dictionary does not settle:

- Most interface moves bring no new pattern or a few hundred, but now and then the set changes at once: +1,616 patterns at geometry 52, +10,488 at geometry 54, +15,168 at geometry 84. Each geometry uses about 21,000 distinct patterns, but the dictionary held 53,804 after 60 steps and would keep growing in a longer run.
- `VmRSS` grew with it: 2,012 MB after step 1, 2,524 MB after step 60. The jumps line up with the pattern jumps: +10,488 patterns, +136 MB, about 13 KB per pattern (84 N bytes at N ≈ 150, plus the map's own overhead).

**The limit.** Since 0013, a pattern not used in the latest `ghost.outer_fit_pattern_keep` assignments (default 8; one assignment per interface move per level) is dropped from the dictionary. If it returns, its weights are computed again by the same code from the same numbers, so results do not change. `ghost.outer_fit_pattern_keep = 0` keeps every pattern, as 0009 did. Only patterns of earlier assignments are dropped; every cache entry points to a pattern of the latest one. The counting mode reports the number dropped (`dropped` in the log line).

**Checks** (32³, against 0012 and 0011):

| run | results | dictionary at the end (largest) | fits computed | time for the pattern step |
|---|---|---|---|---|
| 60 steps, no limit (0011) | — | 53,804 (53,804) | 53,804 | 11.2 s |
| 60 steps, limit 8 (default) | identical | 21,980 (40,500) | 73,668 | 13.0 s |
| 60 steps, limit 1 | identical | 21,380 (21,668) | 74,916 | 13.2 s |
| 4 steps, np = 1 and np = 2, default | identical | | | |

- The extra fits cost about 2 s over 60 steps (0.4 % of the run).
- `VmRSS` after 60 steps: 2,318 MB with the limit, 2,524 MB without. It still rose from 2,010 MB: around a change of pattern set, the old and the new patterns are both held for a few moves (the largest dictionary, 40,500), and the C library keeps freed memory for reuse instead of returning it, so `VmRSS` stays at that high-water mark. A limit of 1 lowers the largest dictionary after each move, but during the move that brings the new patterns both sets still exist, so I kept 8 as the default: it is safer for runs where several levels call the fits in turn.

## 8. Bubble-wall: patterns that hardly repeat (patch 0020, 2026-12-16)

**Counts.** Local runs of `wall-small` (6 levels, 8 steps, np = 2, counting mode on; sums over the ranks):
- Each geometry has about 54,000 layer cells with about 19,000 distinct patterns, so one fit serves 2.8 cells on average.
- At the first move of every step (Runge–Kutta stage 1), 15,000–19,000 of those patterns are new. At the second move they are 0–4,600, because the corrected interface lies close to the predicted one. In `drop-small` a move brings a few hundred.
- Over the run that makes 155,797 fits for 17 geometries.
- **Why:** the bubble grows (`P_interface0 = 100` against 1 around it). At every step the interface crosses cells somewhere in almost every layer cell's 7 × 7 × 7 neighbourhood. In the drop the interface moves little within a step, so most neighbourhoods stay as they were.

**Cost.** On the Threadripper at np = 1 the pattern step (`assignOuterFitPatterns`) takes 11.7 s, 9.7 % of the run, against 5.8 s (3.2 %) in `drop-small`. Local timers put 88 % of it in computing new fits (8.8 of 10.0 s); reading the patterns takes 1.0 s and keeping the dictionary the rest.

**One new fit** (local per-cell timers, 102 µs on Claude's machine):

| part | time |
|---|---|
| Factorization of the reduced system (`leastSquares::factor`) | 36 µs |
| Building the system, the QR that reduces the shared u and v columns, the weights | 46 µs |
| A velocity solve whose result the pattern path never uses (`getSolutionVec`) | 6 µs |
| The two scratch boxes and labels made for each pattern | 6 µs |
| Stencil setup (`setOuterLayerData`) and the rest | 8 µs |

- **The first two rows are the arithmetic that produces the stored weights.** As for the cut cells (`docs/r1-3-cut-cell-fits.md`, section 5), they cannot get cheaper without changing round-off.
- **About 12 % can go:** the unused solve and the scratch boxes. Results stay bitwise identical, because the weights do not depend on either. This is folded into R1-1b.

**The dictionary limit** (`ghost.outer_fit_pattern_keep`, section 7), 8 against 2. Local `wall-small` at np = 1; outputs compared bitwise:

| keep | peak `VmRSS` | `VmRSS` after it settles | fits over the run (np = 2) | output |
|---|---|---|---|---|
| 8 (default) | 4.92 GB | 4.29 GB | 155,797 | |
| 2 | 4.69 GB | 4.02 GB | 162,424 (+4 %) | identical |

- **Keeping 2 saves about 0.25 GB at np = 1** in the wall, roughly 4 KB per pattern no longer held. It costs 4 % more fits, about 0.5 s on the Threadripper.
- **In the drop the limit barely matters:** section 7 found limits of 1 and 8 within 2 % of each other in fits.
- **The default stays 8 until you decide.**

**Load balance.** Since 0009 each rank reads the patterns of its own cells and computes its own new fits, with no communication (section 4).
- **In the drop that costs little,** with a few hundred new patterns per move.
- **In the wall the new fits land on the ranks that hold the interface:**
  - np = 8: pattern step 1.5 s on average, 2.4 s on the slowest rank;
  - np = 96 (`wall-medium`): pattern step 0 to 4.4 s per rank, weighted sums 0.005 to 5.4 s per rank, with the other ranks waiting.
- **0008 spread the fits over all ranks.** A rank with new patterns could hand them to helper ranks in the same way. The weights do not depend on which rank computes them, so results would stay bitwise identical. Recorded as R2-11b in `PROGRESS.md`.

## 9. R1-1b: faster weighted sums, lighter new-pattern fits (2026-12-22)

Status: patch 0024, sent together with 0023 (the records of your 0022 runs), with its build fix in 0025. Your Threadripper runs of 0025 (2026-12-22) are in section 9.7, recorded in 0026; the cluster runs follow after R1-9 (your plan).

### 9.1 What the weighted sums cost

Instrumented build of the 0022 code, local 32³ drop, np = 1, 4 steps (29 passes × 6 layers):

- **1,573,232 cell evaluations,** with 148.4 stencil cells on average. One evaluation is 9 × 148 = 1,336 multiply-adds and reads 10.7 kB of weights.
- **2.4 µs per cell, 3.7 s in all,** 12 % of the run.
- **Almost every cell has a pattern of its own within a pass:** a layer pass had 9,042 cells and 8,519 distinct patterns. So a pass reads about 97 MB of weights, once each, from a dictionary of more than 250 MB, far larger than the processor's caches. Sorting the cells by pattern would gain nothing.
- **None of the weights is exactly zero** (all 20,780 fits of the run), so no product can be skipped without changing a sum.
- **The old loop** (`applyCachedFitOffsets`) went over the stencil three times, once per output, and computed each stencil cell's address from its 3-D offset (an `IntVect` sum and the `Array4` index arithmetic), three times per cell. A stand-alone test of the same access pattern took about 2.3 µs per cell with that loop and 1.1–1.3 µs with the new one.

### 9.2 What changed

1. **The weighted sums** (`ghostVelocity::applyCachedFitPattern`):
   - One pass over the stencil computes all three outputs.
   - A pattern stores its stencil cells as 16-bit indices into the 7 × 7 × 7 block around the cell (2 bytes per cell instead of a 12-byte offset). Each box computes once a table of the 343 block offsets in its velocity array (`outerFitOffsetTable`), so a stencil cell's address is one table lookup.
   - A pattern stores its weights point by point, the 9 weights of a stencil cell side by side, so a cell's weights are read as one contiguous stream.
   - While one cell is summed, the processor is told to start loading the next cell's weights (`__builtin_prefetch`, a hint with no effect on any value; left out by compilers other than GCC and Clang).
2. **The fit of a new pattern** (`ghostVelocity::outerLayerPatternWeights`):
   - The stencil comes straight from the pattern bits. Until 0022 it went through a label box and a velocity box of zeros, made for every new pattern.
   - Only the weights are computed. Until 0022 the fit also built the right-hand side from the zero velocities, reduced it, solved, and wrote a ghost value into the zero box, all thrown away (`LS_Third_Order` with `weightsOnly`, `reduceSharedVandermondeUV` with `rhs = false`).
3. **Reading the patterns** from the masks goes row by row along x, without a branch per cell.

The per-cell path of the A4 cache (`applyCachedFit`, used where the offsets are not exact or with `ghost.outer_fit_patterns = 0`) and the remote evaluation keep their old loops: neither test case uses them by default.

### 9.3 Why the results are bitwise identical

- **Each output is the same sum:** s = s + ((w_u·u + w_v·v) + w_w·w) over the stencil cells i = 0, 1, …, N − 1, the same products added in the same order as in `applyCachedFit`. The build has no `-march`, so there are no fused multiply-adds, and every product and sum is rounded as before.
- **The order of the three outputs does not matter:** the cell is not in its own stencil, and cells of the same layer are never in each other's stencils.
- **The weights depend only on the stencil geometry:** the matrix, its two QR factorizations and the closed-form weights are computed by the same code from the same numbers. The right-hand side, its reduction and the solve never entered them.
- **The geometry is the same arithmetic:** the offsets and row weights now come from `LSQGeometry`, the part of `LSQParameters` without the velocities, which `LSQParameters` itself calls.

### 9.4 Checks (local, against 0022)

| case | compared with | result |
|---|---|---|
| 32³ drop, np = 1 and 2 | the 0022 runs of the R1-8 checks | identical (checkpoints, `Data.dat`, modes files) |
| `wall-small` with 5 levels, np = 1 and 2 | the 0022 runs of the R1-8 checks | identical |
| 32³ drop, np = 1, `ghost.outer_fit_pattern_keep = 1` (dropped patterns computed again) | 0022 with the same setting | identical |
| 32³ drop, np = 1 and 2, `ghost.outer_fit_patterns = 0` (the per-cell path, with distribution and remote evaluation at np = 2) | 0022 with the same setting | identical |

The changed files compile without warnings of their own, also with `AMREX_DEBUG` (which adds a bounds check of the stencil block). 0024 read `Array4`'s stride members, which AMReX 26.02 and later no longer have, and did not compile on your machine; 0025 reads the strides from element addresses and compiles against AMReX 24.11 and 26.04, with identical output. GCC 13 here prints one warning from inside Eigen for `ghostVelocity.cpp`; the 0022 file prints it too.

### 9.5 Time and memory (local, np = 1, two back-to-back pairs)

| | 32³ drop, 0022 | 32³ drop, R1-1b | `wall-small` (5 levels), 0022 | `wall-small`, R1-1b |
|---|---|---|---|---|
| weighted sums (`FIVC_layer_work`) | 4.08 / 3.89 s | 2.97 / 2.41 s (−33 %) | 1.02 / 0.95 s | 0.72 / 0.59 s (−33 %) |
| pattern step (`assignOuterFitPatterns`) | 2.34 / 2.29 s | 2.02 / 1.93 s (−15 %) | 2.56 / 2.57 s | 2.18 / 2.11 s (−16 %) |
| whole run | 34.2 / 31.1 s | 32.4 / 29.0 s (−6 %) | 53.9 / 49.9 s | 53.4 / 47.5 s (−3 %) |
| peak memory (`/usr/bin/time`) | 1,645 MB | 1,616 MB | 2,170 MB | 2,144 MB |

- **The sums stay limited by memory speed:** each pass still reads every cell's 10.7 kB of weights once. The gain is the integer work and the repeated velocity reads that are gone.
- **A pattern takes 74N bytes instead of 84N:** about 30 MB less at the 32³ drop's 20,700 patterns.
- **The new fits keep their arithmetic** (two QR factorizations and the weights, about 80 µs each here). That part can only get cheaper with different round-off (section 8).

### 9.6 What it may give on your machines

A guess from your 0022 profiles and the local fractions above (−32 to −38 % of the sums, −15 % of the pattern step): about 6–7 s of the 175 s `drop-small` run at np = 1 (3–4 %), about 3–3.5 s of the 118 s `wall-small` run (3 %), and 3 % at np = 8 in both. The sums depend on memory speed, which differs between machines, and my estimate for R1-8 was too high by more than half; your runs will tell.

### 9.7 Your runs of 0025 (Threadripper, 2026-12-22)

`drop-small` and `wall-small` at np = 1 and 8, against your 0022 runs. The cluster runs come after R1-9 (your plan, 2026-12-22).

- **Output identical** in all four cases (checkpoints, `Data.dat`, and the modes files of the drop); at np = 8 only the order of the FABs in the checkpoint files differs.
- **Time** (slowest rank; the GMRES solve, untouched, agrees within 0.7 % in each pair, so the totals compare):

| | weighted sums (`FIVC_layer_work`) | pattern step (`assignOuterFitPatterns`) | outer layers in all (`FillInVelocityComponents()_outerlayers`) | whole run |
|---|---|---|---|---|
| `drop-small`, np = 1 | 16.09 → 8.90 s (−45 %) | 5.78 → 4.56 s (−21 %) | 18.49 → 11.38 s | 175.3 → 166.8 s (−4.8 %) |
| `drop-small`, np = 8 | 3.73 → 3.17 s | 0.76 → 0.60 s | 4.89 → 4.47 s | 41.75 → 41.07 s (−1.6 %) |
| `wall-small`, np = 1 | 4.45 → 2.31 s (−48 %) | 11.67 → 9.95 s (−15 %) | 5.46 → 3.31 s | 118.3 → 112.9 s (−4.6 %) |
| `wall-small`, np = 8 | 1.61 → 1.17 s | 2.45 → 2.05 s | 3.84 → 3.21 s | 34.77 → 33.40 s (−3.9 %) |

- **More than my guess of section 9.6** (6–7 s and 3–3.5 s at np = 1): the sums gained 45–48 % on your machine against 33 % here, so the one-pass loop suits your machine's processor and memory better than mine.
- **At np = 8 the wall gained more than its own sums:** the ranks with interface work finish earlier, so the others wait less at the halo exchanges (`FillBoundary_finish` 4.36 → 3.67 s on the slowest rank).
- **Peak memory** (`VmHWM`): drop np = 1 5,844 → 5,794 MB, np = 8 796–819 → 786–811 MB; wall np = 1 4,954 → 4,878 MB, np = 8 567–785 → 564–765 MB. AMReX's arrays (`Fab`) are unchanged; the saving is the patterns' smaller storage (74N instead of 84N bytes).
