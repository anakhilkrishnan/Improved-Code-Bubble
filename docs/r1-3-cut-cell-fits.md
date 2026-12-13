# R1-3: cut-cell fit passes

Status (2026-12-13):
- **Part a** (bitwise identical): patch 0012, checked by you at np = 1 and 8.
- **Part b** (your decision of 2026-12-11): patch 0014, a cache of factorizations.
  - The default is now `ghost.cut_fit_cache = 2`; its results are bitwise identical to `ghost.cut_fit_cache = 0`.
  - Checked locally (section 7) and by you at np = 1, 8 and 96, with profiles (section 8).

## 1. What the cut-cell fits are

A cut cell is a cell next to the interface whose ghost values are filled by a fit that also uses the interface itself. Each cut cell has two fits per pass:

- **Velocity** (`ghostVelocity::shearFree_Vel_Third_Order`): a divergence-free quadratic velocity field (26 unknowns, as for the outer layers) fitted by least squares to the N fluid cells of its 7 × 7 × 7 box, under 2 constraints per interface intercept (shear-free condition, `p` = 2 × intercepts rows). The u and v blocks are first reduced with a QR factorization of the N × 10 Vandermonde matrix V (`reduceSharedVandermondeUV`), then the constrained problem is solved with a QR factorization of the reduced (2k + N + p) × 26 matrix (`constraintLeastSquares`). The outputs are the ghost velocity and, per intercept, the tangential components and the normal stress.
- **Pressure** (`ghostPressure::CLS`): a quadratic pressure (10 unknowns) fitted to the N fluid cells under the Dirichlet interface values. Besides the ghost value it gives the interpolation weights that enter the Poisson matrix (`getWts`).

**Passes.** After each interface move the first pass assembles each fit, factors it, solves it directly for this pass, and also computes the weights of the solution on the data (the A6 cache for velocity, A5 for pressure, `ghost.cut_fit_cache = 1`). The later passes of the same geometry (prediction, post-correction, RK stage 2, pressure) apply the stored weights. At np > 1 the first-pass weights are computed by all ranks in balanced shares (`distributeCutFitWeights`) and the later passes are evaluated where the weights are kept (`remoteEvalCutFits`).

## 2. Where the time went

Single-rank profile after R1-1 (`drop-small`, 0009, 496 s; section 6 of the R1-1 note):

| per cut cell and interface move (39,310 cells per move) | time |
|---|---|
| velocity fit, first pass (`fillGhostVelocity`, inclusive) | 285 µs |
| — computing the cache weights (`coeffWeightsAll`) | 106 µs (shared with pressure, mostly velocity) |
| — QR factorizations (`constraintLeastSquares::factor`) | 79 µs (shared with pressure) |
| — everything else inside `shearFree_Vel_Third_Order` | 104 µs |
| pressure fit, first pass (`FillInGhostCLS` in `MoveInterface`) | 50 µs |

A local breakdown with extra timers (32³ variant, 2 steps, np = 1, 57,048 first-pass velocity fits) showed:

| part of the first-pass velocity fit | local time per fit |
|---|---|
| mapping the reduced weights back to the stencil data (two applications of Q_V to N × 26 blocks) | 46 µs |
| applying Q of the constrained QR to the weight matrix (inside `coeffWeightsAll`) | ~30 µs |
| QR of the constrained matrix | ~23 µs |
| structure check of the u/v blocks before the reduction | 4 µs |
| copies (the weights, the QR of V) | ~5 µs |
| **TinyProfiler itself**: regions inside the per-cell functions, about 1 µs per region call | **~8 % of the whole run** |

The last line was the surprise: the per-cell functions are called millions of times (20 million region calls in the 496 s run), and every TinyProfiler region costs about a microsecond. A run built without those regions took 23.75 s instead of 25.7 s, with identical results.

## 3. Part a: what patch 0012 changes (bitwise identical)

1. **Per-cell profiler regions are off by default.** The regions in `ghostVelocity`, `ghostPressure`, `constraintLeastSquares` and `leastSquares` now use `INCFSI_CELL_PROFILE` (`Src/Header/ProfileCells.H`), which is empty unless `INCFSI_PROFILE_CELLS` is 1. The regions around whole passes stay, so profiles still show `FillInVelocityComponents()_cutcells`, `FillInGhostCLS()`, `FIVC_layer_work`, the distribution and so on, but no longer `shearFree_Vel_Third_Order`, `factor`, `coeffWeightsAll` and the other per-cell rows. For an analysis build: `make ... CXXFLAGS="-O3 -std=c++17 -g -Wall -DFMM_ORDER=3 -DINCFSI_PROFILE_CELLS=1"`.
2. **Row weights without `pow`.** The least-squares row weight is `1 / pow(d² + 1, exp_)` with the constant `exp_ = 0`. `pow(x, 0)` is exactly 1 for every x, so the weight is exactly 1. The code now sets 1 when `exp_` is 0 and skips the distance (a square root) and the `pow` call, in the velocity and pressure fits.
3. **The u/v reduction** (`lsqReduce.H`) gets two options, used by the cut-cell velocity fit: it skips its structure check (the assembly writes exactly that structure on a zeroed matrix; debug builds still check it), and it factors V directly into the caller's QR object instead of copying the QR afterwards.
4. **The velocity cache weights.** `constraintLeastSquares::coeffWeights` computes the weights as `coeffWeightsAll` did, but skips the constraint part `Wd` (the velocity fit never used it) and leaves the result in its working matrix instead of copying it out. Q_V is then applied to the u and v blocks in place inside the stored weights, instead of in two separate N × 26 matrices that were copied in afterwards.
5. **The pressure cache weights** are copied once instead of twice.

**Why the results are the same bit for bit.**
- Items 1 and 2 change no arithmetic: profiler regions do not touch data, and a weight that was computed as exactly 1.0 is now set to 1.0.
- Items 3–5 do the same floating-point operations on the same numbers, in the same order; only copies, unused results and checks are dropped, and some results are written to a different place. The Eigen kernels involved there (matrix-vector products and rank-1 updates in the Householder steps, element-wise assignments) compute each entry the same way whatever the memory layout or alignment of the data. Eigen's reductions (dot products, norms, sums inside the triangular solves and the QR) can depend on the alignment of the data they read; none of the changes moves such data: the QR factorizations are still computed on fresh contiguous copies, and `R`, `Rbar`, `Q2T` are untouched.
- One caveat for later: this argument was checked against Eigen 3.4 with SSE2 vector instructions, which is what a build without `-march` uses (yours, today). An AVX build (`-march=native` or similar) uses wider kernels with extra half-width steps, and would need its own check.

## 4. Local checks (patch 0012)

Against the 0011 build (normal profiling AMReX), on the 32³ variant (4 steps with a regrid) and the 48³ variant (2 steps):

| run | checkpoints and `Data.dat` | total time: 0011 → 0012 | cut-cell velocity fits | cut-cell pressure fits |
|---|---|---|---|---|
| 32³, np = 1, option A inputs | identical | 42.7 → 38.0 s (−11 %) | 19.1 → 16.0 s (−17 %) | 4.83 → 3.16 s (−35 %) |
| 32³, np = 2, default inputs | identical | 26.7 → 23.8 s (−11 %) | distributed weights 10.1 → 8.8 s (−13 %) | 1.77 → 1.03 s (−42 %) |
| 32³, np = 1, `ghost.cut_fit_cache = 0`, 2 steps | identical | 26 → 22 s | | |
| 48³, np = 1, option A inputs, 2 steps | identical (against 0009) | 116 → 97 s | | |

The times were measured back to back on Claude's machine (nothing else running); the 48³ pair was not.

## 5. Part b, for your decision: cache the factorizations instead of the weights

**What is left after part a.** The first-pass velocity fit is now almost entirely arithmetic in the Householder steps: the two QR factorizations, the solve, and computing the weights. Computing the weights is about half of it: about 86 µs of the local first-pass fit, mostly the two applications of Q_V and the application of Q to the weight matrix. Under the bitwise rule these steps cannot be made cheaper: they are the arithmetic that produces the stored numbers.

**A measurement that matters.** With `ghost.cut_fit_cache = 0` (no weights; every pass refits directly), the 32³ run takes the same time as with the cache: 26 s and 26 s with 0011, 22 s and 23 s with 0012. A geometry has on average only 2.5 later passes, and computing the weights costs about as much as 2.5 direct refits.

**Memory.** The weights are also the largest memory user of the process. The same 2-step 32³ run with the memory log: `VmRSS` 2,032 MB with the cache, 893 MB with `ghost.cut_fit_cache = 0`, at the same speed (22 s both). The velocity weights take 3N × 26 numbers per cut cell (about 94 KB at N = 150), against 9N per outer-layer pattern. In your np = 8 memory log, most of the roughly 700 MB per rank outside AMReX's arrays is likely this cache.

**The option.** Keep, per cut cell, the factorizations of the first pass (the QR of V, the QR of the reduced matrix and the small constraint factors) instead of the weights. Every later pass then builds the right-hand side from the current velocities and repeats only the solve with the stored factors: no assembly, no new QR, no weights.
- **First pass:** the cost of today's first pass without the weights, about half.
- **Later passes:** a solve with stored factors, about 10–12 µs locally against 9 µs for today's weighted sum.
- **Expected effect (my estimate):** roughly −50 % of the cut-cell velocity time at np = 1, about −20 % of the whole single-rank run at `drop-small` size. Memory goes down too: the stored factors take about half the space of the weights.
- **Results:** the solve with stored factors does exactly what `ghost.cut_fit_cache = 0` does on every pass (same matrix, same factorization, same solve). So the results would be bitwise identical to today's code run with `ghost.cut_fit_cache = 0`, **not** to today's default. The difference between the two is round-off (the code's own check when the cache became the default: 6.0e-12 after 200 steps at np = 32, iterations identical).
- **np > 1:** the distribution and the remote evaluation stay as they are, except that helper ranks keep factors instead of weights and evaluate by a solve. The communication is the same.
- **Checking it:** new reference runs of the current code with `ghost.cut_fit_cache = 0` added to the inputs (np = 1 and 8 locally, np = 96 on the cluster); the new code must match them bit for bit.

The same idea would apply to the pressure fits, but they need the interpolation weights for the Poisson matrix anyway, so the gain there is small; I would leave them as they are.

## 6. Found on the way

`FIVC_layer_work`, the weighted sums of the outer-layer fits on every pass, is 7.9 % of the local 32³ run (6.5 % in your np = 1 profile). It is a gather loop: for every layer cell and stencil cell, the address in the velocity array is recomputed from the cell index. Precomputing each pattern's offsets as plain array offsets per box would keep the same products in the same order (bitwise identical). Added to `PROGRESS.md` as a follow-up of R1-1.

## 7. Part b: the factorization cache (patch 0014)

**Your decision (2026-12-11):** go ahead, with results bitwise identical to `ghost.cut_fit_cache = 0` instead of the old default.

**What changed.** `ghost.cut_fit_cache` now has three settings:

| setting | first pass after a move | later passes | results |
|---|---|---|---|
| 0 | assemble, factor, solve | assemble, factor, solve again | the reference |
| 1 (default before 0014) | assemble, factor, solve, compute the weights | weighted sum | round-off from 0 |
| **2 (default since 0014)** | assemble, factor, solve, **keep the factors** | **solve with the kept factors** | **bitwise identical to 0** |

- `ghost.cut_fit_cache = 0` turns off both caches, velocity (A6) and pressure (A5), so setting 2 keeps factors for both fits; otherwise it could not match 0.
- **Velocity** (`shearFree_Vel_Third_Order`): the QR of V from the u/v reduction and the constrained QR are kept in a `CutFitFactors` (`Src/ghostValueComputation/cutFitFactors.H`), owned by the cut cell's `InterceptData`. A later pass builds the right-hand side from the current velocities and calls `ghostVelocity::solveCutFitFactors`, which repeats the first pass's steps: copy the u and v parts, multiply by Q_V^T, form the reduced right-hand side, `getSolutionVec` with the zero constraint part.
- **Pressure** (`ghostPressure::CLS`, third order, Dirichlet): the constrained QR is kept. A later pass calls `ghostPressure::solveCutFitFactors` on [interface P; stencil P]. The interpolation weights for the Poisson matrix are computed once, on the first pass; every later pass of setting 0 computes the same numbers again from the same factors.
- **np > 1:** the distribution and the remote evaluation stay. A helper rank now keeps the factors (in `CutRemoteEntry`) and answers each pass's right-hand side with the same solve. With setting 2 the helpers always keep the factors (`ghost.cut_fit_remote = 0` is ignored with a message): there is no path to ship factors to the owners.
- `constraintLeastSquares` gets an empty constructor and `compute()`, so its factors can live inside a `CutFitFactors`; `getSolutionVec` became `const`.

**Why it is bitwise identical to setting 0.** A later pass does the same solve on the same factors: the factors are the very objects that solved the first pass, so their memory layout is unchanged, and the solve copies its right-hand sides into fresh vectors before any arithmetic, as the first pass does. The factorization of the same matrix gives the same numbers on every pass and on every rank, which is what setting 0 relies on as well.

**Local checks** (32³, 4 steps with a regrid, against the 0013 build; the 48³ variant 2 steps):

| run | compared with | result |
|---|---|---|
| np = 1, option A inputs, default (2) | 0013 with `ghost.cut_fit_cache = 0` | identical |
| np = 2, default inputs, default (2), distributed and remote | 0013 with `ghost.cut_fit_cache = 0` (no distribution) | identical |
| np = 1, `ghost.cut_fit_cache = 0` | 0013 with `ghost.cut_fit_cache = 0` | identical |
| np = 1 and np = 2, `ghost.cut_fit_cache = 1` | 0013 default | identical |
| 48³, np = 1, option A inputs, default (2) | 0013 with `ghost.cut_fit_cache = 0` | identical |
| np = 1, setting 2 | setting 1 | different, at round-off (pressure 4.4e-16), as expected |

**Time** (32³, 4 steps, same session, back to back):

| | setting 1 | setting 2 | setting 0 |
|---|---|---|---|
| np = 1, whole run | 38.6 s | **31.6 s (−18 %)** | 40.3 s |
| — cut-cell velocity fits | 16.0 s | **9.3 s (−42 %)** | 15.9 s |
| — cut-cell pressure fits | 3.2 s | 2.9 s | 4.9 s |
| np = 2, whole run | 22.9 s | **21.3 s (−7 %)** | 21.7 s |
| — first-pass factors or weights, computed by all ranks | 8.6 s | 4.3 s | — |
| — remote evaluation of later passes | 2.6 s | 4.3 s | — |

At np = 2 the gain is smaller: the first pass is spread over the ranks and halves, but each later-pass evaluation is a solve instead of a weighted sum, about twice the arithmetic here. In your np = 8 profile the weighted sums took about 2.5 times their single-rank cost per cell (my estimate from the two profiles), which suggests they are limited by memory bandwidth there (each pass streams about 100 KB of weights per cut cell). A solve reads about two thirds as much, so np = 8 may come out better or worse than this local np = 2 run; your np = 8 run will tell. Setting 1 stays available.

**Memory** (32³, 2 steps, np = 1, `VmRSS` after step 2): setting 1 2,032 MB; **setting 2 1,652 MB**; setting 0 893 MB. The factors take about two thirds of the weights' space (not half, as estimated in section 5: each also keeps a 26 × 26 triangular matrix and the constraint factors). At your `drop-small` np = 1 size this is roughly −1.4 GB.

## 8. Your checks and profiles (Threadripper, 2026-12-11 and 2026-12-13)

**Checks.** All of them came out identical:
- **0012 with 0013** (2026-12-11): np = 1 and np = 8, against `small-np1-p0009` and `small-np8-p0009`.
- **0014, default against `ghost.cut_fit_cache=0`** (`p0014` against `p0014-c0`): np = 1 and np = 8.
- **0014 with `ghost.cut_fit_cache=1` against 0013** (`p0014-c1` against `p0013`): np = 1 and np = 8.
- **The "different inputs files" warning** of `compare_runs.sh` is expected for these pairs: the extra setting is appended to each run's copy of the inputs.
- **The `p0014` runs are the new reference runs** at np = 1 and np = 8.

**0011/0013 profiles (2026-12-11).**
- **np = 8.** The yardstick regions of `docs/round1-results.md` (section 3) agree to within 1 % between the 0011 and 0013 runs, so the two compare directly. Whole run 67.5 s → 65.3 s (−3.4 %):
  - distributed first pass 13.6 → 12.6 s;
  - remote evaluation 9.1 → 8.7 s;
  - pressure fits 2.7 → 2.1 s (−23 %).
- **np = 1, 230 s.** The 0009 run (496 s) ran 1.85 times slower by the yardstick. Scaled to the same speed, part a took about a quarter off both the cut-cell velocity first pass (179.6 s → 71.2 s, unscaled) and the cut-cell pressure first pass (31.6 s → 12.9 s, unscaled).

**0013 → 0014 profiles (2026-12-13).** The yardstick agrees to within 1 % at both rank counts, so these compare directly.

np = 1: **230.3 s → 193.0 s (−16 %)**.

| cut-cell fits | 0013 | 0014 |
|---|---|---|
| velocity, first pass after each move | 71.2 s | **30.3 s** |
| velocity, later passes (prediction, post-correction, RK stage 2) | 8.3 s | 14.8 s |
| pressure, first pass | 12.9 s | **8.9 s** |
| pressure, later passes | 2.2 s | 4.5 s |

As at 32³, the first pass costs less than half of what it did. A later pass is a solve instead of a weighted sum, so it costs more: about 1.8 times as much for velocity and twice as much for pressure. Net: −37 s.

np = 8: **65.25 s → 58.76 s (−10 %)**.

| cut-cell fits, per rank (average) | 0013 | 0014 |
|---|---|---|
| first pass, shared by all ranks (`distributeCutFitWeights`) | 12.58 s | **6.28 s** |
| later passes on the helper ranks (`remoteEvalCutFits`) | 8.70 s | **7.80 s** |
| — of which the arithmetic (`remoteEvalCutFits()_compute`) | 5.48 s | 4.30 s |
| pressure fits on the owners (`FillInGhostCLS`) | 2.07 s | 2.30 s |

**The open question of section 7 is answered.** At np = 8 the solves of setting 2 are faster than the weighted sums of setting 1, the reverse of the local np = 2 run (2.6 → 4.3 s).
- With 8 ranks reading their caches at once, the weighted sums were limited by memory bandwidth.
- The factors are a third smaller than the weights, so the solves read less memory.
- Setting 2 is ahead at every rank count measured so far. The np = 96 run on the cluster (two nodes, a different memory system) will show whether that holds there.

**Memory** (after step 8, from the memory logs):
- **np = 1:** `VmRSS` 6,651 → 5,373 MB (−1.28 GB); peak 7,156 → 5,832 MB.
- **np = 8:** 920–938 → 709–771 MB per rank (about −190 MB, −20 %); peak 957–1,007 → 793–829 MB.

Details: `docs/memory-profiles.md`, section 3.

**np = 96 on the cluster (`drop-medium`, 2026-12-13).**

Checks (`compare_runs.sh`):
- **Default against `ghost.cut_fit_cache=0`** (`medium-np96-p0014-a` against `medium-np96-p0014c0-a`): identical.
- **`ghost.cut_fit_cache=1` against the baseline** (`medium-np96-p0014c1-a` against `medium-np96-a`): identical, `Data.dat` included.
  - The B9 fix (0008) changes nothing here: in the np = 96 baseline the uninitialised ErrorCheck values happened to be zero (both baseline runs already agreed).

Profiles: the three jobs ran at the same machine speed (yardstick within 3 %), so they compare directly.

| per rank (average) | setting 1 (old default) | **setting 2 (default)** | setting 0 |
|---|---|---|---|
| whole run | 232.6 s | **221.6 s** | 243.6 s |
| first pass, shared by all ranks (`distributeCutFitWeights`) | 16.27 s | **8.84 s** | — |
| later passes on the helper ranks (`remoteEvalCutFits`) | 9.77 s | 10.54 s | — |
| — of which the arithmetic | 3.45 s | 3.81 s | — |
| cut-cell fits on the owners (`FillInVelocityComponents()_cutcells`, average / busiest rank) | 0.42 s | 0.42 s | 11.97 s / 29.81 s |
| pressure fits (`FillInGhostCLS`) | 3.62 s | 4.19 s | 8.64 s |

- **Setting 2 is the fastest here too.** The first pass halves.
- **The later passes cost 8 % more on these Xeons.** This is the reverse of the Threadripper at np = 8, but much smaller than the first-pass saving.
- **Setting 0 is the slowest.** Without a cache there is no distribution either, so the owners refit their own cut cells on every pass and the load is uneven.
- **Memory after step 12, per rank** (min … max):

  | setting | `VmRSS` | peak `VmHWM` |
  |---|---|---|
  | 0 | 315–495 MB | 352–675 MB |
  | 2 | 428–607 MB | 466–785 MB |
  | 1 | 484–684 MB | 523–842 MB |

  - The factor cache takes about 112 MB per rank and the weights about 170–190 MB, the two thirds found locally.
  - Setting 2 saves 56–77 MB per rank against the old default, roughly 6 GB over the 96 ranks.
