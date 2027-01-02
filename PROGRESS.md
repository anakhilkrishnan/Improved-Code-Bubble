# Progress

The list of items to tackle, grouped by round. When an item is done it is ticked and struck through, with the `CHANGES.md` entry that did it. New items go at the end of their group. Items from the Round 0 study (`docs/first-pass-optimization-study.md`) keep their numbers (`R1-1` … `R3-15`), so they match the study's ratings table.

Reproducibility bar for Rounds 1 and 2: bitwise identical to the baseline at the same rank count, unless an item says otherwise and you have agreed to it.

Measured values stay (your rule, 2026-12-25): no change removes, zeroes or skips a value that the solver measures and reports (`Data.dat`, the log, its output files) to save time, unless you ask for it explicitly.

## What is pending, at a glance (2027-01-02)

The open boxes further down, sorted by who acts. The details are at the items.

**Next in the GPU port (Claude),** seconds for drop | wall in the third runs, out of 33 | 58. Done since: the special matrix rows and the fits (0072, 0073), together 9 | 17 s before:
1. Handing the matrix to hypre, which sorts all entries again: 1.6 | 3.9
2. hypre's own messages from GPU to GPU: part of its solve, 12.2 | 18.4
3. Runs on 2 and 4 GPU nodes, with larger grids, and GPU memory
4. The level-set rebuild by Algoim (`LS_Reinit.use_FMM = true`, as in the authors' failed runs) in a GPU build: on the CPU, not measured
5. Smaller: writing in the background, the slow solve with boxes of 128³

**Runs for you:** `Tools/lists/gpu-4-after-0073.txt` on Rudra (one node, 15 minutes). None of the others is urgent: `Tools/lists/profile-after-0061.txt` (Pravega, 2 nodes, 10 minutes); the toolkit on the Threadripper; `hypre.first_row = 3000000000` with and without on a cluster; `ghost.cut_fit_cache` 2 against 3 at 96 ranks (load balance); optional: `openmp-3-more-nodes.txt` on 8 nodes.

**Decisions for you:** the reduced fits of the outer layers in CPU builds too (`ghost.outer_fit_reduced = 1`: the wall 7 % faster with 15 % less memory on one core, round-off); the code's own defaults for `ghost.cut_fit_cache = 3`, `ghost.bc_fill_beside_box = 1`, `ghost.fallback_avg_fix = 1` and `ghost.singular_check = 1` (the inputs files set all four); `ghost.outer_fit_pattern_keep` 2 or 8; a limit for `tag_region_max_level`; hypre with OpenMP for production.

**With the authors:** hypre's smoother 18 for GPUs; the level-set rebuild that roughens the surfaces; what the spherical modes are used for; the suspected bugs B1 to B5 and B10 to B12; the failed writes of checkpoints.

**Parked:** the small Round 1 items (R1-2, R1-4 to R1-7), Round 2 (R2-10 to R2-12: halo exchange, load balance, batched sums), which matter for runs with MPI only.

## The authors' failed runs, and scratch branches (since 2026-12-29)

Code changes on `main` were on hold from 2026-12-29 to 2026-12-31 while the failures were diagnosed, except the two fixes you asked for (0050 and 0051). Tests that need changed code live on branches `scratch/<test_name>`, each with a `README.md` in `Exec/<case>/scratch/<test_name>/`. They are never merged and get no `CHANGES.md` number.

| branch | question | state |
|---|---|---|
| `scratch/reinit-frequency` | does the surface roughening come from the level-set rebuild? | yes, in the small case: your Threadripper runs (2026-12-29) roughen with the number of rebuilds, whatever the time step, and the original code does the same (project doc `claude/fix-plan-singular-fits-and-64bit.md`, section 1) |

- [ ] **Surfaces roughen where they are parallel to a grid plane, until the run fails** (two of the three cases). The rebuild (`solid->Reinit()`, once per step) adds an error at every step, so a smaller time step makes it worse. A fix changes the numerical method: for you and the authors to decide
- [x] ~~**More than 2^31 cells:** the global cell numbers (`MLTraverseIndex::cell_id_` and the sums behind it) are 32-bit, as is hypre by default. The run stops with "negative column index"~~ (0051, `docs/64-bit-cell-numbers.md`): they have hypre's own type now, and a run that does not fit stops with a clear message
  - [x] ~~The usual test script on the Threadripper~~ (2026-12-30, `Exec/results-p0051/`): checkpoints identical to 0045 at 8 ranks, same run times
  - [x] ~~**On Rudra:** a hypre built with 64-bit global numbers, and this code built against it~~ (2027-01-01): the toolkit builds every hypre that way, for CPU and GPU
  - [ ] **Your test with that build:** a small or medium case with and without `hypre.first_row = 3000000000` (note, section 4)
- [ ] **`VisMF::Write failed`** while writing checkpoints: the file system; four of the five failed jobs had no other job in their folder
- [x] ~~**`bool Sing_;` without a value** in `ghostVelocity::fillOuterLayerVelocity`, in the original too. The default settings do not go through it~~ (0050)
- [x] ~~**NaN in a cut cell's velocity** (`inf/nan in ghost vel`, case 1): the fit's cells did not determine it~~ (0050, `docs/singular-fits.md`). This removes that NaN, not the needles that lead to it

## Setup

- [x] ~~Round 0 study: ratings of every subroutine and the top 15 avenues~~ (`docs/first-pass-optimization-study.md`; a project doc until 0021)
- [x] ~~Round 0.5: portability conventions C1–C18 and performance overrides P1–P4~~ (`docs/round-0.5-portability-conventions.md`; a project doc until 0021)
- [x] ~~Regression and profiling test cases~~ (0001, 0003, 0004)
- [x] ~~Profiling AMReX build `build3d-tp`~~ (0002; built by you)
- [x] ~~Record of the optimizations already in the baseline~~ (0005, `docs/baseline-optimizations.md`)
- [x] ~~Change record and progress list~~ (0005)
- [x] ~~Baseline runs of `drop-small` at np = 1, twice: checkpoints identical~~ (2026-12-09, Threadripper)
- [x] ~~Baseline runs of `drop-medium` at np = 96, twice~~ (2026-12-09, cluster debug partition)
- [x] ~~Re-check with 0007 + 0008 (2026-12-10)~~: np = 8 identical to `small-np8-a` except the B9 columns, now zero. np = 1 with the old inputs identical to `small-np1-a` except the B9 columns, in 469 s against 877 s for the baseline run: same results, so the time difference is not from the code (machine load or build); timing comparisons use runs of the same day from now on.
- [x] ~~Baseline runs of `drop-small` at np = 8, twice (Threadripper)~~: 177 s each (877 s at np = 1, so 4.95× on 8 ranks); data identical, `Data.dat` differs only in the B9 columns (2026-12-10)
- [x] ~~Compare by data, not by file bytes; list the `Data.dat` columns that differ~~ (0006, `tests/chk_diff.py`)
- [x] ~~Explain why the level-0 level-set files differ between the two np = 96 runs~~: the data are identical; only the order of the FABs in the shared data files differs (`chk_diff.py`, 2026-12-09)
- [x] ~~Explain why `Data.dat` differs between the two np = 1 runs~~: columns 36–46 of the first row print uninitialized memory (bug B9)
- [x] ~~Two timing states on the Threadripper~~ (877 s and 469 s for the same np = 1 run): other jobs run on the Threadripper on and off (you, 2026-12-11), so its timings are indicative only. Compare phases within one profile, not totals across runs. OpenMPI pins runs of 1 or 2 ranks to core 0, which makes a shared machine worse; `MPIRUN="mpirun --bind-to none --report-bindings" tests/run_test.sh …` lets Linux choose a free core.
- [x] ~~Cluster copy pulled from your GitHub repository~~ (your plan, 2026-12-09; in use by 2026-12-15). Its `run_info.txt` said `commit: unknown` until 0018: `run_test.sh` called `git -C`, which the cluster's git 1.8.3.1 lacks.
- [x] ~~Test script for the Rudra cluster~~ (your request, 2026-12-26; 0049): `tests/slurm_test_rudra.sh`, partition `terai`, spack libraries, `run-0048.exe` by default
- [x] ~~Cluster tools~~ (2026-12-15): git 1.8.3.1 and GCC 8.3. With git 1.8.3, `git pull origin main` does not update `origin/main`, so `git status` says "ahead" until a `git fetch`. GCC 8 keeps `std::filesystem` in `libstdc++fs`. `run_test.sh` and `tests/sph_check` work with both since 0018.
- [x] ~~Review the baseline profiles, and fix the order of Round 1 from them~~ (0006, `docs/baseline-profiles.md`)
- [x] ~~**Bubble-wall test cases**~~ (your request, 2026-12-15; 0019): `wall-small` (6 levels, Threadripper) and `wall-medium` (8 levels as your runs, cluster), from your regular inputs, a fresh start, region tagging off (`Exec/Bubble-wall/tests`, `docs/bubble-wall.md`). Local check: 0008 and the current code give identical output (with `ghost.cut_fit_cache = 1`), and the default equals `ghost.cut_fit_cache = 0`, at np = 1 and 2 (5 levels, 4 steps with a regrid)
  - [x] ~~Your runs~~ (2026-12-16, recorded in 0020; `docs/bubble-wall.md`, sections 5–6):
    - Threadripper, `wall-small`, np = 1 and 8: 0008 against `ghost.cut_fit_cache=1` identical; the default against `ghost.cut_fit_cache=0` identical.
    - Times: 206.4 → 121.0 s (np = 1) and 45.5 → 34.9 s (np = 8).
    - Cluster, `wall-medium`, np = 96: 182.4 → 121.0 s. Different from 0008 at round-off level, the agreed R1-3b exception: pressure up to 2.4e-7, velocities up to 4.8e-10.
    - The next Round 1 items follow below, taking first the code that both cases spend time in (your rule, 2026-12-15).
  - [x] ~~Optional: the bitwise check at np = 96, `ghost.cut_fit_cache=1` against `wall-medium-np96-p0008-a`~~ (dropped 2027-01-02: the setting is no longer used)
  - [ ] `tag_region_max_level` (in your regular inputs) is not read by the code: at the initialisation of a fresh start the region is refined to every level. A limit is a small addition to the tagging and changes fresh starts only; your call (`docs/bubble-wall.md`, section 2)
- [x] ~~Local AMReX 26.04 (your version), built like yours with `./configure` and the same flags~~ (2026-12-22, after 0026 changed results on your machine only): since 0027 every patch is run, not only compiled, against AMReX 24.11 and 26.04
- [x] ~~One command for the Threadripper check after each patch~~ (your request, 2026-12-22; 0028): `Exec/test_this_patch_on_threadripper.sh` builds both cases, runs np = 1 and 8 one after the other, renames the profiles and memory logs, and compares each run with the newest earlier one (`Exec/Bubble-Drop/tests/README.md`, section 5)
- [x] ~~Compile 0024 on your machine~~: it failed there (2026-12-22). That build uses an AMReX of 26.02 or later, where `Array4` is `ArrayND` and has no `jstride`/`kstride`/`nstride` members; with `-std=c++17` it is 26.02–26.04, since 26.05 requires C++20. Fixed in 0025 (strides read from element addresses). Since 0025 every patch is compile-checked against AMReX 24.11 (the cluster's) and 26.04.
- [x] ~~Optional: a local build on Claude's side, to compile-check patches before sending them~~ (2026-12-09: GCC 13.3, OpenMPI 4.1.6, AMReX 24.11 with TinyProfiler, hypre 2.32.0, Eigen 3.4.0, Boost 1.83, Algoim). Memory here is capped at 6.3 GB, which `drop-small` exceeds, so local bitwise checks use a 48³ variant (blocking factor 16). Your runs remain the reference check.

## Round 1: single rank

In the order set by the baseline profiles (`docs/baseline-profiles.md`, section 4), revised on 2026-12-16 with the Bubble-wall profiles (`docs/round1-results.md`, section 7). Shares are of the single-rank run unless stated. Results so far, against the start: `docs/round1-results.md`.

**Since 2026-12-22 (your decision): Round 3 first, the OpenMP build and then the GPU build** (Round 3 below; `docs/r3-openmp.md`). The Round 1 items left (each 1–4 % of a run, `docs/round1-results.md`, section 7) are parked; each is written in the threaded form when Round 3 reaches its code. The cluster runs of R1-1b and R1-9 at np = 96 wait. R1-9 (0026, 0027) is recorded in 0029, R1-1b (0024, 0025) in 0026, R1-8 (0022) in 0023.

- [x] **R1-1** Outer-layer fits: reuse the weights when a cell's stencil pattern has not changed (49.6 %).
  - [x] ~~Counting mode `ghost.outer_fit_pattern_stats = 1`~~ (0007). Local 48³ run, 2 steps: 125,056 outer-layer cells per geometry with only 28,040 distinct patterns (22 %); the next three geometries brought no new pattern, the fourth 520 (0.4 %).
  - [x] ~~Your decision: how np = 1 stays bitwise~~: option A (2026-12-10). With one rank the first pass also applies the weights (`ghost.outer_fit_distribute = 1`, now in `tests/inputs.drop-small`, 0008). Design note: `docs/r1-1-outer-fit-pattern-reuse.md`.
  - [x] ~~New np = 1 baseline pair with the option A inputs~~: `small-np1-A-a/-b`, 515 / 514 s, fully identical (2026-12-10)
  - [x] ~~Implement, with a guard that enables it only where the stencil offsets are exact~~ (0009, `ghost.outer_fit_patterns`). Local 32³: identical at np = 1 and 2, about 2.1× faster per step.
  - [x] ~~Your checks of 0009 at np = 1 and 8, with profiles~~ (2026-12-11): np = 1 identical byte for byte to `small-np1-A-a`; np = 8 data identical to `post0708np8_temp`. Outer-layer first pass 435 s → 10.3 s at np = 1; np = 8 run 177 s → 113.8 s. Details: section 6 of the design note.
  - [x] ~~Your check at np = 96 on the cluster, now with 0014: `ghost.cut_fit_cache=1` against `medium-np96-a` covers 0009–0014; the default against `ghost.cut_fit_cache=0` checks R1-3 part b~~ (2026-12-13): both identical, `Data.dat` included. Run 276 s → 222 s; interface fits 82 → 29 s per rank. `docs/round1-results.md`, section 3.
- [x] **R1-3** Cut-cell fit passes (17 % in the baseline; after R1-1, 36 % at np = 1 plus 6 % for the pressure fits, and 37 % at np = 8). Design note: `docs/r1-3-cut-cell-fits.md`.
  - [x] ~~Part a, bitwise identical: per-cell profiler regions off by default, row weights without `pow`, no structure check and no copies in the reduction, cache weights without unused parts and copies~~ (0012). Local 32³: −11 % at np = 1 and 2; cut-cell velocity fits −17 %, pressure fits −35 %.
  - [x] ~~Your checks of 0012 at np = 1 and 8~~ (with 0013, 2026-12-11): identical to `small-np1-p0009` and `small-np8-p0009`
  - [x] ~~Part b, cache the factorizations instead of the weights~~ (your decision 2026-12-11; 0014, `ghost.cut_fit_cache = 2`, now the default). Results bitwise identical to `ghost.cut_fit_cache = 0`, round-off from the old default. Local 32³: −18 % at np = 1 (cut-cell velocity fits −42 %), −7 % at np = 2; memory 2,032 → 1,652 MB
  - [x] ~~Your checks of 0014 (new baselines): at np = 1 and 8, the default against `ghost.cut_fit_cache=0`, and `ghost.cut_fit_cache=1` against the 0013 runs~~ (2026-12-13): all identical. Profiles: np = 1 230 → 193 s, np = 8 65.3 → 58.8 s. Memory: −1.28 GB at np = 1, about −190 MB per rank at np = 8. Section 8 of the design note.
  - [x] ~~np = 8: whether the remote solves of setting 2 cost more than the weighted sums of setting 1~~: no, they cost less. Remote evaluation 8.70 → 7.80 s per rank; the weighted sums were limited by memory bandwidth at 8 ranks.
  - [x] ~~np = 96 on the cluster, all three settings~~ (2026-12-13): setting 2 fastest (232.6 → 221.6 s against setting 1; first pass 16.3 → 8.8 s per rank, later passes +8 %). Memory −56 to −77 MB per rank. Section 8 of the design note.
- [x] ~~**R1-1c** (found with the memory log) Limit the outer-fit pattern dictionary: it grew with every pattern the interface ever produced~~ (0013, `ghost.outer_fit_pattern_keep`, default 8). Local 60 steps: 53,804 → 21,980 patterns, bitwise identical
  - [ ] Your call: a default of 2 instead of 8. In Bubble-wall the patterns hardly repeat: locally at np = 1, 2 holds about 0.25 GB less (peak 4.92 → 4.69 GB) for 4 % more fits, with identical output. In the drop, section 7 of the note found limits of 1 and 8 within 2 % of each other in fits (`docs/r1-1-outer-fit-pattern-reuse.md`, section 8)
- [x] **R1-8** ~~Our Poisson code around hypre~~ (0022; your runs recorded in 0023). It was 11 % of Bubble-wall at np = 1, 8 % at np = 8 and 7 % at np = 96, and 6 %, 3 % and 5 % of Bubble-Drop (the Round 0 study had rated it at 1.8 %).
  - Locally (`wall-small` with 5 levels, np = 1): our code around hypre 7.8 → 3.7 s, the Poisson step −11 %, the run −8 %; the drop's Poisson step −20 %.
  - hypre receives the same arrays, bit for bit, in every solve (checked by checksums at np = 1 and 2, wall and drop); output identical.
  - Guide and record: `docs/r1-8-amrex-hypre-guide.md`. Write-up of the pressure solve: `docs/poisson-hypre.md`.
  - [x] ~~Write up exactly what is solved, how, and what comes from hypre, before working around it~~ (your request, 2026-12-16; 0020)
  - [x] ~~Measure the parts of the assembly, in a design note~~ (0022; guide, section B1)
  - [x] ~~Build the same rows straight into the final arrays, with no heap-allocated stencil per row and no copies~~ (0022, `IJRowBuffer`): the same numbering, the same entries in the same order within each row, the same values
  - [x] ~~Keep the coarse/fine fill's list of ghost cells and weights (`fillBoundaryFine`) and the coarse/fine masks until the next regrid~~ (0022): `fillBoundaryFine` 1.86 → 0.17 s locally
  - [x] ~~Maybe: keep hypre's matrix object between solves~~: not possible while the matrix pattern changes, which it does at every stage (hypre can then only change existing entries; guide, section A4)
  - [x] ~~Found on the way: a `BoxArray::contains` call per cell was 80 % of computing the coarse/fine interpolation weights after a regrid~~ (0022): one `intersections` call per ghost cell; the regrid work 1.3–1.5 → 0.52 s at the start
  - [x] ~~Your runs of 0022 (guide, Part C): Threadripper `wall-small` and `drop-small` at np = 1 and 8, cluster `wall-medium` and `drop-medium` at np = 96, against your 0019 and 0017 runs, with profiles and memlogs~~ (2026-12-22; guide, section B7): all identical. Our code around hypre −22 to −34 % on the slowest rank; runs −2.2 % (wall) and −2.0 % (drop) at np = 1, noise at np = 8, −4.5 % (wall) and −1.1 % (drop) at np = 96. Less than my estimate of 5–6 % at wall np = 1: the lookups R1-8 removed were already cheap on your machine. Peaks within −15 to +23 MB
  - [x] ~~Weighed after your runs: building hypre's matrix arrays directly (skipping the IJ hand-over, 2.65 s per rank on average at wall np = 96), and keeping the row buffers between solves~~: neither pursued (guide, section B6)
  - [ ] Later, if it pays: the rest of the work after a regrid (`computeCoarseWts` allocates three small `FArrayBox`es per ghost cell, `getGhostStencil` merges linearly); 0.3–0.5 s per regrid here
- [x] **R1-1b** (found during R1-3) ~~Outer-layer weighted sums~~: `FIVC_layer_work`, 8.3 % at np = 1 after 0014; in your 0022 runs 9 % of `drop-small` and 4 % of `wall-small` at np = 1, and the pattern step 3 % and 10 %. Bitwise identical. Record: `docs/r1-1-outer-fit-pattern-reuse.md`, section 9.
  - [x] ~~Precompute the stencil offsets as plain array offsets per box; same products in the same order~~ (a per-box table of block offsets, one pass for the three outputs, weights stored point by point, a prefetch hint): locally −33 % of the weighted sums in both cases
  - [x] ~~Two trims to the new-pattern fits: skip the velocity solve whose result is not used, and the two scratch boxes per pattern~~ (also the right-hand side and its reduction; patterns read row by row): the pattern step −15 % locally
  - [x] ~~Your runs, after the patch: Threadripper `wall-small` and `drop-small` at np = 1 and 8, against your 0022 runs, with profiles and memlogs~~ (2026-12-22, recorded in 0026; section 9.7 of the note): all identical. np = 1: −8.5 s (−4.8 %, drop) and −5.4 s (−4.6 %, wall), more than my guess; np = 8: −1.6 % and −3.9 %. The weighted sums −45 to −48 % at np = 1. Peaks −50 MB (drop) and −76 MB (wall) at np = 1
  - [x] ~~Cluster runs at np = 96, with the current `main`, together with R1-9's~~ (covered by the 96-rank runs of 2026-12-31 and 2027-01-01; no comparison with the 0022 runs themselves was made)
- [x] **R1-9** Level-set tube and reinitialisation housekeeping (5.5 % in the Round 0 study; in your 0025 runs 15.5 % of `drop-small` and 3.8 % of `wall-small` at np = 1). Done in 0026, in the form Round 3 needs; bitwise identical. Design note and record: `docs/r1-9-level-set.md`.
  - [x] ~~Per-cell arithmetic in one header of forced-inline kernels (`LevelSetKernels.H`): WENO5, HOUC5/3, first order, the right-hand side, the start values, the transport source~~: no out-of-line call per cell
  - [x] ~~Right-hand side in one pass over the tube cells, with `LSCIdentification` and `LSSum` folded in~~
  - [x] ~~Working values per tube cell instead of six whole-level fields on every level~~ (84 bytes per cell of every level and interface; about 380 MB in `drop-small` at np = 1); start values for the tube cells only
  - [x] ~~Stages as one pass each; the residual and next start folded into the last stage~~
  - [x] ~~Tube identification with three separable maximum filters (27 reads → 9), no `setVal`, lists keep their capacity~~
  - [x] ~~Transport, the boundary mirror of psi and the volume sums in kernel form~~ (`ParallelFor`; the volume sums with `ReduceOps` on GPU builds and as plain loops in the old order on the CPU, since 0027)
  - [x] ~~Lists as device vectors, built in the old order; on GPU builds by count and scan (tested on the CPU with `-DINCFSI_LIST_SCAN`)~~
  - Locally (np = 1, alternating pairs): the level-set step −32 % (drop) and −56 % (wall); tube identification −85 to −89 %; right-hand side −18 to −26 %; peaks −39 and −50 MB. Identical output in all checks, also with `LS_Reinit.split_box` and `HOUC = true`.
  - [x] ~~Your first runs of 0026~~ (2026-12-22): different from 0025 at round-off on your AMReX 26.04. 0026's volume sums used `ReduceOps`, whose CPU box form adds in a different order in 26.04 than in 24.11; the bubble's pressure follows from its volume. Fixed in 0027 (plain loops on the CPU); identical on 24.11 and 26.04 here (note, section 9)
  - [x] ~~Your runs: Threadripper `drop-small` and `wall-small` at np = 1 and 8, against your 0025 runs~~ (2026-12-22, recorded in 0029; note, section 10): 0027 identical to 0025 at np = 8 in both cases. With 0026, at np = 1: the level-set step −41 % (drop) and −44 % (wall); the drop's run −6.2 %, the wall's run noise; peaks −364 MB (drop) and −112 MB (wall), AMReX's arrays −378 MB in the drop
  - [x] ~~Cluster runs at np = 96, both cases, with the current `main`, against your 0022 runs~~ (as for R1-1b)
  - [ ] Your call, not proposed: every reinitialisation runs all `LS_Reinit.maxIter` iterations (20 in the drop, 10 in the wall); its tolerance of 1e-6 is never reached, so this setting fixes the cost of the step (note, section 1)
  - [x] ~~Maybe: the two sides of WENO5 in the two lanes of an SSE2 register~~ (dropped 2027-01-02: a second, CPU-only copy of the WENO5 code, against one source for CPU and GPU)
- [ ] **R1-2** FillPatch: persistent temporaries, no redundant exchanges, in-place fill on level 0 (1 % at test size; larger at production size; needs a verify run)
- [ ] **R1-4** Mask sweeps: label the layers from the band only; recompute coarse-level masks only where needed (list order kept)
- [ ] **R1-7** Remove halo exchanges whose result is never used (exchanges 1.3 % at test size)
- [ ] **R1-6** Per-step diagnostics: fuse the sweeps; ~~continue the `ErrorFile` ODE from its last state~~ (0056)
- [ ] **R1-5** Cache the coarse/fine mask per level, rebuilt only at regrid (`makeFineMask`) (< 0.1 % at test size). The Poisson solve's masks are kept since 0022 (R1-8); the other call sites still rebuild theirs
- [ ] Hygiene: apply the conventions C1–C18 (`docs/round-0.5-portability-conventions.md`) in every function a Round 1 patch touches
- [x] **R1-10** ~~Spherical-harmonic modal analysis~~ (0017, records in 0018): 2.4 % on one rank, 29 % at np = 8 and 60 % at np = 96 after 0014 (133 s on one rank while the other ranks wait); after 0017, 1.3 s on the slowest rank at np = 96 and the run 221.6 s → 90.6 s. Your decisions: bitwise identical output (2026-12-09), relaxed for the modes files by your decision of 2026-12-15 (distributed QR); `write_modes_i` is up to the user. Taken up on 2026-12-13, before R1-1b. Design note: `docs/r1-10-modal-analysis.md`.
  - [x] ~~Write up the current implementation and measure inside it~~ (2026-12-13): filling the matrix with Boost's harmonics is 81 % of a call, the QR 18 %
  - [x] ~~Rewrite the design note: the analysis first (why, what, how, with figures), then cost, then options~~ (2026-12-14, your request)
  - [x] ~~Your decision (section 8 of the design note)~~ (2026-12-15): a distributed QR with the mean radius subtracted, plus the shared-work harmonics; the serial method stays as `sph_method = serial`
  - [x] ~~Implement it~~ (0017): `sph_method` (default `distributed`), `sph_dump_points`, `tests/sph_check`. Locally: flow output identical to 0014 at np = 1 and 2; with `serial` the modes files are identical byte for byte; the distributed files pass the check against a long-double solve (errors 2e-22 to 9e-18 with the corrected check of 0018)
  - [x] ~~Your checks of 0017 on the Threadripper (np = 1 and 8) and the cluster (np = 96)~~ (2026-12-15): flow output identical to the p0014 runs; `sph_method = serial` gives identical modes files; `sph_check` passes every call but the drop at t = 0, where its own reference was not accurate enough (fixed in 0018, design note section 12); 193 → 178.9 s (np = 1), 58.8 → 41.9 s (np = 8), 221.6 → 90.6 s (np = 96)
  - [x] ~~Run the 0018 `tests/sph_check` on the same runs~~ (2026-12-15): every call passes on both machines; the distributed fit's errors are at most 3.8e-20 (drop) and 2.7e-19 (bubble), the serial method's up to 2e-13 (design note section 11)
  - [ ] Later, your call: modes that describe the drop rather than the method (raise `N_modes`, or interpolate to several times more directions than unknowns; design note section 13.2). Changes the numerics; first: what are the modes used for?
  - [ ] Only if `N_modes` grows to about 30 or more: a fast-transform design (NFSFT or a grid-based transform; design note section 13.1)
- [x] ~~Memory report per step, min and max over the ranks~~ (0011, AMReX's `MemProfiler`; needs the AMReX install `build3d-tpmp`, `tests/README.md` section 1b)
- [ ] Later (your call, 2026-12-11): detailed memory profiling, per rank and per allocation site
- [x] ~~(new, 2026-12-21; your call; since your runs of 0022 I suggest dropping it: the peaks moved by −15 to +23 MB, mostly the masks R1-8 keeps, `docs/memory-profiles.md` section 7) Return freed heap memory to the system after the Poisson hand-over (`malloc_trim(0)`, glibc). The C library keeps freed heap memory under arrays allocated later, and how much depends on the order of allocations: locally at np = 1 the 0021 code peaked at 2,124 MB and 0022 at 2,168 MB, both 2,078–2,082 MB with the trim. One line, but it acts on the whole program, and its time cost needs a pair of runs (`docs/r1-8-amrex-hypre-guide.md`, section B5)~~: dropped, your decision of 2026-12-22
- [ ] Re-check the order with one production-size profile (the drop test cases refine the whole domain; production refines a shell). Partly done: `wall-medium` has your production's 8 levels (2026-12-16), but a smaller bubble and a fresh start

## Round 2: MPI

- [ ] **R2-10** Halo-exchange budget: batch u/v/w, limit the depth, remove leftover barriers
- [ ] **R2-11** Load balance of the interface work with AMReX's own tools. Not bitwise: a new distribution of boxes changes hypre's partition (`docs/poisson-hypre.md`, section 8), so it needs a tolerance check or a new baseline, your call.
  - After 0017 it is the largest item at np = 96: `FillBoundary_finish` takes 14.8 s on average and up to 19.9 s of the 90.6 s run. The interface work per rank ranges from 0.004 to 5.2 s (outer-layer sums) and from 0.02 to 4.3 s (level-set right-hand side).
  - Bubble-wall, `wall-medium`, np = 96, 0019: the waiting takes 16.9 s on average and up to 24.0 s of the 121 s run.
- [ ] **R2-11b** (new, 2026-12-16) Spread the outer-layer work over the ranks again, bitwise identical.
  - Since R1-1 each rank computes the new-pattern fits and the weighted sums of its own cells. In Bubble-wall, where most patterns are new at every step, that work sits on the ranks that hold the interface. At np = 96 the pattern step takes 0 to 4.4 s per rank and the sums 0.005 to 5.4 s.
  - 0008 spread the fits over all ranks: 37–39 s on every rank, eight times more work in total, but even. With 0008 the waiting was 10.1 s on average and 14.3 s at most.
  - New patterns could go to helper ranks, as the remote evaluation does for the cut-cell fits. The weights do not depend on which rank computes them, so results stay identical.
  - `docs/r1-1-outer-fit-pattern-reuse.md`, section 8.
- [ ] **R2-12** Batch the scalar `Allreduce` calls. This includes the cache-counter reductions that still run on log steps although their log lines are commented out.
- [x] **R2-13** ~~Spherical-harmonic modal analysis off the critical path~~: done with R1-10 in 0017 (distributed QR, no gather on one rank). Before 0017, one rank worked about 133 s while the other 95 waited (np = 96).
- [ ] Profile at scale with `prof.sync_exchanges = 1` (an existing input; no effect on results), to separate waiting for the slowest rank from communication

## Round 3: OpenMP and GPU

**Your decisions and machines (2026-12-22):**
- **Reproducibility bar for the ports:** where threads or GPUs change the order of operations or fuse multiply-adds, results must agree with the CPU code to round-off; bitwise identity is not required there. The single-thread CPU path stays bitwise identical in every patch.
- **CPU nodes:** 2 sockets × 24 cores, 96 hardware threads with hyperthreading, all of which have been used to good effect. Target: MPI + OpenMP.
- **GPU nodes:** 2 A100 80 GB per node (double precision at full rate), 2 MPI ranks per node. Target: CUDA.
- **With this bar, hypre may be rebuilt with OpenMP or CUDA:** the cluster's current hypre has neither, and at a fixed core count fewer MPI ranks would otherwise leave hypre on fewer cores. Your smoother (hybrid Gauss-Seidel) runs on GPUs as the same method (checked in hypre 2.32.0, 2026-12-31; until then this line said the opposite), so nothing has to be decided to start; a faster one may be a question later (R3-15).
- **Order:** R1-9 and the remaining Round 1 and 2 items are written in the Round 3 form (convention list in `docs/round-0.5-portability-conventions.md`) wherever that keeps the CPU path bitwise identical; the switch to OpenMP or CUDA builds comes after.
- **Since 2026-12-22, Round 3 is the top priority** (your decision): the OpenMP build first, then CUDA. You expect large savings in memory and time, with fewer ghost cells and less halo traffic. The plan and what to expect: `docs/r3-openmp.md` (the ghost-cell saving comes with larger boxes, which threads make affordable; time falls only for threaded code; hypre is the open question).

**The OpenMP build** (`docs/r3-openmp.md`, section 3):
- [x] ~~**Step 1, ground work**~~ (0031; note, section 7): the code compiles with OpenMP (the tagging loops' directive lacked `amrex::`); Eigen's own threading is off (`Src/Header/EigenConfig.H`); the 5 existing OpenMP regions checked; `run_test.sh` and the test script take a thread count. Locally the OpenMP build gives results identical to 0027's at 1 and 2 threads per rank, on AMReX 24.11 and 26.04
  - [x] ~~Your AMReX 26.04 with OpenMP on the Threadripper~~ (p0033, 2026-12-23): built with the updated `build_deps.sh` (variant `build3d-memprof-omp`); both cases at 1 and 8 ranks × 1, 2, 4 threads all identical (to p0025, and to the 1-thread runs); 1.5–5 % faster at 4 threads from AMReX's own loops. The cluster's build later
- [x] ~~**Step 2, the heavy loops, in profile order:** cut-cell fits; outer-layer fits; level set; our Poisson code; fills, boundary conditions and masks~~ (0037 to 0042, 0057, 0058)
  - [x] ~~The ghost-fluid fits~~ (0037; note, section 9.1): cut-cell fits of velocity and pressure, outer-layer fits, new stencil patterns. 45 % of `drop-small` and 30 % of `wall-small` at 1 rank in p0033. Identical at any thread count locally (1–4 threads, 2 ranks × 2 threads, AMReX 24.11 and 26.04, other fit settings, without OpenMP)
  - [x] ~~The level set~~ (0038; note, section 9.2): the tube-cell loops of the reinitialisation and the advection, threaded over each box's list of tube cells (`Src/Utility/ThreadFor.H`). 9 % of `drop-small` at 1 rank in p0033. Identical at any thread count locally
  - [x] ~~Our Poisson code: the assembly~~ (0039; note, section 9.3): rows built plane by plane in per-thread chunks, appended in order; the coarse/fine stencil cache read without a lock once complete. 3 % of `drop-small` and 6 % of `wall-small` at 1 rank in p0033. Identical at any thread count locally. The coarse/fine fill of the solution (`fillBoundaryFine`, 0.5 % of the wall) is still on one thread
  - [x] ~~Velocity steps, intercepts, modal rows~~ (0040; note, section 9.4): the predictor, corrector and velocity averages by slabs of planes (`threadBoxFor`), the intercepts plane by plane with ordered lists, the modal-analysis rows. Identical at any thread count locally
  - [x] ~~Your Threadripper run of step 2~~ (p0041, 2026-12-23; note, section 10): every threaded run identical (1 rank × 2–16 threads, 8 × 2 and 8 × 4). 1 rank, 1 → 16 threads: drop 158.6 → 61.2 s, wall 113.9 → 68.7 s; without hypre, 8 threads do as well as 8 ranks. At 8 ranks only 12–19 % at 4 threads
  - [x] ~~The cut-cell fits at more than one rank~~ (0042; note, section 9.6): `distributeCutFitWeights` and `remoteEvalCutFits`, missed in 0037, 13.9 of the drop's 39.4 s at 8 ranks. Identical at any thread count locally
  - [x] ~~Your Threadripper run of 0042 at 8 ranks~~ (p0042, 2026-12-23; note, section 10): all identical. 8 × 1 → 8 × 4: drop 38.3 → 22.5 s, wall 32.8 → 26.1 s; hypre is 9–10 and 17.6 s of what is left
  - [ ] **Your cluster runs, the last ones before the GPU port** (your plan, 2026-12-31; note, section 13; lists in `Tools/lists/`):
    - [x] ~~The first batch: `drop-medium` with `omp-hypre prof` at 96 × 1, 48 × 2 and 24 × 4 on 2 nodes~~ (part of `openmp-2-mixes.txt`)
    - [x] ~~`openmp-1-check.txt`: results independent of the threads, both cases~~ (2026-12-31, note, section 13): `Data.dat` and modes identical in all pairs; our code 1.67 times faster with 4 threads; the checkpoints could not be compared (no numpy)
    - [x] ~~`openmp-1b-cells.txt`: the checkpoints, cell by cell~~ (2026-12-31): all identical, 4 threads against 1 and OpenMP build against MPI only
    - [x] ~~`openmp-2-mixes.txt`: what OpenMP gains, 96 × 1 to 4 × 24~~ (2026-12-31): with boxes of 64, 6 % in the drop (16 × 6), nothing in the wall
    - [x] ~~`boxes-1-drop.txt`, `boxes-2-wall.txt`: `amr.max_grid_size` 32 to 256~~ (2026-12-31): 64 is best with several threads and for the wall also with MPI only (5 %); 128 nearly doubles the wall's time on 96 ranks; with 4 ranks the size hardly matters
    - [ ] Optional, 8 nodes: `openmp-3-more-nodes.txt`
  - [ ] **Then the GPU port** (your decision, 2026-12-31): no further OpenMP-only work; later improvements of the loops should serve both. The loops to port first: the work with no or little threading, table at the end of `docs/r3-openmp.md`, section 13
    - [x] ~~The two largest loops without enough threads: matrix assembly, cut-cell search~~ (your request, 2026-12-31; 0057): rewritten as "mark, count, fill"; identical results; one core no slower. The gain with 24 threads is for the cluster to show
    - [x] ~~**Your cluster run** `Tools/lists/openmp-4-after-0057.txt`: the profile after 0057~~ (2026-12-31; `docs/r3-openmp.md`, end of section 13): with 4 × 24, 94.2 → 85.5 s (drop) and 136.0 → 126.2 s (wall); the cut-cell search is done, the wall's matrix rows still took 9.0 s
    - [x] ~~The wall's matrix rows: threads waited for each other after every change of the grids~~ (0061; `docs/r3-openmp.md`, section 9.3): no locks any more; hypre takes the rows with threads too. Identical results
    - [ ] **Your cluster run** `Tools/lists/profile-after-0061.txt`: what 0058, 0059 and 0061 bring with many threads, 6 runs, about 10 minutes on 2 nodes
    - [x] ~~Which loops still need threads, and which of them are not GPU ready~~ (0057, `docs/r3-gpu-scan.md`, section 9): 29 regions, 26 of them in our code; 11 of these are not GPU ready
    - [x] ~~The scan: pretty much ready, needs reworking, and a third category~~ (0057, `docs/r3-gpu-scan.md`)
    - [x] ~~Step 1: the mechanical edits of the kernels that are pretty much ready~~ (0058, `docs/r3-gpu-port.md`, section 5): identical on the CPU, with threads too
    - [x] ~~Step 2: boundary conditions, `fillBoundaryFine`, `getSolution` and the cell numbers in the new loop form~~ (0058, `docs/r3-gpu-port.md`, section 4): identical on the CPU. The GPU version of the code agrees to round-off, run on a CPU through AMReX's backend for Intel GPUs
    - [x] ~~The ghost cells outside the domain while a fine level is filled~~ (0064, note, section 4.5): kernels; the largest item of the first GPU run of the drop; identical on the CPU
    - [x] ~~Step 3: the toolkit's flavours `gpu` and `gpu-omp`~~ (0060, `docs/r3-gpu-port.md`, section 6): built and linked here with CUDA 12.9
    - [x] ~~GPU partitions and GPU types of the clusters~~ (your messages, 2027-01-01; 0062, 0063): Rudra `gpu-debug` with up to 8 GPUs, 2 A100 and 48 cores per node; Pravega V100. Pravega's partition name and cores per node are still my guess
    - [x] ~~**Your first runs on GPUs, on Rudra first**~~ (2027-01-01, note, sections 8.1 and 8.2): all 8 runs right, to round-off; 3 to 5 times slower than 96 cores, because loops on the CPU made the fields travel back and forth
    - [x] ~~**Your second GPU runs**~~ (2027-01-02, note, section 8.8): all 10 runs right; 2 GPUs take 56 s (drop, as 96 cores) and 77 s (wall, 96 cores: 91 s) with hypre's smoother 18, 90 and 126 s with 6
    - [x] ~~**Your decision: hypre's smoother on GPUs**~~ (2027-01-02, note, section 8.9): it stays an input, `hypre.bamg_smoother`, with 6 as the default, as received. You will discuss 18 with the authors: it solves 4 times as fast on GPUs, with the same equations and tolerance. The lists of GPU runs set 18 themselves
    - [x] ~~Arrays that change sides go over in one piece; special rows in order; less work for one thread~~ (0068, note, sections 8.10 and 8.11): identical on the CPU
    - [x] ~~Modal analysis: the QR in blocks, shared among threads~~ (0069, note, section 8.12): on in GPU builds, off in CPU builds
    - [x] ~~**Your decision: the same in CPU builds?**~~ (2027-01-02; 0071): yes in OpenMP builds, no in MPI-only builds
    - [x] ~~**Your third GPU runs**~~ (2027-01-02, note, section 8.16): all 8 runs right; with boxes of 64³ and smoother 18, 2 GPUs take 33 s (drop, 96 cores: 56 s) and 58 s (wall, 96 cores: 91 s)
    - [x] ~~Step 4, first part: the passes of the cut-cell fits and of the outer layers, and their stencils~~ (0059, `docs/r3-gpu-port.md`, section 7): flat arrays and kernels; identical on the CPU
    - [x] ~~Step 4, second part: finding the cut cells, labelling the layers; the fits' arrays no longer move~~ (0065, note, sections 8.5 and 8.6)
    - [x] ~~Step 5: the matrix on the GPU~~ (0066, note, section 8.7): all but the rows next to the interface or another level
    - [x] ~~hypre's kept hierarchy works with smoothers that store row norms~~ (0067, note, section 8.9): 41 → 19 and 38 → 17 iterations with smoother 18; no effect with 6
    - [x] ~~The special matrix rows on the GPU~~ (0073, note, section 8.19): the same rows, bit for bit, in the tests here
    - [x] ~~Computing the fits on the GPU~~ (0072, note, section 8.18): cut cells and outer layers; the latter without the dictionary of patterns
    - [ ] **Your fourth GPU runs,** `Tools/lists/gpu-4-after-0073.txt`: one job on one node of Rudra, about 15 minutes (note, section 8.20)
    - [ ] **Your decision: `ghost.outer_fit_reduced = 1` in CPU builds too?** Round-off; faster and smaller in the wall (note, section 8.18)
    - [ ] Handing the matrix to hypre: 1.6 s (drop) and 3.9 s (wall); hypre sorts entries that are sorted by row already
    - [ ] hypre's own messages from GPU to GPU (`--enable-gpu-aware-mpi` when it is built); AMReX's are already
    - [ ] hypre's solve with boxes of 128³ in the drop: 22 s instead of 12 s, not explained, one run
    - [ ] More than one GPU node, larger grids, GPU memory; `hypre.first_row = 3000000000` on a GPU
    - [ ] Level-set rebuild with Algoim (`LS_Reinit.use_FMM = true`, as in the authors' three failed runs) in a GPU build: it runs on the CPU, so the level set travels there and back in every step; not measured
    - [ ] Writing files: 3 to 23 s for the same files; `amrex.async_out = 1` to be tried
    - [ ] Param Pravega's GPU nodes: partition name and cores per node are my guess; no run yet
  - [x] ~~**A question for the original authors** (2026-12-25; note, section 9.1): the cut-cell fits test a flag `Sing_` to step down to a lower order when a fit is singular, but nothing ever sets it~~ (your decisions, 2026-12-29; 0050, `docs/singular-fits.md`): `ghost.singular_check = 1` steps down and lists every such cell in `recursive_order_drop.dat`; on in the inputs files, off in the code
    - [x] ~~**Your runs of 0050 on the Threadripper**~~ (2026-12-30): `inputs.drop-film` at 8 ranks runs with the check at 1 (336 of 6,720 cells drop, as here) and stops at 0; the usual test script is clean
    - [x] ~~**Case 1** from a checkpoint before the NaN, with the check at 1~~ (2026-12-30, `Exec/results-case1/`): 210 steps without a NaN; the dropped cells lie beside the cells where the old runs stopped; the needles come back on the finer grid
    - [x] ~~The same restart with three levels, check at 0 and at 1~~ (2026-12-30): with 0 it stops in the authors' cell at step 5027, with 1 it finishes
    - [ ] `ghost.singular_check = 1` as the code's default: not yet (your decision, 2026-12-31). The code keeps 0; our tests run with 1. To be changed once other tests have shown repeatedly that it behaves
- [x] ~~**`ErrorFile` solves the bubble equation from t = 0 in every step** (3 % of case 1, growing with time)~~ (your decision, 2026-12-31; 0056): a run solves from t = 0 once, then continues; same numbers. Left as they are, your decision: the solve stops at its first own step at or after the solver's time, and `Data.dat` shows the previous step's values
- [x] ~~**Build toolkit**~~ (0052, `Tools/README.md`): one command per machine, plain `make` unchanged
  - [ ] **Your first build** with `Tools/build.sh` on the Threadripper, and one test job (`Tools/submit_test.sh`). Param Pravega (2026-12-31) and Rudra (2027-01-01) are done
  - [x] ~~An OpenMP hypre as a further flavour~~ (your decision, 2026-12-31; 0053): `Tools/build.sh omp-hypre`, with 64-bit cell numbers like the others. `omp` stays the one for testing changes of the code
  - [x] ~~The flavours `gpu` and `gpu-omp`~~ (0060)
  - [ ] **Your decision: `ghost.fallback_avg_fix = 1` as the default** (after the tests; on in the small test inputs since 0041) (0037; note, section 9.1). The fallback average of a cut-cell fit with too few points ran over the whole scratch vectors, stale entries and uninitialised memory included; with threads its value would depend on the schedule. No test case uses it; a threaded run now says when it happens
- [x] ~~**Step 3, the rest of the per-step work**~~ (taken up by the GPU port, 2026-12-31: 0057 to 0069)
- [x] ~~**Step 4, ranks × threads per node and larger boxes**~~ (2026-12-31, `docs/r3-openmp.md`, section 13): boxes of 64 are best with several threads; OpenMP gains 6 % in the drop, nothing in the wall. On GPUs also 64 (`docs/r3-gpu-port.md`, section 8.16)
  - [x] ~~What a larger `max_grid_size` does~~ (your question, 2026-12-23; 0033, `docs/r3-max-grid-size.md`): one value per level, a multiple of the level's blocking factor; AMReX cuts boxes smaller again when ranks outnumber them, so at 48–96 ranks the value hardly matters, and it pays off with few ranks × threads. Locally at 1 rank, 32 → 64: AMReX's arrays −20 % (wall) and −22 % (drop), ghost-cell fills halved, the wall 15 % faster, the drop no faster; at 2 ranks no gain. The wall's results change only at round-off
  - [x] ~~Before step 4: the drop's results depend on how boxes are cut~~ (0033, note section 5): found and fixed in 0036 behind `ghost.bc_fill_beside_box` (note, section 11). `PMaskBC` and `CollocatedVelBoundaryConditions` filled the ghost cells outside a wall only straight beyond the box's own face; the outer-layer fits near a wall read the cells beside the box, left unfilled. With the switch on every layout gives the one-box results; round-off between box sizes; wall and one-box runs unchanged
  - [x] ~~When the unfilled ghost cells matter, for the message to the original authors~~ (2026-12-23; note, section 12): in the code as received; only where an interface is within 9 finest cells (drop) or about 2 (bubble) of a boundary cut into several boxes. The production inputs start far outside that.
  - [ ] **Your decision: make `ghost.bc_fill_beside_box = 1` the default** (after the tests; on in the small test inputs since 0041) (changes the drop's results near the walls and slightly in the liquid; the wall's not at all)
  - [x] ~~Your runs at 8 ranks with `amr.max_grid_size=64`~~ (2026-12-23, note section 10): the drop 8 % faster and its arrays 18–25 % lower; the wall 7 % slower and its busiest rank's memory up, from balance with MPI only; results at round-off in both (the drop's box dependence does not show at this layout)
- [x] ~~**Step 5, hypre with OpenMP**~~ (0043, 0053, the flavour `omp-hypre`; runs of 2026-12-31)
  - [x] ~~Local test~~ (2026-12-24; 0043; note, section 12): hypre 2.30.0 with OpenMP is identical at 1 thread; 2 threads do as well as 2 ranks; iterations grow with threads as with ranks. From 3 threads on, two runs of the same executable differ in the last bits, so patches keep being tested with today's hypre. `-fopenmp` must be given in `CFLAGS` by hand
  - [x] ~~Your Threadripper runs~~ (2026-12-24; note, section 12.4): identical at 1 thread. With the OpenMP hypre and each rank bound to its cores, 8 × 4 takes 14.1 s (drop) and 11.8 s (wall), against 22.5 and 25.7 s with today's hypre and 13.0 and 12.3 s at 32 × 1
  - [x] ~~Your next Threadripper runs~~ (2026-12-24; note, section 12.5): the best mix is 16 × 2 bound with 64³ boxes, 12.20 s (drop) and 11.16 s (wall), 6 and 10 % faster than 32 × 1 on the same cores; memory a little lower in the drop, no provable change in the wall
  - [ ] **The cut-cell fits in reduced form** (your go-ahead, 2026-12-24; 0045, `docs/r3-cut-cell-poly.md`): `ghost.cut_fit_cache = 3`, off by default. The same least-squares fits as small fixed-size problems, 9–10 times faster locally, 2–3 KB per cut cell instead of about 70 KB, no exchange between ranks; results at round-off. The form the GPU needs (R3-14)
    - [x] ~~Your Threadripper runs of the new setting~~ (2026-12-24; note, section 7): 31–35 % (drop) and 13–14 % (wall) faster on 32 cores, differences at round-off
    - [x] ~~The default against p0042~~ (p0045, 2026-12-24): identical at 8 × 1 and 8 × 4, drop and wall
    - [x] ~~Your decision~~ (2026-12-24): 3 in all inputs files (0047); the code's own default stays 2 until the cluster runs
    - [x] ~~Balance on the Threadripper~~ (2026-12-24; note, section 9.5): with MPI only on 32 ranks `drop-medium` is 19 % faster (repeated, both orders), the imbalance costs 0.6 % of the run
    - [x] ~~The accuracy of the fits at the interface measured again~~ (your request, 2026-12-25; 0048): 0045 had replaced `Max_P_Comp`, `Max_Vel_Comp` and the interface errors in the log and in `Output/Interface-*.dat` by zeros. Everything else that the first version printed or wrote is still there
    - [x] ~~`wall-medium` on the Threadripper again: the machine was disturbed during its pair~~ (dropped 2027-01-02: the cluster runs answer it better)
    - [ ] **Balance on the cluster** (note, section 9.5): the `-medium` pairs at 96 ranks, `wall-medium` on 8 nodes
    - [ ] **Your decision, after those runs:** `ghost.cut_fit_cache = 3` as the code's default
    - [ ] Next with the same idea (note, section 8): the outer-layer fits and their stored patterns; they are also the largest imbalance at 96 ranks (section 9.4)
    - [x] ~~**Your decision, a question of method** (note, section 6): what a fit should do where a film is only one or two cells thick and its cells do not determine a quadratic~~: the next lower order, then the average (2026-12-29, 0050)
  - [ ] **Your decision, after the cluster runs:** the OpenMP hypre for production. Results then agree to round-off, and from 3 threads on two runs differ in the last bits; patches keep being tested with today's hypre
- [x] ~~**Your call:** the working rule for results with threads~~ (your decision, 2026-12-22; note, section 4): results stay identical, except in commits discussed beforehand where a change is expected

- [x] ~~**R3-13** Kernel hygiene in every `ParallelFor`~~ (0058, `docs/r3-gpu-port.md`, sections 3 and 5)
- [x] ~~**R3-14** GPU-friendly interface data: flat arrays, scan-built lists, the fits and their passes as kernels~~ (0026, 0045, 0059, 0065, 0072)
- [x] ~~**R3-15** Poisson on GPU: hypre's CUDA build, all matrix rows, the smoothers~~ (0060, 0066, 0067, 0070, 0073)
- [x] ~~OpenMP AMReX build~~ (0031, 0052: the toolkit)
- [x] ~~CUDA AMReX build~~ (0060: the toolkit)
- [x] ~~Decide the Round 3 reproducibility bar~~: agreement to round-off with the CPU code where threads or GPUs change the order of operations (your decision, 2026-12-22, above)

## Possible bugs found (not touched)

Numbers as in the Round 0 study. Each needs your decision. Some fixes would change results; some would not.

- [ ] **B1** `ComputeMasks`: the WMask on coarse levels checks `pmask(i, j-1, k)` where `pmask(i, j, k-1)` is meant (`incFSI_interface.cpp:4661`)
- [ ] **B2** `ComputeVolIntegralKE`: cell volume `dx[0]*dx[1]*dx[1]` (`incFSI_io.cpp:328`); harmless with cubic cells
- [ ] **B3** `ComputeDt`: `umax/vmax/wmax` are not reset between levels (`incFSI.cpp:773`); maybe intended, please confirm
- [ ] **B4** `WENO3_LS` uses `rp` where `rm` is meant in y and z (`AdvectLS_helper.cpp:48, 68`); not used by default
- [ ] **B5** `queryMinMax` takes the max from `minmax.first` (`Utility.cpp:34`); unused
- [x] ~~**B6** README and makefile disagree on versions (AMReX 24.05 vs 24.11, hypre 2.30 vs 2.32.0)~~ (0047: the README rewritten; AMReX before 24.08 has an error in the interpolation between levels)
- [x] ~~**B7** `last_plt` and `last_chk` are never initialized but are read after the loop~~ (0051: they start at -1)
- [x] ~~**B8** `lb.verbose = 1` prints nothing unless `lb.weighted = 1` (`incFSI_AMR.cpp:400`)~~ (0047: the README says so)
- [x] ~~**B9** The ErrorCheck columns of `Data.dat` (36–46) printed uninitialized memory in the first row~~: they now start at zero (0008, your choice, 2026-12-10). The columns are still written before `ErrorFile` computes them, so each row shows the previous step's values; that stays as it is.
- [ ] **B10** `dist_TOL = dx[0]` (a length) is compared with intercept fractions (in cells) when a second intercept in a cell is dropped as too close (`incFSI_interface.cpp`, intercept search). "Too close" is 1/8 of a cell in `drop-small`, 1/4 in the 32³ tests, 1/16 in `drop-medium`. Decides which intercepts the ghost-fluid fits use, so a fix changes results (found 2026-12-15, `docs/r1-10-modal-analysis.md` section 13.3)
- [ ] **B11** `LinearSolver.abs_tol` is read but never passed to hypre (`HypreIJ`). Every inputs file sets 0, which is hypre's default, so nothing changes today; it would matter only if someone set it (found 2026-12-16)
- [ ] **B12** A pressure solve that has not converged after `LinearSolver.max_iter` (30) iterations is accepted without a warning. If that solve used a kept AMG hierarchy, the code first retries once with a fresh one. The iteration count and residual go to `Data.dat` every step. Not a bug in the method; a warning would change no result (found 2026-12-16, `docs/poisson-hypre.md`, section 8)

## Documentation

- [x] ~~README: list every input of the earlier optimization pass, or point to `docs/baseline-optimizations.md`~~ (0047: the README was rewritten; `SETTINGS.md` lists the settings and how to go back)
- [x] ~~README: remove or restore the folders it mentions that are not in the repository~~ (0047)
- [ ] Add the notes that code comments of the earlier pass cite, if you still have them. Nine are not in the repository:
  - `docs/design_outer_fit_cache.md` (`incFSI.H`, `ghostVelocity.H`), `docs/design_fit_distribute.md` (`incFSI.H`, `incFSI_interface.cpp`), `docs/design_outer_fit_remote.md` (`incFSI.H`);
  - `docs/design_cut_fit_distribute.md` (`incFSI.H`, `incFSI_interface.cpp`), `docs/design_cut_fit_remote.md` (`incFSI.H`);
  - `docs/optimizations.md` (`Interface.H`), `docs/reproducibility.md` (`incFSI_AMR.cpp`), `docs/solver_tuning_plan.md` (`HypreIJ.cpp`), `docs/theory_lsq.md` (`MLPoisson_solve.cpp`).
  - The features of the earlier pass are written up from the code in `docs/baseline-optimizations.md`.
- [x] ~~The Round 0 study and the Round 0.5 conventions in `docs/`, and an index of the notes (`docs/README.md`)~~ (0021)
