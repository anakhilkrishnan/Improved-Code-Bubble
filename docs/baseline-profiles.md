# Baseline profiles (2026-12-09)

First TinyProfiler runs of the two test cases, before any Round 1 change. Times are from `profile.txt` of run `a`; run `b` agrees closely (see section 1). "Inclusive" times contain everything called inside a region, so some rows of the tables below overlap.

## 1. Runs

| case | machine | ranks | steps | wall time, runs a / b | per step | checkpoints a vs b | `Data.dat` a vs b |
|---|---|---|---|---|---|---|---|
| `drop-small` (64³ base) | Threadripper PRO 5975WX, commit `44e7211` | 1 | 8 | 877 / 876 s | ~102 s | identical | differ: uninitialized ErrorCheck columns in the first row (B9) |
| `drop-medium` (128³ base) | 2 × Xeon Platinum 8268 (`cn[178-179]`), commit not recorded | 96 | 12 | 276 / 280 s | ~21 s | u, v, w, P identical on both levels; level-0 level-set files differ only in the order of the FABs; all data identical | identical |

- Timing repeats well: within 0.1 % at np = 1 and 1.5 % at np = 96. Patches that save a few percent will be measurable.
- Both runs of each pair took the same number of GMRES iterations with the same residuals in every solve.
- **The fine level covers the whole domain** in both test cases (system size 2,097,152 = 128³ from the start in `drop-small`; 16,777,216 = 256³ after the first regrid in `drop-medium`). With a 32-cell blocking factor, a 64³ or 128³ base grid is only 2–4 blocks across, and the band around the drop (radius 7 in a domain of ±8) touches every block. The 512³ production grid refines only a shell. So these profiles over-weight work done on the whole fine grid and show almost no coarse-level work; the interface work, which dominates, is represented faithfully. A production-size profile later will re-check the balance.

## 2. Single rank (`drop-small`, np = 1, 877 s)

| phase (inclusive) | time | share |
|---|---|---|
| **Outer-layer velocity fits, first pass after each interface move** (`FillInVelocityComponents()_outerlayers` in `MoveInterface`) | 435 s | 49.6 % |
| **Cut-cell velocity fits, first pass** (`FillInVelocityComponents()_cutcells` in `MoveInterface`) | 149 s | 17.0 % |
| — of which computing the weights for the fit cache (`coeffWeightsAll`) | 57 s | 6.5 % |
| Pressure Poisson step (`R_correction`) | 74.5 s | 8.5 % |
| — hypre GMRES solve / AMG setup | 45.9 / 4.1 s | 5.2 / 0.5 % |
| — matrix assembly (`MLPoisson::solve()_assemble`, `assembleSystem`) | 15.9 s | 1.8 % |
| Initialisation (before the time loop) | 53 s | 6.1 % |
| Level-set advection and reinitialisation (`MI_levelset`) | 48 s | 5.5 % |
| Fits on later passes, from cached weights (prediction, post-correction, RK stage 2, pressure) | ~42 s | ~4.8 % |
| Cut-cell pressure fits, first pass (`FillInGhostCLS` in `MoveInterface`) | 28 s | 3.2 % |
| Unprofiled work in `Program()` (spherical-harmonic modal analysis; see section 3) | 20.7 s | 2.4 % |
| Halo exchanges (`FillBoundary_nowait`, all phases) | 11.6 s | 1.3 % |
| FillPatch (`FillPatchAroundBox_vel`) | 9.2 s | 1.0 % |
| Per-step diagnostics (`WriteDataFile`) | 1.1 s | 0.1 % |
| Coarse/fine mask (`CFMask::define`) | below the profile's cut-off | < 0.1 % |

What the numbers say:
- **The first pass of the fits after each interface move is 70 % of the run** (435 + 149 + 28 s). The interface moves 16 times (8 steps × 2 RK stages). Each move refits about 217,000 outer-layer cells (117 µs each) and 39,000 cut cells (228 µs each, of which 91 µs computes the cache weights).
- **The existing fit caches work.** All later passes that reuse the weights cost about 42 s together, against 612 s for the first passes.
- **The Poisson solve itself (hypre) is 5 %.** AMG reuse keeps the setup at 0.5 %; a fresh setup after each regrid adds about 2 s (first solve of steps 4 and 8: 5.5 s instead of 3.4 s).
- **Whole-grid work is small at this size:** FillPatch, exchanges and masks add up to about 3 %. In the 512³ production grid the coarse level has 512 times more cells, so these items grow; they stay on the list but move down.

## 3. Many ranks (`drop-medium`, np = 96, 276 s)

**One rank does about 100 s of serial work while the other 95 wait.** That is about a third of the wall time.
- `incFSI::Program()` has an exclusive time (time not inside any named region) of 0.6 s on most ranks but 102.5 s on one rank.
- `leastSquares::factor` shows a maximum of 37.6 s against 10.4 s inside the interface phase. The extra 27 s on one rank comes from a large least-squares fit outside it.
- The other ranks' waiting time lands in whatever region holds their next collective call: `TubeIdentification` (average 74 s, minimum 3.5 s), `FillBoundary_finish` (maximum 93 s), `TagBoxArray::collate` (average 27 s), `ParallelCopy_finish` (maximum 43 s). These regions are not slow themselves.
- **The cause is `SpHModalAnalysis`** (spherical-harmonic modal analysis, `incFSI_interface.cpp:4807`). It runs every step (`write_modes_i = 1`) and has no profiler region. Each interface's cut points are gathered on one rank (interface 0 on rank 0, interface 1 on rank 1). That rank evaluates `boost::math::spherical_harmonic` for every point and mode and solves one dense least-squares problem with as many rows as cut points and 100 columns (`N_modes = 10`). The drop's rank does most of the work. Rank 0 then waits for it in the unprofiled `ReduceRealMax` of the per-step timer at the end of `Program()`'s loop. The profile shows both ranks with a large exclusive time.
- At np = 1 the same routine costs 20.7 s (2.4 %), because nobody waits for it.

Work that is well balanced across ranks:

| phase | time per rank |
|---|---|
| `FillInVelocityComponents` (all passes) | 82 s |
| — outer-layer fit weights, computed by all ranks (`distributeOuterFitWeights`) | 43 s |
| — cut-cell fit weights (`distributeCutFitWeights`) | 18 s |
| — evaluating the fits on helper ranks (`remoteEvalCutFits`, `remoteEvalOuterLayer`) | 17 s |
| Pressure Poisson step (`AMGPressurePoisson`) | 30 s (GMRES solve 18.6 s, AMG setup 4.9 s) |
| Level-set reinitialisation | 8 s |
| Two checkpoints (`N_out_files = 4`) | 12 s |

Per step: about 21 s; checkpoint steps take 11 s longer (steps 5 and 12); regrid steps take about 1.4 s longer (new AMG hierarchy).

## 4. Consequences for the plan

1. **R1-1 (reuse outer-layer fit weights when a cell's stencil pattern repeats) stays first.** It addresses half of the single-rank time. The gain depends on how often patterns repeat between interface moves, and within one move. The first step is to count that: a bitwise-safe counting mode, off by default.
2. **New item: spherical-harmonic modal analysis.** It is 2.4 % on one rank and about 35 % of the wall time at np = 96. Decided on 2026-12-09: its output must stay bitwise identical; how often it runs is open; it is parked for now because it is post-processing. It gets a profiler region with the next solver patch.
3. **R1-3 (cut-cell fit passes) is second for single-rank time** (17 %). Computing the cache weights alone is 6.5 %.
4. **R1-8 (Poisson assembly, 1.8 %) and R1-9 (level-set housekeeping, 5.5 %)** follow.
5. **R1-2, R1-4, R1-5, R1-6 and R1-7 (FillPatch, masks, CFMask, diagnostics, exchanges) move down.** They are small at test size, and will be re-checked against a production-size profile.

## 5. Open points from these runs (resolved the same day)

- **The level-0 level-set files of the np = 96 pair hold identical data.** `chk_diff.py` finds every value of every field identical in both checkpoints; only the order of the FABs inside the shared data files differs. Both baselines are therefore bitwise repeatable.
- **`Data.dat` of the np = 1 pair differs only in columns 36–46 of the first row** (the ErrorCheck values). `WriteDataFile` prints them before `ErrorFile` has computed them, so the first row shows uninitialized memory and later rows lag one step. This is bug B9 in `PROGRESS.md`; it affects the output file only.
- **The cluster copy of the code records no commit** (`commit: unknown` in `run_info.txt`). It will pull from the GitHub repository from now on, which ties every run to a source version.
- **The one locally changed file on the Threadripper was `GNUmakefile`** (local library paths). From now on the local paths are set only for the build and `GNUmakefile` is restored afterwards, so runs show no local changes.
