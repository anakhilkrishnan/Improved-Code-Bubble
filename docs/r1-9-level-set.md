# R1-9: the level-set code in kernel form

Status: patch 0026 (2026-12-22), with a fix in 0027: on AMReX 26.04 (your Threadripper) 0026 changed the bubble volumes in the last bits, because of how `ReduceOps` adds (section 9). With 0027 the output is identical to 0025's, here on AMReX 24.11 and 26.04 and on your Threadripper at np = 8 in both cases. Your runs, recorded in 0029: section 10. The cluster runs at np = 96 are to come.

The numerical method is unchanged: the same tube, the same WENO5 and first-order differences, the same pseudo-time reinitialisation with the same number of iterations. Only the way the code walks over the cells and stores its working values changed. Results are bitwise identical on the CPU, and the code is now in the form Round 3 needs (section 5).

## 1. What the level-set step does

Each step, on the finest level only (`incFSI::MoveInterface`, profiler region `MI_levelset`), for every advected interface:

1. **Tube identification** (`InterfaceAdvect::TubeIdentification`). Every cell gets a mask: 3 where |psi| < `L_BETA`, 2 where |psi| < `L_GAMMA`, 1 for cells next to one of those (any of the 26 neighbours), 0 elsewhere. The cells with masks 1–3 form the tube; each box keeps a list of them. Far from the tube, psi is set to ± the domain length.
2. **Transport** (`InterfaceAdvect::TubeAdvectLevelSet`): psi moves with the flow on the tube cells, with WENO5 differences where the mask is 3 and first-order differences elsewhere (HOUC5/HOUC3 with `HOUC = true`).
3. **Reinitialisation** (`Interface::LSReinit`, once per step): psi is brought back to a distance function by iterating a pseudo-time equation with a three-stage Runge–Kutta scheme. Each stage computes a right-hand side on every tube cell (`TubeComputeLevelSetRHS`), updates psi there and refills 3 ghost layers (`PhaseFieldBC(3)`). Cells next to the interface get an extra term that holds the interface in place. The iterations stop at a residual of 1e-6 or after `LS_Reinit.maxIter` iterations (20 in `drop-small`, 10 in `wall-small`).

**In your 0025 profiles every reinitialisation ran all of its iterations:** 960 right-hand sides for 16 reinitialisations in the drop (20 iterations × 3 stages each), 240 for 8 in the wall (10 × 3). The tolerance is never reached, so the cost of this step is set by `LS_Reinit.maxIter`. That is a numerical setting, yours to judge; R1-9 does not touch it.

## 2. Where the time went (your 0025 runs, np = 1)

| | `drop-small` | `wall-small` |
|---|---|---|
| level-set step (`MI_levelset`) | 25.85 s of 166.8 s (15.5 %) | 4.32 s of 112.9 s (3.8 %) |
| right-hand side, with `LSCIdentification` and `LSSum` | 17.21 s | 2.58 s |
| tube identification | 4.25 s | 1.07 s |
| the rest of the reinitialisation (start, stage updates, residual) | 1.6 s | 0.2 s |
| ghost fills of psi (`PhaseFieldBC`, exchanges included) | 1.99 s | 0.22 s |
| transport | 0.58 s | 0.16 s |

**What made these slow:**
- **The right-hand side** called the WENO5 routine out of line for every cell (it sits in another source file, so the compiler cannot merge it into the loop) and made 18 more out-of-line calls per cell to `Maximum2`/`Minimum2`. Before it, two more passes over the interface cells (`LSCIdentification`, `LSSum`) wrote two whole-level fields that the right-hand side then read back.
- **The tube identification** tested, for every cell outside the tube (most of the level), all 27 cells of its 3 × 3 × 3 block, each with a box iterator, a domain test and an absolute value. It also emptied the cell list and freed its memory at every call, then grew it again.
- **The start of each reinitialisation** made three passes over every cell of the level (`LSGammaIdentification`, `LSSIdentification`, and a square root per cell for the sign field), although only tube cells use any of it.

**And the memory:** the reinitialisation kept its working values in whole-level fields: `LS_Gamma`, `LS_S` (6 integers per cell), `LS_R`, `LS_Dealta`, `LS_Sum` and `LS_Source` (4 values per cell), 84 bytes per cell. Every level and every interface had them, although only the finest level's tube cells use them. In `drop-small` at np = 1 that is about 380 MB (2.36 million cells if level 1 covers the domain, as it does in the local 32³ variant; two interfaces).

## 3. What changed

All in `Src/Interface/`.

1. **One header of per-cell kernels, `LevelSetKernels.H`.** WENO5, HOUC5, HOUC3, the first-order differences, the right-hand side, the start values, the transport source and the volume fraction are forced-inline functions there, each defined once. The text of every expression is the text it replaces. `WENO5_LS`, `HOUC3_LS` and `HOUC5_LS` in `AdvectLS_helper.cpp` now call these (nothing calls them at present); `WENO3_LS` is unchanged.
2. **The right-hand side is one pass over the tube cells.** For a cell next to the interface it also computes what `LSCIdentification` and `LSSum` computed (the indicator delta and the sum of the neighbours across the interface), from the same values of psi, in registers. The two routines and their two fields are gone.
3. **The working values are kept per tube cell.** Each box holds, for its tube cells in list order, five numbers (right-hand side, sign at the start, psi at the start, psi at the start of the stage, the ratio r) and a 6-bit mask of the directions with a sign change at the start (`LS_Tube_`, `LS_SMask_`). They are sized at each reinitialisation and keep their capacity: 44 bytes per tube cell instead of 84 bytes per cell of every level. The start values are computed for the tube cells only (`LSReinitStart`, which replaces `LSGammaIdentification`, `LSSIdentification` and the sign fill).
4. **The stages are one pass each over the tube cells.** The last stage also takes the residual (a maximum) and stores psi as the next iteration's starting value; the copy pass at the start of every iteration is gone. The ghost fill that followed the last stage changes no valid cell, so taking the residual before it gives the same number.
5. **The tube identification** computes, for the box grown by one cell, a flag "|psi| < `L_GAMMA` and inside the domain", then widens it by one cell along x, then y, then z (three separable maximum filters, as in your reference code). A cell outside masks 2 and 3 with the widened flag set gets mask 1. That is 9 reads per cell instead of 27 iterator steps with a domain test each. The mask is written in one pass, without a separate `setVal`. The list keeps its capacity from call to call.
6. **The transport** computes its source per tube cell with the shared kernels, then adds it, as before.
7. **The domain-boundary mirror of psi** (`PhaseFieldBC`) is one kernel per face, in the old order of the faces (left, bottom, front, right, top, back). A face reads only cells on its inner side, so its cells are independent; a later face overwrites edge and corner cells as before.
8. **The volume sums** (`ComputeVolume`, both versions) compute the cell volume and 2ε once per call instead of once per cell. On the CPU they add the cells into one running sum with plain loops, in the old order; GPU builds use `ReduceOps` (since 0027; 0026 used `ReduceOps` on the CPU too, section 9).
9. **The cell lists** are `amrex::Gpu::DeviceVector`s, built by one helper (`lsk::appendCells`) in the box's cell order.

## 4. Why the results are bitwise identical

- **Every per-cell value is the same expression on the same numbers.** The kernels repeat the old expressions token for token; divisions stay divisions. The build has no `-march`, so no fused multiply-adds, and moving an expression into an inline function or computing it in a register instead of reading it back from a field does not change a double.
- **Only tube cells were ever read.** The whole-level fields held values for every cell, but the right-hand side, the stages and the residual read them only at tube cells. Away from the interface cells, delta and the sum were 0 (set once per reinitialisation), and so is r; the kernels use the same zeros.
- **The cells of a pass are independent.** A right-hand side reads psi around its cell and writes only its own value; a stage writes only its own cell, after every right-hand side of that stage is done. So the order in which cells are visited does not matter, and the lists still have the old order anyway: masks 3 and 2 in the box's cell order, then mask 1 (tube identification); masks 1–3 in the box's cell order (`LSReinitSplit`).
- **The residual is a maximum,** taken from 0 with the same comparison as before (`std::max`, which keeps the first value on ties and ignores NaN as the old `if (Residue < x)` did).
- **The mask is the same integer field:** the widened flag is the OR over the same 27 cells with the same test.
- **The volume sums** add the same terms in the same order: one running sum, box after box and cell after cell, in plain loops (0027). The order matters here, because the bubble's pressure follows from its volume.

## 5. Round 3 form

What is ready, by the conventions of `docs/round-0.5-portability-conventions.md`:
- **C1, C2:** every loop is a `[=]` kernel over a box or over a list (`ParallelFor`); `dx` is a `GpuArray`; members are copied to local constants; no shared temporaries.
- **C3:** the arithmetic is in forced-inline host/device functions in one header.
- **C6:** the residual goes through `ReduceOps` (a maximum, so any order gives the same value). The volume sums use `ReduceOps` on GPU builds only; on the CPU they stay plain loops, because `ReduceOps` does not promise an order (section 9).
- **C8:** the tube lists and the per-cell working values are flat device vectors (structure of arrays). On a GPU build `appendCells` counts the cells and fills the list with an exclusive scan (`Scan::PrefixSum`), which keeps the order. The scan branch is compiled and tested on the CPU with `-DINCFSI_LIST_SCAN` (section 6).
- **C9:** no whole-level working fields; the per-cell vectors keep their capacity.
- **C16:** the two `exit(1)` mask checks inside the per-cell loops are debug assertions now: the lists are built from masks 1–3 only, so they could not fire.

Still to do when the GPU and OpenMP builds come:
- `MFIter(…, TilingIfNotGPU())` and the OpenMP pragma (C5). The tube loops are per box, so OpenMP over boxes needs no change in them.
- One launch per box is fine on a CPU; on a GPU many small boxes may want fused launches (C7).
- The ghost fills: 3 per iteration of 3 layers over the whole level (Round 2, R2-10). `LS_Reinit.split_box` (your existing option, bitwise identical) already limits them to the boxes that hold tube cells.
- `AlgoimReinit` (`LS_Reinit.use_FMM = true`) is untouched.

## 6. Checks (local, against 0025)

| case | result |
|---|---|
| 32³ drop, np = 1 and 2 | identical (checkpoints, `Data.dat`, modes files) |
| `wall-small` with 5 levels, np = 1 and 2 | identical |
| 32³ drop, np = 2, `LS_Reinit.split_box = 16` (the split layout; 2 steps) | identical |
| 32³ drop, np = 1, `HOUC = true` (HOUC5/HOUC3 transport; 2 steps) | identical |
| scan-built lists (`-DINCFSI_LIST_SCAN`): 32³ drop np = 2, and with `split_box = 16` | identical |
| **0027, AMReX 26.04** (built like yours): 32³ drop np = 1 and 2, `wall-small` (5 levels) np = 1 and 2, drop np = 2 with `split_box = 16`, drop np = 1 with `HOUC = true` | identical to 0025 on 26.04 |
| 0027, AMReX 24.11: 32³ drop np = 1 and 2, `wall-small` np = 1 and 2 | identical to 0025 |
| 0026 as sent, AMReX 26.04, 32³ drop np = 1 | **different** from 0025 (psi by up to 1.4e-13, as in your runs): the cause of section 9 reproduced |

- **Compilers:** the drop and wall solvers build and run against AMReX 24.11 and 26.04 with no warnings from the changed files; the changed files also compile with `AMREX_DEBUG`.
- **The `HOUC` run differs from the default one** (as it should), so that path was really taken.

## 7. Time and memory (local, np = 1, two alternating pairs)

| | 32³ drop, 0025 | 32³ drop, R1-9 | `wall-small` (5 levels), 0025 | `wall-small`, R1-9 |
|---|---|---|---|---|
| level-set step (`MI_levelset`) | 3.19 / 3.31 s | 2.08 / 2.33 s (−32 %) | 1.03 / 1.12 s | 0.45 / 0.49 s (−56 %) |
| right-hand side (0025: with `LSCIdentification`, `LSSum`) | 2.02 / 2.05 s | 1.48 / 1.55 s (−26 %) | 0.32 / 0.33 s | 0.26 / 0.27 s (−18 %) |
| tube identification | 0.37 / 0.38 s | 0.055 / 0.061 s (−85 %) | 0.48 / 0.50 s | 0.055 / 0.058 s (−89 %) |
| peak memory (`/usr/bin/time`) | 1,616 MB | 1,577 MB (−39 MB) | 2,144 MB | 2,094 MB (−50 MB) |

- **The whole runs moved by −7 to +4 %**, within this machine's spread (hypre's solve alone varied by 10 % between pairs).
- **The memory saving is the removed fields:** 84 bytes per cell per level and interface; locally 47 MB for the drop (294,912 cells, two interfaces), of which 39 MB shows in the peak.
- **The right-hand side is now limited by its arithmetic:** about 45 ns per tube cell in a stand-alone test (WENO5 and first-order cells mixed), with 69 divisions in a WENO5 cell. Pairing the left and right sides of each direction in the two lanes of an SSE2 register gives the same bits and −20 % (37 ns), but needs a second, CPU-only version of the WENO5 code; not done.

## 8. What it may give on your machines, and the runs to do

**A guess from your 0025 profiles and the local ratios above:**
- `drop-small`, np = 1: the level-set step 25.9 → about 17 s, so −8 to −9 s of 167 s (5 %). Peak memory about −380 MB (5,794 → about 5,400 MB), the whole-level fields of two interfaces on two levels.
- `wall-small`, np = 1: −1.5 to −2.5 s of 113 s (about 2 %); memory −100 to −200 MB (one interface, more levels).
- np = 8: about −1.4 s of 41 s (drop), −0.4 s of 33 s (wall).
- np = 96: the level-set right-hand side sits on the few ranks that hold the interface (up to 4.3 s on one rank in the 0017 drop run), so a cut there also shortens the others' wait.

**Runs, after the patch:** Threadripper `drop-small` and `wall-small` at np = 1 and 8, against your 0025 runs, with profiles and memlogs; then the cluster np = 96 runs of both cases, against your 0022 runs (your plan, 2026-12-22). Rows to look at: `MI_levelset`, `Interface::Reinit()`, `Interface::TubeComputeLevelSetRHS()`, `InterfaceAdvect::TubeIdentification()`, and `HypreIJ::GMRES_solve` as the yardstick. The rows `Interface::LSCIdentification()`, `Interface::LSSum()` and `Interface::LSSIdentification()` are gone; `Interface::LSReinitStart()` is new, but too small to get a row of its own: the profile counts it under `Other`.

## 9. Your first runs of 0026, and the fix in 0027

**What you saw** (Threadripper, `drop-small` and `wall-small` at np = 1 and 8, 0026 against 0025): every field different at round-off level. psi by up to 3e-14 (drop) and 2e-11 (wall), the pressure by up to 9e-12 (drop) and 1.3e-8 (wall), where the solver's relative tolerance lets small changes grow. `Data.dat` already differed in the first row's volume columns.

**The cause: `ReduceOps` adds in a different order on AMReX 26.04.** 0026 moved the volume sums into `ReduceOps`, in its box form:
- In **AMReX 24.11** (my build and the cluster's) the CPU box form adds each cell straight into one running total that carries over from box to box. That is the order of the old `Vol_Diff_ +=` loop, so my checks were identical.
- In **AMReX 26.04** (your Threadripper build) it first sums each box into a fresh subtotal and then adds the subtotals. The terms are the same, but the roundings differ, so the volumes differ in the last bits.
- **The bubble's pressure follows from its volume,** so the difference reaches the flow and the level set at the first step.

My check against 26.04 was a compile-only check, so it could not see this; compiler flags were not the cause (your build has no FMA).

**The fix (0027):** on the CPU both volume sums are plain loops again, one running sum in the old order, so the result does not depend on how any AMReX version implements its reductions. GPU builds keep `ReduceOps` (round-off, the agreed Round 3 bar). Nothing else in 0026 depends on the order of a sum: the residual is a maximum, the cell counts are integers, and the per-cell passes are independent. The conventions note now says so in rule C6 (`docs/round-0.5-portability-conventions.md`).

**From now on** I also run the bitwise checks against a local AMReX 26.04, built like yours (`./configure`, the same compile flags), not only against 24.11.

## 10. Your runs (Threadripper, 2026-12-22)

**0027 against 0025 at np = 8: identical in both cases** (the checkpoints, `Data.dat` and, in the drop, both modes files; `Exec/results-p0027/`, the test script's first use). Your 0026 runs differed from 0025 at round-off before the fix (section 9), but their timings stand: 0027 changes only the order of one cheap sum.

**Time, 0025 → 0026** (slowest rank; files in `Exec/results-p0025/` and `Exec/results-p0026/`):

| | drop np = 1 | drop np = 8 | wall np = 1 | wall np = 8 |
|---|---|---|---|---|
| whole run | 166.8 → 156.4 s (−6.2 %) | 41.07 → 39.26 s (−4.4 %) | 112.9 → 113.4 s (+0.4 %) | 33.40 → 32.99 s (−1.2 %) |
| level-set step (`MI_levelset`) | 25.85 → 15.32 s (−41 %) | 4.45 → 2.50 s (−44 %) | 4.32 → 2.43 s (−44 %) | 0.96 → 0.58 s (−39 %) |
| right-hand side | 17.21 → 12.06 s | 2.53 → 1.54 s | 2.44 → 1.92 s | 0.54 → 0.43 s |
| tube identification | 4.25 → 0.56 s | 0.57 → 0.15 s | 1.07 → 0.14 s | 0.18 → 0.04 s |
| ghost fills of psi (`PhaseFieldBC`) | 1.99 → 1.73 s | 0.82 → 0.62 s | 0.22 → 0.14 s | 0.56 → 0.41 s |
| GMRES solve (untouched, the yardstick) | 31.77 → 31.48 s | 9.17 → 9.15 s | 42.02 → 42.76 s | 14.14 → 14.15 s |

- **The right-hand side's 0025 figure includes `LSCIdentification` and `LSSum`** in the drop. In the wall's 0025 profiles those two were too small to get rows of their own, so there it is the right-hand side alone.
- **The 0027 runs at np = 8** took 39.17 s (drop) and 32.95 s (wall), as 0026's did.
- **Against my guess (section 8):** the drop's level-set step came to 15.3 s at np = 1 against about 17 s, and the run −10.4 s against −8 to −9 s; at np = 8 −1.8 s against −1.4 s. The wall at np = 8 as guessed (−0.4 s).
- **The wall at np = 1 is noise:** the parts R1-9 changed fell by 1.9 s, and parts it did not touch rose by 2.4 s (hypre's solve +0.74 s, the Poisson assembly +0.40 s, hypre's setup +0.20 s, the cut-cell fits +0.25 s, the pattern step +0.18 s). The assembly does the same work in every run, so the machine was a few percent slower that day. With the level set at 4 % of this run, that hides the gain.
- **The level set is now 9.8 % of the drop at np = 1** (15.5 % before) and 2.1 % of the wall.
- **In the wall the interface sits on few ranks:** at np = 8 the right-hand side takes 0.43 s on the slowest rank and 0.25 s on average. Spreading that work is Round 2.

**Memory** (peak `VmHWM`; `Fab` = AMReX's arrays, high-water mark; per rank at np = 8):

| | drop np = 1 | drop np = 8 | wall np = 1 | wall np = 8 |
|---|---|---|---|---|
| `VmHWM`, 0025 → 0026 | 5,794 → 5,430 MB (−364) | 786–811 → 754–773 MB | 4,878 → 4,766 MB (−112) | 564–765 → 544–751 MB |
| `Fab`, 0025 → 0026 | 1,996 → 1,618 MB (−378) | 249 → 202 MB | 1,827 → 1,584 MB (−243) | 202–249 → 176–216 MB |

- **The drop's `Fab` saving, 378 MB, is the size of the removed whole-level fields** (about 380 MB, section 2). The 0027 runs at np = 8 peak within 2 MB of 0026's.

**Still to come:** the cluster runs at np = 96, both cases, with the current `main`, against your 0022 runs (your plan).
