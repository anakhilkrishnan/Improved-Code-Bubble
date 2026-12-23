# The original code against today's: time, memory and results

Status: 2026-12-23. Your runs of the original code, from before the "Improved Code Bubble" version this project started from: `wall-small` on the Threadripper at 1 and 8 ranks, 8 steps. The question: how much of the time saved was bought with memory? Files: `Exec/results-oldcode/`.

## 1. In short

- **Time:** 645.5 → 112.6 s at 1 rank (5.7 times faster), 165.6 → 33.65 s at 8 ranks (4.9 times).
- **Memory:** the process peak rose from 3,461 to 4,773 MB at 1 rank (+38 %), and on the busiest of 8 ranks from 493 to 747 MB (+52 %).
- **Results:** the same to within the pressure solver's tolerance.
- **How much memory bought:** with all stored data switched off, today's code is 2.2 times slower here and peaks 1.66 GB lower (section 4). Applied to your 1-rank run, that is a time of about 250 s. So of the 533 s saved, **about a quarter (some 140 s) is paid for with memory, and about three quarters (some 400 s) is not**. This is an estimate: the factor was measured on another machine, over 4 steps instead of 8.

## 2. The three versions

`wall-small`, Threadripper, 1 thread per rank. Memory is the process peak (`VmHWM`), smallest to largest rank.

| version | time, 1 rank | time, 8 ranks | peak, 1 rank | peak per rank, 8 ranks | AMReX's arrays at their peak, 1 rank |
|---|---|---|---|---|---|
| original code | 645.5 s | 165.6 s | 3,461 MB | 433–493 MB | 1,675 MB |
| as this project received it (0008) | 206.4 s | 45.5 s | 5,423 MB | 704–809 MB | 1,813 MB |
| p0033, before the threading | 112.6 s | 33.65 s | 4,773 MB | 548–747 MB | 1,584 MB |

- **The memory was added before this project.** The earlier pass took 3.1 times off the time at 1 rank and added about 2 GB. The patches since then took off another 1.8 times and gave back 650 MB.
- **The increase lies outside AMReX's arrays,** which are 5 % smaller than in the original code. It is the stored fits, stencil patterns and AMG hierarchy.
- **The machine ran at the same speed:** `ComputeIntermediateVelocity()`, which no patch had changed by p0033, took 1.441 s in the original run and 1.443 s in p0033. The AMReX and hypre builds behind the original code's runs are not recorded in the files.

## 3. Where the time went

Inclusive times in seconds; at 8 ranks the average over the ranks. "Share" is the part of the total saving.

| | 1 rank: original | p0033 | faster | share | 8 ranks: original | p0033 | faster | share |
|---|---|---|---|---|---|---|---|---|
| velocity fits (`FillInVelocityComponents`) | 412.8 | 30.1 | 13.7× | 72 % | 105.2 | 8.8 | 11.9× | 73 % |
| pressure fits (`FillInGhostCLS`) | 59.8 | 5.2 | 11.6× | 10 % | 14.0 | 1.0 | 14.1× | 10 % |
| pressure solve (`MLPoisson::solve`) | 139.1 | 62.0 | 2.2× | 14 % | 38.2 | 18.8 | 2.0× | 15 % |
| everything else | 33.8 | 15.4 | 2.2× | 3 % | 8.2 | 5.0 | 1.6× | 2 % |
| **whole run** | **645.5** | **112.6** | **5.7×** | | **165.6** | **33.65** | **4.9×** | |

**Waiting at 8 ranks:** in the original code the ranks spent 58 s on average (35 % of the run; 24 to 99 s) in `FillBoundary_finish()`, mostly waiting for the ranks that hold the interface. In p0033 it is 2.1 s.

## 4. What each kind of stored data costs and saves

Today's switches turn each one off. Run locally on 2026-12-23: the full `wall-small` grid, 1 rank, 4 steps, the code of 0036 (before the threading), AMReX 24.11 with the memory profiler. The default was run twice: 134.2 and 134.9 s, the same peak.

| switched off | time | extra time | process peak | memory freed | results |
|---|---|---|---|---|---|
| nothing (default) | 134.5 s | | 4,769 MB | | |
| outer-layer patterns (`ghost.outer_fit_cache = 0`) | 235.3 s | +101 s | 4,153 MB | 616 MB | round-off |
| AMG hierarchy reuse (`hypre.amg_reuse = 0`; also ends the index cache) | 178.9 s | +44 s | 4,737 MB | 32 MB | solver tolerance |
| cut-cell factorizations (`ghost.cut_fit_cache = 0`) | 149.9 s | +15 s | 3,818 MB | 951 MB | identical |
| Poisson index cache (`poisson.index_cache = 0`) | 131.7 s | −3 s | 4,619 MB | 150 MB | identical |
| all four | 298.6 s | +164 s | 3,111 MB | 1,658 MB | solver tolerance |

- **The outer-layer patterns and the AMG reuse are the bargains:** together about 145 s here for about 650 MB.
- **The cut-cell factorizations are the expensive ones:** the most memory for the least time. Your 0019 runs say the same: without them, 121.0 → 144.7 s and 4,931 → 3,955 MB at 1 rank, 34.9 → 39.1 s at 8 ranks. **If a run is short of memory, `ghost.cut_fit_cache = 0` is the first switch to turn:** about 1 GB less at 1 rank, bitwise identical results.
- **The index cache saves no time in this test** (3 s is close to the noise) and holds 150 MB. At many ranks it also saves communication, so it is worth a test on the cluster before changing anything.
- **Without any stored data** today's code peaks at 3,111 MB, about 10 % below the original's 3,461 MB (different machines and library builds).
- **What the switches do not show:** why the remaining three quarters came. It is the code between the two versions as a whole (cheaper fits, assembly, level set, less waiting); the original's profile has no regions fine enough to divide it further.

## 5. Results: the same

Your compares put the original code against p0022 (checkpoints at steps 5 and 8, `Data.dat`). Largest difference over all levels and both checkpoints:

| | 1 rank | 8 ranks |
|---|---|---|
| pressure (values up to about 100) | 6.2e-8 | 1.5e-7 |
| velocities (values up to about 2) | 1.1e-9 | 1.6e-9 |
| bubble level set | 2.9e-10 | 1.7e-10 |

- **Every value differs, and none by more than expected.** The pressure solve stops at a relative tolerance of 1e-10, and the original takes another path to it: fluid cells only in the matrix, and a new AMG hierarchy for every solve. Today's code run at 1 and at 2 ranks differs from itself by as much (pressure 1e-7, velocities 5e-9: `docs/bubble-wall.md`, section 4).
- **`Data.dat` differs in nearly every column partly because of its format:** the original writes 9 digits, today's code 17. In the lines the compare prints, the values agree to the digits the original wrote; the exceptions are two centroid coordinates of about 1e-16, which are zero but for round-off.
- **Not covered:** the drop case, and longer runs.
