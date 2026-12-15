# Round 1 results so far

Status: 2026-12-15, after patch 0017 (recorded in 0018). Each records patch updates this page.

## 1. In short

- **Same results.** Every patch was checked bitwise at np = 1 and np = 8 on the Threadripper, and locally at np = 1 and 2. One agreed exception (R1-3 part b, 0014): the default now gives results bitwise identical to `ghost.cut_fit_cache = 0` instead of the old default. Against the old default the difference is round-off: locally, at most 8e-15 in the velocities after 4 steps. `ghost.cut_fit_cache = 1` still reproduces the old default bit for bit.
  - A second agreed exception (R1-10, 0017): the modes files (`Output/modes/*.dat`) change at round-off level, because the modal analysis now uses a distributed least squares. All real modes print as before, and the values are more accurate than before. The flow output stays bitwise identical; `sph_method = serial` reproduces the old modes files byte for byte.
- **Time.** A single-rank run takes about a third of the time it took at the start, about 2.9 times faster. An 8-rank run is 3 to 4 times faster. The 96-rank cluster run (`drop-medium`) is 3.0 times faster: 276 s → 90.6 s.
- **Memory.** Locally, peak memory is a third lower than at the start. Patch 0014 alone saved 1.3 GB at np = 1 (`drop-small`) and about 190 MB per rank at np = 8. Patch 0017 lowered the worst rank's peak at np = 96 by 137 MB.
- **Where it came from.** The interface fits now take a fifth of the time they took at the start: the outer-layer fits (R1-1) and the cut-cell fits (R1-3). The modal analysis (R1-10) went from 133 s on one rank, with the other 95 waiting, to about 1 s spread over all ranks. The work no patch has touched costs what it cost before.

## 2. Same machine, same sitting

Claude's machine, nothing else running. The 32³ variant of `drop-small` ran 4 steps with a regrid, at np = 1 with the option A inputs. Each build ran twice, in alternating order (2026-12-13).

| build | run 1 | run 2 | peak memory (`VmHWM`) |
|---|---|---|---|
| 0008: the baseline's arithmetic | 101.8 s | 100.3 s | 2,559 MB |
| 0014 | 37.6 s | 35.9 s | 1,714 MB |

- **2.75 times faster, a third less memory.** The repeat runs of each build gave identical checkpoints.
- **0008 is the baseline plus profiler regions and the B9 fix.** It has the same arithmetic and the same speed as the baseline.
- **Both builds use TinyProfiler.** The 0008 build also pays for the per-cell profiler regions that 0012 switched off, a few percent of a run. A build without TinyProfiler never paid that, so its gain is slightly smaller.

## 3. Your runs (Threadripper, `drop-small`)

| ranks | baseline | 0009 | 0011 | 0013 | 0014 | 0017 |
|---|---|---|---|---|---|---|
| 1 | 877 s (busy machine); 515 s (option A pair, 2026-12-10) | 496 s | | 230 s | 193 s | **178.9 s** |
| 8 | 177 s | 113.8 s | 67.5 s | 65.3 s | 58.8 s | **41.9 s** |
| 96 (`drop-medium`, cluster) | 276 s / 280 s | | | | 221.6 s | **90.6 s** |

**Reading these across days.** Other jobs run on the Threadripper, so totals from different days do not compare directly. As a yardstick I use six regions that no patch has touched:
- the GMRES solve and setup;
- the Poisson assembly;
- the level-set right-hand side;
- the tube identification;
- the halo exchanges.

At np = 1 these regions took 119 s in the baseline run, 129 s in the 0009 run, and 70 s in the 0013, 0014 and 0017 runs. So the baseline run's machine was 1.70 times slower than in the later runs. The single regions spread from 1.5 to 2.2 times.
- **Scaled to the speed of the later runs, the baseline takes about 515 s.** That matches the option A baseline pair of 2026-12-10.
- **np = 1:** 515 s → 178.9 s, **2.9 times faster**. Given the spread of the yardstick, read this as 2.5 to 3.2 times.
- **np = 8:** the yardstick agrees to within 1 % for 0011, 0013 and 0014, and the Poisson step to within 1 % for 0017; the 0009 run was 1.5 times slower. There is no profile of the 177 s baseline run, so I cannot check that day. On paper the gain is 4.2 times; take it as 3 to 4 times.
- **np = 96** (cluster, nodes not shared): the yardstick agrees to within 3 % between the baseline, 0014 and 0017 runs, so the totals compare directly: 276 s → 222 s (0014) → 90.6 s (0017), **3.0 times faster**.
  - **0014:** the interface fits went from 82 s to 29 s per rank, but the modal analysis still took 133 s on one rank while the other 95 waited: 60 % of the wall time.
  - **0017:** the modal analysis takes 1.3 s on the slowest rank, and the waiting it caused has gone (section 6).

## 4. Where the gain came from (np = 1)

The baseline column is scaled by 1.70 to the speed of the 0014 run. "All passes" means the first pass after each interface move plus the later passes in the same step.

| phase | baseline (877 s run) | scaled | 0014 | 0017 | patches |
|---|---|---|---|---|---|
| Outer-layer velocity fits, all passes | 482.8 s | 284 s | 18.5 s | 18.4 s | R1-1 (0009), R1-1c (0013) |
| Cut-cell velocity fits, all passes | 176.8 s | 104 s | 47.6 s | 47.6 s | R1-3 a (0012), b (0014) |
| Cut-cell pressure fits, all passes | 39.9 s | 23 s | 14.3 s | 14.2 s | R1-3 a, b |
| **All interface fits** | **699.5 s** | **411 s** | **80.4 s** | **80.2 s** | five times faster |
| Modal analysis | | | 17.1 s | 3.2 s | R1-10 (0017) |
| Everything else | 176.8 s (with the modal analysis) | 104 s | 95.5 s | 95.5 s | not touched yet |
| **Whole run** | **876.3 s** | **515 s** | **193.0 s** | **178.9 s** | |

"Everything else" costs about what it did before, within the yardstick's spread. That is the check that the scaling is fair. (At np = 1 the modal analysis runs on the only rank, so 0017 saves only its own cost there, 14 s; at np = 8 and 96 it also ends the waiting of the other ranks.)

## 5. Memory (Threadripper, `drop-small`)

Values are min … max over the ranks. `VmRSS` is the memory held after step 8; `VmHWM` is the peak so far.

| run | `VmRSS` after step 8 | peak `VmHWM` |
|---|---|---|
| np = 1, 0013 | 6,651 MB | 7,156 MB |
| np = 1, 0014 | 5,373 MB | 5,832 MB |
| np = 1, 0017 | 5,373 MB | 5,832 MB |
| np = 8, 0011 | 925–942 MB per rank | 967–991 MB |
| np = 8, 0013 | 920–938 MB per rank | 957–1,007 MB |
| np = 8, 0014 | 709–771 MB per rank | 793–829 MB |
| np = 8, 0017 | 710–772 MB per rank | 793–817 MB |
| np = 8, 0017, `sph_method = serial` | 710–772 MB per rank | 798–828 MB |
| np = 96 `drop-medium`, 0014 (after step 12) | 428–607 MB per rank | 466–785 MB |
| np = 96 `drop-medium`, 0017 (after step 12) | 430–592 MB per rank | 466–648 MB |

- **No memory log of the baseline at this size:** the memory report came with 0011.
- **Locally the whole series saves a third** (section 2).
- **R1-1 already saved memory** (32³: 2,559 → 2,067 MB). It replaced the per-cell outer-layer weights with weights per pattern.
- **R1-10 (0017) changes nothing at `drop-small`** (the analysis's matrices, at most about 90 MB on one rank, are freed before the run's peak at the step-4 regrid), but at np = 96 it lowers the worst rank's peak by 137 MB: no rank holds all of the drop's points any more. The saving grows with the number of points.

Details: `docs/memory-profiles.md`, sections 3 and 5.

## 6. Where the time goes now (0017)

**np = 1, 178.9 s:**

| phase | time | share |
|---|---|---|
| Pressure Poisson step (`AMGPressurePoisson`); GMRES solve alone 31.6 s | 49.1 s | 27 % |
| Cut-cell velocity fits | 47.6 s | 27 % |
| Level set (`MI_levelset`) | 25.8 s | 14 % |
| Outer-layer fits; the weighted sums (`FIVC_layer_work`, R1-1b) are 16.1 s of it | 18.4 s | 10 % |
| Cut-cell pressure fits | 14.2 s | 8 % |
| Initialisation | 12.9 s | 7 % |
| Modal analysis (R1-10) | 3.2 s | 2 % |

**np = 8, 41.9 s:**

| phase | time | share |
|---|---|---|
| Cut-cell fits: first pass shared by all ranks, later passes on helper ranks | 6.3 + 7.6 s | 33 % |
| Pressure Poisson step; GMRES solve alone 9.1 s | 12.4 s | 30 % |
| Outer-layer fits; the weighted sums 3.6 s of it | 4.9 s | 12 % |
| Level set | 4.4 s | 11 % |
| Modal analysis, every rank | 0.45 s | 1 % |

With 0014 the modal analysis took 17.0 s on one rank, and the other seven waited for it: up to 11.1 s at the end-of-step time reduction and 10.1 s in `FillBoundary_finish`. With 0017 the largest `FillBoundary_finish` is 0.78 s.

**np = 96, `drop-medium`, 90.6 s** (cluster):

| phase | time | share |
|---|---|---|
| Interface velocity fits (`ComputeCutFaceVel`): outer layers 9.3 s, cut cells 8.5 s first pass, 10.5 s later passes | 31.0 s | 34 % |
| Pressure Poisson step; GMRES solve alone 19.9 s | 29.8 s | 33 % |
| Level set; reinitialisation 8.2 s of it | 13.2 s | 15 % |
| Two checkpoints | 2.3 s | 3 % |
| Modal analysis (slowest rank) | 1.3 s | 1 % |
| Regrid | 0.2 s | |

With 0014 the regrid took 30 s and the two checkpoints 12.6 s, mostly waiting for the analysis rank.

**What stands out now:**
- **np = 1 and 8:** the Poisson step and the cut-cell velocity fits, then the outer-layer weighted sums (R1-1b, next in Round 1).
- **np = 96: ranks waiting for each other at halo exchanges.** `FillBoundary_finish` takes 14.8 s on average and up to 19.9 s, inside the fits and the level set above. The interface work is spread very unevenly over the ranks: the outer-layer weighted sums take 0.004 s on some ranks and 5.2 s on others, the level-set right-hand side 0.02 s and 4.3 s. Ranks without interface work wait for those with it. Balancing that work is a Round 2 (MPI) item, and at this size the largest one.
