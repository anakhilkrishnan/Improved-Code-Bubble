# Round 1 results so far

Status: 2026-12-13, after patch 0014. Each records patch updates this page.

## 1. In short

- **Same results.** Every patch was checked bitwise at np = 1 and np = 8 on the Threadripper, and locally at np = 1 and 2. One agreed exception (R1-3 part b, 0014): the default now gives results bitwise identical to `ghost.cut_fit_cache = 0` instead of the old default. Against the old default the difference is round-off: locally, at most 8e-15 in the velocities after 4 steps. `ghost.cut_fit_cache = 1` still reproduces the old default bit for bit.
- **Time.** A single-rank run takes about 40 % of the time it took at the start, 2.5 to 2.75 times faster. An 8-rank run is 2 to 3 times faster.
- **Memory.** Locally, peak memory is a third lower than at the start. Patch 0014 alone saved 1.3 GB at np = 1 (`drop-small`) and about 190 MB per rank at np = 8.
- **Where it came from.** The interface fits now take a fifth of the time they took at the start: the outer-layer fits (R1-1) and the cut-cell fits (R1-3). The work no patch has touched costs what it cost before.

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

| ranks | baseline | 0009 | 0011 | 0013 | 0014 |
|---|---|---|---|---|---|
| 1 | 877 s (busy machine); 515 s (option A pair, 2026-12-10) | 496 s | | 230 s | **193 s** |
| 8 | 177 s | 113.8 s | 67.5 s | 65.3 s | **58.8 s** |

**Reading these across days.** Other jobs run on the Threadripper, so totals from different days do not compare directly. As a yardstick I use six regions that no patch has touched:
- the GMRES solve and setup;
- the Poisson assembly;
- the level-set right-hand side;
- the tube identification;
- the halo exchanges.

At np = 1 these regions took 119 s in the baseline run, 129 s in the 0009 run, and 70 s in both the 0013 and the 0014 runs. So the baseline run's machine was 1.70 times slower than in the 0013 and 0014 runs. The single regions spread from 1.5 to 2.2 times.
- **Scaled to the speed of the 0014 run, the baseline takes about 515 s.** That matches the option A baseline pair of 2026-12-10.
- **np = 1:** 515 s → 193 s, **2.7 times faster**. Given the spread of the yardstick, read this as 2.4 to 3 times.
- **np = 8:** the yardstick agrees to within 1 % for 0011, 0013 and 0014; the 0009 run was 1.5 times slower. There is no profile of the 177 s baseline run, so I cannot check that day. On paper the gain is 3.0 times; take it as 2 to 3 times.

## 4. Where the gain came from (np = 1)

The baseline column is scaled by 1.70 to the speed of the 0014 run. "All passes" means the first pass after each interface move plus the later passes in the same step.

| phase | baseline (877 s run) | scaled | 0014 | patches |
|---|---|---|---|---|
| Outer-layer velocity fits, all passes | 482.8 s | 284 s | 18.5 s | R1-1 (0009), R1-1c (0013) |
| Cut-cell velocity fits, all passes | 176.8 s | 104 s | 47.6 s | R1-3 a (0012), b (0014) |
| Cut-cell pressure fits, all passes | 39.9 s | 23 s | 14.3 s | R1-3 a, b |
| **All interface fits** | **699.5 s** | **411 s** | **80.4 s** | five times faster |
| Everything else | 176.8 s | 104 s | 112.6 s | not touched yet |
| **Whole run** | **876.3 s** | **515 s** | **193.0 s** | |

"Everything else" costs about what it did before, within the yardstick's spread. That is the check that the scaling is fair.

## 5. Memory (Threadripper, `drop-small`)

Values are min … max over the ranks. `VmRSS` is the memory held after step 8; `VmHWM` is the peak so far.

| run | `VmRSS` after step 8 | peak `VmHWM` |
|---|---|---|
| np = 1, 0013 | 6,651 MB | 7,156 MB |
| np = 1, 0014 | 5,373 MB | 5,832 MB |
| np = 8, 0011 | 925–942 MB per rank | 967–991 MB |
| np = 8, 0013 | 920–938 MB per rank | 957–1,007 MB |
| np = 8, 0014 | 709–771 MB per rank | 793–829 MB |

- **No memory log of the baseline at this size:** the memory report came with 0011.
- **Locally the whole series saves a third** (section 2).
- **R1-1 already saved memory** (32³: 2,559 → 2,067 MB). It replaced the per-cell outer-layer weights with weights per pattern.

Details: `docs/memory-profiles.md`, section 3.

## 6. Where the time goes now

**np = 1, 193 s:**

| phase | time | share |
|---|---|---|
| Pressure Poisson step (`AMGPressurePoisson`); GMRES solve alone 31.6 s | 49.1 s | 25 % |
| Cut-cell velocity fits | 47.6 s | 25 % |
| Level set (`MI_levelset`) | 25.9 s | 13 % |
| Outer-layer fits; the weighted sums (`FIVC_layer_work`, R1-1b) are 16.1 s of it | 18.5 s | 10 % |
| Modal analysis (`SpHModalAnalysis`, R1-10, parked) | 17.1 s | 9 % |
| Cut-cell pressure fits | 14.3 s | 7 % |
| Initialisation | 14.4 s | 7 % |

**np = 8, 58.8 s:**

| phase | time | share |
|---|---|---|
| Modal analysis on one rank (maximum) | 17.0 s | 29 % |
| Cut-cell fits: first pass shared by all ranks, later passes on helper ranks | 6.3 + 7.8 s | 24 % |
| Pressure Poisson step | 12.3 s | 21 % |
| Outer-layer fits | 4.8 s | 8 % |

- **At np = 8 the modal analysis is now the largest single item.** The other seven ranks wait for it, and their waiting lands in other regions:
  - the end-of-step time reduction, up to 11.1 s;
  - `FillBoundary_finish`, up to 10.1 s;
  - the copy during regrid, up to 3.8 s.
