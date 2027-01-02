# Round 3: the cut-cell fits in reduced form (`ghost.cut_fit_cache = 3`)

Status: 2026-12-25, 0048. All inputs files set `ghost.cut_fit_cache = 3` (your decision of 2026-12-24). The code's own default is still 2, with unchanged results, until the balance over many ranks is tested on the cluster (section 9). Your Threadripper results: section 7, and with MPI only at the size of the `-medium` cases, section 9.5. Going back: `SETTINGS.md`.

## 1. In short

- **The same least-squares fits, solved in another order.** The number of fluid cells in a stencil (112–255 in the test cases) drops out of all matrices: what is left has at most 30 rows and 16 columns.
- **9 to 10 times faster here:** all cut-cell fits together take 26.0 → 2.9 s (`drop-small`) and 10.2 → 1.0 s (`wall-small`), 1 rank × 2 threads, 4 steps.
- **On your Threadripper's 32 cores** the whole run is 31–35 % (drop) and 13–14 % (wall) faster (section 7).
- **Memory:** the process peak at 1 rank falls from 5,483 to 2,877 MB (`drop-small`) and from 4,796 to 3,855 MB (`wall-small`). A cut cell keeps 2–3 KB instead of about 70 KB.
- **No messages between ranks:** the fits are cheap enough for every rank to do its own, so the spreading of the work (`distributeCutFitWeights`, `remoteEvalCutFits`) is not used. What that means for the balance: section 9.
- **Results move by at most 1e-10** of a field's largest value in the test cases, no more than with another rank count, and the difference does not grow over 40 steps. GMRES iterations are the same, or one more over a whole run.
- **For the GPU:** the new code works on plain arrays of fixed size, allocates nothing in the fits and calls no library.

## 2. The idea

Each cut cell has two fits per geometry (`docs/r1-3-cut-cell-fits.md`, section 1): the velocity near the interface as a divergence-free quadratic polynomial without tangential stress at the interface, and the pressure as a quadratic polynomial that takes the interface pressure at each crossing. Both use the same N fluid cells, all with weight 1.

1. **Three polynomials instead of one vector field.** Today the divergence condition is used to eliminate 4 of the 30 coefficients of u, v and w, which couples everything into one (3N + 2m) × 26 problem (m: interface crossings of the cell). Kept as conditions instead, u, v and w are three separate polynomial fits over the same points, tied by 4 + 2m linear conditions (4 for the divergence, 2 per crossing for the stress).
2. **One small matrix for all of them.** The three fits and the pressure fit share the N × 10 matrix V of the basis (1, x, y, z, x², xy, y², xz, yz, z²) at the stencil cells. The offsets are whole cells, so VᵀV has integer entries: it is exact, and it is a sum of 35 integers over the stencil. Its Cholesky factor R (10 × 10) is all that the stencil contributes.
3. **The conditions are a projection.** In the coordinates given by R, the solution with the conditions is the separate fits with the part along the conditions removed: a QR factorization of a 30 × (4 + 2m) matrix.
4. **Only the numbers a pass uses.** A pass takes from the velocity fit the three ghost velocities and the normal stress at each crossing: 3 + m numbers, each a fixed linear function of the stencil velocities.
5. **The weights are polynomials.** The weight of a stencil cell in such a number is the basis at its offset times 10 coefficients per velocity component. So 30 × (3 + m) coefficients are kept instead of 3N × 26 weights or the factorizations, and a pass is: sum the 10 basis functions times u, v and w over the stencil, then a 30 × (3 + m) product. The pressure pass is one weighted sum with the interpolation weights that the Poisson matrix needs anyway.

In exact arithmetic this is the solution of today's fit. The formulas are at the top of `Src/ghostValueComputation/cutFitPoly.H`.

**What a cut cell keeps:** 30 × (3 + m) coefficients (1.0–1.4 KB), the stencil as 2-byte indices (0.3 KB) and the interpolation weights (1.1 KB, as before); since 0048 also the sums of its latest passes, for the measured values of section 4 (0.3 KB).

## 3. Accuracy: checked against quad precision

Real fits recorded from local runs (3 steps of the drop and the wall), each also solved in 128-bit arithmetic. "Reduced" is the solver's own new code. The error of the outputs, as a share of the largest value the weights could give:

| fit | drop (2,849 fits): median | worst | wall (2,599 fits): median | worst |
|---|---|---|---|---|
| velocity, today | 1.3e-16 | 2.5e-15 | 1.2e-16 | 9.0e-15 |
| velocity, reduced | 7.6e-16 | 4.2e-15 | 6.9e-16 | 8.3e-15 |
| pressure weights, today | 3.3e-15 | 1.7e-13 | 4.8e-15 | 4.5e-12 |
| pressure weights, reduced | 2.3e-15 | 2.2e-14 | 2.5e-15 | 7.1e-14 |

- **Both velocity fits are accurate to rounding.** The reduced pressure weights are 8 to 60 times more accurate in the worst case.
- **Forming VᵀV is safe here** although it squares the condition number: it is formed exactly, and in all 103,140 recorded fits its smallest relative pivot was above 1e-3. The conditions were well apart too: relative pivots above 1e-2.

## 4. What the switch does

- **`ghost.cut_fit_cache = 3`** uses the reduced fits for `PORDER = 3`. The pressure part applies to interfaces with a given pressure (as in all inputs here); others keep the direct pressure fit.
- **Cells that keep today's fit, uncached:** fewer than 10 stencil cells (as today, lower-order fits), stencil cells that do not determine a quadratic polynomial (a relative pivot of VᵀV below 1e-10; section 6), or conditions that depend on each other (never seen).
- **Threads:** each cut cell is independent, as before. Any thread count gives the same bits.
- **How well the fits meet their conditions at the interface is measured,** as with the older settings (0048; versions 0045 to 0047 printed 0 instead, a mistake: a value that looks measured must be). Once per step the coefficients of both polynomials are solved for, from the sums of the latest passes, and the polynomials are evaluated at the crossings: pressure against the interface pressure, and the stress along the two tangents. This feeds `Max_P_Comp` and `Max_Vel_Comp` in `Data.dat`, the log line "Errors, max and L2 in enforcing constraint" and the fifth column of `Output/Interface-*.dat`. If a fit could not be repeated it would show as `inf`.
- `ghost.cut_fit_distribute`, `cut_fit_remote` and `cut_fit_cache_verify` have no effect with 3.

## 5. Checks here (local, 2 cores)

| check | result |
|---|---|
| default (2) against the code of 0042, drop and wall at 1 and 2 ranks; settings 0 and 1, drop at 1 rank | identical |
| 3: drop at 1 rank × 1, 2, 3 threads and 2 ranks × 1, 2; wall at 1 × 1, 2 and 2 × 1, 2 | identical at every thread count |
| 3: with and without OpenMP (AMReX 24.11); AMReX 26.04, drop and wall at 1 and 2 threads | identical |
| 3 against 2, local drop, 4 steps | 9.1e-11 of the largest velocity, 6.4e-12 of the pressure |
| 3 against 2, local wall, 4 steps | 3e-14 |
| 3 against 2, `drop-small` and `wall-small` at full size, 4 steps | 9.5e-12 and 8.2e-11; the same iterations |
| 1 against 2 ranks, 4 steps | with 3: 7.6e-11 (drop), 9.0e-10 (wall); today: 1.7e-10 and 9.7e-10 |
| 1 against 4 ranks, 4 steps | with 3: 1.3e-10 (drop), 1.5e-9 (wall) |
| 3 against 2, local drop, 40 steps | 1.5e-11 at the last step, the same iterations (720 in 80 solves); today's setting at 1 against 2 ranks: 8.4e-11 |

**The measured values** (0048; largest over the 4 steps, local cases at 2 ranks):

| | drop, `Max_P_Comp` | drop, `Max_Vel_Comp` | wall, `Max_P_Comp` | wall, `Max_Vel_Comp` |
|---|---|---|---|---|
| code of 0008 | 7.8e-15 | 4.2e-18 | 3.1e-13 | 3.1e-17 |
| 2 | 4.4e-15 | 3.3e-18 | 2.0e-13 | 2.4e-17 |
| 3 | 4.9e-15 | 2.5e-18 | 2.1e-13 | 2.8e-17 |

- **It is the polynomial the solver uses:** its value at the cut cell and its normal stress agree with the ones the passes set to 1e-13 of the largest, in every pass of both cases (scratch build).
- **It shows an error:** with the polynomials evaluated off the crossings by one millionth of the distance, `Max_P_Comp` rises to 4e-7 (drop) and 5e-6 (wall).
- **It costs** 1.4 % of the run in `drop-small` and 0.3 % in `wall-small` (1 rank × 2 threads, 4 steps, two runs each). The times in sections 1, 7 and 9 are from before it.

**Time and memory here** (full size, 1 rank × 2 threads, 4 steps, one run each; 0045):

| | drop, today | drop, reduced | wall, today | wall, reduced |
|---|---|---|---|---|
| velocity fits (`FillInVelocityComponents()_cutcells`) | 20.2 s | 2.4 s | 7.7 s | 0.8 s |
| pressure fits (`FillInGhostCLS()`) | 5.8 s | 0.5 s | 2.4 s | 0.2 s |
| whole run | 94.1 s | 71.7 s | 98.7 s | 88.1 s |
| process peak | 5,483 MB | 2,877 MB | 4,796 MB | 3,855 MB |

## 6. Found on the way: films one or two cells thick

With a bubble 0.4 cells from a no-slip wall, 204 of 13,502 recorded fits had their stencil cells in only one or two layers above the wall (16 of 12,975 with the bubble 0.16 cells away). A quadratic polynomial is not determined by such points, so the velocity and pressure fits have no unique solution there. Today's fit does not notice: it returns values made of amplified round-off.

- **It shows between two runs of today's code:** 1 against 2 ranks differ by 4e-4 (0.4 cells) and 2e-4 (0.16 cells) of the largest value in the fluid after 8 steps. With the bubble 1.3 cells away: 5e-10.
- **The reduced form recognises these cells** and hands them to today's fit, so it neither cures nor worsens this: 3 against 2 differ by 2e-4 and 7e-5 there.
- **A cure would be a change of the method in those cells** (for example a linear fit in the direction that is not resolved): your decision. It matters only when a film gets that thin, as at the end of a collapse onto a wall.

## 7. Your Threadripper runs (2026-12-24)

Commit 7eea6f6, files in `Exec/results-hypre-omp/` (names with `poly`). Whole run in seconds, before (0042–0044, the same launch line) and with the reduced fits:

| ranks × threads | hypre, boxes | drop, before | drop, reduced | wall, before | wall, reduced |
|---|---|---|---|---|---|
| 8 × 1 | today's, 32³ | 38.3 | 25.5 | 32.8 | 28.5 |
| 8 × 4 | today's, 32³ | 22.5 | 17.7 | 25.7 | 23.6 |
| 32 × 1 | today's, 32³ | 12.95 | 8.88 | 12.37 | 10.80 |
| 16 × 2, bound | OpenMP, 32³ | 13.02 | 8.98 | 11.46 | 9.97 |
| 8 × 4, bound | OpenMP, 32³ | 14.05 | 9.13 | 11.79 | 10.18 |
| **16 × 2, bound** | **OpenMP, 64³** | 12.20 | **8.36** | 11.16 | **9.67** |
| 8 × 4, bound | OpenMP, 64³ | 12.73 | 8.56 | 13.43 | 11.74 |

- **On 32 cores the drop is 31–35 % faster and the wall 13–14 %.** The best mix is still 16 × 2 with 64³ boxes. Against 32 × 1 before OpenMP hypre and these fits: 12.95 → 8.36 s and 12.37 → 9.67 s.
- **Results as expected:** the largest difference from the 8 × 1 run of p0042 is 7.3e-12 (drop) and 9.5e-11 (wall) at 8 × 1, where only the fits differ, and at most 4.9e-11 and 3.0e-9 in the other runs (4.7e-11 and 3.1e-9 before). GMRES iterations: the same in every wall run, and in the drop except at 8 × 1 and 8 × 4 with today's hypre, 163 instead of 162.
- **Threads:** the 8 × 1 and 8 × 4 runs with today's hypre show the same differences from p0042 in every field.
- **Memory,** the largest process peak: drop 733 → 395 MB per rank at 8 × 1 and 243 → 160 MB at 32 × 1; wall 749 → 628 MB and 322 → 289 MB.

**The default (2) after 0045** (p0045, `Exec/results-p0045/`): 8 × 1 identical to p0042 and 8 × 4 identical to 8 × 1, drop and wall.

**Commands** (the first builds; the inputs now set 3 themselves):

```bash
cd Exec && bash test_this_patch_on_threadripper.sh --np 8 --threads "1 4"
H=/data/mahesh/softwares/hypre-2.30.0-omp/src/hypre
bash test_hypre_openmp_on_threadripper.sh --hypre-omp $H --runs "8x1o 8x4o 32x1o 16x2b 8x4b" --set "ghost.cut_fit_cache=3" --label poly
bash test_hypre_openmp_on_threadripper.sh --hypre-omp $H --runs "16x2b 8x4b" --set "ghost.cut_fit_cache=3 amr.max_grid_size=64" --label poly-m64
```

## 8. What can follow

- **The outer-layer fits** are the same kind of fit with only the 4 divergence conditions, and their dictionary of stored weights is the next large block of memory (616 MB in `wall-small` at 1 rank: `docs/original-code.md`, section 4). The same reduction applies: 90 numbers per pattern instead of 9N, or no dictionary at all. They are also the largest source of imbalance today (section 9.4).
  *(Done in 0072, without a dictionary: `ghost.outer_fit_reduced`, `docs/r3-gpu-port.md`, section 8.18. Default in GPU builds only.)*
- **On the GPU** the cut cells become one loop over a list, each with small arrays of fixed size. What is still missing for that is the storage: today the coefficients sit in a vector per cut cell, on the GPU they belong in one array for all.

## 9. Load balance over the ranks

**The question.** Cut cells sit on the few ranks whose boxes the interface passes through. Today's code spreads their fits evenly over all ranks and pays for it with messages. The reduced fits stay on the rank that holds the cell. With many ranks, do the others wait for it?

### 9.1 Measured on the Threadripper

At 32 ranks, seconds per rank over the run (from your profiles, with the report of `Exec/test_cut_fit_balance.sh`):

| | drop, today | drop, reduced | wall, today | wall, reduced |
|---|---|---|---|---|
| all cut-cell work, busiest rank | 4.38 | 0.36 | 1.88 | 0.28 |
| of it the exchange between ranks | 1.25 | none | 0.63 | none |
| busiest rank over average rank | 1.3 times | 1.3 times | 2.9 times | 3.0 times |
| busiest less average rank: what the imbalance costs | 0.03 | 0.08 | 0.07 | 0.16 |
| the same, share of the run | 0.3 % | 0.9 % | 0.6 % | 1.5 % |
| waiting in the exchanges, average rank | 1.28 | 1.29 | 2.47 | 2.58 |

- **The imbalance is real** (in the wall the busiest rank has 3 times the average) **but small in seconds,** because the work itself is small. The waiting time hardly moved.
- **The busiest rank now does less for its cut cells in total than it spent on the exchange alone.**

### 9.2 Why it does not turn around at more ranks

**Even today the rank that holds a cut cell keeps part of the work:** it finds the stencil, describes the cell to the helper, and in every pass builds the right-hand side, sends it, and applies the answer. That part is as unevenly spread as the cells. I timed it alone (scratch build, local cases at 2 ranks, MPI calls and the fits of others left out, the better of two runs):

| own work of the busiest rank | today | reduced |
|---|---|---|
| drop | 1.58 s | 0.73 s |
| wall | 0.86 s | 0.43 s |

So per cut cell the holding rank does about **half** of what it does today, before any message and any fit done for others. This does not depend on the number of ranks: wherever the cells sit, the busiest rank gets less to do, not more. What can still differ on the cluster is the ratio itself, with another processor and compiler.

### 9.3 Expected on the cluster

**At 96 ranks,** from your 0022 profiles. The region `FillInVelocityComponents()_cutcells` counts the holding rank's work per cut cell in both codes, and in all 14 pairs of Threadripper runs the reduced form takes 1.6–2.1 times as long in it (2.05 on average at 1 thread). Applied to the cluster's times:

| 96 ranks, seconds over the run | `wall-medium` (115.6 s) | `drop-medium` (89.6 s) |
|---|---|---|
| all cut-cell work today, average rank | 26.8 | 21.1 |
| of it the exchange | 12.8 | 10.4 |
| reduced, busiest rank (predicted) | about 2.6 | about 2.4 |
| cost of the imbalance (predicted) | about 0.9 (1 %) | about 1.2 (1.7 %) |

That would make both runs about 20 % faster. It is a prediction, not a measurement.

**At more ranks** I counted the cut cells per rank: AMReX's own grid generator with a spherical bubble in `wall-medium`'s grids (128 cells per radius, as in your production runs), cut for the rank count and mapped as `lb.memory_order = 0` does. Checked against the measured balance: `drop-small` 1.18 and 1.31 at 16 and 32 ranks (measured 1.18 and 1.30), `wall-small` 1.8–2.0, 2.0–2.1 and 3.1–4.0 at 8, 16 and 32 (measured 1.7, 1.9 and 3.0), `drop-medium` 2.65 at 96 (measured 2.44); for `wall-medium` at 96 it gives 2.5–2.7 against 1.8 measured, so it errs on the high side.

| ranks | cut cells per rank, average | busiest rank | busiest rank's time per step |
|---|---|---|---|
| 96 | 1,777 | 4,450–4,830 | 0.25–0.27 s |
| 384 | 444 | 2,050–2,090 | 0.12 s |
| 960 | 178 | 1,020–1,440 | 0.06–0.08 s |
| 2,400 | 71 | 510–840 | 0.03–0.05 s |
| 4,800 | 36 | 260–510 | 0.015–0.03 s |

(56 µs per cut cell and step, the 96-rank prediction above. For scale: today's cut-cell work at 96 ranks takes 2.2 s per step on every rank, half of it exchange.)

- **The ratio gets worse with more ranks (2.5 to 14 times), the seconds get better.** The floor is one box of cut cells: at most about 1,040 in a 32³ box and 520 in a 16³ box. AMReX cuts boxes further when a level has fewer boxes than ranks.
- **At several thousand ranks that floor counts:** 0.015–0.03 s is 8–15 % of a step of `wall-medium` if it scaled perfectly from 96 to 4,800 ranks. Today's code has the same floor, about twice as high, plus its exchange among all ranks.
- **A small, collapsed bubble** (R = 0.25 or 0.1) has its few cut cells on half of the 96 ranks or fewer, and on a few percent of thousands, but by my count never more than 520 on one.
- **64³ boxes hold up to 4,096 cut cells each.** Without threads they are worse for the balance as soon as there are more ranks than boxes with an interface. Threads help, as they share a rank's cut cells: on 96 cores the busiest rank has 2,700 cells per thread at 24 × 4 and 3,200 at 48 × 2, against 4,450 at 96 × 1 (32³ boxes).

### 9.4 The larger imbalance is elsewhere

At 96 ranks, busiest less average rank (0022 profiles):

| | `wall-medium` | `drop-medium` |
|---|---|---|
| outer-layer fits, passes (`FIVC_layer_work`) | 2.6 s | 2.9 s |
| outer-layer fits, new patterns (`assignOuterFitPatterns`) | 2.2 s | 0.7 s |
| level set (`TubeComputeLevelSetRHS`) | 1.0 s | 2.5 s |
| Poisson assembly | 0.7 s | 0.6 s |
| cut cells, reduced (predicted) | 0.9 s | 1.2 s |

Apart from part of the assembly, all of it falls on the same ranks: those that hold the interface. Two ways to reduce it for all of it at once:
- **Less work per cell:** the outer-layer fits in the same reduced form (section 8).
- **A box-to-rank map weighted by the interface:** the solver has one (`lb.weighted = 1`, off by default). By my count it would bring the busiest rank's cut cells at 96 ranks from 2.5 to about 1.5 times the average. It would first need the fixed assignment of `lb.memory_order = 0`, or runs would no longer repeat (`docs/baseline-optimizations.md`, section 4).

### 9.5 The tests before it becomes the code's default

**1. Threadripper, done 2026-12-24** (`Exec/test_cut_fit_balance.sh`; files in `Exec/results-balance/`). MPI only, 1 thread per rank, today's hypre. Each case with 2 and with 3; `drop-medium` then repeated in the order 3, 2, 3, 2 (`repeat/`).

`drop-medium`, 32 ranks, seconds:

| run | whole run | cut-cell work, busiest rank | everything else, average rank |
|---|---|---|---|
| 3, repeat a | **108.5** | 2.5 | 106.6 |
| 3, repeat c | **109.3** | 2.5 | 107.4 |
| 2, repeat b | 133.6 | 27.3 | 106.6 |
| 2, repeat d | 134.0 | 27.5 | 106.8 |
| 2, first pair | 133.4 | 27.3 | 106.4 |
| 3, first pair | 167.1 (disturbed) | 3.2 | 164.8 |

- **The reduced fits make `drop-medium` 19 % faster** (108.9 against 133.8 s, the averages of the repeats). The cut-cell work of the busiest rank falls from 27.4 to 2.5 s.
- **The imbalance costs 0.6 % of the run.** The busiest rank has 1.36 times the average (by my count beforehand 1.55).
- **Memory:** the largest process peak falls from about 1,175 to 831 MB per rank.
- **Results:** 7.0e-11 between the two settings; 266 against 265 GMRES iterations over the run.
- **The first run with 3 was slow because of the machine, not the setting.** In it, code that the setting does not touch (hypre's solve, copies, ghost-cell fills) took 1.5–2.4 times as long; in the other five runs the same code agrees to 1 %. The number of iterations was the same. What disturbed the machine is not known: the repeats show one memory node, no huge pages and no swapping, which rules out my guess about where arrays were placed.

**The other two pairs are not clean measurements.**
- `wall-medium`, 32 ranks: 251.1 s with 2 and 284.6 s with 3, in the same disturbed session. hypre's solve took 100 and 136 s, and its set-up 31 s with 2 against 16 s with 3, though neither depends on the setting. What does hold: the cut-cell work of the busiest rank fell from 38.6 to 3.9 s, its imbalance costs 0.3 % of the run, and the results agree to 2.2e-9. A repeat like the drop's is needed for the whole run.
- `wall-small`, 64 ranks on hardware threads: 338 s with 2, because one rank ran about 10 times slower than the others in all its code, probably sharing its core with another program; 14.1 s with 3. The balance with 3 can be read: the busiest rank has 4.9 times the average (6–8 by my count), and that costs 1.9 % of the run.

**2. Cluster, 2 nodes, when it is back:** each `-medium` case with 2 and with 3, at 96 × 1. The `-medium` inputs set 3 since 0047, so the run with 2 asks for it:

```bash
cd Exec/Bubble-wall          # and the same in Exec/Bubble-Drop with inputs.drop-medium
RUNS=1 sbatch tests/slurm_test.sh tests/inputs.wall-medium p0047-c2 ghost.cut_fit_cache=2
RUNS=1 sbatch tests/slurm_test.sh tests/inputs.wall-medium p0047-c3
```

With threads later, `--exclusive --ntasks=48 --cpus-per-task=2` in front of the script.

**3. Cluster, 8 nodes** (384 × 1, `wall-medium` with 2 and with 3, in a partition that allows it). This is the run that tests section 9.2 and the table of 9.3 where it matters.

The report for any two run folders: `bash test_cut_fit_balance.sh --report <run with 2> <run with 3>`. Repeat a pair in the other order before believing a surprise.

**What would settle it (my proposal):** at every rank count the run with 3 is faster, and its busiest rank spends less on the cut cells than any rank does today. If the imbalance costs more than about 5 % of a large run, the remedies of 9.4 come first; threads help too. Going back to the exchange of fits would not help, by section 9.2.
