# Round 3: the cut-cell fits in reduced form (`ghost.cut_fit_cache = 3`)

Status: 2026-12-24, 0045. A prototype behind a switch; the default (`ghost.cut_fit_cache = 2`) and its results are unchanged. You agreed to a change at round-off for it. Measured here on 2 cores; your Threadripper runs are section 7.

## 1. In short

- **The same least-squares fits, solved in another order.** The number of fluid cells in a stencil (112–255 in the test cases) drops out of all matrices: what is left has at most 30 rows and 16 columns.
- **9 to 10 times faster here:** all cut-cell fits together take 26.0 → 2.9 s (`drop-small`) and 10.2 → 1.0 s (`wall-small`), 1 rank × 2 threads, 4 steps.
- **Memory:** the process peak at 1 rank falls from 5,483 to 2,877 MB (`drop-small`) and from 4,796 to 3,855 MB (`wall-small`). A cut cell keeps 2–3 KB instead of about 70 KB.
- **No messages between ranks:** the fits are cheap enough for every rank to do its own, so the spreading of the work (`distributeCutFitWeights`, `remoteEvalCutFits`) is not used.
- **Results move by at most 1e-10** of a field's largest value in the test cases, no more than with another rank count, and the difference does not grow over 40 steps. GMRES iterations are the same.
- **For the GPU:** the new code works on plain arrays of fixed size, allocates nothing in the fits and calls no library.

## 2. The idea

Each cut cell has two fits per geometry (`docs/r1-3-cut-cell-fits.md`, section 1): the velocity near the interface as a divergence-free quadratic polynomial without tangential stress at the interface, and the pressure as a quadratic polynomial that takes the interface pressure at each crossing. Both use the same N fluid cells, all with weight 1.

1. **Three polynomials instead of one vector field.** Today the divergence condition is used to eliminate 4 of the 30 coefficients of u, v and w, which couples everything into one (3N + 2m) × 26 problem (m: interface crossings of the cell). Kept as conditions instead, u, v and w are three separate polynomial fits over the same points, tied by 4 + 2m linear conditions (4 for the divergence, 2 per crossing for the stress).
2. **One small matrix for all of them.** The three fits and the pressure fit share the N × 10 matrix V of the basis (1, x, y, z, x², xy, y², xz, yz, z²) at the stencil cells. The offsets are whole cells, so VᵀV has integer entries: it is exact, and it is a sum of 35 integers over the stencil. Its Cholesky factor R (10 × 10) is all that the stencil contributes.
3. **The conditions are a projection.** In the coordinates given by R, the solution with the conditions is the separate fits with the part along the conditions removed: a QR factorization of a 30 × (4 + 2m) matrix.
4. **Only the numbers a pass uses.** A pass takes from the velocity fit the three ghost velocities and the normal stress at each crossing: 3 + m numbers, each a fixed linear function of the stencil velocities.
5. **The weights are polynomials.** The weight of a stencil cell in such a number is the basis at its offset times 10 coefficients per velocity component. So 30 × (3 + m) coefficients are kept instead of 3N × 26 weights or the factorizations, and a pass is: sum the 10 basis functions times u, v and w over the stencil, then a 30 × (3 + m) product. The pressure pass is one weighted sum with the interpolation weights that the Poisson matrix needs anyway.

In exact arithmetic this is the solution of today's fit. The formulas are at the top of `Src/ghostValueComputation/cutFitPoly.H`.

**What a cut cell keeps:** 30 × (3 + m) coefficients (1.0–1.4 KB), the stencil as 2-byte indices (0.3 KB) and the interpolation weights (1.1 KB, as before).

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
- **Two diagnostic columns of `Data.dat`, `Max_P_Comp` and `Max_Vel_Comp`,** measure how well the fits meet their conditions, a rounding error. With 3 they are 0: the conditions are built in and not evaluated again.
- `ghost.cut_fit_distribute`, `cut_fit_remote` and `cut_fit_cache_verify` have no effect with 3.

## 5. Checks here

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

**Time and memory here** (full size, 1 rank × 2 threads, 4 steps, one run each):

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

## 7. On your Threadripper

**First, that nothing changed by default** (builds both cases; every compare must be IDENTICAL):

```bash
cd /data/Akhil/Improved-Code-Bubble && git pull
cd Exec && bash test_this_patch_on_threadripper.sh --np 8 --threads "1 4"
```

**Then the reduced fits,** with the settings of your best runs (`docs/r3-openmp.md`, section 12.5):

```bash
H=/data/mahesh/softwares/hypre-2.30.0-omp/src/hypre
bash test_hypre_openmp_on_threadripper.sh --hypre-omp $H --runs "8x1o 8x4o 32x1o 16x2b 8x4b" --set "ghost.cut_fit_cache=3" --label poly
bash test_hypre_openmp_on_threadripper.sh --hypre-omp $H --runs "16x2b 8x4b" --set "ghost.cut_fit_cache=3 amr.max_grid_size=64" --label poly-m64
```

**Threads must not change the reduced fits:** with today's hypre, 8 × 1 and 8 × 4 must be IDENTICAL to each other:

```bash
(cd Bubble-Drop && tests/compare_runs.sh runs/drop-small-np8-t1-hypre-today-poly runs/drop-small-np8-t4-hypre-today-poly)
(cd Bubble-wall && tests/compare_runs.sh runs/wall-small-np8-t1-hypre-today-poly runs/wall-small-np8-t4-hypre-today-poly)
```

To compare with, from `docs/r3-openmp.md`, sections 10 and 12 (drop and wall): 8 × 1 38.3 and 32.8 s; 32 × 1 12.95 and 12.37 s; 16 × 2 bound 13.02 and 11.46 s, with 64³ boxes 12.20 and 11.16 s. The differences from the 8 × 1 run of p0042 should stay around 1e-10 (drop) and 1e-9 (wall).

**What to watch:** today's code spreads the fits over all ranks because the cut cells sit on few of them. The reduced fits stay where the cells are. That should cost little, as each is cheap, but only many ranks can show it: 32 × 1 here, and 96 ranks on the cluster.

## 8. What can follow

- **The outer-layer fits** are the same kind of fit with only the 4 divergence conditions, and their dictionary of stored weights is the next large block of memory (616 MB in `wall-small` at 1 rank: `docs/original-code.md`, section 4). The same reduction applies: 90 numbers per pattern instead of 9N, or no dictionary at all.
- **On the GPU** the cut cells become one loop over a list, each with small arrays of fixed size. What is still missing for that is the storage: today the coefficients sit in a vector per cut cell, on the GPU they belong in one array for all.
