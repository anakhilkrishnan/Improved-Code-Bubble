# Cut-cell fits that cannot be solved (`ghost.singular_check`)

Status (2026-12-29, entry 0050): done, behind `ghost.singular_check`. Default 0 (the code as it was); 1 in all inputs files here.

## 1. The problem

The velocity and pressure in a cut cell come from a polynomial fitted to the fluid cells around it. Where the liquid is thin (a needle's tip, a film, a ligament), those cells can lie so that they do not determine the polynomial. Solving for it then divides by zero or by rounding noise. The result is NaN, or a finite number that means nothing.

The code was written for this: each fit takes a flag `Sing_`, and nested `if (Sing_)` step down to a lower order and finally to the plain average. But **no fit ever sets the flag**, so the first fit is always kept. It was the same in every version we have:

| Version | Solver of the fits | Is the flag set? |
|---|---|---|
| `Own-LS-Option-3D-Test-Advection.h`, single block | `QRdcmp` (`Header/qr.h`) | no; `QRdcmp::is_full_rank()` exists and is never called |
| `Original_Src` | Eigen | no |
| `Src` before 0050 | Eigen | no |

The oldest solvers in `Header/WeightedENO.cpp` (`QRdecompose`, `Factor`) do set such a flag. Probably the first fits used them, and the check was lost when `QRdcmp` came in.

## 2. What `ghost.singular_check = 1` does

| Fluid cells in the stencil | First choice (order) | Then |
|---|---|---|
| 10 or more | conditions at the interface met exactly, order `PORDER` (3: quadratic) | order 2, then the average |
| 6 to 9 | plain least squares, order 3 | order 2, then the average |
| 3 to 5 | plain least squares, order 2 | the average |
| 0 to 2 | the average (order 1) | |

- **Every fit reports whether it can be solved,** and writes nothing if it cannot. The measure is the smallest relative pivot of its QR factors: what is left of a matrix column once the earlier columns are taken out, as a part of the column. At or below 1e-8 the fit is rejected (section 3).
- **One loop replaces the nested ifs** (`ghostValueComputation/fitLadder.H`): it goes down from the first choice until a fit can be solved. Velocity and pressure share it.
- **Whether a fit can be solved depends only on where the cells and crossings lie.** So the later passes over the same cut cells go straight to the order found in the first pass.
- **Cells fitted without the interface conditions get no viscous normal stress** (`norm_shear_` = 0; your decision, 2026-12-29). Without the check nobody set it, and whatever was in memory went into the interface pressure.
- **The average runs over the fit's own points,** whatever `ghost.fallback_avg_fix` says.
- **The outer ghost layers are as before.** Fits there that do not determine a quadratic are only counted, in the file of section 4. The small drop and wall tests have none.

All fit settings follow the rule: `ghost.cut_fit_cache` 0 to 3, and the fits spread over ranks.

With the check at 0 the old nested ifs run as they did; they stay in the code with a comment that says they are dead.

## 3. The limit of 1e-8

20,529 cut cells of made-up shapes, fitted with the solver's own routines, and 168 real ones from the tips of a failed run (pressure only):

| | Cells | Cannot be solved | Largest pivot of those | Smallest pivot of the rest |
|---|---|---|---|---|
| Smooth bubbles and drops | 3,000 | 0 | | 3e-4 |
| Films, needles, ligaments: pressure | 17,529 | 1,965 | 3e-15 | 2e-5 |
| Films, needles, ligaments: velocity | 17,529 | 1,672 | 1e-12 | 2e-5 |
| Real tips: pressure | 168 | 13 | 4e-16 | 2e-2 |

Nothing lies between 1e-12 and 2e-5. The file of section 4 gives the pivot of every rejected fit, so real runs can confirm the gap.

## 4. The file `recursive_order_drop.dat`

Written in the run's folder, by one rank, only with the check on. Restarts append to it.

**One line per cut cell and field whose fit has an order below `PORDER`:**

```
# columns: step time geometry level interface field i j k x y z fluid_cells crossings asked used why pivot
0 0.0000000000e+00 1 0 0 velocity 23 22 6 -1.56250000e-02 -4.68750000e-02 -5.46875000e-01 36 3 3 1 not_solvable 1.526e-16
```

- `asked`, `used`: 3 quadratic, 2 linear, 1 average.
- `why`: `not_solvable` (a fit was tried) or `few_cells` (too few fluid cells to start at the order asked for).
- `interface`: the number in the names `Output/Interface-<number>-*` (0 bubble, 1 drop in Bubble-Drop).
- `geometry`: running number of the set of cut cells. They are found anew in both Runge–Kutta stages, so a cell in a bad place appears twice per step.
- A cell is listed once, whatever the boxes and ranks. The passes that reuse a geometry add nothing.

**After them, one line with the totals:**

```
# step 1 geometry 2 velocity: 336 of 6720 cut cells dropped (to cubic 0, quadratic 0, linear 288, average 48); 672 in this run so far
```

A file that holds only its first lines means that the check ran and nothing dropped.

Useful commands:

```
grep '^# step' recursive_order_drop.dat                                    # how many, over time
grep '^# step' recursive_order_drop.dat | head -1                          # when it began
awk '!/^#/ && $16 == 1' recursive_order_drop.dat                           # every cell that ended in the average
awk '!/^#/ {n[$6" "$15"->"$16" "$17]++} END {for (k in n) print n[k], k}' recursive_order_drop.dat
```

A line has about 120 characters. If a run lists too many, `ghost.singular_check_list = 0` writes the totals only.

## 5. Checks

Local, AMReX 24.11 unless noted.

- **Check at 0: identical to 0049,** bit for bit: small drop (1 and 2 ranks; also `cut_fit_cache = 2`) and small wall (2 ranks).
- **Check at 1, normal shapes: identical to 0,** bit for bit, in the same runs and with AMReX 26.04 (drop, 2 ranks). The file held only its first lines.
- **The 20,529 shapes:** exactly the 1,672 velocity and 1,965 pressure fits of section 3 drop; no NaN; `cut_fit_cache` 0 and 2 give the same bits, 1 differs by at most 2e-12.
- **A film less than one cell thick** (`tests/inputs.drop-film`, 3 steps, a few seconds):

| | Result |
|---|---|
| Check at 0 (and 0049) | stops in the first step: `inf/nan in ghost vel`, the message of the authors' first failed case |
| Check at 1 | runs; 336 of 6,720 cut cells drop, for each field |
| 1 or 2 ranks, 1 or 2 threads, `cut_fit_cache` 0 to 3 | the same cells in the same order; results within 1e-9 |
| 4 ranks | the same cells in the same order; last digits of a few pivots differ; velocities within 7e-11 |
| 8 ranks, Threadripper (2026-12-30) | the same numbers: 336 of 6,720 in all 7 sets of cut cells; with the check at 0 it stops |

- **The authors' first failed case** (2026-12-30, Rudra, 768 ranks, `Exec/results-case1/`): restarted at step 5000 with the check at 1, it ran all 210 steps, past the steps where their attempts stopped (5006 to 5027). In the first set of cut cells the check drops the direct neighbours of the cells named in five of six `ErrorLog` files. With one more grid level the drops vanish for 66 steps and then come back.

- **The same case on the authors' three levels, check at 1 against 0** (2026-12-30, 384 ranks on the older cluster): with 0 it stops in step 5027 in cell (40,289,306), as theirs did; with 1 it runs to the end (step 5040), at the same speed. Until the stop, volumes and bubble pressure agree to 3e-9.

## 6. What it does not do

- **It does not prevent needles.** It removes the NaNs that come from fits without a solution. A run may go on with a surface that is already wrong. The first lines in the file say when the liquid became too thin for the grid.
- **It changes the results of thin films and tips,** which is its purpose.
- **6 to 9 fluid cells:** nearly all such cells now get the linear fit (381 of 393 made-up ones). The quadratic has 10 unknowns there, and one of its many solutions was taken before.
- **Three or more crossings:** the linear velocity fit can never be solved there. It imposes two conditions per crossing, and a linear field has only five free strain components. Such a cell goes from the quadratic straight to the average.
