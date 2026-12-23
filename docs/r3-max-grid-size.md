# Round 3: what a larger `max_grid_size` does to this solver

Status: 2026-12-23, your question before the ranks × threads step (`docs/r3-openmp.md`, step 4): does a larger `amr.max_grid_size` work in our favour, and how does it work across AMR levels? Measured locally (AMReX 24.11, 2 cores) and from the grids of `drop-small` and `wall-small` at full size. Your Threadripper runs at 8 ranks (section 10) confirm it: size 64 helps the drop and, with MPI only, hurts the wall's balance; results at round-off in both.

## 1. In short

- **AMReX takes one value per level** (`amr.max_grid_size = 64 64 32`, the last value repeating), and also one per direction. Each value must be a multiple of that level's blocking factor. It changes only how a level's region is cut into boxes, not which cells the level covers.
- **It is a ceiling, not a setting.** When a level has fewer boxes than ranks, AMReX cuts its boxes smaller again, down to the blocking factor. At 48 or 96 ranks this undoes a larger value almost completely in our test cases. The value pays off only with few ranks, which is what threads bring.
- **With few ranks it saves memory and ghost-cell work.** Locally at 1 rank, AMReX's arrays peaked 20 % lower in the wall (32 → 64) and 22 % lower in the drop (32 → 64); the time spent filling ghost cells halved. At 1 rank the wall ran 15 % faster and the drop no faster (within this machine's noise); at 2 ranks neither, as fewer, larger boxes split less evenly.
- **The wall case gives the same results with any box size,** up to round-off, as with another rank count.
- **The drop case does not.** Velocities in the ghost-fluid band outside the drop, where that band reaches the domain walls, depend on how the boxes are cut: by up to 0.5 % of their size after one step. Through the level set this reaches the liquid: after 4 local steps, velocity differences of 3e-9 (16 → 32) and 6e-5 (32 → 64) of the largest velocity, against 2e-10 for another rank count. This is in today's code; it showed now because the boxes changed. Found and fixed, behind a switch that is off until you decide (section 11).

## 2. How AMReX uses `max_grid_size`

From AMReX's `AmrCore/AMReX_AmrMesh.cpp` and `.H` (24.11; 26.04 is the same):

- **One value per level.** `amr.max_grid_size = 64 64 64 32 32` gives level 0 to 2 a size of 64 and levels 3 and 4 a size of 32; with fewer values than levels, the last one is repeated. `amr.max_grid_size_x`, `_y`, `_z` set one direction. The same holds for `amr.blocking_factor`.
- **Each level's value must be a multiple of that level's blocking factor,** or AMReX stops at the start (checked: `amr.max_grid_size = 24` with blocking factor 16 ends with "max_grid_size not divisible by blocking_factor"). With your blocking factors: the drop (32) takes 32, 64, 128; the wall (16) takes 16, 32, 48, 64, 128.
- **What a level covers is decided before the cutting:** tagged cells, `n_error_buf`, the blocking factor and `grid_eff` give the region; `max_grid_size` then cuts it into boxes no longer than the value. Checked: every level of every run below covers exactly the same cells whatever the value.
- **Too few boxes for the ranks: AMReX cuts again** (`refine_grid_layout`, on by default). It halves the box size until the level has at least as many boxes as ranks, or the size reaches the blocking factor. This happens at every regrid, for every level.
- **Defaults:** 32 in 3D on CPUs, 64 in a GPU build. GPU kernels want many cells per launch.
- **The solver itself reads none of this.** The only reader of `max_grid_size` in `Src` (in `amrexMesh.cpp`) is commented out. What depends on the boxes: the order of the Poisson unknowns (hypre's matrix is numbered box by box), the order of sums over boxes, and the size of per-box scratch arrays. Plus the drop's case of section 5.

## 3. What larger boxes change: memory and ghost cells

Each field carries `Nghost = 5` ghost layers per box, so the cells stored per valid cell fall as boxes grow. The grids of `drop-small` (2 levels, blocking factor 32) and `wall-small` (6 levels, blocking factor 16) at full size, at initialisation, cut as AMReX would cut them for each rank count:

| case | `max_grid_size` | boxes, 1 rank | cells stored per valid cell: 1 rank | 8 ranks | 48 ranks | 96 ranks |
|---|---|---|---|---|---|---|
| drop-small | 32 | 72 | 2.26 | 2.26 | 2.26 | 2.26 |
| drop-small | 64 | 9 | 1.55 | 1.63 | 2.26 | 2.26 |
| drop-small | 128 | 2 | 1.29 | 1.63 | 2.26 | 2.26 |
| wall-small | 32 | 107 | 2.35 | 2.39 | 3.03 | 3.53 |
| wall-small | 64 | 28 | 1.79 | 1.99 | 2.96 | 3.46 |
| wall-small | 128 | 13 | 1.60 | 1.92 | 2.92 | 3.42 |

- **At 48 and 96 ranks the value hardly matters:** AMReX cuts the boxes down again to give every rank a box. In `wall-small` at 96 ranks it cuts levels 0–4 into 16³ boxes and the finest level into 32×32×16 boxes, whatever the value: 3.5 cells stored per valid cell. This is the case for threads: 8 ranks × 12 threads keep large boxes; 96 ranks cannot.
- **Ghost cells copied from neighbouring boxes** (halo exchanges within a level), at 1 rank: drop-small 2.0 M (32) → 0.53 M (64) → 0; wall-small 2.4 M → 1.0 M → 0.54 M. Between ranks at 8 ranks: drop-small 0.85 M → 0.67 M; wall-small 1.73 M → 1.28 M (64).
- **Balance with MPI only gets worse.** At 8 ranks, the share of the finest level's cells on the busiest rank (cells: mean over max) in `wall-small`: 0.96 (32), 0.66 (64), 0.78 (128). With threads, a rank splits its large boxes into tiles, so this costs nothing there.
- **The interface work is unbalanced already,** whatever the box size: in `wall-small` the cells within 3 cells of the interface sit in 28 of the 56 finest boxes, and at 8 ranks the busiest rank holds about twice the mean (0.51–0.53 for all three sizes). At 96 ranks: 0.18. `drop-small` is the exception: its drop surface passes through every box.
- **The drop at 96 ranks:** `drop-small` has 64 finest boxes even at size 32 (its blocking factor of 32 stops AMReX from cutting further), so 32 of 96 ranks get no finest-level box.

## 4. Local runs: time, memory, solver iterations

The local drop (32³ base, 2 levels, blocking factor 16, so sizes 16, 32, 64) and `wall-small` with 5 levels, 4 steps each, regrid at step 4. Times in seconds, slowest rank; two runs at 1 rank to show the noise of this 2-core machine. "Fills" are AMReX's ghost-cell fills and the boundary fills; "array work" is `setVal`, `Copy` and averaging down. Memory from AMReX's memory profiler: the peak of AMReX's arrays (Fab) and of the process (VmHWM), 1 rank.

| case | size | 1 rank (two runs) | fills | array work | interface fits | hypre | 2 ranks | 1 rank × 2 threads | Fab peak | VmHWM | GMRES iterations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| drop | 16 | 41.1, 45.1 | 3.5, 4.1 | 0.66, 0.75 | 25.1, 27.2 | 5.1, 5.8 | 34.5 | 47.2 | 270 MB | 1576 MB | 74 |
| drop | 32 | 34.3, 37.0 | 1.3, 1.4 | 0.36, 0.39 | 21.3, 22.9 | 5.3, 5.9 | 26.7 | 38.4 | 156 MB | 1334 MB | 74 |
| drop | 64 | 34.9, 39.0 | 0.55, 0.62 | 0.30, 0.35 | 21.5, 23.7 | 6.1, 6.9 | 27.8 | 35.9 | 121 MB | 1185 MB | 75 |
| wall | 32 | 67.0, 68.6 | 4.5, 4.9 | 1.54, 1.65 | 11.2, 12.0 | 36.7, 36.5 | 46.4 | 62.2 | 734 MB | 2090 MB | 73 |
| wall | 64 | 59.0, 56.3 | 2.1, 2.1 | 1.09, 1.01 | 10.0, 9.8 | 33.4, 31.5 | 47.8 | 59.6 | 585 MB | 1965 MB | 73 |
| wall | 64 64 64 32 32 | 63.8 | 3.9 | | | 34.8 | | | 681 MB | 2044 MB | 73 |

- **Memory:** AMReX's arrays −20 % in the wall (32 → 64) and −22 % in the drop (32 → 64; −55 % from 16). The process peak falls less (−6 % wall, −11 % drop): most of a rank's memory lies outside AMReX's arrays.
- **Ghost-cell fills and array work** halve at each doubling, as expected.
- **hypre** needed the same number of iterations; in the wall it was 9–14 % faster with larger boxes.
- **At 2 ranks** the larger size gained nothing: fewer, larger boxes split less evenly over 2 ranks.
- **2 threads** changed little, within this machine's noise (the wall at 32 was 8 % faster, the drop at 16 slower): only AMReX's own loops run on threads so far (step 1). The solver's loops come in step 2.
- **Per level:** 64 on the three coarse levels and 32 on the two finest gave about a third of the wall's gain: the two levels kept at 32 hold about half of this case's cells.

## 5. Results: the wall is fine; the drop depends on the boxes

`tests/chk_layout_diff.py` (new, section 8) compares two checkpoints cell by cell, whatever their boxes, and splits fluid cells (every level set negative) from non-fluid ones (inside a bubble, outside the drop). Largest difference on the finest level, relative to the field's largest value:

| runs (4 steps unless noted) | velocity, fluid | velocity, non-fluid | pressure, fluid | drop level set, fluid |
|---|---|---|---|---|
| drop, size 16, 1 rank against 2 ranks (the round-off yardstick) | 1.6e-10 | 5.4e-11 | 9.4e-12 | 9.0e-14 |
| drop, 16 against 32, 1 rank | 3.5e-9 | 1.3e-3 | 8.9e-11 | 4.5e-10 |
| drop, 32 against 64, 1 rank | 6.3e-5 | 2.2e-3 | 2.4e-6 | 5.3e-6 |
| drop, 16 against 32, after 1 step | 6.2e-10 | 2.9e-3 | 1.3e-11 | 0 |
| drop-small (full size), 32 against 64, after 1 step | 5.0e-9 | 3.7e-9 | 1.1e-11 | 0 |
| drop-small (full size), 32 against 128, after 1 step | 5.8e-9 | 2.0e-3 | 1.1e-11 | 0 |
| wall, 32, 1 rank against 2 ranks (yardstick) | 7.5e-10 | 2.1e-10 | 6.7e-10 | (bubble) 2.5e-12 |
| wall, 32 against 64, 1 rank | 4.0e-10 | 1.3e-10 | 2.2e-10 | (bubble) 1.1e-12 |
| wall, 32 against 64 64 64 32 32 | 9.6e-11 | 1.4e-10 | 1.2e-10 | (bubble) 6.5e-13 |

In the drop's first-step rows, velocities are still tiny (about 1e-10), so a relative difference of 1e-9 there is round-off in absolute terms (1e-18).

**The wall:** box size changes results as much as the rank count does, at round-off, from the order of sums and hypre's path. The same holds for `wall-small` at full size after one step (32 against 64).

**The drop:** the differences start in the non-fluid region, right from the first step:
- **Where:** in the ghost-fluid band outside the drop, 1 to 6 cells beyond the interface, where that band reaches the domain walls (the largest within 0–4 cells of a wall). The drop's surface (radius 7 in a box of half-width 8) comes within 4 cells of the walls in the local case and within 8 in `drop-small`. Farther from the walls the band agrees to round-off.
- **How large:** up to 0.3–0.5 % of the velocities in that band after one step, and 0.2 % after 4 steps.
- **Not caused by AMR:** the same happens on a single level (section 9).
- **Not every change of boxes shows it:** `drop-small` at 32 and 64 agree after one step, at 32 and 128 they do not; locally 16 against 32 and 32 against 64 both differ.
- **How it reaches the liquid:** the level set is moved with these velocities on the non-fluid side of its tube, and reinitialisation carries the difference to the interface: after 4 steps the drop's level set in the liquid differs by up to 8e-5 in length (the cell is 0.25; 32 against 64), and the velocities and pressure follow.

**What this means:** values the solver computes depend on how the boxes are cut, beyond round-off. Today's runs are not affected, because the boxes never change between the runs we compare. They will change with a new box size, with a different mix of ranks and threads, and whenever AMReX cuts boxes for many ranks. The cause and the fix are in section 11: two boundary fills leave some ghost cells outside the walls unfilled, and the outer-layer fits read them. The fix makes the drop's results independent of the boxes, and so changes them; it is a switch, off until you decide.

## 6. What follows for the OpenMP plan

1. **Before step 4: the drop's dependence on the boxes** (section 5): found and fixed behind `ghost.bc_fill_beside_box` (section 11). With the switch on, the larger boxes of step 4 change results only at round-off. Making it the default changes the drop's results in the non-fluid band near the walls and, slightly, the liquid: your decision.
2. **The heavy loops tiled first (step 2).** An untiled loop gives each thread whole boxes. With large boxes and few per rank (16 boxes on 8 ranks is 2 per rank), threads would wait. Tiled, a rank splits its boxes among its threads.
3. **Step 4 then measures** 32 and 64, uniform and per level, with ranks × threads. From sections 3–4: expect about −20 % of AMReX's arrays and half the ghost-cell work per doubling, the balance kept by tiles, and AMReX re-cutting the boxes if ranks outnumber them.
4. **For the GPU build, 64 or 128,** AMReX's GPU default and what kernels need.

## 7. Per level: what to choose

- **The syntax** is in section 2. A value per level is useful when levels differ: coarse levels cover large, simple regions and carry little work per cell, so large boxes cost nothing there; the finest level carries the interface work.
- **With MPI only,** smaller boxes on the finest level help balance; larger boxes on coarse levels save memory and copies. With threads and tiles, one large value everywhere is simplest.
- **Where the cells are decides the gain:** in `wall-small` at full size the two finest levels hold 78 % of the cells (2.4 M of 3.0 M), so a value per level that keeps them at 32 keeps most of the cost (section 4, last row: about half the cells kept at 32, a third of the gain).
- **The blocking factor sets the floor:** AMReX never cuts below it, so the drop's 32 means at most 72 boxes in `drop-small`, whatever the rank count.

## 8. On the Threadripper (optional, any time; no rebuild)

Two runs with the `run.exe` you have, against your 0027 runs at 8 ranks:

```bash
cd Exec/Bubble-Drop
tests/run_test.sh tests/inputs.drop-small 8 drop-small-np8-m64 amr.max_grid_size=64
tests/chk_layout_diff.py runs/drop-small-np8-p0027 runs/drop-small-np8-m64 > runs/drop-small-np8-m64/layout-diff.txt
cd ../Bubble-wall
tests/run_test.sh tests/inputs.wall-small 8 wall-small-np8-m64 amr.max_grid_size=64
tests/chk_layout_diff.py runs/wall-small-np8-p0027 runs/wall-small-np8-m64 > runs/wall-small-np8-m64/layout-diff.txt
```

- **Send:** from each new run folder, `profile.txt`, `memlog` and `layout-diff.txt`.
- **Expect:** AMReX's arrays lower in both; time at 8 ranks about the same (the balance of section 3); the wall's differences at round-off; the drop's non-fluid velocities near the walls different, and whether the liquid moves after 8 steps is what the drop run shows.
- **`compare_runs.sh` cannot compare these runs** (it needs the same boxes); `chk_layout_diff.py` can.

## 9. How these numbers were obtained

- **Builds:** current `main`, against AMReX 24.11 with the memory profiler (no OpenMP) for the 1- and 2-rank runs, and with OpenMP for the threaded ones. The runs at the inputs' own sizes (16 for the local drop, 32 for the wall) give checkpoints and `Data.dat` identical to the earlier reference runs (`compare_runs.sh`).
- **Grids at full size:** `drop-small` and `wall-small` started with `MaxIter = 0` (they take one step), at sizes 32, 64 and 128, 1 rank. Section 3 reads the boxes from their checkpoints and cuts them for 8, 48 and 96 ranks as AMReX does (`ChopGrids`, `maxSize`), then maps boxes to ranks with AMReX's space-filling curve weighted by cells (as `lb.memory_order = 0`). Interface cells: within 3 finest cells of a level set's zero.
- **Reproducing the drop's dependence quickly:** `tests/inputs.drop-small` with `amr.max_level=0 MaxIter=1 ChkInt=1`, at `amr.max_grid_size=32` and `64` (about 12 s each); `chk_layout_diff.py` shows the non-fluid velocities differing by 0.5 %.
- **Caveats:** this machine has 2 cores and its timings vary by about 10 % between runs; the local cases are smaller than yours; 4 steps.

## 10. Your Threadripper runs at 8 ranks (2026-12-23)

`drop-small` and `wall-small`, 8 ranks, 1 thread, 8 steps, the OpenMP build of 0033 (AMReX 26.04), size 64 against your p0033 runs at 32. Files in `Exec/results-p0033/` (`*-np8-m64-p0033*`). Times in seconds: for each region the slowest rank, summed over the regions of a group; memory per rank, smallest and largest rank.

| | drop, 32 | drop, 64 | wall, 32 | wall, 64 |
|---|---|---|---|---|
| whole run | 40.03 | 36.78 | 33.65 | 35.95 |
| ghost-cell fills | 4.79 | 2.83 | 6.38 | 7.79 |
| of which waiting for neighbours (`FillBoundary_finish`, mean over ranks) | 0.68 | 0.66 | 2.13 | 3.95 |
| hypre | 10.17 | 10.11 | 16.97 | 17.92 |
| Poisson assembly | 1.08 | 1.14 | 1.86 | 2.61 |
| AMReX's arrays at their peak | 202–202 MB | 151–165 MB | 176–216 MB | 141–209 MB |
| AMReX's arrays at step 8 | 135–135 MB | 101–117 MB | 99–119 MB | 69–140 MB |
| process peak (VmHWM) | 749–776 MB | 668–705 MB | 548–747 MB | 457–943 MB |

- **The drop gains:** 8 % less time, AMReX's arrays 18–25 % lower at their peak, the process peak 9–11 % lower, and ghost-cell fills 41 % cheaper. Its finest level covers the whole domain, so at 8 ranks it is 8 boxes of 64³, one per rank; level 0, a single 64³ box at size 64, is cut back into 8 boxes of 32³ for the 8 ranks (section 2).
- **The wall loses, through balance:** with 56 boxes for 8 ranks instead of 115, the ranks hold more unequal shares. The busiest rank's arrays at step 8 rise from 119 to 140 MB while the lightest fall from 99 to 69 MB, the busiest rank's process peak rises from 747 to 943 MB, the waiting in ghost-cell fills nearly doubles, and the whole run takes 7 % longer. This is section 3's balance figure (0.96 at 32, 0.66 at 64) showing in practice. With threads and tiles (step 4) a rank's large boxes are shared among its threads, and with fewer ranks the shares even out.
- **Results:** round-off in both (`layout-diff-*-np8-m64-p0033.txt`). The drop: at most 4e-11 of the largest pressure and 1.2e-11 of the largest velocity, in fluid and non-fluid cells alike, so the drop's box dependence of section 5 does not show at this layout (as for `drop-small` at 32 against 64 after one step, section 5). The wall: at most 1.3e-9 of the largest pressure and 3.5e-10 of the largest velocity, as for another rank count.

## 11. The cause, and the fix behind `ghost.bc_fill_beside_box` (2026-12-23)

**The cause.** The outer-layer ghost-fluid fits (`ghostVelocity::setOuterLayerData`) take every cell within `stencil` cells (3 in all our inputs) of the layer cell whose fluid-mask value qualifies, cells outside the domain included. Outside a wall, two routines fill the ghost cells these fits read, and both fill only the cells straight beyond the box's own face:
- `PMaskBC` mirrors the fluid mask (`PMask`, `PMaskTemp`) into the ghost layers;
- `CollocatedVelBoundaryConditions` fills the first ghost layer of the cell-centred velocity `U`.

The ghost cells outside a wall but beside the box, in the span of the neighbouring box, are filled by neither: `FillBoundary` fills only ghost cells inside the domain, and the two loops stop at the box's own edges. They keep whatever they held before. A layer cell within 2 cells of a wall and within 2 cells of a box edge reaches them, so which cells enter its fit, and their values, depend on where the box edges fall. A single box covering the domain has no such cells (its face spans the whole wall), which is why the one-box runs differed from the rest.

**How it was found** (the reproducer of section 9, a local build that writes the fields after each stage of the step; not committed):
- Velocities agree to round-off until the ghost-velocity fill after the pressure correction (`ComputeCutFaceVel` → `FillInVelocityComponents`). Inside it they agree after the cut-cell fits and differ after the first outer layer.
- All 504 cells of that layer that differ lie 2 cells from a wall and 0–2 cells from a box edge of the 32-box layout.
- The same with the fit caches off (`ghost.outer_fit_patterns = 0`, `ghost.outer_fit_cache = 0`), so it is the fit itself, not a cache.
- Fixing the mask fill alone made the difference 10 times smaller; fixing the velocity fill alone changed nothing; both together removed it.

**The fix.** With `ghost.bc_fill_beside_box = 1` the two fills also cover the ghost cells beside the box that lie inside the domain sideways: the box widened by the ghost width just exchanged, clipped to the domain. These cells' sources (the mask and velocity beside the box) were filled by `FillBoundary` a moment before. Every box layout then fills exactly the cells, with exactly the values, that one box covering the domain fills today. Cells outside the domain in two directions (along the domain's edges) stay as before in every layout. The default is 0, which runs exactly the loops of before.

**Checks** (local; the 2-level drop of section 4, 4 steps; `wall-small` with 5 levels, 4 steps; `drop-small` at full size, one step):

| check | result |
|---|---|
| switch off: drop, wall (AMReX 24.11); drop (AMReX 26.04 with OpenMP) | identical to the earlier runs (checkpoints, `Data.dat`) |
| switch on: drop at 16, 32 and 64, and at 2 ranks | round-off: velocity in fluid at most 1.6e-10 of its largest value, in the non-fluid band 5.4e-11 (before: up to 6.3e-5 and 2.2e-3) |
| switch on: `drop-small` at 32 against 128, one step | round-off (before: 2.0e-3 in the non-fluid band) |
| switch on: runs whose levels are one box each (drop at 64) | identical to the same runs with the switch off |
| switch on: the wall case | identical to the switch off: its fits never reach those cells |
| switch on: AMReX 26.04 with OpenMP, 1 against 2 threads | identical |

**What the switch changes in the drop's results** (switch on against off, at the inputs' own sizes): the local drop after 4 steps, velocity in the liquid by up to 6.3e-5 of its largest value, the drop's level set by up to 8e-5 in length, the non-fluid band by up to 2.2e-3; `drop-small` after one step, the liquid not at all and the non-fluid band by up to 2.0e-3. These are the values a one-box run gives today.

**Your decision:** make `ghost.bc_fill_beside_box = 1` the default, in a commit of its own (it changes the drop's results as above, and the wall's not at all). Section 12 has when it matters. Until then every run is as before, and the switch can be tried with one line in the inputs.

**A side finding: the modes files depend on the machine.** Here the same executable with the same inputs wrote modes files that differ (in coefficients of about 1e-18, which should be zero) before and after this cloud machine was replaced in the afternoon, while checkpoints and `Data.dat` stayed identical. The likely cause is the system maths library, which picks code for `sin`, `cos`, `exp` and the like by the processor's features, so the last bits of these functions can differ between processors. On one machine the modes files are reproducible (your Threadripper compares have always matched); between machines, such as the Threadripper and the cluster, expect the modes files to differ in these near-zero coefficients.

## 12. When the unfilled ghost cells matter, and by how much (2026-12-23)

Gathered for a message to the original authors. Local runs of the 0042 code (AMReX 24.11), `ghost.bc_fill_beside_box` 0 against 1, everything else equal.

**It is in the code as received.** `Src/incFSI/incFSI_BCs.cpp` of the baseline snapshot (before any of our patches) is byte for byte the file that 0036 changed. The code before "Improved Code Bubble" has not been checked.

**Where.** `PMaskBC` and `CollocatedVelBoundaryConditions` leave the cells unfilled; `ghostVelocity::setOuterLayerData`, called from `FillInVelocityComponents`, reads them. The cut-cell fits do not: they take only cells inside the domain. The level set's wall fill (`Interface::PhaseFieldBC`) and `PressureBoundaryConditions` already cover the cells beside the box. The fits run only on the finest level, so distances below are in finest-level cells.

**The condition.** A domain boundary covered by more than one box, and a ghost-band cell within `stencil` cells of it near a box edge.
- **Drop** (the band is outside the interface): its surface within `LAYERS + stencil` = 9 cells of the boundary.
- **Bubble** (the band is inside): its surface within about 2 cells of the boundary.

| case | surface to boundary, finest cells | liquid velocity | velocity in the non-fluid band |
|---|---|---|---|
| drop, 32³ base, 4 steps | 4 | 6.3e-5 | 2.2e-3 |
| the same, radius 6.0 | 8 | 3.9e-8 | 2.8e-3 |
| the same, radius 5.75 | 9 | 1.6e-12 | 1.8e-3 |
| the same, radius 5.5, 5.25, 5.0, 4.5, 4.0, 3.5, 3.0 | 10, 11, 12, 14, 16, 18, 20 | identical | identical |
| `drop-small`, 8 steps | 8 | 5.5e-10 | 1.7e-3 |
| one bubble over a no-slip wall, 8 steps | 1.3 | 6.7e-6 | 1.7e-3 |
| the same | 2.3, 3.3 | identical | identical |

(Largest difference as a share of the largest velocity. The bubble: radius 0.97, finest cell 0.125, 16³ boxes, `cfl_diff = 1e-3`.)

**Correction to how `drop-small` was described:** the differences of up to 8.5e-4 in its velocity (compare files of 0041) are all in the non-fluid ghost band. Its liquid agrees to round-off.

**Growth with time** (the drop at 4 cells):

| steps | time | liquid velocity | non-fluid band | pressure | bubble volume | bubble radius |
|---|---|---|---|---|---|---|
| 4 | 0.92 | 6.3e-5 | 2.2e-3 | 2.4e-6 | 7.9e-8 | 2.6e-8 |
| 20 | 2.34 | 2.5e-5 | 4.9e-3 | 8.2e-6 | 1.1e-6 | 3.7e-7 |
| 60 | 4.89 | 4.0e-5 | 5.6e-3 | 4.7e-5 | 8.2e-5 | 2.7e-5 |

**The production inputs in this repository** start well outside the condition. `Exec/Bubble-Drop/inputs` (512³, one refined level): surface 64 finest cells from the boundary, limit 9 (0.14 in length). `Exec/Bubble-wall/inputs-Actual` (10 refined levels): the nearest bubble 1024 finest cells from the wall. They would be affected only if an interface later comes that close to a boundary, as a bubble collapsing onto a wall might. The coarse test cases are affected because the same distance is only a few cells there.

**With the switch on, box sizes agree near a wall too:** the bubble at 1.3 cells with 16³ boxes against one box differs by 1.7e-3 with the switch off, and by 2.3e-11 with it on (2 ranks against 1: 3.1e-11).

**A caution on badly resolved near-wall runs.** The same bubble with the inputs' own `cfl_diff = 0.1` takes a step of 0.16 on this coarse grid, far too long for the flow. Differences are then amplified by cells whose centre lies almost on the interface: up to about 1e-3 in the liquid between box sizes even with the switch on, and with it off 3 % in the liquid velocity and 27 % in the pressure (surface half a cell from the wall). At 1, 1.5 and 2 cells these runs stop at the code's own check for invalid ghost velocities, with the switch on or off. They show that the liquid is not always as well shielded as in the table, but not how large the effect is in a resolved run.
