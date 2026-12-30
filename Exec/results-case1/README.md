# The authors' first failed case, restarted with `ghost.singular_check = 1` (2026-12-30)

Rudra, 16 nodes, 768 ranks, MPI only. AMReX with both profilers. Restarted from `Input` at step 5000 (t = 2.44092, three grid levels), `amr.max_level = 3`, `MaxIter = 5210`. The fourth level appeared at the regrid of step 5004: 60 million unknowns before, 255 to 258 million after.

**It finished:** 210 steps, to t = 2.46802, in 2,853 s. The authors' own attempts from this point, with three levels, all stopped between steps 5006 and 5027 (their `log.0`).

## The cut cells that could not be solved

| steps | grid | dropped per set of cut cells |
|---|---|---|
| 5000 to 5003 | 3 levels, h = 1/32 | 15 pressure, 2 velocity, of 560,788 |
| 5004 to 5069 | 4 levels, h = 1/64 | none |
| 5070 to 5210 | 4 levels | 1 pressure, growing to 15 pressure and 1 velocity, of 2,276,527 |

- **They sit beside the cells where the old code stopped.** Six of the authors' `ErrorLog` files name a cell. Five of them name (40,289,306) or (468,213,200) of level 2. The check drops the pressure fits of (39,289,306) and (469,213,200), their direct neighbours, in the first set of cut cells. The sixth names (466,210,197), three cells further along the diagonal.
- **All are on the drop's surface, none on the bubble's,** 10° to 20° away from a grid axis, each with one crossing and 8 to 25 fluid cells. All went to the linear fit; the average was never needed. Largest pivot 7e-16, far below the limit of 1e-8.
- **A finer grid does not cure the needles.** They were gone for 66 steps, then came back at one place after another: 15 at the end. Only one other place cleared up again, after 3 steps.
- **The largest speeds tripled** (sum of the largest components, from `dt_adv`): 6.3 at step 5010, 18.3 at step 5128, 11.3 at the end. The rise starts near step 5047, before the first drop. These files do not show where it happens.

**Does the check make the difference?** Yes: see the last section, on the grid the authors used.

## Where the time went

First profile of a production-size grid. 11.5 s for a plain step, 17.5 s for a step with a regrid (every fourth).

| part | share of the run |
|---|---|
| pressure solve (`AMGPressurePoisson`), of which GMRES 33 %, AMG set-up 5 % | 43 % |
| moving the interface and finding the cut cells (`R_MoveInterface`) | 24 % |
| prediction step | 8.5 % |
| checkpoints (6, about 12 s each) | 2.7 % |

- **Waiting for messages** (`FillBoundary_finish`, `ParallelCopy_finish`, average over the ranks): 679 s, 24 % of the run. Half of the interface part is such waiting: 336 of 676 s.
- **The reason is uneven interface work** (seconds, least / average / most loaded rank): outer-layer fits 3 / 48 / 128, cut cells 3 / 32 / 87, outer fit patterns 1 / 18 / 106, level-set rebuild 36 / 77 / 114.
- **`ErrorFile`: 87 s on every rank, 3 %.** With `ErrorCheck = true` it solves the bubble equation again from t = 0 in every step, with a time step of 1e-5. The cost grows with the simulated time.
- **`reportOrderDrops` (new in 0050): 27 to 91 s, 68 s on average.** It ends in a sum over all ranks, so most of this is probably waiting that would otherwise show elsewhere; its own cost is at most about 27 s, 1 %.

## Memory

At most 1.46 GB per rank at a time (peak 1.55 GB), and at most 57 GB in use per node, including the system. Steady from step 5050 on.

## The same restart on the authors' grid, check at 1 and at 0

Three levels (`amr.max_level = 2`, 60 million unknowns), from the same step 5000, `MaxIter = 5040`. The older cluster (`parampravega`), 8 nodes, 384 ranks. Files in `three-levels-on/` and `three-levels-off/`.

| | check at 1 | check at 0 |
|---|---|---|
| End | step 5040, normal | stopped in step 5027: `inf/nan in A lev:2 cell:(40,289,306)`, the authors' message, in a cell that two of their logs name |
| Beside that cell | pressure fit of (39,289,306) dropped to linear in every set of cut cells | the unsolvable fit was used |
| `Max_Vel_Comp` (how well the fits meet the zero-shear condition) | 2e-15 to 6e-15 | 2e-7 to 7e-5 |
| Time, steps 5001 to 5026 | 169.7 s | 169.5 s |

- **The dropped cells are the same 15 (pressure) and 2 (velocity) in all 41 steps:** the tips do not move by a cell in this time.
- **The two runs agree closely until the stop.** Largest relative differences over 26 steps: volumes 3e-9, bubble pressure 2e-9, kinetic energy 4e-5, largest speed 2e-4. Only the extremes at single cells differ more: largest pressure 9 %, `dt_adv` 2 %.
- **`Max_Vel_Comp` is a warning sign:** round-off when every fit can be solved, at least seven orders of magnitude above it when one cannot.
- **`Max_P_Comp` is about 1 in both runs.** Probably this is cell (302,469,202), which has only 8 fluid cells: with fewer than 10, the fit does not impose the interface pressure, by design.
- In step 5016 the largest speed jumps from 2.3 to 3.6 for one step, in both runs. So the check has nothing to do with it; the cause is not known.
