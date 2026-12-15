# Bubble-wall: how it differs from Bubble-Drop

Status: 2026-12-15, written before any Bubble-wall run (patch 0018). It prepares the Bubble-wall test cases and profiles (`PROGRESS.md`, Setup).

## Same code, different inputs

Both cases build the same `Src/` with identical `GNUmakefile`s; the solver and its algorithm are the same. A case folder holds only what describes the physical problem:
- **`main.cpp`:** the boundary values. Bubble-wall's differs from Bubble-Drop's in one place: it sets the pressure boundary value on the bottom face (ZLO, the wall) to 0, for a zero-gradient pressure there.
- **The inputs file** (`Exec/Bubble-wall/inputs-Actual`): the grid, the levels, the interfaces, the boundary types and the physics.

So the differences below come from settings, and they send the same code down different paths.

## The differences, roughly in order of their effect on the profile

1. **Refinement depth: up to 11 levels against 2.**
   - A 64 × 64 × 48 base grid with spacing 1 over [−32, 32]² × [0, 48], refined up to ten times by 2 (`amr.max_level = 10`, `amr.ref_ratio = 2`). Interface tagging creates every level, so the finest spacing is about 0.001: about 1,000 cells per bubble radius (`drop-small`: 56, `drop-medium`: about 110).
   - At the start the interface alone crosses about 13 million finest cells (4π R² / h²), and more as the bubble grows.
   - **Interface work runs on the finest level only** (`MoveInterface`: level-set advection, cut cells, velocity fits). The level set is then averaged down level by level and the masks are rebuilt on the coarse levels. **The flow and the Poisson solve run on all levels.** I found no time subcycling: every level steps with the finest level's time step.
   - **Code the drop case barely uses:** fills and average-downs between ten pairs of levels, interface masks on coarse levels, a Poisson system over 11 levels, regridding 11 levels every 4 steps (`regrid_int = 4`).
   - **Smaller boxes:** blocking factor 16 (32 in Bubble-Drop), the same `max_grid_size = 32`: more boxes, more per-box and messaging overhead.
2. **A wall.** The bottom face has no-slip velocity (Dirichlet) and zero-gradient pressure; the other faces are open (zero-gradient velocity, fixed pressure). The bubble starts at a distance of 2 from the wall and grows, so cut cells come close to the boundary: stencils near the boundary that the drop case never reaches.
3. **One interface.** `N_interfaces = 1`, so only `bubble1` is used: a gas bubble of radius 1 at (0, 0, 2) with `P_interface0 = 10` against 1 outside. The other 24 bubbles listed in the file are ignored. Viscosity (`Mu = 2e-2`) and surface tension (`SIGMA = 1.45e-3`) differ; the level-set reinitialisation does 10 iterations, not 20.
4. **Switched off:** the modal analysis (`do_sph_modal_analysis = false`, so R1-10 does not matter here), vorticity tagging, the drop's pressure oscillation.
5. **The same:** the GMRES–AMG settings (the AMG reuse is the code default; the wall inputs only spell it out), RK2, the stencils, the tagging layers.
6. **`Restart = true`:** `inputs-Actual` continues from a checkpoint.

## Plan

- **Test inputs:** `wall-small` for the Threadripper (fewer levels, a few steps with a regrid) and `wall-medium` for the cluster. A fresh start (`Restart = false`, your preference of 2026-12-15).
- **First an identical-output check:** the 0008 build (the baseline's arithmetic) against the current one on `wall-small`. Round 1 has only been checked on Bubble-Drop, which never runs 11 levels or a wall.
- **Then profiles.** With 11 levels I expect more of the time in level-to-level work (fills, average-downs, regrids, the multi-level Poisson solve) than in Bubble-Drop; the profiles will tell.
- **Waiting for:** your reading of `inputs-Actual` (how many levels and nodes the production runs use).
