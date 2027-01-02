# Settings for testing: the newest versions, and how to go back

All inputs files here set the newest version of every routine. To test one change by itself, roll back its line alone: on the command line (`./run.exe inputs ghost.cut_fit_cache=2`) or at the end of the inputs file (the last value counts).

**Your own inputs files:** four of the newest versions are not yet the code's own defaults. An inputs file without these lines runs the older versions:

```
ghost.cut_fit_cache = 3         # cut-cell fits in reduced form
ghost.bc_fill_beside_box = 1    # fill every ghost cell outside a wall
ghost.fallback_avg_fix = 1      # fallback average over the fit's own points only
ghost.singular_check = 1        # a cut-cell fit that cannot be solved takes a lower order
```

## One at a time

| to test | roll back with | what it does to the results |
|---|---|---|
| **Cut-cell fits in reduced form** (`docs/r3-cut-cell-poly.md`) | `ghost.cut_fit_cache = 2` (or `0`: fit again in every pass, the same results as 2) | round-off: 1e-10 (drop), 2e-10 (wall) |
| **Ghost cells outside a wall** (`docs/r3-max-grid-size.md`, sections 5, 11 and 12) | `ghost.bc_fill_beside_box = 0` | **more than round-off, but only near a domain boundary:** the drop's surface within 9 finest cells of it, or a bubble's within about 2. With 0, the results there depend on how the domain is cut into boxes. Small test with the drop near the boundary: 9e-5 in the liquid, 4e-3 in the ghost cells. Wall case with the bubble far from the wall: identical |
| **Fallback average of a cut-cell fit with too few points** (`docs/r3-openmp.md`, section 9.1) | `ghost.fallback_avg_fix = 0` | none in the test cases, which never reach it |
| **Cut-cell fits that cannot be solved** (`docs/singular-fits.md`) | `ghost.singular_check = 0` | none for normal shapes. In films and tips one or two cells thick: with 0, NaN or meaningless values; with 1, a lower order, and every such cell is listed in `recursive_order_drop.dat` |
| **Outer-layer fits shared between cells with the same stencil** | `ghost.outer_fit_patterns = 0` | identical; slower |
| **Outer-layer fits in reduced form** (`docs/r3-gpu-port.md`, section 8.18), the default in GPU builds; CPU builds do not use it unless `ghost.outer_fit_reduced = 1` is set: faster and smaller in the wall | `ghost.outer_fit_reduced = 0` | round-off (2e-13) |
| **Stored outer-layer fits** | `ghost.outer_fit_cache = 0` | round-off (2e-13); much slower |
| **Smaller matrices in the direct velocity fits** | `ghost.reduce_uv = 0` | round-off (2e-13) |
| **AMG set-up kept until the next regrid** | `hypre.amg_reuse = 0` | within the solver's tolerance: 1e-10 (drop), 9e-10 (wall); slower in the wall |
| **Modal analysis in blocks of rows** (`docs/r3-gpu-port.md`, section 8.12), the default in OpenMP and GPU builds; MPI-only builds do not use it | `sph_qr_block = 0` | the flow is identical; the printed modes differ at round-off (6e-20) |
| **Modal analysis on all ranks** | `sph_method = serial` | the flow is identical; the printed modes differ at round-off (1e-14) |

The differences are the largest ones relative to a field's largest value, after 4 steps of a small drop and a small wall case on 2 ranks, each line rolled back alone.

- **When comparing two runs number by number** on more than one rank, set `lb.memory_order = 0` in both. AMReX's default hands boxes to ranks by the memory in use, which changes the order of sums.
- **How well the cut-cell fits meet their conditions at the interface** is printed with every setting: `Max_P_Comp` and `Max_Vel_Comp` in `Data.dat`, and "Errors, max and L2 in enforcing constraint" in the log. Expect round-off: a few 1e-15 of the interface pressure, and 1e-17 or less for the stress in the test cases. (Versions 0045 to 0047 printed 0 with setting 3.)

## Everything at once

These lines give the results of the version this work started from, bit for bit (checked on the small drop and wall cases on 2 ranks):

```
ghost.cut_fit_cache = 1
ghost.bc_fill_beside_box = 0
ghost.fallback_avg_fix = 0
ghost.singular_check = 0
sph_method = serial
```

On 1 rank, add `ghost.outer_fit_patterns = 0` (checked on the drop).

## Run with MPI only, for now

Threads (OpenMP) work and were tested on one workstation, but not on a cluster. Use an AMReX and a hypre built without OpenMP, or set `OMP_NUM_THREADS=1`.

The reduced cut-cell fits need no threads. Whole runs on a 32-core workstation, MPI only, `ghost.cut_fit_cache` 2 against 3:

| case (`Exec/*/tests/`) | ranks | 2 | 3 | faster |
|---|---|---|---|---|
| `inputs.drop-small` | 32 | 12.96 s | 8.88 s | 31 % |
| `inputs.wall-small` | 32 | 12.34 s | 10.80 s | 12 % |
| `inputs.drop-medium` (two runs each) | 32 | 133.8 s | 108.9 s | 19 % |

More than 32 ranks are not measured properly yet.
