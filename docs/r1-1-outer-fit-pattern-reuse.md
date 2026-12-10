# R1-1: reusing outer-layer fits by stencil pattern

Status (2026-12-10): measured (patch 0007), option A chosen; implementation next. Line numbers refer to the baseline snapshot `384edbf`.

## 1. What the outer-layer fits are

The ghost-fluid method needs velocities on both sides of an interface. In the cells on the far side (inside the bubble, outside the drop), the velocity is not solved for, but the stencils that read velocities near the interface (the level-set advection in its tube, the advection terms) reach several cells across it. So the code fills a band of `LAYERS` = 6 layers of non-fluid cells beyond the cut cells with extrapolated velocities.

- **Layer 0** sits next to the fluid and cut cells; layer L sits next to layer L − 1. `GhostCellIdentification` labels the layers in `pmask` (fluid and cut cells 1–20, layer L cells 100 + L).
- **For one layer-L cell**, the code takes every cell in the 7 × 7 × 7 box around it (`stencil` = 3) whose value is already known: fluid and cut cells, plus cells of layers 0 … L − 1 (pmask 1–20 for layer 0, 1 … 99 + L for layer L; `ghostVelocity::inOuterLayerStencil`). These are the N stencil cells, N ≤ 342.
- **It fits one quadratic velocity field to their u, v, w values by least squares** (`ghostVelocity::LS_Third_Order`, `ghostVelocity.cpp:1596`).
  - u and v each have 10 coefficients (1, x, y, z, x², xy, y², xz, yz, z²).
  - w has 6 coefficients of its own (1, x, y, x², xy, y²). Its z-dependence is taken from the u and v coefficients so that the fitted field is divergence-free: ∂w/∂z = −(∂u/∂x + ∂v/∂y).
  - That makes 26 unknowns and 3N equations (u, v and w at each stencil cell). Positions are offsets from the cell centre in units of dx, so they are small integers on these grids. The least-squares row weights are all 1 (`exp_ = 0` in `computeLSQWeights`).
- **The ghost velocity is the fitted field at the cell centre**, that is, the three constant coefficients (u: coefficient 0, v: 10, w: 20).
- **The layers are filled in order**, with a halo exchange between layers (`stencil` ghost cells deep), because layer L uses the layer L − 1 values just computed.

**How the solve works.** The u and v blocks share one 10-column matrix (the Vandermonde of the offsets). The code first reduces them with a QR factorization of that N × 10 matrix (`reduceSharedVandermondeUV`, `ghost.reduce_uv = 1`). It then solves the reduced least-squares problem, of (2·min(N, 10) + N) rows × 26 columns, with a second QR factorization (`leastSquares`).

**The fit weights.** The fitted coefficients are a fixed linear function of the stencil data. So each of the 3 ghost values is a weighted sum of the 3N stencil values:

  u_ghost = Σᵢ (w_uu,i · uᵢ + w_uv,i · vᵢ + w_uw,i · wᵢ), and the same for v_ghost and w_ghost.

That is 3 outputs × 3 inputs × N = **9N fit weights per cell**. u_ghost depends on v and w data too, because of the divergence-free coupling. The weights depend only on the matrix, never on the velocities. They are computed in closed form from the two QR factorizations (`leastSquares::coeffWeights` plus the Vandermonde reflectors) and applied by `ghostVelocity::applyCachedFit`.

## 2. What is stored and what is recomputed

A "geometry" lasts from one interface move to the next: 2 per time step (one per RK stage). Within a geometry the fits are evaluated in several passes: the first after the move, then in the prediction, correction, post-correction and RK stage-2 phases.

| | today (A4 cache, `ghost.outer_fit_cache = 1`) | R1-1, option A (chosen) | R1-1, option B (not chosen) |
|---|---|---|---|
| **Stored** | per cell: the N stencil cells and the 9N fit weights; discarded at every interface move | per pattern (dictionary on each rank, kept across moves): the 9N fit weights and the N stencil offsets; per cell: which pattern it has | as A, plus per pattern the two QR factorizations (N × 10 Vandermonde reflectors and the reduced (2k + N) × 26 factorization) |
| **First pass after a move, every cell** | stencil search (342 mask tests), offsets, matrix (3N × 26), both QR factorizations, solve, closed-form weights; the cell value comes from the direct solve at np = 1 and from the weights at np > 1 | pattern from the masks (342 tests, no arithmetic) and a dictionary lookup | as A |
| **…cell with a known pattern** | (no such shortcut) | no fit at all: gather the 3N stencil velocities, 9N multiply-adds | build the right-hand side, apply the stored reflectors, back-substitute with the stored QR: the same operations as today's direct solve |
| **…cell with a new pattern** | (every cell is new) | the full fit once; weights stored under the pattern; the value from the weights | the full fit once; factorizations and weights stored; the value from the direct solve |
| **Later passes, every cell** | gather the 3N velocities, 9N multiply-adds | same | same |
| **Layer order and exchanges** | layer by layer, exchange between layers | same | same |
| **Bitwise against** | — | np > 1: the existing baselines; np = 1: a new baseline with `ghost.outer_fit_distribute = 1`, which makes the first pass use the weights as np > 1 already does | every existing baseline, np = 1 included |
| **Memory** | 84N bytes per cell (about 12 KB at N ≈ 150), for every layer cell | 9N doubles per pattern, about 4 bytes per cell | about 5 times A's dictionary |

**Why it is bitwise.** Two cells with the same pattern give the solver exactly the same input numbers: the same offsets in the same order, the same row weights (1), the same matrix. They therefore produce the same weights, operation by operation. Applying weights to data is the operation every np > 1 run already uses in every pass, and every run uses it in later passes. A cell that reuses a pattern's weights gets exactly the value it would have got from its own freshly computed weights.

**What makes the offsets exact.** An offset is (x_neighbour − x_cell) / dx, with x = prob_lo + dx·(i + ½). It is an exact small integer when dx is a power of two and prob_lo is a multiple of dx/2: true for Bubble-Drop (512³: dx = 1/32, and 1/64 on the fine level; 64³: 1/4 and 1/8) and Bubble-wall (dx = 1 on the base level, halved per level). The implementation will check this per level and fall back to today's path where it does not hold.

## 3. Expected gain

From the counting mode (patch 0007), local 48³ run, np = 1, first 5 geometries: 125,056 layer cells per geometry, 28,040 distinct patterns in the first geometry, then 0, 0, 0 and 520 new patterns. With the dictionary, the full fits per geometry drop from 125,056 to 28,040 at the start and to a few hundred afterwards, for as long as that rate holds over a longer run. The real `drop-small` and `drop-medium` counts will come from runs with `ghost.outer_fit_pattern_stats = 1`.

What remains per cell in the first pass is the pattern test (342 mask reads) and one weighted sum. The first pass of the outer layers was 49.6 % of the single-rank run (435 s at 117 µs per fit).

## 4. Open design points (for the implementation patch)

- **np > 1.** Today the distribution (`distributeOuterFitWeights`) spreads the full fits of a new geometry over all ranks, and with `outer_fit_remote = 1` the helpers keep the weights and evaluate them. With a dictionary, only new patterns need fits, so the distribution and remote evaluation may no longer be worth their communication. Both evaluation paths are documented as exact (`outer_fit_remote` 0 and 1 give the same values), so keeping or dropping them stays bitwise. This will be decided from the measured counts.
- **Dictionary size.** It grows with new patterns over a run. Counts from longer runs will show whether it needs a cap; a cap would only cost speed, never change values.
- **The counting mode stays** as a diagnostic.
