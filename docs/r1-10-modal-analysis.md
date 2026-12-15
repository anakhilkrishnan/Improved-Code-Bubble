# R1-10: the spherical-harmonic modal analysis

Status (2026-12-15):
- **Part 1** explains the analysis: why it is there, what it computes and how the serial version runs.
- **Part 2** is what it costs.
- **Part 3** gives the options and the proposal.
- **Part 4** (section 10) is the implementation, patch 0017, as you decided on 2026-12-15.

Your rule of 2026-12-09 was: the output stays bitwise identical, and how often it runs is open. On 2026-12-14 you leaned towards a distributed QR as the long-term solution, and section 8 works that out with measurements. On 2026-12-15 you decided:
- **Default:** a distributed QR with the mean radius subtracted, together with the faster harmonics. This relaxes the bitwise rule for the modes files only.
- **`sph_method = serial`:** a switch that keeps the serial method.
- **`write_modes_i`** is up to the user; it stays at 1 in the test inputs.

The figures are PNG files in `docs/figures/`. The two flow diagrams are written in Mermaid, which GitHub draws.

---

# Part 1. The analysis as it is

## 1. Why it is there

- **The test cases have two interfaces:** a gas bubble (radius 1) at the centre of a liquid drop (radius 7), both centred at (0, 0, 0) (inputs `bubble.cp`, `drop.cp`, `bubble.radius`, `drop.radius`).
  - The pressure outside the drop oscillates (`drop.P0_dp = 0.7`, `drop.P0_freq = 0.24`), so the bubble pulsates.
  - Both surfaces start as spheres.
- **The analysis records how far each surface is from a sphere, and in which way:** one number per spherical-harmonic mode, at regular times. Figure 2 shows what single modes look like.
- **Read over time,** these numbers show whether a surface stays spherical or develops a shape oscillation or instability, and in which mode. A mode of degree l = 2 is a stretch, l = 3 a pear shape, and higher l are finer ripples.
- **It is pure output.** The flow solution never reads it: the analysis writes its own file and nothing else.

(You know the physics question this serves; correct me where this describes it wrongly.)

## 2. What it computes

For one interface at one moment:

- **Data.** The N points where the interface crosses the finest grid ("cut points"). For each point: its distance r from the interface's centre, and its direction, given by the polar angle θ (0 at +z) and the azimuth φ.
- **Model.** The radius as a sum of spherical harmonics up to degree L − 1, with L = `N_modes` = 10:

  $$r(\theta,\varphi) \approx c_0 + \sum_{l=1}^{L-1}\Big[a_{l0}\,\mathrm{Re}\,Y_l^0 + \sum_{m=1}^{l}\big(a_{lm}\,\mathrm{Re}\,Y_l^m - b_{lm}\,\mathrm{Im}\,Y_l^m\big)\Big]$$

  - **The unknowns:** 1 + 3 + 5 + … + 19 = 100 numbers.
  - **The functions:** Y_l^m are the orthonormal complex spherical harmonics with the Condon–Shortley phase (Boost's convention). For m = 0 only the real part enters.
  - **What the coefficients mean:**
    - c₀ is the mean radius;
    - the l = 1 terms say how far the shape has moved from the fixed centre;
    - l ≥ 2 are deformations.
- **Fit.** Least squares: the 100 numbers that minimise Σᵢ (rᵢ − model(θᵢ, φᵢ))².
  - In matrix form A c ≈ r: A has one row per point and one column per function (N × 100), and r holds the N radii.
  - The columns are in the order c₀, then for each l: m = 0 (Re), m = 1 (Re, −Im), …, m = l (Re, −Im). Degree l starts at column l².
- **Output.** One line per call in `Output/modes/<name>.dat`: the time and the 100 coefficients, in that order, printed with `%.6e` (7 significant digits).

![Cut points of the drop](figures/r1-10-cut-points.png)

**Figure 1.** The data of one fit.
- **(a)** A cut cell's points lie on the lines that join its centre to its neighbours' centres, where the interface crosses them.
- **(b)** The drop's 56,520 points in `drop-small` at t = 0.1875, at their angles. The colour is the distance from the mean radius.
  - The drop is within 4 × 10⁻⁵ of a sphere of radius 7.
  - What is left has the cubic symmetry of the grid: outward towards the cube's corners (θ ≈ 55° and 125°, φ = ±45° and ±135°), inward towards its faces and edges.
  - This is the imprint of the Cartesian grid on the sphere.

![Shapes of single modes](figures/r1-10-mode-shapes.png)

**Figure 2.** What single basis functions do to a sphere, with an exaggerated amplitude (red: pushed out, blue: pulled in).

**What the drop's line looks like** at t = 0.1875 in `drop-small` (Figure 4a, section 7):
- **c₀ = 6.999918.**
- **Seven modes between 4 × 10⁻⁷ and 3 × 10⁻⁵:** those with the grid's cubic symmetry (l = 4, 6, 8 with m = 0, 4, 8). They make the pattern of Figure 1b.
- **Seven more between 3 × 10⁻¹⁰ and 1.3 × 10⁻⁸,** all of even l and even m.
- **The other 85 lie between 10⁻¹⁷ and 10⁻¹³.**

## 3. How it runs: the serial method

This is the method of all versions before patch 0017. Since 0017 it is `sph_method = serial`; the default is the distributed method of sections 8 and 10.

```mermaid
flowchart TB
  subgraph ALL["Every rank"]
    C["1 Collect<br/>its own cut cells on the finest level become points x, y, z"]
  end
  C --> G["2 Gather<br/>each interface's points go to one rank, 24 bytes per point<br/>bubble to rank 0, drop to rank 1"]
  subgraph ONE["The interface's analysis rank, alone"]
    A["3 Angles<br/>r, theta, phi of each point about the interface's centre"]
    M["4 Matrix<br/>one row of 100 values per point: 54 Boost calls"]
    Q["5 Least squares<br/>pivoted QR of the N x 100 matrix, on a copy of it"]
    W["6 Write<br/>time and 100 coefficients appended to Output/modes/name.dat"]
    A --> M --> Q --> W
  end
  G --> A
  C -.-> R["7 The other ranks go on with the next step<br/>and wait at their next collective call<br/>until the analysis rank arrives"]
```

Step by step (`incFSI::SpHModalAnalysis()`, `Src/incFSI/incFSI_interface.cpp`; called from `Src/incFSI/incFSI.cpp`):

0. **When.** Once after initialisation, then at the end of every step whose number is a multiple of `write_modes_i` (after `WriteDataFile` and `ErrorFile`). It is controlled by `do_sph_modal_analysis`, `N_modes` and `write_modes_i`. The test inputs use `write_modes_i = 1`, the code's default is 10. A 12-step run makes 13 calls.
1. **Collect (every rank).** For each interface, each rank walks the cut cells in its own boxes on the finest level (the interface's intercept data).
   - A cut cell has one to three intercepts. Each lies on the line from the cell's centre to a neighbour's centre, along x, y or z.
   - The point is the cell centre moved by the intercept's fraction along that line (Figure 1a).
2. **Gather.**
   - **Counts:** every rank learns all ranks' point counts (one `MPI_Allreduce`, two `MPI_Allgather`).
   - **Points:** `MPI_Gatherv` sends all points of the interface to its analysis rank. The rank is set by `getBubbleDistribution`: interface i goes to rank i, so the bubble goes to rank 0 and the drop to rank 1.
   - **Order:** the points arrive in rank order, and within a rank in the order of its boxes and cells.
3. **Angles (analysis rank).**
   - The offset from the interface's centre (`Xcp`, `Ycp`, `Zcp`). The centre is the input value, constant during the run.
   - r = √(x² + y² + z²), θ = acos(z/r), φ = atan2(y, x).
4. **Matrix (analysis rank).**
   - **Each row:** 1 and the 99 harmonic values, from 54 calls of `boost::math::spherical_harmonic(l, m, θ, φ)`.
   - **Why each call is slow:** Boost works in long double by default, and every call starts from scratch. It recomputes:
     - sin θ, cos θ and |sin θ|^m;
     - the Legendre recurrence from P_m^m up to P_l^m;
     - a gamma-function ratio and a square root for the normalisation;
     - cos mφ and sin mφ.
   - **The result:** an N × 100 matrix of doubles, stored by columns (Eigen `MatrixXd`).
5. **Least squares (analysis rank).** `leastSquares` uses Eigen's `ColPivHouseholderQR`.
   - It first copies the matrix, then factors the copy in 100 steps.
   - Each step takes the remaining column with the largest norm, reflects it onto one entry, and updates all remaining columns.
   - Then it solves for the 100 coefficients with r as the right-hand side.
6. **Write (analysis rank).**
   - It appends the line to the interface's file.
   - It also computes norms per degree and a mean radius, which are never written.
7. **The other ranks take no further part after step 2.** They go back to the time step and run until the next call that needs every rank (a halo exchange, a reduction, a regrid). There they wait until the analysis rank arrives. In the profiles this waiting shows up under those calls, not under the analysis (Figure 3).

---

# Part 2. What it costs

## 4. Time

![Where the ranks spend the run at np = 96](figures/r1-10-rank-time.png)

**Figure 3.** `drop-medium` at np = 96 on the cluster (patch 0014). The rank that fits the drop spends 133 s in the analysis; the other 95 ranks spend that time waiting. Without the analysis the run would take about 89 s instead of 222 s. The other ranks' own work is taken as equal to the analysis rank's; their profiles show the waiting spread over several regions.

**Profiles of 0014:**

| run | analysis, one rank | share of the run |
|---|---|---|
| `drop-small`, np = 1 (Threadripper) | 17.1 s in 9 calls | 9 % |
| `drop-small`, np = 8 (Threadripper) | 17.0 s in 9 calls | 29 % (the other 7 ranks wait) |
| `drop-medium`, np = 96 (cluster) | 132.8 s in 13 calls, 10.2 s per call | 60 % (the other 95 ranks wait) |

The analysis has not changed since the start. In the baseline profile it was spread over two rows: 102.5 s of `Program()` and about 27 s of `leastSquares::factor`.

**Inside one call** (Claude's machine; `drop-small`, 2 steps, np = 2; timers in a scratch build):

| part | time per call | share |
|---|---|---|
| filling the matrix (24 µs per point, 0.44 µs per Boost call) | 1.35 s | 81 % |
| QR factorization | 0.30–0.36 s | 18 % |
| collect, gather, solve, write | 0.03 s | 1 % |

That is for the drop's 56,520 points; the bubble (1,248 points) costs almost nothing.

## 5. Memory, and very large runs

- **The gather to one rank does not depend on the number of nodes.** Each interface's points always go to one rank.
- **That rank holds the whole matrix** (800 bytes per point), and Eigen's QR first makes a copy of it (another 800 bytes per point). The analysis peaks at about 1.6 KB per cut point there.
- **The number of points is set by the fine-grid resolution around the interface:** 4 times more per doubling.
- **The gather itself is small:** 24 bytes per point.

| fine grid around the drop | cut points | analysis peak on one rank today | time per call today (one core, Threadripper) |
|---|---|---|---|
| 128³ (`drop-small`) | 57,000 (measured) | 92 MB | 1.7 s (measured) |
| 256³ (`drop-medium`) | about 230,000 | about 370 MB | about 7 s (10.2 s measured on the cluster) |
| 512³ | about 0.9 million | about 1.5 GB | about 27 s |
| 1024³ | about 3.6 million | about 5.9 GB | about 110 s |
| 2048³ | about 14.5 million | about 24 GB | about 7 minutes |

**Whether a run dies of memory depends on the cluster.**
- A cluster node has 754 GB for 48 ranks, about 15.7 GB per rank on average.
- Under a per-node limit, a large analysis survives as long as the other ranks on its node leave room; under a per-task or per-core limit, it dies at that limit.
- The bubble's and the drop's analyses both run on the first node, together with AMReX's I/O rank (rank 0).

**Time becomes a problem first.** At 1024³ every step would wait about 2 minutes for one rank.

**Under the bitwise rule, the whole matrix must be on one rank.** The pivoted QR picks each pivot from the norms of whole columns and adds each column up in one fixed order; rows split over ranks would change that order.

---

# Part 3. Improving it

## 6. The options

**Results bitwise identical:**

1. **Shared work in the harmonics (ready; checked).**
   - **What:** a new class, `SphHarmonicRows`, fills a row with the same Boost functions on the same arguments, in the same order and in long double. It does each piece of work that does not change only once:
     - per (l, m): the normalisation;
     - per point: sin θ, cos θ;
     - per point and m: |sin θ|^m, cos mφ, sin mφ, and one run of the Legendre recurrence for all l.
   - **Check:** compared with Boost on 220 million entries (random angles, both poles, φ = ±π, points next to the axis, the drop's real points): no differences.
   - **Boost versions:** the routines involved have the same arithmetic in Boost 1.79 (your cluster) and 1.83 (here).
   - **Gain:** the fill is 6.5 times faster, and a call takes 1.66 s → about 0.57 s.
2. **Spread the fill over all ranks.**
   - **What:** each rank builds the rows of its own points, and the analysis rank gathers the matrix column by column. The centre is the same on every rank, so the rows are the same numbers.
   - **Gain:** the analysis rank is left with only the QR.
3. **QR in place, analyses on different nodes.**
   - **What:** Eigen's QR factors the matrix itself instead of a copy, which halves the peak; this gave the same bits with Eigen 3.4 on the drop's matrices and on random ones. Each interface's analysis would also go to a rank on a different node.
   - **Gain:** memory, not time.
4. **A background thread for the QR** on the analysis rank.
   - **When it helps:** only where that rank has an idle core.

**Results different at round-off level:**

5. **Distributed QR** (section 8).
6. **Run it less often** (`write_modes_i`): your choice, by inputs alone.

**Estimates for np = 96 (`drop-medium`), scaled from the measured split:**

| option | output | analysis | whole run |
|---|---|---|---|
| today | | 133 s | 222 s |
| 1 | bitwise identical | about 42 s | about 130 s |
| 1 + 2 (+ 3) | bitwise identical | about 27 s | about 115 s |
| 1 + 5 (section 8) | small values change, and become more accurate | a few seconds | about 90 s |

## 7. How accurate is today's output?

To judge any change I solved the same least-squares problems (the drop at three times) once more in long double, as a reference.

![Coefficients and errors](figures/r1-10-coefficients.png)

**Figure 4.** The drop in `drop-small` at t = 0.1875.
- **(a)** Today's 100 values against the long-double solve.
- **(b)** The error of each method against the long-double solve:
  - today's pivoted QR on one rank;
  - a distributed QR over 96 blocks;
  - the same with the mean radius subtracted first (section 8).

What it shows:
- **The 15 values above 10⁻¹² are right to all 7 printed digits today.**
- **The other 85 carry today's round-off,** about 5 × 10⁻¹⁶ (median) and up to 3.5 × 10⁻¹⁴. How much that matters depends on how large the true values are:
  - **At t = 0 and after the first step,** the 85 true values are around 10⁻¹⁸. Today's printed values (10⁻¹⁶ to 10⁻¹⁵) are round-off in every digit.
  - **By t = 0.1875,** small real content between 10⁻¹⁷ and 10⁻¹³ has appeared. Today's values get it to roughly one digit: 49 of the 85 are within 10 %.

## 8. Proposal: a distributed QR with the mean radius subtracted

```mermaid
flowchart TB
  subgraph EACH["Every rank with points"]
    P1["rows of its own points<br/>same numbers as today"] --> P2["QR of its rows<br/>right-hand side: r minus the mean radius"] --> P3["a 100 x 100 triangle<br/>and 100 numbers"]
  end
  P3 --> T1["Tree, level 1<br/>ranks pair up: stack two triangles, QR again"]
  T1 --> T2["Tree, level 2, 3, ...<br/>7 levels at 96 ranks, 14 at 9,600"]
  T2 --> S["Analysis rank<br/>solve the last triangle, add the mean radius back to c0,<br/>write the line as today"]
```

**How it works:**
1. **Rows.** Each rank makes the rows of its own points, with option 1, so they are bitwise the same numbers as today's.
2. **Mean radius.** Each rank adds up its radii. The partial sums are added on one rank in rank order and sent back to every rank: the same value everywhere, and the same in a repeat run with the same number of ranks.
3. **Local QR.** Each rank with points factors its rows (Householder QR without pivoting), with r minus the mean radius as the right-hand side. That leaves a 100 × 100 triangle and 100 numbers per rank; a rank with fewer than 100 points passes its rows on as they are.
4. **Tree.** The ranks are combined in pairs: two triangles stacked, factored again, one triangle left. Each message is 80 KB; there are log₂(ranks) levels.
5. **Solve and write.** The analysis rank solves with the last triangle, adds the mean radius back to c₀, and writes the line as today.

**Why subtract the mean radius.** In exact arithmetic it changes nothing: the constant is one of the 100 functions, so the fit of r minus a constant is the same fit with c₀ shifted by that constant. In floating point it matters, because the radius is about 7 while the modes are 10⁻⁵ and smaller:
- **Today's pivoted QR handles the constant column first,** so the modes come out of a remainder that no longer holds the large part. That is why its 15 real modes are right to all digits.
- **A distributed QR without the subtraction** mixes rounding of the size of the radius into every block. Measured, that moved the last printed digits of 2 to 12 of the 15 real modes, those of size 10⁻⁹ to 10⁻¹⁰.
- **With the mean radius subtracted,** no block holds a large part.
- **The value subtracted must be close to the current mean.** With a value 30 % off, the benefit was gone.

**Measured** on the drop's real matrices at three times, with 1, 2, 8, 96, 960 and 9,600 blocks (Figure 4b for 96):
- **Every one of the 15 real modes prints exactly as today,** and as the long-double solve, at every block count.
- **c₀ is right to its last bit, every other value to about 10⁻¹⁸:** about 1,000 times more accurate than today.
- **The 85 small values change.** Today's round-off is replaced by values close to the long-double solve. They no longer match today's files digit for digit, and they differ between rank counts at about the 10⁻¹⁸ level.

**Cost:**
- **Work:** each rank factors only its own rows, plus a tree of small factorizations.
- **Memory:** each rank holds its own rows and an 80 KB triangle; no rank holds anything proportional to the whole interface, at any resolution.
- **Estimate for np = 96:** a few seconds of analysis in the whole run, about 90 s for the run.

**Edge case.** An interface with fewer than 100 points cannot determine 100 numbers. Today's pivoted QR then returns one particular least-squares answer. I would keep today's serial path for that case, and for any fit whose final triangle shows a near-zero pivot, so that such calls give exactly today's answer.

**Checks:**
- **The flow output stays bitwise identical** (checkpoints, `Data.dat`), because the analysis feeds nothing back. That is checked as always.
- **The modes files:**
  - every value above 10⁻¹² identical in print to today's files;
  - every value within 10⁻¹⁷ of a long-double solve of the same points, by a check program in `tests/` that reads points dumped by a check option;
  - at np = 1 and 2 here, 1 and 8 on the Threadripper, 96 on the cluster.
- **A switch keeps today's serial method** (`sph_method = serial`) for comparison, at no cost when not used.

**Your decision (2026-12-15):** options 1 + 5, the switch to the serial method, and the edge-case rule above. `write_modes_i` stays up to the user. Implemented in patch 0017 (section 10).

## 9. Found on the way (no change proposed)

- **The fit is about a fixed point.** The centre (`Xcp`, `Ycp`, `Zcp`) is the input value, or the value saved in a checkpoint. The analysis does not move it with the interface, so the l = 1 terms record any drift of the shape away from it.
- **Unused work.** The norms per degree (stored in `Vec` after the solve) and the mean radius (`meanRad`) are computed but never written.
- **Rank 0's node.** The bubble's and the drop's analyses run on ranks 0 and 1, the same node as AMReX's I/O rank. Under section 8 this no longer matters.

---

# Part 4. The implementation

## 10. Patch 0017

**Inputs:**

| input | default | meaning |
|---|---|---|
| `sph_method` | `distributed` | `distributed`: sections 8 and 10. `serial`: the serial method of section 3, with the faster rows; its files are identical, byte for byte, to those of the versions before 0017. |
| `sph_dump_points` | 0 | 1 writes each call's points to `Output/modes/<name>_points_<step>.bin`, for the check program. It does not change the results. |

**Code:**
- **`Src/incFSI/SphHarmonicRows.H` (new):** the rows of the matrix (option 1). Both methods use it.
- **`Src/incFSI/sphModalFit.H`, `.cpp` (new):** `sphTreeLeastSquares`, the distributed least squares of section 8:
  - each rank factors its own rows (Householder QR in place, keeping a 101 × 101 triangle);
  - the triangles are combined pairwise in a binary tree rooted at the interface's rank, with plain `MPI_Send`/`MPI_Recv` and a tag from `amrex::ParallelDescriptor::SeqNum()`;
  - that rank solves with the last triangle.

  It returns false on every rank when the fit is not determined (fewer rows than coefficients, or a pivot at or below 1e-10 times the largest); then the caller uses the serial method for that call.
- **`incFSI::SpHModalAnalysis()`** (`Src/incFSI/incFSI_interface.cpp`). Per interface:
  1. collect the points as before;
  2. count them;
  3. if distributed:
     - the rows of the own points, plus the radius in a last column;
     - the mean radius: partial sums from all ranks, added in rank order, the same value on every rank;
     - subtract the mean, run the tree, add the mean back to c₀, write;
  4. if serial, or if the distributed fit is not determined: the gather and the pivoted QR as before.

  Each interface is told once in the log when it has fewer points than coefficients. The file is written by the same rank as before, in the same format.
  - **New profiler regions:** `SpH_collect`, `SpH_rows`, `SpH_local_qr`, `SpH_tree`, `SpH_write`, `SpH_serial`.
- **`tests/sph_check.cc`, `tests/build_sph_check.sh` (new):** the check program of section 8, for runs with `sph_dump_points = 1`. For every call it:
  - checks the rows against Boost, bit for bit;
  - solves the same points with the serial method and in long double;
  - compares the line of the modes file. With `--serial`: identical to the serial method's line, character for character. Otherwise: within 1e-10 times the shape's deviation from a sphere of the long-double solve, beyond the printed rounding.
- **`tests/compare_runs.sh`** also compares the modes files. They differ between the two methods, reported with exit code 3.

**Local checks** (Claude's machine; 32³ variant, 4 steps with a regrid; against the 0014 build):

| run | checkpoints, `Data.dat` | modes files | `tests/sph_check` |
|---|---|---|---|
| np = 1, default (distributed) | identical | different (428 of 500 drop values, 439 of 500 bubble values) | pass: errors 1e-19 to 6e-18 (the serial method's: up to 1.3e-14); real modes printed as the long-double solve, all of them |
| np = 1, `sph_method = serial` | identical | **identical, byte for byte** | `--serial`: every line identical to the serial method's |
| np = 2, default | identical | different | pass: errors 1e-19 to 9e-18 |
| np = 2, `sph_method = serial` | identical | **identical, byte for byte** | |
| np = 2, `N_modes = 20` (400 coefficients), default | identical | bubble (144 to 312 points) identical to the serial run, as the edge-case rule says; drop different | drop: pass, 55 of 55 real modes as the long-double solve; bubble `--serial`: identical |

- **The distributed files at np = 1 and np = 2 differ only in values at round-off level.** The real modes are the same in print (all equal the long-double solve).
- **Example, the first line of `drop.dat` (t = 0):**
  - the l = 1 values are now about 2 × 10⁻¹⁸ (with 0014: about 2 × 10⁻¹⁶, round-off);
  - real modes such as −1.473554e-10 and 2.049510e-10 print as before.

**Time** (`drop-small`, 2 steps, np = 2, 3 calls; same session):

| build | analysis per call | where |
|---|---|---|
| 0014 | 1.68 s | on the drop's rank |
| 0017, `sph_method = serial` | 0.55 s | on the drop's rank (the faster rows alone) |
| 0017, default | 0.24 s (rows 0.11 s, local QR 0.12 s, tree < 1 ms) | on each rank, at the same time |

- **The whole 2-step run at np = 2 shortens only a little:** 59.8 s → 58.5 s. There the rank doing the analysis was partly idle anyway.
- **At np = 96 every rank does about 1/96 of the drop's points.** The analysis should drop from 133 s to well under a second in all, and the run from 222 s towards the 89 s of section 4. Your cluster run will show it.

