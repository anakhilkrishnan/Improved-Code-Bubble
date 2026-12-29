#include <array>
#include <ProfileCells.H>
#include "ghostPressure.H"
#include <AMReX_Print.H>

#include <AMReX_Array4.H>
#include <AMReX_BoxIterator.H>

#include <AMReX_ParmParse.H>

namespace mycode
{

ghostPressure::ghostPressure()
{
    amrex::ParmParse pp;
    pp.query("stencil", stencilSize);
    pp.query("PORDER", PORDER);
    {
        amrex::ParmParse ppg("ghost");
        ppg.query("fallback_avg_fix", fallback_avg_fix_);
        ppg.query("singular_check", singular_check_);
        if (singular_check_) fallback_avg_fix_ = 1;   //! as in ghostVelocity
    }

    nMax = (2 * stencilSize + 1) * (2 * stencilSize + 1) * (2 * stencilSize + 1) + 6;

    x_.resize(nMax);
    y_.resize(nMax);
    z_.resize(nMax);
    wi_.resize(nMax);
    P_.resize(nMax);

    // allocate memory once with max possible size
    // if PORDER is 4 then 20 unknowns
    // assuming one intersection at each face => 6 max constraints
    // A.resize(nMax, 20);
    // C.resize(6, 20);
    b.resize(nMax);
    d.resize(6);

    AC.resize(nMax + 6, 20);
}

ghostPressure::~ghostPressure()
{
}

void ghostPressure::setInterfaceData
(
    InterceptData &idt,
    amrex::Array4<int const> const &pmask,
    amrex::Array4<amrex::Real> const &P,
    amrex::BoxArray &grid,
    const amrex::Real* dx,
    const amrex::Real* prob_lo,
    const amrex::Box &vbx,
    const amrex::Array4<int const> *cover
)
{
    INCFSI_CELL_PROFILE("ghostPressure::setInterfaceData()");
    int ni;
    for (ni = 0; ni < idt.n_intercepts; ni++)
    {
        x_(ni) = y_(ni) = z_(ni) = 0.0;
        if (idt.type_[ni] == 0)
        {
            x_(ni) = -idt.frac_[ni];
        }
        else if (idt.type_[ni] == 1)
        {
            y_(ni) = -idt.frac_[ni];
        }
        else if (idt.type_[ni] == 2)
        {
            z_(ni) = -idt.frac_[ni];
        }
        else
        {
            amrex::PrintToFile("log") << "Error in identifying interface type.\n";
            exit(1);
        }
        P_[ni] = idt.P[ni];
        //! R1-3: exactly 1 for exp_ = 0 (see LSQParameters)
        if (exp_ == 0.0)
            wi_(ni) = 1.0;
        else
            computeLSQWeights(wi_(ni), std::fabs(idt.frac_[ni]));
    }

    if (cut_fit_cache_ && !idt.p_pts.empty())
    {
        //! A5: stencil of this geometry recorded on the first pass (same cells, same order)
        for (const auto &iv : idt.p_pts)
        {
            P_[ni] = P(iv);
            LSQParameters(ni, iv, idt.cellid_, prob_lo, dx);
            ni++;
        }
    }
    else
    {
        /// create grown box around cell
        amrex::Box gbx(idt.cellid_, idt.cellid_);
        gbx.grow(stencilSize);

        for (amrex::BoxIterator bit(gbx); bit.ok(); ++bit)
        {
            const amrex::IntVect &iv = bit();
            //! vbx is one of grid's boxes (or empty): same result as grid.contains(iv); cover(iv) == grid.contains(iv)
            if (pmask(iv) == 1 && (cover ? (*cover)(iv) != 0 : (vbx.contains(iv) || grid.contains(iv))))
            {
                P_[ni] = P(iv);
                LSQParameters(ni, iv, idt.cellid_, prob_lo, dx);
                if (cut_fit_cache_) idt.p_pts.push_back(iv);
                ni++;
            }
        }
    }

    nConstraints = idt.n_intercepts;
    nTotal = ni;

    // amrex::PrintToFile("log") << "m = " << nTotal - nConstraints << "\tp = " << nConstraints
    //                           << "\tmp = " << nTotal << "\n";
}

void ghostPressure::cachedFitRhs
(
    InterceptData &idt,
    amrex::Array4<int const> const &pmask,
    amrex::Array4<amrex::Real> const &P,
    amrex::BoxArray &grid,
    const amrex::Real *dx,
    const amrex::Real *prob_lo,
    const amrex::Box &vbx,
    const amrex::Array4<int const> *cover,
    Eigen::VectorXd &rhs
)
{
    setInterfaceData(idt, pmask, P, grid, dx, prob_lo, vbx, cover);
    rhs = P_.head(nTotal);
}

void ghostPressure::fillGhostAndComputeWeights
(
    amrex::Array4<amrex::Real> const &P,
    InterceptData& idt
)
{
    INCFSI_CELL_PROFILE("ghostPressure::fillGhostAndComputeWeights()");
    if (singular_check_)
    {
        fillGhostAndComputeWeightsChecked(P, idt);
        return;
    }

    //! ghost.singular_check = 0: the original ladder. Neither LS nor CLS sets Sing_ (no version of the code did), so every
    //! `if (Sing_)` below is dead: a cell always keeps its first fit (docs/singular-fits.md)
    bool Sing_ = false;
    if (nTotal < 3 + nConstraints)
    {
        computeWeightedAvg(P, idt);
    }
    else if (nTotal < 6 + nConstraints)
    {
        // LS 2nd order
        LS(Sing_, 2, P, idt);

        if (Sing_)
        {
            computeWeightedAvg(P, idt);
        }
    }
    else if (nTotal < 10 + nConstraints)
    {
        // LS 3rd order
        LS(Sing_, 3, P, idt);

        if (Sing_)
        {
            // LS 2nd order
            LS(Sing_, 2, P, idt);
        }
        if (Sing_)
        {
            computeWeightedAvg(P, idt);
        }
    }
    else
    {
        if (PORDER == 4)
        {
            // CLS 4th order
            CLS(Sing_, PORDER, P, idt);

            if (Sing_)
            {
                // CLS 3rd order
                CLS(Sing_, 3, P, idt);
            }
            if (Sing_)
            {
                // CLS 2nd order
                CLS(Sing_, 2, P, idt);
            }
            if (Sing_)
            {
                computeWeightedAvg(P, idt);
            }
        }
        else if (PORDER == 3)
        {
            // CLS 3rd order
            CLS(Sing_, PORDER, P, idt);

            if (Sing_)
            {
                // CLS 2nd order
                CLS(Sing_, 2, P, idt);
            }
            if (Sing_)
            {
                computeWeightedAvg(P, idt);
            }
        }
        else if (PORDER == 2)
        {
            // CLS 2nd order
            CLS(Sing_, PORDER, P, idt);

            if (Sing_)
            {
                computeWeightedAvg(P, idt);
            }
        }
    }
}

/******************************* private members *********************/

void ghostPressure::fillGhostAndComputeWeightsChecked
(
    amrex::Array4<amrex::Real> const &P,
    InterceptData& idt
)
{
    const int nfluid = nTotal - nConstraints;
    const bool constrained = nfluid >= 10;   //! enough cells to meet the interface pressures exactly (CLS); else LS

    const int order = fitladder::lowerUntilSolvable(idt.p_choice, nfluid, PORDER, [&](int ord, double &pivot)
    {
        bool sing = false;
        fit_pivot_ = -1.0;
        if (constrained) CLS(sing, ord, P, idt);
        else LS(sing, ord, P, idt);
        pivot = fit_pivot_;
        return !sing;
    });
    if (order == 1)
    {
        computeWeightedAvg(P, idt);
        //! the average is the fit of order 1, a constant: that is its value at the crossings too (for Max_P_Comp)
        for (int i = 0; i < nConstraints; i++) idt.P_comp[i] = P(idt.cellid_);
    }
}

void ghostPressure::computeLSQWeights(double &weights, double dist)
{
    weights = 1.0 / pow((dist * dist + 1.0), exp_);
}

void ghostPressure::LSQParameters
(
    int ni,
    amrex::IntVect iv1,
    amrex::IntVect cell,
    const amrex::Real *prob_lo,
    const amrex::Real *dx
)
{
    int i = cell[0], j = cell[1], k = cell[2];
    int i1 = iv1[0], j1 = iv1[1], k1 = iv1[2];
    amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
    amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
    amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);

    amrex::Real x1 = prob_lo[0] + dx[0] * (i1 + 0.5);
    amrex::Real y1 = prob_lo[1] + dx[1] * (j1 + 0.5);
    amrex::Real z1 = prob_lo[2] + dx[2] * (k1 + 0.5);

    x_(ni) = (x1 - x) / dx[0];
    y_(ni) = (y1 - y) / dx[1];
    z_(ni) = (z1 - z) / dx[2];

    //! R1-3: exp_ is the constant 0, and pow(x, 0) = 1 for every x, so the row weight 1 / pow(d^2 + 1, exp_) is
    //! exactly 1: skip the distance and the pow call (the same value, bit for bit)
    if (exp_ == 0.0)
        wi_[ni] = 1.0;
    else
        computeLSQWeights(wi_[ni], std::sqrt(x_(ni) * x_(ni) + y_(ni) * y_(ni) + z_(ni) * z_(ni)));
}

void ghostPressure::computeWeightedAvg
(
    amrex::Array4<amrex::Real> const& P,
    InterceptData &idt
)
{
    fallback_avg_++;
    double sum_w, sum_sol;
    if (!fallback_avg_fix_)
    {
        //! the original: over the whole scratch vectors (see ghostVelocity::fallback_avg_)
        sum_w = wi_.sum();
        sum_sol = wi_.dot(P_);
    }
    else
    {
        //! ghost.fallback_avg_fix = 1: over this fit's own entries (interface and stencil)
        sum_w = wi_.head(nTotal).sum();
        sum_sol = wi_.head(nTotal).dot(P_.head(nTotal));
    }

    P(idt.cellid_) = sum_sol / sum_w;

    for (int i = 0; i < nTotal; i++)
    {
        idt.Interpolation_weights[i] = wi_[i] / sum_w;
    }
}

void ghostPressure::setupSystem_LS(int order)
{
    for (int i = 0; i < nTotal; i++)
    {
        AC(i, 0) = wi_(i);
        AC(i, 1) = wi_(i) * x_(i);
        AC(i, 2) = wi_(i) * y_(i);
        AC(i, 3) = wi_(i) * z_(i);

        if (order == 3)
        {
            AC(i, 4) = AC(i, 1) * x_(i); // x^2
            AC(i, 5) = AC(i, 1) * y_(i); // xy
            AC(i, 6) = AC(i, 2) * y_(i); // y^2
            AC(i, 7) = AC(i, 1) * z_(i); // xz
            AC(i, 8) = AC(i, 2) * z_(i); // yz
            AC(i, 9) = AC(i, 3) * z_(i); // z^2
        }

        b(i) = wi_(i) * P_(i);
    }
}

// setup in AC matrix
void ghostPressure::setupSystem_CLS(int order)
{
    int nInternal = nTotal - nConstraints;
    for (int i = 0; i < nInternal; i++)
    {
        int ii = i + nConstraints;
        AC(i, 0) = wi_(ii);          // 1
        AC(i, 1) = wi_(ii) * x_(ii); // x
        AC(i, 2) = wi_(ii) * y_(ii); // y
        AC(i, 3) = wi_(ii) * z_(ii); // z

        if (order > 2)
        {
            AC(i, 4) = AC(i, 1) * x_(ii); // x^2
            AC(i, 5) = AC(i, 1) * y_(ii); // xy
            AC(i, 6) = AC(i, 2) * y_(ii); // y^2
            AC(i, 7) = AC(i, 1) * z_(ii); // xz
            AC(i, 8) = AC(i, 2) * z_(ii); // yz
            AC(i, 9) = AC(i, 3) * z_(ii); // z^2
        }

        if (order > 3)
        {
            AC(i, 10) = AC(i, 4) * x_(ii);          // x^3
            AC(i, 11) = AC(i, 4) * y_(ii);          // x^2y
            AC(i, 12) = AC(i, 6) * x_(ii);          // xy^2
            AC(i, 13) = AC(i, 6) * y_(ii);          // y^3
            AC(i, 14) = AC(i, 9) * z_(ii);          // z^3
            AC(i, 15) = AC(i, 4) * z_(ii);          // x^2z
            AC(i, 16) = AC(i, 9) * x_(ii);          // xz^2
            AC(i, 17) = AC(i, 8) * y_(ii);          // y^2z
            AC(i, 18) = AC(i, 9) * y_(ii);          // yz^2
            AC(i, 19) = AC(i, 1) * y_(ii) * z_(ii); // xyz
        }

        b(i) = P_(ii);
    }

    if (IF_bc == amrex::LinOpBCType::Dirichlet)
    {
        for (int i = 0; i < nConstraints; i++)
        {
            int cRow = i + nInternal;
            AC(cRow, 0) = 1.0;
            AC(cRow, 1) = x_(i);
            AC(cRow, 2) = y_(i);
            AC(cRow, 3) = z_(i);

            if (order > 2)
            {
                AC(cRow, 4) = AC(cRow, 1) * x_(i); // x^2
                AC(cRow, 5) = AC(cRow, 1) * y_(i); // xy
                AC(cRow, 6) = AC(cRow, 2) * y_(i); // y^2
                AC(cRow, 7) = AC(cRow, 1) * z_(i); // xz
                AC(cRow, 8) = AC(cRow, 2) * z_(i); // yz
                AC(cRow, 9) = AC(cRow, 3) * z_(i); // z^2
            }

            if (order > 3)
            {
                AC(cRow, 10) = AC(cRow, 4) * x_(i);         // x^3
                AC(cRow, 11) = AC(cRow, 4) * y_(i);         // x^2y
                AC(cRow, 12) = AC(cRow, 6) * x_(i);         // xy^2
                AC(cRow, 13) = AC(cRow, 6) * y_(i);         // y^3
                AC(cRow, 14) = AC(cRow, 9) * z_(i);         // z^3
                AC(cRow, 15) = AC(cRow, 4) * z_(i);         // x^2z
                AC(cRow, 16) = AC(cRow, 9) * x_(i);         // xz^2
                AC(cRow, 17) = AC(cRow, 8) * y_(i);         // y^2z
                AC(cRow, 18) = AC(cRow, 9) * y_(i);         // yz^2
                AC(cRow, 19) = AC(cRow, 1) * y_(i) * z_(i); // xyz
            }

            d(i) = P_(i);
        }
    }
}

void ghostPressure::LS
(
    bool& sing,
    int order,
    amrex::Array4<amrex::Real> const &P,
    InterceptData &idata
)
{
    INCFSI_CELL_PROFILE("ghostPressure::LS()");
    setupSystem_LS(order);

    int ncols = order == 2 ? 4 : 10;

    Eigen::Block<Eigen::MatrixXd> A_view = AC.topLeftCorner(nTotal, ncols);
    leastSquares ls(A_view);
    if (singular_check_ && unsolvable(ls.smallestPivot(), sing)) return;

    auto b_view = b.topRows(nTotal);

    Eigen::VectorXd soln = ls.getSolutionVec(b_view);

    P(idata.cellid_) = soln(0);

    ls.getWts(idata.Interpolation_weights);

    computePInterface(soln, idata, order);
}

void ghostPressure::CLS
(
    bool& sing,
    int order,
    amrex::Array4<amrex::Real> const &P,
    InterceptData &idata
)
{
    INCFSI_CELL_PROFILE("ghostPressure::CLS()");
    //! A5 (ghost.cut_fit_cache): the solution is a fixed linear map of [d; b] = P_ (interface values, then stencil
    //! values) for this geometry; with the weights stored in idata, skip assembly and QR. Interpolation_weights
    //! (cell value on [d; b]) stay those of the first pass, which equal what the direct fit would give again.
    const int ncoef = (order == 3) ? 10 : -1;
    const bool cacheable = cut_fit_cache_ && ncoef > 0 && IF_bc == amrex::LinOpBCType::Dirichlet;
    const bool cached = cacheable && idata.p_fit_rows == nTotal;
    Eigen::VectorXd soln_c;
    amrex::Real cell_c = 0.0;
    std::array<amrex::Real, 2 * AMREX_SPACEDIM> pc{};
    if (cached)
    {
        if (idata.p_remote)
        {
            //! ghost.cut_fit_remote: the same product (or, with factors, the same solve), evaluated by the helper rank
            //! that holds the weights or the factors
            soln_c = Eigen::Map<const Eigen::VectorXd>(idata.p_sol.data(), ncoef);
        }
        else if (cut_fit_cache_ == 2)
        {
            //! R1-3b: the first pass's solve, repeated with its stored factors on this pass's [d; b]
            AMREX_ALWAYS_ASSERT(idata.p_fac && idata.p_fac->N + idata.p_fac->p == nTotal);
            soln_c = solveCutFitFactors(*idata.p_fac, P_.head(nTotal));
        }
        else
        {
            Eigen::Map<const Eigen::MatrixXd> Wm(idata.p_fit_w.data(), nTotal, ncoef);
            soln_c = Wm.transpose() * P_.head(nTotal);
        }
        P(idata.cellid_) = soln_c(0);
        computePInterface(soln_c, idata, order);
        cut_fit_cached_++;
        if (!cut_fit_verify_) return;
        cell_c = P(idata.cellid_);
        for (int i = 0; i < nConstraints; i++) pc[i] = idata.P_comp[i];
    }
    setupSystem_CLS(order);

    int ncols = 4;
    if (order == 3)
    {
        ncols = 10;
    }
    else if (order == 4)
    {
        ncols = 20;
    }

    int nInternal = nTotal - nConstraints;

    Eigen::VectorXd soln;

    // subvector of current size from b and d
    auto b_view = b.topRows(nInternal);
    auto d_view = d.topRows(nConstraints);

    auto AC_view = AC.block(0, 0, nTotal, ncols);
    if (singular_check_ && !constraintLeastSquares::sizesFit(nTotal, ncols, nConstraints) && unsolvable(0.0, sing)) return;

    if (cacheable && cut_fit_cache_ == 2 && !cached)
    {
        //! R1-3b: the solve and the interpolation weights of cut_fit_cache = 0 (the QR is computed in the stored object
        //! instead of a local one; the same operations), and the factors kept for the later passes of this geometry.
        //! The interpolation weights depend only on the matrix, so the first pass's values are those every later
        //! pass would compute again.
        auto fac = std::make_shared<CutFitFactors>();
        fac->N = nInternal;
        fac->p = nConstraints;
        fac->cls.compute(AC_view, nConstraints);
        if (singular_check_ && unsolvable(fac->cls.smallestPivot(), sing)) return;
        soln = fac->cls.getSolutionVec(b_view, d_view);
        fac->cls.getWts(idata.Interpolation_weights);
        idata.p_fac = std::move(fac);
        idata.p_fit_rows = nTotal;
        cut_fit_computed_++;
        P(idata.cellid_) = soln(0);
        computePInterface(soln, idata, order);
        return;
    }

    constraintLeastSquares cls(AC_view, nConstraints);
    if (singular_check_ && unsolvable(cls.smallestPivot(), sing)) return;
    soln = cls.getSolutionVec(b_view, d_view);
    if (cached)
    {
        //! verify mode: compare the direct fit with the cached outputs, keep the cached ones
        P(idata.cellid_) = soln(0);
        computePInterface(soln, idata, order);
        cut_fit_verify_max_ = std::max(cut_fit_verify_max_, std::abs(P(idata.cellid_) - cell_c) / (std::abs(cell_c) + 1.0));
        for (int i = 0; i < nConstraints; i++)
        {
            cut_fit_verify_max_ = std::max(cut_fit_verify_max_, std::abs(idata.P_comp[i] - pc[i]) / (std::abs(pc[i]) + 1.0));
            idata.P_comp[i] = pc[i];
        }
        P(idata.cellid_) = cell_c;
        return;
    }
    cls.getWts(idata.Interpolation_weights);
    if (cacheable && cut_fit_cache_ == 1)
    {
        //! R1-3: Wb is copied straight from the first rows of V (one copy instead of two)
        Eigen::MatrixXd Wd, V;
        cls.coeffWeights(ncoef, &Wd, V);
        idata.p_fit_w.assign(static_cast<size_t>(nTotal) * ncoef, 0.0);
        Eigen::Map<Eigen::MatrixXd> Wm(idata.p_fit_w.data(), nTotal, ncoef);
        Wm.topRows(nConstraints) = Wd;
        Wm.bottomRows(nTotal - nConstraints) = V.topRows(cls.m());
        idata.p_fit_rows = nTotal;
        cut_fit_computed_++;
    }

    P(idata.cellid_) = soln(0);
    computePInterface(soln, idata, order);
}

//! R1-3b: the first pass's solve on a new right-hand side rhs = P_.head(nTotal) = [interface P (p); stencil P (N)]. The
//! direct path passes b = the stencil part and d = the interface part (setupSystem_CLS copies them unchanged from P_);
//! getSolutionVec copies both into fresh vectors before any arithmetic, so the result is the same, bit for bit.
Eigen::VectorXd ghostPressure::solveCutFitFactors(const CutFitFactors &f, const Eigen::Ref<const Eigen::VectorXd> &rhs)
{
    return f.cls.getSolutionVec(rhs.segment(f.p, f.N), rhs.head(f.p));
}

void ghostPressure::computePInterface
(
    const Eigen::VectorXd &soln,
    InterceptData &idata,
    int order
)
{
    for (int i = 0; i < nConstraints; i++)
    {
        idata.P_comp[i] = soln(0) + soln(1) * x_(i) + soln(2) * y_(i) + soln(3) * z_(i);
        if (order > 2)
        {
            idata.P_comp[i] += soln(4) * x_(i) * x_(i) + soln(5) * x_(i) * y_(i) + soln(6) * y_(i) * y_(i);
            idata.P_comp[i] += soln(7) * x_(i) * z_(i) + soln(8) * z_(i) * y_(i) + soln(9) * z_(i) * z_(i);
        }
        if (order > 3)
        {
            // x^3, x^2y, xy^2, y^3
            idata.P_comp[i] += soln(10) * x_(i) * x_(i) * x_(i) + soln(11) * x_(i) * x_(i) * y_(i) + soln(12) * x_(i) * y_(i) * y_(i) + soln(13) * y_(i) * y_(i) * y_(i);
            // z^3, x^2z, xz^2, y^2z, yz^2, x y z
            idata.P_comp[i] += soln(14) * z_(i) * z_(i) * z_(i) + soln(15) * x_(i) * x_(i) * z_(i) + soln(16) * x_(i) * z_(i) * z_(i) + soln(17) * y_(i) * y_(i) * z_(i) + soln(18) * y_(i) * z_(i) * z_(i) + soln(19) * x_(i) * y_(i) * z_(i);
        }
    }
}

} /*End namespace mycode */
