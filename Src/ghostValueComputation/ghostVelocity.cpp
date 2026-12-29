#include <ProfileCells.H>
#include "ghostVelocity.H"

#include <cmath>
#include <array>

#include <AMReX_ParmParse.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Print.H>

#include <constraintLeastSquares.H>
#include <leastSquares.H>
#include <lsqReduce.H>

namespace mycode
{

namespace
{
//! t1 and t2 are built from n = grad(psi) so that n, t1, t2 are mutually orthogonal algebraically; only rounding
//! remains. n is not normalised, so the rounding error of the dot products scales as |n|^2 (t1.n) and |n|^3 (t2.n,
//! t1.t2): an absolute 1e-14 test fails on rounding alone once |n| exceeds ~2.5. Test the cosines instead.
//! Zero or non-finite n passes, as with the absolute test.
void checkTangentsOrthogonal(double nx, double ny, double nz, double t1x, double t1y, double t1z,
                             double t2x, double t2y, double t2z)
{
    constexpr double tol = 1.0E-10;
    const double nn = std::sqrt(nx * nx + ny * ny + nz * nz);
    const double n1 = std::sqrt(t1x * t1x + t1y * t1y + t1z * t1z);
    const double n2 = std::sqrt(t2x * t2x + t2y * t2y + t2z * t2z);
    const double d1 = t1x * nx + t1y * ny + t1z * nz;
    const double d2 = t2x * nx + t2y * ny + t2z * nz;
    const double d12 = t1x * t2x + t1y * t2y + t1z * t2z;

    if (std::fabs(d1) > tol * n1 * nn || std::fabs(d2) > tol * n2 * nn || std::fabs(d12) > tol * n1 * n2)
    {
        amrex::AllPrint() << "Normals and tangents are non-orthogonal! n = (" << nx << ", " << ny << ", " << nz
                          << "), |n| = " << nn << ", t1.n = " << d1 << ", t2.n = " << d2 << ", t1.t2 = " << d12 << "\n";
        amrex::Abort("Normals and tangents are non-orthogonal!");
    }
}
} // namespace

ghostVelocity::ghostVelocity()
{
    amrex::ParmParse pp;

    pp.get("PORDER", PORDER);
    pp.get("stencil", stencilSize_);
    pp.get("LAYERS", LAYERS);

    //! 3rd-order velocity fits: reduce the shared-V u/v blocks before the QR (1 = on, 0 = full system)
    {
        amrex::ParmParse ppg("ghost");
        ppg.query("reduce_uv", reduce_uv_);
        ppg.query("fallback_avg_fix", fallback_avg_fix_);
        ppg.query("singular_check", singular_check_);
        if (singular_check_ != 0 && singular_check_ != 1) amrex::Abort("ghost.singular_check must be 0 or 1");
        //! the last resort of the checked fits is the average over the fit's own points
        if (singular_check_) fallback_avg_fix_ = 1;
    }

    int nMax = (2 * stencilSize_ + 1) * (2 * stencilSize_ + 1) * (2 * stencilSize_ + 1) + 6;

    x_.resize(nMax);
    y_.resize(nMax);
    z_.resize(nMax);
    wi_.resize(nMax);
    U_.resize(nMax);
    V_.resize(nMax);
    W_.resize(nMax);

    // allocate memory once with max possible size
    // if PORDER is 4 then 50 unknowns
    // assuming one intersection at each face => 6 max constraints
    //  for dirichlet conditions 3*6 max constraints
    AC_.resize(AMREX_SPACEDIM * (nMax + 6), 50);
    b_.resize(AMREX_SPACEDIM * nMax);
    d_.resize(AMREX_SPACEDIM * 6);

    AR_.resize(2 * 10 + nMax + 2 * 6, 26);
    bR_.resize(2 * 10 + nMax);

    //! first resetSystem() zeroes all of AC_ (resize leaves it uninitialised)
    usedRows_ = AC_.rows();
    usedCols_ = AC_.cols();
}

ghostVelocity::~ghostVelocity()
{
}

void ghostVelocity::setInterfaceData
(
    InterceptData &idt,
    amrex::Array4<int const> const &pmask,
    amrex::Array4<amrex::Real> const &U,
    const amrex::BoxArray &grid,
    const amrex::Real *dx,
    const amrex::Real *prob_lo,
    const amrex::Box &vbx,
    const amrex::Array4<int const> *cover
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::setInterfaceData()");
    int ni;
    for (ni = 0; ni < idt.n_intercepts; ni++)
    {
        x_[ni] = y_[ni] = z_[ni] = 0.0;
        if (idt.type_[ni] == 0)
        {
            x_[ni] = -idt.frac_[ni];
        }
        else if (idt.type_[ni] == 1)
        {
            y_[ni] = -idt.frac_[ni];
        }
        else if (idt.type_[ni] == 2)
        {
            z_[ni] = -idt.frac_[ni];
        }
        else
        {
            amrex::PrintToFile("log") << "Error in identifying interface type.\n";
            exit(1);
        }
        U_[ni] = idt.u[ni];
        V_[ni] = idt.v[ni];
        W_[ni] = idt.w[ni];
        // computeLSQWeights(wi_[ni], std::fabs(idt.frac_[ni]));
        wi_[ni] = 0.0;
    }
    nConstraints_ = ni;

    if (cut_fit_cache_ && !idt.vel_pts.empty())
    {
        //! A6: stencil of this geometry recorded on the first pass (same cells, same order)
        for (const auto &iv : idt.vel_pts)
        {
            LSQParameters(ni, iv, idt.cellid_, U, prob_lo, dx);
            ni++;
        }
    }
    else
    {
        /// create grown box around cell
        amrex::Box gbx(idt.cellid_, idt.cellid_);
        gbx.grow(stencilSize_);

        for (amrex::BoxIterator bit(gbx); bit.ok(); ++bit)
        {
            const amrex::IntVect &iv = bit();
            //! vbx is one of grid's boxes (or empty): same result as grid.contains(iv); cover(iv) == grid.contains(iv)
            if (pmask(iv) == 1 && (cover ? (*cover)(iv) != 0 : (vbx.contains(iv) || grid.contains(iv))))
            {
                LSQParameters(ni, iv, idt.cellid_, U, prob_lo, dx);
                if (cut_fit_cache_) idt.vel_pts.push_back(iv);
                ni++;
            }
        }
    }

    nTotal_ = ni;
    nInternal_ = nTotal_ - nConstraints_;
}

void ghostVelocity::cachedFitRhs
(
    InterceptData &idt,
    amrex::Array4<int const> const &pmask,
    amrex::Array4<amrex::Real> const &U,
    const amrex::BoxArray &grid,
    const amrex::Real *dx,
    const amrex::Real *prob_lo,
    const amrex::Box &vbx,
    const amrex::Array4<int const> *cover,
    Eigen::VectorXd &bw
)
{
    setInterfaceData(idt, pmask, U, grid, dx, prob_lo, vbx, cover);
    const int N_ = nTotal_ - nConstraints_;
    bw.resize(3 * N_);
    for (int i = nConstraints_; i < nTotal_; i++)
    {
        const int j = i - nConstraints_;
        bw[j] = wi_[i] * U_[i];
        bw[j + N_] = wi_[i] * V_[i];
        bw[j + 2 * N_] = wi_[i] * W_[i];
    }
}

void ghostVelocity::setOuterLayerData
(
    int layer,
    const amrex::IntVect& cell,
    amrex::Array4<int const> const &pmask,
    amrex::Array4<amrex::Real> const &Vel,
    const amrex::Real *dx,
    const amrex::Real *prob_lo,
    std::vector<amrex::IntVect> *pts
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::setOuterLayerData()");
    if (pts) pts->clear();
    amrex::Box bx(cell, cell);
    bx.grow(stencilSize_);
    int i_ = 0;
    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit)
    {
        const amrex::IntVect &iv = bit();
        if (inOuterLayerStencil(layer, pmask(iv)) && iv != cell)
        {
            LSQParameters(i_, iv, cell, Vel, prob_lo, dx);
            if (pts) pts->push_back(iv);
            i_++;
        }
    }
    nTotal_ = i_;
}

void ghostVelocity::resetSystem()
{
    INCFSI_CELL_PROFILE("ghostVelocity::resetSystem()");
    //! only the part handed out since the last reset can be non-zero
    AC_.topLeftCorner(usedRows_, usedCols_).setZero();
    usedRows_ = 0;
    usedCols_ = 0;
    b_.setZero();
    d_.setZero();
}

void ghostVelocity::fillGhostVelocity
(
    InterceptData &idt,
    amrex::Array4<int const> const& pmask,
    amrex::Array4<amrex::Real> const& Vel,
    const amrex::BoxArray& grid,
    const amrex::Real* dx,
    const amrex::Real* prob_lo,
    const amrex::Real &Mu,
    const amrex::Box &vbx,
    const amrex::Array4<int const> *cover
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::fillGhostVelocity()");
    setInterfaceData(idt, pmask, Vel, grid, dx, prob_lo, vbx, cover);

    if (singular_check_)
    {
        fillGhostVelocityChecked(idt, Vel, Mu, dx);
        return;
    }

    //! ghost.singular_check = 0: the original ladder. None of the fits sets Sing_ (no version of the code did), so every
    //! `if (Sing_)` below is dead: a cell always keeps its first fit, whether its cells determine it or not
    //! (docs/singular-fits.md)
    bool Sing_ = false; // Need this. Sing_ is only changed to true.

    int Num_i_ = nConstraints_;
    int Num_ = nTotal_;

    if (Num_ < 3 + Num_i_)
    {
        computeWeightedAvg(idt, Vel);
        amrex::PrintToFile("log") << " Inside first \n";
    }
    else if (Num_ < 6 + Num_i_)
    {
        LS_Second_Order(Sing_, idt.cellid_, Vel);

        if (Sing_)
        {
            computeWeightedAvg(idt, Vel);
        }
        amrex::PrintToFile("log") << " Second first \n";
    }
    else if (Num_ < 10 + Num_i_)
    {
        LS_Third_Order(Sing_, idt.cellid_, Vel);

        if (Sing_)
        {
            LS_Second_Order(Sing_, idt.cellid_, Vel);
        }
        if (Sing_)
        {
            computeWeightedAvg(idt, Vel);
        }
        amrex::PrintToFile("log") << " Third first \n";
    }
    else
    {
        if (PORDER == 4)
        {
            shearFree_Vel_Fourth_Order(Sing_, idt, Vel, Mu, dx);
            if (Sing_)
            {
                shearFree_Vel_Third_Order(Sing_, idt, Vel, Mu, dx);
                amrex::PrintToFile("log") << " Inside second ";
            }
            if (Sing_)
            {
                shearFree_Vel_Second_Order(Sing_, idt, Vel, Mu, dx);
                amrex::PrintToFile("log") << " Inside first ";
            }
            if (Sing_)
            {
                computeWeightedAvg(idt, Vel);
            }
        }
        else if (PORDER == 3)
        {
            shearFree_Vel_Third_Order(Sing_, idt, Vel, Mu, dx);
            if (Sing_)
            {
                shearFree_Vel_Second_Order(Sing_, idt, Vel, Mu, dx);
                amrex::PrintToFile("log") << " Inside first ";
            }
            if (Sing_)
            {
                computeWeightedAvg(idt, Vel);
            }
        }
        else if (PORDER == 2)
        {
            shearFree_Vel_Second_Order(Sing_, idt, Vel, Mu, dx);
            if (Sing_)
            {
                computeWeightedAvg(idt, Vel);
            }
        }
    }
}

void ghostVelocity::fillGhostVelocityChecked
(
    InterceptData &idt,
    amrex::Array4<amrex::Real> const& Vel,
    const amrex::Real &Mu,
    const amrex::Real* dx
)
{
    const int nfluid = nTotal_ - nConstraints_;
    const bool constrained = nfluid >= 10;   //! enough cells to impose zero shear at the crossings exactly

    const int order = fitladder::lowerUntilSolvable(idt.vel_choice, nfluid, PORDER, [&](int ord, double &pivot)
    {
        bool sing = false;
        fit_pivot_ = -1.0;
        if (constrained)
        {
            if (ord == 4) shearFree_Vel_Fourth_Order(sing, idt, Vel, Mu, dx);
            else if (ord == 3) shearFree_Vel_Third_Order(sing, idt, Vel, Mu, dx);
            else shearFree_Vel_Second_Order(sing, idt, Vel, Mu, dx);
        }
        else
        {
            if (ord == 3) LS_Third_Order(sing, idt.cellid_, Vel, nullptr, false, true);
            else LS_Second_Order(sing, idt.cellid_, Vel, true);
        }
        pivot = fit_pivot_;
        return !sing;
    });
    if (order == 1) computeWeightedAvg(idt, Vel);

    if (order == 1 || !constrained)
    {
        //! no condition was imposed at the crossings, so there is no viscous normal stress to add to the interface
        //! pressure: zero (decided 2026-12-29), not what an earlier fit or the memory left there
        for (int i = 0; i < nConstraints_; i++)
            idt.norm_shear_[i] = idt.U_comp[i] = idt.V_comp[i] = idt.W_comp[i] = 0.0;
    }
}

void ghostVelocity::fillOuterLayerVelocity
(
    int layer,
    amrex::IntVect& cell,
    amrex::Array4<amrex::Real> const& Vel
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::fillOuterLayerVelocity()");
    bool Sing_ = false;   //! (uninitialised in the original) nothing sets it here, with or without ghost.singular_check
    if (layer > LAYERS / 2)
    {
        if (PORDER >= 3)
        {
            LS_Third_Order(Sing_, cell, Vel);

            if (Sing_)
            {
                LS_Second_Order(Sing_, cell, Vel);
            }
        }
        else
        {
            LS_Second_Order(Sing_, cell, Vel);
        }
    }
    else
    {
        if (PORDER == 4)
        {
            LS_Fourth_Order(Sing_, cell, Vel);
            if (Sing_)
            {
                LS_Third_Order(Sing_, cell, Vel);
                if (Sing_)
                {
                    LS_Second_Order(Sing_, cell, Vel);
                }
            }
        }
        else if (PORDER == 3)
        {
            LS_Third_Order(Sing_, cell, Vel);

            if (Sing_)
            {
                LS_Second_Order(Sing_, cell, Vel);
            }
        }
        else
        {
            LS_Second_Order(Sing_, cell, Vel);
        }
    }
}


/********************************* private member functions ************************/

void ghostVelocity::computeLSQWeights(double& weights, double dist)
{
    weights = 1.0 / pow((dist * dist + 1.0), exp_);
}

void ghostVelocity::LSQParameters
(
    int ni,
    const amrex::IntVect &cell1,
    const amrex::IntVect &cell,
    amrex::Array4<amrex::Real const> const &U, /// cc vel with 2 comp
    const amrex::Real *prob_lo,
    const amrex::Real *dx
)
{
    LSQGeometry(ni, cell1, cell, prob_lo, dx);
    U_[ni] = U(cell1[0], cell1[1], cell1[2], 0);
    V_[ni] = U(cell1[0], cell1[1], cell1[2], 1);
    W_[ni] = U(cell1[0], cell1[1], cell1[2], 2);
}

void ghostVelocity::LSQGeometry
(
    int ni,
    const amrex::IntVect &cell1,
    const amrex::IntVect &cell,
    const amrex::Real *prob_lo,
    const amrex::Real *dx
)
{
    int i = cell[0], j = cell[1], k = cell[2];
    int i1 = cell1[0], j1 = cell1[1], k1 = cell1[2];

    amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
    amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
    amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);

    amrex::Real x1 = prob_lo[0] + dx[0] * (i1 + 0.5);
    amrex::Real y1 = prob_lo[1] + dx[1] * (j1 + 0.5);
    amrex::Real z1 = prob_lo[2] + dx[2] * (k1 + 0.5);

    x_[ni] = (x1 - x) / dx[0];
    y_[ni] = (y1 - y) / dx[1];
    z_[ni] = (z1 - z) / dx[2];

    //! R1-3: exp_ is the constant 0, and pow(x, 0) = 1 for every x, so the row weight 1 / pow(d^2 + 1, exp_) is
    //! exactly 1: skip the distance and the pow call (the same value, bit for bit)
    if (exp_ == 0.0)
        wi_[ni] = 1.0;
    else
        computeLSQWeights(wi_[ni], std::sqrt(x_[ni] * x_[ni] + y_[ni] * y_[ni] + z_[ni] * z_[ni]));
}

void ghostVelocity::computeWeightedAvg
(
    InterceptData &idt,
    amrex::Array4<amrex::Real> const &U
)
{
    fallback_avg_++;
    double sum_w, sum_sol_u, sum_sol_v, sum_sol_w;
    if (!fallback_avg_fix_)
    {
        //! the original: over the whole scratch vectors (see fallback_avg_ in ghostVelocity.H)
        sum_w = wi_.sum();
        sum_sol_u = wi_.dot(U_);
        sum_sol_v = wi_.dot(V_);
        sum_sol_w = wi_.dot(W_);
    }
    else
    {
        //! ghost.fallback_avg_fix = 1: over this fit's own entries (interface rows have weight 0)
        sum_w = wi_.head(nTotal_).sum();
        sum_sol_u = wi_.head(nTotal_).dot(U_.head(nTotal_));
        sum_sol_v = wi_.head(nTotal_).dot(V_.head(nTotal_));
        sum_sol_w = wi_.head(nTotal_).dot(W_.head(nTotal_));
    }

    U(idt.cellid_, 0) = sum_sol_u / sum_w;
    U(idt.cellid_, 1) = sum_sol_v / sum_w;
    U(idt.cellid_, 2) = sum_sol_w / sum_w;
}

void ghostVelocity::shearFree_Vel_Fourth_Order
(
    bool &sing,
    InterceptData &idata,
    amrex::Array4<amrex::Real> const &U,
    const amrex::Real &MU_0,
    const amrex::Real *deltax
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::shearFree_Vel_Fourth_Order()");
    resetSystem();

    int Size_Loc = 50;
    double dx, dy, dz, du, dv, dw, nx, ny, nz;
    double t1x, t1y, t1z, t2x, t2y, t2z;

    int Num_ = nTotal_;
    int Num_i_ = nConstraints_;

    int N_ = Num_ - Num_i_;

    auto Mat = getAC_block(3 * Num_ - Num_i_, Size_Loc);
    auto Vec_ = getb_block(3 * N_);
    auto Constr_ = getd_block(2 * Num_i_);

    double wix, wiy, wiz, wixsq, wixy, wiysq, wixz, wiyz, wizsq;
    double wixcu, wixsqy, wixysq, wiycu, wizcu, wixsqz, wixzsq, wiysqz, wiyzsq, wixyz;

    for (int i = Num_i_; i < Num_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        du = U_[i];
        dv = V_[i];
        dw = W_[i];

        wix = wi_[i] * dx;
        wiy = wi_[i] * dy;
        wiz = wi_[i] * dz;
        wixsq = wix * dx;
        wixy = wix * dy;
        wiysq = wiy * dy;
        wixz = wix * dz;
        wiyz = wiy * dz;
        wizsq = wiz * dz;
        wixcu = wixsq * dx;
        wixsqy = wixsq * dy;
        wixysq = wiysq * dx;
        wiycu = wiysq * dy;
        wizcu = wizsq * dz;
        wixsqz = wixsq * dz;
        wixzsq = wizsq * dx;
        wiysqz = wiysq * dz;
        wiyzsq = wizsq * dy;
        wixyz = wix * dy * dz;

        int j = i - Num_i_;

        Mat(j, 0) = wi_[i]; // w
        Mat(j, 1) = wix;     // x
        Mat(j, 2) = wiy;     // y
        Mat(j, 3) = wiz;     // z
        Mat(j, 4) = wixsq;   // x^2
        Mat(j, 5) = wixy;    // xy
        Mat(j, 6) = wiysq;   // y^2
        Mat(j, 7) = wixz;    // xz
        Mat(j, 8) = wiyz;    // yz
        Mat(j, 9) = wizsq;   // z^2

        Mat(j, 10) = wixcu;  // x^3
        Mat(j, 11) = wixsqy; // x^2y
        Mat(j, 12) = wixysq; // xy^2
        Mat(j, 13) = wiycu;  // y^3
        Mat(j, 14) = wizcu;  // z^3
        Mat(j, 15) = wixsqz; // x^2z
        Mat(j, 16) = wixzsq; // xz^2
        Mat(j, 17) = wiysqz; // y^2z
        Mat(j, 18) = wiyzsq; // yz^2
        Mat(j, 19) = wixyz;  // xyz

        Mat(j + N_, 20) = wi_[i];
        Mat(j + N_, 21) = wix;
        Mat(j + N_, 22) = wiy;
        Mat(j + N_, 23) = wiz;
        Mat(j + N_, 24) = wixsq;  // x^2
        Mat(j + N_, 25) = wixy;   // xy
        Mat(j + N_, 26) = wiysq;  // y^2
        Mat(j + N_, 27) = wixz;   // xz
        Mat(j + N_, 28) = wiyz;   // yz
        Mat(j + N_, 29) = wizsq;  // z^2
        Mat(j + N_, 30) = wixcu;  // x^3
        Mat(j + N_, 31) = wixsqy; // x^2y
        Mat(j + N_, 32) = wixysq; // xy^2
        Mat(j + N_, 33) = wiycu;  // y^3
        Mat(j + N_, 34) = wizcu;  // z^3
        Mat(j + N_, 35) = wixsqz; // x^2z
        Mat(j + N_, 36) = wixzsq; // xz^2
        Mat(j + N_, 37) = wiysqz; // y^2z
        Mat(j + N_, 38) = wiyzsq; // yz^2
        Mat(j + N_, 39) = wixyz;  // xyz

        Mat(j + 2 * N_, 40) = wi_[i];
        Mat(j + 2 * N_, 41) = wix;
        Mat(j + 2 * N_, 42) = wiy;
        Mat(j + 2 * N_, 1) = -wiz;
        Mat(j + 2 * N_, 22) = -wiz; // forty third entry
        Mat(j + 2 * N_, 43) = wixsq;
        Mat(j + 2 * N_, 44) = wixy;
        Mat(j + 2 * N_, 45) = wiysq;
        Mat(j + 2 * N_, 4) = -2.0 * wixz;
        Mat(j + 2 * N_, 25) = -wixz; // forty seventh entry
        Mat(j + 2 * N_, 5) = -wiyz;
        Mat(j + 2 * N_, 26) = -2.0 * wiyz; // forty eighth entry
        Mat(j + 2 * N_, 7) = -0.5 * wizsq;
        Mat(j + 2 * N_, 28) = Mat(j + 2 * N_, 7); // forty ninth entry
        Mat(j + 2 * N_, 46) = wixcu;               // x^3
        Mat(j + 2 * N_, 47) = wixsqy;              // x^2y
        Mat(j + 2 * N_, 48) = wixysq;              // xy^2
        Mat(j + 2 * N_, 49) = wiycu;               // y^3
        Mat(j + 2 * N_, 16) = -wizcu / 3.0;
        Mat(j + 2 * N_, 38) = -wizcu / 3.0; // z^3, fifty fourth entry
        Mat(j + 2 * N_, 10) = -3.0 * wixsqz;
        Mat(j + 2 * N_, 31) = -wixsqz; // x^2z, fifty fifth entry
        Mat(j + 2 * N_, 15) = -wixzsq;
        Mat(j + 2 * N_, 39) = -0.5 * wixzsq; // xz^2, fifty sixth entry
        Mat(j + 2 * N_, 12) = -wiysqz;
        Mat(j + 2 * N_, 33) = -3.0 * wiysqz; // y^2z, fifty seventh entry
        Mat(j + 2 * N_, 19) = -0.5 * wiyzsq;
        Mat(j + 2 * N_, 37) = -wiyzsq; // yz^2, fifty eighth entry
        Mat(j + 2 * N_, 11) = -2.0 * wixyz;
        Mat(j + 2 * N_, 32) = -2.0 * wixyz; // xyz, fifty ninth entry

        Vec_[j] = wi_[i] * du;          // u
        Vec_[j + N_] = wi_[i] * dv;     // v
        Vec_[j + 2 * N_] = wi_[i] * dw; // w
    }

    for (int i = 0; i < Num_i_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];

        wix = dx;
        wiy = dy;
        wiz = dz;
        wixsq = wix * dx;
        wixy = wix * dy;
        wiysq = wiy * dy;
        wixz = wix * dz;
        wiyz = wiy * dz;
        wizsq = wiz * dz;

        // Note not doing normalization.
        nx = idata.psix_[i];
        ny = idata.psiy_[i];
        nz = idata.psiz_[i];

        if (fabs(ny + nz) > fabs(ny - nz))
        {
            t1x = (idata.psiy_[i] + idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiz_[i] - idata.psiy_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) + idata.psix_[i] * idata.psix_[i] + idata.psiz_[i] * idata.psiz_[i];
            t1z = -(idata.psix_[i] + idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] - idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }
        else
        {
            t1x = (idata.psiy_[i] - idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiy_[i] + idata.psiz_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1z = (idata.psix_[i] - idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] + idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }

        int j = 3 * N_ + i;

        Mat(j, 0) = 0.0;                   // 1
        Mat(j, 1) = 2.0 * nx * t1x;        // x
        Mat(j, 2) = (nx * t1y + ny * t1x); // y
        Mat(j, 3) = (nx * t1z + nz * t1x); // z

        Mat(j, 4) = 2.0 * wix * Mat(j, 1);              // x^2
        Mat(j, 5) = wix * Mat(j, 2) + wiy * Mat(j, 1); // xy
        Mat(j, 6) = 2.0 * wiy * Mat(j, 2);              // y^2
        Mat(j, 7) = wix * Mat(j, 3) + wiz * Mat(j, 1); // xz
        Mat(j, 8) = wiy * Mat(j, 3) + wiz * Mat(j, 2); // yz
        Mat(j, 9) = 2.0 * wiz * Mat(j, 3);              // z^2

        Mat(j, 10) = 3.0 * wixsq * Mat(j, 1);                                  // x^3
        Mat(j, 11) = 2.0 * wixy * Mat(j, 1) + wixsq * Mat(j, 2);              // x^2y
        Mat(j, 12) = 2.0 * wixy * Mat(j, 2) + wiysq * Mat(j, 1);              // xy^2
        Mat(j, 13) = 3.0 * wiysq * Mat(j, 2);                                  // y^3
        Mat(j, 14) = 3.0 * wizsq * Mat(j, 3);                                  // z^2
        Mat(j, 15) = 2.0 * wixz * Mat(j, 1) + wixsq * Mat(j, 3);              // x^2z
        Mat(j, 16) = 2.0 * wixz * Mat(j, 3) + wizsq * Mat(j, 1);              // xz^2
        Mat(j, 17) = 2.0 * wiyz * Mat(j, 2) + wiysq * Mat(j, 3);              // y^2z
        Mat(j, 18) = 2.0 * wiyz * Mat(j, 3) + wizsq * Mat(j, 2);              // yz^2
        Mat(j, 19) = wixy * Mat(j, 3) + wixz * Mat(j, 2) + wiyz * Mat(j, 1); // xyz

        Mat(j, 20) = 0.0;                   // 1
        Mat(j, 21) = (nx * t1y + ny * t1x); // x
        Mat(j, 22) = 2.0 * ny * t1y;        // y
        Mat(j, 23) = (ny * t1z + nz * t1y); // z

        Mat(j, 24) = 2.0 * wix * Mat(j, 21);                                      // x^2
        Mat(j, 25) = wix * Mat(j, 22) + wiy * Mat(j, 21);                        // xy
        Mat(j, 26) = 2.0 * wiy * Mat(j, 22);                                      // y^2
        Mat(j, 27) = wix * Mat(j, 23) + wiz * Mat(j, 21);                        // xz
        Mat(j, 28) = wiy * Mat(j, 23) + wiz * Mat(j, 22);                        // yz
        Mat(j, 29) = 2.0 * wiz * Mat(j, 23);                                      // z^2
        Mat(j, 30) = 3.0 * wixsq * Mat(j, 21);                                    // x^3
        Mat(j, 31) = 2.0 * wixy * Mat(j, 21) + wixsq * Mat(j, 22);               // x^2y
        Mat(j, 32) = 2.0 * wixy * Mat(j, 22) + wiysq * Mat(j, 21);               // xy^2
        Mat(j, 33) = 3.0 * wiysq * Mat(j, 22);                                    // y^3
        Mat(j, 34) = 3.0 * wizsq * Mat(j, 23);                                    // z^3
        Mat(j, 35) = 2.0 * wixz * Mat(j, 21) + wixsq * Mat(j, 23);               // x^2z
        Mat(j, 36) = 2.0 * wixz * Mat(j, 23) + wizsq * Mat(j, 21);               // xz^2
        Mat(j, 37) = 2.0 * wiyz * Mat(j, 22) + wiysq * Mat(j, 23);               // y^2z
        Mat(j, 38) = 2.0 * wiyz * Mat(j, 23) + wizsq * Mat(j, 22);               // yz^2
        Mat(j, 39) = wixy * Mat(j, 23) + wixz * Mat(j, 22) + wiyz * Mat(j, 21); // xyz

        Mat(j, 40) = 0.0;                   // 1
        Mat(j, 41) = (nx * t1z + nz * t1x); // x
        Mat(j, 42) = (ny * t1z + nz * t1y); // y
        Mat(j, 1) -= 2.0 * nz * t1z;        // z
        Mat(j, 22) -= 2.0 * nz * t1z;       // z

        Mat(j, 43) = 2.0 * wix * Mat(j, 41);               // x^2
        Mat(j, 44) = wix * Mat(j, 42) + wiy * Mat(j, 41); // xy
        Mat(j, 45) = 2.0 * wiy * Mat(j, 42);               // y^2
        Mat(j, 4) -= 2.0 * (wix * (2.0 * nz * t1z) + wiz * Mat(j, 41));
        Mat(j, 25) -= (wix * (2.0 * nz * t1z) + wiz * Mat(j, 41)); // forty seventh entry, xz
        Mat(j, 5) -= (wiy * (2.0 * nz * t1z) + wiz * Mat(j, 42));
        Mat(j, 26) -= 2.0 * (wiy * (2.0 * nz * t1z) + wiz * Mat(j, 42)); // forty eighth entry, yz
        Mat(j, 7) -= wiz * (2.0 * nz * t1z);
        Mat(j, 28) -= wiz * (2.0 * nz * t1z); // forty ninth entry, z^2

        Mat(j, 46) = 3.0 * wixsq * Mat(j, 41);                      // x^3
        Mat(j, 47) = 2.0 * wixy * Mat(j, 41) + wixsq * Mat(j, 42); // x^2y
        Mat(j, 48) = 2.0 * wixy * Mat(j, 42) + wiysq * Mat(j, 41); // xy^2
        Mat(j, 49) = 3.0 * wiysq * Mat(j, 42);                      // y^3
        Mat(j, 16) -= wizsq * (2.0 * nz * t1z);
        Mat(j, 38) -= wizsq * (2.0 * nz * t1z); // z^3
        Mat(j, 10) -= 3.0 * (wixsq * (2.0 * nz * t1z) + 2.0 * wixz * Mat(j, 41));
        Mat(j, 31) -= wixsq * (2.0 * nz * t1z) + 2.0 * wixz * Mat(j, 41); // x^2z
        Mat(j, 15) -= wizsq * Mat(j, 41) + 2.0 * wixz * (2.0 * nz * t1z);
        Mat(j, 39) -= 0.5 * (wizsq * Mat(j, 41) + 2.0 * wixz * (2.0 * nz * t1z)); // xz^2
        Mat(j, 12) -= 2.0 * wiyz * Mat(j, 42) + wiysq * (2.0 * nz * t1z);
        Mat(j, 33) -= 3.0 * (2.0 * wiyz * Mat(j, 42) + wiysq * (2.0 * nz * t1z)); // y^2z
        Mat(j, 19) -= 0.5 * (2.0 * wiyz * (2.0 * nz * t1z) + wizsq * Mat(j, 42));
        Mat(j, 37) -= (2.0 * wiyz * (2.0 * nz * t1z) + wizsq * Mat(j, 42)); // yz^2
        Mat(j, 11) -= 2.0 * (wixy * (2.0 * nz * t1z) + wixz * Mat(j, 42) + wiyz * Mat(j, 41));
        Mat(j, 32) -= 2.0 * (wixy * (2.0 * nz * t1z) + wixz * Mat(j, 42) + wiyz * Mat(j, 41)); // xyz

        Mat(j + Num_i_, 0) = 0.0;                   // 1
        Mat(j + Num_i_, 1) = 2.0 * nx * t2x;        // x
        Mat(j + Num_i_, 2) = (nx * t2y + ny * t2x); // y
        Mat(j + Num_i_, 3) = (nx * t2z + nz * t2x); // z

        Mat(j + Num_i_, 4) = 2.0 * wix * Mat(j + Num_i_, 1);                       // x^2
        Mat(j + Num_i_, 5) = wix * Mat(j + Num_i_, 2) + wiy * Mat(j + Num_i_, 1); // xy
        Mat(j + Num_i_, 6) = 2.0 * wiy * Mat(j + Num_i_, 2);                       // y^2
        Mat(j + Num_i_, 7) = wix * Mat(j + Num_i_, 3) + wiz * Mat(j + Num_i_, 1); // xz
        Mat(j + Num_i_, 8) = wiy * Mat(j + Num_i_, 3) + wiz * Mat(j + Num_i_, 2); // yz
        Mat(j + Num_i_, 9) = 2.0 * wiz * Mat(j + Num_i_, 3);                       // z^2

        Mat(j + Num_i_, 10) = 3.0 * wixsq * Mat(j + Num_i_, 1);                                                    // x^3
        Mat(j + Num_i_, 11) = 2.0 * wixy * Mat(j + Num_i_, 1) + wixsq * Mat(j + Num_i_, 2);                       // x^2y
        Mat(j + Num_i_, 12) = 2.0 * wixy * Mat(j + Num_i_, 2) + wiysq * Mat(j + Num_i_, 1);                       // xy^2
        Mat(j + Num_i_, 13) = 3.0 * wiysq * Mat(j + Num_i_, 2);                                                    // y^3
        Mat(j + Num_i_, 14) = 3.0 * wizsq * Mat(j + Num_i_, 3);                                                    // z^2
        Mat(j + Num_i_, 15) = 2.0 * wixz * Mat(j + Num_i_, 1) + wixsq * Mat(j + Num_i_, 3);                       // x^2z
        Mat(j + Num_i_, 16) = 2.0 * wixz * Mat(j + Num_i_, 3) + wizsq * Mat(j + Num_i_, 1);                       // xz^2
        Mat(j + Num_i_, 17) = 2.0 * wiyz * Mat(j + Num_i_, 2) + wiysq * Mat(j + Num_i_, 3);                       // y^2z
        Mat(j + Num_i_, 18) = 2.0 * wiyz * Mat(j + Num_i_, 3) + wizsq * Mat(j + Num_i_, 2);                       // yz^2
        Mat(j + Num_i_, 19) = wixy * Mat(j + Num_i_, 3) + wixz * Mat(j + Num_i_, 2) + wiyz * Mat(j + Num_i_, 1); // xyz

        Mat(j + Num_i_, 20) = 0.0;                   // 1
        Mat(j + Num_i_, 21) = (nx * t2y + ny * t2x); // x
        Mat(j + Num_i_, 22) = 2.0 * ny * t2y;        // y
        Mat(j + Num_i_, 23) = (ny * t2z + nz * t2y); // z

        Mat(j + Num_i_, 24) = 2.0 * wix * Mat(j + Num_i_, 21);                                                        // x^2
        Mat(j + Num_i_, 25) = wix * Mat(j + Num_i_, 22) + wiy * Mat(j + Num_i_, 21);                                 // xy
        Mat(j + Num_i_, 26) = 2.0 * wiy * Mat(j + Num_i_, 22);                                                        // y^2
        Mat(j + Num_i_, 27) = wix * Mat(j + Num_i_, 23) + wiz * Mat(j + Num_i_, 21);                                 // xz
        Mat(j + Num_i_, 28) = wiy * Mat(j + Num_i_, 23) + wiz * Mat(j + Num_i_, 22);                                 // yz
        Mat(j + Num_i_, 29) = 2.0 * wiz * Mat(j + Num_i_, 23);                                                        // z^2
        Mat(j + Num_i_, 30) = 3.0 * wixsq * Mat(j + Num_i_, 21);                                                      // x^3
        Mat(j + Num_i_, 31) = 2.0 * wixy * Mat(j + Num_i_, 21) + wixsq * Mat(j + Num_i_, 22);                        // x^2y
        Mat(j + Num_i_, 32) = 2.0 * wixy * Mat(j + Num_i_, 22) + wiysq * Mat(j + Num_i_, 21);                        // xy^2
        Mat(j + Num_i_, 33) = 3.0 * wiysq * Mat(j + Num_i_, 22);                                                      // y^3
        Mat(j + Num_i_, 34) = 3.0 * wizsq * Mat(j + Num_i_, 23);                                                      // z^3
        Mat(j + Num_i_, 35) = 2.0 * wixz * Mat(j + Num_i_, 21) + wixsq * Mat(j + Num_i_, 23);                        // x^2z
        Mat(j + Num_i_, 36) = 2.0 * wixz * Mat(j + Num_i_, 23) + wizsq * Mat(j + Num_i_, 21);                        // xz^2
        Mat(j + Num_i_, 37) = 2.0 * wiyz * Mat(j + Num_i_, 22) + wiysq * Mat(j + Num_i_, 23);                        // y^2z
        Mat(j + Num_i_, 38) = 2.0 * wiyz * Mat(j + Num_i_, 23) + wizsq * Mat(j + Num_i_, 22);                        // yz^2
        Mat(j + Num_i_, 39) = wixy * Mat(j + Num_i_, 23) + wixz * Mat(j + Num_i_, 22) + wiyz * Mat(j + Num_i_, 21); // xyz

        Mat(j + Num_i_, 40) = 0.0;                   // 1
        Mat(j + Num_i_, 41) = (nx * t2z + nz * t2x); // x
        Mat(j + Num_i_, 42) = (ny * t2z + nz * t2y); // y
        Mat(j + Num_i_, 1) -= 2.0 * nz * t2z;        // z
        Mat(j + Num_i_, 22) -= 2.0 * nz * t2z;       // z

        Mat(j + Num_i_, 43) = 2.0 * wix * Mat(j + Num_i_, 41);                        // x^2
        Mat(j + Num_i_, 44) = wix * Mat(j + Num_i_, 42) + wiy * Mat(j + Num_i_, 41); // xy
        Mat(j + Num_i_, 45) = 2.0 * wiy * Mat(j + Num_i_, 42);                        // y^2
        Mat(j + Num_i_, 4) -= 2.0 * (wix * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 41));
        Mat(j + Num_i_, 25) -= (wix * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 41)); // forty seventh entry, xz
        Mat(j + Num_i_, 5) -= (wiy * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 42));
        Mat(j + Num_i_, 26) -= 2.0 * (wiy * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 42)); // forty eighth entry, yz
        Mat(j + Num_i_, 7) -= wiz * (2.0 * nz * t2z);
        Mat(j + Num_i_, 28) -= wiz * (2.0 * nz * t2z);                                          // forty ninth entry, z^2
        Mat(j + Num_i_, 46) = 3.0 * wixsq * Mat(j + Num_i_, 41);                               // x^3
        Mat(j + Num_i_, 47) = 2.0 * wixy * Mat(j + Num_i_, 41) + wixsq * Mat(j + Num_i_, 42); // x^2y
        Mat(j + Num_i_, 48) = 2.0 * wixy * Mat(j + Num_i_, 42) + wiysq * Mat(j + Num_i_, 41); // xy^2
        Mat(j + Num_i_, 49) = 3.0 * wiysq * Mat(j + Num_i_, 42);                               // y^3
        Mat(j + Num_i_, 16) -= wizsq * (2.0 * nz * t2z);
        Mat(j + Num_i_, 38) -= wizsq * (2.0 * nz * t2z); // z^3
        Mat(j + Num_i_, 10) -= 3.0 * (wixsq * (2.0 * nz * t2z) + 2.0 * wixz * Mat(j + Num_i_, 41));
        Mat(j + Num_i_, 31) -= wixsq * (2.0 * nz * t2z) + 2.0 * wixz * Mat(j + Num_i_, 41); // x^2z
        Mat(j + Num_i_, 15) -= wizsq * Mat(j + Num_i_, 41) + 2.0 * wixz * (2.0 * nz * t2z);
        Mat(j + Num_i_, 39) -= 0.5 * (wizsq * Mat(j + Num_i_, 41) + 2.0 * wixz * (2.0 * nz * t2z)); // xz^2
        Mat(j + Num_i_, 12) -= 2.0 * wiyz * Mat(j + Num_i_, 42) + wiysq * (2.0 * nz * t2z);
        Mat(j + Num_i_, 33) -= 3.0 * (2.0 * wiyz * Mat(j + Num_i_, 42) + wiysq * (2.0 * nz * t2z)); // y^2z
        Mat(j + Num_i_, 19) -= 0.5 * (2.0 * wiyz * (2.0 * nz * t2z) + wizsq * Mat(j + Num_i_, 42));
        Mat(j + Num_i_, 37) -= (2.0 * wiyz * (2.0 * nz * t2z) + wizsq * Mat(j + Num_i_, 42)); // yz^2
        Mat(j + Num_i_, 11) -= 2.0 * (wixy * (2.0 * nz * t2z) + wixz * Mat(j + Num_i_, 42) + wiyz * Mat(j + Num_i_, 41));
        Mat(j + Num_i_, 32) -= 2.0 * (wixy * (2.0 * nz * t2z) + wixz * Mat(j + Num_i_, 42) + wiyz * Mat(j + Num_i_, 41)); // xyz

        Constr_[i] = 0.0;
        Constr_[i + Num_i_] = 0.0;
    }

    if (singular_check_ && !constraintLeastSquares::sizesFit(Mat.rows(), Size_Loc, Constr_.rows()) && unsolvable(0.0, sing)) return;
    constraintLeastSquares cls(Mat, Constr_.rows());
    if (singular_check_ && unsolvable(cls.smallestPivot(), sing)) return;
    Eigen::VectorXd Sol = cls.getSolutionVec(Vec_, Constr_);

    U(idata.cellid_, 0) = Sol[0];
    U(idata.cellid_, 1) = Sol[20];
    U(idata.cellid_, 2) = Sol[40];
    double ux, uy, uz, vx, vy, vz, wx, wy, wz;

    for (int i = 0; i < Num_i_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        // Note not doing normalization.
        wix = dx;
        wiy = dy;
        wiz = dz;
        wixsq = wix * dx;
        wixy = wix * dy;
        wiysq = wiy * dy;
        wixz = wix * dz;
        wiyz = wiy * dz;
        wizsq = wiz * dz;
        nx = idata.psix_[i];
        ny = idata.psiy_[i];
        nz = idata.psiz_[i];

        if (fabs(ny + nz) > fabs(ny - nz))
        {
            t1x = (idata.psiy_[i] + idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiz_[i] - idata.psiy_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) + idata.psix_[i] * idata.psix_[i] + idata.psiz_[i] * idata.psiz_[i];
            t1z = -(idata.psix_[i] + idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] - idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }
        else
        {
            t1x = (idata.psiy_[i] - idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiy_[i] + idata.psiz_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1z = (idata.psix_[i] - idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] + idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }

        idata.U_comp[i] = Sol[0] + Sol[1] * dx + Sol[2] * dy + Sol[3] * dz + Sol[4] * dx * dx + Sol[5] * dx * dy + Sol[6] * dy * dy + Sol[7] * dx * dz + Sol[8] * dy * dz + Sol[9] * dz * dz;
        idata.V_comp[i] = Sol[10] + Sol[11] * dx + Sol[12] * dy + Sol[13] * dz + Sol[14] * dx * dx + Sol[15] * dx * dy + Sol[16] * dy * dy + Sol[17] * dx * dz + Sol[18] * dy * dz + Sol[19] * dz * dz;
        idata.W_comp[i] = Sol[20] + Sol[21] * dx + Sol[22] * dy - (Sol[1] + Sol[12]) * dz + Sol[23] * dx * dx + Sol[24] * dx * dy + Sol[25] * dy * dy - (2.0 * Sol[4] + Sol[15]) * dx * dz - (Sol[5] + 2.0 * Sol[16]) * dy * dz - (0.5 * Sol[7] + 0.5 * Sol[18]) * dz * dz;

        ux = Sol[1] + 2.0 * dx * Sol[4] + dy * Sol[5] + dz * Sol[7] + 3.0 * Sol[10] * wixsq + 2.0 * Sol[11] * wixy + Sol[12] * wiysq + 2.0 * Sol[15] * wixz + Sol[16] * wizsq + Sol[19] * wiyz;
        uy = Sol[2] + dx * Sol[5] + 2.0 * dy * Sol[6] + dz * Sol[8] + Sol[11] * wixsq + 2.0 * Sol[12] * wixy + 3.0 * Sol[13] * wiysq + 2.0 * Sol[17] * wiyz + Sol[18] * wizsq + Sol[19] * wixz;
        uz = Sol[3] + dx * Sol[7] + dy * Sol[8] + 2.0 * Sol[9] * dz + Sol[15] * wixsq + 3.0 * Sol[14] * wizsq + 2.0 * Sol[16] * wixz + Sol[17] * wiysq + 2.0 * Sol[18] * wiyz + Sol[19] * wixy;

        vx = Sol[21] + 2.0 * dx * Sol[24] + dy * Sol[25] + dz * Sol[27] + 3.0 * Sol[30] * wixsq + 2.0 * Sol[31] * wixy + Sol[32] * wiysq + 2.0 * Sol[35] * wixz + Sol[36] * wizsq + Sol[39] * wiyz;
        vy = Sol[22] + dx * Sol[25] + 2.0 * dy * Sol[26] + dz * Sol[28] + Sol[31] * wixsq + 2.0 * Sol[32] * wixy + 3.0 * Sol[33] * wiysq + 2.0 * Sol[37] * wiyz + Sol[38] * wizsq + Sol[39] * wixz;
        vz = Sol[23] + dx * Sol[27] + dy * Sol[28] + 2.0 * Sol[29] * dz + Sol[35] * wixsq + 3.0 * Sol[34] * wizsq + 2.0 * Sol[36] * wixz + Sol[37] * wiysq + 2.0 * Sol[38] * wiyz + Sol[39] * wixy;

        wx = Sol[41] + 2.0 * dx * Sol[43] + dy * Sol[44] - dz * (2.0 * Sol[4] + Sol[25]) + 3.0 * Sol[46] * wixsq + 2.0 * Sol[47] * wixy + Sol[48] * wiysq - 2.0 * (3.0 * Sol[10] + Sol[31]) * wixz - (Sol[15] + 0.5 * Sol[39]) * wizsq - (2.0 * Sol[11] + 2.0 * Sol[32]) * wiyz;
        wy = Sol[42] + dx * Sol[44] + 2.0 * dy * Sol[45] - dz * (Sol[5] + 2.0 * Sol[26]) + Sol[47] * wixsq + 2.0 * Sol[48] * wixy + 3.0 * Sol[49] * wiysq - 2.0 * (Sol[12] + 3.0 * Sol[33]) * wiyz - (0.5 * Sol[19] + Sol[37]) * wizsq - (2.0 * Sol[11] + 2.0 * Sol[32]) * wixz;
        wz = -(ux + vy);

        idata.U_comp[i] = ux * (2.0 * nx * t1x) + uy * (nx * t1y + ny * t1x) + uz * (nx * t1z + nz * t1x);
        idata.U_comp[i] += vx * (nx * t1y + ny * t1x) + vy * (2.0 * ny * t1y) + vz * (ny * t1z + nz * t1y);
        idata.U_comp[i] += wx * (nx * t1z + nz * t1x) + wy * (ny * t1z + nz * t1y) + wz * (2.0 * nz * t1z);

        idata.V_comp[i] = ux * (2.0 * nx * t2x) + uy * (nx * t2y + ny * t2x) + uz * (nx * t2z + nz * t2x);
        idata.V_comp[i] += vx * (nx * t2y + ny * t2x) + vy * (2.0 * ny * t2y) + vz * (ny * t2z + nz * t2y);
        idata.V_comp[i] += wx * (nx * t2z + nz * t2x) + wy * (ny * t2z + nz * t2y) + wz * (2.0 * nz * t2z);

        idata.norm_shear_[i] = 2.0 * (ux * nx * nx + vy * ny * ny + wz * nz * nz) + 2.0 * nx * ny * (uy + vx) + 2.0 * nx * nz * (uz + wx) + 2.0 * ny * nz * (vz + wy);
        idata.norm_shear_[i] /= deltax[0] * (nx * nx + ny * ny + nz * nz + 1.0E-12);
        idata.norm_shear_[i] *= MU_0;
    }
}

void ghostVelocity::shearFree_Vel_Third_Order
(
    bool &sing,
    InterceptData &idata,
    amrex::Array4<amrex::Real> const &U,
    const amrex::Real &MU_0,
    const amrex::Real *deltax
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::shearFree_Vel_Third_Order()");
    resetSystem();

    int Size_Loc = 26;
    double dx, dy, dz, du, dv, dw, nx, ny, nz;
    double t1x, t1y, t1z, t2x, t2y, t2z;

    int Num_ = nTotal_;
    int Num_i_ = nConstraints_;
    int N_ = Num_ - Num_i_;

    //! A6 (ghost.cut_fit_cache): the constraint right-hand side is zero, so Sol is a fixed linear map of the
    //! weighted stencil velocities; with the weights of this geometry stored in idata, skip assembly and QR
    const bool cached = cut_fit_cache_ && idata.vel_fit_rows == 3 * N_;
    Eigen::VectorXd Sol_cached;
    double cell_cached[3] = {0.0, 0.0, 0.0};
    std::array<amrex::Real, 2 * AMREX_SPACEDIM> uc{}, vc{}, wc{}, ns{};
    if (cached)
    {
        Eigen::VectorXd bw(3 * N_);
        for (int i = Num_i_; i < Num_; i++)
        {
            const int j = i - Num_i_;
            bw[j] = wi_[i] * U_[i];
            bw[j + N_] = wi_[i] * V_[i];
            bw[j + 2 * N_] = wi_[i] * W_[i];
        }
        if (idata.vel_remote)
        {
            //! ghost.cut_fit_remote: the same product (or, with factors, the same solve), evaluated by the helper rank
            //! that holds the weights or the factors
            Sol_cached = Eigen::Map<const Eigen::VectorXd>(idata.vel_sol.data(), 26);
        }
        else if (cut_fit_cache_ == 2)
        {
            //! R1-3b: the first pass's solve, repeated with its stored factors on this pass's right-hand side
            AMREX_ALWAYS_ASSERT(idata.vel_fac && idata.vel_fac->N == N_);
            Sol_cached = solveCutFitFactors(*idata.vel_fac, bw);
        }
        else
        {
            Eigen::Map<const Eigen::MatrixXd> Wm(idata.vel_fit_w.data(), 3 * N_, 26);
            Sol_cached = Wm.transpose() * bw;
        }
        shearFreeThirdOutputs(idata, U, Sol_cached, MU_0, deltax);
        cut_fit_cached_++;
        if (!cut_fit_verify_) return;
        //! verify: keep the cached outputs, recompute the direct fit below, compare, restore
        for (int c = 0; c < 3; c++) cell_cached[c] = U(idata.cellid_, c);
        for (int i = 0; i < Num_i_; i++) { uc[i] = idata.U_comp[i]; vc[i] = idata.V_comp[i]; wc[i] = idata.W_comp[i]; ns[i] = idata.norm_shear_[i]; }
    }

    auto Mat = getAC_block(3 * Num_ - Num_i_, Size_Loc);
    auto Vec_ = getb_block(3 * N_);
    auto Constr_ = getd_block(2 * Num_i_);

    double wix, wiy, wiz, wixsq, wixy, wiysq, wixz, wiyz, wizsq;

    for (int i = Num_i_; i < Num_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        du = U_[i];
        dv = V_[i];
        dw = W_[i];

        int j = i - Num_i_;

        wix = wi_[i] * dx;
        wiy = wi_[i] * dy;
        wiz = wi_[i] * dz;
        wixsq = wix * dx;
        wixy = wix * dy;
        wiysq = wiy * dy;
        wixz = wix * dz;
        wiyz = wiy * dz;
        wizsq = wiz * dz;

        Mat(j, 0) = wi_[i]; // w
        Mat(j, 1) = wix;     // x
        Mat(j, 2) = wiy;     // y
        Mat(j, 3) = wiz;     // z
        Mat(j, 4) = wixsq;   // x^2
        Mat(j, 5) = wixy;    // xy
        Mat(j, 6) = wiysq;   // y^2
        Mat(j, 7) = wixz;    // xz
        Mat(j, 8) = wiyz;    // yz
        Mat(j, 9) = wizsq;   // z^2

        Mat(j + N_, 10) = wi_[i];
        Mat(j + N_, 11) = wix;
        Mat(j + N_, 12) = wiy;
        Mat(j + N_, 13) = wiz;
        Mat(j + N_, 14) = wixsq; // x^2
        Mat(j + N_, 15) = wixy;  // xy
        Mat(j + N_, 16) = wiysq; // y^2
        Mat(j + N_, 17) = wixz;  // xz
        Mat(j + N_, 18) = wiyz;  // yz
        Mat(j + N_, 19) = wizsq; // z^2

        Mat(j + 2 * N_, 20) = wi_[i];
        Mat(j + 2 * N_, 21) = wix;
        Mat(j + 2 * N_, 22) = wiy;
        Mat(j + 2 * N_, 1) = -wiz;
        Mat(j + 2 * N_, 12) = -wiz; // twenty third entry
        Mat(j + 2 * N_, 23) = wixsq;
        Mat(j + 2 * N_, 24) = wixy;
        Mat(j + 2 * N_, 25) = wiysq;
        Mat(j + 2 * N_, 4) = -2.0 * wixz;
        Mat(j + 2 * N_, 15) = -wixz; // twenty seventh entry
        Mat(j + 2 * N_, 5) = -wiyz;
        Mat(j + 2 * N_, 16) = -2.0 * wiyz; // twenty eighth entry
        Mat(j + 2 * N_, 7) = -0.5 * wizsq;
        Mat(j + 2 * N_, 18) = Mat(j + 2 * N_, 7); // twenty ninth entry

        Vec_[j] = wi_[i] * du;          // u
        Vec_[j + N_] = wi_[i] * dv;     // v
        Vec_[j + 2 * N_] = wi_[i] * dw; // w
    }

    for (int i = 0; i < Num_i_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];

        wix = dx;
        wiy = dy;
        wiz = dz;
        wixsq = wix * dx;
        wixy = wix * dy;
        wiysq = wiy * dy;
        wixz = wix * dz;
        wiyz = wiy * dz;
        wizsq = wiz * dz;

        // Note not doing normalization.
        nx = idata.psix_[i];
        ny = idata.psiy_[i];
        nz = idata.psiz_[i];

        if (fabs(ny + nz) > fabs(ny - nz))
        {
            t1x = (idata.psiy_[i] + idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiz_[i] - idata.psiy_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) + idata.psix_[i] * idata.psix_[i] + idata.psiz_[i] * idata.psiz_[i];
            t1z = -(idata.psix_[i] + idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] - idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }
        else
        {
            t1x = (idata.psiy_[i] - idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiy_[i] + idata.psiz_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1z = (idata.psix_[i] - idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] + idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }

        int j = 3 * N_ + i;

        Mat(j, 0) = 0.0;                   // 1
        Mat(j, 1) = 2.0 * nx * t1x;        // x
        Mat(j, 2) = (nx * t1y + ny * t1x); // y
        Mat(j, 3) = (nx * t1z + nz * t1x); // z

        Mat(j, 4) = 2.0 * wix * Mat(j, 1);              // x^2
        Mat(j, 5) = wix * Mat(j, 2) + wiy * Mat(j, 1); // xy
        Mat(j, 6) = 2.0 * wiy * Mat(j, 2);              // y^2
        Mat(j, 7) = wix * Mat(j, 3) + wiz * Mat(j, 1); // xz
        Mat(j, 8) = wiy * Mat(j, 3) + wiz * Mat(j, 2); // yz
        Mat(j, 9) = 2.0 * wiz * Mat(j, 3);              // z^2

        Mat(j, 10) = 0.0;                   // 1
        Mat(j, 11) = (nx * t1y + ny * t1x); // x
        Mat(j, 12) = 2.0 * ny * t1y;        // y
        Mat(j, 13) = (ny * t1z + nz * t1y); // z

        Mat(j, 14) = 2.0 * wix * Mat(j, 11);               // x^2
        Mat(j, 15) = wix * Mat(j, 12) + wiy * Mat(j, 11); // xy
        Mat(j, 16) = 2.0 * wiy * Mat(j, 12);               // y^2
        Mat(j, 17) = wix * Mat(j, 13) + wiz * Mat(j, 11); // xz
        Mat(j, 18) = wiy * Mat(j, 13) + wiz * Mat(j, 12); // yz
        Mat(j, 19) = 2.0 * wiz * Mat(j, 13);               // z^2

        Mat(j, 20) = 0.0;                   // 1
        Mat(j, 21) = (nx * t1z + nz * t1x); // x
        Mat(j, 22) = (ny * t1z + nz * t1y); // y
        Mat(j, 1) -= 2.0 * nz * t1z;        // z
        Mat(j, 12) -= 2.0 * nz * t1z;       // z

        Mat(j, 23) = 2.0 * wix * Mat(j, 21);               // x^2
        Mat(j, 24) = wix * Mat(j, 22) + wiy * Mat(j, 21); // xy
        Mat(j, 25) = 2.0 * wiy * Mat(j, 22);               // y^2
        Mat(j, 4) -= 2.0 * (wix * (2.0 * nz * t1z) + wiz * Mat(j, 21));
        Mat(j, 15) -= (wix * (2.0 * nz * t1z) + wiz * Mat(j, 21)); // twenty seventh entry
        Mat(j, 5) -= (wiy * (2.0 * nz * t1z) + wiz * Mat(j, 22));
        Mat(j, 16) -= 2.0 * (wiy * (2.0 * nz * t1z) + wiz * Mat(j, 22)); // twenty eighth entry
        Mat(j, 7) -= wiz * (2.0 * nz * t1z);
        Mat(j, 18) -= wiz * (2.0 * nz * t1z); // twenty ninth entry

        Mat(j + Num_i_, 0) = 0.0;                   // 1
        Mat(j + Num_i_, 1) = 2.0 * nx * t2x;        // x
        Mat(j + Num_i_, 2) = (nx * t2y + ny * t2x); // y
        Mat(j + Num_i_, 3) = (nx * t2z + nz * t2x); // z

        Mat(j + Num_i_, 4) = 2.0 * wix * Mat(j + Num_i_, 1);                       // x^2
        Mat(j + Num_i_, 5) = wix * Mat(j + Num_i_, 2) + wiy * Mat(j + Num_i_, 1); // xy
        Mat(j + Num_i_, 6) = 2.0 * wiy * Mat(j + Num_i_, 2);                       // y^2
        Mat(j + Num_i_, 7) = wix * Mat(j + Num_i_, 3) + wiz * Mat(j + Num_i_, 1); // xz
        Mat(j + Num_i_, 8) = wiy * Mat(j + Num_i_, 3) + wiz * Mat(j + Num_i_, 2); // yz
        Mat(j + Num_i_, 9) = 2.0 * wiz * Mat(j + Num_i_, 3);                       // z^2

        Mat(j + Num_i_, 10) = 0.0;                   // 1
        Mat(j + Num_i_, 11) = (nx * t2y + ny * t2x); // x
        Mat(j + Num_i_, 12) = 2.0 * ny * t2y;        // y
        Mat(j + Num_i_, 13) = (ny * t2z + nz * t2y); // z

        Mat(j + Num_i_, 14) = 2.0 * wix * Mat(j + Num_i_, 11);                        // x^2
        Mat(j + Num_i_, 15) = wix * Mat(j + Num_i_, 12) + wiy * Mat(j + Num_i_, 11); // xy
        Mat(j + Num_i_, 16) = 2.0 * wiy * Mat(j + Num_i_, 12);                        // y^2
        Mat(j + Num_i_, 17) = wix * Mat(j + Num_i_, 13) + wiz * Mat(j + Num_i_, 11); // xz
        Mat(j + Num_i_, 18) = wiy * Mat(j + Num_i_, 13) + wiz * Mat(j + Num_i_, 12); // yz
        Mat(j + Num_i_, 19) = 2.0 * wiz * Mat(j + Num_i_, 13);                        // z^2

        Mat(j + Num_i_, 20) = 0.0;                   // 1
        Mat(j + Num_i_, 21) = (nx * t2z + nz * t2x); // x
        Mat(j + Num_i_, 22) = (ny * t2z + nz * t2y); // y
        Mat(j + Num_i_, 1) -= 2.0 * nz * t2z;        // z
        Mat(j + Num_i_, 12) -= 2.0 * nz * t2z;       // z

        Mat(j + Num_i_, 23) = 2.0 * wix * Mat(j + Num_i_, 21);
        Mat(j + Num_i_, 24) = wix * Mat(j + Num_i_, 22) + wiy * Mat(j + Num_i_, 21);
        Mat(j + Num_i_, 25) = 2.0 * wiy * Mat(j + Num_i_, 22);
        Mat(j + Num_i_, 4) -= 2.0 * (wix * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 21));
        Mat(j + Num_i_, 15) -= (wix * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 21)); // twenty seventh entry
        Mat(j + Num_i_, 5) -= (wiy * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 22));
        Mat(j + Num_i_, 16) -= 2.0 * (wiy * (2.0 * nz * t2z) + wiz * Mat(j + Num_i_, 22)); // twenty eighth entry
        Mat(j + Num_i_, 7) -= wiz * (2.0 * nz * t2z);
        Mat(j + Num_i_, 18) -= wiz * (2.0 * nz * t2z); // twenty ninth entry

        Constr_[i] = 0.0;
        Constr_[i + Num_i_] = 0.0;
    }

    //! reduce the shared-V u/v blocks (2N rows -> 2*min(N,10)); same minimiser (lsqReduce.H)
    Eigen::VectorXd Sol;
    const bool store = cut_fit_cache_ == 1 && !cached;       //! A6: compute and store the weights
    const bool storeFac = cut_fit_cache_ == 2 && !cached;    //! R1-3b: keep the factors
    std::shared_ptr<CutFitFactors> fac;
    if (storeFac) fac = std::make_shared<CutFitFactors>();
    //! the assembly above writes exactly the u/v block structure on the zeroed AC_, so the reduction need not check it.
    //! With factors, V is factored straight into the stored object: the same algorithm on the same contiguous copy of V
    Eigen::HouseholderQR<Eigen::MatrixXd> *qrOut = store ? &qrV_ : (storeFac ? &fac->qrV : nullptr);
    int nr = reduce_uv_ ? reduceSharedVandermondeUV(Mat, Vec_, N_, AR_, bR_, qrOut, false) : -1;
    Eigen::MatrixXd Wd, Wb;
    if (storeFac)
    {
        //! R1-3b: the solve of cut_fit_cache = 0 (the constrained QR is computed in the stored object instead of a local
        //! one; the same operations), and the factors kept for the later passes of this geometry
        fac->N = N_;
        fac->p = static_cast<int>(Constr_.rows());
        if (nr > 0)
        {
            fac->reduced = true;
            fac->cls.compute(AR_.topLeftCorner(nr, Size_Loc), Constr_.rows());
            if (singular_check_ && unsolvable(fac->cls.smallestPivot(), sing)) return;
            Sol = fac->cls.getSolutionVec(bR_.head(nr - Constr_.rows()), Constr_);
        }
        else
        {
            fac->reduced = false;
            fac->cls.compute(Mat, Constr_.rows());
            if (singular_check_ && unsolvable(fac->cls.smallestPivot(), sing)) return;
            Sol = fac->cls.getSolutionVec(Vec_, Constr_);
        }
        idata.vel_fac = std::move(fac);
        idata.vel_fit_rows = 3 * N_;
        cut_fit_computed_++;
    }
    else if (nr > 0)
    {
        constraintLeastSquares cls(AR_.topLeftCorner(nr, Size_Loc), Constr_.rows());
        if (singular_check_ && unsolvable(cls.smallestPivot(), sing)) return;
        Sol = cls.getSolutionVec(bR_.head(nr - Constr_.rows()), Constr_);
        if (store)
        {
            //! weights on the reduced rhs [(Q_V^T bu)_{0:k}; (Q_V^T bv)_{0:k}; bw] -> on [bu; bv; bw].
            //! R1-3: the reduced weights Wb are the first rows of Vw_ (no copy; Wd is not needed here), and Q_V is
            //! applied to the u and v blocks in place in vel_fit_w instead of in separate N x 26 matrices. The
            //! Householder steps (a matrix-vector product and a rank-1 update per reflector) give the same numbers
            //! for a block inside vel_fit_w as for a separate matrix, so the weights are the same bit for bit.
            cls.coeffWeights(Size_Loc, nullptr, Vw_);
            const int k = std::min(N_, 10);
            idata.vel_fit_w.assign(static_cast<size_t>(3 * N_) * Size_Loc, 0.0);
            Eigen::Map<Eigen::MatrixXd> Wm(idata.vel_fit_w.data(), 3 * N_, Size_Loc);
            for (int comp = 0; comp < 2; comp++)
            {
                auto B = Wm.middleRows(comp * N_, N_);   //! rows k..N-1 are still zero
                B.topRows(k) = Vw_.middleRows(comp * k, k);
                B.applyOnTheLeft(qrV_.householderQ());
            }
            Wm.middleRows(2 * N_, N_) = Vw_.middleRows(2 * k, N_);
            idata.vel_fit_rows = 3 * N_;
        }
    }
    else
    {
        constraintLeastSquares cls(Mat, Constr_.rows());
        if (singular_check_ && unsolvable(cls.smallestPivot(), sing)) return;
        Sol = cls.getSolutionVec(Vec_, Constr_);
        if (store)
        {
            cls.coeffWeightsAll(Size_Loc, Wd, Wb);
            idata.vel_fit_w.assign(Wb.data(), Wb.data() + Wb.size());
            idata.vel_fit_rows = 3 * N_;
        }
    }
    if (store) cut_fit_computed_++;

    if (cached)
    {
        //! verify mode: direct solution in Sol, cached outputs saved above
        shearFreeThirdOutputs(idata, U, Sol, MU_0, deltax);
        for (int c = 0; c < 3; c++) cut_fit_verify_max_ = std::max(cut_fit_verify_max_, std::abs(U(idata.cellid_, c) - cell_cached[c]));
        for (int i = 0; i < Num_i_; i++)
        {
            cut_fit_verify_max_ = std::max({cut_fit_verify_max_, std::abs(idata.U_comp[i] - uc[i]), std::abs(idata.V_comp[i] - vc[i]),
                                            std::abs(idata.W_comp[i] - wc[i]), std::abs(idata.norm_shear_[i] - ns[i]) / (std::abs(ns[i]) + 1.0)});
            idata.U_comp[i] = uc[i]; idata.V_comp[i] = vc[i]; idata.W_comp[i] = wc[i]; idata.norm_shear_[i] = ns[i];
        }
        for (int c = 0; c < 3; c++) U(idata.cellid_, c) = cell_cached[c];
        return;
    }
    shearFreeThirdOutputs(idata, U, Sol, MU_0, deltax);
}

//! R1-3b: the solve of the first pass on a new right-hand side. bw = [w u; w v; w w] over the stencil, as the assembly in
//! shearFree_Vel_Third_Order builds Vec_ (and cachedFitRhs builds bw). The steps are those of the first pass: the u and
//! v parts copied into fresh vectors and multiplied by Q_V^T (reduceSharedVandermondeUV), the reduced right-hand side
//! [(Q_V^T bu)_{0:k}; (Q_V^T bv)_{0:k}; bw], and constraintLeastSquares::getSolutionVec with the (zero) constraint
//! right-hand side. getSolutionVec copies b and d into fresh vectors before any arithmetic, and the stored QR objects
//! are those of the first pass, so every operation sees the same numbers in the same memory layout: the same result.
Eigen::VectorXd ghostVelocity::solveCutFitFactors(const CutFitFactors &f, const Eigen::Ref<const Eigen::VectorXd> &bw)
{
    const Eigen::VectorXd d = Eigen::VectorXd::Zero(f.p);
    if (!f.reduced) return f.cls.getSolutionVec(bw, d);
    const int N = f.N;
    const int k = std::min(N, 10);
    Eigen::VectorXd bu = bw.segment(0, N), bv = bw.segment(N, N);
    bu.applyOnTheLeft(f.qrV.householderQ().transpose());
    bv.applyOnTheLeft(f.qrV.householderQ().transpose());
    Eigen::VectorXd br(2 * k + N);
    br.segment(0, k) = bu.head(k);
    br.segment(k, k) = bv.head(k);
    br.segment(2 * k, N) = bw.segment(2 * N, N);
    return f.cls.getSolutionVec(br, d);
}

//! outputs of the 3rd-order shear-free velocity fit from its solution vector (ghost velocity; per intercept the
//! tangential components U_comp, V_comp, W_comp and the normal stress norm_shear_); shared by the direct and the
//! cached (A6) paths
void ghostVelocity::shearFreeThirdOutputs
(
    InterceptData &idata,
    amrex::Array4<amrex::Real> const &U,
    const Eigen::VectorXd &Sol,
    const amrex::Real &MU_0,
    const amrex::Real *deltax
)
{
    int Num_i_ = nConstraints_;
    double dx, dy, dz, nx, ny, nz;
    double t1x, t1y, t1z, t2x, t2y, t2z;
    U(idata.cellid_, 0) = Sol[0];
    U(idata.cellid_, 1) = Sol[10];
    U(idata.cellid_, 2) = Sol[20];
    double ux, uy, uz, vx, vy, vz, wx, wy, wz;
    for (int i = 0; i < Num_i_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        // Note not doing normalization.
        nx = idata.psix_[i];
        ny = idata.psiy_[i];
        nz = idata.psiz_[i];

        if (fabs(ny + nz) > fabs(ny - nz))
        {
            t1x = (idata.psiy_[i] + idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiz_[i] - idata.psiy_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) + idata.psix_[i] * idata.psix_[i] + idata.psiz_[i] * idata.psiz_[i];
            t1z = -(idata.psix_[i] + idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] - idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }
        else
        {
            t1x = (idata.psiy_[i] - idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiy_[i] + idata.psiz_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1z = (idata.psix_[i] - idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] + idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }

        idata.U_comp[i] = Sol[0] + Sol[1] * dx + Sol[2] * dy + Sol[3] * dz + Sol[4] * dx * dx + Sol[5] * dx * dy + Sol[6] * dy * dy + Sol[7] * dx * dz + Sol[8] * dy * dz + Sol[9] * dz * dz;
        idata.V_comp[i] = Sol[10] + Sol[11] * dx + Sol[12] * dy + Sol[13] * dz + Sol[14] * dx * dx + Sol[15] * dx * dy + Sol[16] * dy * dy + Sol[17] * dx * dz + Sol[18] * dy * dz + Sol[19] * dz * dz;
        idata.W_comp[i] = Sol[20] + Sol[21] * dx + Sol[22] * dy - (Sol[1] + Sol[12]) * dz + Sol[23] * dx * dx + Sol[24] * dx * dy + Sol[25] * dy * dy - (2.0 * Sol[4] + Sol[15]) * dx * dz - (Sol[5] + 2.0 * Sol[16]) * dy * dz - (0.5 * Sol[7] + 0.5 * Sol[18]) * dz * dz;

        ux = Sol[1] + 2.0 * dx * Sol[4] + dy * Sol[5] + dz * Sol[7];
        uy = Sol[2] + dx * Sol[5] + 2.0 * dy * Sol[6] + dz * Sol[8];
        uz = Sol[3] + dx * Sol[7] + dy * Sol[8] + 2.0 * Sol[9] * dz;
        vx = Sol[11] + 2.0 * dx * Sol[14] + dy * Sol[15] + dz * Sol[17];
        vy = Sol[12] + dx * Sol[15] + 2.0 * dy * Sol[16] + dz * Sol[18];
        vz = Sol[13] + dx * Sol[17] + dy * Sol[18] + 2.0 * Sol[19] * dz;
        wx = Sol[21] + 2.0 * dx * Sol[23] + dy * Sol[24] - dz * (2.0 * Sol[4] + Sol[15]);
        wy = Sol[22] + dx * Sol[24] + 2.0 * dy * Sol[25] - dz * (Sol[5] + 2.0 * Sol[16]);
        wz = -(ux + vy);

        idata.U_comp[i] = ux * (2.0 * nx * t1x) + uy * (nx * t1y + ny * t1x) + uz * (nx * t1z + nz * t1x);
        idata.U_comp[i] += vx * (nx * t1y + ny * t1x) + vy * (2.0 * ny * t1y) + vz * (ny * t1z + nz * t1y);
        idata.U_comp[i] += wx * (nx * t1z + nz * t1x) + wy * (ny * t1z + nz * t1y) + wz * (2.0 * nz * t1z);

        idata.V_comp[i] = ux * (2.0 * nx * t2x) + uy * (nx * t2y + ny * t2x) + uz * (nx * t2z + nz * t2x);
        idata.V_comp[i] += vx * (nx * t2y + ny * t2x) + vy * (2.0 * ny * t2y) + vz * (ny * t2z + nz * t2y);
        idata.V_comp[i] += wx * (nx * t2z + nz * t2x) + wy * (ny * t2z + nz * t2y) + wz * (2.0 * nz * t2z);

        idata.norm_shear_[i] = 2.0 * (ux * nx * nx + vy * ny * ny + wz * nz * nz) + 2.0 * nx * ny * (uy + vx) + 2.0 * nx * nz * (uz + wx) + 2.0 * ny * nz * (vz + wy);
        idata.norm_shear_[i] /= deltax[0] * (nx * nx + ny * ny + nz * nz + 1.0E-12);
        idata.norm_shear_[i] *= MU_0;
    }
}

void ghostVelocity::shearFree_Vel_Second_Order
(
    bool &sing,
    InterceptData &idata,
    amrex::Array4<amrex::Real> const &U,
    const amrex::Real &MU_0,
    const amrex::Real *deltax
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::shearFree_Vel_Second_Order()");
    resetSystem();

    int Size_Loc = 11;
    double dx, dy, dz, du, dv, dw, nx, ny, nz;
    double t1x, t1y, t1z, t2x, t2y, t2z;

    int Num_ = nTotal_;
    int Num_i_ = nConstraints_;

    int N_ = Num_ - Num_i_;

    auto Mat = getAC_block(3 * Num_ - Num_i_, Size_Loc);
    auto Vec_ = getb_block(3 * N_);
    auto Constr_ = getd_block(2 * Num_i_);

    double wix, wiy, wiz;
    for (int i = Num_i_; i < Num_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        du = U_[i];
        dv = V_[i];
        dw = W_[i];

        int j = i - Num_i_;

        wix = wi_[i] * dx;
        wiy = wi_[i] * dy;
        wiz = wi_[i] * dz;

        Mat(j, 0) = wi_[i]; // w
        Mat(j, 1) = wix;     // x
        Mat(j, 2) = wiy;     // y
        Mat(j, 3) = wiz;     // y

        Mat(j + N_, 4) = wi_[i];
        Mat(j + N_, 5) = wix;
        Mat(j + N_, 6) = wiy;
        Mat(j + N_, 7) = wiz;

        Mat(j + 2 * N_, 8) = wi_[i];
        Mat(j + 2 * N_, 9) = wix;
        Mat(j + 2 * N_, 10) = wiy;
        Mat(j + 2 * N_, 1) = -wiz;
        Mat(j + 2 * N_, 6) = -wiz; // twenty third entry

        Vec_[j] = wi_[i] * du;          // u
        Vec_[j + N_] = wi_[i] * dv;     // v
        Vec_[j + 2 * N_] = wi_[i] * dw; // w
    }

    for (int i = 0; i < Num_i_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        int j = 3 * N_ + i;

        // Note not doing normalization.
        nx = idata.psix_[i];
        ny = idata.psiy_[i];
        nz = idata.psiz_[i];

        if (fabs(ny + nz) > fabs(ny - nz))
        {
            t1x = (idata.psiy_[i] + idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiz_[i] - idata.psiy_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) + idata.psix_[i] * idata.psix_[i] + idata.psiz_[i] * idata.psiz_[i];
            t1z = -(idata.psix_[i] + idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] - idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }
        else
        {
            t1x = (idata.psiy_[i] - idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiy_[i] + idata.psiz_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1z = (idata.psix_[i] - idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] + idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }

        Mat(j, 0) = 0.0;                   // 1
        Mat(j, 1) = 2.0 * nx * t1x;        // x
        Mat(j, 2) = (nx * t1y + ny * t1x); // y
        Mat(j, 3) = (nx * t1z + nz * t1x); // z
        Mat(j, 4) = 0.0;                   // 1
        Mat(j, 5) = (nx * t1y + ny * t1x); // x
        Mat(j, 6) = 2.0 * ny * t1y;        // y
        Mat(j, 7) = (ny * t1z + nz * t1y); // z

        Mat(j, 8) = 0.0;                    // 1
        Mat(j, 9) = (nx * t1z + nz * t1x);  // x
        Mat(j, 10) = (ny * t1z + nz * t1y); // y
        Mat(j, 1) -= 2.0 * nz * t1z;        // z
        Mat(j, 6) -= 2.0 * nz * t1z;        // z

        Mat(j + Num_i_, 0) = 0.0;                    // 1
        Mat(j + Num_i_, 1) = 2.0 * nx * t2x;         // x
        Mat(j + Num_i_, 2) = (nx * t2y + ny * t2x);  // y
        Mat(j + Num_i_, 3) = (nx * t2z + nz * t2x);  // z
        Mat(j + Num_i_, 4) = 0.0;                    // 1
        Mat(j + Num_i_, 5) = (nx * t2y + ny * t2x);  // x
        Mat(j + Num_i_, 6) = 2.0 * ny * t2y;         // y
        Mat(j + Num_i_, 7) = (ny * t2z + nz * t2y);  // z
        Mat(j + Num_i_, 8) = 0.0;                    // 1
        Mat(j + Num_i_, 9) = (nx * t2z + nz * t2x);  // x
        Mat(j + Num_i_, 10) = (ny * t2z + nz * t2y); // y
        Mat(j + Num_i_, 1) -= 2.0 * nz * t2z;        // z
        Mat(j + Num_i_, 6) -= 2.0 * nz * t2z;        // z

        Constr_[i] = 0.0;
        Constr_[i + Num_i_] = 0.0;
    }

    if (singular_check_ && !constraintLeastSquares::sizesFit(Mat.rows(), Size_Loc, Constr_.rows()) && unsolvable(0.0, sing)) return;
    constraintLeastSquares cls(Mat, Constr_.rows());
    if (singular_check_ && unsolvable(cls.smallestPivot(), sing)) return;
    Eigen::VectorXd Sol = cls.getSolutionVec(Vec_, Constr_);

    U(idata.cellid_, 0) = Sol[0];
    U(idata.cellid_, 1) = Sol[4];
    U(idata.cellid_, 2) = Sol[8];
    double ux, uy, uz, vx, vy, vz, wx, wy, wz;
    for (int i = 0; i < Num_i_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        // Note not doing normalization.
        nx = idata.psix_[i];
        ny = idata.psiy_[i];
        nz = idata.psiz_[i];

        if (fabs(ny + nz) > fabs(ny - nz))
        {
            t1x = (idata.psiy_[i] + idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiz_[i] - idata.psiy_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) + idata.psix_[i] * idata.psix_[i] + idata.psiz_[i] * idata.psiz_[i];
            t1z = -(idata.psix_[i] + idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] - idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }
        else
        {
            t1x = (idata.psiy_[i] - idata.psiz_[i]);
            t2x = idata.psix_[i] * (idata.psiy_[i] + idata.psiz_[i]) - idata.psiy_[i] * idata.psiy_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1y = (idata.psiz_[i] - idata.psix_[i]);
            t2y = idata.psiy_[i] * (idata.psiz_[i] + idata.psix_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiz_[i] * idata.psiz_[i];
            t1z = (idata.psix_[i] - idata.psiy_[i]);
            t2z = idata.psiz_[i] * (idata.psix_[i] + idata.psiy_[i]) - idata.psix_[i] * idata.psix_[i] - idata.psiy_[i] * idata.psiy_[i];

            checkTangentsOrthogonal(nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z);
        }
        ux = Sol[1];
        uy = Sol[2];
        uz = Sol[3];
        vx = Sol[5];
        vy = Sol[6];
        vz = Sol[7];
        wx = Sol[9];
        wy = Sol[10];
        wz = -(ux + vy);
        idata.U_comp[i] = ux * (2.0 * nx * t1x) + uy * (nx * t1y + ny * t1x) + uz * (nx * t1z + nz * t1x);
        idata.U_comp[i] += vx * (nx * t1y + ny * t1x) + vy * (2.0 * ny * t1y) + vz * (ny * t1z + nz * t1y);
        idata.U_comp[i] += wx * (nx * t1z + nz * t1x) + wy * (ny * t1z + nz * t1y) + wz * (2.0 * nz * t1z);

        idata.V_comp[i] = ux * (2.0 * nx * t2x) + uy * (nx * t2y + ny * t2x) + uz * (nx * t2z + nz * t2x);
        idata.V_comp[i] += vx * (nx * t2y + ny * t2x) + vy * (2.0 * ny * t2y) + vz * (ny * t2z + nz * t2y);
        idata.V_comp[i] += wx * (nx * t2z + nz * t2x) + wy * (ny * t2z + nz * t2y) + wz * (2.0 * nz * t2z);

        idata.norm_shear_[i] = 2.0 * (ux * nx * nx + vy * ny * ny + wz * nz * nz) + 2.0 * nx * ny * (uy + vx) + 2.0 * nx * nz * (uz + wx) + 2.0 * ny * nz * (vz + wy);
        idata.norm_shear_[i] /= deltax[0] * (nx * nx + ny * ny + nz * nz + 1.0E-12);
        idata.norm_shear_[i] *= MU_0;
    }
}

void ghostVelocity::LS_Fourth_Order
(
    bool &sing,
    const amrex::IntVect& cell,
    amrex::Array4<amrex::Real> const &U
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::LS_Fourth_Order()");
    resetSystem();

    int Size_Loc = 50;
    double dx, dy, dz, du, dv, dw;

    double wix, wiy, wiz, wixsq, wixy, wiysq, wixz, wiyz, wizsq;
    double wixcu, wixsqy, wixysq, wiycu, wizcu, wixsqz, wixzsq, wiysqz, wiyzsq, wixyz;

    int Num_ = nTotal_;
    auto Mat = getAC_block(3 * Num_, Size_Loc);
    auto Vec_ = getb_block(3 * Num_);

    for (int i = 0; i < Num_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        du = U_[i];
        dv = V_[i];
        dw = W_[i];

        wix = wi_[i] * dx;
        wiy = wi_[i] * dy;
        wiz = wi_[i] * dz;
        wixsq = wix * dx;
        wixy = wix * dy;
        wiysq = wiy * dy;
        wixz = wix * dz;
        wiyz = wiy * dz;
        wizsq = wiz * dz;
        wixcu = wixsq * dx;
        wixsqy = wixsq * dy;
        wixysq = wiysq * dx;
        wiycu = wiysq * dy;
        wizcu = wizsq * dz;
        wixsqz = wixsq * dz;
        wixzsq = wizsq * dx;
        wiysqz = wiysq * dz;
        wiyzsq = wizsq * dy;
        wixyz = wix * dy * dz;

        int j = i;

        Mat(j, 0) = wi_[i]; // w
        Mat(j, 1) = wix;     // x
        Mat(j, 2) = wiy;     // y
        Mat(j, 3) = wiz;     // z
        Mat(j, 4) = wixsq;   // x^2
        Mat(j, 5) = wixy;    // xy
        Mat(j, 6) = wiysq;   // y^2
        Mat(j, 7) = wixz;    // xz
        Mat(j, 8) = wiyz;    // yz
        Mat(j, 9) = wizsq;   // z^2

        Mat(j, 10) = wixcu;  // x^3
        Mat(j, 11) = wixsqy; // x^2y
        Mat(j, 12) = wixysq; // xy^2
        Mat(j, 13) = wiycu;  // y^3
        Mat(j, 14) = wizcu;  // z^3
        Mat(j, 15) = wixsqz; // x^2z
        Mat(j, 16) = wixzsq; // xz^2
        Mat(j, 17) = wiysqz; // y^2z
        Mat(j, 18) = wiyzsq; // yz^2
        Mat(j, 19) = wixyz;  // xyz

        j = i + Num_;

        Mat(j, 20) = wi_[i];
        Mat(j, 21) = wix;
        Mat(j, 22) = wiy;
        Mat(j, 23) = wiz;
        Mat(j, 24) = wixsq;  // x^2
        Mat(j, 25) = wixy;   // xy
        Mat(j, 26) = wiysq;  // y^2
        Mat(j, 27) = wixz;   // xz
        Mat(j, 28) = wiyz;   // yz
        Mat(j, 29) = wizsq;  // z^2
        Mat(j, 30) = wixcu;  // x^3
        Mat(j, 31) = wixsqy; // x^2y
        Mat(j, 32) = wixysq; // xy^2
        Mat(j, 33) = wiycu;  // y^3
        Mat(j, 34) = wizcu;  // z^3
        Mat(j, 35) = wixsqz; // x^2z
        Mat(j, 36) = wixzsq; // xz^2
        Mat(j, 37) = wiysqz; // y^2z
        Mat(j, 38) = wiyzsq; // yz^2
        Mat(j, 39) = wixyz;  // xyz

        j = i + 2 * Num_;

        Mat(j, 40) = wi_[i];
        Mat(j, 41) = wix;
        Mat(j, 42) = wiy;
        Mat(j, 1) = -wiz;
        Mat(j, 22) = -wiz; // forty third entry
        Mat(j, 43) = wixsq;
        Mat(j, 44) = wixy;
        Mat(j, 45) = wiysq;
        Mat(j, 4) = -2.0 * wixz;
        Mat(j, 25) = -wixz; // forty seventh entry
        Mat(j, 5) = -wiyz;
        Mat(j, 26) = -2.0 * wiyz; // forty eighth entry
        Mat(j, 7) = -0.5 * wizsq;
        Mat(j, 28) = Mat(j, 7); // forty ninth entry
        Mat(j, 46) = wixcu;      // x^3
        Mat(j, 47) = wixsqy;     // x^2y
        Mat(j, 48) = wixysq;     // xy^2
        Mat(j, 49) = wiycu;      // y^3
        Mat(j, 16) = -wizcu / 3.0;
        Mat(j, 38) = -wizcu / 3.0; // z^3, fifty fourth entry
        Mat(j, 10) = -3.0 * wixsqz;
        Mat(j, 31) = -wixsqz; // x^2z, fifty fifth entry
        Mat(j, 15) = -wixzsq;
        Mat(j, 39) = -0.5 * wixzsq; // xz^2, fifty sixth entry
        Mat(j, 12) = -wiysqz;
        Mat(j, 33) = -3.0 * wiysqz; // y^2z, fifty seventh entry
        Mat(j, 19) = -0.5 * wiyzsq;
        Mat(j, 37) = -wiyzsq; // yz^2, fifty eighth entry
        Mat(j, 11) = -2.0 * wixyz;
        Mat(j, 32) = -2.0 * wixyz; // xyz, fifty ninth entry

        Vec_[i] = wi_[i] * du;            // u
        Vec_[i + Num_] = wi_[i] * dv;     // v
        Vec_[i + 2 * Num_] = wi_[i] * dw; // w
    }

    leastSquares ls(Mat);
    Eigen::VectorXd Sol = ls.getSolutionVec(Vec_);

    U(cell, 0) = Sol[0];
    U(cell, 1) = Sol[20];
    U(cell, 2) = Sol[40];
}

void ghostVelocity::LS_Third_Order
(
    bool &sing,
    const amrex::IntVect& cell,
    amrex::Array4<amrex::Real> const &U,
    std::vector<double> *wts,
    bool weightsOnly,
    bool check
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::LS_Third_Order()");
    AMREX_ASSERT(!weightsOnly || wts);
    //! R1-1b (weightsOnly): the matrix, its factors and the weights are built exactly as below; the right-hand side,
    //! its reduction, the solve and the write to U are skipped, since the weights do not depend on them
    resetSystem();

    int Size_Loc = 26;
    double dx, dy, dz, du, dv, dw;

    double wix, wiy, wiz, wixsq, wixy, wiysq, wixz, wiyz, wizsq;

    int Num_ = nTotal_;
    auto Mat = getAC_block(3 * Num_, Size_Loc);
    auto Vec_ = getb_block(3 * Num_);

    for (int i = 0; i < Num_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        du = U_[i];
        dv = V_[i];
        dw = W_[i];

        int j = i;

        wix = wi_[i] * dx;
        wiy = wi_[i] * dy;
        wiz = wi_[i] * dz;
        wixsq = wix * dx;
        wixy = wix * dy;
        wiysq = wiy * dy;
        wixz = wix * dz;
        wiyz = wiy * dz;
        wizsq = wiz * dz;

        Mat(j, 0) = wi_[i]; // w
        Mat(j, 1) = wix;     // x
        Mat(j, 2) = wiy;     // y
        Mat(j, 3) = wiz;     // y
        Mat(j, 4) = wixsq;   // x^2
        Mat(j, 5) = wixy;    // xy
        Mat(j, 6) = wiysq;   // y^2
        Mat(j, 7) = wixz;    // xz
        Mat(j, 8) = wiyz;    // yz
        Mat(j, 9) = wizsq;   // z^2

        j = i + Num_;

        Mat(j, 10) = wi_[i];
        Mat(j, 11) = wix;
        Mat(j, 12) = wiy;
        Mat(j, 13) = wiz;
        Mat(j, 14) = wixsq; // x^2
        Mat(j, 15) = wixy;  // xy
        Mat(j, 16) = wiysq; // y^2
        Mat(j, 17) = wixz;  // xz
        Mat(j, 18) = wiyz;  // yz
        Mat(j, 19) = wizsq; // z^2

        j = i + 2 * Num_;

        Mat(j, 20) = wi_[i];
        Mat(j, 21) = wix;
        Mat(j, 22) = wiy;
        Mat(j, 1) = -wiz;
        Mat(j, 12) = -wiz; // twenty third entry
        Mat(j, 23) = wixsq;
        Mat(j, 24) = wixy;
        Mat(j, 25) = wiysq;
        Mat(j, 4) = -2.0 * wixz;
        Mat(j, 15) = -wixz; // twenty seventh entry
        Mat(j, 5) = -wiyz;
        Mat(j, 16) = -2.0 * wiyz; // twenty eighth entry
        Mat(j, 7) = -0.5 * wizsq;
        Mat(j, 18) = Mat(j, 7); // twenty ninth entry

        if (!weightsOnly)
        {
            Vec_[i] = wi_[i] * du;            // u
            Vec_[i + Num_] = wi_[i] * dv;     // v
            Vec_[i + 2 * Num_] = wi_[i] * dw; // w
        }
    }

    //! reduce the shared-V u/v blocks (2N rows -> 2*min(N,10)); same minimiser (lsqReduce.H)
    Eigen::VectorXd Sol;
    int nr = reduce_uv_ ? reduceSharedVandermondeUV(Mat, Vec_, Num_, AR_, bR_, wts ? &qrV_ : nullptr, true, !weightsOnly)
                        : -1;
    bool done = false;
    outer_deficient_ = false;
    //! A4: weights of the outputs Sol[0], Sol[10], Sol[20] on the raw stencil velocities
    //! (row weights wi folded in), layout wts[(a*3 + comp)*N + i]
    if (wts) wts->assign(9 * Num_, 0.0);
    Eigen::VectorXd om;
    if (nr > 0)
    {
        leastSquares ls(AR_.topLeftCorner(nr, Size_Loc));
        //! rank-deficient fit (degenerate stencil): the solution is not unique and the
        //! pivoted QR's basic solution depends on round-off -> use the full system (old path)
        if (ls.rank() == ls.cols())
        {
            if (check && unsolvable(ls.smallestPivot(), sing)) return;
            if (!weightsOnly) Sol = ls.getSolutionVec(bR_.head(nr));
            done = true;
            if (wts)
            {
                //! reduced rhs = [(Q_V^T bu)_{0:k}; (Q_V^T bv)_{0:k}; bw]  ->  map back to bu, bv, bw
                const int k = std::min(Num_, 10);
                Eigen::VectorXd v(Num_);
                for (int a = 0; a < 3; a++)
                {
                    ls.coeffWeights(10 * a, om);
                    for (int comp = 0; comp < 2; comp++)
                    {
                        v.setZero();
                        v.head(k) = om.segment(comp * k, k);
                        v.applyOnTheLeft(qrV_.householderQ());
                        for (int i = 0; i < Num_; i++) (*wts)[(a * 3 + comp) * Num_ + i] = v(i) * wi_[i];
                    }
                    for (int i = 0; i < Num_; i++) (*wts)[(a * 3 + 2) * Num_ + i] = om(2 * k + i) * wi_[i];
                }
            }
        }
    }
    if (!done)
    {
        INCFSI_CELL_PROFILE("ghostVelocity::LS_Third_Order()_fullsystem");  // call count = fallbacks
        leastSquares ls(Mat);
        if (check && unsolvable(ls.smallestPivot(), sing)) return;
        outer_deficient_ = ls.rank() < ls.cols();
        if (!weightsOnly) Sol = ls.getSolutionVec(Vec_);
        if (wts)
        {
            for (int a = 0; a < 3; a++)
            {
                ls.coeffWeights(10 * a, om);
                for (int comp = 0; comp < 3; comp++)
                    for (int i = 0; i < Num_; i++) (*wts)[(a * 3 + comp) * Num_ + i] = om(comp * Num_ + i) * wi_[i];
            }
        }
    }

    if (weightsOnly) return;
    U(cell, 0) = Sol[0];
    U(cell, 1) = Sol[10];
    U(cell, 2) = Sol[20];
}

void ghostVelocity::LS_Second_Order
(
    bool &sing,
    const amrex::IntVect& cell,
    amrex::Array4<amrex::Real> const &U,
    bool check
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::LS_Second_Order()");
    resetSystem();

    int Size_Loc = 11;
    double dx, dy, dz, du, dv, dw;

    int Num_ = nTotal_;
    auto Mat = getAC_block(3 * Num_, Size_Loc);
    auto Vec_ = getb_block(3 * Num_);

    for (int i = 0; i < Num_; i++)
    {
        dx = x_[i];
        dy = y_[i];
        dz = z_[i];
        du = U_[i];
        dv = V_[i];
        dw = W_[i];

        int j = i;
        Mat(j, 0) = wi_[i];      // w
        Mat(j, 1) = wi_[i] * dx; // x
        Mat(j, 2) = wi_[i] * dy; // y
        Mat(j, 3) = wi_[i] * dz; // y

        Mat(j + Num_, 4) = wi_[i];
        Mat(j + Num_, 5) = wi_[i] * dx;
        Mat(j + Num_, 6) = wi_[i] * dy;
        Mat(j + Num_, 7) = wi_[i] * dz;

        Mat(j + 2 * Num_, 8) = wi_[i];
        Mat(j + 2 * Num_, 9) = wi_[i] * dx;
        Mat(j + 2 * Num_, 10) = wi_[i] * dy;
        Mat(j + 2 * Num_, 1) = -wi_[i] * dz;
        Mat(j + 2 * Num_, 6) = -wi_[i] * dz;

        Vec_[i] = wi_[i] * du;            // x
        Vec_[i + Num_] = wi_[i] * dv;     // x
        Vec_[i + 2 * Num_] = wi_[i] * dw; // x
    }

    leastSquares ls(Mat);
    if (check && unsolvable(ls.smallestPivot(), sing)) return;
    Eigen::VectorXd Sol = ls.getSolutionVec(Vec_);

    U(cell, 0) = Sol[0];
    U(cell, 1) = Sol[4];
    U(cell, 2) = Sol[8];
}


/***********************************************************************************/

void ghostVelocity::fillOuterLayerVelocityWithWeights
(
    amrex::IntVect &cell,
    amrex::Array4<amrex::Real> const &U,
    std::vector<double> &wts
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::fillOuterLayerVelocityWithWeights()");
    //! same path as fillOuterLayerVelocity for PORDER == 3 (LS_Third_Order for every layer;
    //! its singular flag is never set, so the LS_Second_Order fallback is never taken)
    bool Sing_ = false;
    LS_Third_Order(Sing_, cell, U, &wts);
}

void ghostVelocity::applyCachedFit
(
    const amrex::IntVect &cell,
    amrex::Array4<amrex::Real> const &U,
    const std::vector<amrex::IntVect> &pts,
    const std::vector<double> &wts
)
{
    const int N = static_cast<int>(pts.size());
    for (int a = 0; a < 3; a++)
    {
        const double *wu = &wts[(a * 3 + 0) * N];
        const double *wv = &wts[(a * 3 + 1) * N];
        const double *ww = &wts[(a * 3 + 2) * N];
        double s = 0.0;
        for (int i = 0; i < N; i++)
        {
            const amrex::IntVect &p = pts[i];
            s += wu[i] * U(p, 0) + wv[i] * U(p, 1) + ww[i] * U(p, 2);
        }
        U(cell, a) = s;
    }
}

void ghostVelocity::outerFitOffsetTable(int r, amrex::Array4<amrex::Real const> const &U, const amrex::IntVect &c,
                                        std::vector<amrex::Long> &tab)
{
    //! U's strides from element addresses: Array4's stride members are named differently across AMReX versions
    //! (jstride and kstride in 24.11; get_stride<d>() in later versions), but ptr() is the same in all
    const amrex::Real *p0 = U.ptr(c[0], c[1], c[2], 0);
    const amrex::Long js = U.ptr(c[0], c[1] + 1, c[2], 0) - p0;
    const amrex::Long ks = U.ptr(c[0], c[1], c[2] + 1, 0) - p0;
    const int w = 2 * r + 1;
    tab.resize(static_cast<size_t>(w) * w * w);
    size_t t = 0;
    for (int k = -r; k <= r; k++)
        for (int j = -r; j <= r; j++)
            for (int i = -r; i <= r; i++, t++) tab[t] = i + j * js + k * ks;
}

void ghostVelocity::applyCachedFitPattern
(
    amrex::Real *u,
    amrex::Long ns,
    const amrex::Long *tab,
    const std::uint16_t *cells,
    const double *w9,
    int N
)
{
    //! the products and the order of the sums of applyCachedFit, output by output: s_a = s_a + ((w_au u + w_av v) + w_aw w)
    //! for i = 0, 1, ..., N-1. The cell is not in its own stencil, so writing the outputs at the end changes nothing.
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < N; i++, w9 += 9)
    {
        const amrex::Real *q = u + tab[cells[i]];
        const double a = q[0], b = q[ns], c = q[2 * ns];
        s0 += w9[0] * a + w9[1] * b + w9[2] * c;
        s1 += w9[3] * a + w9[4] * b + w9[5] * c;
        s2 += w9[6] * a + w9[7] * b + w9[8] * c;
    }
    u[0] = s0;
    u[ns] = s1;
    u[2 * ns] = s2;
}

void ghostVelocity::outerLayerPatternWeights
(
    const amrex::IntVect &cell,
    const std::vector<std::uint16_t> &cells,
    const amrex::Real *dx,
    const amrex::Real *prob_lo,
    std::vector<double> &wts
)
{
    INCFSI_CELL_PROFILE("ghostVelocity::outerLayerPatternWeights()");
    //! the stencil of setOuterLayerData (the cells in BoxIterator order, x fastest) with the geometry of LSQParameters
    const int r = stencilSize_;
    const int w = 2 * r + 1;
    int ni = 0;
    for (const std::uint16_t t : cells)
    {
        const amrex::IntVect iv(cell[0] - r + t % w, cell[1] - r + (t / w) % w, cell[2] - r + t / (w * w));
        LSQGeometry(ni, iv, cell, prob_lo, dx);
        ni++;
    }
    nTotal_ = ni;
    //! the path of fillOuterLayerVelocityWithWeights (LS_Third_Order), weights only
    bool Sing_ = false;
    LS_Third_Order(Sing_, cell, amrex::Array4<amrex::Real>(), &wts, true);
}

} /*End namespace mycode */

