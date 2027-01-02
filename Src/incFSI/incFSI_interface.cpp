#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <algorithm>
#include <incFSI.H>
#include <AMReX_ParmParse.H>
#include <WeightedENO.h>
// #include <qr.h>
#include <Viscosity.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_OpenMP.H>

#include <boost/math/special_functions/spherical_harmonic.hpp>
#include <filesystem>

#include <constraintLeastSquares.H>
#include <cutFitPoly.H>
#include <SphHarmonicRows.H>
#include <KernelTools.H>
#include <CutCellKernels.H>
#include <LevelSetKernels.H>
#include <sphModalFit.H>
#include <set>
#include <cstdio>

namespace mycode
{

namespace
{

const double exp_ = 0.0;

std::vector<int> getBubbleDistribution(int N, int nprocs)
{
    std::vector<int> proc_owner(N);

    int base_count = N / nprocs;
    int extra = N % nprocs;

    int current = 0;
    for (int i = 0; i < nprocs; ++i)
    {
        int count = base_count + (i < extra ? 1 : 0);
        for (int j = 0; j < count; ++j)
        {
            proc_owner[current++] = i;
        }
    }

    return proc_owner;
}

//! Regularization of curvature
void RegularizeCurvature
(
    InterceptData& idata,
    const amrex::Real* dx
)
{
    double h = std::min(std::min(dx[0], dx[1]), dx[2]);
    double alpha = 100.0;

    for (int ni = 0; ni < idata.n_intercepts; ni++)
    {
        double kh = idata.kappa_[ni] * h;
        int sign_kh = (kh > 0) ? 1 : ((kh < 0) ? -1 : 0);
        double exp_term = 1 / (1 + exp(alpha * (kh * kh - 1)));
        double k_mod = (sign_kh + (kh - sign_kh) * exp_term) / h;

        // update the curvature
        idata.kappa_[ni] = k_mod;
    }
}

int Cubic_Solve(double& x_, double a_, double b_, double c_, double d_) 
{
    int iter_cu = 0;
    double a, b, c, d, Res, den, x_o;

    x_o = x_;
    if (fabs(x_o) > 1.0)
    {
        amrex::PrintToFile("log") << "\n"
                                  << "Second-order estimate out of bounds! " << "\n";
        exit(1);
    }
    // Note the negative signs compared to Nourgialev, .. h * theta = x_i - xI
    a = -(3.0 * (b_ - c_) - a_ + d_) / 6.0;
    b = (c_ + a_ - 2.0 * b_) / 2.0;
    c = (3.0 * b_ + 2.0 * a_ - 6.0 * c_ + d_) / 6.0;
    d = b_;

    double x_L, x_U, F_L, F_U, x_m, F_m;
    x_L = 0.0;
    x_U = Sign(x_);
    x_m = x_;
    bool STOP = false;
    F_L = a * x_L * x_L * x_L + b * x_L * x_L + c * x_L + d;
    F_U = a * x_U * x_U * x_U + b * x_U * x_U + c * x_U + d;
    F_m = a * x_m * x_m * x_m + b * x_m * x_m + c * x_m + d;

    if (F_L * F_m < 0.0)
    {
        x_U = x_m;
        F_U = F_m;
    }
    else if (F_U * F_m < 0.0)
    {
        x_L = x_m;
        F_L = F_m;
    }
    else
    {
        amrex::PrintToFile("log") << "\n Found the root without iterations!" << "\n";
        if (fabs(F_L) < 1.0E-15)
        {
            x_ = x_L;
            STOP = true;
        }
        else if (fabs(F_U) < 1.0E-15)
        {
            x_ = x_U;
            STOP = true;
        }
        else if (fabs(F_m) < 1.0E-15)
        {
            x_ = x_m;
            STOP = true;
        }
    }

    do
    {
        if (fabs(F_L) < 1.0E-15)
        {
            x_ = x_L;
            STOP = true;
        }
        else if (fabs(F_U) < 1.0E-15)
        {
            x_ = x_U;
            STOP = true;
        }
        else
        {
            x_m = 0.5 * (x_L + x_U);
            F_m = a * x_m * x_m * x_m + b * x_m * x_m + c * x_m + d;
            if (fabs(F_m) < 1.0E-15)
            {
                x_ = x_m;
                STOP = true;
            }
            if (I_DSign(F_m) == I_DSign(F_L))
            {
                x_L = x_m;
                F_L = F_m;
            }
            if (I_DSign(F_m) == I_DSign(F_U))
            {
                x_U = x_m;
                F_U = F_m;
            }
        }
        iter_cu++;
        //        amrex::PrintToFile("log") << iter_cu << "\t" << F_m << "\t" << x_m <<  "\n" ;
    } while (iter_cu < 10 && !STOP);
    x_ = 0.5 * (x_L + x_U);

    do
    {
        den = 3.0 * a * x_ * x_ + 2.0 * b * x_ + c;
        if (fabs(den) < 1.0E-12)
        {
            return -1;
        }
        Res = (a * x_ * x_ * x_ + b * x_ * x_ + c * x_ + d) / den;
        x_ -= Res;
        iter_cu++;
    } while (iter_cu < 21 && fabs(Res) > 1.0E-12);

    if (fabs(x_) > 1.0)
    {
        amrex::PrintToFile("log") << "\n"
                                  << "Cubic solve out of bounds!" << "\n";
        amrex::PrintToFile("log") << "\n"
                                  << "Number of Newton's iterations: " << iter_cu << "\n";
        amrex::PrintToFile("log") << x_o << "\t" << x_ << "\n";
        amrex::PrintToFile("log") << a_ << "\t" << b_ << "\t" << c_ << "\t" << d_ << "\n";
        amrex::PrintToFile("log") << "Cubic: " << a << "\t" << b << "\t" << c << "\t" << d << "\n";
        exit(1);
    }

    return iter_cu;
}

void Compute_Normal_Curvature
(
    amrex::Real* dPsi, 
    amrex::Real& Curv, 
    int i, int j, int k,
    amrex::Array4<amrex::Real const> const& Psi,
    const amrex::Real& deltax,
    const amrex::Real* dx,
    const amrex::Real* prob_lo
) 
{
    amrex::Real Psi_xx, Psi_xy, Psi_yy, Psi_zz, Psi_xz, Psi_yz;
    dPsi[0] = 0.5 * (Psi(i + 1, j, k) - Psi(i - 1, j, k));
    dPsi[1] = 0.5 * (Psi(i, j + 1, k) - Psi(i, j - 1, k));
    dPsi[2] = 0.5 * (Psi(i, j, k + 1) - Psi(i, j, k - 1));
    Psi_xx = Psi(i + 1, j, k) - 2.0 * Psi(i, j, k) + Psi(i - 1, j, k);
    Psi_yy = Psi(i, j + 1, k) - 2.0 * Psi(i, j, k) + Psi(i, j - 1, k);
    Psi_zz = Psi(i, j, k + 1) - 2.0 * Psi(i, j, k) + Psi(i, j, k - 1);
    Psi_xy = 0.25 * (Psi(i + 1, j + 1, k) - Psi(i + 1, j - 1, k) 
                   - Psi(i - 1, j + 1, k) + Psi(i - 1, j - 1, k));
    Psi_xz = 0.25 * (Psi(i + 1, j, k + 1) - Psi(i + 1, j, k - 1) 
                   - Psi(i - 1, j, k + 1) + Psi(i - 1, j, k - 1));
    Psi_yz = 0.25 * (Psi(i, j + 1, k + 1) - Psi(i, j + 1, k - 1) 
                   - Psi(i, j - 1, k + 1) + Psi(i, j - 1, k - 1));

    Curv = (Psi_xx * (dPsi[1] * dPsi[1] + dPsi[2] * dPsi[2]) 
          + Psi_yy * (dPsi[0] * dPsi[0] + dPsi[2] * dPsi[2]) 
          + Psi_zz * (dPsi[0] * dPsi[0] + dPsi[1] * dPsi[1]) 
          - 2.0 * dPsi[0] * dPsi[1] * Psi_xy 
          - 2.0 * dPsi[1] * dPsi[2] * Psi_yz 
          - 2.0 * dPsi[0] * dPsi[2] * Psi_xz) 
          / (deltax * pow(dPsi[0] * dPsi[0] + dPsi[1] * dPsi[1] + dPsi[2] * dPsi[2] + 1.0E-14, 1.5));
}

} // namespace

//! Profiling aid (no effect on results): prof.sync_exchanges = 1 puts a barrier, timed as its own
//! TinyProfiler scope, before the halo exchanges of the interface phases. The barrier time is the
//! wait for the slowest rank (imbalance); the exchange scope after it is then the communication alone.
static bool profSyncExchanges()
{
    static int sync = -1;
    if (sync < 0)
    {
        sync = 0;
        amrex::ParmParse pp("prof");
        pp.query("sync_exchanges", sync);
    }
    return sync == 1;
}
#define INCFSI_PROF_SYNC(name)                      \
    if (profSyncExchanges())                         \
    {                                                \
        BL_PROFILE(name);                            \
        amrex::ParallelDescriptor::Barrier();        \
    }

void incFSI::GhostCellIdentification(int lev)
{
    BL_PROFILE("GhostCellIdentification()");
    //! new interface geometry on this level: invalidates the A4 outer-layer fit cache
    if (static_cast<int>(geom_epoch_.size()) <= lev) geom_epoch_.resize(lev + 1, 0);
    geom_epoch_[lev]++;

    {
        BL_PROFILE("GCI_entry_barrier");
        amrex::ParallelDescriptor::Barrier();
    }
    BL_PROFILE_VAR("GCI_intercepts", bl_gci_icpt);

    PMask[lev].setVal(1);

    const amrex::Real *dx = geom[lev].CellSize();
    const amrex::Real *prob_lo = geom[lev].ProbLo();

    const amrex::Real dist_TOL = dx[0];

    for (auto &&solid : interfaces[lev])
    {
        //! Three steps (docs/r3-gpu-scan.md, "mark, count, fill"). Mark: a cell inside the interface gets PMask 0, or 2 if
        //! a neighbour across a face is outside: a cut cell. Count: each box's cut cells, in loop order (cellLists).
        //! Fill: the intercepts of every cut cell, each in its place in its box's list. The lists are those of one loop
        //! over the cells, for any number of threads.
        //! We need intercept data at 1 grown box: rather than communicating later, just compute on the grown box (few
        //! extra cells, 1 or 2 in a direction), inside the domain
        std::vector<amrex::Box> boxes;
        std::vector<std::vector<InterceptData> *> icpt_lists;
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            boxes.push_back(amrex::grow(mfi.validbox(), 1) & geom[lev].Domain());
            icpt_lists.push_back(&solid->getInterceptData()[mfi]);
        }
        std::vector<amrex::Array4<amrex::Real const>> psi_ma;   //! per box
        std::vector<amrex::Array4<int>> pmask_ma, pmask_temp_ma;
        for (int b = 0; b < static_cast<int>(boxes.size()); b++)
        {
            psi_ma.push_back(solid->Psi().atLocalIdx(b).const_array());
            pmask_ma.push_back(PMask[lev].atLocalIdx(b).array());
            pmask_temp_ma.push_back(PMaskTemp[lev].atLocalIdx(b).array());
        }

        std::vector<std::vector<amrex::IntVect>> cut_cells;
        cellLists(boxes, [&](int b) { return CutCellMark{psi_ma[b], pmask_ma[b], pmask_temp_ma[b]}; }, cut_cells);

        //! lists of the right length; every record is made empty below (renew), keeping the memory of its arrays
        threadEach(static_cast<int>(boxes.size()), [&](int b) { icpt_lists[b]->resize(cut_cells[b].size()); });
        std::vector<std::pair<int, int>> items;     //! (box, number in its list) of every cut cell
        for (int b = 0; b < static_cast<int>(boxes.size()); b++)
        {
            for (int m = 0; m < static_cast<int>(cut_cells[b].size()); m++) items.emplace_back(b, m);
        }
        int &N_Intercept = solid->N_Intercept();
        N_Intercept = static_cast<int>(items.size());

        //! the level set around each of them (in a GPU build gathered by a kernel: the loop below never reads the field)
        std::vector<CellOfBox> item_cells(items.size());
        for (std::size_t m = 0; m < items.size(); m++) item_cells[m] = {items[m].first, cut_cells[items[m].first][items[m].second]};
        PsiBlocks psi_at;
        psi_at.gather(solid->Psi(), item_cells);

        const bool clear_fit_values = ghost_U.singularCheck();
        cpuFor(static_cast<int>(items.size()), [&](int m)
        {
            const auto psi = psi_at[m];
            const amrex::IntVect &cell = cut_cells[items[m].first][items[m].second];
            InterceptData &idata = (*icpt_lists[items[m].first])[items[m].second];
            idata.renew();
            {
                const int i = cell[0], j = cell[1], k = cell[2];
                amrex::Real dPsi_L[AMREX_SPACEDIM], dPsi_R[AMREX_SPACEDIM];
                amrex::Real frac, Curv_L, Curv_R;
                amrex::Real cu_;
                amrex::Real distance;
                bool Retain;
                amrex::ignore_unused(cu_, distance, Retain);
                {
                    int i_ = 0;

                    /// check 6 nbrs
                    if (psi(i - 1, j, k) < 0.0)
                    {
                        frac = psi(i, j, k) / (psi(i, j, k) - psi(i - 1, j, k));

                        if (CUBIC_SOLVE)
                        {
                            frac = frac - 1.0;
                            cu_ = Cubic_Solve(frac, psi(i - 2, j, k), psi(i - 1, j, k), psi(i, j, k), psi(i + 1, j, k));
                            frac = frac + 1.0;
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nX Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac < 0.0 || frac > 1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: i,i-1" << psi(i, j, k) / (psi(i, j, k) - psi(i - 1, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i - 2, j, k) << "\t" << psi(i - 1, j, k) << "\t" << psi(i, j, k) << "\t" << psi(i + 1, j, k) << "\n";
                            exit(1);
                        }
                        idata.type_[i_] = 0;
                        idata.frac_[i_] = frac;
                        // Note we are not storing curvature or normals
                        // This can lead to redundant calculations at
                        // overlapping nodes but memory requirement will be low
                        Compute_Normal_Curvature(dPsi_L, Curv_L, i - 1, j, k, psi, dx[0], dx, prob_lo);
                        Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[0], dx, prob_lo);

                        idata.psix_[i_] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                        idata.psiy_[i_] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                        idata.psiz_[i_] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                        idata.kappa_[i_] = frac * Curv_L + (1.0 - frac) * Curv_R;
                        i_++;
                    }

                    if (psi(i + 1, j, k) < 0.0)
                    {
                        frac = psi(i, j, k) / (psi(i + 1, j, k) - psi(i, j, k));
                        if (CUBIC_SOLVE)
                        {
                            cu_ = Cubic_Solve(frac, psi(i - 1, j, k), psi(i, j, k), psi(i + 1, j, k), psi(i + 2, j, k));
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nX Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac > 0.0 || frac < -1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: i,i+1" << psi(i, j, k) / (psi(i + 1, j, k) - psi(i, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i - 1, j, k) << "\t" << psi(i, j, k) << "\t" << psi(i + 1, j, k) << "\t" << psi(i + 2, j, k) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ == 1)
                        {
                            Retain = false;
                            distance = fabs(frac - idata.frac_[0]);
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;

                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 0;
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[0], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i + 1, j, k, psi, dx[0], dx, prob_lo);

                                idata.psix_[i_] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            else
                            {
                                /// latest data will be in index 0
                                idata.type_[i_] = idata.type_[i_ - 1];
                                idata.frac_[i_] = idata.frac_[i_ - 1];
                                idata.psix_[i_] = idata.psix_[i_ - 1];
                                idata.psiy_[i_] = idata.psiy_[i_ - 1];
                                idata.psiz_[i_] = idata.psiz_[i_ - 1];
                                idata.kappa_[i_] = idata.kappa_[i_ - 1];

                                idata.type_[i_ - 1] = 0;
                                idata.frac_[i_ - 1] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[0], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i + 1, j, k, psi, dx[0], dx, prob_lo);
                                idata.psix_[i_ - 1] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_ - 1] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_ - 1] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_ - 1] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            i_++;
                        }
                    }

                    if (psi(i, j - 1, k) < 0.0)
                    {
                        frac = psi(i, j, k) / (psi(i, j, k) - psi(i, j - 1, k));
                        if (CUBIC_SOLVE)
                        {
                            frac = frac - 1.0;
                            cu_ = Cubic_Solve(frac, psi(i, j - 2, k), psi(i, j - 1, k), psi(i, j, k), psi(i, j + 1, k));
                            frac = frac + 1.0;
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nY Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac < 0.0 || frac > 1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: j,j-1" << psi(i, j, k) / (psi(i, j, k) - psi(i, j - 1, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j - 2, k) << "\t" << psi(i, j - 1, k) << "\t" << psi(i, j, k) << "\t" << psi(i, j + 1, k) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;

                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 1; // 1 for y..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j - 1, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[i_] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[i_] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[i_] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[i_] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            else
                            {
                                for (int j_ = i_; j_ > 0; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];
                                }
                                
                                idata.type_[0] = 1; // 1 for y..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j - 1, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[0] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[0] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[0] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[0] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            i_++;
                        }
                    }

                    if (psi(i, j + 1, k) < 0.0)
                    {
                        frac = psi(i, j, k) / (psi(i, j + 1, k) - psi(i, j, k));
                        if (CUBIC_SOLVE)
                        {
                            cu_ = Cubic_Solve(frac, psi(i, j - 1, k), psi(i, j, k), psi(i, j + 1, k), psi(i, j + 2, k));
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nY Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac > 0.0 || frac < -1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: j,j+1" << psi(i, j, k) / (psi(i, j + 1, k) - psi(i, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j - 1, k) << "\t" << psi(i, j, k) << "\t" << psi(i, j + 1, k) << "\t" << psi(i, j + 2, k) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            
                            if(idata.type_[0] == 0)
                            {
                                distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            }
                            else 
                            {
                                distance = fabs(frac - idata.frac_[0]);
                            }
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;
                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 1; // 1 for y..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j + 1, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[i_] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            else
                            {
                                for(int j_ = i_ ; j_ > 0 ; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];

                                }
                                
                                idata.type_[0] = 1; // 1 for y..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j + 1, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[0] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[0] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[0] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[0] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            i_++;
                        }
                    }

                    if (psi(i, j, k - 1) < 0.0)
                    {
                        frac = psi(i, j, k) / (psi(i, j, k) - psi(i, j, k - 1));
                        if (CUBIC_SOLVE)
                        {
                            frac = frac - 1.0;
                            cu_ = Cubic_Solve(frac, psi(i, j, k - 2), psi(i, j, k - 1), psi(i, j, k), psi(i, j, k + 1));
                            frac = frac + 1.0;
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nZ Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac < 0.0 || frac > 1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: k,k-1" << psi(i, j, k) / (psi(i, j, k) - psi(i, j, k - 1)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j, k - 2) << "\t" << psi(i, j, k - 1) << "\t" << psi(i, j, k) << "\t" << psi(i, j, k + 1) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            if (idata.type_[0] == 0 || idata.type_[0] == 1)
                            {
                                distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            }
                            else
                            {
                                distance = fabs(frac - idata.frac_[0]);
                            }
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;

                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 2; // 2 for z..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k - 1, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[2], dx, prob_lo);
                                idata.psix_[i_] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[i_] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[i_] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[i_] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            else
                            {
                                for (int j_ = i_; j_ > 0; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];
                                }
                                
                                idata.type_[0] = 2; // 2 for z..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k - 1, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[2], dx, prob_lo);
                                idata.psix_[0] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[0] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[0] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[0] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            i_++;
                        }
                    }
                    
                    if (psi(i, j, k + 1) < 0.0)
                    {
                        frac = psi(i, j, k) / (psi(i, j, k + 1) - psi(i, j, k));
                        if (CUBIC_SOLVE)
                        {
                            cu_ = Cubic_Solve(frac, psi(i, j, k - 1), psi(i, j, k), psi(i, j, k + 1), psi(i, j, k + 2));
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nZ Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac > 0.0 || frac < -1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: k,k+1" << psi(i, j, k) / (psi(i, j, k + 1) - psi(i, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j, k - 1) << "\t" << psi(i, j, k) << "\t" << psi(i, j, k + 1) << "\t" << psi(i, j, k + 2) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            
                            if(idata.type_[0] == 0 || idata.type_[0] == 1)
                            {
                                distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            }
                            else 
                            {
                                distance = fabs(frac - idata.frac_[0]);
                            }
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;
                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 2; // 2 for z..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k + 1, psi, dx[2], dx, prob_lo);
                                idata.psix_[i_] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            else
                            {
                                for(int j_ = i_ ; j_ > 0 ; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];

                                }
                                
                                idata.type_[0] = 2; // 2 for z..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k + 1, psi, dx[2], dx, prob_lo);
                                idata.psix_[0] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[0] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[0] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[0] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            i_++;
                        }
                    }

                    idata.cellid_ = cell;
                    idata.n_intercepts = i_;

                    //! 31/12/2023
                    //! Regularization of the curvaure
                    if (do_curvature_regularization)
                        RegularizeCurvature(idata, dx);

                    //! ghost.singular_check = 1: nothing of what the memory held before (InterceptData.H)
                    if (clear_fit_values) idata.clearFitValues();
                }
            }
        });
        amrex::ParallelDescriptor::ReduceIntSum(N_Intercept);
    }

    BL_PROFILE_VAR_STOP(bl_gci_icpt);
    INCFSI_PROF_SYNC("SYNC_GCI_intercepts");
    {
        BL_PROFILE("GCI_intercepts_exchange");
        PMaskBC(lev);
    }

    BL_PROFILE_VAR_NS("GCI_label_work", bl_gci_work);
    BL_PROFILE_VAR_NS("GCI_label_exchange", bl_gci_exch);
    std::vector<amrex::Box> layer_boxes;
    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi) layer_boxes.push_back(mfi.validbox());
    std::vector<std::vector<amrex::IntVect>> layer_cells;
    for (int outer = 0; outer < LAYERS; outer++)
    {
        BL_PROFILE_VAR_START(bl_gci_work);
        //! layer 0: the cells inside the interface (PMask 0) next to a cut cell; layer n: next to a cell of layer n - 1
        KernelFlag bad;
        cellLists(layer_boxes, [&](int b)
        {
            return LayerMark{PMask[lev].atLocalIdx(b).array(), PMaskTemp[lev].atLocalIdx(b).const_array(), outer, bad.ptr()};
        }, layer_cells);
        if (bad.raised())
        {
            amrex::PrintToFile("log") << "\n Detected a problem with PMask \n"
                           << "PMasks assigned one and zero are neighbors\n";
            exit(1);
        }
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            Index_Additional_Layers_LD[lev][mfi][outer].swap(layer_cells[mfi.LocalIndex()]);
        }

        amrex::iMultiFab::Copy(PMaskTemp[lev], PMask[lev], 0, 0, 1, 0);
        BL_PROFILE_VAR_STOP(bl_gci_work);
        INCFSI_PROF_SYNC("SYNC_GCI_label");
        BL_PROFILE_VAR_START(bl_gci_exch);
        PMaskBC(lev);
        BL_PROFILE_VAR_STOP(bl_gci_exch);
    }

    /// UMask
    UMask[lev].setVal(1);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(UMask[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.tilebox();
        amrex::Array4<int> const &umask = UMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i - 1, j, k) != 1)
            {
                umask(i, j, k) = 0;
            }
        });
    }
    UMask[lev].FillBoundary();

    /// VMask
    VMask[lev].setVal(1);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(VMask[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.tilebox();
        amrex::Array4<int> const &vmask = VMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i, j - 1, k) != 1)
            {
                vmask(i, j, k) = 0;
            }
        });
    }
    VMask[lev].FillBoundary();

    /// VMask
    WMask[lev].setVal(1);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(WMask[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.tilebox();
        amrex::Array4<int> const &wmask = WMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i, j, k - 1) != 1)
            {
                wmask(i, j, k) = 0;
            }
        });
    }
    WMask[lev].FillBoundary();
}

void incFSI::SetInterfacePressureVel(int lev)
{
    BL_PROFILE("incFSI::SetInterfacePressureVel()");
    amrex::Real mu_ = 1.0;
    int p = 0;
    for (auto &&solid : interfaces[lev])
    {
        bool is_bubble = false;
        if (solid->isAdvectLS())
        {
            //! check if the interface name contains bubble
            is_bubble = solid->name().find("bubble") != std::string::npos;
            if (is_bubble)
            {
                P_interface[p] = P_interface0[p] * pow((solid->Volume_0() / solid->Volume()), Polytropic_Index);
            }
            else
            {
                // P_interface[p] = P_interface0[p];
                P_interface[p] = P_interface0[p] * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * Time));
            }
        }
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            auto &icpt_data = solid->getInterceptData()[mfi];

            for (auto &&idt : icpt_data)
            {
                for (int ni = 0; ni < idt.n_intercepts; ni++)
                {
                    idt.P[ni] = P_interface[p] + SIGMA * idt.kappa_[ni] + mu_ * idt.norm_shear_[ni];
                }
            }
        }
        p++;
    }
}

// using ghostPressure, CLS and LS class
//! Cut-cell fit cache per geometry (ghost.cut_fit_cache):
//!   0  none: every pass assembles, factors and solves the velocity and pressure fits of every cut cell;
//!   1  weights (A5/A6, the default from 2026-10-07 to R1-3b): the first pass also computes the weights of the solution
//!      on the data, later passes apply them (200-step check at np 32 against 0: 6.0e-12, iterations identical);
//!   2  factors (R1-3b, default since patch 0014): the first pass keeps the factorizations, later passes repeat only the
//!      solve. Every pass gives the same numbers as 0, bit for bit; about half the memory of 1 (docs/r1-3-cut-cell-fits.md).
//!   3  reduced form (docs/r3-cut-cell-poly.md): the same least-squares fits solved as small fixed-size problems; 2-3 KB
//!      kept per cut cell, a pass is a sum over the stencil, every rank does its own cells (ghost.cut_fit_distribute and
//!      cut_fit_remote are not used). Results differ from 0 and 2 at round-off.
//! ghost.cut_fit_cache_verify = 1 also recomputes the direct fit on cached passes (1 and 2) and logs the max difference
static void cutFitCacheParams(int &on, int &verify)
{
    static int c_on = -1, c_verify = 0;
    if (c_on == -1)
    {
        c_on = 2;
        amrex::ParmParse ppg("ghost");
        ppg.query("cut_fit_cache", c_on);
        ppg.query("cut_fit_cache_verify", c_verify);
        if (c_on < 0 || c_on > 3) amrex::Abort("ghost.cut_fit_cache must be 0, 1, 2 or 3");
    }
    on = c_on;
    verify = c_verify;
}

//! log line of a cut-cell fit cache (counters summed / verify maximum over ranks), then reset the counters
template <class G>
static void cutFitCacheLog(G &g, const char *what, bool write)
{
    int on = 0, verify = 0;
    cutFitCacheParams(on, verify);
    if (!on) return;
    long nc = g.cut_fit_cached_, nn = g.cut_fit_computed_;
    double vm = g.cut_fit_verify_max_;
    g.cut_fit_cached_ = g.cut_fit_computed_ = 0;
    g.cut_fit_verify_max_ = 0.0;
    if (!write) return;
    amrex::ParallelDescriptor::ReduceLongSum(nc);
    amrex::ParallelDescriptor::ReduceLongSum(nn);
    if (verify) amrex::ParallelDescriptor::ReduceRealMax(vm);
    // amrex::PrintToFile("log") << "cut fit cache " << what << ": " << nc << " cached, " << nn << " computed";
    // if (verify) amrex::PrintToFile("log") << ", max |cached - direct| " << vm;
    // amrex::PrintToFile("log") << "\n";
}

//! Coverage mask of the level's grids (see incFSI.H): cover(iv) = 1 exactly when some box of grids[lev] contains iv,
//! i.e. grids[lev].contains(iv), set from the intersections of each fab box (valid + ghost cells) with grids[lev].
const amrex::iMultiFab *incFSI::gridCover(int lev, bool always)
{
    static int on = -1;
    if (on == -1)
    {
        on = 1;
        amrex::ParmParse ppg("ghost");
        ppg.query("grid_cover", on);
    }
    if (!on && !always) return nullptr;
    if (static_cast<int>(grid_cover_.size()) <= lev)
    {
        grid_cover_.resize(lev + 1);
        grid_cover_ba_.resize(lev + 1);
    }
    auto &cov = grid_cover_[lev];
    if (cov && cov->boxArray() == PMask[lev].boxArray() && cov->DistributionMap() == PMask[lev].DistributionMap()
        && cov->nGrowVect() == PMask[lev].nGrowVect() && grid_cover_ba_[lev] == grids[lev])
    {
        return cov.get();
    }
    BL_PROFILE("incFSI::gridCover()_build");
    cov = std::make_unique<amrex::iMultiFab>(PMask[lev].boxArray(), PMask[lev].DistributionMap(), 1, PMask[lev].nGrowVect());
    grid_cover_ba_[lev] = grids[lev];
    std::vector<std::pair<int, amrex::Box>> isects;
    for (amrex::MFIter mfi(*cov); mfi.isValid(); ++mfi)
    {
        amrex::Array4<int> const &c = cov->array(mfi);
        const amrex::Box &fbx = (*cov)[mfi].box();
        threadBoxFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { c(i, j, k) = 0; });
        grids[lev].intersections(fbx, isects);
        for (const auto &is : isects) threadBoxFor(is.second, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { c(i, j, k) = 1; });
    }
    return cov.get();
}

//! ghost.cut_fit_distribute = 1: the A5/A6 weights of a new geometry are computed on all ranks (distributeCutFitWeights);
//! ghost.cut_fit_distribute_verify = 1 also recomputes them on the owner and logs the max difference
static int cutFitRemote()
{
    //! ghost.cut_fit_remote (default 1): with the distribution, helpers keep the weights and evaluate the fits each pass
    //! (exact: the same products on the same data); 0 ships the weights to the owners. With factors
    //! (ghost.cut_fit_cache = 2) the helpers always keep them: there is no shipping path for factors.
    static int r = -1;
    if (r == -1)
    {
        r = 1;
        amrex::ParmParse ppg("ghost");
        ppg.query("cut_fit_remote", r);
        int on = 0, verify = 0;
        cutFitCacheParams(on, verify);
        if (on == 2 && r == 0)
        {
            amrex::Print() << "ghost.cut_fit_remote = 0 ignored: with ghost.cut_fit_cache = 2 the helper ranks keep the factors\n";
            r = 1;
        }
    }
    return r;
}

static void cutFitDistributeParams(int &on, int &verify)
{
    static int c_on = -1, c_verify = 0;
    if (c_on == -1)
    {
        //! default on with more than one rank since 2026-10-08 (200-step check at np 32, docs/design_cut_fit_distribute.md);
        //! off on one rank, where it only adds overhead. ghost.cut_fit_distribute = 0 restores the owner-side first pass
        c_on = (amrex::ParallelDescriptor::NProcs() > 1) ? 1 : 0;
        amrex::ParmParse ppg("ghost");
        ppg.query("cut_fit_distribute", c_on);
        ppg.query("cut_fit_distribute_verify", c_verify);
    }
    on = c_on;
    verify = c_verify;
}

//! Distributed computation of the A5/A6 cut-cell fit weights of a new geometry (docs/design_cut_fit_distribute.md).
//!
//! The weights of the shear-free velocity fit and of the constrained pressure fit depend only on their matrices: the
//! offsets of the stencil cells (pmask == 1, in grids), the intercepts (type_, frac_) and, for the velocity, the level
//! set gradient at the intercepts (psix_, psiy_, psiz_); never on velocities or pressures. The owner records the
//! stencil of every new cut cell (velocity and pressure select the same cells, so p_pts = vel_pts) and describes it
//! by the cell index, the intercept data (exact doubles) and the inclusion pattern over cell +- stencil_. The tasks of
//! all ranks are cut into nprocs contiguous pieces of equal cost and sent to helper ranks (MPI_Alltoallv). A helper
//! rebuilds the cut cell on a local label box with zero fields and runs the unchanged code (fillGhostVelocity,
//! setInterfaceData + fillGhostAndComputeWeights), so it computes the owner's weights. The weights (velocity 3N x 26,
//! pressure (p + N) x 10, Interpolation_weights) return to the owners; every pass, including the first, then uses them.
//! R1-3b (ghost.cut_fit_cache = 2): the helper keeps the factorizations instead (CutRemoteEntry::vf, pf) and only the
//! Interpolation_weights return; every pass, including the first, is then solved by the helper (remoteEvalCutFits).
long incFSI::distributeCutFitWeights(int lev, bool verify)
{
    BL_PROFILE("incFSI::distributeCutFitWeights()");
    const int r = stencil_;
    const int w = 2 * r + 1;
    const int W3 = w * w * w;
    const int NW = (W3 + 31) / 32;            //! 32-bit words of a pattern
    const int TD = 36 + NW;                   //! doubles per task (layout below)
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();
    const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
    const int nprocs = amrex::ParallelDescriptor::NProcs();
    if (ghost_U.porder() != 3) return 0;

    //! 1. own tasks: every cut cell not yet handled; task = [i, j, k, solid, want_p, n_intercepts, type_[6], frac_[6],
    //!    psix_[6], psiy_[6], psiz_[6], pattern[NW]] (integers are exact in doubles)
    struct Ref
    {
        InterceptData *idt;
        int N, solid;
        bool want_p;
        amrex::Array4<int const> pmask;
        amrex::Array4<amrex::Real> vel, p;
        amrex::Box vbx;
    };
    std::vector<double> task;
    std::vector<Ref> refs;
    std::vector<long> cost;
    const amrex::iMultiFab *gcov = gridCover(lev);
    //! Round 3, OpenMP step 2 (docs/r3-openmp.md, section 9.6): the new cut cells are listed in the order of the one loop
    //! (interfaces, boxes, cells); their stencil searches run on threads (each writes only its own InterceptData), the
    //! tasks are chosen in the list's order, and their descriptions are written on threads, each into its own TD doubles
    const int nthreads = prepareFitThreads();
    struct NewCell
    {
        InterceptData *idt;
        int solid;
        bool want_p;
        amrex::Array4<int const> pmask, cv;
        amrex::Array4<amrex::Real> vel, p;
        amrex::Box vbx;
    };
    std::vector<NewCell> cells;
    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        const bool want_p = (p_int_bc[nsolid] == amrex::LinOpBCType::Dirichlet);
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            NewCell c;
            c.solid = nsolid;
            c.want_p = want_p;
            c.pmask = PMask[lev].const_array(mfi);
            if (gcov) c.cv = gcov->const_array(mfi);
            c.vel = U[lev].array(mfi);
            c.p = Pressure[lev].array(mfi);
            c.vbx = (mfi.index() < static_cast<int>(grids[lev].size()) &&
                     grids[lev][mfi.index()] == mfi.validbox()) ? mfi.validbox() : amrex::Box();
            for (auto &&idt : solid->getInterceptData()[mfi])
            {
                if (idt.cut_dist) continue;
                idt.cut_dist = 1;
                c.idt = &idt;
                cells.push_back(c);
            }
        }
        nsolid++;
    }
    const long ncells = static_cast<long>(cells.size());
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && ncells > 1)
#endif
    {
        ghostVelocity &gU = ghostUOf(amrex::OpenMP::get_thread_num());
#ifdef AMREX_USE_OMP
#pragma omp for schedule(dynamic, 8)
#endif
        for (long n = 0; n < ncells; n++)
        {
            const NewCell &c = cells[n];
            InterceptData &idt = *c.idt;
            //! the owner's own stencil search records idt.vel_pts (the A6 recording); the pressure fit selects
            //! the same cells in the same order (pmask == 1, in grids), so its search is skipped as well
            gU.setInterfaceData(idt, c.pmask, c.vel, grids[lev], dx, prob_lo, c.vbx, gcov ? &c.cv : nullptr);
            if (idt.p_pts.empty()) idt.p_pts = idt.vel_pts;
        }
    }
    for (const NewCell &c : cells)
    {
        const int N = static_cast<int>(c.idt->vel_pts.size());
        //! fillGhostVelocity / fillGhostAndComputeWeights reach the cached 3rd-order fits only for N >= 10
        if (N < 10 || c.idt->vel_fit_rows == 3 * N) continue;
        refs.push_back({c.idt, N, c.solid, c.want_p, c.pmask, c.vel, c.p, c.vbx});
        cost.push_back(N + c.idt->n_intercepts);
    }
    const long ntasks = static_cast<long>(refs.size());
    task.assign(static_cast<size_t>(ntasks) * TD, 0.0);
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && ntasks > 1)
#endif
    {
        std::vector<uint32_t> bits(NW);
#ifdef AMREX_USE_OMP
#pragma omp for schedule(static)
#endif
        for (long n = 0; n < ntasks; n++)
        {
            const InterceptData &idt = *refs[n].idt;
            std::fill(bits.begin(), bits.end(), 0u);
            for (const auto &q : idt.vel_pts)
            {
                const amrex::IntVect d = q - idt.cellid_ + amrex::IntVect(r);
                AMREX_ALWAYS_ASSERT(d.min() >= 0 && d.max() < w);
                const int t = (d[2] * w + d[1]) * w + d[0];
                bits[t / 32] |= (1u << (t % 32));
            }
            double *T = &task[static_cast<size_t>(n) * TD];
            for (int c = 0; c < 3; c++) T[c] = idt.cellid_[c];
            T[3] = refs[n].solid;
            T[4] = refs[n].want_p ? 1.0 : 0.0;
            T[5] = idt.n_intercepts;
            for (int q = 0; q < 6; q++)
            {
                T[6 + q] = idt.type_[q];
                T[12 + q] = idt.frac_[q];
                T[18 + q] = idt.psix_[q];
                T[24 + q] = idt.psiy_[q];
                T[30 + q] = idt.psiz_[q];
            }
            for (int q = 0; q < NW; q++) T[36 + q] = static_cast<double>(bits[q]);
        }
    }

    //! 2. balanced contiguous partition of the global task list
    long mycost = 0;
    for (long c : cost) mycost += c;
    long offset = 0, total = mycost;
    MPI_Exscan(&mycost, &offset, 1, MPI_LONG, MPI_SUM, comm);
    if (amrex::ParallelDescriptor::MyProc() == 0) offset = 0;
    amrex::ParallelDescriptor::ReduceLongSum(total);
    if (total == 0) return 0;
    std::vector<int> helper(refs.size());
    std::vector<int> scount(nprocs, 0), sdispl(nprocs, 0), rcount(nprocs, 0), rdispl(nprocs, 0);
    {
        long pre = offset;
        for (size_t t = 0; t < refs.size(); t++)
        {
            const double mid = static_cast<double>(pre) + 0.5 * static_cast<double>(cost[t]);
            int h = static_cast<int>(mid * nprocs / static_cast<double>(total));
            helper[t] = std::max(0, std::min(nprocs - 1, h));
            scount[helper[t]] += TD;
            pre += cost[t];
        }
    }
    MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, comm);
    int stot = 0, rtot = 0;
    for (int q = 0; q < nprocs; q++) { sdispl[q] = stot; stot += scount[q]; rdispl[q] = rtot; rtot += rcount[q]; }
    std::vector<double> rtask(std::max(rtot, 1));
    MPI_Alltoallv(task.data(), scount.data(), sdispl.data(), MPI_DOUBLE, rtask.data(), rcount.data(), rdispl.data(), MPI_DOUBLE, comm);

    //! 3. helper: weights of the received tasks, in arrival order: [vel 3N x 26; (p + N) x 10; Interpolation_weights]
    //!    remote mode: the vel and p weights stay in cut_remote_store_ (slot = arrival index per source), only the
    //!    Interpolation_weights (used in the Poisson matrix) go back
    //!    ghost.singular_check = 1: before each task's numbers, which of its two quadratic fits can be solved (1 velocity,
    //!    2 pressure). The owner fits a cell itself, in every pass, where a fit cannot (fillGhostVelocityChecked); the
    //!    buffers keep the size they would have, so that every place in them is known beforehand
    const bool remote = cutFitRemote() != 0;
    const bool checked = ghost_U.singularCheck();
    {
        const long epoch = (static_cast<int>(geom_epoch_.size()) > lev) ? geom_epoch_[lev] : 0;
        if (remote && (cut_remote_epoch_ != epoch || cut_remote_lev_ != lev || static_cast<int>(cut_remote_store_.size()) != nprocs))
        {
            cut_remote_store_.assign(nprocs, {});
            cut_remote_next_.assign(nprocs, 0);
            cut_remote_epoch_ = epoch;
            cut_remote_lev_ = lev;
        }
    }
    std::vector<double> rw;
    std::vector<int> wcount_out(nprocs, 0);
    long n_helped = 0;
    if (rtot > 0)
    {
        BL_PROFILE("incFSI::distributeCutFitWeights()_compute");
        int cache_mode = 0, cache_verify = 0;
        cutFitCacheParams(cache_mode, cache_verify);
        //! Round 3 (docs/r3-openmp.md, section 9.6): the received tasks are shared among the threads. What a task returns
        //! has a size known from its description, so its place in rw, and its slot in cut_remote_store_, are set before
        //! the threaded loop: the same buffers as one loop over the tasks. Each thread has fit objects and label and value
        //! boxes of its own (made here, outside the threaded region: the constructors read the inputs).
        struct Task { int src, slot; const double *T; int cnt; size_t o, nw; };
        std::vector<Task> tasks;
        size_t nrw = 0;
        for (int src = 0; src < nprocs; src++)
        {
            const int nt = rcount[src] / TD;
            const int slot0 = remote ? static_cast<int>(cut_remote_store_[src].size()) : 0;
            if (remote) cut_remote_store_[src].resize(slot0 + nt);
            for (int t = 0; t < nt; t++)
            {
                Task k;
                k.src = src;
                k.slot = slot0 + t;
                k.T = &rtask[rdispl[src] + static_cast<size_t>(t) * TD];
                k.cnt = 0;
                for (int q = 0; q < NW; q++)
                {
                    for (uint32_t v = static_cast<uint32_t>(k.T[36 + q]); v; v &= v - 1) k.cnt++;
                }
                const size_t np = static_cast<size_t>(k.T[5]) + k.cnt;
                k.nw = remote ? 0 : static_cast<size_t>(3 * k.cnt) * 26;
                if (k.T[4] != 0.0) k.nw += (remote ? 0 : np * 10) + np;
                if (checked) k.nw += 1;
                k.o = nrw;
                nrw += k.nw;
                wcount_out[src] += static_cast<int>(k.nw);
                tasks.push_back(k);
            }
        }
        rw.resize(nrw);
        const long nt_all = static_cast<long>(tasks.size());
        n_helped = nt_all;
        struct Scratch { ghostVelocity gv; ghostPressure gp; amrex::IArrayBox lab; amrex::FArrayBox fv, fp; };
        std::vector<std::unique_ptr<Scratch>> scratch(nthreads);
        for (auto &sc : scratch)
        {
            sc = std::make_unique<Scratch>();
            sc->gv.setCutFitCache(cache_mode, 0);   //! 1: the helper computes weights; 2 (R1-3b): it keeps the factors
            sc->gp.setCutFitCache(cache_mode, 0);
            sc->gp.setInterfaceBCType(amrex::LinOpBCType::Dirichlet);
        }
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nt_all > 1)
#endif
        {
            Scratch &sc = *scratch[amrex::OpenMP::get_thread_num()];
            ghostVelocity &gv = sc.gv;
            ghostPressure &gp = sc.gp;
            amrex::BoxArray noba;   //! never queried: every stencil cell lies in the label box (vbx)
#ifdef AMREX_USE_OMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long n = 0; n < nt_all; n++)
            {
                const Task &k = tasks[n];
                const double *T = k.T;
                InterceptData s{};
                s.cellid_ = amrex::IntVect(static_cast<int>(T[0]), static_cast<int>(T[1]), static_cast<int>(T[2]));
                const bool want_p = T[4] != 0.0;
                s.n_intercepts = static_cast<int>(T[5]);
                for (int q = 0; q < 6; q++)
                {
                    s.type_[q] = static_cast<int>(T[6 + q]);
                    s.frac_[q] = T[12 + q];
                    s.psix_[q] = T[18 + q];
                    s.psiy_[q] = T[24 + q];
                    s.psiz_[q] = T[30 + q];
                }
                amrex::Box bx(s.cellid_, s.cellid_);
                bx.grow(r);
                sc.lab.resize(bx, 1);   //! the same size every time: the memory is kept
                sc.fv.resize(bx, 3);
                sc.fp.resize(bx, 1);
                sc.lab.setVal<amrex::RunOn::Host>(0);
                sc.fv.setVal<amrex::RunOn::Host>(0.0);
                sc.fp.setVal<amrex::RunOn::Host>(0.0);
                amrex::Array4<int> const &la = sc.lab.array();
                for (int tt = 0; tt < W3; tt++)
                {
                    if (static_cast<uint32_t>(T[36 + tt / 32]) & (1u << (tt % 32)))
                    {
                        const int i = tt % w, j = (tt / w) % w, kk = tt / (w * w);
                        la(s.cellid_[0] - r + i, s.cellid_[1] - r + j, s.cellid_[2] - r + kk) = 1;
                    }
                }
                const int cnt = k.cnt;
                double *out = rw.data() + k.o;
                gv.fillGhostVelocity(s, sc.lab.const_array(), sc.fv.array(), noba, dx, prob_lo, Mu, bx);
                const bool v_solved = s.vel_fit_rows == 3 * cnt;
                AMREX_ALWAYS_ASSERT(static_cast<int>(s.vel_pts.size()) == cnt && (v_solved || checked));
                double *solved = checked ? out++ : nullptr;
                if (solved) *solved = v_solved ? 1.0 : 0.0;
                if (!remote) out = v_solved ? std::copy(s.vel_fit_w.begin(), s.vel_fit_w.end(), out)
                                            : std::fill_n(out, static_cast<size_t>(3 * cnt) * 26, 0.0);
                if (want_p)
                {
                    gp.setInterfaceData(s, sc.lab.const_array(), sc.fp.array(), noba, dx, prob_lo, bx);
                    s.Interpolation_weights.resize(gp.getNTotal());
                    gp.fillGhostAndComputeWeights(sc.fp.array(), s);
                    const int np = s.n_intercepts + cnt;
                    const bool p_solved = s.p_fit_rows == np;
                    AMREX_ALWAYS_ASSERT((p_solved || checked) && static_cast<int>(s.Interpolation_weights.size()) == np);
                    if (solved && p_solved) *solved += 2.0;
                    if (!remote) out = p_solved ? std::copy(s.p_fit_w.begin(), s.p_fit_w.end(), out)
                                                : std::fill_n(out, static_cast<size_t>(np) * 10, 0.0);
                    out = std::copy(s.Interpolation_weights.begin(), s.Interpolation_weights.end(), out);
                }
                AMREX_ALWAYS_ASSERT(out == rw.data() + k.o + k.nw);
                if (remote)
                {
                    CutRemoteEntry e;
                    e.nv = 3 * cnt;
                    e.vw = std::move(s.vel_fit_w);
                    e.vf = std::move(s.vel_fac);    //! R1-3b: the factors (empty with weights)
                    if (want_p) { e.np = s.n_intercepts + cnt; e.pw = std::move(s.p_fit_w); e.pf = std::move(s.p_fac); }
                    cut_remote_store_[k.src][k.slot] = std::move(e);
                }
            }
        }
    }

    //! 4. weights back to the owners
    std::vector<int> wcount_in(nprocs, 0), wdo(nprocs, 0), wdi(nprocs, 0);
    MPI_Alltoall(wcount_out.data(), 1, MPI_INT, wcount_in.data(), 1, MPI_INT, comm);
    int wo = 0, wi = 0;
    for (int q = 0; q < nprocs; q++) { wdo[q] = wo; wo += wcount_out[q]; wdi[q] = wi; wi += wcount_in[q]; }
    std::vector<double> win(std::max(wi, 1));
    MPI_Alltoallv(rw.data(), wcount_out.data(), wdo.data(), MPI_DOUBLE, win.data(), wcount_in.data(), wdi.data(), MPI_DOUBLE, comm);

    //! 5. owner: store; tasks to one helper are contiguous and come back in the order sent
    double vmax = 0.0;
    {
        std::vector<int> pos(wdi);
        for (size_t t = 0; t < refs.size(); t++)
        {
            const Ref &rf = refs[t];
            InterceptData &idt = *rf.idt;
            const int h = helper[t];
            const int N = rf.N, np = idt.n_intercepts + N;
            const int nv = 3 * N * 26;
            const int solved = checked ? static_cast<int>(win[pos[h]++]) : 3;
            const bool v_solved = (solved & 1) != 0, p_solved = (solved & 2) != 0;
            if (v_solved) idt.vel_fit_rows = 3 * N;
            if (remote)
            {
                idt.vel_remote = v_solved ? 1 : 0;
                idt.remote_rank = h;
                idt.remote_slot = cut_remote_next_[h]++;
            }
            else
            {
                idt.vel_fit_w.assign(win.begin() + pos[h], win.begin() + pos[h] + nv);
                pos[h] += nv;
            }
            if (rf.want_p)
            {
                if (remote)
                {
                    idt.p_remote = p_solved ? 1 : 0;
                }
                else
                {
                    idt.p_fit_w.assign(win.begin() + pos[h], win.begin() + pos[h] + np * 10);
                    pos[h] += np * 10;
                }
                idt.Interpolation_weights.assign(win.begin() + pos[h], win.begin() + pos[h] + np);
                pos[h] += np;
                if (p_solved) idt.p_fit_rows = np;
            }
            if (verify && v_solved && (p_solved || !rf.want_p))
            {
                //! owner's own computation on the real arrays (the cell values it writes are restored)
                InterceptData o = idt;
                o.vel_fit_w.clear(); o.p_fit_w.clear(); o.vel_pts.clear(); o.p_pts.clear();
                o.vel_fit_rows = o.p_fit_rows = -1;
                ghostVelocity gv;
                gv.setCutFitCache(1, 0);
                amrex::Real c[3];
                for (int q = 0; q < 3; q++) c[q] = rf.vel(idt.cellid_, q);
                gv.fillGhostVelocity(o, rf.pmask, rf.vel, grids[lev], dx, prob_lo, Mu, rf.vbx);
                for (int q = 0; q < 3; q++) rf.vel(idt.cellid_, q) = c[q];
                AMREX_ALWAYS_ASSERT(o.vel_pts == idt.vel_pts && (remote || o.vel_fit_w.size() == idt.vel_fit_w.size()));
                if (!remote)
                    for (size_t q = 0; q < o.vel_fit_w.size(); q++) vmax = std::max(vmax, std::abs(o.vel_fit_w[q] - idt.vel_fit_w[q]));
                if (rf.want_p)
                {
                    ghostPressure gp;
                    gp.setCutFitCache(1, 0);
                    gp.setInterfaceBCType(p_int_bc[rf.solid]);
                    const amrex::Real c0 = rf.p(idt.cellid_);
                    gp.setInterfaceData(o, rf.pmask, rf.p, grids[lev], dx, prob_lo, rf.vbx);
                    o.Interpolation_weights.assign(gp.getNTotal(), 0.0);
                    gp.fillGhostAndComputeWeights(rf.p, o);
                    rf.p(idt.cellid_) = c0;
                    AMREX_ALWAYS_ASSERT(o.p_pts == idt.vel_pts && (remote || o.p_fit_w.size() == idt.p_fit_w.size()) &&
                                        o.Interpolation_weights.size() == idt.Interpolation_weights.size());
                    if (!remote)
                        for (size_t q = 0; q < o.p_fit_w.size(); q++) vmax = std::max(vmax, std::abs(o.p_fit_w[q] - idt.p_fit_w[q]));
                    for (size_t q = 0; q < o.Interpolation_weights.size(); q++)
                        vmax = std::max(vmax, std::abs(o.Interpolation_weights[q] - idt.Interpolation_weights[q]));
                }
            }
        }
    }
    long nmax = n_helped, nsum = n_helped, nown = static_cast<long>(refs.size());
    amrex::ParallelDescriptor::ReduceLongMax(nmax);
    amrex::ParallelDescriptor::ReduceLongSum(nsum);
    amrex::ParallelDescriptor::ReduceLongMax(nown);
    if (verify) amrex::ParallelDescriptor::ReduceRealMax(vmax);
    if (WriteLogNow)
    {
        // amrex::PrintToFile("log") << "cut fit distribute: " << nsum << " cut cells, max " << nmax << " per helper (max "
                                  // << nown << " per owner)";
        // if (verify) amrex::PrintToFile("log") << ", max |w_distributed - w_owner| " << vmax;
        // amrex::PrintToFile("log") << "\n";
    }
    return nsum;
}

//! ghost.cut_fit_remote: evaluation of the remote cut-cell fits of this pass (which = 0: velocity, 1: pressure).
//! Owners build the right-hand sides exactly as the cached paths do (cachedFitRhs) and send them to the helper ranks
//! that hold the weights; the helpers compute Wm^T rhs with the same Eigen expression as the cached paths and return
//! the solution coefficients, which the cached paths then use (InterceptData::vel_sol, p_sol). The loops that follow
//! write only cut-cell values, which are not in any stencil, so evaluating all right-hand sides first is equivalent.
void incFSI::remoteEvalCutFits(int lev, int which)
{
    BL_PROFILE("incFSI::remoteEvalCutFits()");
    const int nprocs = amrex::ParallelDescriptor::NProcs();
    const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();
    const int ncoef = (which == 0) ? 26 : 10;

    //! owner: [slot, n, rhs(n)] per remote fit, grouped by helper rank. Round 3 (docs/r3-openmp.md, section 9.6): the size
    //! of a right-hand side is known from the fit (vel_fit_rows, p_fit_rows), so every fit's place in the send buffer is
    //! set first, in the order of the one loop (interfaces, boxes, cells), and the threads fill the places
    struct Rhs
    {
        InterceptData *idt;
        int solid;
        size_t o;                       //! place in the send buffer (first relative to its helper's part)
        amrex::Array4<int const> pmask, cv;
        amrex::Array4<amrex::Real> f;   //! U or Pressure
        amrex::Box vbx;
    };
    std::vector<Rhs> items;
    std::vector<std::vector<InterceptData *>> who(nprocs);
    std::vector<int> sc(nprocs, 0), sd(nprocs), rc(nprocs), rd(nprocs);
    const amrex::iMultiFab *gcov = gridCover(lev);
    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            Rhs it;
            it.solid = nsolid;
            it.pmask = PMask[lev].const_array(mfi);
            if (gcov) it.cv = gcov->const_array(mfi);
            it.f = (which == 0) ? U[lev].array(mfi) : Pressure[lev].array(mfi);
            it.vbx = (mfi.index() < static_cast<int>(grids[lev].size()) &&
                      grids[lev][mfi.index()] == mfi.validbox()) ? mfi.validbox() : amrex::Box();
            for (auto &&idt : solid->getInterceptData()[mfi])
            {
                if (!(which == 0 ? idt.vel_remote : idt.p_remote)) continue;
                it.idt = &idt;
                it.o = static_cast<size_t>(sc[idt.remote_rank]);
                sc[idt.remote_rank] += 2 + (which == 0 ? idt.vel_fit_rows : idt.p_fit_rows);
                items.push_back(it);
                who[idt.remote_rank].push_back(&idt);
            }
        }
        nsolid++;
    }
    int stot = 0;
    for (int q = 0; q < nprocs; q++) { sd[q] = stot; stot += sc[q]; }
    std::vector<double> sbuf(std::max(stot, 1));
    const long nitems = static_cast<long>(items.size());
    const int nthreads = prepareFitThreads();
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nitems > 1)
#endif
    {
        const int tid = amrex::OpenMP::get_thread_num();
        ghostVelocity &gU = ghostUOf(tid);
        ghostPressure &gP = ghostPOf(tid);
        Eigen::VectorXd rhs;
#ifdef AMREX_USE_OMP
#pragma omp for schedule(static)
#endif
        for (long m = 0; m < nitems; m++)
        {
            const Rhs &it = items[m];
            InterceptData &idt = *it.idt;
            if (which == 0)
            {
                gU.cachedFitRhs(idt, it.pmask, it.f, grids[lev], dx, prob_lo, it.vbx, gcov ? &it.cv : nullptr, rhs);
            }
            else
            {
                gP.setInterfaceBCType(p_int_bc[it.solid]);
                gP.cachedFitRhs(idt, it.pmask, it.f, grids[lev], dx, prob_lo, it.vbx, gcov ? &it.cv : nullptr, rhs);
            }
            AMREX_ALWAYS_ASSERT(rhs.size() == (which == 0 ? idt.vel_fit_rows : idt.p_fit_rows));
            double *b = &sbuf[sd[idt.remote_rank] + it.o];
            b[0] = idt.remote_slot;
            b[1] = static_cast<double>(rhs.size());
            std::copy(rhs.data(), rhs.data() + rhs.size(), b + 2);
        }
    }
    MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm);
    int rtot = 0;
    for (int q = 0; q < nprocs; q++) { rd[q] = rtot; rtot += rc[q]; }
    std::vector<double> rbuf(std::max(rtot, 1));
    MPI_Alltoallv(sbuf.data(), sc.data(), sd.data(), MPI_DOUBLE, rbuf.data(), rc.data(), rd.data(), MPI_DOUBLE, comm);

    //! helper: solution coefficients, in the order received
    std::vector<int> oc(nprocs, 0), od(nprocs), ic(nprocs), id(nprocs);
    std::vector<double> obuf;
    {
        BL_PROFILE("incFSI::remoteEvalCutFits()_compute");
        //! Round 3 (docs/r3-openmp.md, section 9.6): each record gives ncoef numbers, so its place in obuf is its number in
        //! the order received; the records are shared among the threads (each solves with its own fit's factors)
        struct Rec { int src, slot, n, k; };
        std::vector<Rec> recs;
        for (int src = 0; src < nprocs; src++)
        {
            od[src] = ncoef * static_cast<int>(recs.size());
            int k = rd[src];
            const int kend = rd[src] + rc[src];
            while (k < kend)
            {
                const int slot = static_cast<int>(rbuf[k]);
                const int n = static_cast<int>(rbuf[k + 1]);
                k += 2;
                recs.push_back({src, slot, n, k});
                k += n;
                oc[src] += ncoef;
            }
        }
        const long nrecs = static_cast<long>(recs.size());
        obuf.resize(static_cast<size_t>(ncoef) * nrecs);
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nrecs > 1)
#endif
        {
            Eigen::VectorXd v, sol;
#ifdef AMREX_USE_OMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long m = 0; m < nrecs; m++)
            {
                const int src = recs[m].src, slot = recs[m].slot, n = recs[m].n;
                AMREX_ALWAYS_ASSERT(src < static_cast<int>(cut_remote_store_.size()) &&
                                    slot < static_cast<int>(cut_remote_store_[src].size()));
                const CutRemoteEntry &e = cut_remote_store_[src][slot];
                v.resize(n);
                for (int q = 0; q < n; q++) v[q] = rbuf[recs[m].k + q];
                if (which == 0)
                {
                    AMREX_ALWAYS_ASSERT(n == e.nv);
                    if (e.vf)
                    {
                        sol = ghostVelocity::solveCutFitFactors(*e.vf, v);   //! R1-3b: the owner's first-pass solve
                    }
                    else
                    {
                        Eigen::Map<const Eigen::MatrixXd> Wm(e.vw.data(), n, 26);
                        sol = Wm.transpose() * v;                //! as shearFree_Vel_Third_Order: Wm^T bw
                    }
                }
                else
                {
                    AMREX_ALWAYS_ASSERT(n == e.np);
                    if (e.pf)
                    {
                        sol = ghostPressure::solveCutFitFactors(*e.pf, v.head(n));   //! R1-3b
                    }
                    else
                    {
                        Eigen::Map<const Eigen::MatrixXd> Wm(e.pw.data(), n, 10);
                        sol = Wm.transpose() * v.head(n);        //! as ghostPressure::CLS: Wm^T P_.head(nTotal)
                    }
                }
                std::copy(sol.data(), sol.data() + ncoef, obuf.data() + static_cast<size_t>(ncoef) * m);
            }
        }
    }
    MPI_Alltoall(oc.data(), 1, MPI_INT, ic.data(), 1, MPI_INT, comm);
    int itot = 0;
    for (int q = 0; q < nprocs; q++) { id[q] = itot; itot += ic[q]; }
    std::vector<double> ibuf(std::max(itot, 1));
    MPI_Alltoallv(obuf.data(), oc.data(), od.data(), MPI_DOUBLE, ibuf.data(), ic.data(), id.data(), MPI_DOUBLE, comm);

    //! owner: coefficients in the order sent
    for (int h = 0; h < nprocs; h++)
    {
        AMREX_ALWAYS_ASSERT(ic[h] == ncoef * static_cast<int>(who[h].size()));
        for (size_t t = 0; t < who[h].size(); t++)
        {
            const double *c = &ibuf[id[h] + ncoef * t];
            if (which == 0) who[h][t]->vel_sol.assign(c, c + ncoef);
            else who[h][t]->p_sol.assign(c, c + ncoef);
        }
    }
}

namespace
{
//! Round 3, OpenMP step 2: one box's arrays for the threaded cut-cell passes (FillInGhost, FillInVelocityComponents)
struct CutCellBox
{
    amrex::Array4<int const> pmask, cv;
    amrex::Array4<amrex::Real> f;   //! Pressure or U
    amrex::Box vbx;                 //! the valid box, if it is grids[lev]'s own box (cheap containment test), else empty
};

//! ghost.cut_fit_cache = 3: the values of the reduced fits that depend only on the stencil size, made once
const cutfit::Tables &cutFitTables(int r)
{
    static std::unique_ptr<cutfit::Tables> T;
    if (!T || T->r != r) T = std::make_unique<cutfit::Tables>(r);
    return *T;
}

//! offsets x and level-set gradients n of the crossings, 3 numbers each (3 * cutfit::MAXC)
void cutFitCrossings(const InterceptData &idt, double *x, double *n)
{
    for (int i = 0; i < 3 * cutfit::MAXC; i++) x[i] = n[i] = 0.0;
    for (int i = 0; i < std::min(idt.n_intercepts, cutfit::MAXC); i++)
    {
        x[3 * i + idt.type_[i]] = -idt.frac_[i];
        n[3 * i] = idt.psix_[i];
        n[3 * i + 1] = idt.psiy_[i];
        n[3 * i + 2] = idt.psiz_[i];
    }
}
} // namespace

//! the values of the reduced fits that depend on the stencil size only, for kernels; copied to the GPU at the first call
FitTables incFSI::fitTables()
{
    const cutfit::Tables &T = cutFitTables(stencil_);
    if (fit_basis_.size() != T.f.size())
    {
        fit_basis_.renew(T.f.size());
        std::copy(T.f.begin(), T.f.end(), fit_basis_.host());
        fit_basis_.upload();
        fit_moments_.renew(T.mom.size() + T.gram.size());
        std::copy(T.mom.begin(), T.mom.end(), fit_moments_.host());
        std::copy(T.gram.begin(), T.gram.end(), fit_moments_.host() + T.mom.size());
        fit_moments_.upload();
    }
    return FitTables{fit_basis_.device(), fit_moments_.device(), fit_moments_.device() + T.mom.size()};
}

//! Round 3, GPU step 4 (docs/r3-gpu-port.md, section 7): the cut cells of interface isolid with their fits in reduced form
//! (ghost.cut_fit_cache = 3), made at the first call for a geometry. The stencil of a cut cell is the one of
//! ghostVelocity::setInterfaceData: the cells with pmask 1 within +-stencil that the level's grids cover, in the same order.
//! mark, count, fill, all kernels: (1) every cell's stencil is read off the masks, one bit per block cell, and counted;
//! (2) a prefix sum gives each cell its place in the arrays; (3) the stencils are written and the fits computed.
CutFits &incFSI::cutFits(int lev, int isolid, bool want_p)
{
    if (static_cast<int>(cut_fits_.size()) <= lev) cut_fits_.resize(lev + 1);
    if (static_cast<int>(cut_fits_[lev].size()) <= isolid) cut_fits_[lev].resize(interfaces[lev].size());
    CutFits &F = cut_fits_[lev][isolid];
    auto &icpt = interfaces[lev][isolid]->getInterceptData();
    const long epoch = (static_cast<int>(geom_epoch_.size()) > lev) ? geom_epoch_[lev] : 0;
    std::size_t total = 0;
    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi) total += icpt[mfi].size();
    const int n = static_cast<int>(total);
    if (F.epoch == epoch && F.with_p == want_p && static_cast<int>(F.rec.size()) == n && (n == 0 || F.rec[0]->poly != 0)) return F;

    BL_PROFILE("incFSI::cutFits()_build");
    F.epoch = epoch;
    F.with_p = want_p;
    F.w_on_host = false;
    F.seen = 0;
    F.rec.clear();
    F.begin.renew(PMask[lev].local_size() + 1);
    F.begin[0] = 0;
    std::vector<int> box_of;
    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
    {
        for (auto &idt : icpt[mfi]) F.rec.push_back(&idt);
        box_of.resize(F.rec.size(), mfi.LocalIndex());
        F.begin[mfi.LocalIndex() + 1] = static_cast<int>(F.rec.size());
    }
    F.begin.upload();
    F.cell.renew(n);
    F.cross.renew(static_cast<std::size_t>(CutFits::NX) * n);
    cpuFor(n, [&](int q)
    {
        const InterceptData &idt = *F.rec[q];
        CutFitCell &c = F.cell[q];
        c.iv = idt.cellid_;
        c.box = box_of[q];
        c.m = idt.n_intercepts;
        c.N = c.ok = 0;
        c.c0 = c.x0 = c.w0 = 0;
        double *const x = F.cross.host() + static_cast<std::size_t>(CutFits::NX) * q;
        cutFitCrossings(idt, x, x + 3 * cutfit::MAXC);
    });
    //! the places that follow from the numbers of crossings (w0 lacks the stencils' sizes still)
    amrex::Long nx = 0, nw = 0;
    for (int q = 0; q < n; q++)
    {
        CutFitCell &c = F.cell[q];
        c.x0 = nx;
        c.w0 = nw;
        nx += 3 * cutfit::NB * (3 + c.m);
        nw += c.m;
    }
    F.cell.upload();
    F.cross.upload();
    makeCutFits(F, lev, nx, nw);

    //! what the CPU needs to know: the sizes, and which cells keep the direct fits
    F.cell.download();
    cpuFor(n, [&](int q)
    {
        const CutFitCell &c = F.cell[q];
        F.rec[q]->poly = c.ok ? 1 : -1;
#ifdef AMREX_USE_GPU
        F.rec[q]->poly_w = nullptr;   //! (weightsToHost sets it if the CPU needs the weights)
#else
        F.rec[q]->poly_w = (c.ok && want_p) ? F.w.device() + c.w0 : nullptr;
#endif
    });
    F.direct.clear();
    for (int q = 0; q < n; q++)
        if (!F.cell[q].ok) F.direct.push_back(q);
    return F;
}

//! the kernels of cutFits. nx, nm: numbers in F.X, and the sum of the cells' crossings
void incFSI::makeCutFits(CutFits &F, int lev, amrex::Long nx, amrex::Long nm)
{
    const int n = static_cast<int>(F.cell.size());
    const int r = stencil_, W3 = (2 * r + 1) * (2 * r + 1) * (2 * r + 1), NW = (W3 + 31) / 32;
    const FitTables T = fitTables();
    CutFitCell *const cell = F.cell.deviceForWriting();

    //! (1) which cells of the block belong to the stencil, and how many
    F.bits.renew(static_cast<std::size_t>(n) * NW);
    std::uint32_t *const bits = F.bits.deviceForWriting();
    {
        const auto pmask_all = PMask[lev].const_arrays();
        const auto cover_all = gridCover(lev, true)->const_arrays();
        threadForDynamic(n, 8, [=] AMREX_GPU_DEVICE(int q) noexcept
        {
            const amrex::IntVect c = cell[q].iv;
            const amrex::Array4<int const> pmask = pmask_all[cell[q].box], cover = cover_all[cell[q].box];
            std::uint32_t *b = bits + static_cast<std::size_t>(q) * NW;
            std::uint32_t word = 0u;   //! a word is written when it is full
            int t = 0, N = 0;
            for (int k = c[2] - r; k <= c[2] + r; k++)
                for (int j = c[1] - r; j <= c[1] + r; j++)
                    for (int i = c[0] - r; i <= c[0] + r; i++, t++)
                    {
                        if (pmask(i, j, k) == 1 && cover(i, j, k) != 0)
                        {
                            word |= 1u << (t & 31);
                            N++;
                        }
                        if ((t & 31) == 31) { b[t >> 5] = word; word = 0u; }
                    }
            if ((t & 31) != 0) b[t >> 5] = word;
            cell[q].N = N;
        });
    }

    //! (2) where each cell's numbers go
    const amrex::Long nc = amrex::Scan::PrefixSum<amrex::Long>(n,
        [=] AMREX_GPU_DEVICE(int q) -> amrex::Long { return cell[q].N; },
        [=] AMREX_GPU_DEVICE(int q, amrex::Long const &s) { cell[q].c0 = s; cell[q].w0 += s; },
        amrex::Scan::Type::exclusive);
    const bool want_p = F.with_p;
    F.stencil.renew(nc);
    F.X.renew(nx);
    F.w.renew(want_p ? nm + nc : 0);
    F.moments.renew(static_cast<std::size_t>(CutFits::NM) * n);
    F.stress.renew(static_cast<std::size_t>(cutfit::MAXC) * n);
    F.P.renew(static_cast<std::size_t>(cutfit::MAXC) * n);

    //! (3) the stencils and the fits
    std::uint16_t *const stencil = F.stencil.deviceForWriting();
    double *const X = F.X.deviceForWriting(), *const w = F.w.deviceForWriting();
    double *const moments = F.moments.deviceForWriting(), *const stress = F.stress.deviceForWriting();
    const double *const cross = F.cross.device();
    const amrex::Real dx = geom[lev].CellSize()[0];
    const double dep_tol = ghost_U.singularCheck() ? fitladder::pivot_tol * fitladder::pivot_tol : 1.0e-20;
    threadForDynamic(n, 8, [=] AMREX_GPU_DEVICE(int q) noexcept
    {
        CutFitCell &c = cell[q];
        std::uint16_t *const cells = stencil + c.c0;
        const std::uint32_t *const b = bits + static_cast<std::size_t>(q) * NW;
        int i = 0;
        for (int l = 0; l < NW; l++)
            for (std::uint32_t word = b[l]; word != 0u; word &= word - 1u) cells[i++] = static_cast<std::uint16_t>(32 * l + lowestBit(word));
        for (int l = 0; l < CutFits::NM; l++) moments[static_cast<std::size_t>(CutFits::NM) * q + l] = 0.0;
        for (int l = 0; l < cutfit::MAXC; l++) stress[static_cast<std::size_t>(cutfit::MAXC) * q + l] = 0.0;
        const double *const x = cross + static_cast<std::size_t>(CutFits::NX) * q;
        c.ok = makeCutFit(c, cells, x, x + 3 * cutfit::MAXC, T, dx, want_p, dep_tol, X + c.x0, want_p ? w + c.w0 : nullptr) ? 1 : 0;
    });
    amrex::Gpu::streamSynchronize();
}

int incFSI::prepareFitThreads()
{
    AMREX_ALWAYS_ASSERT(!amrex::OpenMP::in_parallel());   //! the copies are made here, outside threaded regions
    const int nt = std::max(1, amrex::OpenMP::get_max_threads());
    while (static_cast<int>(ghost_U_thr_.size()) < nt - 1) ghost_U_thr_.push_back(std::make_unique<ghostVelocity>(ghost_U));
    while (static_cast<int>(ghost_P_thr_.size()) < nt - 1) ghost_P_thr_.push_back(std::make_unique<ghostPressure>(ghost_P));
    for (int t = 1; t < nt; t++)
    {
        ghostVelocity &gu = *ghost_U_thr_[t - 1];
        gu.setCutFitCache(ghost_U.cutFitCache(), ghost_U.cutFitVerify());
        gu.cut_fit_cached_ = gu.cut_fit_computed_ = 0;
        gu.cut_fit_verify_max_ = 0.0;
        ghostPressure &gp = *ghost_P_thr_[t - 1];
        gp.setCutFitCache(ghost_P.cutFitCache(), ghost_P.cutFitVerify());
        gp.setInterfaceBCType(ghost_P.interfaceBCType());
        gp.cut_fit_cached_ = gp.cut_fit_computed_ = 0;
        gp.cut_fit_verify_max_ = 0.0;
    }
    return nt;
}

void incFSI::gatherFitThreadCounters()
{
    //! Round 3: a fallback average in a threaded pass depends on the thread schedule unless ghost.fallback_avg_fix = 1
    //! (ghostVelocity::fallback_avg_): say so, a few times per run, on the rank where it happened
    static int fix = -1, warned = 0;
    if (fix == -1)
    {
        fix = 0;
        amrex::ParmParse ppg("ghost");
        ppg.query("fallback_avg_fix", fix);
    }
    long nfb = ghost_U.fallback_avg_ + ghost_P.fallback_avg_;
    for (auto &g : ghost_U_thr_) nfb += g->fallback_avg_;
    for (auto &g : ghost_P_thr_) nfb += g->fallback_avg_;
    if (nfb > 0 && !fix && !ghost_U.singularCheck() && amrex::OpenMP::get_max_threads() > 1 && warned < 3)
    {
        warned++;
        amrex::AllPrint() << "incFSI: " << nfb << " cut-cell fit(s) fell back to the plain average with "
                          << amrex::OpenMP::get_max_threads() << " threads; their values depend on the thread schedule"
                          << " (ghost.fallback_avg_fix = 1 removes that; docs/r3-openmp.md, section 9)\n";
    }
    ghost_U.fallback_avg_ = ghost_P.fallback_avg_ = 0;
    for (auto &g : ghost_U_thr_) g->fallback_avg_ = 0;
    for (auto &g : ghost_P_thr_) g->fallback_avg_ = 0;

    for (auto &g : ghost_U_thr_)
    {
        ghost_U.cut_fit_cached_ += g->cut_fit_cached_;
        ghost_U.cut_fit_computed_ += g->cut_fit_computed_;
        ghost_U.cut_fit_verify_max_ = std::max(ghost_U.cut_fit_verify_max_, g->cut_fit_verify_max_);
        g->cut_fit_cached_ = g->cut_fit_computed_ = 0;
        g->cut_fit_verify_max_ = 0.0;
    }
    for (auto &g : ghost_P_thr_)
    {
        ghost_P.cut_fit_cached_ += g->cut_fit_cached_;
        ghost_P.cut_fit_computed_ += g->cut_fit_computed_;
        ghost_P.cut_fit_verify_max_ = std::max(ghost_P.cut_fit_verify_max_, g->cut_fit_verify_max_);
        g->cut_fit_cached_ = g->cut_fit_computed_ = 0;
        g->cut_fit_verify_max_ = 0.0;
    }
}

void incFSI::FillInGhost(int lev)
{
    BL_PROFILE("FillInGhostCLS()");
    bool poly = false;   //! ghost.cut_fit_cache = 3: the reduced fits (cutFits, applyPressureFit)
    {
        int on = 0, verify = 0;
        cutFitCacheParams(on, verify);
        poly = (on == 3 && ghost_U.porder() == 3);
        if (on == 3) on = verify = 0;         //! the cells that keep the direct fits take them without a cache
        ghost_P.setCutFitCache(on, verify);
        ghost_U.setCutFitCache(on, verify);   //! the distribution records the stencils with ghost_U
    }

    /// fill internal ghost values for pressure
    Pressure[lev].FillBoundary();

    {
        int on = 0, verify = 0, don = 0, dverify = 0;
        cutFitCacheParams(on, verify);
        cutFitDistributeParams(don, dverify);
        if (on == 3) don = 0;
        if (on && don) distributeCutFitWeights(lev, dverify == 1);
        if (on && don && cutFitRemote()) remoteEvalCutFits(lev, 1);
    }

    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    const amrex::iMultiFab *gcov = gridCover(lev);
    //! Round 3, OpenMP step 2 (docs/r3-openmp.md, section 9): the cut cells of an interface, listed across the rank's
    //! boxes, are shared among the threads cell by cell, each thread with its own fit object. A cut-cell fit reads the
    //! pressure only in fluid cells (pmask 1) and writes only its own ghost cell and its InterceptData, so no fit reads
    //! another fit's output: every thread count gives the same bits. The interfaces stay one after the other, as before.
    [[maybe_unused]] const int nthreads = prepareFitThreads();
    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        for (int t = 0; t < nthreads; t++) ghostPOf(t).setInterfaceBCType(p_int_bc[nsolid]);

        std::vector<CutCellBox> boxes;
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            CutCellBox b;
            b.pmask = PMask[lev].const_array(mfi);
            if (gcov) b.cv = gcov->const_array(mfi);
            b.f = Pressure[lev].array(mfi);
            b.vbx = (mfi.index() < static_cast<int>(grids[lev].size()) &&
                     grids[lev][mfi.index()] == mfi.validbox()) ? mfi.validbox() : amrex::Box();
            boxes.push_back(std::move(b));
        }
        std::vector<std::pair<int, InterceptData *>> items;   //! the cells for the direct fits
        if (poly && p_int_bc[nsolid] == amrex::LinOpBCType::Dirichlet)
        {
            //! Round 3, GPU step 4 (docs/r3-gpu-port.md, section 7): the cells with a fit in reduced form, as one kernel
            CutFits &F = cutFits(lev, nsolid, true);
            const int n = static_cast<int>(F.rec.size());
            cpuFor(n, [&](int q)
            {
                for (int i = 0; i < F.rec[q]->n_intercepts; i++) F.P[static_cast<std::size_t>(cutfit::MAXC) * q + i] = F.rec[q]->P[i];
            });
            F.P.upload();
            if (static_cast<int>(offsets_P_.size()) <= lev) offsets_P_.resize(lev + 1);
            offsets_P_[lev].update(stencil_, Pressure[lev]);
            const amrex::Long *const tab = offsets_P_[lev].data();
            const int W3 = offsets_P_[lev].blockSize();
            const auto p_all = Pressure[lev].arrays();
            const CutFitCell *const cell = F.cell.device();
            const std::uint16_t *const stencil = F.stencil.device();
            const double *const w = F.w.device(), *const Pi = F.P.device(), *const basis = fitTables().f;
            double *const moments = F.moments.deviceForWriting();
            threadForDynamic(n, 8, [=] AMREX_GPU_DEVICE(int q) noexcept
            {
                const CutFitCell &c = cell[q];
                if (!c.ok) return;
                applyPressureFit(p_all[c.box].ptr(c.iv[0], c.iv[1], c.iv[2]), tab + static_cast<std::size_t>(c.box) * W3, basis,
                                 stencil + c.c0, c.N, c.m, w + c.w0, Pi + static_cast<std::size_t>(cutfit::MAXC) * q,
                                 moments + static_cast<std::size_t>(CutFits::NM) * q);
            });
            amrex::Gpu::streamSynchronize();
            F.seen |= 2;
            for (const int q : F.direct) items.emplace_back(F.cell[q].box, F.rec[q]);
        }
        else
        {
            for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
                for (auto &idt : solid->getInterceptData()[mfi]) items.emplace_back(mfi.LocalIndex(), &idt);
        }
        const long nitems = static_cast<long>(items.size());
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nitems > 1)
#endif
        {
            ghostPressure &gP = ghostPOf(amrex::OpenMP::get_thread_num());
#ifdef AMREX_USE_OMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long n = 0; n < nitems; n++)
            {
                const CutCellBox &b = boxes[items[n].first];
                InterceptData &idt = *items[n].second;
                gP.setInterfaceData(idt, b.pmask, b.f, grids[lev], dx, prob_lo, b.vbx, gcov ? &b.cv : nullptr);

                idt.Interpolation_weights.resize(gP.getNTotal());

                gP.fillGhostAndComputeWeights(b.f, idt);
            }
        }
        nsolid++;
    }
    gatherFitThreadCounters();
    reportOrderDrops(lev, 1);

    cutFitCacheLog(ghost_P, "P", WriteLogNow);

    /// as pressure values are updated
    /// fill the internal ghost values
    Pressure[lev].FillBoundary();
}

//! Distributed computation of the outer-layer fit weights (A4 cache) of a new geometry.
//!
//! The weights of a fit depend only on its matrix: the offsets of the included stencil cells and the row weights,
//! never on the velocities (ghostVelocity::LS_Third_Order). So any rank can compute them from the cell index and the
//! inclusion pattern. Every rank lists the cells of its boxes whose cache entry is not yet valid, with their pattern
//! (bit t = t-th cell of the BoxIterator order over cell +- stencil_). The tasks of all ranks, in rank order, are cut
//! into nprocs contiguous pieces of equal cost (cost = stencil size) and sent to the helper ranks (MPI_Alltoallv).
//! A helper rebuilds the stencil on a local label box (1 = included), with zero velocities, and runs the same code
//! (setOuterLayerData + fillOuterLayerVelocityWithWeights), so the weights are the ones the owner would compute. The
//! weights return to the owners, whose entries become valid: every pass, including the first, then applies them.
long incFSI::distributeOuterFitWeights(int lev, bool verify, bool remote)
{
    BL_PROFILE("incFSI::distributeOuterFitWeights()");
    const int r = stencil_;
    const int w = 2 * r + 1;
    const int W3 = w * w * w;
    const int NW = (W3 + 31) / 32;            //! 32-bit words of a pattern
    const int TI = 5 + NW;                    //! ints per task: i, j, k, layer, local box, pattern
    if (verify) remote = false;               //! verify mode compares the weights on the owner
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();
    const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
    const int nprocs = amrex::ParallelDescriptor::NProcs();

    //! 1. own tasks: the stencil of every layer cell without valid weights, recorded by the owner's own code path
    struct Ref { int li, layer; size_t n; long cost; };
    std::vector<int> task;
    std::vector<Ref> refs;
    long n_valid_before = 0;
    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
    {
        const int li = mfi.LocalIndex();
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &Vel = U[lev].array(mfi);
        for (int outer = 0; outer < LAYERS; outer++)
        {
            auto &cells = Index_Additional_Layers_LD[lev][mfi][outer];
            auto &entries = outer_fit_cache_[li][outer];
            if (entries.size() != cells.size()) entries.assign(cells.size(), OuterFitEntry());
            for (size_t n = 0; n < cells.size(); n++)
            {
                OuterFitEntry &e = entries[n];
                if (e.valid) { n_valid_before++; continue; }
                const amrex::IntVect &cell = cells[n];
                ghost_U.setOuterLayerData(outer, cell, pmask, Vel, dx, prob_lo, &e.pts);
                std::vector<uint32_t> bits(NW, 0u);
                for (const auto &p : e.pts)
                {
                    const amrex::IntVect d = p - cell + amrex::IntVect(r);
                    const int t = (d[2] * w + d[1]) * w + d[0];
                    bits[t / 32] |= (1u << (t % 32));
                }
                task.push_back(cell[0]); task.push_back(cell[1]); task.push_back(cell[2]); task.push_back(outer);
                task.push_back(li);
                for (int q = 0; q < NW; q++) task.push_back(static_cast<int>(bits[q]));
                refs.push_back({li, outer, n, static_cast<long>(e.pts.size())});
            }
        }
    }

    //! 2. balanced contiguous partition of the global task list
    long mycost = 0;
    for (const auto &rf : refs) mycost += rf.cost;
    long offset = 0, total = mycost;
    MPI_Exscan(&mycost, &offset, 1, MPI_LONG, MPI_SUM, comm);
    if (amrex::ParallelDescriptor::MyProc() == 0) offset = 0;
    amrex::ParallelDescriptor::ReduceLongSum(total);
    if (total == 0) return 0;
    //! remote mode: the plan of the layer exchanges covers all fits of the geometry, so they must all be new here
    if (remote) AMREX_ALWAYS_ASSERT(n_valid_before == 0);
    std::vector<int> helper(refs.size());
    std::vector<int> scount(nprocs, 0), sdispl(nprocs, 0), rcount(nprocs, 0), rdispl(nprocs, 0);
    {
        long pre = offset;
        for (size_t t = 0; t < refs.size(); t++)
        {
            const double mid = static_cast<double>(pre) + 0.5 * static_cast<double>(refs[t].cost);
            int h = static_cast<int>(mid * nprocs / static_cast<double>(total));
            helper[t] = std::max(0, std::min(nprocs - 1, h));
            scount[helper[t]] += TI;
            pre += refs[t].cost;
        }
    }
    MPI_Alltoall(scount.data(), 1, MPI_INT, rcount.data(), 1, MPI_INT, comm);
    int stot = 0, rtot = 0;
    for (int q = 0; q < nprocs; q++) { sdispl[q] = stot; stot += scount[q]; rdispl[q] = rtot; rtot += rcount[q]; }
    std::vector<int> rtask(std::max(rtot, 1));
    MPI_Alltoallv(task.data(), scount.data(), sdispl.data(), MPI_INT, rtask.data(), rcount.data(), rdispl.data(), MPI_INT, comm);

    //! 3. helper: weights of the received tasks, in arrival order (by source rank, then task order)
    std::vector<double> rw;
    std::vector<int> wcount_out(nprocs, 0);
    long n_helped = 0;
    //! remote mode: index of a stencil cell (owner's local box, cell) in the value list of (layer, source rank),
    //! numbered in first-use order over the tasks in arrival order; the owner numbers them the same way (step 5)
    auto cellKey64 = [](int li, const amrex::IntVect &c) -> std::uint64_t
    {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(li)) << 48)
             | (static_cast<std::uint64_t>(static_cast<std::uint16_t>(c[0] + 32768)) << 32)
             | (static_cast<std::uint64_t>(static_cast<std::uint16_t>(c[1] + 32768)) << 16)
             | static_cast<std::uint64_t>(static_cast<std::uint16_t>(c[2] + 32768));
    };
    if (remote)
    {
        or_tasks_.assign(LAYERS, std::vector<std::vector<OuterRemoteTask>>(nprocs));
        or_nval_.assign(LAYERS, std::vector<int>(nprocs, 0));
    }
    {
        BL_PROFILE("incFSI::distributeOuterFitWeights()_compute");
        std::vector<std::vector<std::unordered_map<std::uint64_t, int>>> hmap;
        if (remote) hmap.assign(LAYERS, std::vector<std::unordered_map<std::uint64_t, int>>(nprocs));
        std::vector<amrex::IntVect> pts;
        std::vector<double> wv;
        for (int src = 0; src < nprocs; src++)
        {
            const int nt = rcount[src] / TI;
            for (int t = 0; t < nt; t++)
            {
                const int *T = &rtask[rdispl[src] + t * TI];
                amrex::IntVect cell(T[0], T[1], T[2]);
                const int layer = T[3];
                amrex::Box bx(cell, cell);
                bx.grow(r);
                amrex::IArrayBox lab(bx, 1);
                lab.setVal<amrex::RunOn::Host>(0);
                amrex::FArrayBox vel(bx, 3);
                vel.setVal<amrex::RunOn::Host>(0.0);
                amrex::Array4<int> const &la = lab.array();
                int cnt = 0;
                for (int tt = 0; tt < W3; tt++)
                {
                    if (static_cast<uint32_t>(T[5 + tt / 32]) & (1u << (tt % 32)))
                    {
                        const int i = tt % w, j = (tt / w) % w, k = tt / (w * w);
                        la(cell[0] - r + i, cell[1] - r + j, cell[2] - r + k) = 1;
                        cnt++;
                    }
                }
                ghost_U.setOuterLayerData(layer, cell, lab.const_array(), vel.array(), dx, prob_lo, &pts);
                AMREX_ALWAYS_ASSERT(static_cast<int>(pts.size()) == cnt);
                ghost_U.fillOuterLayerVelocityWithWeights(cell, vel.array(), wv);
                if (ghost_U.outerFitDeficient()) outer_deficient_cells_++;
                if (remote)
                {
                    const int oli = T[4];
                    OuterRemoteTask ot;
                    ot.w = wv;
                    ot.idx.resize(pts.size());
                    auto &m = hmap[layer][src];
                    for (size_t q = 0; q < pts.size(); q++)
                    {
                        auto ins = m.emplace(cellKey64(oli, pts[q]), static_cast<int>(m.size()));
                        ot.idx[q] = ins.first->second;
                    }
                    or_tasks_[layer][src].push_back(std::move(ot));
                }
                else
                {
                    rw.insert(rw.end(), wv.begin(), wv.end());
                    wcount_out[src] += static_cast<int>(wv.size());
                }
                n_helped++;
            }
        }
        if (remote)
        {
            for (int k = 0; k < LAYERS; k++)
                for (int q = 0; q < nprocs; q++) or_nval_[k][q] = static_cast<int>(hmap[k][q].size());
        }
    }

    //! 4. weights back to the owners (remote mode: only the plan of the per-layer exchanges)
    std::vector<int> wcount_in(nprocs, 0), wdo(nprocs, 0), wdi(nprocs, 0);
    std::vector<double> win(1);
    if (!remote)
    {
        MPI_Alltoall(wcount_out.data(), 1, MPI_INT, wcount_in.data(), 1, MPI_INT, comm);
        int wo = 0, wi = 0;
        for (int q = 0; q < nprocs; q++) { wdo[q] = wo; wo += wcount_out[q]; wdi[q] = wi; wi += wcount_in[q]; }
        win.resize(std::max(wi, 1));
        MPI_Alltoallv(rw.data(), wcount_out.data(), wdo.data(), MPI_DOUBLE, win.data(), wcount_in.data(), wdi.data(), MPI_DOUBLE, comm);
    }
    else
    {
        //! owner: numbered like the helper's lists (same tasks, same order, same stencils)
        or_send_.assign(LAYERS, std::vector<std::vector<std::pair<int, amrex::IntVect>>>(nprocs));
        or_recv_.assign(LAYERS, std::vector<std::vector<std::pair<int, amrex::IntVect>>>(nprocs));
        std::vector<std::vector<std::unordered_map<std::uint64_t, int>>> omap(LAYERS, std::vector<std::unordered_map<std::uint64_t, int>>(nprocs));
        amrex::Vector<const std::vector<std::vector<amrex::IntVect>> *> lcells(PMask[lev].local_size(), nullptr);
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi) lcells[mfi.LocalIndex()] = &Index_Additional_Layers_LD[lev][mfi];
        for (size_t t = 0; t < refs.size(); t++)
        {
            const Ref &rf = refs[t];
            const int h = helper[t];
            OuterFitEntry &e = outer_fit_cache_[rf.li][rf.layer][rf.n];
            auto &m = omap[rf.layer][h];
            for (const auto &p : e.pts)
            {
                if (m.emplace(cellKey64(rf.li, p), static_cast<int>(m.size())).second) or_send_[rf.layer][h].emplace_back(rf.li, p);
            }
            or_recv_[rf.layer][h].emplace_back(rf.li, (*lcells[rf.li])[rf.layer][rf.n]);
            e.w.clear();
            e.valid = true;
            e.remote = true;
        }
        or_epoch_ = outer_fit_cache_epoch_;
        or_lev_ = lev;
    }

    //! 5. owner: store; tasks to one helper are contiguous and come back in the order sent
    double vmax = 0.0;
    if (!remote)
    {
        std::vector<int> pos(wdi);
        std::vector<amrex::IntVect> pts;
        std::vector<double> wv;
        for (size_t t = 0; t < refs.size(); t++)
        {
            const Ref &rf = refs[t];
            OuterFitEntry &e = outer_fit_cache_[rf.li][rf.layer][rf.n];
            const int nw = 9 * static_cast<int>(rf.cost);
            const int h = helper[t];
            e.w.assign(win.begin() + pos[h], win.begin() + pos[h] + nw);
            pos[h] += nw;
            e.valid = true;
            e.remote = false;
            if (verify)
            {
                //! owner's own computation on the real arrays (the cell value it writes is restored)
                amrex::MFIter mfi(PMask[lev]);
                for (; mfi.isValid(); ++mfi) if (mfi.LocalIndex() == rf.li) break;
                amrex::Array4<amrex::Real> const &Vel = U[lev].array(mfi);
                amrex::IntVect cell = Index_Additional_Layers_LD[lev][mfi][rf.layer][rf.n];
                const amrex::Real c0 = Vel(cell, 0), c1 = Vel(cell, 1), c2 = Vel(cell, 2);
                ghost_U.setOuterLayerData(rf.layer, cell, PMask[lev].const_array(mfi), Vel, dx, prob_lo, &pts);
                ghost_U.fillOuterLayerVelocityWithWeights(cell, Vel, wv);
                Vel(cell, 0) = c0; Vel(cell, 1) = c1; Vel(cell, 2) = c2;
                AMREX_ALWAYS_ASSERT(pts == e.pts && wv.size() == e.w.size());
                for (size_t q = 0; q < wv.size(); q++) vmax = std::max(vmax, std::abs(wv[q] - e.w[q]));
            }
        }
    }
    long nmax = n_helped;
    amrex::ParallelDescriptor::ReduceLongMax(nmax);
    long nsum = n_helped;
    amrex::ParallelDescriptor::ReduceLongSum(nsum);
    if (verify) amrex::ParallelDescriptor::ReduceRealMax(vmax);
    fit_dist_last_ = nsum;
    fit_dist_max_ = nmax;
    fit_dist_verify_ = vmax;
    return nsum;
}

//! ghost.outer_fit_remote: the remote outer-layer fits of one layer. The owner sends each helper the velocities of the distinct
//! stencil cells of its fits in this layer (or_send_, read from the owner's arrays now, as applyCachedFit would read them);
//! the helper evaluates the fits with the same expression as ghostVelocity::applyCachedFit and returns the 3 values per cell,
//! which the owner writes. A layer's stencils contain no cell of the same layer, so evaluating all its cells first is equivalent.
void incFSI::remoteEvalOuterLayer(int lev, int layer)
{
    BL_PROFILE("incFSI::remoteEvalOuterLayer()");
    const int nprocs = amrex::ParallelDescriptor::NProcs();
    const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
    amrex::Vector<amrex::Array4<amrex::Real>> va(U[lev].local_size());
    for (amrex::MFIter mfi(U[lev]); mfi.isValid(); ++mfi) va[mfi.LocalIndex()] = U[lev].array(mfi);

    //! owner: stencil velocities per helper
    std::vector<int> sc(nprocs), sd(nprocs), rc(nprocs), rd(nprocs);
    std::vector<double> sbuf;
    for (int q = 0; q < nprocs; q++)
    {
        sd[q] = static_cast<int>(sbuf.size());
        for (const auto &c : or_send_[layer][q])
        {
            const auto &V = va[c.first];
            sbuf.push_back(V(c.second, 0));
            sbuf.push_back(V(c.second, 1));
            sbuf.push_back(V(c.second, 2));
        }
        sc[q] = static_cast<int>(sbuf.size()) - sd[q];
    }
    int rtot = 0;
    for (int q = 0; q < nprocs; q++) { rc[q] = 3 * or_nval_[layer][q]; rd[q] = rtot; rtot += rc[q]; }
    std::vector<double> rbuf(std::max(rtot, 1));
    MPI_Alltoallv(sbuf.data(), sc.data(), sd.data(), MPI_DOUBLE, rbuf.data(), rc.data(), rd.data(), MPI_DOUBLE, comm);

    //! helper: the fits, in arrival order
    std::vector<int> oc(nprocs, 0), od(nprocs), ic(nprocs), id(nprocs);
    std::vector<double> obuf;
    {
        BL_PROFILE("incFSI::remoteEvalOuterLayer()_compute");
        for (int src = 0; src < nprocs; src++)
        {
            od[src] = static_cast<int>(obuf.size());
            const double *vals = rbuf.data() + rd[src];
            for (const auto &t : or_tasks_[layer][src])
            {
                const int N = static_cast<int>(t.idx.size());
                for (int a = 0; a < 3; a++)
                {
                    const double *wu = &t.w[(a * 3 + 0) * N];
                    const double *wv = &t.w[(a * 3 + 1) * N];
                    const double *ww = &t.w[(a * 3 + 2) * N];
                    double s = 0.0;
                    for (int i = 0; i < N; i++)
                    {
                        const double *u = vals + 3 * t.idx[i];
                        s += wu[i] * u[0] + wv[i] * u[1] + ww[i] * u[2];   //! as applyCachedFit
                    }
                    obuf.push_back(s);
                }
            }
            oc[src] = static_cast<int>(obuf.size()) - od[src];
        }
    }
    int itot = 0;
    for (int q = 0; q < nprocs; q++) { ic[q] = 3 * static_cast<int>(or_recv_[layer][q].size()); id[q] = itot; itot += ic[q]; }
    std::vector<double> ibuf(std::max(itot, 1));
    MPI_Alltoallv(obuf.data(), oc.data(), od.data(), MPI_DOUBLE, ibuf.data(), ic.data(), id.data(), MPI_DOUBLE, comm);

    //! owner: write the layer cells
    for (int q = 0; q < nprocs; q++)
    {
        const double *r = ibuf.data() + id[q];
        for (const auto &c : or_recv_[layer][q])
        {
            const auto &V = va[c.first];
            V(c.second, 0) = r[0];
            V(c.second, 1) = r[1];
            V(c.second, 2) = r[2];
            r += 3;
        }
    }
}

//! R1-1 measurement (ghost.outer_fit_pattern_stats = 1, default 0). Reads masks only; no effect on results.
//! The fit matrix of an outer-layer cell depends only on which neighbours of its stencil box it uses: the offsets
//! and the weights are functions of the offsets (exact integers on these grids). Cells with the same pattern
//! therefore have the same fit weights. For the geometry just built, count the layer cells, their distinct
//! patterns, and how many cells and patterns this rank has already seen in earlier geometries. Writes one log line
//! per geometry with the sums over ranks (each rank keeps its own dictionary).
void incFSI::OuterFitPatternStats(int lev)
{
    BL_PROFILE("incFSI::OuterFitPatternStats()");
    static std::unordered_set<std::string> seen;   //! patterns of earlier geometries on this rank
    const int s = ghost_U.stencilSize();
    const int side = 2 * s + 1;
    std::string key((side * side * side + 7) / 8, '\0');
    std::unordered_set<std::string> current;
    long n_cells = 0, n_cells_seen = 0;
    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
    {
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);
        const auto &layers = Index_Additional_Layers_LD[lev][mfi];
        for (int outer = 0; outer < LAYERS; outer++)
        {
            for (const auto &cell : layers[outer])
            {
                std::fill(key.begin(), key.end(), '\0');
                int bit = 0;
                for (int k = -s; k <= s; k++)
                {
                    for (int j = -s; j <= s; j++)
                    {
                        for (int i = -s; i <= s; i++, bit++)
                        {
                            if (i == 0 && j == 0 && k == 0) continue;
                            if (ghostVelocity::inOuterLayerStencil(outer, pmask(cell[0] + i, cell[1] + j, cell[2] + k)))
                            {
                                key[bit >> 3] = static_cast<char>(key[bit >> 3] | (1 << (bit & 7)));
                            }
                        }
                    }
                }
                n_cells++;
                if (seen.count(key)) n_cells_seen++;
                current.insert(key);
            }
        }
    }
    long n_distinct = static_cast<long>(current.size()), n_new = 0;
    for (const auto &k : current)
    {
        if (!seen.count(k)) n_new++;
    }
    seen.insert(current.begin(), current.end());
    long n_dict = static_cast<long>(seen.size());

    long sums[8] = {n_cells, n_cells_seen, n_distinct, n_new, n_dict,
                    outer_fit_patterns_new_, static_cast<long>(outer_fit_patterns_.size()), outer_fit_patterns_evicted_};
    amrex::ParallelDescriptor::ReduceLongSum(sums, 8);
    const long epoch = (static_cast<int>(geom_epoch_.size()) > lev) ? geom_epoch_[lev] : 0;
    amrex::PrintToFile("log") << "outer fit patterns (geometry " << epoch << ", lev " << lev << "): cells " << sums[0]
                              << ", cells with a pattern seen in earlier geometries " << sums[1]
                              << ", distinct patterns " << sums[2] << ", new patterns " << sums[3]
                              << ", dictionary " << sums[4] << "; fits computed by outer_fit_patterns " << sums[5]
                              << ", its dictionary " << sums[6] << ", dropped " << sums[7] << " (sums over ranks)\n";
}

//! R1-1: true if every stencil offset (x_neighbour - x_cell) / dx on level lev is an exact integer. With
//! x = prob_lo + dx (i + 1/2) (ghostVelocity::LSQParameters) that holds when dx is a power of two and prob_lo is a
//! multiple of dx/2: then every coordinate, every difference and the division by dx are exact.
bool incFSI::outerFitOffsetsExact(int lev) const
{
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();
    for (int d = 0; d < AMREX_SPACEDIM; d++)
    {
        int e = 0;
        if (std::frexp(dx[d], &e) != 0.5) return false;                     //! dx a power of two
        const amrex::Real q = prob_lo[d] / (0.5 * dx[d]);                    //! exact: division by a power of two
        if (q != std::floor(q) || std::abs(q) > 1.0e15) return false;        //! prob_lo a multiple of dx/2
    }
    return true;
}

//! the stencils of all outer-layer cells of L (L.cell, uploaded) as bits, read off the masks: bit t = t-th cell of the
//! block +- stencil_ around the cell (x fastest). The kernel's output stays where kernels read it
void incFSI::layerStencilBits(LayerFits &L, int lev)
{
    const int r = stencil_, w = 2 * r + 1, NW = (w * w * w + 31) / 32;
    const long ncells = static_cast<long>(L.cell.size());
    L.bits.renew(static_cast<size_t>(ncells) * NW);
    const LayerFitCell *const lcell = L.cell.device();
    std::uint32_t *const lbits = L.bits.deviceForWriting();
    const auto pmask_all = PMask[lev].const_arrays();
    threadForDynamic(static_cast<int>(ncells), 32, [=] AMREX_GPU_DEVICE(int q) noexcept
    {
        const int layer = lcell[q].layer;
        const amrex::IntVect c = lcell[q].iv;
        const amrex::Array4<int const> pmask = pmask_all[lcell[q].box];
        std::uint32_t *bits = lbits + static_cast<std::size_t>(q) * NW;
        //! R1-1b: read row by row (x contiguous in pmask) without a branch per cell; a word is written when it is full
        std::uint32_t word = 0u;
        int t = 0;
        for (int k = -r; k <= r; k++)
        {
            for (int j = -r; j <= r; j++)
            {
                const int *row = pmask.ptr(c[0] - r, c[1] + j, c[2] + k);
                for (int i = 0; i < w; i++, t++)
                {
                    const std::uint32_t in = ghostVelocity::inOuterLayerStencil(layer, row[i]) ? 1u : 0u;
                    word |= in << (t & 31);
                    if ((t & 31) == 31) { bits[t >> 5] = word; word = 0u; }
                }
            }
        }
        if ((t & 31) != 0) bits[t >> 5] = word;
        const int tc = r + r * w + r * w * w;   //! the cell itself is not in its stencil
        bits[tc / 32] &= ~(1u << (tc % 32));
    });
}

//! ghost.outer_fit_reduced = 1 (default in GPU builds): the fits of the outer layers of a new geometry in reduced form, as
//! kernels (docs/r3-gpu-port.md, section 8.18). Every cell gets its own fit, 90 numbers; there is no dictionary of patterns.
//! It is the fit of ghostVelocity::LS_Third_Order: one quadratic each for u, v and w with zero divergence, over the same
//! cells with the same weights (1), so the results differ from the other forms at round-off. A cell whose stencil does not
//! determine a quadratic keeps that function's own answer, computed on the CPU (reportOuterDeficient counts them)
void incFSI::makeLayerFits(int lev)
{
    BL_PROFILE("incFSI::makeLayerFits()");
    const int r = stencil_, w = 2 * r + 1, W3 = w * w * w, NW = (W3 + 31) / 32;
    LayerFits &L = layer_fits_;
    L.reduced = true;

    //! the cells, layer after layer, box after box
    struct Part { const std::vector<amrex::IntVect> *cells; int box, layer, at; };
    std::vector<Part> parts;
    L.begin.assign(LAYERS + 1, 0);
    int ncells = 0;
    for (int layer = 0; layer < LAYERS; layer++)
    {
        L.begin[layer] = ncells;
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const auto &cells = Index_Additional_Layers_LD[lev][mfi][layer];
            if (!cells.empty()) parts.push_back({&cells, mfi.LocalIndex(), layer, ncells});
            ncells += static_cast<int>(cells.size());
        }
    }
    L.begin[LAYERS] = ncells;
    L.cell.renew(ncells);
    threadEach(static_cast<int>(parts.size()), [&](int n)
    {
        const Part &p = parts[n];
        for (std::size_t m = 0; m < p.cells->size(); m++) L.cell[p.at + m] = LayerFitCell{(*p.cells)[m], p.box, p.layer, 0, nullptr, nullptr};
    });
    L.cell.upload();
    layerStencilBits(L, lev);

    L.X.renew(static_cast<std::size_t>(LayerFits::NX) * ncells);
    KernelFlag some;   //! cells without a reduced fit
    layerFitKernel(L, NW, some.ptr());
    if (!some.raised()) return;

    //! these few on the CPU, as assignOuterFitPatterns computes the fit of a pattern
    BL_PROFILE("incFSI::makeLayerFits()_direct");
    L.cell.download();
    L.bits.download();
    std::vector<int> direct;
    std::vector<std::size_t> at{0};
    for (int q = 0; q < ncells; q++)
    {
        if (L.cell[q].N >= 0) continue;
        L.cell[q].N = -1 - L.cell[q].N;
        direct.push_back(q);
        at.push_back(at.back() + L.cell[q].N);
    }
    L.direct_stencil.renew(at.back());
    L.direct_w9.renew(9 * at.back());
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();
    prepareFitThreads();
    std::vector<char> deficient(direct.size(), 0);
    cpuForDynamic(static_cast<int>(direct.size()), 4, [&](int m)
    {
        ghostVelocity &gU = ghostUOf(amrex::OpenMP::get_thread_num());
        const int q = direct[m], N = L.cell[q].N;
        const std::uint32_t *const bits = L.bits.host() + static_cast<std::size_t>(q) * NW;
        std::vector<std::uint16_t> cells;
        for (int t = 0; t < W3; t++)
            if (bits[t / 32] & (1u << (t % 32))) cells.push_back(static_cast<std::uint16_t>(t));
        std::vector<double> wv;
        gU.outerLayerPatternWeights(L.cell[q].iv, cells, dx, prob_lo, wv);
        deficient[m] = gU.outerFitDeficient() ? 1 : 0;
        std::copy(cells.begin(), cells.end(), L.direct_stencil.host() + at[m]);
        double *const w9 = L.direct_w9.host() + 9 * at[m];
        for (int i = 0; i < N; i++)
            for (int a = 0; a < 9; a++) w9[9 * i + a] = wv[a * N + i];
    });
    L.direct_stencil.upload();
    L.direct_w9.upload();
    for (std::size_t m = 0; m < direct.size(); m++)
    {
        outer_deficient_cells_ += deficient[m];
        LayerFitCell &c = L.cell[direct[m]];
        c.stencil = L.direct_stencil.device() + at[m];
        c.w9 = L.direct_w9.device() + 9 * at[m];
    }
    L.cell.upload();
}

//! the fits themselves. A cell that needs the direct fit gets N = -1 - (its number of stencil cells), and *some is raised
void incFSI::layerFitKernel(LayerFits &L, int NW, int *some)
{
    const FitTables T = fitTables();
    LayerFitCell *const cell = L.cell.deviceForWriting();
    const std::uint32_t *const bits = L.bits.device();
    double *const X = L.X.deviceForWriting();
    threadForDynamic(static_cast<int>(L.cell.size()), 32, [=] AMREX_GPU_DEVICE(int q) noexcept
    {
        int N = 0;
        const bool ok = makeLayerFit(bits + static_cast<std::size_t>(q) * NW, NW, T, X + static_cast<std::size_t>(LayerFits::NX) * q, N);
        cell[q].N = ok ? N : -1 - N;
        if (!ok) KernelFlag::raise(some);
    });
    amrex::Gpu::streamSynchronize();
}

//! R1-1 (ghost.outer_fit_patterns = 1, default, where outerFitOffsetsExact holds). Gives every outer-layer cell of
//! the new geometry the fit of its stencil pattern. The pattern comes from the masks with the rule of
//! setOuterLayerData (bit t = t-th cell of the BoxIterator order over cell +- stencil_, as in
//! distributeOuterFitWeights). A pattern not yet in this rank's dictionary gets its weights the way a helper rank of
//! the distribution computes them (setOuterLayerData + fillOuterLayerVelocityWithWeights; since R1-1b
//! ghostVelocity::outerLayerPatternWeights, the same arithmetic without the velocities and the solve). With exact
//! offsets, every cell with that pattern hands the fit the same numbers, so these are the weights the cell would
//! compute itself, bit for bit. Every pass, including the first, then applies them, as with
//! ghost.outer_fit_distribute = 1 (option A at np = 1). No communication.
void incFSI::assignOuterFitPatterns(int lev)
{
    BL_PROFILE("incFSI::assignOuterFitPatterns()");
    const int r = stencil_;
    const int w = 2 * r + 1;
    const int W3 = w * w * w;
    const int NW = (W3 + 31) / 32;
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();
    AMREX_ALWAYS_ASSERT(r == ghost_U.stencilSize() && W3 <= 65536);   //! R1-1b: block indices fit in 16 bits
    long n_new = 0;
    const long gen = ++outer_fit_patterns_gen_;
    //! Round 3, OpenMP step 2 (docs/r3-openmp.md, section 9): four phases, so that threads give the result of the
    //! one loop of 0034, bit for bit: (1) every cell's pattern key, threaded (it reads only the masks); (2) the keys
    //! looked up in the dictionary, threaded (lookups only); (3) in the order of the one loop (boxes, layers, cells), the
    //! patterns not in the dictionary, each with the first cell that has it, which computed its fit in the one loop;
    //! (4) their fits, threaded (each fit on its own, with the thread's own fit object), then inserted in that order.
    struct CellRef { int ib; int outer; int n; };   //! box (in MFIter order), layer, cell
    std::vector<CellRef> refs;
    std::vector<const std::vector<amrex::IntVect> *> cells_of;   //! per (box, layer): its cells
    std::vector<amrex::Array4<int const>> pmask_of;              //! per box
    std::vector<int> li_of;                                      //! per box: its local index
    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
    {
        const int li = mfi.LocalIndex();
        const int ib = static_cast<int>(pmask_of.size());
        pmask_of.push_back(PMask[lev].const_array(mfi));
        li_of.push_back(li);
        for (int outer = 0; outer < LAYERS; outer++)
        {
            const auto &cells = Index_Additional_Layers_LD[lev][mfi][outer];
            cells_of.push_back(&cells);
            for (size_t n = 0; n < cells.size(); n++) refs.push_back({ib, outer, static_cast<int>(n)});
        }
    }
    cpuForDynamic(static_cast<int>(cells_of.size()), 1, [&](int n)
    {
        outer_fit_cache_[li_of[n / LAYERS]][n % LAYERS].assign(cells_of[n]->size(), OuterFitEntry());
    });
    const long ncells = static_cast<long>(refs.size());
    [[maybe_unused]] const int nthreads = prepareFitThreads();
    const size_t klen = NW * sizeof(uint32_t);
    //! Round 3, GPU step 4 (docs/r3-gpu-port.md, section 7): the same cells as one flat list for the kernels, layer after
    //! layer (refs goes box after box); flat_of(cr): the place of refs' cell cr in it
    LayerFits &L = layer_fits_;
    L.reduced = false;
    const int nbox = static_cast<int>(pmask_of.size());
    std::vector<int> flat_begin(static_cast<size_t>(nbox) * LAYERS);
    L.begin.assign(LAYERS + 1, 0);
    L.cell.renew(ncells);
    {
        int at = 0;
        for (int outer = 0; outer < LAYERS; outer++)
        {
            L.begin[outer] = at;
            for (int ib = 0; ib < nbox; ib++)
            {
                flat_begin[ib * LAYERS + outer] = at;
                for (const amrex::IntVect &iv : *cells_of[ib * LAYERS + outer])
                {
                    L.cell[at++] = LayerFitCell{iv, li_of[ib], outer, 0, nullptr, nullptr};
                }
            }
        }
        L.begin[LAYERS] = at;
    }
    L.cell.upload();
    auto flat_of = [&](const CellRef &cr) -> long { return static_cast<long>(flat_begin[cr.ib * LAYERS + cr.outer]) + cr.n; };
    //! (1a) the stencils as bits, read off the masks by a kernel
    layerStencilBits(L, lev);
    L.bits.download();
    auto bits_of = [&](long q) -> const std::uint32_t * { return L.bits.host() + static_cast<size_t>(flat_of(refs[q])) * NW; };
    auto set_key = [&](std::string &key, long q) { key.assign(reinterpret_cast<const char *>(bits_of(q)), klen); };
    std::vector<OuterFitPattern *> found(ncells, nullptr);
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && ncells > 1)
#endif
    {
        std::string key;   //! one per thread (a string per cell would ask for memory for each)
#ifdef AMREX_USE_OMP
#pragma omp for schedule(static)
#endif
        for (long q = 0; q < ncells; q++)
        {
            set_key(key, q);
            auto it = outer_fit_patterns_.find(key);   //! lookups only: no thread changes the dictionary here
            if (it != outer_fit_patterns_.end()) found[q] = &it->second;
        }
    }
    //! (3) new patterns in the order of the one loop; a key met again in this assignment takes the first one's pattern
    std::unordered_map<std::string, long> pending;   //! key -> index in new_pats
    std::vector<long> new_first;                     //! per new pattern: the cell (index in refs) that computes its fit
    std::vector<long> pend_of(ncells, -1);
    {
        std::string key;
        for (long q = 0; q < ncells; q++)
        {
            if (found[q]) continue;
            set_key(key, q);
            auto ins = pending.emplace(key, static_cast<long>(new_first.size()));
            if (ins.second) new_first.push_back(q);
            pend_of[q] = ins.first->second;
        }
    }
    const long nnew = static_cast<long>(new_first.size());
    std::vector<OuterFitPattern> new_pats(nnew);
    //! (4) the fits of the new patterns: weights as a helper rank of distributeOuterFitWeights computes them. R1-1b: the
    //! stencil comes straight from the bits (until 0022 through a label box and a zero velocity box, which the weights
    //! do not depend on), and the fit computes its weights only (ghostVelocity::outerLayerPatternWeights): the same
    //! weights, bit for bit.
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nnew > 1)
#endif
    {
        ghostVelocity &gU = ghostUOf(amrex::OpenMP::get_thread_num());
        std::vector<double> wv;
        std::vector<std::uint16_t> pcells;
#ifdef AMREX_USE_OMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (long p = 0; p < nnew; p++)
        {
            const long q = new_first[p];
            const CellRef &cr = refs[q];
            const amrex::IntVect &cell = (*cells_of[cr.ib * LAYERS + cr.outer])[cr.n];
            const std::uint32_t *bits = bits_of(q);
            OuterFitPattern &pat = new_pats[p];
            pcells.clear();
            for (int tt = 0; tt < W3; tt++)
            {
                if (bits[tt / 32] & (1u << (tt % 32))) pcells.push_back(static_cast<std::uint16_t>(tt));
            }
            gU.outerLayerPatternWeights(cell, pcells, dx, prob_lo, wv);   //! this cell computes the fit
            pat.deficient = gU.outerFitDeficient();
            const int N = static_cast<int>(pcells.size());
            pat.cells.assign(pcells.begin(), pcells.end());
            pat.w9.resize(9 * static_cast<size_t>(N));
            for (int i = 0; i < N; i++)
            {
                for (int q9 = 0; q9 < 9; q9++) pat.w9[9 * i + q9] = wv[q9 * N + i];
            }
        }
    }
    //! inserted in the order of the one loop, then every cell gets its pattern
    std::vector<OuterFitPattern *> new_ptr(nnew);
    {
        std::string key;
        for (long p = 0; p < nnew; p++)
        {
            set_key(key, new_first[p]);
            new_ptr[p] = &outer_fit_patterns_.emplace(key, std::move(new_pats[p])).first->second;
            n_new++;
        }
    }
    long n_deficient = 0;
#ifdef AMREX_USE_OMP
#pragma omp parallel for num_threads(nthreads) if (nthreads > 1 && ncells > 1) schedule(static) reduction(+ : n_deficient)
#endif
    for (long q = 0; q < ncells; q++)
    {
        OuterFitPattern *pat = found[q] ? found[q] : new_ptr[pend_of[q]];
        //! (cells of several threads can share a pattern; all write the same number)
#ifdef AMREX_USE_OMP
#pragma omp atomic write
#endif
        pat->used = gen;
        const CellRef &cr = refs[q];
        OuterFitEntry &e = outer_fit_cache_[li_of[cr.ib]][cr.outer][cr.n];
        e.pat = pat;   //! unordered_map elements keep their address when the map grows
        e.valid = true;
        LayerFitCell &c = L.cell[flat_of(cr)];
        c.N = static_cast<int>(pat->cells.size());
#ifndef AMREX_USE_GPU
        c.stencil = pat->cells.data();
        c.w9 = pat->w9.data();
#endif
        if (pat->deficient) n_deficient++;
    }
    outer_deficient_cells_ += n_deficient;
    outer_fit_patterns_new_ = n_new;

    //! R1-1c: drop the patterns not used in the latest `keep` assignments (ghost.outer_fit_pattern_keep, default 8;
    //! 0 keeps every pattern for the whole run, as 0009 did). Without this the dictionary grows with every pattern
    //! the moving interface ever produced (a 60-step local run: 20,724 -> 53,804 patterns, +0.5 GB). Dropping is
    //! exact: a pattern that returns gets its weights computed again by the same code from the same numbers.
    //! Only patterns of earlier assignments are dropped; every cache entry points to a pattern of this one.
    static int keep = -1;
    if (keep < 0)
    {
        keep = 8;
        amrex::ParmParse ppg("ghost");
        ppg.query("outer_fit_pattern_keep", keep);
        if (keep < 0) keep = 0;
    }
    long n_evicted = 0;
    if (keep > 0)
    {
        for (auto it = outer_fit_patterns_.begin(); it != outer_fit_patterns_.end();)
        {
            if (it->second.used <= gen - keep)
            {
#ifdef AMREX_USE_GPU
                pattern_store_.drop(it->second);
#endif
                it = outer_fit_patterns_.erase(it);
                n_evicted++;
            }
            else
            {
                ++it;
            }
        }
    }
    outer_fit_patterns_evicted_ = n_evicted;

#ifdef AMREX_USE_GPU
    //! Round 3, GPU (docs/r3-gpu-port.md, section 8): the new patterns to GPU memory, then every cell the address of its own
    std::vector<OuterFitPattern *> to_place;
    if (pattern_store_.tidy(outer_fit_patterns_))
    {
        for (auto &kv : outer_fit_patterns_)
            if (kv.second.chunk < 0) to_place.push_back(&kv.second);
    }
    else to_place = new_ptr;
    pattern_store_.add(to_place);
    cpuFor(static_cast<int>(ncells), [&](int q)
    {
        const CellRef &cr = refs[q];
        const OuterFitPattern &pat = *outer_fit_cache_[li_of[cr.ib]][cr.outer][cr.n].pat;
        LayerFitCell &c = L.cell[flat_of(cr)];
        c.stencil = pattern_store_.cells(pat);
        c.w9 = pattern_store_.w9(pat);
    });
    L.cell.upload();
#endif
}

void incFSI::FillInVelocityComponents(int lev)
{
    BL_PROFILE("FillInVelocityComponents()");

    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    bool poly = false;   //! ghost.cut_fit_cache = 3: the reduced fits (cutFits, applyVelocityFit)
    {
        int on = 0, verify = 0;
        cutFitCacheParams(on, verify);
        poly = (on == 3 && ghost_U.porder() == 3);
        if (on == 3) on = verify = 0;   //! as in FillInGhost
        ghost_U.setCutFitCache(on, verify);
        int don = 0, dverify = 0;
        cutFitDistributeParams(don, dverify);
        if (on && don) distributeCutFitWeights(lev, dverify == 1);
        if (on && don && cutFitRemote()) remoteEvalCutFits(lev, 0);
    }
    const amrex::iMultiFab *gcov = gridCover(lev);
    BL_PROFILE_VAR("FillInVelocityComponents()_cutcells", bl_cut);
    //! Round 3, OpenMP step 2: threaded as in FillInGhost (docs/r3-openmp.md, section 9). A cut-cell fit reads U only in
    //! fluid cells (pmask 1) and writes only its own ghost cell and its InterceptData: every thread count gives the same bits.
    const int nthreads = prepareFitThreads();
    int isolid = -1;
    for (auto &&solid : interfaces[lev])
    {
        isolid++;
        std::vector<CutCellBox> boxes;
        for (amrex::MFIter mfi(U[lev]); mfi.isValid(); ++mfi)
        {
            CutCellBox b;
            b.pmask = PMask[lev].const_array(mfi);
            if (gcov) b.cv = gcov->const_array(mfi);
            b.f = U[lev].array(mfi);
            b.vbx = (mfi.index() < static_cast<int>(grids[lev].size()) &&
                     grids[lev][mfi.index()] == mfi.validbox()) ? mfi.validbox() : amrex::Box();
            boxes.push_back(std::move(b));
        }
        std::vector<std::pair<int, InterceptData *>> items;   //! the cells for the direct fits
        if (poly)
        {
            //! Round 3, GPU step 4 (docs/r3-gpu-port.md, section 7): the cells with a fit in reduced form, as one kernel
            CutFits &F = cutFits(lev, isolid, p_int_bc[isolid] == amrex::LinOpBCType::Dirichlet);
            const int n = static_cast<int>(F.rec.size());
            if (static_cast<int>(offsets_U_.size()) <= lev) offsets_U_.resize(lev + 1);
            offsets_U_[lev].update(stencil_, U[lev]);
            const amrex::Long *const tab = offsets_U_[lev].data();
            const int W3 = offsets_U_[lev].blockSize();
            const auto vel_all = U[lev].arrays();
            const CutFitCell *const cell = F.cell.device();
            const std::uint16_t *const stencil = F.stencil.device();
            const double *const X = F.X.device(), *const basis = fitTables().f;
            double *const stress = F.stress.deviceForWriting(), *const moments = F.moments.deviceForWriting();
            const amrex::Real Mu = this->Mu;
            KernelFlag bad;   //! an infinite or undefined ghost velocity
            int *const bad_p = bad.ptr();
            threadForDynamic(n, 8, [=] AMREX_GPU_DEVICE(int q) noexcept
            {
                const CutFitCell &c = cell[q];
                if (!c.ok) return;
                amrex::Real *const u = vel_all[c.box].ptr(c.iv[0], c.iv[1], c.iv[2], 0);
                const amrex::Long ns = vel_all[c.box].ptr(c.iv[0], c.iv[1], c.iv[2], 1) - u;
                applyVelocityFit(u, ns, tab + static_cast<std::size_t>(c.box) * W3, basis, stencil + c.c0, c.N, c.m, X + c.x0, Mu,
                                 stress + static_cast<std::size_t>(cutfit::MAXC) * q, moments + static_cast<std::size_t>(CutFits::NM) * q);
                constexpr amrex::Real largest = std::numeric_limits<amrex::Real>::max();
                for (int a = 0; a < 3; a++)
                    if (!(amrex::Math::abs(u[a * ns]) <= largest)) KernelFlag::raise(bad_p);   //! also true for nan
            });
            F.stress.download();
            if (bad.raised())
            {
                for (int q = 0; q < n; q++)
                {
                    const amrex::Array4<amrex::Real> &Vel = boxes[F.cell[q].box].f;
                    const amrex::IntVect iv = F.cell[q].iv;
                    if (!F.cell[q].ok || (std::isfinite(Vel(iv, 0)) && std::isfinite(Vel(iv, 1)) && std::isfinite(Vel(iv, 2)))) continue;
                    ERROR_LOG
                        << "incFSI::FillInVelocityComponents:\ninf/nan in ghost vel"
                        << "\tcell:" << iv << "\n"
                        << "\t" << Vel(iv, 0) << ", " << Vel(iv, 1) << ", " << Vel(iv, 2) << "\n";
                    exit(1);
                }
            }
            F.seen |= 1;
            cpuFor(n, [&](int q)
            {
                if (!F.cell[q].ok) return;
                for (int i = 0; i < F.cell[q].m; i++) F.rec[q]->norm_shear_[i] = F.stress[static_cast<std::size_t>(cutfit::MAXC) * q + i];
            });
            for (const int q : F.direct) items.emplace_back(F.cell[q].box, F.rec[q]);
        }
        else
        {
            for (amrex::MFIter mfi(U[lev]); mfi.isValid(); ++mfi)
                for (auto &idt : solid->getInterceptData()[mfi]) items.emplace_back(mfi.LocalIndex(), &idt);
        }
        const long nitems = static_cast<long>(items.size());
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nitems > 1)
#endif
        {
            ghostVelocity &gU = ghostUOf(amrex::OpenMP::get_thread_num());
#ifdef AMREX_USE_OMP
#pragma omp for schedule(dynamic, 8)
#endif
            for (long n = 0; n < nitems; n++)
            {
                const CutCellBox &b = boxes[items[n].first];
                InterceptData &idt = *items[n].second;
                amrex::Array4<amrex::Real> const &Vel = b.f;
                gU.fillGhostVelocity(idt, b.pmask, Vel, grids[lev], dx, prob_lo, Mu, b.vbx, gcov ? &b.cv : nullptr);

                bool contains_nan = false;
                {
                    amrex::Real ug = Vel(idt.cellid_, 0);
                    amrex::Real vg = Vel(idt.cellid_, 1);
                    amrex::Real wg = Vel(idt.cellid_, 2);
                    if (std::isnan(ug) || std::isinf(ug))
                    {
                        contains_nan = true;
                    }
                    else if (std::isnan(vg) || std::isinf(vg))
                    {
                        contains_nan = true;
                    }
                    else if (std::isnan(wg) || std::isinf(wg))
                    {
                        contains_nan = true;
                    }

                    if (contains_nan)
                    {
#ifdef AMREX_USE_OMP
#pragma omp critical(incfsi_fatal)
#endif
                        {
                            ERROR_LOG
                                << "incFSI::FillInVelocityComponents:\ninf/nan in ghost vel"
                                << "\tcell:" << idt.cellid_ << "\n"
                                << "\t" << ug << ", " << vg << ", " << wg << "\n";
                            exit(1);
                        }
                    }
                }
            }
        }
    }
    gatherFitThreadCounters();
    reportOrderDrops(lev, 0);

    BL_PROFILE_VAR_STOP(bl_cut);
    cutFitCacheLog(ghost_U, "U", WriteLogNow);

    //! The layer fits read U only within +-stencil_ cells of a valid cell, so the exchanges
    //! between layers need only stencil_ ghost cells (ghost.layer_fill_ngrow, default stencil_;
    //! -1 = all ghost cells, the original). The exchange after the last layer is always full,
    //! so U leaves this function exactly as before.
    static int layer_ngrow = -2;
    if (layer_ngrow == -2)
    {
        layer_ngrow = stencil_;
        amrex::ParmParse ppg("ghost");
        ppg.query("layer_fill_ngrow", layer_ngrow);
    }

    INCFSI_PROF_SYNC("SYNC_FIVC_cut");
    {
        BL_PROFILE("FIVC_cut_exchange");
        CollocatedVelBoundaryConditions(lev, LAYERS > 0 ? layer_ngrow : -1);
    }

    //! A4: cache the outer-layer fit weights for the passes that share one geometry
    //! (ghost.outer_fit_cache, default 1; PORDER == 3 only). First pass: exact fit as before plus weights;
    //! later passes: weighted sums of the stencil velocities. ghost.outer_fit_cache_verify = 1
    //! recomputes the fit on cached passes and logs the max difference (diagnostic).
    static int fit_cache = -1, fit_verify = 0;
    if (fit_cache == -1)
    {
        //! default on since 2026-10-07 (200-step check: 8.6e-13 vs uncached, 1.6e-11 vs the original);
        //! ghost.outer_fit_cache = 0 restores the original per-pass fits
        fit_cache = 1;
        amrex::ParmParse ppg("ghost");
        ppg.query("outer_fit_cache", fit_cache);
        ppg.query("outer_fit_cache_verify", fit_verify);
    }
    const bool use_cache = (fit_cache == 1) && (ghost_U.porder() == 3);
    //! R1-1: ghost.outer_fit_patterns (default 1) reuses fits by stencil pattern where the offsets are exact
    //! (docs/r1-1-outer-fit-pattern-reuse.md); 0 restores the per-cell A4 cache and the distribution below
    static int fit_patterns = -1;
    if (fit_patterns == -1)
    {
        fit_patterns = 1;
        amrex::ParmParse ppg("ghost");
        ppg.query("outer_fit_patterns", fit_patterns);
    }
    //! ghost.outer_fit_reduced (default 1 in GPU builds, 0 in CPU builds): the fits in reduced form, without the dictionary
    //! (makeLayerFits). Round-off against the other forms; exact offsets are not needed
    static int fit_reduced = -1;
    if (fit_reduced == -1)
    {
#ifdef AMREX_USE_GPU
        fit_reduced = 1;
#else
        fit_reduced = 0;
#endif
        amrex::ParmParse ppg("ghost");
        ppg.query("outer_fit_reduced", fit_reduced);
    }
    const bool use_reduced = use_cache && fit_patterns == 1 && fit_reduced == 1 && !fit_verify;
    const bool use_patterns = use_cache && fit_patterns == 1 && !use_reduced && outerFitOffsetsExact(lev);
    if (use_cache)
    {
        const long epoch = (static_cast<int>(geom_epoch_.size()) > lev) ? geom_epoch_[lev] : 0;
        if (outer_fit_cache_epoch_ != epoch || outer_fit_cache_lev_ != lev
            || static_cast<int>(outer_fit_cache_.size()) != PMask[lev].local_size())
        {
            outer_fit_cache_.assign(PMask[lev].local_size(), std::vector<std::vector<OuterFitEntry>>(LAYERS));
            outer_fit_cache_epoch_ = epoch;
            outer_fit_cache_lev_ = lev;
            outer_deficient_cells_ = 0;
            or_epoch_ = -1;   //! the remote plan belonged to the entries just discarded
            if (use_reduced) makeLayerFits(lev);
            if (use_patterns) assignOuterFitPatterns(lev);

            static int pattern_stats = -1;
            if (pattern_stats == -1)
            {
                pattern_stats = 0;
                amrex::ParmParse ppg("ghost");
                ppg.query("outer_fit_pattern_stats", pattern_stats);
            }
            if (pattern_stats == 1 && !use_reduced) OuterFitPatternStats(lev);
        }
    }
    //! ghost.outer_fit_distribute = 1: weights of a new geometry computed on all ranks (distributeOuterFitWeights);
    //! the first pass then applies them like the later passes (round-off change: w.b instead of the direct solve).
    //! Default: on with more than one rank (200-step check at np 32 passed, docs/design_fit_distribute.md); off on one
    //! rank, where it only adds overhead. ghost.outer_fit_distribute = 0 restores the A4 first pass.
    static int fit_dist = -1, fit_dist_verify = 0;
    if (fit_dist == -1)
    {
        fit_dist = (amrex::ParallelDescriptor::NProcs() > 1) ? 1 : 0;
        amrex::ParmParse ppg("ghost");
        ppg.query("outer_fit_distribute", fit_dist);
        ppg.query("outer_fit_distribute_verify", fit_dist_verify);
    }
    //! ghost.outer_fit_remote (default 1): with the distribution, the helpers keep the weights and evaluate the fits layer
    //! by layer (exact: the same products on the same data); 0 ships the weights to the owners
    static int fit_remote = -1;
    if (fit_remote == -1)
    {
        fit_remote = 1;
        amrex::ParmParse ppg("ghost");
        ppg.query("outer_fit_remote", fit_remote);
    }
    long n_dist = 0;
    //! with R1-1 every entry already has its pattern's weights: nothing to distribute
    if (use_cache && fit_dist == 1 && !use_patterns && !use_reduced) n_dist = distributeOuterFitWeights(lev, fit_dist_verify == 1, fit_remote == 1);
    const bool outer_remote = use_cache && !use_patterns && !use_reduced && fit_dist == 1 && fit_remote == 1 && fit_dist_verify != 1
                              && or_epoch_ == outer_fit_cache_epoch_ && or_lev_ == lev;
    amrex::Real verify_maxdiff = 0.0;
    long n_cached = 0, n_computed = 0, n_deficient = 0;
    std::vector<double> tmp_w;

    BL_PROFILE_VAR("FillInVelocityComponents()_outerlayers", bl_outer);
    BL_PROFILE_VAR_NS("FIVC_layer_work", bl_fivc_work);
    BL_PROFILE_VAR_NS("FIVC_layer_exchange", bl_fivc_exch);
    for (int outer = 0; outer < LAYERS; outer++)
    {
        BL_PROFILE_VAR_START(bl_fivc_work);
        if (outer_remote) remoteEvalOuterLayer(lev, outer);
        if (use_reduced || (use_patterns && !fit_verify))
        {
            //! Round 3, GPU step 4 (docs/r3-gpu-port.md, section 7): the layer's cells as one kernel over a flat list. A cell
            //! of layer `outer` reads U only in cells that pass ghostVelocity::inOuterLayerStencil(outer, pmask): fluid, cut
            //! cells and the earlier layers, never a cell of its own layer; it writes only its own U
            LayerFits &L = layer_fits_;
            L.offsets.update(stencil_, U[lev]);
            const amrex::Long *const tab = L.offsets.data();
            const int W3 = L.offsets.blockSize();
            const auto vel_all = U[lev].arrays();
            const int n = L.begin[outer + 1] - L.begin[outer];
            const LayerFitCell *const cell = L.cell.device() + L.begin[outer];
            const bool reduced = L.reduced;
            const int NW = (W3 + 31) / 32;
            const std::uint32_t *const bits = reduced ? L.bits.device() + static_cast<std::size_t>(NW) * L.begin[outer] : nullptr;
            const double *const X = reduced ? L.X.device() + static_cast<std::size_t>(LayerFits::NX) * L.begin[outer] : nullptr;
            const double *const basis = reduced ? fitTables().f : nullptr;
            threadForDynamic(n, 32, [=] AMREX_GPU_DEVICE(int q) noexcept
            {
                const LayerFitCell &c = cell[q];
#if defined(__GNUC__) && !defined(AMREX_USE_GPU)
                //! R1-1b: start loading the next cell's weights while this cell is summed (about 10 KB per cell, from a
                //! dictionary far larger than the caches). A hint to the processor only: no effect on any value
                if (!reduced && q + 1 < n && cell[q + 1].N > 0)
                {
                    const char *a = reinterpret_cast<const char *>(cell[q + 1].w9);
                    for (int l = 0; l < 8; l++) __builtin_prefetch(a + 64 * l);
                    __builtin_prefetch(cell[q + 1].stencil);
                }
#endif
                amrex::Real *const u = vel_all[c.box].ptr(c.iv[0], c.iv[1], c.iv[2], 0);
                const amrex::Long ns = vel_all[c.box].ptr(c.iv[0], c.iv[1], c.iv[2], 1) - u;
                const amrex::Long *const t = tab + static_cast<std::size_t>(c.box) * W3;
                if (reduced && !c.w9)
                    applyReducedLayerFit(u, ns, t, basis, bits + static_cast<std::size_t>(q) * NW, NW, X + static_cast<std::size_t>(LayerFits::NX) * q);
                else
                    applyLayerFit(u, ns, t, c.stencil, c.w9, c.N);
            });
            amrex::Gpu::streamSynchronize();
            n_cached += n;
        }
        else
        {
        //! Round 3, OpenMP step 2 (docs/r3-openmp.md, section 9): the layer's cells, listed across the rank's boxes, are
        //! shared among the threads cell by cell, each thread with its own fit object. A cell of layer `outer` reads U
        //! only in cells that pass ghostVelocity::inOuterLayerStencil(outer, pmask): fluid, cut cells and the earlier
        //! layers, never a cell of its own layer (pmask 100 + outer); it writes only its own U and its own cache entry.
        //! So every thread count gives the same bits. The counters are integer sums, the verify difference a maximum.
        struct LayerBox
        {
            amrex::Array4<int> pmask;
            amrex::Array4<amrex::Real> vel;
            const std::vector<amrex::IntVect> *cells;
            std::vector<OuterFitEntry> *entries;
            std::vector<amrex::Long> tab;   //! R1-1b: offsets of the stencil block cells in this box's U
            amrex::Long ns = 0;             //! U's component stride
        };
        std::vector<LayerBox> lboxes;
        std::vector<std::pair<int, int>> litems;   //! (box in lboxes, cell in its layer list)
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            LayerBox lb;
            lb.pmask = PMask[lev].array(mfi);
            lb.vel = U[lev].array(mfi);
            auto &Index_Additional_Layers = Index_Additional_Layers_LD[lev][mfi];
            lb.cells = &Index_Additional_Layers[outer];
            lb.entries = nullptr;
            if (use_cache)
            {
                auto &entries = outer_fit_cache_[mfi.LocalIndex()][outer];
                if (entries.size() != Index_Additional_Layers[outer].size())
                {
                    entries.assign(Index_Additional_Layers[outer].size(), OuterFitEntry());
                }
                lb.entries = &entries;
                //! R1-1b: offsets of the stencil block cells in this box's U, and U's component stride (for the pattern
                //! weights), read from element addresses at the box's first valid cell
                if (use_patterns)
                {
                    const amrex::Box vbx = mfi.validbox();
                    const amrex::IntVect c0 = vbx.smallEnd();
                    ghostVelocity::outerFitOffsetTable(stencil_, U[lev].const_array(mfi), c0, lb.tab);
                    lb.ns = lb.vel.ptr(c0[0], c0[1], c0[2], 1) - lb.vel.ptr(c0[0], c0[1], c0[2], 0);
                }
            }
            const int ib = static_cast<int>(lboxes.size());
            for (int n = 0; n < static_cast<int>(lb.cells->size()); n++) litems.emplace_back(ib, n);
            lboxes.push_back(std::move(lb));
        }
        const long nl = static_cast<long>(litems.size());
#ifdef AMREX_USE_OMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nl > 1) reduction(+ : n_cached, n_computed, n_deficient) reduction(max : verify_maxdiff)
#endif
        {
            ghostVelocity &gU = ghostUOf(amrex::OpenMP::get_thread_num());
#ifdef AMREX_USE_OMP
#pragma omp for schedule(dynamic, 32)
#endif
            for (long q = 0; q < nl; q++)
            {
                LayerBox &lb = lboxes[litems[q].first];
                const size_t n = static_cast<size_t>(litems[q].second);
                amrex::Array4<int> const &pmask = lb.pmask;
                amrex::Array4<amrex::Real> const &Vel = lb.vel;
                amrex::IntVect cell = (*lb.cells)[n];

                if (!use_cache)
                {
                    gU.setOuterLayerData(outer, cell, pmask, Vel, dx, prob_lo);
                    gU.fillOuterLayerVelocity(outer, cell, Vel);
                    if (gU.outerFitDeficient()) n_deficient++;
                    continue;
                }

                OuterFitEntry &e = (*lb.entries)[n];
                if (e.valid && e.remote)
                {
                    //! written by remoteEvalOuterLayer
                    AMREX_ALWAYS_ASSERT(outer_remote);
                    n_cached++;
                }
                else if (e.valid)
                {
                    if (e.pat)
                    {
                        AMREX_ASSERT(Vel.contains(cell[0] - stencil_, cell[1] - stencil_, cell[2] - stencil_) &&
                                     Vel.contains(cell[0] + stencil_, cell[1] + stencil_, cell[2] + stencil_));
                        applyLayerFit(Vel.ptr(cell, 0), lb.ns, lb.tab.data(), e.pat->cells.data(), e.pat->w9.data(),
                                      static_cast<int>(e.pat->cells.size()));
                    }
                    else ghostVelocity::applyCachedFit(cell, Vel, e.pts, e.w);
                    n_cached++;
                    if (fit_verify)
                    {
                        const amrex::Real c0 = Vel(cell, 0), c1 = Vel(cell, 1), c2 = Vel(cell, 2);
                        gU.setOuterLayerData(outer, cell, pmask, Vel, dx, prob_lo);
                        gU.fillOuterLayerVelocity(outer, cell, Vel);
                        verify_maxdiff = std::max({verify_maxdiff, std::abs(Vel(cell, 0) - c0),
                                                   std::abs(Vel(cell, 1) - c1), std::abs(Vel(cell, 2) - c2)});
                        Vel(cell, 0) = c0; Vel(cell, 1) = c1; Vel(cell, 2) = c2;   // keep the cached result
                    }
                }
                else
                {
                    gU.setOuterLayerData(outer, cell, pmask, Vel, dx, prob_lo, &e.pts);
                    gU.fillOuterLayerVelocityWithWeights(cell, Vel, e.w);
                    if (gU.outerFitDeficient()) n_deficient++;
                    e.valid = true;
                    n_computed++;
                }
            }
        }
        }
        BL_PROFILE_VAR_STOP(bl_fivc_work);
        INCFSI_PROF_SYNC("SYNC_FIVC_layer");
        BL_PROFILE_VAR_START(bl_fivc_exch);
        CollocatedVelBoundaryConditions(lev, outer < LAYERS - 1 ? layer_ngrow : -1);
        BL_PROFILE_VAR_STOP(bl_fivc_exch);
    }
    BL_PROFILE_VAR_STOP(bl_outer);
    reportOuterDeficient(lev, use_cache ? outer_deficient_cells_ + n_deficient : n_deficient);

    if (use_cache && WriteLogNow)
    {
        amrex::ParallelDescriptor::ReduceLongSum(n_cached);
        amrex::ParallelDescriptor::ReduceLongSum(n_computed);
        if (fit_verify) amrex::ParallelDescriptor::ReduceRealMax(verify_maxdiff);
        // amrex::PrintToFile("log") << "outer fit cache: " << n_cached << " cached, " << n_computed << " computed";
        // if (n_dist > 0)
        // {
            // amrex::PrintToFile("log") << ", distributed " << n_dist << " (max " << fit_dist_max_ << " per rank)";
            // if (fit_dist_verify == 1) amrex::PrintToFile("log") << ", max |w_dist - w_owner| " << fit_dist_verify_;
        // }
        // if (fit_verify) amrex::PrintToFile("log") << ", max |cached - recomputed| " << verify_maxdiff;
        // amrex::PrintToFile("log") << "\n";
        (void)n_dist; // only used by the commented log line above
    }
}

void incFSI::ComputeForces(int RKStage)
{
    if (computeFourier)
    {
        ComputeForcesAndFourier(RKStage);
        return;
    }

    int lev = finest_level;

    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    //! define a struct of required data so that the sorting can be efficient
    struct cut_face_data
    {
        amrex::Real x_loc, y_loc, p_loc, x_visc_loc, y_visc_loc, nx_loc, ny_loc;
        int tag; // 0 if ghost, 1 if valid
    };

    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        solid->FPx = 0.0;
        solid->FPy = 0.0;
        solid->FVx = 0.0;
        solid->FVy = 0.0;
        solid->MomP_z = 0.0;
        solid->MomV_z = 0.0;
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &P = Pressure[lev].const_array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! compute force only if any cut cells are present
            if (!icpt_data.empty())
            {
                // each cut cell will have atleast 1 cut.. so reserve that much space
                int npts = icpt_data.size();
                std::vector<cut_face_data> cfdata_vec;
                cfdata_vec.reserve(npts);

                bool ghost_cut_present = false;

                //! collect cut data in vector
                for (auto &&idt : icpt_data)
                {
                    if (!bx.contains(idt.cellid_))
                    {
                        ghost_cut_present = true;
                    }

                    for (int i = 0; i < idt.n_intercepts; i++)
                    {
                        int i0 = idt.cellid_[0], j0 = idt.cellid_[1], k0 = 0;
                        cut_face_data cfdata;
                        if (idt.type_[i] == 0)
                        {
                            cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5 - idt.frac_[i]);
                            cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5);

                            //! P_Int using wt avg if Do not want Least-Squares
                            if (!PInt_LS)
                            {
                                if (idt.frac_[i] > 0.0)
                                {
                                    idt.P_Int[i] = idt.frac_[i] * P(i0 - 1, j0, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                }
                                else
                                {
                                    idt.P_Int[i] = -idt.frac_[i] * P(i0 + 1, j0, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                }
                            }
                        }
                        else if (idt.type_[i] == 1)
                        {
                            cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5);
                            cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5 - idt.frac_[i]);

                            //! P_Int using wt avg if Do not want Least-Squares
                            if (!PInt_LS)
                            {
                                if (idt.frac_[i] > 0.0)
                                {
                                    idt.P_Int[i] = idt.frac_[i] * P(i0, j0 - 1, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                }
                                else
                                {
                                    idt.P_Int[i] = -idt.frac_[i] * P(i0, j0 + 1, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                }
                            }                            
                        }
                        cfdata.p_loc = idt.P_Int[i];
                        cfdata.x_visc_loc = idt.X_Visc_Int[i];
                        cfdata.y_visc_loc = idt.Y_Visc_Int[i];

                        amrex::Real nx = idt.psix_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                        amrex::Real ny = idt.psiy_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                        cfdata.nx_loc = nx;
                        cfdata.ny_loc = ny;

                        //! add tag for ghost and valid cut
                        if (bx.contains(idt.cellid_))
                        {
                            cfdata.tag = 1;
                        }
                        else
                        {
                            cfdata.tag = 0;
                        }

                        cfdata_vec.push_back(std::move(cfdata));
                    }
                }

                //! sort all collected values
                amrex::Real delx, dely, dist;
                {
                    unsigned int i0 = 0;
                    for (size_t j = 0; j < cfdata_vec.size() - 1; j++)
                    {
                        amrex::Real dist_min = 1.0e10;
                        for (size_t i = j; i < cfdata_vec.size() - 1; i++)
                        {
                            delx = cfdata_vec[i + 1].x_loc - cfdata_vec[j].x_loc;
                            dely = cfdata_vec[i + 1].y_loc - cfdata_vec[j].y_loc;
                            dist = std::hypot(delx, dely);
                            if (dist < dist_min)
                            {
                                dist_min = dist;
                                i0 = i + 1;
                            }
                        }
    
                        if (i0 != j + 1)
                        {
                            std::swap(cfdata_vec[j + 1], cfdata_vec[i0]);
                        }
                    }
                }

                //! if the sorting begins at some intermediate pt and we move in certain direction
                //! find distance between pts.. if it is > 2*dx => there is change of dir
                //! => all entries after that pt should be before 1st pt.. (as those will be on other side of begining pt)
                //! this is needed only if interface is divided by boxes .. so check if ghost present
                if (ghost_cut_present)
                {
                    amrex::Real dist_max = 2.0 * dx[0];
                    unsigned int i0 = 0;
                    for (size_t j = 0; j < cfdata_vec.size() - 1; j++)
                    {
                        delx = cfdata_vec[j].x_loc - cfdata_vec[j + 1].x_loc;
                        dely = cfdata_vec[j].y_loc - cfdata_vec[j + 1].y_loc;
                        dist = std::hypot(delx, dely);
                        if (dist > dist_max)
                        {
                            dist_max = dist;
                            i0 = j;
                        }
                    }

                    //! check the i0+1 pt and 0th pt dist
                    amrex::Real dist = std::hypot(cfdata_vec[i0 + 1].x_loc - cfdata_vec[0].x_loc, cfdata_vec[i0 + 1].y_loc - cfdata_vec[0].y_loc);

                    if (dist < 2.0 * dx[0]) //! => the 0th pt and i0 + 1 pts should be nbrs
                    {
                        std::vector<cut_face_data> cfdata_vec_temp(cfdata_vec.size());
                        int n = 0;
                        //! place the last entries in reverse order at the begining
                        for (size_t i = cfdata_vec.size() - 1; i > i0; i--)
                        {
                            cfdata_vec_temp[n] = cfdata_vec[i];
                            n++;
                        }

                        for (size_t i = 0; i <= i0; i++)
                        {
                            cfdata_vec_temp[i + n] = cfdata_vec[i];
                        }
                        //! copy temp data to cfdata_vec
                        cfdata_vec = cfdata_vec_temp;
                    }
                }

                //! compute forces
                //! if the interface is divided by boxes there will be ghost data present
                //! 1st and last will belong to ghost
                //! if any additional then check tag
                if (ghost_cut_present)
                {
                    for (size_t i = 1; i < cfdata_vec.size() - 1; i++)
                    {
                        if (cfdata_vec[i].tag == 1)
                        {
                            amrex::Real ds1 = 0.0, ds2 = 0.0;

                            ds1 = std::hypot(cfdata_vec[i + 1].x_loc - cfdata_vec[i].x_loc, cfdata_vec[i + 1].y_loc - cfdata_vec[i].y_loc);
                            ds2 = std::hypot(cfdata_vec[i].x_loc - cfdata_vec[i - 1].x_loc, cfdata_vec[i].y_loc - cfdata_vec[i - 1].y_loc);

                            amrex::Real fact = (ds1 + ds2) * 0.5;
                            amrex::Real fpx = cfdata_vec[i].p_loc * cfdata_vec[i].nx_loc * fact;
                            amrex::Real fpy = cfdata_vec[i].p_loc * cfdata_vec[i].ny_loc * fact;
                            amrex::Real fvx = cfdata_vec[i].x_visc_loc * fact;
                            amrex::Real fvy = cfdata_vec[i].y_visc_loc * fact;

                            solid->FPx += fpx;
                            solid->FPy += fpy;
                            solid->FVx -= fvx;
                            solid->FVy -= fvy;
                            solid->MomP_z += (cfdata_vec[i].x_loc - solid->Xcp()) * fpy;
                            solid->MomP_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * fpx;
                            solid->MomV_z += (cfdata_vec[i].x_loc - solid->Xcp()) * (-fvy);
                            solid->MomV_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * (-fvx);
                        }
                    }
                }
                //! if the entire interface is within a single box => no ghost data
                //! and the 1st and last cuts are the nbrs
                else
                {
                    for (size_t i = 0; i < cfdata_vec.size(); i++)
                    {
                        amrex::Real ds1 = 0.0, ds2 = 0.0;

                        if (i == 0)
                        {
                            ds2 = std::hypot(cfdata_vec[i].x_loc - cfdata_vec[cfdata_vec.size() - 1].x_loc, cfdata_vec[i].y_loc - cfdata_vec[cfdata_vec.size() - 1].y_loc);
                        }
                        else
                        {
                            ds2 = std::hypot(cfdata_vec[i].x_loc - cfdata_vec[i - 1].x_loc, cfdata_vec[i].y_loc - cfdata_vec[i - 1].y_loc);
                        }
                        if (i == cfdata_vec.size() - 1)
                        {
                            ds1 = std::hypot(cfdata_vec[0].x_loc - cfdata_vec[i].x_loc, cfdata_vec[0].y_loc - cfdata_vec[i].y_loc);
                        }
                        else
                        {
                            ds1 = std::hypot(cfdata_vec[i + 1].x_loc - cfdata_vec[i].x_loc, cfdata_vec[i + 1].y_loc - cfdata_vec[i].y_loc);
                        }

                        amrex::Real fact = (ds1 + ds2) * 0.5;
                        amrex::Real fpx = cfdata_vec[i].p_loc * cfdata_vec[i].nx_loc * fact;
                        amrex::Real fpy = cfdata_vec[i].p_loc * cfdata_vec[i].ny_loc * fact;
                        amrex::Real fvx = cfdata_vec[i].x_visc_loc * fact;
                        amrex::Real fvy = cfdata_vec[i].y_visc_loc * fact;

                        solid->FPx += fpx;
                        solid->FPy += fpy;
                        solid->FVx -= fvx;
                        solid->FVy -= fvy;
                        solid->MomP_z += (cfdata_vec[i].x_loc - solid->Xcp()) * fpy;
                        solid->MomP_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * fpx;
                        solid->MomV_z += (cfdata_vec[i].x_loc - solid->Xcp()) * (-fvy);
                        solid->MomV_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * (-fvx);
                    }
                }
            }
        }
        //! sum forces computed over all procs
        amrex::ParallelDescriptor::ReduceRealSum(solid->FPx);
        amrex::ParallelDescriptor::ReduceRealSum(solid->FPy);
        amrex::ParallelDescriptor::ReduceRealSum(solid->FVx);
        amrex::ParallelDescriptor::ReduceRealSum(solid->FVy);
        amrex::ParallelDescriptor::ReduceRealSum(solid->MomP_z);
        amrex::ParallelDescriptor::ReduceRealSum(solid->MomV_z);

        std::string force_file = "Output/forces_" + std::to_string(nsolid) + ".dat";
        if (amrex::ParallelDescriptor::IOProcessor() && RKStage == 2)
        {
            std::ofstream ofs(force_file, std::ofstream::out | std::ofstream::app);
            ofs.flags(std::ios::dec | std::ios::scientific);
            ofs.precision(6);
            ofs << Time << "\t" << solid->FPx << "\t" << solid->FPy << "\t"
                << solid->FVx << "\t" << solid->FVy << "\t"
                << solid->MomP_z << "\t" << solid->MomV_z << "\t"
                << solid->ddt_xcp() << "\t" << solid->ddt_ycp() << "\t" << solid->ddt_thetacp() << "\t" 
                << solid->Xcp() << "\t" << solid->Ycp() << "\t" << solid->Thetacp() << "\n";

            ofs.close();
        }

        nsolid++;
    }
}

//! NOT USED
void incFSI::ComputeForcesAndFourier(int RKStage)
{
    /*
    const amrex::Real *prob_lo = geom_.ProbLo();
    const amrex::Real *dx = geom_.CellSize();

    //! define a struct of required data so that the sorting can be efficient
    struct cut_face_data
    {
        amrex::Real x_loc, y_loc, p_loc, x_visc_loc, y_visc_loc, nx_loc, ny_loc;
    };

    int nsolid = 0;
    for (auto &&solid : interfaces)
    {
        solid->FPx = 0.0;
        solid->FPy = 0.0;
        solid->FVx = 0.0;
        solid->FVy = 0.0;
        solid->MomP_z = 0.0;
        solid->MomV_z = 0.0;

        //! total no of cut pts on a process
        int ncuts = 0;
        int local_npts = 0;
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! this will include ghost cuts also..
            if (!icpt_data.empty())
            {
                ncuts += icpt_data.size();
            }
        }

        std::vector<cut_face_data> cfdata_vec;
        cfdata_vec.reserve(ncuts);

        //! collect local cut face data into vector
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! compute force only if any cut cells are present
            if (!icpt_data.empty())
            {
                //! collect cut data in vector
                for (auto &&idt : icpt_data)
                {
                    //! exclude the ghost cut cells
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            int i0 = idt.cellid_[0], j0 = idt.cellid_[1], k0 = 0;
                            cut_face_data cfdata;
                            if (idt.type_[i] == 0)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5 - idt.frac_[i]);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0 - 1, j0, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0 + 1, j0, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            else if (idt.type_[i] == 1)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5 - idt.frac_[i]);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0, j0 - 1, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0, j0 + 1, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            cfdata.p_loc = idt.P_Int[i];
                            cfdata.x_visc_loc = idt.X_Visc_Int[i];
                            cfdata.y_visc_loc = idt.Y_Visc_Int[i];

                            amrex::Real nx = idt.psix_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            amrex::Real ny = idt.psiy_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            cfdata.nx_loc = nx;
                            cfdata.ny_loc = ny;

                            cfdata_vec.push_back(std::move(cfdata));
                            local_npts++;
                        }
                    }
                }
            }
        }

        //! collect all cfdata_vec into I/O process !//
        int global_npts;
        int nprocs = amrex::ParallelDescriptor::NProcs();
        MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();
        std::vector<cut_face_data> cfdata_global;

        {
            //! get total number of cuts
            MPI_Allreduce(&local_npts, &global_npts, 1, MPI_INT, MPI_SUM, globalComm);

            //! array of local number of cuts
            int local_size_per_proc[nprocs];
            MPI_Allgather(&local_npts, 1, MPI_INT, local_size_per_proc, 1, MPI_INT, globalComm);

            //! the begining index on each process
            int disp[nprocs];
            int proc_begin_ = 0;
            for (int i = 0; i < amrex::ParallelDescriptor::MyProc(); ++i)
            {
                proc_begin_ += local_size_per_proc[i];
            }
            MPI_Allgather(&proc_begin_, 1, MPI_INT, disp, 1, MPI_INT, globalComm);

            //! as we are transfering struct... need a custum data type
            // 1- Here, create all the properties to call MPI_Type_create_struct
            int ndata = 7;
            MPI_Aint displacements[ndata] = {
                offsetof(cut_face_data, x_loc),
                offsetof(cut_face_data, y_loc),
                offsetof(cut_face_data, p_loc),
                offsetof(cut_face_data, x_visc_loc),
                offsetof(cut_face_data, y_visc_loc),
                offsetof(cut_face_data, nx_loc),
                offsetof(cut_face_data, ny_loc)
            };
            int block_lengths[ndata] = {1, 1, 1, 1, 1, 1, 1};
            MPI_Datatype types[ndata] = {
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE
            };
            MPI_Datatype custom_dt;

            // 2- Create the type, and commit it
            MPI_Type_create_struct(ndata, block_lengths, displacements, types, &custom_dt);
            MPI_Type_commit(&custom_dt);

            //! gather all data on I/o process
            //! the last and first entry is same so global_npts + 1 size
            cfdata_global.resize(global_npts + 1);
            MPI_Gatherv(cfdata_vec.data(), local_npts, custom_dt, 
                        cfdata_global.data(), local_size_per_proc, disp, custom_dt, 
                        amrex::ParallelDescriptor::IOProcessorNumber(), globalComm);

        }

        //! compute forces and Fourier terms on I/O process
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            amrex::RealArray origin = solid->getOrigin();

            amrex::Real dist_min = 1.0E10;
            amrex::Real dist, delx, dely;
            std::vector<amrex::Real> Len_loc(global_npts + 1);
            int j_ = -100;
            int NUM_TOTAL = global_npts;
            for (int i = 0; i < NUM_TOTAL; i++)
            {
                delx = (cfdata_global[i].x_loc - origin[0]);
                dely = (cfdata_global[i].y_loc - origin[1]);
                dist = std::hypot(delx, dely);

                // only for points *above* the axis.....
                if (dely * cos(solid->Thetacp()) - delx * sin(solid->Thetacp()) > 0)
                {
                    if (dist < dist_min)
                    {
                        dist_min = dist;
                        j_ = i;
                    }
                }
            }
            if (j_ < 0)
            {
                amrex::PrintToFile("log") << "\nProblem finding closest neighbor to axis.\n";
                amrex::PrintToFile("log") << "origin : (" << origin[0] << ", " << origin[1] << ")\n";
                amrex::PrintToFile("log") << "The index found is j_ " << j_ << "\n";
                amrex::PrintToFile("log") << dist << "\t" << dist_min << "\n";
                exit(1);
            }
            else if (j_ != 0)
            {
                std::swap(cfdata_global[0], cfdata_global[j_]);
            }

            Len_loc[0] = dist_min;
            j_ = 0;

            do
            {
                dist_min = 1.0E10;
                int i0 = -100;
                for (int i = j_; i < NUM_TOTAL - 1; i++)
                {
                    delx = (cfdata_global[i + 1].x_loc - cfdata_global[j_].x_loc);
                    dely = (cfdata_global[i + 1].y_loc - cfdata_global[j_].y_loc);
                    dist = std::hypot(delx, dely);
                    if (dist < dist_min)
                    {
                        dist_min = dist;
                        i0 = i + 1;
                    }
                }

                if (i0 != j_ + 1 && i0 > 0)
                {
                    std::swap(cfdata_global[j_+1], cfdata_global[i0]);
                }

                Len_loc[j_ + 1] = Len_loc[j_] + dist_min;
                j_++;

            } while (j_ < NUM_TOTAL-1);

            {
                delx = (cfdata_global[NUM_TOTAL - 1].x_loc - cfdata_global[0].x_loc);
                dely = (cfdata_global[NUM_TOTAL - 1].y_loc - cfdata_global[0].y_loc);
                Len_loc[NUM_TOTAL] = Len_loc[NUM_TOTAL - 1] + std::hypot(delx, dely);

                cfdata_global[NUM_TOTAL].x_loc = cfdata_global[0].x_loc;
                cfdata_global[NUM_TOTAL].y_loc = cfdata_global[0].y_loc;
                cfdata_global[NUM_TOTAL].p_loc = cfdata_global[0].p_loc;
                cfdata_global[NUM_TOTAL].x_visc_loc = cfdata_global[0].x_visc_loc;
                cfdata_global[NUM_TOTAL].y_visc_loc = cfdata_global[0].y_visc_loc;
                cfdata_global[NUM_TOTAL].nx_loc = cfdata_global[0].nx_loc;
                cfdata_global[NUM_TOTAL].ny_loc = cfdata_global[0].ny_loc;
            }

            //! Modal analysis
            // First find radius
            std::vector<double> Rad (NUM_TOTAL + 1);
            std::vector<double> theta (NUM_TOTAL + 1);
            std::vector<double> FPl_x (NUM_TOTAL + 1);
            std::vector<double> FPl_y (NUM_TOTAL + 1);
            std::vector<double> Fvl_x (NUM_TOTAL + 1);
            std::vector<double> Fvl_y (NUM_TOTAL + 1);
            std::vector<double> Moml_Pz (NUM_TOTAL + 1);
            std::vector<double> Moml_Vz (NUM_TOTAL + 1);

            for (int i = 0; i <= NUM_TOTAL; i++)
            {
                theta[i] = 2.0 * M_PI * Len_loc[i] / Len_loc[NUM_TOTAL];
                delx = cfdata_global[i].x_loc - solid->Xcp();
                dely = cfdata_global[i].y_loc - solid->Ycp();
                Rad[i] = std::hypot(delx, dely);
                // normal points inwards and hence the negative signs
                FPl_x[i] = cfdata_global[i].p_loc * cfdata_global[i].nx_loc;
                FPl_y[i] = cfdata_global[i].p_loc * cfdata_global[i].ny_loc;
                Fvl_x[i] = -cfdata_global[i].x_visc_loc;
                Fvl_y[i] = -cfdata_global[i].y_visc_loc;

                // normals are negative, moment is r X F = xF_y - yF_x
                Moml_Pz[i] = delx * FPl_y[i];
                Moml_Pz[i] -= dely * FPl_x[i];

                Moml_Vz[i] = delx * Fvl_y[i];
                Moml_Vz[i] -= dely * Fvl_x[i];
            }

            // Modal analysis begins...........
            if (2 * M + 1 > NUM_TOTAL)
            {
                amrex::PrintToFile("log") << "\nError in modal analysis, 2M+1 > NUM_TOTAL\n";
                exit(1);
            }

            // QR decomposition based.......
            double **Mat, *Vec_;
            Allocate_2D_R(Mat, NUM_TOTAL, 2 * M + 1);
            Vec_ = new double[NUM_TOTAL];

            for (int k = 0; k < NUM_TOTAL; k++)
            {
                Mat[k][0] = 1.0;
                for (int j = 1; j <= M; j++)
                {
                    Mat[k][j] = cos(j * theta[k]);
                    Mat[k][j + M] = sin(j * theta[k]);
                }
                Vec_[k] = cfdata_global[k].x_loc;
            }
            QRdcmp<double> QR(Mat, NUM_TOTAL, 2 * M + 1);

            QR.solve(Vec_, XSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].y_loc;
            QR.solve(Vec_, YSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].p_loc;
            QR.solve(Vec_, PSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = FPl_x[k];
            QR.solve(Vec_, FxpSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Fvl_x[k];
            QR.solve(Vec_, FxvSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = FPl_y[k];
            QR.solve(Vec_, FypSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Fvl_y[k];
            QR.solve(Vec_, FyvSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Moml_Pz[k];
            QR.solve(Vec_, MzpSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Moml_Vz[k];
            QR.solve(Vec_, MzvSol);

            solid->Fourier.FPx    = Len_loc[NUM_TOTAL] * FxpSol[0];
            solid->Fourier.FPy    = Len_loc[NUM_TOTAL] * FypSol[0];
            solid->Fourier.FVx    = Len_loc[NUM_TOTAL] * FxvSol[0];
            solid->Fourier.FVy    = Len_loc[NUM_TOTAL] * FyvSol[0];
            solid->Fourier.MomP_z = Len_loc[NUM_TOTAL] * MzpSol[0];
            solid->Fourier.MomV_z = Len_loc[NUM_TOTAL] * MzvSol[0];

            for (int i = 0; i < NUM_TOTAL; i++)
            {
                delete[] Mat[i];
            }
            delete[] Mat;
            delete[] Vec_;

            //! forces
            // Trapezoidal rule for forces...
            amrex::Real ds1, ds2;
            for (int i = 0; i < NUM_TOTAL; i++)
            {
                ds1 = Len_loc[i + 1] - Len_loc[i];
                if (i == 0)
                    ds2 = Len_loc[NUM_TOTAL] - Len_loc[NUM_TOTAL - 1];
                else
                    ds2 = Len_loc[i] - Len_loc[i - 1];

                // Note that normal points inward here.....
                amrex::Real fact = 0.5 * (ds1 + ds2);
                amrex::Real fpx = cfdata_global[i].p_loc * cfdata_global[i].nx_loc * fact;
                amrex::Real fpy = cfdata_global[i].p_loc * cfdata_global[i].ny_loc * fact;
                amrex::Real fvx = cfdata_global[i].x_visc_loc * fact;
                amrex::Real fvy = cfdata_global[i].y_visc_loc * fact;

                solid->FPx += fpx;
                solid->FPy += fpy;
                solid->FVx -= fvx;
                solid->FVy -= fvy;

                delx = cfdata_global[i].x_loc - solid->Xcp();
                dely = cfdata_global[i].y_loc - solid->Ycp();

                solid->MomP_z += delx * fpy;
                solid->MomP_z -= dely * fpx;
                solid->MomV_z += delx * (-fvy);
                solid->MomV_z -= dely * (-fvx);
            }

            std::string force_file = "Output/forces_F_" + std::to_string(nsolid) + ".dat";
            if (RKStage == 2)
            {
                std::ofstream ofs(force_file, std::ofstream::out | std::ofstream::app);
                ofs.flags(std::ios::dec | std::ios::scientific);
                ofs.precision(6);
                ofs << Time << "\t" << solid->FPx << "\t" << solid->FPy << "\t"
                    << solid->FVx << "\t" << solid->FVy << "\t"
                    << solid->MomP_z << "\t" << solid->MomV_z << "\t"
                    << solid->Fourier.FPx << "\t" << solid->Fourier.FPy << "\t"
                    << solid->Fourier.FVx << "\t" << solid->Fourier.FVy << "\t"
                    << solid->Fourier.MomP_z << "\t" << solid->Fourier.MomV_z << "\t"
                    << solid->ddt_xcp() << "\t" << solid->ddt_ycp() << "\t" << solid->ddt_thetacp() << "\t"
                    << solid->Xcp() << "\t" << solid->Ycp() << "\t" << solid->Thetacp() << "\n";

                ofs.close();
            }
        }

        //! bcast the values from I/O process to all processes
        int proc_id = amrex::ParallelDescriptor::IOProcessorNumber();
        amrex::ParallelDescriptor::Bcast(&solid->FPx, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->FPy, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->FVx, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->FVy, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->MomP_z, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->MomV_z, 1, proc_id);

        nsolid++;
    }
    */
}

//! NOT USED
/*
void incFSI::CycleAverage()
{
    amrex::Real dissipation = 0.0;
    amrex::Real ux, uy, vx, vy;
    int MaxT = 1000;

    const amrex::Real *dx = geom_.CellSize();

    for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int const> const &mask = PMask.const_array(mfi);
        amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v.const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (mask(i, j, k) == 1)
            {
                ux = (xvel(i + 1, j, k) - xvel(i, j, k)) / dx[0];
                uy = 0.5 * (xvel(i, j + 1, k) - xvel(i, j - 1, k)) / dx[1] + 0.5 * (xvel(i + 1, j + 1, k) - xvel(i, j - 1, k)) / dx[1];
                vx = 0.5 * (yvel(i + 1, j + 1, k) - yvel(i - 1, j + 1, k)) / dx[0] + 0.5 * (yvel(i + 1, j, k) - yvel(i - 1, j, k)) / dx[0];
                vy = (yvel(i, j + 1, k) - yvel(i, j, k)) / dx[1];
                dissipation += 2.0 * (ux * ux + vy * vy) + (uy + vx) * (uy + vx);
            }
        });
    }
    dissipation *= dx[0] * dx[1] * Mu;

    //! get sum over all processors
    amrex::ParallelDescriptor::ReduceRealSum(dissipation);

    //! only on I/O process
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        amrex::Real ht;
        Time_init = Time_period * int(Time / Time_period);
        ht = (dt_curr + dt_next) / (2.0 * Time_period);

        if (fabs(Time_init - Time_final) < 0.5 * Time_period)
        {
            std::ofstream ofs("Output/Average.dat", std::ostream::out | std::ostream::app);
            ofs.flags(std::ostream::dec | std::ostream::scientific);
            ofs.precision(8);
            ofs << int(Time / Time_period) << "\t"
                << Av_dxdt << "\t" << Av_dydt << "\t"
                << Av_FPx << "\t" << Av_FPy << "\t"
                << Av_FVx << "\t" << Av_FVy << "\t"
                << Av_MomPz << "\t" << Av_MomVz << "\t"
                << Av_Power_FxP << "\t" << Av_Power_FyP << "\t"
                << Av_Power_FxV << "\t" << Av_Power_FyV << "\t"
                << Av_Power_MzP << "\t" << Av_Power_MzV << "\t"
                << Av_Dissipation << "\n";
            ofs.close();

            if (computeFourier)
            {
                std::string Favg_file = "Output/F-Interface" + std::to_string(Iter) + ".dat";

                std::ofstream ofsF(Favg_file, std::ostream::out);
                ofsF.flags(std::ostream::dec | std::ostream::scientific);
                ofsF.precision(8);
                amrex::Real thetai, xsi, ysi, Psi, fpxi, fpyi, fvxi, fvyi, Mompi, Momvi;
                for (int i = 0; i <= MaxT; i++)
                {
                    thetai = 2.0 * M_PI * i / double(MaxT);
                    xsi = X_Av[0];
                    ysi = Y_Av[0];
                    Psi = P_Av[0];
                    fpxi = Fxp_Av[0];
                    fpyi = Fyp_Av[0];
                    fvxi = Fxv_Av[0];
                    fvyi = Fyv_Av[0];
                    Mompi = Mzp_Av[0];
                    Momvi = Mzv_Av[0];
                    for (int j = 0; j <= M; j++)
                    {
                        xsi += X_Av[j] * cos(j * thetai) + X_Av[j + M] * sin(j * thetai);
                        ysi += Y_Av[j] * cos(j * thetai) + Y_Av[j + M] * sin(j * thetai);
                        Psi += P_Av[j] * cos(j * thetai) + P_Av[j + M] * sin(j * thetai);
                        fpxi += Fxp_Av[j] * cos(j * thetai) + Fxp_Av[j + M] * sin(j * thetai);
                        fpyi += Fyp_Av[j] * cos(j * thetai) + Fyp_Av[j + M] * sin(j * thetai);
                        fvxi += Fxv_Av[j] * cos(j * thetai) + Fxv_Av[j + M] * sin(j * thetai);
                        fvyi += Fyv_Av[j] * cos(j * thetai) + Fyv_Av[j + M] * sin(j * thetai);
                        Mompi += Mzp_Av[j] * cos(j * thetai) + Mzp_Av[j + M] * sin(j * thetai);
                        Momvi += Mzv_Av[j] * cos(j * thetai) + Mzv_Av[j + M] * sin(j * thetai);
                    }
                    ofsF << thetai << "\t" << xsi << "\t" << ysi << "\t" << fpxi << "\t" << fpyi << "\t"
                         << fvxi << "\t" << fvyi << "\t" << Mompi << "\t" << Momvi << "\t" << Psi << "\n";
                }

                ofsF.close();
            }

            Av_FPx = interfaces[0]->FPx * ht;
            Av_FPy = interfaces[0]->FPy * ht;
            Av_FVx = interfaces[0]->FVx * ht;
            Av_FVy = interfaces[0]->FVy * ht;
            Av_MomPz = interfaces[0]->MomP_z * ht;
            Av_MomVz = interfaces[0]->MomV_z * ht;

            Av_Power_FxP = interfaces[0]->FPx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyP = interfaces[0]->FPy * ht * interfaces[0]->ddt_ycp();
            Av_Power_FxV = interfaces[0]->FVx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyV = interfaces[0]->FVy * ht * interfaces[0]->ddt_ycp();
            Av_Power_MzP = interfaces[0]->MomP_z * ht * interfaces[0]->ddt_thetacp();
            Av_Power_MzV = interfaces[0]->MomV_z * ht * interfaces[0]->ddt_thetacp();

            Av_dxdt = interfaces[0]->ddt_xcp() * ht;
            Av_dydt = interfaces[0]->ddt_ycp() * ht;
            Av_Dissipation = dissipation * ht;

            if (computeFourier)
            {
                Total_Samples = 1;
                for (int i = 0; i <= 2 * M; i++)
                {
                    P_Av[i] = PSol[i] * ht;
                    Fxp_Av[i] = FxpSol[i] * ht;
                    Fyp_Av[i] = FypSol[i] * ht;
                    Fxv_Av[i] = FxvSol[i] * ht;
                    Fyv_Av[i] = FyvSol[i] * ht;
                    Mzp_Av[i] = MzpSol[i] * ht;
                    Mzv_Av[i] = MzvSol[i] * ht;
                }
            }
        }
        else
        {
            Av_FPx += interfaces[0]->FPx * ht;
            Av_FPy += interfaces[0]->FPy * ht;
            Av_FVx += interfaces[0]->FVx * ht;
            Av_FVy += interfaces[0]->FVy * ht;
            Av_MomPz += interfaces[0]->MomP_z * ht;
            Av_MomVz += interfaces[0]->MomV_z * ht;

            Av_Power_FxP += interfaces[0]->FPx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyP += interfaces[0]->FPy * ht * interfaces[0]->ddt_ycp();
            Av_Power_FxV += interfaces[0]->FVx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyV += interfaces[0]->FVy * ht * interfaces[0]->ddt_ycp();
            Av_Power_MzP += interfaces[0]->MomP_z * ht * interfaces[0]->ddt_thetacp();
            Av_Power_MzV += interfaces[0]->MomV_z * ht * interfaces[0]->ddt_thetacp();

            Av_dxdt += interfaces[0]->ddt_xcp() * ht;
            Av_dydt += interfaces[0]->ddt_ycp() * ht;
            Av_Dissipation += dissipation * ht;

            if (computeFourier)
            {
                Total_Samples++;
                for (int i = 0; i <= 2 * M; i++)
                {
                    P_Av[i] += PSol[i] * ht;
                    Fxp_Av[i] += FxpSol[i] * ht;
                    Fyp_Av[i] += FypSol[i] * ht;
                    Fxv_Av[i] += FxvSol[i] * ht;
                    Fyv_Av[i] += FyvSol[i] * ht;
                    Mzp_Av[i] += MzpSol[i] * ht;
                    Mzv_Av[i] += MzvSol[i] * ht;
                }
            }
        }
        Time_final = Time_init + Time_period;
    }
}
*/

void incFSI::WriteInterface()
{
    BL_PROFILE("incFSI::WriteInterface()");
    int lev = finest_level;
    measureCutFits(lev);   //! for P_comp
    amrex::Real L2Error = 0.0, MaxError = 0.0;
    int l = 0;
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    //! sequentially operation
    int nproc = amrex::ParallelDescriptor::NProcs();
    int myid = amrex::ParallelDescriptor::MyProc();
    for (int i = 0; i < nproc; i++)
    {
        if (i == myid)
        {
            int nsolid = 0;
            for (auto &&solid : interfaces[lev])
            {
                strcpy(s1, "Output/Interface-");
                sprintf(s, "%d", nsolid); strcat(s1, s); strcat(s1, "-");
                sprintf(s, "%2.10f", float(Time));
                strcat(s1, s);
                strcat(s1, ".dat");
                std::ofstream ofs(s1, std::ofstream::out | std::ofstream::app);
                ofs.flags(std::ios::dec | std::ios::scientific);
                ofs.precision(5);

                for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
                {
                    const amrex::Box &bx = mfi.validbox();
                    auto &icpt_data = solid->getInterceptData()[mfi];

                    for (auto &&idt : icpt_data)
                    {
                        if (bx.contains(idt.cellid_))
                        {
                            for (int ni = 0; ni < idt.n_intercepts; ni++)
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (idt.cellid_[0] + 0.5);
                                amrex::Real y = prob_lo[1] + dx[1] * (idt.cellid_[1] + 0.5);
                                amrex::Real z = prob_lo[2] + dx[2] * (idt.cellid_[2] + 0.5);
                                if (idt.type_[ni] == 0)
                                {
                                    x += -idt.frac_[ni] * dx[0];
                                }
                                else if (idt.type_[ni] == 1)
                                {
                                    y += -idt.frac_[ni] * dx[1];
                                }
                                //! BUG FIX 24/01/2024 (idt.type_[ni] == 1 ---> idt.type_[ni] == 2)
                                else if (idt.type_[ni] == 2)
                                {
                                    z += -idt.frac_[ni] * dx[2];
                                }
                                ofs << x << "\t" << y << "\t" << z << "\t" << idt.P[ni] << "\t" << idt.P_comp[ni] - idt.P[ni] << "\t"
                                    << idt.psix_[ni] << "\t" << idt.psiy_[ni] << "\t" << idt.psiz_[ni] << "\t"
                                    << idt.kappa_[ni] << "\t" << ni << "\t" << idt.n_intercepts << "\n";

                                L2Error += (idt.P_comp[ni] - idt.P[ni]) * (idt.P_comp[ni] - idt.P[ni]);
                                MaxError = std::max(MaxError, fabs(idt.P_comp[ni] - idt.P[ni]));
                            }
                            l++;
                        }
                    }
                }
                nsolid++;
                ofs.close();
            }
        }
        amrex::ParallelDescriptor::Barrier();
    }

    amrex::ParallelDescriptor::ReduceIntSum(l);
    amrex::ParallelDescriptor::ReduceRealSum(L2Error);
    amrex::ParallelDescriptor::ReduceRealMax(MaxError);
    amrex::PrintToFile("log") << "Errors, max and L2 in enforcing constraint: " << MaxError << "\t" << std::sqrt(L2Error / l) << "\t over " << l << " points.\n";

    /*
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        int nsolid = 0;
        for (auto &&solid : interfaces)
        {
            strcpy(s1, "Output/Interface-");
            sprintf(s, "%d", nsolid); strcat(s1, s); strcat(s1, "-");
            sprintf(s, "%2.10f", float(Time));
            strcat(s1, s);
            strcat(s1, ".dat");
            std::ofstream ofs(s1, std::ofstream::out | std::ofstream::app);
            ofs.flags(std::ios::dec | std::ios::scientific);
            ofs.precision(5);

            std::vector<cut_face_data> &cfdata_global = cfdata_global_perInt[nsolid];
            for (size_t i = 0; i < cfdata_global.size(); i++)
            {
                ofs << cfdata_global[i].x_loc << "\t"
                    << cfdata_global[i].y_loc << "\t"
                    << cfdata_global[i].nx_loc << "\t"
                    << cfdata_global[i].ny_loc << "\t"
                    << cfdata_global[i].p_loc << "\t"
                    << cfdata_global[i].shear_loc << "\t"
                    << cfdata_global[i].norm_stress_loc << "\t"
                    << cfdata_global[i].gamma_dot_loc << "\t"
                    << cfdata_global[i].kappa_loc << "\t"
                    << cfdata_global[i].len_loc << "\n";
            }
            ofs.close();

            strcpy(s1, "Fou/F-Interface-");
            sprintf(s, "%d", nsolid);
            strcat(s1, s);
            strcat(s1, "-");
            sprintf(s, "%2.10f", float(Time));
            strcat(s1, s);
            strcat(s1, ".dat");

            std::ofstream OFile(s1, std::ofstream::out | std::ofstream::app);
            OFile.flags(std::ios::dec | std::ios::scientific);
            OFile.precision(5);

            double x_, y_, R_;
            for (int i = 0; i <= 1000; i++)
            {
                x_ = XSol[nsolid][0];
                y_ = YSol[nsolid][0];
                R_ = RSol[nsolid][0];
                for (int j = 1; j <= M; j++)
                {
                    x_ += XSol[nsolid][j] * cos(j * 2.0 * M_PI * i / 1000.0) + XSol[nsolid][j + M] * sin(j * 2.0 * M_PI * i / 1000.0);
                    y_ += YSol[nsolid][j] * cos(j * 2.0 * M_PI * i / 1000.0) + YSol[nsolid][j + M] * sin(j * 2.0 * M_PI * i / 1000.0);
                    R_ += RSol[nsolid][j] * cos(j * 2.0 * M_PI * i / 1000.0) + RSol[nsolid][j + M] * sin(j * 2.0 * M_PI * i / 1000.0);
                }
                OFile << x_ << "\t" << y_ << "\t" << R_ << "\n";
            }
            OFile.close();

            nsolid++;
        }
    }
    */
}

void incFSI::measureCutFits(int lev)
{
    BL_PROFILE("incFSI::measureCutFits()");
    if (static_cast<int>(cut_fits_.size()) <= lev) return;
    const long epoch = (static_cast<int>(geom_epoch_.size()) > lev) ? geom_epoch_[lev] : 0;
    const FitTables T = fitTables();
    for (CutFits &F : cut_fits_[lev])
    {
        if (F.epoch != epoch || F.seen == 0) continue;
        //! each cut cell reads and writes only its own data: every thread count gives the same bits
        const int n = static_cast<int>(F.rec.size()), seen = F.seen;
        constexpr int MC = cutfit::MAXC;
        F.comp.renew(static_cast<std::size_t>(4 * MC) * n);
        const CutFitCell *const cell = F.cell.device();
        const std::uint16_t *const stencil = F.stencil.device();
        const double *const cross = F.cross.device(), *const moments = F.moments.device();
        double *const comp = F.comp.deviceForWriting();
        threadForDynamic(n, 8, [=] AMREX_GPU_DEVICE(int q) noexcept
        {
            const CutFitCell &c = cell[q];
            if (!c.ok) return;
            const double *const x = cross + static_cast<std::size_t>(CutFits::NX) * q;
            measureCutFit(c, stencil + c.c0, x, x + 3 * MC, moments + static_cast<std::size_t>(CutFits::NM) * q, T, seen,
                          comp + static_cast<std::size_t>(4 * MC) * q);
        });
        F.comp.download();
        cpuFor(n, [&](int q)
        {
            if (!F.cell[q].ok) return;
            InterceptData &idt = *F.rec[q];
            const double *const v = F.comp.host() + static_cast<std::size_t>(4 * MC) * q;
            for (int i = 0; i < F.cell[q].m; i++)
            {
                if (seen & 1)
                {
                    idt.U_comp[i] = v[MC + i];
                    idt.V_comp[i] = v[2 * MC + i];
                    idt.W_comp[i] = v[3 * MC + i];
                }
                if (seen & 2) idt.P_comp[i] = v[i];
            }
        });
        F.seen = 0;
    }
}

void incFSI::ErrorInterface()
{
    BL_PROFILE("incFSI::ErrorInterface()");
    int lev = finest_level;
    measureCutFits(lev);
    Max_P_Comp = Max_Vel_Comp = 0.0;
    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpt_data = solid->getInterceptData()[mfi];

            for (auto &&idt : icpt_data)
            {
                if (bx.contains(idt.cellid_))
                {
                    for (int i = 0; i < idt.n_intercepts; i++)
                    {
                        if (Max_P_Comp < fabs(idt.P_comp[i] - idt.P[i]))
                        {
                            Max_P_Comp = fabs(idt.P_comp[i] - idt.P[i]);
                        }
                        if (Max_Vel_Comp < fabs(idt.U_comp[i] + idt.V_comp[i]))
                        {
                            Max_Vel_Comp = fabs(idt.U_comp[i] + idt.V_comp[i]);
                        }
                    }
                }
            }
        }
    }
    amrex::ParallelDescriptor::ReduceRealMax(Max_P_Comp);
    amrex::ParallelDescriptor::ReduceRealMax(Max_Vel_Comp);
}

void incFSI::SortInterface()
{
    /*
    const amrex::Real *prob_lo = geom_.ProbLo();
    const amrex::Real *dx = geom_.CellSize();

    int nsolid = 0;
    for (auto &&solid : interfaces)
    {
        std::vector<cut_face_data> &cfdata_global = cfdata_global_perInt[nsolid];

        //! total no of cut pts on a process
        int ncuts = 0;
        int local_npts = 0;
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! this will include ghost cuts also..
            if (!icpt_data.empty())
            {
                ncuts += icpt_data.size();
            }
        }

        std::vector<cut_face_data> cfdata_vec;
        cfdata_vec.reserve(ncuts);

        //! collect local cut face data into vector
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! compute force only if any cut cells are present
            if (!icpt_data.empty())
            {
                //! collect cut data in vector
                for (auto &&idt : icpt_data)
                {
                    //! exclude the ghost cut cells
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            int i0 = idt.cellid_[0], j0 = idt.cellid_[1], k0 = 0;
                            cut_face_data cfdata;
                            if (idt.type_[i] == 0)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5 - idt.frac_[i]);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0 - 1, j0, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0 + 1, j0, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            else if (idt.type_[i] == 1)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5 - idt.frac_[i]);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0, j0 - 1, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0, j0 + 1, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            // cfdata.p_loc = idt.P_Int[i];
                            cfdata.p_loc = idt.P[i];
                            cfdata.shear_loc = idt.tan_shear_[i];
                            cfdata.norm_stress_loc = idt.norm_shear_[i];
                            cfdata.gamma_dot_loc = idt.Gamma_dot_Int[i];

                            amrex::Real nx = idt.psix_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            amrex::Real ny = idt.psiy_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            cfdata.nx_loc = nx;
                            cfdata.ny_loc = ny;

                            cfdata.kappa_loc = idt.kappa_[i];

                            cfdata_vec.push_back(std::move(cfdata));
                            local_npts++;
                        }
                    }
                }
            }
        }

        //! collect all cfdata_vec into I/O process !//
        int global_npts;
        int nprocs = amrex::ParallelDescriptor::NProcs();
        MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();

        {
            //! get total number of cuts
            MPI_Allreduce(&local_npts, &global_npts, 1, MPI_INT, MPI_SUM, globalComm);

            //! array of local number of cuts
            int local_size_per_proc[nprocs];
            MPI_Allgather(&local_npts, 1, MPI_INT, local_size_per_proc, 1, MPI_INT, globalComm);

            //! the begining index on each process
            int disp[nprocs];
            int proc_begin_ = 0;
            for (int i = 0; i < amrex::ParallelDescriptor::MyProc(); ++i)
            {
                proc_begin_ += local_size_per_proc[i];
            }
            MPI_Allgather(&proc_begin_, 1, MPI_INT, disp, 1, MPI_INT, globalComm);

            //! as we are transfering struct... need a custum data type
            // 1- Here, create all the properties to call MPI_Type_create_struct
            int ndata = 10;
            
            MPI_Aint displacements[ndata] = {
                offsetof(cut_face_data, x_loc),
                offsetof(cut_face_data, y_loc),
                offsetof(cut_face_data, nx_loc),
                offsetof(cut_face_data, ny_loc),
                offsetof(cut_face_data, p_loc),
                offsetof(cut_face_data, kappa_loc),
                offsetof(cut_face_data, shear_loc),
                offsetof(cut_face_data, norm_stress_loc),
                offsetof(cut_face_data, gamma_dot_loc),
                offsetof(cut_face_data, len_loc)
            };

            int block_lengths[ndata] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            MPI_Datatype types[ndata] = {
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE
            };
            MPI_Datatype custom_dt;

            // 2- Create the type, and commit it
            MPI_Type_create_struct(ndata, block_lengths, displacements, types, &custom_dt);
            MPI_Type_commit(&custom_dt);

            //! gather all data on I/o process
            //! the last and first entry is same so global_npts + 1 size

            if(amrex::ParallelDescriptor::IOProcessor())
                cfdata_global.resize(global_npts + 1);
            MPI_Gatherv(cfdata_vec.data(), local_npts, custom_dt, 
                        cfdata_global.data(), local_size_per_proc, disp, custom_dt, 
                        amrex::ParallelDescriptor::IOProcessorNumber(), globalComm);

        }

        //! compute Fourier terms on I/O process
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            amrex::Real dist_min = 1.0E10;
            amrex::Real dist, delx, dely;
            // std::vector<amrex::Real> Len_loc(global_npts + 1);
            int k = -100;
            int NUM_TOTAL = global_npts;
            amrex::Real y_min = 1.0e5;
            for (int i = 0; i < NUM_TOTAL; i++)
            {
                //! find min y
                if (fabs(cfdata_global[i].y_loc) < y_min)
                {
                    k = i;
                    y_min = fabs(cfdata_global[i].y_loc);
                }               
            }
            if (k < 0)
            {
                amrex::PrintToFile("log") << "\nProblem finding closest neighbor to axis.\n";
                amrex::PrintToFile("log") << "The index found is k " << k << "\n";
                WriteInterface();
                exit(1);
            }
            else if (k != 0)
            {
                std::swap(cfdata_global[0], cfdata_global[k]);
            }

            cfdata_global[0].len_loc = y_min;
            int i_ = 0;
            do
            {
                dist_min = 1.0E10;
                int i0 = -100;
                for (int i = i_; i < NUM_TOTAL - 1; i++)
                {
                    delx = (cfdata_global[i + 1].x_loc - cfdata_global[i_].x_loc);
                    dely = (cfdata_global[i + 1].y_loc - cfdata_global[i_].y_loc);
                    dist = std::hypot(delx, dely);
                    if (dist < dist_min)
                    {
                        dist_min = dist;
                        i0 = i + 1;
                    }
                }

                if (i0 != i_ + 1 && i0 > 0)
                {
                    std::swap(cfdata_global[i_ + 1], cfdata_global[i0]);
                }

                cfdata_global[i_ + 1].len_loc = cfdata_global[i_].len_loc + dist_min;
                i_++;

            } while (i_ < NUM_TOTAL - 1);

            {
                delx = (cfdata_global[NUM_TOTAL - 1].x_loc - cfdata_global[0].x_loc);
                dely = (cfdata_global[NUM_TOTAL - 1].y_loc - cfdata_global[0].y_loc);
                cfdata_global[NUM_TOTAL].len_loc = cfdata_global[NUM_TOTAL - 1].len_loc + std::hypot(delx, dely);

                cfdata_global[NUM_TOTAL].x_loc = cfdata_global[0].x_loc;
                cfdata_global[NUM_TOTAL].y_loc = cfdata_global[0].y_loc;
                cfdata_global[NUM_TOTAL].nx_loc = cfdata_global[0].nx_loc;
                cfdata_global[NUM_TOTAL].ny_loc = cfdata_global[0].ny_loc;
                cfdata_global[NUM_TOTAL].p_loc = cfdata_global[0].p_loc;
                cfdata_global[NUM_TOTAL].kappa_loc = cfdata_global[0].kappa_loc;
                cfdata_global[NUM_TOTAL].shear_loc = cfdata_global[0].shear_loc;
                cfdata_global[NUM_TOTAL].norm_stress_loc = cfdata_global[0].norm_stress_loc;
                cfdata_global[NUM_TOTAL].gamma_dot_loc = cfdata_global[0].gamma_dot_loc;
            }

            //! Modal analysis
            // First find radius
            std::vector<double> Rad(NUM_TOTAL + 1);
            std::vector<double> theta(NUM_TOTAL + 1);

            for (int i = 0; i <= NUM_TOTAL; i++)
            {
                theta[i] = 2.0 * M_PI * cfdata_global[i].len_loc / cfdata_global[NUM_TOTAL].len_loc;
                delx = cfdata_global[i].x_loc - solid->Xcp();
                dely = cfdata_global[i].y_loc - solid->Ycp();
                Rad[i] = std::hypot(delx, dely);
            }

            // Modal analysis begins...........
            if (2 * M + 1 > NUM_TOTAL)
            {
                amrex::PrintToFile("log") << "\tNUM_TOTAL = " << NUM_TOTAL << "\n";
                amrex::PrintToFile("log") << "\nError in modal analysis, 2M+1 > NUM_TOTAL\n";
                exit(1);
            }

            // QR decomposition based.......
            double **Mat, *Vec_, *Sol_;
            Allocate_2D_R(Mat, NUM_TOTAL, 2 * M + 1);
            Vec_ = new double[NUM_TOTAL];
            Sol_ = new double[NUM_TOTAL];

            for (int k = 0; k < NUM_TOTAL; k++)
            {
                Mat[k][0] = 1.0;
                for (int j = 1; j <= M; j++)
                {
                    Mat[k][j] = cos(j * theta[k]);
                    Mat[k][j + M] = sin(j * theta[k]);
                }
                Vec_[k] = cfdata_global[k].x_loc;
            }
            QRdcmp<double> QR(Mat, NUM_TOTAL, 2 * M + 1);

            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                XSol[nsolid][i] = Sol_[i];
            }

            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].y_loc;
            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                YSol[nsolid][i] = Sol_[i];
            }

            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].p_loc;
            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                PSol[nsolid][i] = Sol_[i];
            }

            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Rad[k];
            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                RSol[nsolid][i] = Sol_[i];
            }

            for (int i = 0; i < NUM_TOTAL; i++)
            {
                delete[] Mat[i];
            }
            delete[] Mat;
            delete[] Vec_;
            delete[] Sol_;

            //! write to file
            {
                std::string file = "Fou/Modes-" + std::to_string(nsolid) + ".dat";
                std::ofstream ofs(file, std::ofstream::out | std::ofstream::app);
                ofs.flags(std::ios::dec | std::ios::scientific);
                ofs.precision(6);
                ofs << Time << "\t";
                for (size_t i = 0; i < 30; i++)
                {
                    ofs << fabs(RSol[nsolid][i]) << "\t";
                }
                for (size_t i = 0; i < 30; i++)
                {
                    ofs << fabs(RSol[nsolid][i+M+1]) << "\t";
                }
                ofs << "\n";
                ofs.close();
            }
        }
    }
    */
}

// for now only compute the CoM, mean radius, deviation 
void incFSI::ComputeBubbleDetails()
{
    BL_PROFILE("incFSI::ComputeBubbleDetails()");
    amrex::Vector<amrex::Real> vol_(N_IF);
    // amrex::Vector<amrex::Real> R_eq(N_IF);

    for (int lev = 0; lev <= finest_level; lev++)
    {
        const amrex::Real *dx = geom[lev].CellSize();
        const amrex::Real *prob_lo = geom[lev].ProbLo();
        const amrex::Real *prob_hi = geom[lev].ProbHi();
        amrex::Real cell_vol = dx[0] * dx[1] * dx[2];

        CFMask cfmask(lev, geom, grids, dmap);

        int nsolid = 0;
        for (auto &&bubble : interfaces[lev])
        {
            //! initialise these values only once on lev 0
            if (lev == 0)
            {
                vol_[nsolid] = 0.0;
                BubbleDetails_[nsolid].Rad_dev = 0.0;
                BubbleDetails_[nsolid].Rad_mean = 0.0;
                BubbleDetails_[nsolid].MAX_Rad = 0.0;
                BubbleDetails_[nsolid].MIN_Rad = (prob_hi[0] - prob_lo[0]);
                BubbleDetails_[nsolid].Xc = 0.0;
                BubbleDetails_[nsolid].Yc = 0.0;
                BubbleDetails_[nsolid].Zc = 0.0;
            }

            //! volume and first moments: running sums over the levels, boxes and cells, in the order of the plain loops for
            //! any number of threads (KernelTools.H). 2 eps as in Interface::ComputePhiFromPsi
            const auto &f = bubble->Psi().const_arrays();
            const auto &cfmask_ = cfmask.Mask().const_arrays();
            const auto dxa = geom[lev].CellSizeArray();
            const auto plo = geom[lev].ProbLoArray();
            const amrex::Real two_eps = 2.0 * (0.75 * std::min({dxa[0], dxa[1], dxa[2]}));
            using Sums = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real>;
            using SumOps = amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>;
            auto &details = BubbleDetails_[nsolid];
            const Sums r = orderedReduce(SumOps{}, amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{}, Pressure[lev],
                                         Sums{vol_[nsolid], details.Xc, details.Yc, details.Zc},
            [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real>
            {
                if (cfmask_[b](i, j, k) == CFMask::covered) return {0.0, 0.0, 0.0, 0.0};
                const amrex::Real x = plo[0] + dxa[0] * (i + 0.5);
                const amrex::Real y = plo[1] + dxa[1] * (j + 0.5);
                const amrex::Real z = plo[2] + dxa[2] * (k + 0.5);
                const amrex::Real fact_ = cell_vol * lsk::phiFromPsi(f[b](i, j, k), two_eps);
                return {fact_, fact_ * x, fact_ * y, fact_ * z};
            });
            vol_[nsolid] = amrex::get<0>(r);
            details.Xc = amrex::get<1>(r);
            details.Yc = amrex::get<2>(r);
            details.Zc = amrex::get<3>(r);

            nsolid++;
        }
    }

    for (int i = 0; i < N_IF; i++)
    {
        amrex::ParallelDescriptor::ReduceRealSum(vol_[i]);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[i].Xc);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[i].Yc);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[i].Zc);

        BubbleDetails_[i].Xc /= vol_[i];
        BubbleDetails_[i].Yc /= vol_[i];
        BubbleDetails_[i].Zc /= vol_[i];
        // R_eq[i] = pow((3.0 * vol_[i] / (4.0 * M_PI)), (1.0 / 3.0));
    }

    // compute mean radius and deviation in radius
    const amrex::Real *fdx = geom[finest_level].CellSize();
    const amrex::Real *fprob_lo = geom[finest_level].ProbLo();

    // mean radius
    {
        int p = 0;
        for (auto &&bubble : interfaces[finest_level])
        {
            int count_ = 0;
            for (amrex::MFIter mfi(Pressure[finest_level]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();
                auto &icpdata_vec = bubble->getInterceptData()[mfi];

                for (auto &&idt : icpdata_vec)
                {
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            amrex::Real xloc = fprob_lo[0] + fdx[0] * (idt.cellid_[0] + 0.5);
                            amrex::Real yloc = fprob_lo[1] + fdx[1] * (idt.cellid_[1] + 0.5);
                            amrex::Real zloc = fprob_lo[2] + fdx[2] * (idt.cellid_[2] + 0.5);
                            if (idt.type_[i] == 0)
                            {
                                xloc += -idt.frac_[i] * fdx[0];
                            }
                            else if (idt.type_[i] == 1)
                            {
                                yloc += -idt.frac_[i] * fdx[1];
                            }
                            else if (idt.type_[i] == 2)
                            {
                                zloc += -idt.frac_[i] * fdx[2];
                            }
                            amrex::Real rad_ = std::sqrt( (xloc - BubbleDetails_[p].Xc) * (xloc - BubbleDetails_[p].Xc) 
                                                        + (yloc - BubbleDetails_[p].Yc) * (yloc - BubbleDetails_[p].Yc)
                                                        + (zloc - BubbleDetails_[p].Zc) * (zloc - BubbleDetails_[p].Zc));

                            BubbleDetails_[p].Rad_mean += rad_;
                            BubbleDetails_[p].MAX_Rad = std::max(rad_, BubbleDetails_[p].MAX_Rad);
                            BubbleDetails_[p].MIN_Rad = std::min(rad_, BubbleDetails_[p].MIN_Rad);

                            count_++;
                        }
                    }
                }
            }
            amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_mean);
            amrex::ParallelDescriptor::ReduceRealMax(BubbleDetails_[p].MAX_Rad);
            amrex::ParallelDescriptor::ReduceRealMin(BubbleDetails_[p].MIN_Rad);
            amrex::ParallelDescriptor::ReduceIntSum(count_);
            if (count_ > 0)
            {
                BubbleDetails_[p].Rad_mean /= count_;
            }
            p++;
        }
    }

    // mean radius deviation
    {
        int p = 0;
        for (auto &&bubble : interfaces[finest_level])
        {
            int count_ = 0;
            for (amrex::MFIter mfi(Pressure[finest_level]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();
                auto &icpdata_vec = bubble->getInterceptData()[mfi];

                for (auto &&idt : icpdata_vec)
                {
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            amrex::Real xloc = fprob_lo[0] + fdx[0] * (idt.cellid_[0] + 0.5);
                            amrex::Real yloc = fprob_lo[1] + fdx[1] * (idt.cellid_[1] + 0.5);
                            amrex::Real zloc = fprob_lo[2] + fdx[2] * (idt.cellid_[2] + 0.5);
                            if (idt.type_[i] == 0)
                            {
                                xloc += -idt.frac_[i] * fdx[0];
                            }
                            else if (idt.type_[i] == 1)
                            {
                                yloc += -idt.frac_[i] * fdx[1];
                            }
                            else if (idt.type_[i] == 2)
                            {
                                zloc += -idt.frac_[i] * fdx[2];
                            }
                            amrex::Real rad_ = std::sqrt( (xloc - BubbleDetails_[p].Xc) * (xloc - BubbleDetails_[p].Xc) 
                                                        + (yloc - BubbleDetails_[p].Yc) * (yloc - BubbleDetails_[p].Yc)
                                                        + (zloc - BubbleDetails_[p].Zc) * (zloc - BubbleDetails_[p].Zc));

                            BubbleDetails_[p].Rad_dev += ((rad_ - BubbleDetails_[p].Rad_mean) * (rad_ - BubbleDetails_[p].Rad_mean));

                            count_++;
                        }
                    }
                }
            }
            amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_dev);
            amrex::ParallelDescriptor::ReduceIntSum(count_);
            if (count_ > 0)
            {
                BubbleDetails_[p].Rad_dev = sqrt(BubbleDetails_[p].Rad_dev / count_);
            }
            p++;
        }
    }
}

/*
void incFSI::ComputeBubbleDetails(double &Sigma_n, double &Sigma_t)
{
    double vol_, fact_, ux, uy, vx, vy, MU, dGamma_dt, R_eq, Curv_L, Curv_R;
    double dPsi_L[2], dPsi_R[2];

    const amrex::Box &domain = geom_.Domain();
    const amrex::Real *dx = geom_.CellSize();
    const amrex::Real *prob_lo = geom_.ProbLo();
    const amrex::Real *prob_hi = geom_.ProbHi();

    //! at the left wall
    Sigma_n = Sigma_t = 0.0;
    for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v.const_array(mfi);
        amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);

        if (bx.smallEnd(0) == domain.smallEnd(0))
        {
            auto &wall_qty_ = WallQty_[mfi];
            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);

            int i = domain.smallEnd(0);
            int k = 0;
            int n = 0;
            for (int j = lo.y; j <= hi.y; j++)
            {
                // ux = (xvel(i + 1, j, k) - xvel(i - 1, j, k)) / (2.0 * dx[0]);
                ux = (xvel(i + 1, j, k) - xvel(i, j, k)) / dx[0];
                uy = (xvel(i, j + 1, k) - xvel(i, j - 1, k)) / (2.0 * dx[1]);
                vx = (yvel(i, j, k) - yvel(i - 1, j, k) + yvel(i, j + 1, k) - yvel(i - 1, j + 1, k)) / (2.0 * dx[0]);
                vy = (yvel(i, j + 1, k) - yvel(i, j, k)) / dx[1];

                dGamma_dt = visc_.ComputeGammaDot(ux, 0.5 * (uy + vx), vy);
                MU = visc_.GetViscosity(dGamma_dt);
                wall_qty_[n].s_n = -P(i, j, k) + 2.0 * MU * ux;
                wall_qty_[n].s_t = MU * (uy + vx);
                wall_qty_[n].Vor_Wall = vx - uy;
                //	Visc_Wall[j] = MU ;
                wall_qty_[n].Visc_Wall = dGamma_dt;
                if (Sigma_n < fabs(wall_qty_[n].s_n))
                    Sigma_n = fabs(wall_qty_[n].s_n);
                if (Sigma_t < fabs(wall_qty_[n].s_t))
                    Sigma_t = fabs(wall_qty_[n].s_t);
                n++;
            }
        }
    }

    int p = 0;
    for (auto &&bubble : interfaces)
    {
        vol_ = 0.0;
        BubbleDetails_[p].Rad_dev = 0.0;
        BubbleDetails_[p].Rad_mean = 0.0;
        BubbleDetails_[p].MAX_Rad = 0.0;
        BubbleDetails_[p].MIN_Rad = (prob_hi[0] - prob_lo[0]);
        BubbleDetails_[p].Xc = 0.0;

        //! vol
        for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);

            amrex::ParallelFor(bx,
                               [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                   amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                   amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                   fact_ = M_PI * dx[0] * dx[1] * fabs(y) * bubble->ComputePhiFromPsi(f(i, j, k));
                                   vol_ += fact_;
                                   BubbleDetails_[p].Xc += fact_ * x;
                               });
        }

        amrex::ParallelDescriptor::ReduceRealSum(vol_);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Xc);

        BubbleDetails_[p].Xc /= vol_;
        R_eq = pow((3.0 * vol_ / (4.0 * M_PI)), (1.0 / 3.0));

        int iu_ = -20;
        int id_ = -20;
        int myid = amrex::ParallelDescriptor::MyProc();

        for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);

            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);
            int j = domain.length(1) / 2;
            int k = 0;

            if (j >= lo.y && j <= hi.y)
            {
                for (int i = lo.x; i <= hi.x; i++)
                {
                    int i_temp = -20;
                    if (iu_ == -20)
                    {
                        if (fabs(f(i, j, k)) < 1.0E-10)
                            i_temp = i;
                        else if (f(i, j, k) * f(i + 1, j, k) < 0.0)
                            i_temp = i;
                    }
                    else if (id_ == -20)
                    {
                        if (fabs(f(i, j, k)) < 1.0E-10)
                            i_temp = i;
                        else if (f(i, j, k) * f(i + 1, j, k) < 0.0)
                            i_temp = i;
                    }

                    //! if cell is at interface 4 cases
                    //! case 1 : psi_{i-1} < 0 & psi_{i} < 0 & psi_{i+1} > 0
                    //! case 2 : psi_{i-1} < 0 & psi_{i} > 0 & psi_{i+1} > 0
                    //! case 3 : psi_{i-1} > 0 & psi_{i} < 0 & psi_{i+1} < 0
                    //! case 4 : psi_{i-1} > 0 & psi_{i} > 0 & psi_{i+1} < 0

                    if (i_temp >= 0)
                    {
                        //! case 1 or case 4
                        if (f(i, j, k) * f(i + 1, j, k) < 0.0)
                        {
                            // check sign of psi_i+1
                            int sign_ = copysign(1.0, f(i + 1, j, k));
                            //! case 4
                            if (sign_ < 0)
                            {
                                id_ = i_temp;
                            }
                            //! case 1
                            else
                            {
                                iu_ = i_temp;
                            }
                        }
                        //! case 2 or case 3
                        else if (f(i, j, k) * f(i - 1, j, k))
                        {
                            // check sign of psi_i-1
                            int sign_ = copysign(1.0, f(i - 1, j, k));
                            //! case 2
                            if (sign_ < 0)
                            {
                                iu_ = i_temp;
                            }
                            //! case 3
                            else
                            {
                                id_ = i_temp;
                            }
                        }
                        else
                        {
                            amrex::PrintToFile("log", myid) << "logical error in finding upstream/downstream pt\n";
                            amrex::PrintToFile("log", myid) << "cell : (" << i << "," << j << ")\t"
                                                            << f(i - 1, j, k) << "\t" << f(i, j, k) << "\t" << f(i + 1, j, k) << "\n";
                            exit(1);
                            // amrex::Abort("logical error in finding upstream/downstream pt");
                        }
                    }
                }
            }

            //! if this box contains j
            // if (j >= lo.y && j <= hi.y)
            // {
            //     for (int i = lo.x; i <= hi.x; i++)
            //     {
            //         if (iu_ == -20)
            //         {
            //             if (fabs(f(i,j,k)) < 1.0E-10)
            //                 iu_ = i;
            //             else if (f(i, j, k) * f(i+1, j, k) < 0.0)
            //                 iu_ = i;
            //         }
            //         // else if (id_ == -20)
            //         if (id_ == -20)
            //         {
            //             if (fabs(f(i, j, k)) < 1.0E-10)
            //                 id_ = i;
            //             else if (f(i, j, k) * f(i + 1, j, k) < 0.0)
            //                 id_ = i;
            //         }
            //     }
            // }
        }

        //! find the process which contains iu_ and id_
        int proc_iu_ = -100, proc_id_ = -100;
        {
            //! get the root process to BCast the Pwall data
            int j = domain.length(1) / 2;
            int k = 0;
            amrex::IntVect celliu_(AMREX_D_DECL(iu_, j, k));
            amrex::IntVect cellid_(AMREX_D_DECL(id_, j, k));
            for (size_t i = 0; i < grid_.size(); i++)
            {
                if (grid_[i].contains(celliu_))
                {
                    proc_iu_ = dmap_[i];
                }
                if (grid_[i].contains(cellid_))
                {
                    proc_id_ = dmap_[i];
                }
            }
        }

        if (amrex::ParallelDescriptor::MyProc() == proc_iu_)
        {
            if (iu_ == -20)
            {
                BubbleDetails_[p].Xu = -20;
                BubbleDetails_[p].Vu = 0.0;
                BubbleDetails_[p].Curvature_u = 0.0;
            }
            else if (iu_ < 0 || iu_ > domain.bigEnd(0))
            {
                BubbleDetails_[p].Xu = -10;
                BubbleDetails_[p].Vu = 0.0;
                BubbleDetails_[p].Curvature_u = 0.0;
            }
            else
            {
                for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
                {
                    const amrex::Box &bx = mfi.validbox();
                    amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);
                    amrex::Array4<amrex::Real const> const &Vel = U.const_array(mfi);
                    amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);

                    int j = domain.length(1) / 2;
                    int k = 0;
                    amrex::IntVect cell(AMREX_D_DECL(iu_, j, k));
                    if (bx.contains(cell))
                    {
                        Compute_Normal_Curvature(dPsi_L, Curv_L, iu_, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        Compute_Normal_Curvature(dPsi_R, Curv_R, iu_ + 1, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        amrex::Real x1 = prob_lo[0] + dx[0] * (iu_ + 0.5);
                        amrex::Real x2 = prob_lo[0] + dx[0] * (iu_ + 1 + 0.5);
                        if (fabs(f(iu_, j, k)) < 1.0E-10)
                        {
                            BubbleDetails_[p].Xu = x1;
                            BubbleDetails_[p].Vu = Vel(iu_, j, k, 0);
                            BubbleDetails_[p].Curvature_u = Curv_L;
                        }
                        else if (fabs(f(iu_ + 1, j, k)) < 1.0E-10)
                        {
                            BubbleDetails_[p].Xu = x2;
                            BubbleDetails_[p].Vu = Vel(iu_ + 1, j, k, 0);
                            BubbleDetails_[p].Curvature_u = Curv_R;
                        }
                        else
                        {
                            fact_ = (0.0 - f(iu_, j, k)) / (f(iu_ + 1, j, k) - f(iu_, j, k));
                            BubbleDetails_[p].Xu = x1 + fact_ * (x2 - x1);
                            BubbleDetails_[p].Vu = 0.5 * (xvel(iu_, j, k) + xvel(iu_ + 1, j, k)) + fact_ * (0.5 * xvel(iu_ + 2, j, k) - 0.5 * xvel(iu_, j, k));
                            BubbleDetails_[p].Curvature_u = Curv_L + fact_ * (Curv_R - Curv_L);
                        }
                    }
                }
            }
        }

        if (amrex::ParallelDescriptor::MyProc() == proc_id_)
        {
            if (id_ == -20)
            {
                BubbleDetails_[p].Xd = -20;
                BubbleDetails_[p].Vd = 0.0;
                BubbleDetails_[p].Curvature_d = 0.0;
            }
            else if (id_ < 0 || id_ > domain.bigEnd(0))
            {
                BubbleDetails_[p].Xd = -10;
                BubbleDetails_[p].Vd = 0.0;
                BubbleDetails_[p].Curvature_d = 0.0;
            }
            else
            {
                for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
                {
                    const amrex::Box &bx = mfi.validbox();
                    amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);
                    amrex::Array4<amrex::Real const> const &Vel = U.const_array(mfi);
                    amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);

                    int j = domain.length(1) / 2;
                    int k = 0;
                    amrex::IntVect cell(AMREX_D_DECL(id_, j, k));
                    if (bx.contains(cell))
                    {
                        Compute_Normal_Curvature(dPsi_L, Curv_L, id_, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        Compute_Normal_Curvature(dPsi_R, Curv_R, id_ + 1, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        amrex::Real x1 = prob_lo[0] + dx[0] * (id_ + 0.5);
                        amrex::Real x2 = prob_lo[0] + dx[0] * (id_ + 1 + 0.5);

                        if (fabs(f(id_, j, k)) < 1.0E-8)
                        {
                            BubbleDetails_[p].Xd = x1;
                            BubbleDetails_[p].Vd = Vel(id_, j, k, 0);
                            BubbleDetails_[p].Curvature_d = Curv_L;
                        }
                        else if (fabs(f(id_ + 1, j, k)) < 1.0E-8)
                        {
                            BubbleDetails_[p].Xd = x2;
                            BubbleDetails_[p].Vd = Vel(id_ + 1, j, k, 0);
                            BubbleDetails_[p].Curvature_d = Curv_R;
                        }
                        else
                        {
                            fact_ = (0.0 - f(id_, j, k)) / (f(id_ + 1, j, k) - f(id_, j, k));
                            BubbleDetails_[p].Xd = x1 + fact_ * (x2 - x1);
                            BubbleDetails_[p].Vd = 0.5 * (xvel(id_, j, k) + xvel(id_ + 1, j, k)) + fact_ * (0.5 * xvel(id_ + 2, j, k) - 0.5 * xvel(id_, j, k));
                            BubbleDetails_[p].Curvature_d = Curv_L + fact_ * (Curv_R - Curv_L);
                        }
                    }
                }
            }
        }

        //! need to know the process from which process to Bcast
        int nprocs = amrex::ParallelDescriptor::NProcs();
        MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();
        int ioproc = amrex::ParallelDescriptor::IOProcessorNumber();
        std::vector<int> all_proc_iu(nprocs);
        std::vector<int> all_proc_id(nprocs);
        MPI_Allgather(&proc_iu_, 1, MPI_INT, all_proc_iu.data(), 1, MPI_INT, globalComm);
        MPI_Allgather(&proc_id_, 1, MPI_INT, all_proc_id.data(), 1, MPI_INT, globalComm);

        auto itr_iu = std::find_if(all_proc_iu.begin(), all_proc_iu.end(),
                                   [&](const int &rp) {
                                       return rp >= 0;
                                   });

        //! Now can Bcast data
        //! BCast the Xu,Vu,curvature_u
        if (itr_iu != all_proc_iu.end())
        {
            amrex::ParallelDescriptor::Barrier();
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Xu, 1, *itr_iu);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Vu, 1, *itr_iu);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Curvature_u, 1, *itr_iu);
        }

        auto itr_id = std::find_if(all_proc_id.begin(), all_proc_id.end(),
                                   [&](const int &rp) {
                                       return rp >= 0;
                                   });

        //! BCast the Xd,Vd,curvature_d
        if (itr_id != all_proc_id.end())
        {
            amrex::ParallelDescriptor::Barrier();
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Xd, 1, *itr_id);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Vd, 1, *itr_id);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Curvature_d, 1, *itr_id);
        }

        int count_ = 0;
        for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpdata_vec = bubble->getInterceptData()[mfi];

            for (auto &&idt : icpdata_vec)
            {
                if (bx.contains(idt.cellid_))
                {
                    for (int i = 0; i < idt.n_intercepts; i++)
                    {
                        amrex::Real xloc = prob_lo[0] + dx[0] * (idt.cellid_[0] + 0.5);
                        amrex::Real yloc = prob_lo[1] + dx[1] * (idt.cellid_[1] + 0.5);
                        if (idt.type_[i] == 0)
                        {
                            xloc += -idt.frac_[i] * dx[0];
                        }
                        else if (idt.type_[i] == 1)
                        {
                            yloc += -idt.frac_[i] * dx[1];
                        }
                        amrex::Real rad_ = std::sqrt((xloc - BubbleDetails_[p].Xc) * (xloc - BubbleDetails_[p].Xc) + yloc * yloc);
                        BubbleDetails_[p].Rad_dev += ((rad_ - R_eq) * (rad_ - R_eq));
                        BubbleDetails_[p].Rad_mean += rad_;
                        if (BubbleDetails_[p].MAX_Rad < rad_)
                            BubbleDetails_[p].MAX_Rad = rad_;
                        if (BubbleDetails_[p].MIN_Rad > rad_)
                            BubbleDetails_[p].MIN_Rad = rad_;

                        count_++;
                    }
                }
            }
        }
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_dev);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_mean);
        amrex::ParallelDescriptor::ReduceRealMax(BubbleDetails_[p].MAX_Rad);
        amrex::ParallelDescriptor::ReduceRealMin(BubbleDetails_[p].MIN_Rad);
        amrex::ParallelDescriptor::ReduceIntSum(count_);
        if (count_ > 0)
        {
            BubbleDetails_[p].Rad_dev = sqrt(BubbleDetails_[p].Rad_dev / count_);
            BubbleDetails_[p].Rad_mean /= count_;
        }
        p++;
    }
}
*/

namespace
{
//! largest error, sum of squared errors and number of the fluid faces (mask 1) of direction dir, against the exact
//! velocity of a spherical bubble, Rdot R^2 / r^2 times x_dir / r. Each box's cells (its low faces) are visited, as before
amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Long> faceVelocityError
(
    const amrex::MultiFab &vel_mf,
    const amrex::iMultiFab &mask_mf,
    const amrex::MultiFab &cells,
    int dir,
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &dx,
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &prob_lo,
    double Rdot_i,
    double R
)
{
    using NormOps = amrex::TypeList<amrex::ReduceOpMax, amrex::ReduceOpSum, amrex::ReduceOpSum>;
    using NormTypes = amrex::TypeList<amrex::Real, amrex::Real, amrex::Long>;
    using Norm = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Long>;
    const auto &vel = vel_mf.const_arrays();
    const auto &mask = mask_mf.const_arrays();
    const auto h = dx, lo = prob_lo;
    return orderedReduce(NormOps{}, NormTypes{}, cells, Norm{0.0, 0.0, 0},
    [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Long>
    {
        if (mask[b](i, j, k) != 1) return {0.0, 0.0, 0};
        const amrex::Real x = lo[0] + h[0] * (dir == 0 ? amrex::Real(i) : i + 0.5);
        const amrex::Real y = lo[1] + h[1] * (dir == 1 ? amrex::Real(j) : j + 0.5);
        const amrex::Real z = lo[2] + h[2] * (dir == 2 ? amrex::Real(k) : k + 0.5);
        const double r_ = std::sqrt(x * x + y * y + z * z);
        const double exact = (Rdot_i * R * R / (r_ * r_)) * ((dir == 0 ? x : (dir == 1 ? y : z)) / r_);
        const amrex::Real e = vel[b](i, j, k) - exact;
        return {std::fabs(e), e * e, 1};
    });
}
}

void incFSI::ErrorFile()
{
    BL_PROFILE("incFSI::ErrorFile()");
    int NUM_STAGE, Order_RK = 6; // Number of stages in the RK method.
    double **ERK, **A_RK;        // Coefficients of Runge Kutta method.
    double RK[2];
    int inner, stage;
    double dt_ = 1E-5, F_T = Time, Initial_t_, t_;

    if (Order_RK == 1)
        NUM_STAGE = 1;
    else if (Order_RK == 4)
        NUM_STAGE = 4;
    else if (Order_RK == 5)
        NUM_STAGE = 6;
    else if (Order_RK == 6)
        NUM_STAGE = 7;
    else if (Order_RK == 8)
        NUM_STAGE = 13;

    std::vector<double> c_RK(NUM_STAGE), B_RK(NUM_STAGE), B_Hat_RK(NUM_STAGE);
    Allocate_2D_R(A_RK, NUM_STAGE, NUM_STAGE);
    Allocate_2D_R(ERK, 2, NUM_STAGE);

    // ------------ Set the coefficients -----------------------------------------------------------
    if (Order_RK == 1)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 1.0;
    }
    else if (Order_RK == 4)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 1.0 / 6.0;
        // Stage - 2 ;
        c_RK[1] = 0.5;
        B_RK[1] = 2.0 / 6.0;
        A_RK[1][0] = 0.5;
        // Stage - 3 ;
        c_RK[2] = 0.5;
        B_RK[2] = 2.0 / 6.0;
        A_RK[2][0] = 0.0;
        A_RK[2][1] = 0.5;
        // Stage - 4 ;
        c_RK[3] = 1.0;
        B_RK[3] = 1.0 / 6.0;
        A_RK[3][0] = 0.0;
        A_RK[3][1] = 0.0;
        A_RK[3][2] = 1.0;
    }
    else if (Order_RK == 5)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 35.0 / 384.0;
        // Stage - 2 ;
        c_RK[1] = 1.0 / 5.0;
        B_RK[1] = 0.0;
        A_RK[1][0] = 1.0 / 5.0;
        // Stage - 3 ;
        c_RK[2] = 3.0 / 10.0;
        B_RK[2] = 500.0 / 1113.0;
        A_RK[2][0] = 3.0 / 40.0;
        A_RK[2][1] = 9.0 / 40.0;
        // Stage - 4 ;
        c_RK[3] = 4.0 / 5.0;
        B_RK[3] = 125.0 / 192.0;
        A_RK[3][0] = 44.0 / 45.0;
        A_RK[3][1] = -56.0 / 15.0;
        A_RK[3][2] = 32.0 / 9.0;
        // Stage - 5 ;
        c_RK[4] = 8.0 / 9.0;
        B_RK[4] = -2187.0 / 6784.0;
        A_RK[4][0] = 19372.0 / 6561.0;
        A_RK[4][1] = -25360.0 / 2187.0;
        A_RK[4][2] = 64448.0 / 6561.0;
        A_RK[4][3] = -212.0 / 729.0;
        // Stage - 6 ;
        c_RK[5] = 1.0;
        B_RK[5] = 11.0 / 84.0;
        A_RK[5][0] = 9017.0 / 3168.0;
        A_RK[5][1] = -355.0 / 33.0;
        A_RK[5][2] = 46732.0 / 5247.0;
        A_RK[5][3] = 49.0 / 176.0;
        A_RK[5][4] = -5103.0 / 18656.0;
    }
    else if (Order_RK == 6)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 9.0 / 180.0;
        // Stage - 2 ;
        c_RK[1] = 1.0;
        B_RK[1] = 0.0;
        A_RK[1][0] = 1.0;
        // Stage - 3 ;
        c_RK[2] = 0.5;
        B_RK[2] = 64.0 / 180.0;
        A_RK[2][0] = 3.0 / 8.0;
        A_RK[2][1] = 1.0 / 8.0;
        // Stage - 4 ;
        c_RK[3] = 2.0 / 3.0;
        B_RK[3] = 0.0;
        A_RK[3][0] = 8.0 / 27.0;
        A_RK[3][1] = 2.0 / 27.0;
        A_RK[3][2] = 8.0 / 27.0;
        // Stage - 5 ;
        c_RK[4] = (7.0 - sqrt(21.0)) / 14.0;
        B_RK[4] = 49.0 / 180.0;
        A_RK[4][0] = (9.0 * sqrt(21.0) - 21.0) / 392.0;
        A_RK[4][1] = -8.0 * (7.0 - sqrt(21.0)) / 392.0;
        A_RK[4][2] = 48.0 * (7.0 - sqrt(21.0)) / 392.0;
        A_RK[4][3] = -3.0 * (21.0 - sqrt(21.0)) / 392.0;
        // Stage - 6 ;
        c_RK[5] = (7.0 + sqrt(21.0)) / 14.0;
        B_RK[5] = 49.0 / 180.0;
        A_RK[5][0] = -5.0 * (231.0 + 51.0 * sqrt(21.0)) / 1960.0;
        A_RK[5][1] = -40.0 * (7.0 + sqrt(21.0)) / 1960.0;
        A_RK[5][2] = -320.0 * sqrt(21.0) / 1960.0;
        A_RK[5][3] = 3.0 * (21.0 + 121.0 * sqrt(21.0)) / 1960.0;
        A_RK[5][4] = 392.0 * (6.0 + sqrt(21.0)) / 1960.0;
        // Stage - 7 ;
        c_RK[6] = 1.0;
        B_RK[6] = 9.0 / 180.0;
        A_RK[6][0] = 15.0 * (22.0 + 7.0 * sqrt(21.0)) / 180.0;
        A_RK[6][1] = 120.0 / 180.0;
        A_RK[6][2] = 40.0 * (7.0 * sqrt(21.0) - 5.0) / 180.0;
        A_RK[6][3] = -63.0 * (3.0 * sqrt(21.0) - 2.0) / 180.0;
        A_RK[6][4] = -14.0 * (49.0 + 9.0 * sqrt(21.0)) / 180.0;
        A_RK[6][5] = 70.0 * (7.0 - sqrt(21.0)) / 180.0;
    }
    else if (Order_RK == 8)
    {
        // Stage - 1
        c_RK[0] = 0.0;
        B_RK[0] = 13451932.0 / 455176623.0;
        B_Hat_RK[0] = 14005451.0 / 335480064.0;
        // Stage - 2
        c_RK[1] = 1.0 / 18.0;
        B_RK[1] = 0.0;
        B_Hat_RK[1] = 0.0;
        A_RK[1][0] = 1.0 / 18.0;
        // Stage - 3
        c_RK[2] = 1.0 / 12.0;
        B_RK[2] = 0.0;
        B_Hat_RK[2] = 0.0;
        A_RK[2][0] = 1.0 / 48.0;
        A_RK[2][1] = 1.0 / 16.0;
        // Stage - 4
        c_RK[3] = 1.0 / 8.0;
        B_RK[3] = 0.0;
        B_Hat_RK[3] = 0.0;
        A_RK[3][0] = 1.0 / 32.0;
        A_RK[3][1] = 0.0;
        A_RK[3][2] = 3.0 / 32.0;
        // Stage - 5
        c_RK[4] = 5.0 / 16.0;
        B_RK[4] = 0.0;
        B_Hat_RK[4] = 0.0;
        A_RK[4][0] = 5.0 / 16.0;
        A_RK[4][1] = 0.0;
        A_RK[4][2] = -75.0 / 64.0;
        A_RK[4][3] = 75.0 / 64.0;
        // Stage - 6
        c_RK[5] = 3.0 / 8.0;
        B_RK[5] = -808719846.0 / 976000145.0;
        B_Hat_RK[5] = -59238493.0 / 1068277825.0;
        A_RK[5][0] = 3.0 / 80.0;
        A_RK[5][1] = 0.0;
        A_RK[5][2] = 0.0;
        A_RK[5][3] = 3.0 / 16.0;
        A_RK[5][4] = 3.0 / 20.0;
        // Stage - 7
        c_RK[6] = 59.0 / 200.0;
        B_RK[6] = 1757004468.0 / 5645159321.0;
        B_Hat_RK[6] = 181606767.0 / 758867731.0;
        A_RK[6][0] = 29443841.0 / 614563906;
        A_RK[6][1] = 0.0;
        A_RK[6][2] = 0.0;
        A_RK[6][3] = 77736538.0 / 692538347.0;
        A_RK[6][4] = -28693883.0 / 1125.0e6;
        A_RK[6][5] = 23124283.0 / 18.0e8;
        // Stage - 8
        c_RK[7] = 93.0 / 200.0;
        B_RK[7] = 656045339.0 / 265891186.0;
        B_Hat_RK[7] = 561292985.0 / 797845732.0;
        A_RK[7][0] = 16016141.0 / 946692911.0;
        A_RK[7][1] = 0.0;
        A_RK[7][2] = 0.0;
        A_RK[7][3] = 61564180.0 / 158732637.0;
        A_RK[7][4] = 22789713.0 / 633445777.0;
        A_RK[7][5] = 545815736.0 / 2771057229.0;
        A_RK[7][6] = -180193667.0 / 1043307555.0;
        // Stage - 9
        c_RK[8] = 5490023248.0 / 9719169821.0;
        B_RK[8] = -3867574721.0 / 1518517206.0;
        B_Hat_RK[8] = -1041891430.0 / 1371343529.0;
        A_RK[8][0] = 39632708.0 / 573591083.0;
        A_RK[8][1] = 0.0;
        A_RK[8][2] = 0.0;
        A_RK[8][3] = -433636366.0 / 683701615.0;
        A_RK[8][4] = -421739975.0 / 2616292301.0;
        A_RK[8][5] = 100302831.0 / 723423059.0;
        A_RK[8][6] = 790204164.0 / 839813087.0;
        A_RK[8][7] = 800635310.0 / 3783071287.0;
        // Stage - 10
        c_RK[9] = 13.0 / 20.0;
        B_RK[9] = 465885868.0 / 322736535.0;
        B_Hat_RK[9] = 760417239.0 / 1151165299.0;
        A_RK[9][0] = 246121993.0 / 1340847787.0;
        A_RK[9][1] = 0.0;
        A_RK[9][2] = 0.0;
        A_RK[9][3] = -37695042795.0 / 15268766246.0;
        A_RK[9][4] = -309121744.0 / 1061227803.0;
        A_RK[9][5] = -12992083.0 / 490766935.0;
        A_RK[9][6] = 6005943493.0 / 2108947869.0;
        A_RK[9][7] = 393006217.0 / 1396673457.0;
        A_RK[9][8] = 123872331.0 / 1001029789.0;
        // Stage - 11
        c_RK[10] = 1201146811.0 / 1299019798.0;
        B_RK[10] = 53011238.0 / 667516719.0;
        B_Hat_RK[10] = 118820643.0 / 751138087.0;
        A_RK[10][0] = -1028468189.0 / 846180014.0;
        A_RK[10][1] = 0.0;
        A_RK[10][2] = 0.0;
        A_RK[10][3] = 8478235783.0 / 508512852.0;
        A_RK[10][4] = 1311729495.0 / 1432422823.0;
        A_RK[10][5] = -10304129995.0 / 1701304382.0;
        A_RK[10][6] = -48777925059.0 / 3047939560.0;
        A_RK[10][7] = 15336726248.0 / 1032824649.0;
        A_RK[10][8] = -45442868181.0 / 3398467696.0;
        A_RK[10][9] = 3065993473.0 / 597172653.0;
        // Stage - 12
        c_RK[11] = 1.0;
        B_RK[11] = 2.0 / 45.0;
        B_Hat_RK[11] = -528747749.0 / 2220607170.0;
        A_RK[11][0] = 185892177.0 / 718116043.0;
        A_RK[11][1] = 0.0;
        A_RK[11][2] = 0.0;
        A_RK[11][3] = -3185094517.0 / 667107341.0;
        A_RK[11][4] = -477755414.0 / 1098053517.0;
        A_RK[11][5] = -703635378.0 / 230739211.0;
        A_RK[11][6] = 5731566787.0 / 1027545527.0;
        A_RK[11][7] = 5232866602.0 / 850066563.0;
        A_RK[11][8] = -4093664535.0 / 808688257.0;
        A_RK[11][9] = 3962137247.0 / 1805957418.0;
        A_RK[11][10] = 65686358.0 / 487910083.0;
        // Stage - 13
        c_RK[12] = 1.0;
        B_RK[12] = 0.0;
        B_Hat_RK[12] = 0.25;
        A_RK[12][0] = 403863854.0 / 491063109.0;
        A_RK[12][1] = 0.0;
        A_RK[12][2] = 0.0;
        A_RK[12][3] = -5068492393.0 / 434740067.0;
        A_RK[12][4] = -411421997.0 / 543043805.0;
        A_RK[12][5] = 652783627.0 / 914296604.0;
        A_RK[12][6] = 11173962825.0 / 925320556.0;
        A_RK[12][7] = -13158990841.0 / 6184727034.0;
        A_RK[12][8] = 3936647629.0 / 1978049680.0;
        A_RK[12][9] = -160528059.0 / 685178525.0;
        A_RK[12][10] = 248638103.0 / 1413531060.0;
        A_RK[12][11] = 0.0;
    }

    // ------------------------------------------------------------------------------

    double Pl_o, Pl_i, R_dot_dot_i, Rdot_i;
    // double Rdot_o;
    double R, y_;
    // double R_dot, y_dot, fac1, fac2, fac3, fac4, P_i, P_o, MU;
    double R_dot, y_dot, fac1, fac4, MU;
    //! continue from where the last call of this run stopped (the first one starts at t = 0)
    t_ = RP_t;
    R = (RP_t > 0.0) ? RP_R : R_i0;
    y_ = RP_y;
    double R_outer = RP_R_outer;
    // double log_fac;
    MU = Mu;
    //! not do ... while: the last call may already have passed this time, then no step is needed
    while (t_ < F_T)
    {
        // copy initial data
        RK[0] = y_;
        RK[1] = R;
        Initial_t_ = t_;
        for (stage = 0; stage < NUM_STAGE; stage++)
        {
            // set time of the stage.
            t_ = Initial_t_ + c_RK[stage] * dt_;
            y_ = RK[0];
            R = RK[1];
            for (inner = 0; inner < stage; inner++)
            {
                y_ += A_RK[stage][inner] * ERK[0][inner];
                R += A_RK[stage][inner] * ERK[1][inner];
            }
            R_outer = pow((R * R * R + R_o0 * R_o0 * R_o0 - R_i0 * R_i0 * R_i0), 1.0 / 3.0);
            fac1 = 1.0 - R / R_outer;
            // fac2 = 1.0 + R / R_outer;
            // fac3 = (R_o0 * R_o0 * R_o0 - R_i0 * R_i0 * R_i0) / (R_outer * R_outer * R_outer);
            fac4 = 1.0 - pow((R / R_outer), 4.0);
            PB = PB_0 * (pow((R_i0 / R), 3.0 * 1.4));
            // Pl_o = p_inf - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
            
            //! Bugfix 31/05/2023, should use t_ and not Time
            //Pl_o = p_inf * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * Time)) - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
            Pl_o = p_inf * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * t_)) - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
            Pl_i = PB - 4.0 * MU * y_ / R - 2.0 * SIGMA / R;
            y_dot = (Pl_i - Pl_o) / (R * fac1) - 2.0 * y_ * y_ / R + 0.5 * y_ * y_ * fac4 / (R * fac1);
            R_dot = y_;
            ERK[0][stage] = dt_ * y_dot;
            ERK[1][stage] = dt_ * R_dot;
        }
        y_ = RK[0];
        R = RK[1];
        R_dot_dot_i = 0.0;
        for (stage = 0; stage < NUM_STAGE; stage++)
        {
            y_ += B_RK[stage] * ERK[0][stage];
            R += B_RK[stage] * ERK[1][stage];
            R_dot_dot_i += B_RK[stage] * ERK[0][stage] / dt_;
        }
        t_ = Initial_t_ + dt_;
    }
    RP_t = t_;
    RP_R = R;
    RP_y = y_;
    RP_R_outer = R_outer;

    R_i = R;
    R_o = pow((R * R * R + R_o0 * R_o0 * R_o0 - R_i0 * R_i0 * R_i0), 1.0 / 3.0);
    Rdot_i = y_;
    // Rdot_o = Rdot_i * R_i / R_o;
    PB = PB_0 * (pow((R_i0 / R), 3.0 * 1.4));
    // Pl_o = p_inf - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
    Pl_o = p_inf * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * Time)) - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
    Pl_i = PB - 4.0 * MU * y_ / R - 2.0 * SIGMA / R;

    amrex::Long N_P = 0, N_U = 0, N_V = 0, N_W = 0;   //! over all cells of all ranks: can pass 2^31
    P_Max_Error = 0.0;
    P_L2_Error = 0.0;
    U_Max_Error = 0.0;
    U_L2_Error = 0.0;
    V_Max_Error = 0.0;
    V_L2_Error = 0.0;
    W_Max_Error = 0.0;
    W_L2_Error = 0.0;

    int lev = finest_level;

    const auto dx = geom[lev].CellSizeArray();
    const auto prob_lo = geom[lev].ProbLoArray();

    const auto &P = Pressure[lev].const_arrays();
    const auto &pmask = PMask[lev].const_arrays();
    const double R_out = R_o;   //! (R_o, R are members or change above: constants of the kernels)
    const double R_in = R;

    //! The four error norms, each over its own fluid cells or faces: the largest error, the sum of the squares and the
    //! number of points. The sums run in the order of the plain loops, for any number of threads (KernelTools.H). A point
    //! outside the fluid adds nothing. (Until 0058 one loop did all four; each sum sees the same points in the same order)
    using NormOps = amrex::TypeList<amrex::ReduceOpMax, amrex::ReduceOpSum, amrex::ReduceOpSum>;
    using NormTypes = amrex::TypeList<amrex::Real, amrex::Real, amrex::Long>;
    using Norm = amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Long>;
    const Norm nothing{0.0, 0.0, 0};

    const Norm np = orderedReduce(NormOps{}, NormTypes{}, Pressure[lev], nothing,
    [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Long>
    {
        if (pmask[b](i, j, k) != 1) return {0.0, 0.0, 0};
        const amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
        const amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
        const amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
        const double r_ = std::sqrt(x * x + y * y + z * z);
        const double P_Exact = Pl_i - 0.5 * Rdot_i * Rdot_i * (R_in * R_in * R_in * R_in / (r_ * r_ * r_ * r_) - 1.0) + (0.5 * Rdot_i * Rdot_i * (R_in * R_in * R_in * R_in / (R_out * R_out * R_out * R_out) - 1.0) + Pl_o - Pl_i) * (1.0 / R_in - 1.0 / r_) / (1.0 / R_in - 1.0 / R_out);
        const amrex::Real e = P[b](i, j, k) - P_Exact;
        return {std::fabs(e), e * e, 1};
    });
    P_Max_Error = amrex::get<0>(np);
    P_L2_Error = amrex::get<1>(np);
    N_P = amrex::get<2>(np);

    //! the face velocities of direction dir against the exact ones
    const auto faceNorm = [&](const amrex::MultiFab &vel_mf, const amrex::iMultiFab &mask_mf, int dir) -> Norm
    {
        return faceVelocityError(vel_mf, mask_mf, Pressure[lev], dir, dx, prob_lo, Rdot_i, R_in);
    };
    const Norm nu = faceNorm(u[lev], UMask[lev], 0);
    U_Max_Error = amrex::get<0>(nu);
    U_L2_Error = amrex::get<1>(nu);
    N_U = amrex::get<2>(nu);
    const Norm nv = faceNorm(v[lev], VMask[lev], 1);
    V_Max_Error = amrex::get<0>(nv);
    V_L2_Error = amrex::get<1>(nv);
    N_V = amrex::get<2>(nv);
    const Norm nw = faceNorm(w[lev], WMask[lev], 2);
    W_Max_Error = amrex::get<0>(nw);
    W_L2_Error = amrex::get<1>(nw);
    N_W = amrex::get<2>(nw);

    //! max and sum over all processes
    amrex::ParallelDescriptor::ReduceRealMax(P_Max_Error);
    amrex::ParallelDescriptor::ReduceRealMax(U_Max_Error);
    amrex::ParallelDescriptor::ReduceRealMax(V_Max_Error);
    amrex::ParallelDescriptor::ReduceRealMax(W_Max_Error);
    amrex::ParallelDescriptor::ReduceRealSum(P_L2_Error);
    amrex::ParallelDescriptor::ReduceRealSum(U_L2_Error);
    amrex::ParallelDescriptor::ReduceRealSum(V_L2_Error);
    amrex::ParallelDescriptor::ReduceRealSum(W_L2_Error);
    amrex::ParallelDescriptor::ReduceLongSum(N_P);
    amrex::ParallelDescriptor::ReduceLongSum(N_U);
    amrex::ParallelDescriptor::ReduceLongSum(N_V);
    amrex::ParallelDescriptor::ReduceLongSum(N_W);

    P_L2_Error = std::sqrt(P_L2_Error / N_P);
    U_L2_Error = std::sqrt(U_L2_Error / N_U);
    V_L2_Error = std::sqrt(V_L2_Error / N_V);
    W_L2_Error = std::sqrt(W_L2_Error / N_W);

    for (int i = 0; i < NUM_STAGE; i++)
        delete[] A_RK[i];

    for (int i = 0; i < 2; i++)
        delete[] ERK[i];

    delete[] A_RK;
    delete[] ERK;
}

//! compute mask on a level
void incFSI::ComputeMasks(int lev)
{
    BL_PROFILE("incFSI::ComputeMasks()");
    amrex::ParallelDescriptor::Barrier();
    PMask[lev].setVal(1);

    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
            amrex::Array4<int> const &pmask_temp = PMaskTemp[lev].array(mfi);
            amrex::Array4<amrex::Real const> const &psi = solid->Psi().const_array(mfi);

            amrex::Box gbx(bx);
            gbx.grow(1);

            /// take intersection with domain box as we do not want to compute for cells outside domain
            amrex::Box isect = gbx & geom[lev].Domain();

            threadBoxFor(isect,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (psi(i, j, k) >= 0.0)
                {
                    pmask(i, j, k) = 0;

                    /// check 6 nbrs
                    if 
                    (
                        psi(i - 1, j, k) < 0.0 ||
                        psi(i + 1, j, k) < 0.0 ||
                        psi(i, j - 1, k) < 0.0 ||
                        psi(i, j + 1, k) < 0.0 ||
                        psi(i, j, k - 1) < 0.0 ||
                        psi(i, j, k + 1) < 0.0 
                    )
                    {
                        pmask(i, j, k) = 2;
                    }
                }
                pmask_temp(i, j, k) = pmask(i, j, k);
            });
        }
    }

    PMaskBC(lev);

    /// UMask
    UMask[lev].setVal(1);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(UMask[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.tilebox();
        amrex::Array4<int> const &umask = UMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i - 1, j, k) != 1)
            {
                umask(i, j, k) = 0;
            }
        });
    }
    UMask[lev].FillBoundary();

    /// VMask
    VMask[lev].setVal(1);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(VMask[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.tilebox();
        amrex::Array4<int> const &vmask = VMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i, j - 1, k) != 1)
            {
                vmask(i, j, k) = 0;
            }
        });
    }
    VMask[lev].FillBoundary();

    /// VMask
    WMask[lev].setVal(1);
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(WMask[lev], amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.tilebox();
        amrex::Array4<int> const &wmask = WMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i, j - 1, k) != 1)
            {
                wmask(i, j, k) = 0;
            }
        });
    }
    WMask[lev].FillBoundary();
}

void incFSI::ComputeNodalMask(int lev, amrex::iMultiFab &ndmask_)
{
    BL_PROFILE("incFSI::ComputeNodalMask()");
    ndmask_.setVal(1);

    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(ndmask_); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<int> const &ndmask = ndmask_.array(mfi);
            amrex::Array4<amrex::Real const> const &psi = solid->Psi().const_array(mfi);

            threadBoxFor(bx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                amrex::Real psi_avg = (psi(i, j, k)     + psi(i - 1, j, k)     + psi(i - 1, j - 1, k)     + psi(i, j - 1, k) +
                                       psi(i, j, k - 1) + psi(i - 1, j, k - 1) + psi(i - 1, j - 1, k - 1) + psi(i, j - 1, k - 1))/8.0;
                if (psi_avg >= 0.0)
                {
                    ndmask(i, j, k) = 0;
                }
            });
        }
    }
}

void incFSI::MoveInterface(int RKStage)
{
    BL_PROFILE("incFSI::MoveInterface()");
    if (N_IF > 0 && movingInterface)
    {
        //! do interface related operations only on finest level
        {
            int lev = finest_level;
            int nsolid = 0;
            BL_PROFILE_VAR("MI_levelset", bl_mi_ls);
            for (auto &&solid : interfaces[lev])
            {
                if (solid->isAdvectLS())
                {
                    if (RKStage == 2)
                    {
                        solid->TubeAdvectLevelSet(u[lev], v[lev], w[lev], dt);
                        RK2Avg_Psi(solid->Psi(), FRK_Psi[lev][nsolid]);
                        solid->Reinit();
                    }
                    else
                    {
                        //! copy new Psi in FRK_psi
                        if (RKOrder == 2)
                        {
                            CopyFRKPsi(FRK_Psi[lev][nsolid], solid->Psi());
                        }
                        solid->TubeIdentification();
                        solid->TubeAdvectLevelSet(u[lev], v[lev], w[lev], dt);

                        //! only if Euler time stepping is used
                        if (RKOrder == 1)
                        {
                            solid->Reinit();
                        }
                    }
                    nsolid++;
                }
                else
                {
                    solid->ComputeLevelSetMotion(Time, dt, RKStage);
                    
                    //* NOTE : As these steps are removed from computePsi function
                    //*        of interfaces needs to be added here.
                    solid->Reinit();
                    solid->PhaseFieldBC();
                }
            }

            for (auto &&solid : interfaces[lev])
            {
                if (solid->isAdvectLS())
                    solid->TubeIdentification();
            }
            BL_PROFILE_VAR_STOP(bl_mi_ls);

            GhostCellIdentification(lev);
        }
        
        {
            BL_PROFILE("MI_avgdown_masks");
            //! do an average down of the psi
            for (int i = 0; i < N_IF; i++)
            {
                for (int ilev = finest_level; ilev > 0; ilev--)
                {
                    auto &&solid_f = interfaces[ilev][i]; 
                    amrex::MultiFab &psi_f = solid_f->Psi();

                    auto &&solid_c = interfaces[ilev - 1][i];
                    amrex::MultiFab &psi_c = solid_c->Psi();

                    amrex::average_down(psi_f, psi_c, 0, 1, refRatio(ilev - 1));
                    psi_c.FillBoundary();                
                }
            }

            //! as GhostCellIdentfication is done only on finest level
            //! need these masks on coarse levels
            for (int ilev = finest_level; ilev > 0; ilev--)
            {
                ComputeMasks(ilev - 1);
            }
        }
        //! as the interface is moved compute P and vel in newly formed cut cells and faces
        //! compute vol first using all levels data
        ComputeVolume(false);

        //! NOTE: In computation of the P_interface value norm_shear_ is required on interface
        //!       which is computed in FillInVelocityComponents so do ComputeCutFaceVel first
        //!       Earlier it was done after FillInGhost (but since these operations were repeated so results would be same )
        ComputeCutFaceVel(finest_level);
        SetInterfacePressureVel(finest_level);
        FillInGhost(finest_level);
    }
    else
    {
        for (int lev = 0; lev <= finest_level; lev++)
        {
            PMask[lev].setVal(1);
            UMask[lev].setVal(1);
            VMask[lev].setVal(1);
            WMask[lev].setVal(1);
        }
    }
}

//! modal analysis
//! Before doing modal analysis, need to collect the interface data on one processor
//! The required data is only the cut point position and the data need not be sorted
void incFSI::SpHModalAnalysis()
{
    BL_PROFILE("incFSI::SpHModalAnalysis()");
    // R1-10 (docs/r1-10-modal-analysis.md): fit each interface's radius with spherical
    // harmonics up to degree sph_l - 1 (sph_l * sph_l coefficients) and append the
    // coefficients to Output/modes/<name>.dat.
    //   sph_method = distributed (default): every rank builds the rows of its own points,
    //     subtracts the mean radius from the right-hand side and factors its rows; the
    //     triangles are combined in a tree (sphTreeLeastSquares). No rank gathers all points.
    //   sph_method = serial: all points are gathered on one rank, which fits them with the
    //     pivoted QR (leastSquares), as before R1-10. Also used for any fit that the
    //     distributed method cannot determine (fewer points than coefficients, or a pivot
    //     near zero).
    // Both methods build the rows with SphHarmonicRows, which gives the same numbers as
    // boost::math::spherical_harmonic, bit for bit.
    struct cutPoint
    {
        cutPoint()
        :
        x(0.0),
        y(0.0),
        z(0.0)
        {}

        cutPoint(const double& xi, const double& yi, const double& zi)
        :
        x(xi),
        y(yi),
        z(zi)
        {}
        double x, y, z;
    };

    //! collect the data for each interface
    BL_PROFILE_VAR("SpH_collect", sph_collect);
    std::vector<std::vector<cutPoint>> local_cut_points(N_IF);
    std::vector<int> local_npoint(N_IF, 0);

    int lev = finest_level;
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            std::vector<cutPoint> &points = local_cut_points[nsolid];
            points.reserve(bx.length(0));

            auto &icpt_data = solid->getInterceptData()[mfi];
            for (auto &&idt : icpt_data)
            {
                if (bx.contains(idt.cellid_))
                {
                    for (int ni = 0; ni < idt.n_intercepts; ni++)
                    {
                        amrex::Real x = prob_lo[0] + dx[0] * (idt.cellid_[0] + 0.5);
                        amrex::Real y = prob_lo[1] + dx[1] * (idt.cellid_[1] + 0.5);
                        amrex::Real z = prob_lo[2] + dx[2] * (idt.cellid_[2] + 0.5);
                        if (idt.type_[ni] == 0)
                        {
                            x += -idt.frac_[ni] * dx[0];
                        }
                        else if (idt.type_[ni] == 1)
                        {
                            y += -idt.frac_[ni] * dx[1];
                        }
                        else if (idt.type_[ni] == 2)
                        {
                            z += -idt.frac_[ni] * dx[2];
                        }

                        points.emplace_back(x, y, z);
                    }
                }
            }
        }
        local_npoint[nsolid] = local_cut_points[nsolid].size();
        nsolid++;
    }
    BL_PROFILE_VAR_STOP(sph_collect);

    int nprocs = amrex::ParallelDescriptor::NProcs();
    int myrank = amrex::ParallelDescriptor::MyProc();
    MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();

    // BubbleProcMap vector<int> => which processor writes (and, for the serial method, fits) the given interface
    auto BubbleProcMap = getBubbleDistribution(N_IF, nprocs);

    const int ncols = sph_l * sph_l;
    const SphHarmonicRows sphRows(sph_l);

    //! create a custum data type for transferring struct of 3 doubles
    constexpr int ndata = 3;
    MPI_Aint displacements[ndata] = {
        offsetof(cutPoint, x),
        offsetof(cutPoint, y),
        offsetof(cutPoint, z)};
    int block_lengths[ndata] = {1, 1, 1};
    MPI_Datatype types[ndata] = {
        MPI_DOUBLE,
        MPI_DOUBLE,
        MPI_DOUBLE};
    MPI_Datatype pointType;
    MPI_Type_create_struct(ndata, block_lengths, displacements, types, &pointType);
    MPI_Type_commit(&pointType);

    //! all points of interface nsolid on its rank BubbleProcMap[nsolid], in rank order
    auto gatherPoints = [&](int ns, std::vector<cutPoint> &global_points, int global_npoints)
    {
        //! array of local number of cuts
        std::vector<int> local_size_per_proc(nprocs);
        MPI_Allgather(&local_npoint[ns], 1, MPI_INT, local_size_per_proc.data(), 1, MPI_INT, globalComm);

        //! the begining index on each process
        std::vector<int> disp(nprocs);
        int proc_begin_ = 0;
        for (int i = 0; i < myrank; ++i)
        {
            proc_begin_ += local_size_per_proc[i];
        }
        MPI_Allgather(&proc_begin_, 1, MPI_INT, disp.data(), 1, MPI_INT, globalComm);

        if (BubbleProcMap[ns] == myrank)
            global_points.resize(global_npoints);

        MPI_Gatherv(local_cut_points[ns].data(), local_npoint[ns], pointType,
                    global_points.data(), local_size_per_proc.data(), disp.data(), pointType,
                    BubbleProcMap[ns], globalComm);
    };

    //! angles and radius of a point about the interface's centre
    auto angles = [](const cutPoint &cP, const auto &solid, amrex::Real &r, amrex::Real &th, amrex::Real &ph)
    {
        amrex::Real x = cP.x - solid->Xcp();
        amrex::Real y = cP.y - solid->Ycp();
        amrex::Real z = cP.z - solid->Zcp();
        r = std::sqrt(x * x + y * y + z * z);
        th = std::acos(z / r);
        ph = std::atan2(y, x);
    };

    //! write the modes to file
    auto writeModes = [&](const std::string &name, const Eigen::VectorXd &Sol)
    {
        std::string dirPath = "Output/modes";
        if (!std::filesystem::exists(dirPath))
        {
            // Create the directory
            if (std::filesystem::create_directories(dirPath))
            {
                amrex::PrintToFile("log") << "Directory created: " << dirPath << std::endl;
            }
            else
            {
                std::cerr << "Failed to create directory: " << dirPath << std::endl;
            }
        }

        std::string filename = dirPath  + "/" + name + ".dat";
        std::ofstream ofs(filename, std::ofstream::out | std::ofstream::app);
        ofs.flags(std::ofstream::dec | std::ofstream::scientific);
        ofs.precision(6);
        if (!ofs)
        {
            std::cerr << "Error: failed to open file " << filename << '\n';
            exit(1);
        }

        //! instead of norms write the actual modes itself
        ofs << Time << '\t';

        for (int i = 0; i < ncols; i++)
        {
            ofs << Sol[i] << '\t';
        }
        ofs << '\n';
        ofs.close();
    };

    //! check option (sph_dump_points = 1): the points of this call, for tests/sph_check
    auto dumpPoints = [&](const std::string &name, const std::vector<cutPoint> &global_points, const auto &solid)
    {
        std::filesystem::create_directories("Output/modes");
        char fn[512];
        std::snprintf(fn, sizeof(fn), "Output/modes/%s_points_%06d.bin", name.c_str(), Iter);
        std::ofstream of(fn, std::ios::binary);
        const char magic[8] = {'S', 'P', 'H', 'P', 'T', 'S', '1', '\0'};
        const int npt = static_cast<int>(global_points.size());
        const int L = sph_l;
        const double t = Time;
        const double c[3] = {solid->Xcp(), solid->Ycp(), solid->Zcp()};
        of.write(magic, sizeof(magic));
        of.write(reinterpret_cast<const char *>(&npt), sizeof(int));
        of.write(reinterpret_cast<const char *>(&L), sizeof(int));
        of.write(reinterpret_cast<const char *>(&t), sizeof(double));
        of.write(reinterpret_cast<const char *>(c), sizeof(c));
        for (const cutPoint &cP : global_points)
        {
            const double p[3] = {cP.x, cP.y, cP.z};
            of.write(reinterpret_cast<const char *>(p), sizeof(p));
        }
        if (!of)
            amrex::Abort(std::string("SpHModalAnalysis: could not write ") + fn);
    };

    nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        const int root = BubbleProcMap[nsolid];
        int global_npoints = 0;
        MPI_Allreduce(&local_npoint[nsolid], &global_npoints, 1, MPI_INT, MPI_SUM, globalComm);

        bool serial = sph_serial;
        if (!serial && global_npoints < ncols)
        {
            serial = true;
            static std::set<std::string> told;
            if (told.insert(solid->name()).second)
                amrex::Print() << "SpH modal analysis: " << solid->name() << " has fewer points (" << global_npoints
                               << ") than coefficients (" << ncols << "); using the serial method for it while that lasts\n";
        }

        std::vector<cutPoint> global_points;
        bool gathered = false;
        if (sph_dump_points)
        {
            gatherPoints(nsolid, global_points, global_npoints);
            gathered = true;
            if (myrank == root)
                dumpPoints(solid->name(), global_points, solid);
        }

        if (!serial)
        {
            //! the rows of this rank's points; the last column is the radius minus the mean radius
            BL_PROFILE_VAR("SpH_rows", sph_rows);
            const std::vector<cutPoint> &points = local_cut_points[nsolid];
            const int np = static_cast<int>(points.size());
            Eigen::MatrixXd W(np, ncols + 1);
            //! Round 3 (docs/r3-openmp.md, section 9.4): each point fills its own row (sphRows.fill only reads its
            //! tables), on threads; the radii are then added up on one thread, in point order, as before
#ifdef AMREX_USE_OMP
#pragma omp parallel for schedule(static) if (np >= 256 && amrex::OpenMP::get_max_threads() > 1)
#endif
            for (int i = 0; i < np; i++)
            {
                amrex::Real r, th, ph;
                angles(points[i], solid, r, th, ph);
                sphRows.fill(th, ph, W.data() + i, np);
                W(i, ncols) = r;
            }
            double local_sum = 0.0;
            for (int i = 0; i < np; i++) local_sum += W(i, ncols);
            //! the mean radius, added up in rank order: the same value on every rank
            std::vector<double> sums(nprocs);
            MPI_Allgather(&local_sum, 1, MPI_DOUBLE, sums.data(), 1, MPI_DOUBLE, globalComm);
            double total = 0.0;
            for (double s : sums)
                total += s;
            const double meanRad = total / global_npoints;
            W.col(ncols).array() -= meanRad;
            BL_PROFILE_VAR_STOP(sph_rows);

            Eigen::VectorXd Sol;
            const int tag = amrex::ParallelDescriptor::SeqNum();
            if (sphTreeLeastSquares(W, ncols, root, tag, globalComm, Sol, 1.0e-10, sph_qr_block))
            {
                if (myrank == root)
                {
                    BL_PROFILE("SpH_write");
                    Sol[0] += meanRad;
                    writeModes(solid->name(), Sol);
                }
            }
            else
            {
                serial = true;
                amrex::Print() << "SpH modal analysis: " << solid->name() << " at t = " << Time
                               << ": the distributed fit has a pivot near zero; using the serial method for this call\n";
            }
        }

        if (serial)
        {
            BL_PROFILE("SpH_serial");
            if (!gathered)
                gatherPoints(nsolid, global_points, global_npoints);

            if (myrank == root)
            {
                int nrows = global_points.size();
                Eigen::MatrixXd Mat(nrows, ncols);
                Eigen::VectorXd Vec(nrows);

                //! fill the matrix
                for (int i = 0; i < nrows; i++)
                {
                    amrex::Real r, th, ph;
                    angles(global_points[i], solid, r, th, ph);
                    Vec[i] = r;
                    sphRows.fill(th, ph, Mat.data() + i, nrows);
                }

                leastSquares ls(Mat);
                Eigen::VectorXd Sol = ls.getSolutionVec(Vec);
                writeModes(solid->name(), Sol);
            }
        }
        nsolid++;
    }
    MPI_Type_free(&pointType);
}

} // namespace mycode
