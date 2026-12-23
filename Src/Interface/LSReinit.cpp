#include "Interface.H"
#include <AMReX_Reduce.H>
#include <LevelSetKernels.H>
#include <ThreadFor.H>
#include <WeightedENO.h>
#include <hocp.hpp>

namespace mycode
{

//* NOTE : as the psi is computed on grown box
//*      : do not do phaseFieldBoundary here, this was the difference in 
//*      : earlier multiphase code(Algoim::Reinit in interface.cpp)
//*      : The phaseFieldBoundary call from this was causing the code to fail
//*      : due to overwriting the computed values with communicated values
void Interface::AlgoimReinit()
{
    BL_PROFILE("Interface::AlgoimReinit()");

    const amrex::Real *dx = mesh_.geometry().CellSize();
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.growntilebox();
        amrex::Array4<amrex::Real> const &f = psi.array(mfi);

        auto phi = [&](const algoim::uvector<int, AMREX_SPACEDIM> &ilocal) -> double &
        {
        	amrex::IntVect cell;
        	for (int dir = 0; dir < AMREX_SPACEDIM; dir++)
        		cell[dir] = ilocal(dir) + bx.smallEnd(dir);
			  return f(cell);
        };

        algoim::uvector<int, AMREX_SPACEDIM> extent;
        algoim::uvector<double, AMREX_SPACEDIM> delx;
        for (int dir = 0; dir < AMREX_SPACEDIM; dir++)
        {
            extent(dir) = bx.length(dir);
            delx(dir) = dx[dir];
        }

        algoim::reinit<AMREX_SPACEDIM, FMM_ORDER>(phi, extent, delx, 1.8 * LAYERS * dx[0]);
    }
}

void Interface::LSReinit()
{
    BL_PROFILE("Interface::Reinit()");

    const amrex::Real *dx = mesh_.geometry().CellSize();
    amrex::Real Tol, tau, Residue;
    // amrex::Real Tol, tau, Residue, H, Num, Den;
    // amrex::Real Phix, Phiy;

    tau = 0.25 * Minimum3(dx[0], dx[1], dx[2]);
    Tol = tau * tau;
    Tol = 1.0E-6;
    LS_Iter = 0;
    LS_REINIT_TOL = 0.0;

    //! R1-9: everything the iterations use is kept per tube cell (LS_Tube_, LS_SMask_), in the order of Index_, and
    //! every loop is over the tube cells; each loop's cells are independent (a stage reads psi around a cell and writes
    //! that cell only after the right-hand side of every cell is computed). Same values as the whole-box fields before.

    //! sign, psi, interface directions and ratio at the start; psi at the start of the first stage. nbr psi used 1 layer
    LSReinitStart();

    //! ghost layers read inside the iterations: 3 (WENO5; the other stencils use 1); the remaining
    //! layers are filled once after the iterations
    const int ng_iter = std::min(3, psi.nGrow());

    do
    {
        //! psi at the start of this iteration is in LS_PSIS: from LSReinitStart, then from the last stage below

        //! the right-hand side (LS_RHS) from psi; WENO5 uses 3 nbrs of psi, the interface terms 1
        TubeComputeLevelSetRHS();

        for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
        {
            const auto &f = psi.array(mfi);
            const auto &index = Index_[mfi];
            const int n = static_cast<int>(index.size());
            const amrex::IntVect *cells = index.data();
            const amrex::Real *t = LS_Tube_[mfi].data();
            const amrex::Real *src0 = t + LS_RHS * n, *src3 = t + LS_PSIS * n;

            threadFor(n, [=] AMREX_GPU_DEVICE(int m) noexcept
            {
                f(cells[m]) = src3[m] + tau * src0[m];
            });
        }

        //? WILL THERE BE NEED TO FILL THE C/F GHOST CELLS?
        PhaseFieldBC(ng_iter);

        //? SHOULD THERE BE A SYNC OF PROCESSORS BEFORE DOING THIS STEP?
        TubeComputeLevelSetRHS();

        for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
        {
            const auto &f = psi.array(mfi);
            const auto &index = Index_[mfi];
            const int n = static_cast<int>(index.size());
            const amrex::IntVect *cells = index.data();
            const amrex::Real *t = LS_Tube_[mfi].data();
            const amrex::Real *src0 = t + LS_RHS * n, *src3 = t + LS_PSIS * n;

            threadFor(n, [=] AMREX_GPU_DEVICE(int m) noexcept
            {
                const amrex::IntVect cell = cells[m];
                f(cell) = 0.75 * src3[m] + 0.25 * f(cell) + 0.25 * tau * src0[m];
            });
        }

        PhaseFieldBC(ng_iter);
        TubeComputeLevelSetRHS();

        //! the last stage, the residual (a maximum, in ReduceOps; PhaseFieldBC below changes no valid cell, so it can be
        //! taken here) and psi for the next iteration's start
#if !defined(AMREX_USE_GPU)
        //! Round 3: CPU builds take the maximum with threadForMax (threaded over the tube cells with OpenMP); a maximum is
        //! the same in any order, so this is the value of the ReduceOps below
        amrex::Real res_max = 0.0;
        for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
        {
            const auto &f = psi.array(mfi);
            const auto &index = Index_[mfi];
            const int n = static_cast<int>(index.size());
            const amrex::IntVect *cells = index.data();
            amrex::Real *t = LS_Tube_[mfi].data();
            const amrex::Real *src0 = t + LS_RHS * n;
            amrex::Real *src3 = t + LS_PSIS * n;

            res_max = std::max(res_max, threadForMax(n, [=](int m) noexcept -> amrex::Real
            {
                const amrex::IntVect cell = cells[m];
                const amrex::Real fn = (1.0/3.0) * src3[m] + (2.0/3.0) * f(cell) + (2.0/3.0) * tau * src0[m];
                f(cell) = fn;
                const amrex::Real res = std::fabs(src3[m] - fn);
                src3[m] = fn;
                return res;
            }));
        }

        PhaseFieldBC(ng_iter);
        Residue = res_max;
#else
        amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
        amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
        using ReduceTuple = typename decltype(reduce_data)::Type;
        for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
        {
            const auto &f = psi.array(mfi);
            const auto &index = Index_[mfi];
            const int n = static_cast<int>(index.size());
            const amrex::IntVect *cells = index.data();
            amrex::Real *t = LS_Tube_[mfi].data();
            const amrex::Real *src0 = t + LS_RHS * n;
            amrex::Real *src3 = t + LS_PSIS * n;

            reduce_op.eval(n, reduce_data, [=] AMREX_GPU_DEVICE(int m) noexcept -> ReduceTuple
            {
                const amrex::IntVect cell = cells[m];
                const amrex::Real fn = (1.0/3.0) * src3[m] + (2.0/3.0) * f(cell) + (2.0/3.0) * tau * src0[m];
                f(cell) = fn;
                const amrex::Real res = std::fabs(src3[m] - fn);
                src3[m] = fn;
                return {res};
            });
        }

        PhaseFieldBC(ng_iter);
        //! the maximum from 0 (none of the values is negative; 0 when this rank has no tube cells)
        Residue = amrex::max(amrex::Real(0.0), amrex::get<0>(reduce_data.value(reduce_op)));
#endif

        amrex::ParallelDescriptor::ReduceRealMax(Residue);
        LS_REINIT_TOL = Residue;
        LS_Iter++;

    } while ((Residue > Tol) && (LS_Iter < LS_MAXITER));

    //! all ghost layers from the final valid values (as the last fill of the iterations did before)
    PhaseFieldBC();

    amrex::ParallelDescriptor::ReduceIntMax(LS_Iter);
    amrex::ParallelDescriptor::ReduceRealMax(LS_REINIT_TOL);
}

//! LSReinit on a layout of its own (LS_Reinit.split_box): the work of the reinitialisation is on the tube cells, which lie in the
//! one or two boxes of psi that contain the interface, i.e. on one or two ranks. Here the finest grids are chopped to boxes of at most
//! split_box cells; the boxes with tube cells form the layout, distributed by their tube-cell count (knapsack). psi (valid and ghost
//! cells) and the tube mask are copied in, the unchanged LSReinit runs on fields of that layout (swapped in), and the valid psi of
//! the layout is copied back, followed by the full ghost fill LSReinit ends with.
//! Exact: every tube cell computes the same expressions from the same values. Cells outside the tube do not change during the
//! reinitialisation, so the ghost cells of the layout that lie outside it keep the values copied in; interface cells (LS_Gamma) are
//! tube cells; the cell order inside a box does not matter (the right-hand side of all cells is computed before any update) and the
//! residual is a maximum.
void Interface::LSReinitSplit()
{
    BL_PROFILE("Interface::LSReinitSplit()");
    BL_PROFILE_VAR("Interface::LSReinitSplit()_setup", bl_setup);
    const int np = amrex::ParallelDescriptor::NProcs();
    amrex::BoxArray chopped(psi.boxArray());
    chopped.maxSize(reinit_split_box_);
    const int nch = static_cast<int>(chopped.size());

    //! tube cells (Mask_ > 0) of every chopped box, counted by the owners of psi's boxes
    amrex::Vector<amrex::Real> cost(nch, 0.0);
    for (amrex::MFIter mfi(Mask_); mfi.isValid(); ++mfi)
    {
        const auto mask = Mask_.const_array(mfi);
        for (const auto &is : chopped.intersections(mfi.validbox()))
        {
            amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
            amrex::ReduceData<amrex::Long> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;
            reduce_op.eval(is.second, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple
            {
                return {(mask(i, j, k) > 0) ? amrex::Long(1) : amrex::Long(0)};
            });
            const long n = amrex::get<0>(reduce_data.value(reduce_op));
            cost[is.first] += static_cast<amrex::Real>(n);
        }
    }
    amrex::ParallelDescriptor::ReduceRealSum(cost.data(), nch);
    amrex::BoxList bl;
    amrex::Vector<amrex::Real> scost;
    for (int b = 0; b < nch; b++)
        if (cost[b] > 0.0) { bl.push_back(chopped[b]); scost.push_back(cost[b]); }
    if (scost.empty())
    {
        BL_PROFILE_VAR_STOP(bl_setup);
        LSReinit();
        return;
    }
    const amrex::BoxArray sba(std::move(bl));
    const amrex::DistributionMapping sdm = amrex::DistributionMapping::makeKnapSack(scost, np);

    //! fields of the layout; psi: first valid and ghost cells (points outside every valid box: domain and c/f ghost cells), then
    //! the valid cells over them (a point inside a valid box of psi has that value, as after psi's last halo fill)
    const amrex::Periodicity period = mesh_.geometry().periodicity();
    amrex::MultiFab s_psi(sba, sdm, 1, psi.nGrow());
    s_psi.ParallelCopy(psi, 0, 0, 1, psi.nGrowVect(), psi.nGrowVect(), period);
    s_psi.ParallelCopy(psi, 0, 0, 1, amrex::IntVect(0), psi.nGrowVect(), period);
    amrex::iMultiFab s_mask(sba, sdm, 1, 0);
    s_mask.ParallelCopy(Mask_, 0, 0, 1, amrex::IntVect(0), amrex::IntVect(0), period);
    amrex::LayoutData<CellList> s_index(sba, sdm);
    for (amrex::MFIter mfi(s_mask); mfi.isValid(); ++mfi)
    {
        const auto mask = s_mask.const_array(mfi);
        lsk::appendCells(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { return mask(i, j, k) > 0; },
                         s_index[mfi]);
    }
    amrex::LayoutData<amrex::Gpu::DeviceVector<amrex::Real>> s_tube(sba, sdm);
    amrex::LayoutData<amrex::Gpu::DeviceVector<int>> s_smask(sba, sdm);
    BL_PROFILE_VAR_STOP(bl_setup);

    auto swap_all = [&]()
    {
        std::swap(psi, s_psi);
        std::swap(Mask_, s_mask);
        std::swap(Index_, s_index);
        std::swap(LS_Tube_, s_tube);
        std::swap(LS_SMask_, s_smask);
    };
    swap_all();
    LSReinit();
    swap_all();

    BL_PROFILE_VAR("Interface::LSReinitSplit()_copyback", bl_back);
    psi.ParallelCopy(s_psi, 0, 0, 1, amrex::IntVect(0), amrex::IntVect(0), period);
    PhaseFieldBC();
    BL_PROFILE_VAR_STOP(bl_back);
}

//! R1-9: was LSGammaIdentification and LSSIdentification (whole boxes, into LS_Gamma, LS_S and LS_R) and the fill of
//! LS_Source components 1 and 2 (whole boxes). Only the tube cells read these values, so only they are computed now
void Interface::LSReinitStart()
{
    BL_PROFILE("Interface::LSReinitStart()");
    const amrex::Real dx0 = mesh_.geometry().CellSize(0);
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const auto &f = psi.const_array(mfi);
        const auto &index = Index_[mfi];
        const int n = static_cast<int>(index.size());
        auto &tube = LS_Tube_[mfi];
        auto &sm = LS_SMask_[mfi];
        tube.resize(static_cast<std::size_t>(LS_NCOMP) * n);
        sm.resize(n);
        const amrex::IntVect *cells = index.data();
        amrex::Real *t = tube.data();
        int *smask = sm.data();

        threadFor(n, [=] AMREX_GPU_DEVICE(int m) noexcept
        {
            const amrex::IntVect cell = cells[m];
            const lsk::ReinitStart s = lsk::reinitStart(f, cell[0], cell[1], cell[2], dx0);
            t[LS_SGN * n + m] = s.sgn;
            t[LS_PSI0 * n + m] = f(cell);
            t[LS_PSIS * n + m] = f(cell);
            t[LS_RATIO * n + m] = s.r;
            smask[m] = s.smask;
        });
    }
}

void Interface::TubeComputeLevelSetRHS()
{
    BL_PROFILE("Interface::TubeComputeLevelSetRHS()");

    const auto dx = mesh_.geometry().CellSizeArray();

    //! the list holds exactly the cells with Mask_ 1, 2 or 3 (TubeIdentification, LSReinitSplit), so the check of the
    //! mask that stopped the run here is an assertion now (debug builds)
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const auto &f = psi.const_array(mfi);
        const auto mask = Mask_.const_array(mfi);
        const auto &index = Index_[mfi];
        const int n = static_cast<int>(index.size());
        const amrex::IntVect *cells = index.data();
        amrex::Real *t = LS_Tube_[mfi].data();
        const int *smask = LS_SMask_[mfi].data();

        //! Round 3: the tube cells shared among threads (ThreadFor.H); each cell writes only its own right-hand side
        threadFor(n, [=] AMREX_GPU_DEVICE(int m) noexcept
        {
            const amrex::IntVect cell = cells[m];
            AMREX_ASSERT(mask(cell) == 1 || mask(cell) == 2 || mask(cell) == 3);
            t[LS_RHS * n + m] = lsk::reinitRHS(f, cell[0], cell[1], cell[2], mask(cell), t[LS_SGN * n + m], t[LS_PSI0 * n + m],
                                               smask[m], t[LS_RATIO * n + m], dx);
        });
    }
}

} /*End namespace mycode */

