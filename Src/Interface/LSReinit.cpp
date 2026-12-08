#include "Interface.H"
#include <AdvectLS_helper.H>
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

    //! fill ls_gamma, nbr psi used 1 layer
    LSGammaIdentification();

    //! fill LS_S and LS_R, nbr psi used 1 layer
    LSSIdentification();

    //! interface cells: LS_Gamma and LS_S do not change during the iterations, so LS_Dealta and LS_Sum
    //! are zero outside these cells for the whole reinitialisation and only these cells are recomputed
    //! a fresh object: LayoutData::define keeps the vectors it already holds (m_data.resize), so defining again
    //! appended this call's cells to those of every earlier call (exact, the extra cells recompute zeros, but the
    //! list grew until the next regrid that changed the grids)
    LS_GammaIndex_ = amrex::LayoutData<std::vector<amrex::IntVect>>(LS_Gamma.boxArray(), LS_Gamma.DistributionMap());
    for (amrex::MFIter mfi(LS_Gamma); mfi.isValid(); ++mfi)
    {
        auto &gidx = LS_GammaIndex_[mfi];
        const auto ls_gamma = LS_Gamma.const_array(mfi);
        amrex::Loop(mfi.validbox(), [&](int i, int j, int k)
        {
            if (ls_gamma(i, j, k) > 0) gidx.emplace_back(AMREX_D_DECL(i, j, k));
        });
    }
    LS_Dealta.setVal(0.0);
    //! BUGFIX 11/07/2023 (see LSSum): LS_Sum must be zero outside the interface cells
    LS_Sum.setVal(0.0);

    //! ghost layers read inside the iterations: 3 (WENO5; the other stencils use 1); the remaining
    //! layers are filled once after the iterations
    const int ng_iter = std::min(3, psi.nGrow());

    //! fill LS_Sourec comp 1 and 2
    for (amrex::MFIter mfi(LS_Source); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        auto source = LS_Source.array(mfi);
        const auto& f = psi.const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            source(i, j, k, 2) = f(i, j, k);
            source(i, j, k, 1) = f(i, j, k) / std::sqrt(f(i, j, k) * f(i, j, k) + dx[0] * dx[0]);
        });
    }

    do
    {
        for (amrex::MFIter mfi(LS_Source); mfi.isValid(); ++mfi)
        {
            auto source = LS_Source.array(mfi);
            const auto &f = psi.const_array(mfi);

            const auto &index = Index_[mfi];

            for (auto &&cell : index)
            {
                source(cell, 3) = f(cell);
            }
        }

        //! 1. LS_Delta fill in LSCIdentification, nbr psi used 1 layer
        //! 2. LS_Sum fill, nbr psi used 1 layer
        //! 3. using weno5 find LS_Source component 0
        //!    in WENO5 3 nbrs of psi are required               
        TubeComputeLevelSetRHS();

        for (amrex::MFIter mfi(LS_Source); mfi.isValid(); ++mfi)
        {
            auto source = LS_Source.array(mfi);
            const auto &f = psi.array(mfi);

            const auto &index = Index_[mfi];

            for (auto &&cell : index)
            {
                f(cell) = source(cell, 3) + tau * source(cell, 0);
            }
        }

        //? WILL THERE BE NEED TO FILL THE C/F GHOST CELLS?
        PhaseFieldBC(ng_iter);

        //? SHOULD THERE BE A SYNC OF PROCESSORS BEFORE DOING THIS STEP?
        TubeComputeLevelSetRHS();

        for (amrex::MFIter mfi(LS_Source); mfi.isValid(); ++mfi)
        {
            auto source = LS_Source.array(mfi);
            const auto &f = psi.array(mfi);
            const auto &index = Index_[mfi];

            for (auto &&cell : index)
            {
                f(cell) = 0.75 * source(cell, 3) + 0.25 * f(cell) + 0.25 * tau * source(cell, 0);
            }
        }

        PhaseFieldBC(ng_iter);
        TubeComputeLevelSetRHS();

        for (amrex::MFIter mfi(LS_Source); mfi.isValid(); ++mfi)
        {
            auto source = LS_Source.array(mfi);
            const auto &f = psi.array(mfi);

            const auto &index = Index_[mfi];

            for (auto &&cell : index)
            {
                f(cell) = (1.0/3.0) * source(cell, 3) + (2.0/3.0) * f(cell) + (2.0/3.0) * tau * source(cell, 0);
            }
        }

        PhaseFieldBC(ng_iter);
        Residue = 0.0;
        for (amrex::MFIter mfi(LS_Source); mfi.isValid(); ++mfi)
        {
            auto source = LS_Source.array(mfi);
            const auto &f = psi.array(mfi);
            const auto &index = Index_[mfi];

            for (auto &&cell : index)
            {
                if (Residue < fabs(source(cell, 3) - f(cell)))
                    Residue = fabs(source(cell, 3) - f(cell));
            }
        }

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
            long n = 0;
            amrex::LoopOnCpu(is.second, [&](int i, int j, int k) { if (mask(i, j, k) > 0) n++; });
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
    amrex::LayoutData<std::vector<amrex::IntVect>> s_index(sba, sdm);
    for (amrex::MFIter mfi(s_mask); mfi.isValid(); ++mfi)
    {
        const auto mask = s_mask.const_array(mfi);
        auto &idx = s_index[mfi];
        amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) { if (mask(i, j, k) > 0) idx.emplace_back(AMREX_D_DECL(i, j, k)); });
    }
    amrex::iMultiFab s_gamma(sba, sdm, 1, 0), s_s(sba, sdm, 6, 0);
    amrex::MultiFab s_r(sba, sdm, 1, 0), s_delta(sba, sdm, 1, 0), s_sum(sba, sdm, 1, 0), s_source(sba, sdm, 4, 0);
    BL_PROFILE_VAR_STOP(bl_setup);

    auto swap_all = [&]()
    {
        std::swap(psi, s_psi);
        std::swap(Mask_, s_mask);
        std::swap(Index_, s_index);
        std::swap(LS_Gamma, s_gamma);
        std::swap(LS_S, s_s);
        std::swap(LS_R, s_r);
        std::swap(LS_Dealta, s_delta);
        std::swap(LS_Sum, s_sum);
        std::swap(LS_Source, s_source);
    };
    swap_all();
    LSReinit();
    swap_all();
    LS_GammaIndex_ = amrex::LayoutData<std::vector<amrex::IntVect>>();   //! belonged to the layout just released

    BL_PROFILE_VAR("Interface::LSReinitSplit()_copyback", bl_back);
    psi.ParallelCopy(s_psi, 0, 0, 1, amrex::IntVect(0), amrex::IntVect(0), period);
    PhaseFieldBC();
    BL_PROFILE_VAR_STOP(bl_back);
}

void Interface::LSGammaIdentification()
{
    BL_PROFILE("Interface::LSGammaIdentification()");
    LS_Gamma.setVal(-1);
    amrex::Real Xp, Xm, Yp, Ym, Zp, Zm;
    for (amrex::MFIter mfi(LS_Gamma); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        const auto &f = psi.array(mfi);
        auto ls_gamma = LS_Gamma.array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Xp = f(i, j, k) * f(i + 1, j, k);
            Xm = f(i, j, k) * f(i - 1, j, k);
            Yp = f(i, j, k) * f(i, j + 1, k);
            Ym = f(i, j, k) * f(i, j - 1, k);
            Zp = f(i, j, k) * f(i, j, k + 1);
            Zm = f(i, j, k) * f(i, j, k - 1);

            if (fabs(Xp) < 1.0E-12 || fabs(Xm) < 1.0E-12 || fabs(Yp) < 1.0E-12 || fabs(Ym) < 1.0E-12 || fabs(Zp) < 1.0E-12 || fabs(Zm) < 1.0E-12)
            {
                ls_gamma(i, j, k) = 1;
            }
            if (Xp < 0.0 || Xm < 0.0 || Yp < 0.0 || Ym < 0.0 || Zp < 0.0 || Zm < 0.0)
            {
                ls_gamma(i, j, k) = 1;
            }
        });
    }
}

void Interface::LSSIdentification()
{
    BL_PROFILE("Interface::LSSIdentification()");
    amrex::Real Xp, Xm, Yp, Ym, Zp, Zm, sum;
    LS_S.setVal(-1);
    LS_R.setVal(0.0);
    for (amrex::MFIter mfi(LS_S); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        auto ls_s = LS_S.array(mfi);
        auto ls_r = LS_R.array(mfi);
        auto ls_gamma = LS_Gamma.const_array(mfi);
        const auto &f = psi.array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (ls_gamma(i,j,k) > 0)
            {
                Xp = f(i, j, k) * f(i + 1, j, k);
                Xm = f(i, j, k) * f(i - 1, j, k);
                Yp = f(i, j, k) * f(i, j + 1, k);
                Ym = f(i, j, k) * f(i, j - 1, k);
                Zp = f(i, j, k) * f(i, j, k + 1);
                Zm = f(i, j, k) * f(i, j, k - 1);

                sum = 0.0 ;
                if( Xp < 0.0 ) { ls_s(i, j, k, 0) = 1 ; sum += f(i+1,j,k) ; }
                if( Xm < 0.0 ) { ls_s(i, j, k, 1) = 1 ; sum += f(i-1,j,k) ; }
                if( Yp < 0.0 ) { ls_s(i, j, k, 2) = 1 ; sum += f(i,j+1,k) ; }
                if( Ym < 0.0 ) { ls_s(i, j, k, 3) = 1 ; sum += f(i,j-1,k) ; }
                if( Zp < 0.0 ) { ls_s(i, j, k, 4) = 1 ; sum += f(i,j,k+1) ; }
                if( Zm < 0.0 ) { ls_s(i, j, k, 5) = 1 ; sum += f(i,j,k-1) ; }
                if
                (
                    ls_s(i, j, k, 0) == 1 || 
                    ls_s(i, j, k, 1) == 1 || 
                    ls_s(i, j, k, 2) == 1 || 
                    ls_s(i, j, k, 3) == 1 || 
                    ls_s(i, j, k, 4) == 1 || 
                    ls_s(i, j, k, 5) == 1
                )
                {
                    ls_r(i, j, k) = f(i, j, k) / sum;
                }
            }            
        });
    }
}

void Interface::TubeComputeLevelSetRHS()
{
    BL_PROFILE("Interface::TubeComputeLevelSetRHS()");
    amrex::Real Psix_L, Psix_R, Psiy_L, Psiy_R, Psiz_L, Psiz_R, SignPsi;
    amrex::Real Psix_L_Plus, Psix_R_Plus, Psiy_L_Plus, Psiy_R_Plus, Psiz_L_Plus, Psiz_R_Plus;
    amrex::Real Psix_L_Minus, Psix_R_Minus, Psiy_L_Minus, Psiy_R_Minus, Psiz_L_Minus, Psiz_R_Minus;
    amrex::Real A, B, C;

    LSCIdentification();
    LSSum();

    const amrex::Real *dx = mesh_.geometry().CellSize();

    for (amrex::MFIter mfi(LS_Source); mfi.isValid(); ++mfi)
    {
        auto source = LS_Source.array(mfi);
        auto mask = Mask_.const_array(mfi);
        const auto &f = psi.array(mfi);
        auto ls_r = LS_R.const_array(mfi);
        auto ls_sum = LS_Sum.const_array(mfi);
        auto ls_delta = LS_Dealta.const_array(mfi);

        const auto &index = Index_[mfi];
        for (auto &&cell : index)
        {
            int i = cell[0], j = cell[1], k = cell[2];
            if (mask(cell) != 3 && mask(cell) != 2 && mask(cell) != 1)
            {
                amrex::PrintToFile("log") << "Trouble in defining mask for tube T \n";
                amrex::PrintToFile("log") << mask(cell) << "\t" << cell << "\n";
                exit(1);
            }

            if (mask(cell) == 3)
            {
                WENO5_LS(Psix_L, Psix_R, Psiy_L, Psiy_R, Psiz_L, Psiz_R, i, j, k, dx, f);
            }
            else if (mask(cell) == 2 || mask(cell) == 1)
            {
                Psix_R = (f(i + 1, j, k) - f(i, j, k)) / dx[0];
                Psix_L = (f(i, j, k) - f(i - 1, j, k)) / dx[0];
                Psiy_R = (f(i, j + 1, k) - f(i, j, k)) / dx[1];
                Psiy_L = (f(i, j, k) - f(i, j - 1, k)) / dx[1];
                Psiz_R = (f(i, j, k + 1) - f(i, j, k)) / dx[2];
                Psiz_L = (f(i, j, k) - f(i, j, k - 1)) / dx[2];
            }
            SignPsi = source(i, j, k, 1);
            Psix_L_Plus = Maximum2(Psix_L,0.0) ; Psix_L_Minus = Minimum2(Psix_L,0.0) ;
            Psix_R_Plus = Maximum2(Psix_R,0.0) ; Psix_R_Minus = Minimum2(Psix_R,0.0) ;
            Psiy_L_Plus = Maximum2(Psiy_L,0.0) ; Psiy_L_Minus = Minimum2(Psiy_L,0.0) ;
            Psiy_R_Plus = Maximum2(Psiy_R,0.0) ; Psiy_R_Minus = Minimum2(Psiy_R,0.0) ;
            Psiz_L_Plus = Maximum2(Psiz_L,0.0) ; Psiz_L_Minus = Minimum2(Psiz_L,0.0) ;
            Psiz_R_Plus = Maximum2(Psiz_R,0.0) ; Psiz_R_Minus = Minimum2(Psiz_R,0.0) ;

            if( source(i,j,k,2) > 0.0 || fabs(source(i,j,k,2)) < 1.0E-12 ) 
            {
                A = Maximum2(Psix_L_Plus * Psix_L_Plus, Psix_R_Minus * Psix_R_Minus);
                B = Maximum2(Psiy_L_Plus * Psiy_L_Plus, Psiy_R_Minus * Psiy_R_Minus);
                C = Maximum2(Psiz_L_Plus * Psiz_L_Plus, Psiz_R_Minus * Psiz_R_Minus);
            }
            else
            {
                A = Maximum2(Psix_L_Minus * Psix_L_Minus, Psix_R_Plus * Psix_R_Plus);
                B = Maximum2(Psiy_L_Minus * Psiy_L_Minus, Psiy_R_Plus * Psiy_R_Plus);
                C = Maximum2(Psiz_L_Minus * Psiz_L_Minus, Psiz_R_Plus * Psiz_R_Plus);
            }

            source(i, j, k, 0) = SignPsi * (1.0 - sqrt(A + B + C));
            source(i, j, k, 0) += 0.5 * ls_delta(i, j, k) * (ls_r(i, j, k) * ls_sum(i, j, k) - f(i, j, k)) / dx[0];
        }
    }
}

void Interface::LSCIdentification()
{
    BL_PROFILE("Interface::LSCIdentification()");
    amrex::Real Xp, Xm, Yp, Ym, Zp, Zm;

    //! LS_Dealta is zero outside the interface cells (set in LSReinit); recompute it on them
    for (amrex::MFIter mfi(LS_Gamma); mfi.isValid(); ++mfi)
    {
        auto ls_delta = LS_Dealta.array(mfi);
        auto ls_s = LS_S.const_array(mfi);
        const auto &f = psi.array(mfi);

        for (auto &&cell : LS_GammaIndex_[mfi])
        {
            int i = cell[0], j = cell[1], k = cell[2];
            Xp = f(i, j, k) * f(i + 1, j, k);
            Yp = f(i, j, k) * f(i, j + 1, k);
            Zp = f(i, j, k) * f(i, j, k + 1);
            Xm = f(i, j, k) * f(i - 1, j, k);
            Ym = f(i, j, k) * f(i, j - 1, k);
            Zm = f(i, j, k) * f(i, j, k - 1);

            amrex::Real d = 0.0;
            if (Xp < 0.0 && ls_s(i, j, k, 0) > 0)
                d = 1.0;
            if (Xm < 0.0 && ls_s(i, j, k, 1) > 0)
                d = 1.0;
            if (Yp < 0.0 && ls_s(i, j, k, 2) > 0)
                d = 1.0;
            if (Ym < 0.0 && ls_s(i, j, k, 3) > 0)
                d = 1.0;
            if (Zp < 0.0 && ls_s(i, j, k, 4) > 0)
                d = 1.0;
            if (Zm < 0.0 && ls_s(i, j, k, 5) > 0)
                d = 1.0;
            ls_delta(i, j, k) = d;
        }
    }
}

void Interface::LSSum()
{
    BL_PROFILE("Interface::LSSum()");
    //! BUGFIX 11/07/2023
    // This was causing the nan/inf in the Psi after reinitialization 
    // checked in Advection code
    //! LS_Sum is set to zero once per reinitialisation (LSReinit); only the interface cells are written
    amrex::Real sum;
    for (amrex::MFIter mfi(LS_Gamma); mfi.isValid(); ++mfi)
    {
        auto ls_sum = LS_Sum.array(mfi);
        auto ls_s = LS_S.const_array(mfi);
        const auto &f = psi.array(mfi);

        for (auto &&cell : LS_GammaIndex_[mfi])
        {
            int i = cell[0], j = cell[1], k = cell[2];
            sum = 0.0;
            if( ls_s(i, j, k, 0) == 1 ) { sum += f(i+1,j,k) ; }
            if( ls_s(i, j, k, 1) == 1 ) { sum += f(i-1,j,k) ; }
            if( ls_s(i, j, k, 2) == 1 ) { sum += f(i,j+1,k) ; }
            if( ls_s(i, j, k, 3) == 1 ) { sum += f(i,j-1,k) ; }
            if( ls_s(i, j, k, 4) == 1 ) { sum += f(i,j,k+1) ; }
            if( ls_s(i, j, k, 5) == 1 ) { sum += f(i,j,k-1) ; }

            ls_sum(i, j, k) = sum;
        }
    }
}

} /*End namespace mycode */

