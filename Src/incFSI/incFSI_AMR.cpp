#include "incFSI.H"
#include <AMReX_ParmParse.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_PhysBCFunct.H>
#include <amr_utility.H>
#include <AMReX_MultiFabUtil.H>
#include <ThreadFor.H>

namespace mycode
{

    namespace
    {
        //! b_Pmask = 1 in the cells of its box that have a cut cell (mask 2) of the same box within band_size cells in every
        //! direction, 0 elsewhere. Round 3: the band around each cut cell is found by widening a flag field by band_size
        //! cells in x, then y, then z (before: every cut cell wrote the cube around itself, which kernels running at the
        //! same time must not do); the same cells
        void get_banded_mask(const amrex::IArrayBox& a_Pmask, amrex::IArrayBox& b_Pmask, int band_size)
        {
            const amrex::Box &bx = b_Pmask.box();
            const auto lo = amrex::lbound(bx), hi = amrex::ubound(bx);
            amrex::IArrayBox tmp_fab(bx, 1, amrex::The_Async_Arena());

            auto const &mask = a_Pmask.const_array();
            auto const &b_mask = b_Pmask.array();
            auto const &tmp = tmp_fab.array();
            const int n = band_size;

            threadBoxFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                int near_cut = 0;
                for (int q = amrex::max(i - n, lo.x); q <= amrex::min(i + n, hi.x); q++) near_cut |= (mask(q, j, k) == 2) ? 1 : 0;
                b_mask(i, j, k) = near_cut;
            });
            threadBoxFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                int near_cut = 0;
                for (int q = amrex::max(j - n, lo.y); q <= amrex::min(j + n, hi.y); q++) near_cut |= b_mask(i, q, k);
                tmp(i, j, k) = near_cut;
            });
            threadBoxFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                int near_cut = 0;
                for (int q = amrex::max(k - n, lo.z); q <= amrex::min(k + n, hi.z); q++) near_cut |= tmp(i, j, q);
                b_mask(i, j, k) = near_cut;
            });
        }

    } // namespace 

void incFSI::FillPatchAroundBox_vel()
{
    BL_PROFILE("FillPatchAroundBox_vel()");
    if(max_level > 0)
    {
        for(int lev = 0;lev <= finest_level;lev++)
        {
            //! create temp field data
            amrex::BoxArray xba = amrex::convert(grids[lev], amrex::IntVect::TheDimensionVector(0));
            amrex::BoxArray yba = amrex::convert(grids[lev], amrex::IntVect::TheDimensionVector(1));
            amrex::BoxArray zba = amrex::convert(grids[lev], amrex::IntVect::TheDimensionVector(2));
            amrex::MultiFab tmp_xvel(xba, dmap[lev], 1, Nghost);
            amrex::MultiFab tmp_yvel(yba, dmap[lev], 1, Nghost);
            amrex::MultiFab tmp_zvel(zba, dmap[lev], 1, Nghost);

            tmp_xvel.setVal(0.0);
            tmp_yvel.setVal(0.0);
            tmp_zvel.setVal(0.0);

            amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> tmp_vel = {&tmp_xvel, &tmp_yvel, &tmp_zvel};
            amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> cvel;
            amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> fvel;

            cvel.resize(1);
            fvel.resize(1);
            cvel[0] = {&u[lev - 1], &v[lev - 1], &w[lev - 1]};
            fvel[0] = {&u[lev], &v[lev], &w[lev]};

            //! face_dive_free_mapper
            FillPatch(lev, Time, tmp_vel, cvel, {Time}, fvel, {Time}, 0, 1, geom, ref_ratio, physbc_fill_u, physbc_fill_v, physbc_fill_w, use_linear_mapper);

            XVelBoundaryConditions(lev, Time, tmp_xvel);
            YVelBoundaryConditions(lev, Time, tmp_yvel);
            ZVelBoundaryConditions(lev, Time, tmp_zvel);
            std::swap(tmp_xvel, u[lev]);
            std::swap(tmp_yvel, v[lev]);
            std::swap(tmp_zvel, w[lev]);
        }
    }     
}

void incFSI::FillPatchAroundBox_Pressure()
{
    BL_PROFILE("FillPatchAroundBox_Pressure()");
    if(max_level > 0)
    {
        for(int lev = 0;lev <= finest_level;lev++)
        {
            //! create temp field data
            amrex::MultiFab tmp_Pressure(grids[lev], dmap[lev], 1, Nghost);
            tmp_Pressure.setVal(0.0);
            FillPatch(lev, Time, tmp_Pressure, {&Pressure[lev - 1]}, {Time}, {&Pressure[lev]}, {Time}, 0, 1, geom, ref_ratio);

            PressureBoundaryConditions(lev, Time, tmp_Pressure);
            std::swap(tmp_Pressure, Pressure[lev]);
        }
    }     
}

void incFSI::FillPatchAroundBox()
{
    BL_PROFILE("FillPatchAroundBox()");
    FillPatchAroundBox_vel();
    FillPatchAroundBox_Pressure();
}

void incFSI::MakeNewLevelFromScratch 
(
    int lev, 
    amrex::Real time, 
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm
)
{
    BL_PROFILE("incFSI::MakeNewLevelFromScratch()");
    // amrex::PrintToFile("log") << "incFSI::MakeNewLevelFromScratch() lev " << lev << "\n";

    //! Allocate memory for this level and initialise data
    AllocateMemory(lev, ba, dm);
    if(N_IF > 0) MakeInterface(lev, ba, dm);

    //! initialise data on this level
    SetInitialFlowField(lev);
    if(lev > 0)
    {
        amrex::BoxArray xba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(0));
        amrex::BoxArray yba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(1));
        amrex::BoxArray zba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(2));

        amrex::MultiFab tmp_Pressure(ba, dm, 1, Nghost);
        amrex::MultiFab tmp_xvel(xba, dm, 1, Nghost);
        amrex::MultiFab tmp_yvel(yba, dm, 1, Nghost);
        amrex::MultiFab tmp_zvel(zba, dm, 1, Nghost);
        tmp_Pressure.setVal(0.0);
        tmp_xvel.setVal(0.0);
        tmp_yvel.setVal(0.0);
        tmp_zvel.setVal(0.0);

        amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> tmp_vel = {&tmp_xvel, &tmp_yvel, &tmp_zvel};
        amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> cvel;
        amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> fvel;

        cvel.resize(1);
        fvel.resize(1);
        cvel[0] = {&u[lev - 1], &v[lev - 1], &w[lev - 1]};
        fvel[0] = {&u[lev], &v[lev], &w[lev]};

        //! face_dive_free_mapper
        FillPatch(lev, Time, tmp_vel, cvel, {Time}, fvel, {Time}, 0, 1, geom, ref_ratio, physbc_fill_u, physbc_fill_v, physbc_fill_w, use_linear_mapper);
        FillPatch(lev, time, tmp_Pressure,{&Pressure[lev - 1]}, {0.0}, {&Pressure[lev]}, {0.0}, 0, 1, geom, ref_ratio);

        std::swap(tmp_xvel, u[lev]);
        std::swap(tmp_yvel, v[lev]);
        std::swap(tmp_zvel, w[lev]);
        std::swap(tmp_Pressure, Pressure[lev]);
    }

    XVelBoundaryConditions(lev, time, u[lev]);
    YVelBoundaryConditions(lev, time, v[lev]);
    ZVelBoundaryConditions(lev, time, w[lev]);

    if (N_IF == 0)
    {
        PMask[lev].setVal(1);
        UMask[lev].setVal(1);
        VMask[lev].setVal(1);
        WMask[lev].setVal(1);
    }
}    

void incFSI::MakeNewLevelFromCoarse 
(
    int lev, 
    amrex::Real time, 
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm
)
{
    BL_PROFILE("incFSI::MakeNewLevelFromCoarse()");
    //! Allocate memory for this level
    AllocateMemory(lev, ba, dm);

    if(N_IF > 0) MakeNewLevelFromCoarse_interface(lev, time, ba, dm);


    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> Vel, Vel_c;
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> Velold, Velold_c;
    for (int i = 0; i < AMREX_SPACEDIM; i++)
    {
        if (i == 0)
        {
            Vel[i] = &(u[lev]);
            Vel_c[i] = &(u[lev - 1]);
            Velold[i] = &(uold[lev]);
            Velold_c[i] = &(uold[lev - 1]);
        }
        else if (i == 1)
        {
            Vel[i] = &(v[lev]);
            Vel_c[i] = &(v[lev - 1]);
            Velold[i] = &(vold[lev]);
            Velold_c[i] = &(vold[lev - 1]);
        }
        else if (i == 2)
        {
            Vel[i] = &(w[lev]);
            Vel_c[i] = &(w[lev - 1]);
            Velold[i] = &(wold[lev]);
            Velold_c[i] = &(wold[lev - 1]);
        }
    }

    FillCoarsePatch(lev, time, Vel, Vel_c, 0, 1, geom, ref_ratio, physbc_fill_u, physbc_fill_v, physbc_fill_w, use_linear_mapper);
    FillCoarsePatch(lev, time, Velold, Velold_c, 0, 1, geom, ref_ratio, physbc_fill_u, physbc_fill_v, physbc_fill_w, use_linear_mapper);

    // ComputeCollocatedVelocityField(lev);
    FillCoarsePatch(lev, time, Pressure[lev], Pressure[lev-1], 0, 1, geom, ref_ratio);
    FillCoarsePatch(lev, time, Pstar[lev], Pstar[lev-1], 0, 1, geom, ref_ratio);

    // TODO : if physcbc of old data are required then?
    //! fill physbcs
    XVelBoundaryConditions(lev, time, u[lev]);
    YVelBoundaryConditions(lev, time, v[lev]);
    ZVelBoundaryConditions(lev, time, w[lev]);
    PressureBoundaryConditions(lev, time, Pressure[lev]);

    U[lev].setVal(0.0);
    RHS[lev].setVal(0.0);
    Umag[lev].setVal(0.0);
    Vorticity[lev].setVal(0.0);
    MagVort[lev].setVal(0.0);
}

void incFSI::RemakeLevel 
(
    int lev, 
    amrex::Real time, 
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm
)
{
    BL_PROFILE("incFSI::RemakeLevel()");
    // amrex::PrintToFile("log") << "incFSI::RemakeLevel lev " << lev << "\n";
    if(N_IF > 0) RemakeInterface(lev, time, ba, dm);
    //! create temp field data
    amrex::BoxArray xba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(0));
    amrex::BoxArray yba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(1));
    amrex::BoxArray zba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(2));

    amrex::MultiFab tmp_xvel(xba, dm, 1, Nghost);
    amrex::MultiFab tmp_yvel(yba, dm, 1, Nghost);
    amrex::MultiFab tmp_zvel(zba, dm, 1, Nghost);
    amrex::MultiFab tmp_xvel_old(xba, dm, 1, Nghost);
    amrex::MultiFab tmp_yvel_old(yba, dm, 1, Nghost);
    amrex::MultiFab tmp_zvel_old(zba, dm, 1, Nghost);

    amrex::MultiFab tmp_U(ba, dm, AMREX_SPACEDIM, Nghost);
    amrex::MultiFab tmp_Pressure(ba, dm, 1, Nghost);
    amrex::MultiFab tmp_Pstar(ba, dm, 1, Nghost);
    amrex::MultiFab tmp_RHS(ba, dm, 1, 0);
    amrex::MultiFab tmp_Umag(ba, dm, 1, 0);
    amrex::MultiFab tmp_Vorticity(ba, dm, AMREX_SPACEDIM, 0);
    amrex::MultiFab tmp_MagVort(ba, dm, 1, 0);

    //! fill from old current level and coarse level
    //! need to pass the current data also
    amrex::Vector<amrex::MultiFab *> cP(1), cPstar(1);
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> tmp_vel = {&tmp_xvel, &tmp_yvel, &tmp_zvel};
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> tmp_vel_old = {&tmp_xvel_old, &tmp_yvel_old, &tmp_zvel_old};

    amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> cvel(2);
    amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> fvel(2);

    cvel[0] = {&uold[lev - 1], &vold[lev - 1], &wold[lev - 1]};
    cvel[1] = {&u[lev - 1], &v[lev - 1], &w[lev - 1]};
    fvel[0] = {&uold[lev], &vold[lev], &wold[lev]};
    fvel[1] = {&u[lev], &v[lev], &w[lev]};

    amrex::Vector<amrex::Real> ctime(2);
    amrex::Vector<amrex::Real> ftime(2);

    if (lev > 0)
    {
        ctime[0] = t_old;
        ctime[1] = t_new;

        cP[0] = &Pressure[lev - 1];
        cPstar[0] = &Pstar[lev - 1];
    }
    ftime[0] = t_old;
    ftime[1] = t_new;

    //! face_dive_free_mapper
    FillPatch(lev, Time, tmp_vel, cvel, ctime, fvel, ftime, 0, 1, geom, ref_ratio, physbc_fill_u, physbc_fill_v, physbc_fill_w, use_linear_mapper);
    FillPatch(lev, Time, tmp_vel_old, cvel, ctime, fvel, ftime, 0, 1, geom, ref_ratio, physbc_fill_u, physbc_fill_v, physbc_fill_w, use_linear_mapper);

    //! no need of time interpolation of following
    FillPatch(lev, time, tmp_Pressure, cP, {ctime[0]}, {&Pressure[lev]}, {ftime[0]}, 0, 1, geom, ref_ratio);
    FillPatch(lev, time, tmp_Pstar, cPstar, {ctime[0]}, {&Pstar[lev]}, {ftime[0]}, 0, 1, geom, ref_ratio);

    //! these are not required to interpolate from coarse
    tmp_U.setVal(0.0);
    tmp_RHS.setVal(0.0);
    tmp_Umag.setVal(0.0);
    tmp_Vorticity.setVal(0.0);
    tmp_MagVort.setVal(0.0);

    //! now swap newly created level data with current level data
    std::swap(tmp_xvel, u[lev]);
    std::swap(tmp_yvel, v[lev]);
    std::swap(tmp_zvel, w[lev]);
    std::swap(tmp_xvel_old, uold[lev]);
    std::swap(tmp_yvel_old, vold[lev]);
    std::swap(tmp_zvel_old, wold[lev]);
    std::swap(tmp_U, U[lev]);
    std::swap(tmp_Pressure, Pressure[lev]);
    std::swap(tmp_Pstar, Pstar[lev]);
    std::swap(tmp_RHS, RHS[lev]);
    std::swap(tmp_Umag, Umag[lev]);
    std::swap(tmp_Vorticity, Vorticity[lev]);
    std::swap(tmp_MagVort, MagVort[lev]);

    if (StopAtSteady)
    {
        amrex::MultiFab tmp_UmagOld(ba, dm, 1, 0);
        tmp_UmagOld.setVal(0.0);
        std::swap(tmp_UmagOld, UmagOld[lev]);
    }

    if (RKOrder == 2)
    {
        FRK_u[lev] = amrex::MultiFab(xba, dm, 1, Nghost);
        FRK_v[lev] = amrex::MultiFab(yba, dm, 1, Nghost);
        FRK_w[lev] = amrex::MultiFab(zba, dm, 1, Nghost);
        FRK_P[lev] = amrex::MultiFab(ba, dm, 1, Nghost);
    }

    // TODO : if physcbc of old data are required then?
    //! fill physbcs
    XVelBoundaryConditions(lev, time, u[lev]);
    YVelBoundaryConditions(lev, time, v[lev]);
    ZVelBoundaryConditions(lev, time, w[lev]);
    PressureBoundaryConditions(lev, time, Pressure[lev]);

    //! wall qty at left wall only
    // amrex::LayoutData<std::vector<wall_qty>> tmp_WallQty_(ba, dm);
    // for (amrex::MFIter mfi(tmp_WallQty_); mfi.isValid(); ++mfi)
    // {
    //     const amrex::Box &bx = mfi.validbox();
    //     auto &wall_qty_ = tmp_WallQty_[mfi];

    //     if (bx.smallEnd(0) == geom[lev].Domain().smallEnd(0))
    //     {
    //         wall_qty_.resize(bx.length(1));
    //     }
    // }

    // std::swap(tmp_WallQty_, WallQty_[lev]);
}

amrex::DistributionMapping incFSI::MakeDistributionMap(int lev, amrex::BoxArray const& ba)
{
    BL_PROFILE("incFSI::MakeDistributionMap()");

    static bool params_read = false;
    if (!params_read)
    {
        amrex::ParmParse pp("lb");
        pp.query("weighted", lb_weighted);
        pp.query("band_weight", lb_band_weight);
        pp.query("band_cells", lb_band_cells);
        pp.query("method", lb_method);
        pp.query("verbose", lb_verbose);
        pp.query("memory_order", lb_memory_order);
        if (lb_band_cells < 0) lb_band_cells = LAYERS + stencil_ + 1;
        params_read = true;
    }

    const int nprocs = amrex::ParallelDescriptor::NProcs();
    //! only the finest level carries the cut-cell / outer-layer work; the cost is
    //! estimated from the (already remade) level-set of the next coarser level
    bool use_weights = lb_weighted && nprocs > 1 && N_IF > 0 && lev == max_level && lev > 0
                       && lev - 1 <= finest_level && static_cast<int>(interfaces.size()) > lev - 1
                       && !interfaces[lev - 1].empty();
    if (use_weights)
    {
        for (auto &&solid : interfaces[lev - 1])
        {
            if (!solid->Psi().ok() || solid->Psi().boxArray() != grids[lev - 1]) use_weights = false;
        }
    }
    if (!use_weights)
    {
        if (lb_memory_order) return amrex::AmrCore::MakeDistributionMap(lev, ba);
        //! lb.memory_order = 0: AMReX's default space-filling-curve map (weights = cells per box), but with curve
        //! piece k on rank k. The default gives the heaviest piece to the rank with the least memory allocated in
        //! FABs (DistributionMapping::LeastUsedCPUs), so any change in allocations changes the map at a regrid and,
        //! through the order of global sums, the results at round-off level (docs/reproducibility.md).
        std::vector<amrex::Long> wgts(ba.size());
        for (int i = 0; i < static_cast<int>(ba.size()); i++) wgts[i] = ba[i].numPts();
        amrex::DistributionMapping dm;
        dm.SFCProcessorMap(ba, wgts, nprocs, false);
        return dm;
    }

    //! level-set of level lev-1 on the coarsened new boxes
    const int nboxes = ba.size();
    amrex::BoxArray cba(ba);
    cba.coarsen(ref_ratio[lev - 1]);
    amrex::DistributionMapping dm_tmp(ba);
    const int rr3 = AMREX_D_TERM(ref_ratio[lev - 1][0], *ref_ratio[lev - 1][1], *ref_ratio[lev - 1][2]);

    //! |psi| < band (coarse cell centres; margin of half a coarse cell diagonal)
    const amrex::Real dxf = geom[lev].CellSize(0);
    const amrex::Real dxc = geom[lev - 1].CellSize(0);
    const amrex::Real band = lb_band_cells * dxf + 0.5 * std::sqrt(3.0) * dxc;

    amrex::Vector<amrex::Real> cost(nboxes, 0.0);
    amrex::iMultiFab near(cba, dm_tmp, 1, 0);
    near.setVal(0);
    for (auto &&solid : interfaces[lev - 1])
    {
        amrex::MultiFab cpsi(cba, dm_tmp, 1, 0);
        cpsi.setVal(1.0e30);
        cpsi.ParallelCopy(solid->Psi(), 0, 0, 1);
        for (amrex::MFIter mfi(cpsi); mfi.isValid(); ++mfi)
        {
            amrex::Array4<amrex::Real const> const &p = cpsi.const_array(mfi);
            amrex::Array4<int> const &nr = near.array(mfi);
            amrex::Loop(mfi.validbox(), [&](int i, int j, int k)
            {
                if (std::abs(p(i, j, k)) < band) nr(i, j, k) = 1;
            });
        }
    }
    for (amrex::MFIter mfi(near); mfi.isValid(); ++mfi)
    {
        long nnear = 0;
        amrex::Array4<int const> const &nr = near.const_array(mfi);
        amrex::Loop(mfi.validbox(), [&](int i, int j, int k) { nnear += nr(i, j, k); });
        const int ib = mfi.index();
        cost[ib] = static_cast<amrex::Real>(ba[ib].numPts()) + lb_band_weight * rr3 * nnear;
    }
    amrex::ParallelDescriptor::ReduceRealSum(cost.data(), nboxes);

    amrex::Real eff = 0.0;
    amrex::DistributionMapping dm = (lb_method == "knapsack")
        ? amrex::DistributionMapping::makeKnapSack(cost, eff, nprocs)
        : amrex::DistributionMapping::makeSFC(cost, ba, eff);

    if (lb_verbose)
    {
        //! efficiency (mean/max cost per rank) of AMReX's default map under the same cost model
        amrex::DistributionMapping dm_def = amrex::AmrCore::MakeDistributionMap(lev, ba);
        std::vector<amrex::Real> c(cost.begin(), cost.end());
        amrex::Real eff_def = 0.0;
        amrex::DistributionMapping::ComputeDistributionMappingEfficiency(dm_def, c, &eff_def);
        amrex::Real nnear_tot = 0.0, ncell_tot = 0.0;
        for (int ib = 0; ib < nboxes; ib++)
        {
            ncell_tot += ba[ib].numPts();
            nnear_tot += (cost[ib] - ba[ib].numPts()) / lb_band_weight;
        }
        amrex::PrintToFile("log") << "LB lev " << lev << ": boxes " << nboxes << ", cells " << ncell_tot
                                  << ", near-interface cells " << nnear_tot << ", estimated efficiency default "
                                  << eff_def << " -> " << lb_method << " " << eff << "\n";
    }
    return dm;
}

void incFSI::ClearLevel (int lev)
{
    BL_PROFILE("incFSI::ClearLevel()");
    //! clear field data on this level
    // amrex::PrintToFile("log") << "lev : " << lev << "\tClearLevel\n";
    u[lev].clear();
    v[lev].clear();
    w[lev].clear();
    U[lev].clear();
    Pressure[lev].clear();
    RHS[lev].clear();
    uold[lev].clear();
    vold[lev].clear();
    wold[lev].clear();
    Pstar[lev].clear();
    Umag[lev].clear();
    Vorticity[lev].clear();
    MagVort[lev].clear();
    if (StopAtSteady)
        UmagOld[lev].clear();

    //! Masks
    PMask[lev].clear();
    UMask[lev].clear();
    VMask[lev].clear();
    WMask[lev].clear();
    PMaskTemp[lev].clear();
    Index_Additional_Layers_LD[lev].clear();

    if (RKOrder == 2)
    {
        FRK_u[lev].clear();
        FRK_v[lev].clear();
        FRK_w[lev].clear();
        FRK_P[lev].clear();
        FRK_Psi[lev].clear();
    }
}

void incFSI::ErrorEst 
(
    int lev, 
    amrex::TagBoxArray& tags, 
    amrex::Real time, 
    int ngrow
)
{
    BL_PROFILE("incFSI::ErrorEst()");
    // amrex::PrintToFile("log") << "lev : " << lev << "\tErrorEst\n";
    static bool first = true;
    static amrex::Vector<amrex::Real> vorterr;

    // only do this during the first call to ErrorEst
    if (first)
    {
        first = false;
        // read in an array of "vorterr", which is the tagging threshold
        // tag values of "Vorticity" which are greater than vorterr
        // for that particular level
        amrex::ParmParse pp;
        if (tag_vort)
        {
            int n = pp.countval("vorterr");
            if (n > 0)
            {
                pp.getarr("vorterr", vorterr, 0, n);
            }
        }
    }

    const int tagval = amrex::TagBox::SET;

    if (tag_interface)
    {
        const auto dx = geom[lev].CellSizeArray();
        const amrex::Real tag_dist = N_TAG_LAYERS * dx[0];
        for (auto &&solid : interfaces[lev])
        {
            amrex::MultiFab &psi = solid->Psi();
            // amrex::iMultiFab &objmask = solid->Mask();

            {
                //! box by box, with threads inside each loop: the banded mask is that of a whole box (with tiles it was
                //! computed again for every tile)
                for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
                {
                    const amrex::Box& bx  = mfi.validbox();
                    amrex::Array4<amrex::Real> const &Psi = psi.array(mfi);
                    // amrex::Array4<int> const &obj_mask = objmask.array(mfi);
                    amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
                    const auto tagfab  = tags.array(mfi);
                    
                    if (N_TAG_LAYERS > 0 && lev == finest_level -1)
                    {
                        threadBoxFor(bx,
                        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            if (std::fabs(Psi(i,j,k)) < tag_dist)
                            {
                                tagfab(i, j, k) = tagval;
                            }
                        });
                    }
                    else
                    {
                        //! compute banded mask
                        amrex::IArrayBox BMask(mfi.validbox(), 1, amrex::The_Async_Arena());
                        get_banded_mask(PMask[lev][mfi], BMask, stencil_);

                        amrex::Array4<int> const &b_mask = BMask.array();

                        threadBoxFor(bx,
		                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
		                {
		                    if(b_mask(i,j,k) == 1 || pmask(i,j,k) > 1)
		                    {
		                        tagfab(i, j, k) = tagval;
		                    }
		                });
                    }
                }
            }
        }
    } 

    //! multiple regions
    if (tag_region)
    {
        const amrex::MultiFab& state = Pressure[lev];

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {
            for (amrex::MFIter mfi(state,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const amrex::Box& bx  = mfi.tilebox();
                // const auto statefab = state.array(mfi);
                const auto tagfab  = tags.array(mfi);
                
                //! iterate over tag_region boxes
                for (auto &&box : boxlist[lev])
                {
                    //! check if the current box 'bx' has valid intersection with 
                    //! box in the boxlist of tag_region boxes
                    amrex::Box isect = bx & box;
                    if (isect.ok())
                    {
                        //! mark the intersection box for tagging
                        amrex::ParallelFor(isect,
                        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            tagfab(i, j, k) = tagval;
                        });
                    }
                }
            }
        }
    }

    if (tag_vort && lev >= vorterr.size())
        return;

    //! vorticity based tagging
    if (tag_vort)
    {
        //! compute vorticity magnitude first
        ComputeVorticity(lev);

        const amrex::MultiFab &state = MagVort[lev];

#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        {

            for (amrex::MFIter mfi(state, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.tilebox();
                const auto statefab = state.array(mfi);
                const auto tagfab = tags.array(mfi);
                amrex::Real vorterror = vorterr[lev];

                amrex::ParallelFor(bx,
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    //! mark all the cells in interface
                    if (fabs(statefab(i, j, k)) >= vorterror)
                    {
                        tagfab(i, j, k) = tagval;
                    }
                });
            }
        }
    }
}    

void incFSI::MakeInterface
(
    int lev,  
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm
)
{
    BL_PROFILE("incFSI::MakeInterface()");
    // amrex::PrintToFile("log") << "incFSI::MakeInterface lev " << lev << "\n";
    if (N_IF > 0)
    {
        AllocateMemoryInterface(lev, ba, dm);
        for (auto &&solid : interfaces[lev])
        {   
            solid->PrescribeLevelSetMotion(0.0);//Creates levelset field at lev
        }
    }

    //Average down interface to lower lev
    if (lev > 0)
    {
        for (int i = 0; i < N_IF; i++)
        {		
            for(int ilev = lev ; ilev > 0;ilev--)
            {
                auto &&solid_f = interfaces[ilev][i]; 
                amrex::MultiFab &psi_f = solid_f->Psi();

                auto &&solid_c = interfaces[ilev - 1][i];
                amrex::MultiFab &psi_c = solid_c->Psi();

                amrex::average_down(psi_f, psi_c, 0 , 1, ref_ratio[ilev - 1][0]);
                psi_c.FillBoundary();
            }
        }
    }

    //GhostCellIdentfication(lev);
    ComputeMasks(lev);
    //! Tube is required for Marking cells
    //! during initialisation as new levels are created finest_level keeps updating
    //! hence not checking finest_level - 1, rather do on all levels
    // if (tag_tube)
    // {
    //     for (auto &&solid : interfaces[lev])
    //     {
    //         if (solid->isAdvectLS())
    //             solid->TubeIdentification();
    //     }
    // }
}  

void incFSI::MakeNewLevelFromCoarse_interface
(
    int lev,  
    amrex::Real time,
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm
)
{
    if (lev > 0)
    {
        AllocateMemoryInterface(lev, ba, dm);
        for (int i = 0; i < N_IF; i++)
        {
            auto &&solid_c = interfaces[lev - 1][i];
            amrex::MultiFab &psi_c = solid_c->Psi();

            auto &&solid_f = interfaces[lev][i];
            amrex::MultiFab &psi_f = solid_f->Psi();
            FillCoarsePatch(lev, time, psi_f, psi_c, 0, 1, geom, ref_ratio);

            //! set the volume0 and volume
            solid_f->setVolume0(solid_c->Volume_0());
            solid_f->setVolume(solid_c->Volume());
        }
    }

    GhostCellIdentification(lev);
}

void incFSI::RemakeInterface
(
    int lev,  
    amrex::Real time,
    const amrex::BoxArray& ba,
    const amrex::DistributionMapping& dm
)
{
    BL_PROFILE("incFSI::RemakeInterface()");
    // amrex::PrintToFile("log") << "Remake interface: lev = " << lev << '\n';
    if (lev > 0)
    {
        std::vector<std::unique_ptr<mycode::Interface>> tmp_IF;
        tmp_IF.resize(N_IF);

        mycode::amrexMesh mesh(geom[lev], ba, dm);
        createInterface(tmp_IF, mesh);

        for (int i = 0; i < N_IF; i++)
        {
            auto &solid_f = interfaces[lev][i];
            auto &solid_c = interfaces[lev - 1][i];

            auto &tmp_Psi = tmp_IF[i]->Psi();
            tmp_Psi.setVal(0.0);
            {
                //TODO need modification for 3D.. for multiphase code not used
                if (!tmp_IF[i]->isAdvectLS())
                {
                    tmp_IF[i]->SetXcp(solid_f->Xcp());
                    tmp_IF[i]->SetYcp(solid_f->Ycp());
                    tmp_IF[i]->SetZcp(solid_f->Zcp());
                    tmp_IF[i]->SetThetacp(solid_f->Thetacp());
                    tmp_IF[i]->SetDdt_xcp(solid_f->ddt_xcp());
                    tmp_IF[i]->SetDdt_ycp(solid_f->ddt_ycp());
                    tmp_IF[i]->SetDdt_zcp(solid_f->ddt_zcp());
                    tmp_IF[i]->SetDdt_thetacp(solid_f->ddt_thetacp());
                    tmp_IF[i]->SetD2dt2_thetacp(solid_f->d2dt2_thetacp());
                    
                    //TODO forces are also needed (Add when solid-fluid code will be ready)

                    tmp_IF[i]->ComputePsi();
                }
                else
                {
                    amrex::MultiFab &psi_f_old = solid_f->Psi();
                    amrex::MultiFab &psi_c_old = solid_c->Psi();

                    FillPatch(lev, time, tmp_Psi, {&psi_c_old}, {t_old}, {&psi_f_old}, {t_old}, 0, 1, geom, ref_ratio);

                    //! set the volume0 and volume
                    tmp_IF[i]->setVolume0(solid_f->Volume_0());
                    tmp_IF[i]->setVolume(solid_f->Volume());
                }
            }
        }

        std::swap(tmp_IF, interfaces[lev]);
    }

    //! create temp Masks data
    amrex::BoxArray xba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(0));
    amrex::BoxArray yba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(1));
    amrex::BoxArray zba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(2));

    amrex::iMultiFab tmp_PMask(ba, dm, 1, Nghost);
    amrex::iMultiFab tmp_UMask(xba, dm, 1, Nghost);
    amrex::iMultiFab tmp_VMask(yba, dm, 1, Nghost);
    amrex::iMultiFab tmp_WMask(zba, dm, 1, Nghost);
    amrex::iMultiFab tmp_PMaskTemp(ba, dm, 1, Nghost);
    amrex::LayoutData<std::vector<std::vector<amrex::IntVect>>> tmp_Index_Additional_Layers_LD(ba, dm);
    for (amrex::MFIter mfi(tmp_Index_Additional_Layers_LD); mfi.isValid(); ++mfi)
    {
        tmp_Index_Additional_Layers_LD[mfi].resize(LAYERS);
    }

    std::swap(tmp_PMask, PMask[lev]);
    std::swap(tmp_UMask, UMask[lev]);
    std::swap(tmp_VMask, VMask[lev]);
    std::swap(tmp_WMask, WMask[lev]);
    std::swap(tmp_PMaskTemp, PMaskTemp[lev]);
    std::swap(tmp_Index_Additional_Layers_LD, Index_Additional_Layers_LD[lev]);

    if (lev > 0)
    {
        for (int i = 0; i < N_IF; i++)
        {
            for(int ilev = lev ; ilev > 0;ilev--)
            {
                auto &&solid_f = interfaces[ilev][i];
                amrex::MultiFab &psi_f = solid_f->Psi();

                auto &&solid_c = interfaces[ilev - 1][i];
                amrex::MultiFab &psi_c = solid_c->Psi();

                amrex::average_down(psi_f, psi_c, 0 , 1, ref_ratio[ilev - 1][0]);
                psi_c.FillBoundary();
            }
        }
    }

    //! compute mask and interface related qty
    // GhostCellIdentification(lev);
    if(lev == finest_level)
        GhostCellIdentification(lev);
    else
        ComputeMasks(lev);

    //! Tube is required for Marking cells
    // if (tag_tube && (lev == finest_level -1))
    // {
    //     for (auto &&solid : interfaces[lev])
    //     {
    //         if (solid->isAdvectLS())
    //             solid->TubeIdentification();
    //     }
    // }

    if (RKOrder == 2)
    {
        int p = 0;
        for (auto &&solid : interfaces[lev])
        {
            if (solid->isAdvectLS())
            {
                FRK_Psi[lev][p] = amrex::MultiFab(ba, dm, 1, Nghost);
                p++;
            }
        }
    }
}

} // namespace mycode
