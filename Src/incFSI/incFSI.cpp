#include "incFSI.H"
#include <AMReX_ParmParse.H>
#include <AMReX_MultiFabUtil.H>
#ifdef AMREX_MEM_PROFILING
#include <AMReX_MemProfiler.H>
#endif

#include <iomanip>
#include <sstream>
#include <string>

namespace
{
//! Memory report (profiling aid, no effect on results). Active only when AMReX was built with
//! MEM_PROFILE = TRUE, which defines AMREX_MEM_PROFILING in AMReX_Config.H. Then, after the
//! initialisation and every prof.mem_report_int steps (default 1; 0 switches it off), AMReX's
//! MemProfiler appends one table to the file "memlog" in the run directory (the input
//! amrex.memory_log changes the name): the memory AMReX tracks, by category, and the process
//! memory from /proc (VmPeak, VmSize, VmHWM, VmRSS), each as [min ... max] over the ranks.
//! The report is a collective call: every rank reaches it at the same step.
int memReportInterval()
{
    static bool read = false;
    static int interval = 1;
    if (!read) {
        read = true;
        amrex::ParmParse pp("prof");
        const bool given = pp.query("mem_report_int", interval);
#ifndef AMREX_MEM_PROFILING
        if (given && interval > 0) {
            amrex::Print() << "prof.mem_report_int ignored: AMReX was built without MEM_PROFILE = TRUE\n";
        }
        interval = 0;
#else
        amrex::ignore_unused(given);
#endif
    }
    return interval;
}

void memReport(const char* what, int iter, amrex::Real time)
{
#ifdef AMREX_MEM_PROFILING
    BL_PROFILE("incFSI::memReport()");
    std::ostringstream label;
    label << "[" << what << " Iter = " << iter << ", Time = " << std::setprecision(10) << time << "]";
    amrex::MemProfiler::report(label.str());
#else
    amrex::ignore_unused(what, iter, time);
#endif
}
}

namespace mycode
{

incFSI::incFSI()
{
    Nghost = 1;
    dt = 1e-5;
    dt_adv = 0.0;
    dt_diff = 0.0;
    Time = 0.0;
    Iter = 0;
    Projection = true;
    int nlevels = max_level + 1;

    amrex::ParmParse pp;
    pp.get("FinalTime", FinalTime);
    pp.get("PlotInt", PlotInt);
    pp.get("PlotInt_I", PlotInt_I);
    pp.get("ChkInt", chk_int);
    pp.get("Mu", Mu);
    pp.get("MaxIter", MaxIter);
    pp.get("Nghost", Nghost);
    pp.query("dt", dt);
    pp.query("StopAtSteady", StopAtSteady);
    pp.query("Restart", Restart);
    pp.query("Restart_file", chk_file);
    pp.query("N_out_files", N_out_files);
    pp.query("movingInterface", movingInterface);
    pp.query("PInt_LS", PInt_LS);
    pp.query("cycle_avg", do_cycle_avg);
    pp.query("computeFourier", computeFourier);
    pp.query("M", M);
    pp.query("Projection", Projection);
    pp.query("SIGMA", SIGMA);
    pp.query("LAYERS", LAYERS);
    pp.query("RKOrder", RKOrder);
    pp.query("stencil", stencil_);
    pp.query("PORDER", PORDER);
    pp.query("ErrorCheck", ErrorCheck);
    pp.query("write_cc", write_cc);

    pp.query("tag_vort", tag_vort);
    pp.query("tag_region", tag_region);
    pp.query("regrid_int", regrid_int);
    pp.query("tag_region_init", tag_region_init);
    pp.query("cfl_adv", cfl_adv);
    pp.query("cfl_diff", cfl_diff);

    pp.query("N_TAG_LAYERS", N_TAG_LAYERS);

    pp.query("use_linear_mapper", use_linear_mapper);

    pp.query("do_curvature_regularization", do_curvature_regularization);

    // 10/04/2023
    // Flags to write Data.dat and log file
    pp.get("WriteDataInt", WriteDataInt);
    pp.get("WriteLogInt", WriteLogInt);
    pp.get("WriteLog", WriteLog);

    // Nghost = stencil_ + 1;

    setBCs(lobc_u, "lobc_u");
    setBCs(hibc_u, "hibc_u");
    setBCs(lobc_v, "lobc_v");
    setBCs(hibc_v, "hibc_v");
    setBCs(lobc_w, "lobc_w");
    setBCs(hibc_w, "hibc_w");
    setBCs(lobc_p, "lobc_p");
    setBCs(hibc_p, "hibc_p");

    physbc_fill_u.setNodality(amrex::IntVect(AMREX_D_DECL(1, 0, 0)));
    physbc_fill_v.setNodality(amrex::IntVect(AMREX_D_DECL(0, 1, 0)));
    physbc_fill_w.setNodality(amrex::IntVect(AMREX_D_DECL(0, 0, 1)));

    physbc_fill_u.setBCArrays(lobc_u, hibc_u);
    physbc_fill_v.setBCArrays(lobc_v, hibc_v);
    physbc_fill_w.setBCArrays(lobc_w, hibc_w);

    u.resize(nlevels);
    v.resize(nlevels);
    w.resize(nlevels);
    U.resize(nlevels);
    Pressure.resize(nlevels);
    RHS.resize(nlevels);
    uold.resize(nlevels);
    vold.resize(nlevels);
    wold.resize(nlevels);
    Pstar.resize(nlevels);
    Vorticity.resize(nlevels);
    MagVort.resize(nlevels);
    Umag.resize(nlevels);
    if (StopAtSteady)
        UmagOld.resize(nlevels);

    if (RKOrder == 2)
    {
        FRK_u.resize(nlevels);
        FRK_v.resize(nlevels);
        FRK_w.resize(nlevels);
        FRK_P.resize(nlevels);
        FRK_Psi.resize(nlevels);
    }

    PMask.resize(nlevels);
    UMask.resize(nlevels);
    VMask.resize(nlevels);
    WMask.resize(nlevels);
    PMaskTemp.resize(nlevels);
    Index_Additional_Layers_LD.resize(nlevels);

    if (tag_region)
    {
        N_tag_regions = pp.countval("tag_region_name");
        tag_region_name.resize(N_tag_regions);
        pp.getarr("tag_region_name", tag_region_name);
        tag_region_lo.resize(AMREX_SPACEDIM);
        tag_region_hi.resize(AMREX_SPACEDIM);

        //! find the boxes corresponding to tag region on each level
        boxlist.resize(nlevels);
        for (int i = 0; i < N_tag_regions; i++)
        {
            amrex::ParmParse pp(tag_region_name[i]);
            pp.getarr("lo", tag_region_lo);
            pp.getarr("hi", tag_region_hi);

            amrex::RealBox rb(tag_region_lo.data(), tag_region_hi.data());

            for (int lev = 0; lev <= max_level; lev++)
            {
                BL_ASSERT(geom[lev].ProbDomain().contains(rb));
                const amrex::Real *dx = geom[lev].CellSize();
                const amrex::Real *prob_lo = geom[lev].ProbLo();
                int xlo = static_cast<int>((tag_region_lo[0] - prob_lo[0])/dx[0]);
                int ylo = static_cast<int>((tag_region_lo[1] - prob_lo[1])/dx[1]);
                int zlo = static_cast<int>((tag_region_lo[2] - prob_lo[2])/dx[2]);
                int xhi = static_cast<int>((tag_region_hi[0] - prob_lo[0])/dx[0]);
                int yhi = static_cast<int>((tag_region_hi[1] - prob_lo[1])/dx[1]);
                int zhi = static_cast<int>((tag_region_hi[2] - prob_lo[2])/dx[2]);
                amrex::IntVect lo(xlo, ylo, zlo);
                amrex::IntVect hi(xhi, yhi, zhi);
                amrex::Box bx_mark(lo, hi);

                boxlist[lev].push_back(bx_mark);
            }            
        }
    }

    //Read info for creating interface
    pp.get("N_interfaces", N_IF);
    IF_names.resize(N_IF);
    IF_types.resize(N_IF);
    interfaces.resize(nlevels);

    if (N_IF > 0)
    {
        pp.getarr("IF_names", IF_names);
        pp.getarr("IF_types", IF_types);
        tag_interface = true;
        p_int_bc.resize(N_IF);
        u_int_bc.resize(N_IF);
        v_int_bc.resize(N_IF);
        w_int_bc.resize(N_IF);

        P_interface0.resize(N_IF);
        P_interface.resize(N_IF);

        for (int i = 0; i < N_IF; i++)
        {
            amrex::ParmParse pp1(IF_names[i]);
            pp1.get("P_interface0", P_interface0[i]);
            P_interface[i] = P_interface0[i];
        }

        setIntBCs(p_int_bc, "p_bc");
        setIntBCs(u_int_bc, "u_bc");
        setIntBCs(v_int_bc, "v_bc");
        setIntBCs(w_int_bc, "w_bc");

        pp.get("do_sph_modal_analysis", do_sph_modal_analysis);
        pp.get("N_modes", sph_l);
        pp.get("write_modes_i", write_modes_i);

        //! R1-10: how the modal analysis fits the coefficients (docs/r1-10-modal-analysis.md)
        {
            std::string sph_method = "distributed";
            pp.query("sph_method", sph_method);
            if (sph_method == "serial")
                sph_serial = true;
            else if (sph_method != "distributed")
                amrex::Abort("sph_method must be distributed or serial, not " + sph_method);
            int dump = 0;
            pp.query("sph_dump_points", dump);
            sph_dump_points = (dump != 0);
            if (do_sph_modal_analysis)
                amrex::Print() << "SpH modal analysis: " << sph_method << " least squares"
                               << (sph_dump_points ? "; points written to Output/modes for tests/sph_check" : "") << "\n";
        }
    }

    //! for now assuming only one interface
    // Time_init = 0.0;
    // Time_final = 0.0;
    // Time_period = 1.0 / interfaces[0]->frequency();

    s = new char[50];
    s1 = new char[50];

    //! Error check variables
    if(ErrorCheck)
    {
        amrex::ParmParse pp1("bubble");
        pp1.get("radius", R_i0);
        pp1.get("P_interface0", PB_0);

        amrex::ParmParse pp2("drop");
        pp2.get("radius", R_o0);
        pp2.get("P_interface0", p_inf);

        //! p_inf or Pinterface = Pinterface0 * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * Time))
        pp2.query("P0_dp", drop_P0_dp);
        pp2.query("P0_freq", drop_P0_freq);
    }

    if(N_IF > 0)
        BubbleDetails_.resize(N_IF);        
}

incFSI::~incFSI() 
{
    delete[] s;
    delete[] s1;

    if (computeFourier)
    {
        // delete[] XSol;
        // delete[] YSol;
        // delete[] PSol;
        // delete[] FxpSol;
        // delete[] FxvSol;
        // delete[] FypSol;
        // delete[] FyvSol;
        // delete[] MzpSol;
        // delete[] MzvSol;

        // delete[] X_Av;
        // delete[] Y_Av;
        // delete[] P_Av;
        // delete[] Fxp_Av;
        // delete[] Fxv_Av;
        // delete[] Fyp_Av;
        // delete[] Fyv_Av;
        // delete[] Mzp_Av;
        // delete[] Mzv_Av;
    }
}

void incFSI::Program()
{
    BL_PROFILE("incFSI::Program()");
    const int mem_report_int = memReportInterval();
    if (mem_report_int > 0)
    {
        memReport("INIT", Iter, Time);
    }
    do
    {
        amrex::Real start_time = amrex::second();
        if (Time + dt > FinalTime)
        {
            dt = FinalTime - Time;
        }

        t_old = Time;
        Time += dt;
        t_new = Time;
        Iter++;

        checkWriteLog();

        if(WriteLogNow)
        {
            amrex::PrintToFile("log") << "\n\nadvance time = " << Time << "\tIter = " << Iter
                                    << "\tdt = " << dt << "\tdt_adv = " << dt_adv
                                    << "\tdt_diff = " << dt_diff << "\n";
        }

                                  
        Scheme();

        /// compute dt for next step
        {
            BL_PROFILE_REGION("R_ComputeDt_IO");
            ComputeDt();

            ErrorInterface();
        }

        //! write Data.dat
        if (Iter % WriteDataInt == 0)
	        WriteDataFile();

        if (ErrorCheck)
        {
            ErrorFile();
        }

        if(do_sph_modal_analysis && (Iter%write_modes_i == 0))
        {
            SpHModalAnalysis();
        }
        

        // if (do_cycle_avg)
        // {
        //     CycleAverage();
        // }

        // if (Iter % 10 == 0)
        // {
        //     SortInterface();
        // }

        if (Iter % PlotInt == 0)
        {
            WriteFile();
            last_plt = Iter;
            //! NOTE : WriteInterface & WriteWallAxis are called from WriteFile
        }

        if (Iter % PlotInt_I == 0)
        {
            WriteInterface();
        }

        if (StopAtSteady)
        {
            if (IsSteady())
            {
                amrex::PrintToFile("log") << "steady state reached..\n";
                WriteFile();
                break;
            }
        }

        if (Iter % chk_int == 0)
        {
            ChkFile("Input");
            last_chk = Iter;
        }

        //! write chkR
        if ((Iter - 5) % chk_int == 0)
        {
            ChkFile("InputR");
        }

        amrex::Real stop_time = amrex::second() - start_time;
        const int IOProc = amrex::ParallelDescriptor::IOProcessorNumber();
        {
            //! rank 0 waits here for the slowest rank of the step (profiler region only)
            BL_PROFILE("incFSI::Program()_step_time_reduce");
            amrex::ParallelDescriptor::ReduceRealMax(stop_time, IOProc);
        }

        //! after the step timer, so the report does not count in the step time
        if (mem_report_int > 0 && Iter % mem_report_int == 0)
        {
            memReport("STEP", Iter, Time);
        }

        if (WriteLogNow)
            amrex::PrintToFile("log") << "Iteration Run time = " << stop_time << '\n';

    } while (Ok());

    //! write checkpoint and plot file at last iteration
    if (PlotInt > 0 && last_plt != Iter)
    {
        WriteFile();
    }
    if (chk_int > 0 && last_chk != Iter)
    {
        ChkFile("Input");
    }
}

void incFSI::AllocateMemory(int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm)
{
    amrex::BoxArray xba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(0));
    amrex::BoxArray yba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(1));
    amrex::BoxArray zba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(2));

    /// face centered data
    u[lev].define(xba, dm, 1, Nghost);
    v[lev].define(yba, dm, 1, Nghost);
    w[lev].define(zba, dm, 1, Nghost);

    uold[lev].define(xba, dm, 1, Nghost);
    vold[lev].define(yba, dm, 1, Nghost);
    wold[lev].define(zba, dm, 1, Nghost);

    /// cell centered data
    U[lev].define(ba, dm, AMREX_SPACEDIM, Nghost);
    Pressure[lev].define(ba, dm, 1, Nghost);
    Pstar[lev].define(ba, dm, 1, Nghost);
    RHS[lev].define(ba, dm, 1, 0);

    /// derived fields
    Umag[lev].define(ba, dm, 1, 0);
    if (StopAtSteady)
    {
        UmagOld[lev].define(ba, dm, 1, 0);
    }
    Vorticity[lev].define(ba, dm, AMREX_SPACEDIM, 0);
    MagVort[lev].define(ba, dm, 1, 0);
    //! ComputeVorticity writes fluid cells only and ErrorEst tags on MagVort: start from zero, as the
    //! remake paths do (uninitialised memory found with fab.init_snan + amrex.fpe_trap_invalid)
    Vorticity[lev].setVal(0.0);
    MagVort[lev].setVal(0.0);

    /// masks
    PMask[lev].define(ba, dm, 1, Nghost);
    UMask[lev].define(xba, dm, 1, Nghost);
    VMask[lev].define(yba, dm, 1, Nghost);
    WMask[lev].define(zba, dm, 1, Nghost);
    PMaskTemp[lev].define(ba, dm, 1, Nghost);
    Index_Additional_Layers_LD[lev].define(ba, dm);
    for (amrex::MFIter mfi(Index_Additional_Layers_LD[lev]); mfi.isValid(); ++mfi)
    {
        Index_Additional_Layers_LD[lev][mfi].resize(LAYERS);
    }
    //Indicator.define(grid_, dmap_, 1, Nghost);
    
    if (RKOrder == 2)
    {
		FRK_u[lev].define(xba, dm, 1, Nghost);
		FRK_v[lev].define(yba, dm, 1, Nghost);
		FRK_w[lev].define(zba, dm, 1, Nghost);
		FRK_P[lev].define(ba, dm, 1, Nghost);
    }

    //! For Fourier analysis
    // if (amrex::ParallelDescriptor::IOProcessor())
    // {
    //     XSol.resize(interfaces.size());
    //     YSol.resize(interfaces.size());
    //     PSol.resize(interfaces.size());
    //     RSol.resize(interfaces.size());

    //     for (size_t i = 0; i < XSol.size(); i++)
    //     {
    //         XSol[i].resize(2 * M + 1);
    //         YSol[i].resize(2 * M + 1);
    //         PSol[i].resize(2 * M + 1);
    //         RSol[i].resize(2 * M + 1);
    //     }
    // }

    // cfdata_global_perInt.resize(interfaces.size());

    // if (computeFourier)
    // {
    //     XSol = new double[2 * M + 1];
    //     YSol = new double[2 * M + 1];
    //     PSol = new double[2 * M + 1];
    //     FxpSol = new double[2 * M + 1];
    //     FxvSol = new double[2 * M + 1];
    //     FypSol = new double[2 * M + 1];
    //     FyvSol = new double[2 * M + 1];
    //     MzpSol = new double[2 * M + 1];
    //     MzvSol = new double[2 * M + 1];

    //     X_Av = new double[2 * M + 1];
    //     Y_Av = new double[2 * M + 1];
    //     P_Av = new double[2 * M + 1];
    //     Fxp_Av = new double[2 * M + 1];
    //     Fxv_Av = new double[2 * M + 1];
    //     Fyp_Av = new double[2 * M + 1];
    //     Fyv_Av = new double[2 * M + 1];
    //     Mzp_Av = new double[2 * M + 1];
    //     Mzv_Av = new double[2 * M + 1];
    // }

    // //! wall qty at left wall only
    // WallQty_.define(grid_, dmap_);
    // for (amrex::MFIter mfi(WallQty_); mfi.isValid(); ++mfi)
    // {
    //     const amrex::Box &bx = mfi.validbox();
    //     auto &wall_qty_ = WallQty_[mfi];

    //     if (bx.smallEnd(0) == geom_.Domain().smallEnd(0))
    //     {
    //         wall_qty_.resize(bx.length(1));
    //     }
    // }

    // BubbleDetails_.resize(interfaces.size());
}

void incFSI::Initialize()
{
    if (!Restart)
    {
        const amrex::Real time = 0.0;
        //! this will call MakeNewLevelFromScratch
        //! which does initialisation of data on each level
        InitFromScratch(time);

        if (N_IF > 0)
        {
	        GhostCellIdentification(finest_level);
            ComputeCutFaceVel(finest_level);  // to have non nan in Pinterface
            ComputeVolume(true);
            SetInterfacePressureVel(finest_level);
            FillInGhost(finest_level);
        }

        //! Multi-level Poisson solve
        AMGPressurePoisson();
        WriteFile();

        if(do_sph_modal_analysis)
        {
            SpHModalAnalysis();
        }
    }
    else
    {
        ReadCheckpointFile();
    }

    //! tag region only in initialisation
    if (tag_region_init)
    {
        tag_region = false;
    }
}

void incFSI::Scheme()
{
    BL_PROFILE("Scheme()");

    //! Regrid
    //! TinyProfiler regions (R_*): a separate table per phase of the step, so that e.g. the
    //! halo-exchange waiting (FillBoundary_finish) can be attributed to a phase. No-ops otherwise.
    {
        BL_PROFILE_REGION("R_regrid");
        BL_PROFILE_VAR("Scheme()_regrid", bl_regrid);
        if (max_level > 0 && regrid_int > 0)  // We may need to regrid
        {
            if (Iter % regrid_int == 0)
            {
                regrid(0, Time);
            }
        }
        BL_PROFILE_VAR_STOP(bl_regrid);
    }

    for (int RKStage = 1; RKStage <= RKOrder; RKStage++)
    {
        //! move interface if any 
        //! only moved the block in previous version to incFSI_interface.cpp
        {
            BL_PROFILE_REGION("R_MoveInterface");
            MoveInterface(RKStage);
        }

        //! copy new fields into old
        CopyNewToOld();

        //! copy new fields in FRK_u, FRK_v, FRK_p
        if (RKOrder == 2 && RKStage == 1)
        {
            CopyFRKVariables();
        }

        /// Prediction
        {
            BL_PROFILE_REGION("R_prediction");
            BL_PROFILE("Scheme()_prediction");
            for (int lev = 0; lev <= finest_level; lev++)
                ComputeIntermediateVelocity(lev);

            FillPatchAroundBox_vel();

            //! find cut face vel only on finest level
            if(N_IF > 0)
                ComputeCutFaceVel(finest_level);

            //! do one avg down step for u*, v*
            //! so that the RHS computation will be correct for poisson
            AvgDownVelocity();
        }

        /// Correction
        {
            BL_PROFILE_REGION("R_correction");
            BL_PROFILE("Scheme()_correction");
            AMGPressurePoisson();
            for (int lev = 0; lev <= finest_level; lev++)
            {
                ComputeFinalVelocityField(lev);
            }
            FillPatchAroundBox();
        }

        {
            BL_PROFILE_REGION("R_postcorrection");
            //! find cut face vel only on finest level
            if(N_IF > 0)
                ComputeCutFaceVel(finest_level);

            //! compute cut cell values of updated P only on finest level
            if(N_IF > 0)
                FillInGhost(finest_level);
        }

        if (RKStage == 2)
        {
            BL_PROFILE_REGION("R_RK2stage2");
            BL_PROFILE("Scheme()_RK2stage2");
            RK2Avg();

            for (int lev = 0; lev <= finest_level; lev++)
            {
                XVelBoundaryConditions(lev, Time, u[lev]);
                YVelBoundaryConditions(lev, Time, v[lev]);
                ZVelBoundaryConditions(lev, Time, w[lev]);
            }

            if(N_IF > 0)
                ComputeCutFaceVel(finest_level);

            //! compute cut cell values of avg P only on finest level
            if(N_IF > 0)
                FillInGhost(finest_level);

            //! for next step
            for (int lev = 0; lev <= finest_level; lev++)
                PressureBoundaryConditions(lev, Time, Pressure[lev]);
        }

        //! Average down block moved after RKAvg
        {
            BL_PROFILE_REGION("R_stageend");
            AvgDownVelocity();
        }
    }

    {
        BL_PROFILE_REGION("R_stepend");
        FillPatchAroundBox();
    }

    if (N_IF == 0)
    {
        for (int lev = 0; lev <= finest_level; lev++)
            ComputeCollocatedVelocityField(lev);
    }
}

void incFSI::SetInitialFlowField(int lev)
{
    BL_PROFILE("SetInitialFlowField()");

    u[lev].setVal(0.0);
    v[lev].setVal(0.0);
    w[lev].setVal(0.0);
    uold[lev].setVal(0.0);
    vold[lev].setVal(0.0);
    wold[lev].setVal(0.0);
    U[lev].setVal(0.0);
    Pressure[lev].setVal(0.0);
    Pstar[lev].setVal(0.0);

    const amrex::Real *dx = geom[lev].CellSize();
    const amrex::Real *prob_lo = geom[lev].ProbLo();

    //! initialise fields with given function
    if (u_init)
    {
        for (amrex::MFIter mfi(u[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &xvel = u[lev].array(mfi);
            amrex::Array4<amrex::Real> const &xvel_old = uold[lev].array(mfi);

            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);

            for (int k = lo.z; k <= hi.z; k++)
            {
                amrex::Real z = prob_lo[2] + (k + 0.5) * dx[2];
                for (int j = lo.y; j <= hi.y; j++)
                {
                    amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::Real x = prob_lo[0] + i * dx[0];
                        xvel(i, j, k) = u_init(x, y, z, Time);
                        xvel_old(i, j, k) = u_init(x, y, z, Time);
                    }
                }
            }
        }
    }

    if (v_init)
    {
        for (amrex::MFIter mfi(v[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &yvel = v[lev].array(mfi);
            amrex::Array4<amrex::Real> const &yvel_old = vold[lev].array(mfi);

            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);

            for (int k = lo.z; k <= hi.z; k++)
            {
                amrex::Real z = prob_lo[2] + (k + 0.5) * dx[2];
                for (int j = lo.y; j <= hi.y; j++)
                {
                    amrex::Real y = prob_lo[1] + j * dx[1];
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
                        yvel(i, j, k) = v_init(x, y, z, Time);
                        yvel_old(i, j, k) = v_init(x, y, z, Time);
                    }
                }
            }
        }
    }

    if (w_init)
    {
        for (amrex::MFIter mfi(w[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &zvel = w[lev].array(mfi);
            amrex::Array4<amrex::Real> const &zvel_old = wold[lev].array(mfi);

            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);

            for (int k = lo.z; k <= hi.z; k++)
            {
                amrex::Real z = prob_lo[2] + k * dx[2];
                for (int j = lo.y; j <= hi.y; j++)
                {
                    amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
                        zvel(i, j, k) = w_init(x, y, z, Time);
                        zvel_old(i, j, k) = w_init(x, y, z, Time);
                    }
                }
            }
        }
    }

    if (P_init)
    {
        for (amrex::MFIter mfi(Pressure[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &P = Pressure[lev].array(mfi);
            amrex::Array4<amrex::Real> const &Pold = Pstar[lev].array(mfi);

            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);

            for (int k = lo.z; k <= hi.z; k++)
            {
                amrex::Real z = prob_lo[2] + (k + 0.5) * dx[2];
                for (int j = lo.y; j <= hi.y; j++)
                {
                    amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
                        P(i, j, k) = P_init(x, y, z, Time);
                        Pold(i, j, k) = P_init(x, y, z, Time);
                    }
                }
            }
        }
    }
}

void incFSI::ComputeDt()
{
    BL_PROFILE("incFSI::ComputeDt()");
    // dt_curr = dt;
    amrex::Real dt_min = 1e100;
    amrex::Real umax = 0.0, vmax = 0.0, wmax = 0.0;
    for (int lev = 0; lev <= finest_level; lev++)
    {
        CFMask cfmask_(lev, geom, grids, dmap);
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto const &xvel = u[lev].array(mfi);
            auto const &yvel = v[lev].array(mfi);
            auto const &zvel = w[lev].array(mfi);

            auto const &mask = PMask[lev].const_array(mfi);
            auto const &cfmask = cfmask_.Mask().const_array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                if (mask(i, j, k) == 1 && cfmask(i,j,k) != CFMask::covered)
                {
                    amrex::Real vel_x = 0.5 * (xvel(i + 1, j, k) + xvel(i, j, k));
                    amrex::Real vel_y = 0.5 * (yvel(i, j + 1, k) + yvel(i, j, k));
                    amrex::Real vel_z = 0.5 * (zvel(i, j, k + 1) + zvel(i, j, k));

                    umax = std::max(fabs(vel_x), umax);
                    vmax = std::max(fabs(vel_y), vmax);
                    wmax = std::max(fabs(vel_z), wmax);
                }
            });
        }

        /// get max over all processes
        amrex::ParallelDescriptor::ReduceRealMax(umax);
        amrex::ParallelDescriptor::ReduceRealMax(vmax);
        amrex::ParallelDescriptor::ReduceRealMax(wmax);

        const amrex::Real *dx = geom[lev].CellSize();

        dt_diff = cfl_diff * (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]) / (3.0 * Mu);
        dt_adv = cfl_adv / (umax / dx[0] + vmax / dx[1] + wmax / dx[2] + 1e-15);

        amrex::Real dt_lev = std::min(dt_adv, dt_diff);
        dt_min = std::min(dt_min, dt_lev);
    }
    dt = dt_min;
    // dt_next = dt;
}

/*
void incFSI::ComputeDt()
{
    dt_curr = dt;
    amrex::Real umax = 0.0, vmax = 0.0, wmax = 0.0;
    for (amrex::MFIter mfi(U); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int const> const &mask = PMask.const_array(mfi);
        amrex::Array4<amrex::Real const> const &vel = U.const_array(mfi);
        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (mask(i, j, k) == 1)
            {
                umax = std::max(fabs(vel(i, j, k, 0)), umax);
                vmax = std::max(fabs(vel(i, j, k, 1)), vmax);
                wmax = std::max(fabs(vel(i, j, k, 2)), wmax);
            }
        });
    }

    /// get max over all processes
    amrex::ParallelDescriptor::ReduceRealMax(umax);
    amrex::ParallelDescriptor::ReduceRealMax(vmax);
    amrex::ParallelDescriptor::ReduceRealMax(wmax);

    const amrex::Real *dx = geom_.CellSize();

    dt_diff = 0.1 * (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]) / (3.0 * Mu);
    dt_adv = 0.2 / (umax / dx[0] + vmax / dx[1] + wmax / dx[2] + 1e-15);

    dt = std::min(dt_adv, dt_diff);
    dt_next = dt;
}
*/

void incFSI::ComputeCutFaceVel(int lev)
{
    BL_PROFILE("incFSI::ComputeCutFaceVel()");
    ComputeCollocatedVelocityField(lev);
    FillInVelocityComponents(lev);
    ComputeStaggeredVelocityField(lev);
    //? is this required as only change is @ cut and covered in above step?
    XVelBoundaryConditions(lev, Time, u[lev]);
    YVelBoundaryConditions(lev, Time, v[lev]);
    ZVelBoundaryConditions(lev, Time, w[lev]);

}

void incFSI::RK2Avg()
{
    BL_PROFILE("incFSI::RK2Avg()");
    for (int lev = 0; lev <= finest_level; lev++)
    {
        for (amrex::MFIter mfi(Pressure[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            amrex::Array4<amrex::Real> const &p = Pressure[lev].array(mfi);
            amrex::Array4<amrex::Real> const &rk_p = FRK_P[lev].array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                p(i, j, k) = 0.5 * (rk_p(i, j, k) + p(i, j, k));
            });
        }

        for (amrex::MFIter mfi(u[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            amrex::Array4<amrex::Real> const &xvel = u[lev].array(mfi);
            amrex::Array4<amrex::Real> const &rk_u = FRK_u[lev].array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                xvel(i, j, k) = 0.5 * (rk_u(i, j, k) + xvel(i, j, k));
            });
        }

        for (amrex::MFIter mfi(v[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            amrex::Array4<amrex::Real> const &yvel = v[lev].array(mfi);
            amrex::Array4<amrex::Real> const &rk_v = FRK_v[lev].array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                yvel(i, j, k) = 0.5 * (rk_v(i, j, k) + yvel(i, j, k));
            });
        }

        for (amrex::MFIter mfi(w[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            amrex::Array4<amrex::Real> const &zvel = w[lev].array(mfi);
            amrex::Array4<amrex::Real> const &rk_w = FRK_w[lev].array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                zvel(i, j, k) = 0.5 * (rk_w(i, j, k) + zvel(i, j, k));
            });
        }      
    }
}

void incFSI::RK2Avg_Psi(amrex::MultiFab& dst, const amrex::MultiFab& src)
{
    for (amrex::MFIter mfi(dst); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();

        amrex::Array4<amrex::Real> const &psi = dst.array(mfi);
        amrex::Array4<amrex::Real const> const &rk_psi = src.const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            psi(i, j, k) = 0.5 * (rk_psi(i, j, k) + psi(i, j, k));
        });
    }
    dst.FillBoundary();
}

void incFSI::CopyFRKVariables()
{
    BL_PROFILE("incFSI::CopyFRKVariables()");
    for (int lev = 0; lev <= finest_level; lev++)
    {
        amrex::MultiFab::Copy(FRK_u[lev], u[lev], 0, 0, 1, Nghost);
        amrex::MultiFab::Copy(FRK_v[lev], v[lev], 0, 0, 1, Nghost);
        amrex::MultiFab::Copy(FRK_w[lev], w[lev], 0, 0, 1, Nghost);
        amrex::MultiFab::Copy(FRK_P[lev], Pressure[lev], 0, 0, 1, Nghost);
    }
}

void incFSI::CopyFRKPsi(amrex::MultiFab &dst, const amrex::MultiFab &src)
{
    amrex::MultiFab::Copy(dst, src, 0, 0, 1, Nghost);
}

void incFSI::CopyNewToOld()
{
    BL_PROFILE("incFSI::CopyNewToOld()");
    for (int lev = 0; lev <= finest_level; lev++)
    {
        amrex::MultiFab::Copy(uold[lev], u[lev], 0, 0, 1, Nghost);
        amrex::MultiFab::Copy(vold[lev], v[lev], 0, 0, 1, Nghost);
        amrex::MultiFab::Copy(wold[lev], w[lev], 0, 0, 1, Nghost);
        amrex::MultiFab::Copy(Pstar[lev], Pressure[lev], 0, 0, 1, Nghost);

        if (StopAtSteady)
        {
            amrex::MultiFab::Copy(UmagOld[lev], Umag[lev], 0, 0, 1, 0);
        }
    }
}

void incFSI::AvgDownVelocity()
{
    BL_PROFILE("incFSI::AvgDownVelocity()");
    FillPatchAroundBox_vel();
        
    for (int lev = finest_level; lev > 0; lev--)
    {
        amrex::Array<const amrex::MultiFab *, AMREX_SPACEDIM> vel = {&u[lev], &v[lev], &w[lev]};
        amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> velc = {&u[lev - 1], &v[lev - 1], &w[lev - 1]};
        amrex::average_down_faces(vel, velc, ref_ratio[lev - 1], geom[lev - 1]);
    }

    for (int lev = 0; lev <= finest_level; lev++)
    {
        XVelBoundaryConditions(lev, Time, u[lev]);
        YVelBoundaryConditions(lev, Time, v[lev]);
        ZVelBoundaryConditions(lev, Time, w[lev]);
    }    
}

bool incFSI::IsSteady()
{
    SteadyDeviation = 0.0;

    for (int lev = 0; lev <= finest_level; lev++)
    {
        for (amrex::MFIter mfi(Umag[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &vel_mag = Umag[lev].array(mfi);
            amrex::Array4<amrex::Real> const &vel_mag_old = UmagOld[lev].array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                SteadyDeviation = std::max(SteadyDeviation, std::fabs(vel_mag(i, j, k) - vel_mag_old(i, j, k)));
            });
        }
    }

    amrex::ParallelDescriptor::ReduceRealMax(SteadyDeviation);
    amrex::PrintToFile("log") << "steady deviation = " << SteadyDeviation << "\n";
    // amrex::PrintToFile("steady_dev") << Time << "\t" << SteadyDeviation << "\n";
    return SteadyDeviation <= SteadyTol;
}

/*
bool incFSI::IsSteady()
{
    SteadyDeviation = 0.0;
    MaxU = 0.0;
    for (amrex::MFIter mfi(Umag); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &vel = U.const_array(mfi);
        amrex::Array4<amrex::Real> const &vel_mag = Umag.array(mfi);
        amrex::Array4<amrex::Real> const &vel_mag_old = UmagOld.array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            vel_mag(i, j, k) = std::hypot(vel(i, j, k, 0), vel(i, j, k, 1));
            MaxU = std::max(MaxU, vel_mag(i, j, k));
            SteadyDeviation = std::max(SteadyDeviation, std::fabs(vel_mag(i, j, k) - vel_mag_old(i, j, k)));
        });
    }

    amrex::ParallelDescriptor::ReduceRealMax(SteadyDeviation);
    amrex::ParallelDescriptor::ReduceRealMax(MaxU);
    amrex::PrintToFile("log") << "max vel in domain = " << MaxU << "\n";
    amrex::PrintToFile("log") << "steady deviation = " << SteadyDeviation << "\n";
    return SteadyDeviation <= SteadyTol;
}
*/

bool incFSI::Ok()
{
    if (MaxIter < 0)
    {
        return Time < FinalTime;
    }
    else
    {
        return Time < FinalTime && Iter < MaxIter;
    }
}

void incFSI::ComputeVolume(bool init)
{
    BL_PROFILE("incFSI::ComputeVolume()");
    for (int lev = 0; lev <= finest_level; lev++)
    {
        CFMask cfmask(lev, geom, grids, dmap);
        for (auto &&solid : interfaces[lev])
        {
            if (solid->isAdvectLS())
            {
                solid->ComputeVolume(cfmask, init);
            }
        }
    }

    //! the volume is sum of volumes over all levels
    amrex::Vector<amrex::Real> vol(N_IF, 0.0);
    amrex::Vector<amrex::Real> vol0(N_IF, 0.0);
    amrex::Vector<amrex::Real> vol_diff(N_IF, 0.0);
    amrex::Vector<amrex::Real> vol_diff0(N_IF, 0.0);

    for (int i = 0; i < N_IF; i++)
    {
        for (int lev = 0; lev <= finest_level; lev++)
        {
            vol[i] += interfaces[lev][i]->Volume();
            vol0[i] += interfaces[lev][i]->Volume_0();
            vol_diff[i] += interfaces[lev][i]->Vol_Diff();
            vol_diff0[i] += interfaces[lev][i]->Vol_Diff_0();
        }
    }

    for (int lev = 0; lev <= finest_level; lev++)
    {
        int nsolid = 0;
        for (auto &&solid : interfaces[lev])
        {
            if (solid->isAdvectLS())
            {
                if (init)
                    solid->setVolume0(vol[nsolid]);

                solid->setVolume(vol[nsolid]);
            }
            nsolid++;
        }
    }
}

/*
void incFSI::ComputeVolume(bool init)
{
    for (auto &&solid : interfaces)
    {
        if (solid->isAdvectLS())
        {
            solid->ComputeVolume(init);
        }
    }
}
*/

/// set all sides to same function
void incFSI::SetXVelBoundaryFunction(BoundaryFunc f)
{
    for (size_t i = 0; i < 2*AMREX_SPACEDIM; i++)
    {
        u_bcf[i] = f;
    }
    physbc_fill_u.setBCFuncArray(u_bcf);
}

/// set side i to function f
void incFSI::SetXVelBoundaryFunction(int i, BoundaryFunc f)
{
    u_bcf[i] = f;
    physbc_fill_u.setBCFuncArray(u_bcf);
}

/// set all sides to same function
void incFSI::SetYVelBoundaryFunction(BoundaryFunc f)
{
    for (size_t i = 0; i < 2*AMREX_SPACEDIM; i++)
    {
        v_bcf[i] = f;
    }
    physbc_fill_v.setBCFuncArray(v_bcf);
}

/// set side i to function f
void incFSI::SetYVelBoundaryFunction(int i, BoundaryFunc f)
{
    v_bcf[i] = f;
    physbc_fill_v.setBCFuncArray(v_bcf);
}

/// set all sides to same function
void incFSI::SetZVelBoundaryFunction(BoundaryFunc f)
{
    for (size_t i = 0; i < 2*AMREX_SPACEDIM; i++)
    {
        w_bcf[i] = f;
    }
    physbc_fill_w.setBCFuncArray(w_bcf);
}

/// set side i to function f
void incFSI::SetZVelBoundaryFunction(int i, BoundaryFunc f)
{
    w_bcf[i] = f;
    physbc_fill_w.setBCFuncArray(w_bcf);
}

/// set all sides to same function
void incFSI::SetPressureBoundaryFunction(BoundaryFunc f)
{
    for (size_t i = 0; i < 2*AMREX_SPACEDIM; i++)
    {
        p_bcf[i] = f;
    }
}

/// set side i to function f
void incFSI::SetPressureBoundaryFunction(int i, BoundaryFunc f)
{
    p_bcf[i] = f;
}

/// return valid dir face box 
amrex::Box incFSI::get_valid_face_box(int lev, const amrex::Box& bx_i, int dir)
{
	amrex::Box bx_o(bx_i);
	std::array<amrex::LinOpBCType, AMREX_SPACEDIM> *lobc, *hibc;
	if(dir == 0)
	{
		lobc = &lobc_u;
		hibc = &hibc_u;
	}
	else if(dir == 1)
	{
		lobc = &lobc_v;
		hibc = &hibc_v;	
	}
    else
    {
		lobc = &lobc_w;
		hibc = &hibc_w;	
    }
	
	const amrex::Box& domain = geom[lev].Domain();
	int d_lo = domain.smallEnd(dir);
	int d_hi = domain.bigEnd(dir);

	int b_lo = bx_o.smallEnd(dir);
	int b_hi = bx_o.bigEnd(dir);
	
	if( b_lo == d_lo && (*lobc)[dir] == amrex::LinOpBCType::Dirichlet )
	{
		bx_o.setSmall(dir, d_lo+1);
	}
	if( b_hi == (d_hi + 1) && (*hibc)[dir] == amrex::LinOpBCType::Dirichlet )
	{
		bx_o.setBig(dir, d_hi);
	}
	return bx_o;
}

void incFSI::setBCs(BCArray& bcarr, const char* s)
{
    amrex::ParmParse pp;

    amrex::Vector<std::string> bc(AMREX_SPACEDIM);
    pp.getarr(s, bc);

    for (int i = 0; i < AMREX_SPACEDIM; i++)
    {
        if (bc[i] == "dirichlet" || bc[i] == "Dirichlet")
        {
            bcarr[i] = amrex::LinOpBCType::Dirichlet;
        }
        else if (bc[i] == "neumann" || bc[i] == "Neumann")
        {
            bcarr[i] = amrex::LinOpBCType::Neumann;
        }
        else
        {
            amrex::Abort("setBcs: invalid bc specified");
        }
    }
}

void incFSI::setIntBCs(std::vector<amrex::LinOpBCType> &intbc, const char *s)
{
    for (int i = 0; i < N_IF; i++)
    {
        amrex::ParmParse pp(IF_names[i]);
        std::string bc;
        pp.get(s, bc);

        if (bc == "dirichlet" || bc == "Dirichlet")
        {
            intbc[i] = amrex::LinOpBCType::Dirichlet;
        }
        else if (bc == "neumann" || bc == "Neumann")
        {
            intbc[i] = amrex::LinOpBCType::Neumann;
        }
        else
        {
            amrex::Abort("setBcs: invalid bc specified");
        }
    }
}

void incFSI::AllocateMemoryInterface(int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm)
{
    mycode::amrexMesh mesh(geom[lev], ba, dm);
    interfaces[lev].resize(N_IF);
    createInterface(interfaces[lev], mesh);
    
    if (RKOrder == 2)
    {
        FRK_Psi[lev].resize(N_IF);
        int nsolid = 0;
        for (auto &&solid : interfaces[lev])
        {
            if (solid->isAdvectLS())
            {
                FRK_Psi[lev][nsolid] = amrex::MultiFab(ba, dm, 1, Nghost);
                nsolid++;
            }
        }
    }
}

void incFSI::createInterface(std::vector<std::unique_ptr<Interface>> &IF, const amrexMesh &mesh)
{
    for (int i = 0; i < N_IF; i++)
    {
        if (IF_types[i] == "Cylinder" || IF_types[i] == "cylinder")
        {
            IF[i] = MakeCylinder(mesh, IF_names[i]);
        } 
        else if (IF_types[i] == "Foil" || IF_types[i] == "foil")
        {   
            IF[i] = mycode::MakeFoil(mesh, IF_names[i]);
        }
        else if (IF_types[i] == "Bubble" || IF_types[i] == "bubble")
        {   
            IF[i] = mycode::MakeBubble(mesh, IF_names[i]);
        }
        else
        {   
            amrex::Abort("interface type not supported");
        }
    }
}

void incFSI::checkWriteLog()
{
    WriteLogNow = WriteLog && (Iter % WriteLogInt == 0);
}

} /*End namespace mycode */

