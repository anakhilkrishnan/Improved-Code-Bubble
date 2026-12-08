#include "HypreIJ.H"
#include <AMReX_ParmParse.H>

#include <GlobalVariables.H>

namespace mycode
{

namespace
{
    //! HYPRE is initialised once per run (on first use) and finalised in
    //! amrex::Finalize (before MPI is finalised), not once per solve.
    bool hypre_initialized = false;

    void hypreFinalize()
    {
        HYPRE_Finalize();
        hypre_initialized = false;
    }

    void hypreInitOnce()
    {
        if (!hypre_initialized)
        {
            HYPRE_Init();
            hypre_initialized = true;
            amrex::ExecOnFinalize(hypreFinalize);
        }
    }

    //! BoomerAMG hierarchy kept across solves (hypre.amg_reuse). Valid while the row partition,
    //! the global size and the grids of all levels are unchanged (with hypre.fixed_numbering,
    //! which amg_reuse implies, that is until the next regrid) and for at most amg_reuse_max solves.
    struct AMGReuseCache
    {
        HYPRE_Solver precond = NULL;
        HYPRE_BigInt ilower = -1, iupper = -1, nglobal = -1;
        amrex::Vector<amrex::BoxArray> grids;            // kept alive: their RefIDs cannot be reused
        amrex::Vector<amrex::BoxArray::RefID> grid_ids;
        int solves = 0;      // solves done with this hierarchy
        int base_its = -1;   // iterations of the solve right after the setup
        bool registered = false;
        long n_setups = 0, n_reused = 0, n_fallbacks = 0;
    };
    AMGReuseCache amg_cache;

    void destroyAMGPrecond()
    {
        if (amg_cache.precond) HYPRE_BoomerAMGDestroy(amg_cache.precond);
        amg_cache.precond = NULL;
        amg_cache.grids.clear();
        amg_cache.grid_ids.clear();
        amg_cache.solves = 0;
        amg_cache.base_its = -1;
    }

    //! runs in amrex::Finalize; registered after hypreFinalize, so it runs before it (LIFO)
    void finalizeAMGCache()
    {
        destroyAMGPrecond();
        amg_cache.registered = false;
    }

    //! FlexGMRES always calls the preconditioner's setup: no-op when the hierarchy is reused
    HYPRE_Int noopPrecondSetup(HYPRE_Solver, HYPRE_Matrix, HYPRE_Vector, HYPRE_Vector)
    {
        return 0;
    }
}

HypreIJ::HypreIJ
(
    MPI_Comm comm,
    amrex::Vector<amrex::Geometry> *geom,
    amrex::Vector<amrex::BoxArray> *grid,
    amrex::Vector<amrex::DistributionMapping> *dmap,
    amrex::Vector<CFMask> *cfmask,
    amrex::Vector<amrex::iMultiFab *> &mask,
    MLTraverseIndex *tri
)
{
    LinearSolver::define(comm, geom, grid, dmap, cfmask, mask, tri);
    init();
}

HypreIJ::HypreIJ
(
    MPI_Comm comm,
    amrex::Vector<amrex::Geometry> *geom,
    amrex::Vector<amrex::BoxArray> *grid,
    amrex::Vector<amrex::DistributionMapping> *dmap,
    amrex::Vector<CFMask> *cfmask,
    MLTraverseIndex *tri
)
{
    LinearSolver::define(comm, geom, grid, dmap, cfmask, tri);
    init();
}

void HypreIJ::init()
{
    BL_PROFILE("HypreIJ::init()");
    ls_lib_ = LinearSolver::HYPRE;

    amrex::ParmParse pp("hypre");
    std::string solver;
    pp.get("solver", solver);
    pp.query("bamg_coarsening", bamg_coarsening);
    pp.query("bamg_interp", bamg_interp);
    pp.query("bamg_smoother", bamg_smoother);
    pp.query("bamg_strong_threshold", strong_threshold);    
    pp.query("amg_reuse", amg_reuse_);
    pp.query("amg_reuse_max", amg_reuse_max_);
    pp.query("amg_reuse_extra_its", amg_reuse_extra_its_);

    if (solver == "GMRES")
    {
        ls_solver_ = GMRES;
    }
    else if (solver == "AMG")
    {
        ls_solver_ = AMG;
    }
    else if (solver == "PCG")
    {
        ls_solver_ = PCG;
    }
    else if (solver == "PCG_AMG")
    {
        ls_solver_ = PCG_AMG;
    }
    else
    {
        amrex::Print() << "LinearSolver: invalid solver, options are\n";
        amrex::Print() << "\tGMRES ( Flexible GMRES with  AMG Preconditioner )\n";
        amrex::Print() << "\tAMG\n";
        amrex::Print() << "\tPCG\n";
        amrex::Print() << "\tPCG_AMG( PCG with  AMG Preconditioner )\n";
        exit(1);
    }
    preAssembleSystem();
}

HypreIJ::~HypreIJ()
{
    BL_PROFILE("HypreIJ::~HypreIJ()");
    HYPRE_IJMatrixDestroy(HYPREMat_A);
    HYPREMat_A = NULL;
    HYPRE_IJVectorDestroy(HYPREVec_b);
    HYPREVec_b = NULL;
    HYPRE_IJVectorDestroy(HYPREVec_x);
    HYPREVec_x = NULL;

    HYPREprecond = NULL;
    HYPREsolver = NULL;
}

void HypreIJ::set_A_Val(int *ncols, int *row_id, int *col_id, amrex::Real *values)
{
    A_ncols_.push_back(*ncols);
    A_rows_.push_back(*row_id);
    A_cols_.insert(A_cols_.end(), col_id, col_id + *ncols);
    A_vals_.insert(A_vals_.end(), values, values + *ncols);
}

void HypreIJ::set_A_Row(int row_id, const std::vector<std::pair<int, double>> &entries)
{
    A_ncols_.push_back(static_cast<HYPRE_Int>(entries.size()));
    A_rows_.push_back(row_id);
    for (const auto &e : entries)
    {
        A_cols_.push_back(e.first);
        A_vals_.push_back(e.second);
    }
}

void HypreIJ::set_x_Val(int *row_id, amrex::Real *values)
{
    x_rows_.push_back(*row_id);
    x_vals_.push_back(*values);
}

void HypreIJ::set_b_Val(int *row_id, amrex::Real *values)
{
    b_rows_.push_back(*row_id);
    b_vals_.push_back(*values);
}

void HypreIJ::getVecVal(void *x, int nrows, int *row_id, amrex::Real *values)
{
    HYPRE_IJVectorGetValues(static_cast<HYPRE_IJVector>(x), nrows, row_id, values);
}

void HypreIJ::preAssembleSystem()
{
    hypreInitOnce();

    int ilower = tridx->getProcBegin();
    int iupper = tridx->getProcEnd() - 1;

    // Ready Mat_A, Vec_x, Vec_b
    HYPRE_IJMatrixCreate(comm_, ilower, iupper, ilower, iupper, &HYPREMat_A);
    HYPRE_IJMatrixSetObjectType(HYPREMat_A, HYPRE_PARCSR);
    //! HYPRE_IJMatrixInitialize is called in assembleSystem(), after the row sizes are known
    //
    HYPRE_IJVectorCreate(comm_, ilower, iupper, &HYPREVec_x);
    HYPRE_IJVectorSetObjectType(HYPREVec_x, HYPRE_PARCSR);
    HYPRE_IJVectorInitialize(HYPREVec_x);
    //
    HYPRE_IJVectorCreate(comm_, ilower, iupper, &HYPREVec_b);
    HYPRE_IJVectorSetObjectType(HYPREVec_b, HYPRE_PARCSR);
    HYPRE_IJVectorInitialize(HYPREVec_b);

    Mat_A = HYPREMat_A;
    Vec_x = HYPREVec_x;
    Vec_b = HYPREVec_b;

    int nlocal = iupper - ilower + 1;
    A_ncols_.reserve(nlocal);
    A_rows_.reserve(nlocal);
    A_cols_.reserve(7 * nlocal);
    A_vals_.reserve(7 * nlocal);
    x_rows_.reserve(nlocal);
    x_vals_.reserve(nlocal);
    b_rows_.reserve(nlocal);
    b_vals_.reserve(nlocal);
}

void HypreIJ::assembleSystem()
{
    //! Exact row sizes: HYPRE preallocates the row space of its auxiliary matrix
    //! instead of growing each row. SetRowSizes keeps the same insertion path
    //! (need_aux) as without it, so the assembled matrix is identical.
    int ilower = tridx->getProcBegin();
    int nlocal = tridx->getProcEnd() - ilower;
    //! hypre.diag_offd_sizes = 1 (default): give HYPRE the on-rank (diag) and off-rank (offd) size of every row, so
    //! SetValues writes straight into the ParCSR arrays instead of an auxiliary matrix that Assemble converts.
    //! Every row is set once, with its diagonal first, so both paths give the same rows (same order, diagonal first).
    static int diag_offd = -1;
    if (diag_offd == -1)
    {
        diag_offd = 1;
        amrex::ParmParse pph("hypre");
        pph.query("diag_offd_sizes", diag_offd);
    }
    if (diag_offd)
    {
        const HYPRE_BigInt iupper = ilower + nlocal - 1;
        std::vector<HYPRE_Int> diag_sizes(nlocal, 0), offd_sizes(nlocal, 0);
        size_t c = 0;
        for (size_t r = 0; r < A_rows_.size(); r++)
        {
            const HYPRE_BigInt lr = A_rows_[r] - ilower;
            AMREX_ALWAYS_ASSERT(lr >= 0 && lr < nlocal);
            for (int q = 0; q < A_ncols_[r]; q++, c++)
            {
                if (A_cols_[c] >= ilower && A_cols_[c] <= iupper) diag_sizes[lr]++;
                else offd_sizes[lr]++;
            }
        }
        HYPRE_IJMatrixSetDiagOffdSizes(HYPREMat_A, diag_sizes.data(), offd_sizes.data());
    }
    else
    {
        std::vector<HYPRE_Int> row_sizes(nlocal, 0);
        for (size_t r = 0; r < A_rows_.size(); r++)
        {
            HYPRE_BigInt lr = A_rows_[r] - ilower;
            if (lr >= 0 && lr < nlocal)
            {
                row_sizes[lr] += A_ncols_[r];
            }
        }
        HYPRE_IJMatrixSetRowSizes(HYPREMat_A, row_sizes.data());
    }
    HYPRE_IJMatrixInitialize(HYPREMat_A);

    //! all rows in one call, in the order they were set
    HYPRE_IJMatrixSetValues(HYPREMat_A, static_cast<HYPRE_Int>(A_rows_.size()), A_ncols_.data(),
                            A_rows_.data(), A_cols_.data(), A_vals_.data());
    HYPRE_IJVectorSetValues(HYPREVec_x, static_cast<HYPRE_Int>(x_rows_.size()), x_rows_.data(), x_vals_.data());
    HYPRE_IJVectorSetValues(HYPREVec_b, static_cast<HYPRE_Int>(b_rows_.size()), b_rows_.data(), b_vals_.data());

    std::vector<HYPRE_Int>().swap(A_ncols_);
    std::vector<HYPRE_BigInt>().swap(A_rows_);
    std::vector<HYPRE_BigInt>().swap(A_cols_);
    std::vector<HYPRE_Complex>().swap(A_vals_);
    std::vector<HYPRE_BigInt>().swap(x_rows_);
    std::vector<HYPRE_Complex>().swap(x_vals_);
    std::vector<HYPRE_BigInt>().swap(b_rows_);
    std::vector<HYPRE_Complex>().swap(b_vals_);

    HYPRE_IJMatrixAssemble(HYPREMat_A);
    HYPRE_IJVectorAssemble(HYPREVec_x);
    HYPRE_IJVectorAssemble(HYPREVec_b);
}

void HypreIJ::solverSetupAndSolve()
{
    HYPRE_IJMatrixGetObject(HYPREMat_A, (void **)&par_A);
    HYPRE_IJVectorGetObject(HYPREVec_b, (void **)&par_b);
    HYPRE_IJVectorGetObject(HYPREVec_x, (void **)&par_x);

    switch (ls_solver_)
    {
        case AMG:
            AMGSolver();
            break;
        case GMRES:
            GMRESSolver();
            break;
        case PCG:
            PCGSolver(false);
            break;
        case PCG_AMG:
            PCGSolver(true);
            break;
        default:
            amrex::PrintToFile("log") << "HypreIJ:: invalid solver option specified, using default GMRES\n";
            GMRESSolver();
            break;
    }

    if (print_system)
    {
        HYPRE_IJMatrixPrint(HYPREMat_A, "IJ.out.A");
        HYPRE_IJVectorPrint(HYPREVec_b, "IJ.out.b");
        HYPRE_IJVectorPrint(HYPREVec_x, "IJ.out.x");
    }
}

void HypreIJ::AMGSolver()
{
    HYPRE_BoomerAMGCreate(&HYPREsolver);
    HYPRE_BoomerAMGSetRelaxOrder(HYPREsolver, 1); // uses C/F relaxation
    HYPRE_BoomerAMGSetNumSweeps(HYPREsolver, 1);  // Sweeeps on each level

    //! set parameters read from inputs(or default)
    HYPRE_BoomerAMGSetCoarsenType(HYPREsolver, bamg_coarsening);
    HYPRE_BoomerAMGSetRelaxType(HYPREsolver, bamg_smoother);
    HYPRE_BoomerAMGSetInterpType(HYPREsolver, bamg_interp);
    HYPRE_BoomerAMGSetStrongThreshold(HYPREsolver, strong_threshold);

    HYPRE_BoomerAMGSetMaxIter(HYPREsolver, max_iter);
    HYPRE_BoomerAMGSetTol(HYPREsolver, rel_tolerance);

    BL_PROFILE_VAR("HypreIJ::AMG_setup", bl_setup);
    HYPRE_BoomerAMGSetup(HYPREsolver, par_A, par_b, par_x);
    BL_PROFILE_VAR_STOP(bl_setup);
    BL_PROFILE_VAR("HypreIJ::AMG_solve", bl_solve);
    HYPRE_BoomerAMGSolve(HYPREsolver, par_A, par_b, par_x);
    BL_PROFILE_VAR_STOP(bl_solve);

    // if (verbose >= 2)
    {
        HYPRE_BoomerAMGGetNumIterations(HYPREsolver, &num_iterations);
        HYPRE_BoomerAMGGetFinalRelativeResidualNorm(HYPREsolver, &res);

        if (WriteLogNow)
        {
            amrex::PrintToFile("log") << "\n"
                                      << "Hypre IJ BoomerAMG Iterations, Relative Residual "
                                      << num_iterations << "\t"
                                      << res << "\n";
        }
    }

    HYPRE_BoomerAMGDestroy(HYPREsolver);
}

bool HypreIJ::amgCacheValid() const
{
    if (!amg_cache.precond) return false;
    if (amg_cache.solves >= amg_reuse_max_) return false;
    if (amg_cache.ilower != tridx->getProcBegin() || amg_cache.iupper != tridx->getProcEnd() - 1) return false;
    if (amg_cache.nglobal != tridx->getWorldSize()) return false;
    if (static_cast<int>(amg_cache.grid_ids.size()) != nlevels) return false;
    for (int lev = 0; lev < nlevels; lev++)
    {
        if (!(amg_cache.grid_ids[lev] == (*grids_)[lev].getRefID())) return false;
    }
    return true;
}

void HypreIJ::GMRESSolver()
{
    int restart = 30;

    //! one FlexGMRES solve with the given preconditioner (setup = BoomerAMGSetup or no-op)
    auto run_gmres = [&](bool fresh_setup, int &its, amrex::Real &resid)
    {
        /* Create solver */
        HYPRE_ParCSRFlexGMRESCreate(comm_, &HYPREsolver);

        /* Set some parameters (See Reference Manual for more parameters) */
        HYPRE_FlexGMRESSetKDim(HYPREsolver, restart);
        HYPRE_FlexGMRESSetMaxIter(HYPREsolver, max_iter); /* max iterations */
        // HYPRE_FlexGMRESSetPrintLevel(HYPREsolver, 2); /* print solve info */
        HYPRE_FlexGMRESSetLogging(HYPREsolver, 1);        /* needed to get run info later */
        HYPRE_FlexGMRESSetTol(HYPREsolver, rel_tolerance); /* conv. tolerance */

        /* Set the FlexGMRES preconditioner */
        HYPRE_FlexGMRESSetPrecond(HYPREsolver, (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSolve,
                                  fresh_setup ? (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSetup
                                              : (HYPRE_PtrToSolverFcn)noopPrecondSetup,
                                  HYPREprecond);

        BL_PROFILE_VAR("HypreIJ::GMRES_setup", bl_setup);
        HYPRE_ParCSRFlexGMRESSetup(HYPREsolver, par_A, par_b, par_x);
        BL_PROFILE_VAR_STOP(bl_setup);
        BL_PROFILE_VAR("HypreIJ::GMRES_solve", bl_solve);
        HYPRE_ParCSRFlexGMRESSolve(HYPREsolver, par_A, par_b, par_x);
        BL_PROFILE_VAR_STOP(bl_solve);

        HYPRE_FlexGMRESGetNumIterations(HYPREsolver, &its);
        HYPRE_FlexGMRESGetFinalRelativeResidualNorm(HYPREsolver, &resid);
        HYPRE_ParCSRFlexGMRESDestroy(HYPREsolver);
        HYPREsolver = NULL;
    };

    std::string amg_status = "fresh";
    if (!amg_reuse_)
    {
        //! original behaviour: new AMG hierarchy for every solve
        BoomerAMGPreconditioner();
        run_gmres(true, num_iterations, res);
        HYPRE_BoomerAMGDestroy(HYPREprecond);
        HYPREprecond = NULL;
    }
    else
    {
        if (!amg_cache.registered)
        {
            amrex::ExecOnFinalize(finalizeAMGCache);
            amg_cache.registered = true;
        }

        //! F1: the decision must be identical on all ranks (BoomerAMGSetup is collective)
        int reuse_ok = amgCacheValid() ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &reuse_ok, 1, MPI_INT, MPI_MIN, comm_);
        bool reuse = (reuse_ok == 1);
        int fresh_its = -1;
        if (reuse)
        {
            HYPREprecond = amg_cache.precond;
            run_gmres(false, num_iterations, res);
            amg_cache.solves++;
            amg_cache.n_reused++;
            amg_status = "reused (" + std::to_string(amg_cache.solves) + ")";

            //! stale hierarchy: not converged, or clearly more iterations than after its setup
            bool converged = (num_iterations < max_iter) && (res <= rel_tolerance);
            if (!converged || num_iterations > amg_cache.base_its + amg_reuse_extra_its_)
            {
                int its1 = num_iterations;
                destroyAMGPrecond();
                HYPREprecond = NULL;
                reuse = false;
                amg_cache.n_fallbacks++;
                amg_status = "reused, fallback after " + std::to_string(its1) + " its -> fresh";
                //! fresh setup, continuing from the current iterate
                BoomerAMGPreconditioner();
                run_gmres(true, num_iterations, res);
                fresh_its = num_iterations;
                num_iterations += its1;
            }
        }
        else
        {
            destroyAMGPrecond();
            BoomerAMGPreconditioner();
            run_gmres(true, num_iterations, res);
            fresh_its = num_iterations;
        }

        if (!reuse)
        {
            //! keep the new hierarchy for the next solves
            amg_cache.precond = HYPREprecond;
            amg_cache.ilower = tridx->getProcBegin();
            amg_cache.iupper = tridx->getProcEnd() - 1;
            amg_cache.nglobal = tridx->getWorldSize();
            amg_cache.grids.assign(grids_->begin(), grids_->end());
            amg_cache.grid_ids.clear();
            for (const auto &g : amg_cache.grids) amg_cache.grid_ids.push_back(g.getRefID());
            amg_cache.solves = 1;
            amg_cache.base_its = fresh_its;   //! F2: iterations of the fresh solve only
            amg_cache.n_setups++;
        }
        HYPREprecond = NULL; // owned by the cache
    }

    // if (verbose >= 2)
    {
        if (WriteLogNow)
        {
            amrex::PrintToFile("log") << "\n"
                                      << "HypreIJ GMRES Iterations, Relative Residual "
                                      << num_iterations << "\t"
                                      << res << "\n";
            // if (amg_reuse_)
            // {
                // amrex::PrintToFile("log") << "HypreIJ AMG hierarchy: " << amg_status
                                          // << " (setups " << amg_cache.n_setups << ", reused " << amg_cache.n_reused
                                          // << ", fallbacks " << amg_cache.n_fallbacks << ")\n";
            // }
        }
    }
}

void HypreIJ::PCGSolver(bool preconditioner)
{
    /* Create solver */
    HYPRE_ParCSRPCGCreate(comm_, &HYPREsolver);

    /* Set some parameters (See Reference Manual for more parameters) */
    HYPRE_PCGSetMaxIter(HYPREsolver, max_iter);  /* max iterations */
    HYPRE_PCGSetTol(HYPREsolver, rel_tolerance); /* conv. tolerance */
    HYPRE_PCGSetTwoNorm(HYPREsolver, 1);         /* use the two norm as the stopping criteria */
    // HYPRE_PCGSetPrintLevel(HYPREsolver, 2); /* print solve info */
    HYPRE_PCGSetLogging(HYPREsolver, 1); /* needed to get run info later */

    if (preconditioner)
    {
        BoomerAMGPreconditioner();
        /* Set the PCG preconditioner */
        HYPRE_PCGSetPrecond(HYPREsolver, (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSolve,
                            (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSetup, HYPREprecond);
    }  

    /* Now setup and solve! */
    BL_PROFILE_VAR("HypreIJ::PCG_setup", bl_setup);
    HYPRE_ParCSRPCGSetup(HYPREsolver, par_A, par_b, par_x);
    BL_PROFILE_VAR_STOP(bl_setup);
    BL_PROFILE_VAR("HypreIJ::PCG_solve", bl_solve);
    HYPRE_ParCSRPCGSolve(HYPREsolver, par_A, par_b, par_x);
    BL_PROFILE_VAR_STOP(bl_solve);

    {
        HYPRE_PCGGetNumIterations(HYPREsolver, &num_iterations);
        HYPRE_PCGGetFinalRelativeResidualNorm(HYPREsolver, &res);

        if (WriteLogNow)
        {
            amrex::PrintToFile("log") << "\n"
                                      << "HypreIJ PCG_AMG Iterations, Relative Residual "
                                      << num_iterations << "\t"
                                      << res << "\n";
        }
    }

    HYPRE_ParCSRPCGDestroy(HYPREsolver);

    if (preconditioner)
        HYPRE_BoomerAMGDestroy(HYPREprecond);
}

void HypreIJ::BoomerAMGPreconditioner()
{
    HYPRE_BoomerAMGCreate(&HYPREprecond);

    //! set parameters related AMG coarsening type, interpolation type, smoother and strong threshold
    HYPRE_BoomerAMGSetCoarsenType(HYPREprecond, bamg_coarsening);
    HYPRE_BoomerAMGSetRelaxType(HYPREprecond, bamg_smoother);
    HYPRE_BoomerAMGSetInterpType(HYPREprecond, bamg_interp);
    HYPRE_BoomerAMGSetStrongThreshold(HYPREprecond, strong_threshold);

    HYPRE_BoomerAMGSetNumSweeps(HYPREprecond, 1);
    HYPRE_BoomerAMGSetTol(HYPREprecond, 0.0);   /* conv. tolerance zero */
    HYPRE_BoomerAMGSetMaxIter(HYPREprecond, 1); /* do only one iteration! */

    //! optional BoomerAMG settings (Option B screening, docs/solver_tuning_plan.md): applied only when given in the
    //! inputs, so that HYPRE's defaults (and the current behaviour) are kept otherwise
    amrex::ParmParse pp("hypre");
    int iv = 0;
    amrex::Real rv = 0.0;
    if (pp.query("bamg_agg_num_levels", iv)) HYPRE_BoomerAMGSetAggNumLevels(HYPREprecond, iv);
    if (pp.query("bamg_agg_interp_type", iv)) HYPRE_BoomerAMGSetAggInterpType(HYPREprecond, iv);
    if (pp.query("bamg_p_max_elmts", iv)) HYPRE_BoomerAMGSetPMaxElmts(HYPREprecond, iv);
    if (pp.query("bamg_trunc_factor", rv)) HYPRE_BoomerAMGSetTruncFactor(HYPREprecond, rv);
    if (pp.query("bamg_max_coarse_size", iv)) HYPRE_BoomerAMGSetMaxCoarseSize(HYPREprecond, iv);
    if (pp.query("bamg_coarse_relax", iv)) HYPRE_BoomerAMGSetCycleRelaxType(HYPREprecond, iv, 3);
    if (pp.query("bamg_num_sweeps", iv)) HYPRE_BoomerAMGSetNumSweeps(HYPREprecond, iv);
}

} /*End namespace mycode */

