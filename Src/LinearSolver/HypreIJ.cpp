#include "HypreIJ.H"
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cstddef>

#include <AMReX_GpuContainers.H>
#include <GlobalVariables.H>

#include "_hypre_parcsr_ls.h"   //! hypre_ParAMGData, for refreshSmootherNorms

//! a hypre configured for GPUs says so in its header (HYPRE_USING_GPU since 2.20 or so; before, by the device's name)
#if defined(HYPRE_USING_GPU) || defined(HYPRE_USING_CUDA) || defined(HYPRE_USING_HIP) || defined(HYPRE_USING_SYCL)
#define INCFSI_HYPRE_ON_GPU
#if !defined(AMREX_USE_GPU)
#error "This hypre was built for GPUs and AMReX was not. Use a hypre without a GPU, or build AMReX with one (Tools/build.sh gpu)."
#endif

#include <AMReX_CArena.H>
#include <memory>
//! hypre's way to be told where to get GPU memory. Not in its public header; the same in 2.30, 2.32 and 3.1
extern "C"
{
    HYPRE_Int hypre_SetUserDeviceMalloc(void (*)(void **, size_t));
    HYPRE_Int hypre_SetUserDeviceMfree(void (*)(void *));
}
#endif

namespace mycode
{

namespace
{
#ifdef INCFSI_HYPRE_ON_GPU
    //! GPU memory for hypre: it asks for and gives back many arrays per solve, and the driver takes long for each. This
    //! pool (AMReX's CArena) keeps what is given back for the next request. It is hypre's alone: a kernel of hypre may
    //! still run when hypre gives an array back, which is harmless as long as the next user is hypre too, whose kernels
    //! run one after the other
    std::unique_ptr<amrex::CArena> hypre_pool;
    void hypreAlloc(void **p, size_t n) { *p = hypre_pool->alloc(n); }
    void hypreFree(void *p) { hypre_pool->free(p); }
#endif

    //! HYPRE is initialised once per run (on first use) and finalised in
    //! amrex::Finalize (before MPI is finalised), not once per solve.
    bool hypre_initialized = false;

    void hypreFinalize()
    {
        HYPRE_Finalize();
#ifdef INCFSI_HYPRE_ON_GPU
        hypre_pool.reset();
#endif
        hypre_initialized = false;
    }

    void hypreInitOnce()
    {
        if (!hypre_initialized)
        {
            HYPRE_Init();
#ifdef INCFSI_HYPRE_ON_GPU
            //! matrices, vectors and solves on the GPU. Sparse products (AMG setup) with hypre's own kernels: NVIDIA's
            //! need much more memory
            HYPRE_SetMemoryLocation(HYPRE_MEMORY_DEVICE);
            HYPRE_SetExecutionPolicy(HYPRE_EXEC_DEVICE);
            HYPRE_SetSpGemmUseVendor(0);
            hypre_pool = std::make_unique<amrex::CArena>(0, amrex::ArenaInfo().SetDeviceMemory());
            hypre_SetUserDeviceMalloc(hypreAlloc);
            hypre_SetUserDeviceMfree(hypreFree);
#endif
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

    //! Some smoothers divide each row by a number that hypre's setup has stored: its diagonal entry (7, 11, 12) or a sum over
    //! the row (8, 13, 14, 18). On the finest level the cycle works with the matrix it is given, so with a reused hierarchy
    //! these numbers must be those of today's matrix. Otherwise a cell that the interface has uncovered since the setup (an
    //! identity row then, a fluid row now) is divided by its old number, far off and of the wrong sign, and the solver may
    //! not converge. The others (3, 4, 6 among them, the one in the inputs files) store nothing: this does nothing then
    void refreshSmootherNorms(HYPRE_Solver precond, int smoother, hypre_ParCSRMatrix *A)
    {
        hypre_Vector **norms = hypre_ParAMGDataL1Norms(reinterpret_cast<hypre_ParAMGData *>(precond));
        if (norms == NULL || norms[0] == NULL) return;
        const int kind = (smoother == 18) ? 1 : (smoother == 8 || smoother == 13 || smoother == 14) ? 4
                         : (smoother == 7 || smoother == 11 || smoother == 12) ? 5 : 0;   //! as in hypre's par_amg_setup.c
        if (kind == 0) return;
        HYPRE_Real *values = NULL;
        hypre_ParCSRComputeL1Norms(A, kind, NULL, &values);
        if (values == NULL) return;
        hypre_SeqVectorDestroy(norms[0]);
        norms[0] = hypre_SeqVectorCreate(hypre_ParCSRMatrixNumRows(A));
        hypre_VectorData(norms[0]) = values;
        hypre_SeqVectorInitialize_v2(norms[0], hypre_ParCSRMatrixMemoryLocation(A));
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

void HypreIJ::set_A_Val(int *ncols, CellNumber *row_id, CellNumber *col_id, amrex::Real *values)
{
    //! the entries as given, without merging (as before R1-8); the row stays open until set_b_Val
    rows_.beginRow(*row_id);
    for (int q = 0; q < *ncols; q++)
    {
        rows_.push(col_id[q], values[q]);
    }
}

void HypreIJ::set_A_Row(CellNumber row_id, const std::vector<std::pair<CellNumber, double>> &entries)
{
    rows_.beginRow(row_id);
    for (const auto &e : entries)
    {
        rows_.push(e.first, e.second);
    }
}

void HypreIJ::set_x_Val(CellNumber *, amrex::Real *values)
{
    pending_x_ = *values;
}

void HypreIJ::set_b_Val(CellNumber *, amrex::Real *values)
{
    rows_.endRow(pending_x_, *values);
}

void HypreIJ::getVecVal(void *x, int nrows, CellNumber *row_id, amrex::Real *values)
{
    HYPRE_IJVectorGetValues(static_cast<HYPRE_IJVector>(x), nrows, row_id, values);
}

void HypreIJ::getLocalValues(void *x, int n, amrex::Real *values)
{
    //! no list of rows: hypre returns its first n local values
#if defined(AMREX_USE_GPU) && !defined(INCFSI_HYPRE_ON_GPU)
    //! the program on the GPU, hypre on the CPU: through an array of the CPU
    amrex::Gpu::HostVector<amrex::Real> host(n);
    HYPRE_IJVectorGetValues(static_cast<HYPRE_IJVector>(x), n, NULL, host.data());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), values);
#else
    HYPRE_IJVectorGetValues(static_cast<HYPRE_IJVector>(x), n, NULL, values);
#endif
}

void HypreIJ::preAssembleSystem()
{
    hypreInitOnce();

    const CellNumber ilower = tridx->getProcBegin();
    const CellNumber iupper = tridx->getProcEnd() - 1;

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

    //! the assembly counts this rank's rows and entries first and then allocates exactly their room (IJRowBuffer)
    rows_.reset(ilower, iupper);
#ifdef AMREX_USE_GPU
    device_rows_.reset(ilower, iupper);
#endif
}

void HypreIJ::assembleSystem()
{
    //! Exact row sizes: HYPRE preallocates the row space of its auxiliary matrix
    //! instead of growing each row. SetRowSizes keeps the same insertion path
    //! (need_aux) as without it, so the assembled matrix is identical.
    const CellNumber ilower = tridx->getProcBegin();
    const int nlocal = static_cast<int>(tridx->getProcEnd() - ilower);
#ifdef INCFSI_HYPRE_ON_GPU
    amrex::ignore_unused(ilower, nlocal);
    //! hypre reads the rows from GPU memory and sorts them itself: it takes no row sizes. (The entries of a row then stand
    //! in another order than on the CPU, so sums over a row differ at round-off.)
    HYPRE_IJMatrixInitialize(HYPREMat_A);
    if (!device_rows_.filled()) device_rows_.fromHost(rows_);   //! rows set one at a time (set_A_Val)
    rows_.release();
    {
        const HYPRE_Int n = device_rows_.nRows();
        HYPRE_IJMatrixSetValues(HYPREMat_A, n, device_rows_.ncols(), device_rows_.rows(), device_rows_.cols(), device_rows_.vals());
        HYPRE_IJVectorSetValues(HYPREVec_x, n, device_rows_.rows(), device_rows_.xvals());
        HYPRE_IJVectorSetValues(HYPREVec_b, n, device_rows_.rows(), device_rows_.bvals());
    }
    device_rows_.release();
#else
#ifdef AMREX_USE_GPU
    //! the program on the GPU, hypre on the CPU
    if (device_rows_.filled()) device_rows_.toHost(rows_);
    device_rows_.release();
#endif
    //! hypre.diag_offd_sizes = 1 (default): give HYPRE the on-rank (diag) and off-rank (offd) size of every row, so
    //! SetValues writes straight into the ParCSR arrays instead of an auxiliary matrix that Assemble converts.
    //! Every row is set once, with its diagonal first, so both paths give the same rows (same order, diagonal first).
    //! R1-8: the sizes were counted while the rows were built (IJRowBuffer::endRow).
    static int diag_offd = -1;
    if (diag_offd == -1)
    {
        diag_offd = 1;
        amrex::ParmParse pph("hypre");
        pph.query("diag_offd_sizes", diag_offd);
    }
    if (diag_offd)
    {
        HYPRE_IJMatrixSetDiagOffdSizes(HYPREMat_A, rows_.diagSizes(), rows_.offdSizes());
    }
    else
    {
        std::vector<HYPRE_Int> row_sizes(nlocal, 0);
        const HYPRE_BigInt *rows = rows_.rows();
        const HYPRE_Int *ncols = rows_.ncols();
        for (HYPRE_Int r = 0; r < rows_.nRows(); r++)
        {
            HYPRE_BigInt lr = rows[r] - ilower;
            if (lr >= 0 && lr < nlocal)
            {
                row_sizes[lr] += ncols[r];
            }
        }
        HYPRE_IJMatrixSetRowSizes(HYPREMat_A, row_sizes.data());
    }
    HYPRE_IJMatrixInitialize(HYPREMat_A);

#ifdef AMREX_USE_OMP
    //! hypre copies the rows into its matrix on one thread unless told otherwise. Every row is given once, so the threads
    //! write different rows and the matrix is the same (a hypre built without threads still uses one)
    HYPRE_IJMatrixSetOMPFlag(HYPREMat_A, 1);
#endif
    //! all rows in one call, in the order they were set
    HYPRE_IJMatrixSetValues(HYPREMat_A, rows_.nRows(), rows_.ncols(), rows_.rows(), rows_.cols(), rows_.vals());
    HYPRE_IJVectorSetValues(HYPREVec_x, rows_.nRows(), rows_.rows(), rows_.xvals());
    HYPRE_IJVectorSetValues(HYPREVec_b, rows_.nRows(), rows_.rows(), rows_.bvals());

    //! HYPRE now holds its own copy: free ours before the solve, which needs the memory
    rows_.release();
#endif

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
            refreshSmootherNorms(HYPREprecond, bamg_smoother, reinterpret_cast<hypre_ParCSRMatrix *>(par_A));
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
#ifdef INCFSI_HYPRE_ON_GPU
    //! keep the transposes of the interpolation matrices, for the way down the levels: a product with a stored transpose
    //! instead of a transposed product, which is slow on a GPU. hypre's manual sets this for GPUs. The same numbers, added
    //! up in another order; some more memory
    iv = 1;
    pp.query("bamg_keep_transpose", iv);
    HYPRE_BoomerAMGSetKeepTranspose(HYPREprecond, iv);
#endif
}

} /*End namespace mycode */

