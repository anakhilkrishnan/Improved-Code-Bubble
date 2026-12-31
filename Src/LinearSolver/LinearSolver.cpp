#include "LinearSolver.H"
#include <AMReX_ParmParse.H>

#include <AMReX_GpuContainers.H>
#include <AMReX_MFParallelFor.H>
#include <GlobalVariables.H>

namespace mycode
{

LinearSolver::~LinearSolver()
{
    Mat_A = nullptr;
    Vec_x = nullptr;
    Vec_b = nullptr;
}

void LinearSolver::define
(
		MPI_Comm comm,
		amrex::Vector<amrex::Geometry> *geom,
		amrex::Vector<amrex::BoxArray> *grid,
		amrex::Vector<amrex::DistributionMapping> *dmap,
		amrex::Vector<CFMask> *cfmask,
		MLTraverseIndex *tri
)
{
    int n = geom->size();
    amrex::Vector<amrex::iMultiFab *> mask(n);
    for (int i = 0; i < n; i++)
    {
        mask[i] = nullptr;
    }
    define(comm, geom, grid, dmap, cfmask, mask, tri);
}

void LinearSolver::define
(
    MPI_Comm comm,
    amrex::Vector<amrex::Geometry> *geom,
    amrex::Vector<amrex::BoxArray> *grid,
    amrex::Vector<amrex::DistributionMapping> *dmap,
    amrex::Vector<CFMask> *cfmask,
    amrex::Vector<amrex::iMultiFab*>& mask,
    MLTraverseIndex *tri
)
{
    nlevels = geom->size();
    MaskPtr_.resize(nlevels);

    geom_ = geom;
    grids_ = grid;
    dmap_ = dmap;
    cfmask_ = cfmask;

    comm_ = comm;

    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        MaskPtr_[ilev] = mask[ilev];

    }

    if (tri)
    {
        tridx = tri;    
    }
    else
    {
        amrex::ParmParse pp;
        int nghost = 1;
        pp.query("Nghost", nghost);
        tridx->define(*geom_, *grids_, *dmap_, nghost);
    }

    amrex::ParmParse pp("LinearSolver");

    pp.get("max_iter", max_iter);
    pp.get("rel_tol", rel_tolerance);
    pp.get("abs_tol", abs_tolerance);
    pp.query("print_system", print_system);
}

void LinearSolver::solve(amrex::Vector<amrex::MultiFab*> &soln)
{
    BL_PROFILE("LinearSolver::solve()");
    amrex::Real start_time = amrex::second();
    {
        BL_PROFILE("LinearSolver::assembleSystem()");
        assembleSystem();
    }
    solverSetupAndSolve();
    {
        BL_PROFILE("LinearSolver::getSolution()");
        getSolution(soln);
    }

    amrex::Real stop_time = amrex::second() - start_time;
    const int IOProc = amrex::ParallelDescriptor::IOProcessorNumber();
    amrex::ParallelDescriptor::ReduceRealMax(stop_time, IOProc);

    if (WriteLogNow)
        amrex::PrintToFile("log") << "LinearSolver:: solve Time : " << stop_time << std::endl;
}

//! Round 3, GPU step 2 (docs/r3-gpu-port.md, section 4.3): every solved cell knows its row, and the rows of this rank are
//! numbered without a gap from getProcBegin() on. So all values are fetched with one call, and one loop over all boxes puts
//! them back. (Before: per box a list of its rows, one call to hypre for them, and a second loop in the same order.)
void LinearSolver::getSolution(amrex::Vector<amrex::MultiFab*> &soln)
{
    const CellNumber first = tridx->getProcBegin();
    amrex::Gpu::DeviceVector<amrex::Real> x(static_cast<std::size_t>(tridx->getProcEnd() - first));
    getLocalValues(Vec_x, static_cast<int>(x.size()), x.data());
    const amrex::Real *const x_p = x.data();

    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        const auto soln_all = soln[ilev]->arrays();
        const auto cellid_all = tridx->getTrIndex(ilev).const_arrays();
        const auto cfmask_all = (*cfmask_)[ilev].Mask().const_arrays();
        //! no mask: every uncovered cell was solved for
        const bool has_mask = (MaskPtr_[ilev] != nullptr);
        const auto mask_all = has_mask ? MaskPtr_[ilev]->const_arrays() : (*cfmask_)[ilev].Mask().const_arrays();

        amrex::ParallelFor(*soln[ilev], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept
        {
            if ((!has_mask || mask_all[b](i, j, k) == 1) && cfmask_all[b](i, j, k) != CFMask::covered)
            {
                soln_all[b](i, j, k) = x_p[cellid_all[b](i, j, k) - first];
            }
        });
        amrex::Gpu::streamSynchronize();
    }
}

} /*End namespace mycode */

