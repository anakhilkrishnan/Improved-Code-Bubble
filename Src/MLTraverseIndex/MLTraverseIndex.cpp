#include <MLTraverseIndex.H>
#include <FineCover.H>
#include <AMReX_ParmParse.H>
#include <limits>
#include <string>

namespace mycode
{

MLTraverseIndex::MLTraverseIndex()
{}

MLTraverseIndex::MLTraverseIndex
(
    const amrex::Vector<amrex::Geometry>& geom,
    const amrex::Vector<amrex::BoxArray>& grid,
    const amrex::Vector<amrex::DistributionMapping>& dmap,
    int nghost
)
{
    int nlevels = geom.size();
    amrex::Vector<amrex::iMultiFab *> mask(nlevels);

    for (int i = 0; i < nlevels; i++)
    {
        mask[i] = nullptr;
    }

    define(geom, grid, dmap, mask, nghost);
}

void MLTraverseIndex::define
(
    const amrex::Vector<amrex::Geometry>& geom,
    const amrex::Vector<amrex::BoxArray>& grid,
    const amrex::Vector<amrex::DistributionMapping>& dmap,
    int nghost
)
{
    BL_PROFILE("MLTraverseIndex::define()");
    int nlevels = geom.size();
    amrex::Vector<amrex::iMultiFab *> mask(nlevels);

    for (int i = 0; i < nlevels; i++)
    {
        mask[i] = nullptr;
    }

    define(geom, grid, dmap, mask, nghost);
}

MLTraverseIndex::MLTraverseIndex
(
    const amrex::Vector<amrex::Geometry>& geom,
    const amrex::Vector<amrex::BoxArray>& grid,
    const amrex::Vector<amrex::DistributionMapping>& dmap,
	amrex::Vector<amrex::iMultiFab*> mask,
    int nghost,
    bool number_all
)
{
    define(geom, grid, dmap, mask, nghost, number_all);
}

MLTraverseIndex::~MLTraverseIndex()
{}

void MLTraverseIndex::define
(
    const amrex::Vector<amrex::Geometry>& geom,
    const amrex::Vector<amrex::BoxArray>& grid,
    const amrex::Vector<amrex::DistributionMapping>& dmap,
    amrex::Vector<amrex::iMultiFab*> Pmask,
    int nghost,
    bool number_all
)
{
    BL_PROFILE("MLTraverseIndex::define(mask)");
    int num_procs, myid;
    MPI_Comm comm_ = MPI_COMM_WORLD;

    MPI_Comm_size(comm_, &num_procs);
    MPI_Comm_rank(comm_, &myid);

    int nlevels = geom.size();
    int finest_lev = nlevels - 1;

    cell_id_.resize(nlevels);
    amrex::Vector<amrex::LayoutData<int>> nCells_grid(nlevels); // one box: total cells

    for (int lev = 0; lev < nlevels; lev++)
    {

        nCells_grid[lev].define(grid[lev], dmap[lev]);         // no of pts in a box
        cell_id_[lev].define(grid[lev], dmap[lev], 1, nghost); // index for cells over all boxes
    }

    int nCells_proc = 0; // no of cells per processor
    for (int lev = 0; lev < nlevels; lev++)
    {
#ifdef _OPENMP
#pragma omp parallel reduction(+:nCells_proc)
#endif
    {
        amrex::BaseFab<CellNumber> ifab; // index in a box
        amrex::BaseFab<int> fcov; // 1 where the cell is covered by the next finer level
        for (amrex::MFIter mfi(cell_id_[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            //! covered(i,j,k) == grid[lev+1].contains(2*(i,j,k)), built from box intersections
            amrex::Array4<int const> covered;
            if (lev < finest_lev)
            {
                fcov.resize(bx);
                fcov.setVal(0);
                amrex::Array4<int> const &fc = fcov.array();
                forEachFineCovered(grid[lev + 1], bx, [&](int i, int j, int k) { fc(i, j, k) = 1; });
                covered = fcov.const_array();
            }
            amrex::BaseFab<CellNumber> &cellid_fab = cell_id_[lev][mfi];
            cellid_fab.setVal(std::numeric_limits<CellNumber>::lowest());
            {
                ifab.resize(bx);
                CellNumber *p = ifab.dataPtr();
                int npts = 0;

                if (Pmask[lev] != nullptr)
                {
                    amrex::Array4<int const> const &mask = Pmask[lev]->const_array(mfi);
                    if (lev < finest_lev)
                    {
                        amrex::ParallelFor(bx,
                        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            //! not solving on cells covered by fine cells
                            if ((mask(i, j, k) == 1 || number_all) && !covered(i, j, k))
                            {
                                *p = npts;
                                npts++;
                            }
                            p++;
                        });
                    }
                    else
                    {
                        amrex::ParallelFor(bx,
                        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            if (mask(i, j, k) == 1 || number_all)
                            {
                                *p = npts;
                                npts++;
                            }
                            p++;
                        });
                    }
                }
                else
                {
                    if (lev < finest_lev)
                    {
                        amrex::ParallelFor(bx,
                        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                        {
                            //! not solving on cells covered by fine cells
                            if (!covered(i, j, k))
                            {
                                *p = npts;
                                npts++;
                            }
                            p++;
                        });
                    }
                    else
                    {
                        amrex::ParallelFor(bx,
                        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
                        {
                            *p = npts;
                            npts++;
                            p++;
                        });
                    }
                }
                cellid_fab.copy(ifab, bx);
                nCells_grid[lev][mfi] = npts;
                nCells_proc += npts;
            }
        }
    }

    }
    

    amrex::Vector<int> nNodes_allprocs(num_procs);
    MPI_Allgather(&nCells_proc, sizeof(int), MPI_CHAR,
                  nNodes_allprocs.data(), sizeof(int), MPI_CHAR,
                  comm_);
    //! hypre.first_row (default 0): the number of the first row. For tests only: with 3000000000 a small grid runs with
    //! the numbers of a grid of billions of cells (needs a hypre with 64-bit global numbers; same results)
    long long first_row = 0;
    {
        amrex::ParmParse pph("hypre");
        pph.query("first_row", first_row);
    }
    //! the total is counted in 64 bits whatever hypre's type is, and must fit into that type
    long long ntotal = 0;
    for (const int n : nNodes_allprocs) ntotal += n;
    const long long largest = static_cast<long long>(std::numeric_limits<CellNumber>::max());
    if (first_row < 0 || first_row + ntotal - 1 > largest)
    {
        amrex::Abort("The pressure system has " + std::to_string(ntotal) + " unknowns"
                     + (first_row != 0 ? " (first row " + std::to_string(first_row) + ")" : std::string())
                     + ". This hypre numbers rows with " + std::to_string(8 * sizeof(CellNumber))
                     + "-bit integers (at most " + std::to_string(largest)
                     + "). Use a hypre built with --enable-mixedint (spack: hypre+mixedint) and compile this code"
                       " against it, or a smaller grid (docs/64-bit-cell-numbers.md).");
    }
    first_row_ = static_cast<CellNumber>(first_row);
    nNodes_world_ = static_cast<CellNumber>(ntotal);

    proc_begin_ = first_row_;
    for (int i = 0; i < myid; ++i)
    {
        proc_begin_ += nNodes_allprocs[i];
    }
    proc_end_ = proc_begin_;

    offset_.resize(nlevels);
    nNodes_lev.resize(nlevels);
    for (int lev = 0; lev < nlevels; lev++)
    {
        amrex::Long n_lev = 0;
        offset_[lev].define(grid[lev], dmap[lev]);

        for (amrex::MFIter mfi(nCells_grid[lev]); mfi.isValid(); ++mfi)
        {
            offset_[lev][mfi] = proc_end_;
            proc_end_ += nCells_grid[lev][mfi];
            n_lev += nCells_grid[lev][mfi];
        }

        amrex::ParallelDescriptor::ReduceLongSum(n_lev);
        nNodes_lev[lev] = static_cast<CellNumber>(n_lev);
    }

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(proc_end_ == proc_begin_+nCells_proc,
                                     "MLTraverseIndex::define: how did this happen?");

    for (int lev = 0; lev < nlevels; lev++)
    {

#ifdef _OPENMP
#pragma omp parallel
#endif
    for (amrex::MFIter mfi(cell_id_[lev],true); mfi.isValid(); ++mfi)
    {
        cell_id_[lev][mfi].plus(offset_[lev][mfi], mfi.tilebox());
    }
    cell_id_[lev].FillBoundary(geom[lev].periodicity());
    
    }
}

std::unique_ptr<CellNumberFab> MLTraverseIndex::getTrIndex(int to_lev, int from_lev)
{
    BL_PROFILE("MLTraverseIndex::getTrIndex()");
    std::unique_ptr<CellNumberFab> tridx;
    int nghost = cell_id_[to_lev].nGrow();
    const amrex::DistributionMapping &dmap = cell_id_[to_lev].DistributionMap();
    //! 'from_lev' is a coarse level
    if (to_lev > from_lev)
    {
        //! boxArray of fine level coarsened
        const amrex::BoxArray &fba = cell_id_[to_lev].boxArray();
        amrex::BoxArray cba(fba);
        cba.coarsen(2);

        //! dmap is same as fine level, thus desired data on each process
        //! as the coarse level covered cells are not the valid cells for 
        //! solution, only desired data is that of ghost cells
        tridx = std::make_unique<CellNumberFab>(cba, dmap, 1, nghost);
        //! ParallelCopy leaves cells without a source untouched: start from 0, so that no index is read from
        //! uninitialised memory (it made results depend on the memory layout)
        tridx->setVal(0);

        //! parallel copy
        tridx->ParallelCopy(cell_id_[from_lev], 0, 0, 1, nghost, nghost);
    }
    //! 'from_lev' is fine
    else
    {
        // const amrex::BoxArray &fba = cell_id_[from_lev].boxArray();      
        //! refine the coarse level box array
        const amrex::BoxArray &cba = cell_id_[to_lev].boxArray();   
        amrex::BoxArray fba(cba);
        fba.refine(2);

        //! construct iMultiFab with refined boxArray of coarse
        //! and dmap with coarse... 
        //! this will ensure that the data at c/f interface is the desired data from fine
        tridx = std::make_unique<CellNumberFab>(fba, dmap, 1, nghost);
        //! cells without a fine source must read 0 (see the comment below): ParallelCopy does not set them
        tridx->setVal(0);

        //! parallel copy
        //! this will copy the data from fine level onto coarse level
        //! as the boxArray is refined coarse level boxArray
        //! it will have more cells than that of fine level ( since grids are nested properly )
        //! the cells which have no corresponding cells on fine level will be filled zero
        tridx->ParallelCopy(cell_id_[from_lev], 0, 0, 1, nghost, nghost);
    }
    return tridx;
}

} // End namespace mycode

