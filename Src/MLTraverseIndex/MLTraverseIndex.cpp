#include <MLTraverseIndex.H>
#include <FineCover.H>
#include <KernelTools.H>
#include <ThreadFor.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_Scan.H>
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

    //! Round 3, GPU step 2 (docs/r3-gpu-port.md, section 4.4): mark, count, fill.
    //! mark: 1 where a cell gets a number, 0 where not (in the array that holds the numbers afterwards)
    for (int lev = 0; lev < nlevels; lev++)
    {
        cell_id_[lev].setVal(std::numeric_limits<CellNumber>::lowest());
        const auto id_all = cell_id_[lev].arrays();
        const bool all = (Pmask[lev] == nullptr) || number_all;
        const auto mask_all = all ? amrex::MultiArray4<int const>{} : Pmask[lev]->const_arrays();
        amrex::ParallelFor(cell_id_[lev], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept
        {
            id_all[b](i, j, k) = (all || mask_all[b](i, j, k) == 1) ? 1 : 0;
        });
        if (lev < finest_lev)
        {
            //! not solving on cells covered by fine cells: grid[lev+1].contains(2*(i,j,k)), built from box intersections
            for (amrex::MFIter mfi(cell_id_[lev]); mfi.isValid(); ++mfi)
            {
                amrex::Array4<CellNumber> const &id = cell_id_[lev].array(mfi);
                for (const amrex::Box &cb : fineCoveredBoxes(grid[lev + 1], mfi.validbox()))
                {
                    threadBoxFor(cb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { id(i, j, k) = 0; });
                }
            }
        }
        amrex::Gpu::streamSynchronize();
    }

    //! count: the numbered cells of each slab (some planes of a box; in a GPU build: a box), then of each box
    int nCells_proc = 0; // no of cells per processor
    std::vector<std::vector<Slab>> slabs(nlevels);
    std::vector<std::vector<int>> count(nlevels);
    for (int lev = 0; lev < nlevels; lev++)
    {
        const std::vector<amrex::Box> boxes = validBoxes(cell_id_[lev]);
        const auto &index = cell_id_[lev].IndexArray();
#ifdef AMREX_USE_GPU
        for (int b = 0; b < static_cast<int>(boxes.size()); b++) slabs[lev].push_back({b, boxes[b]});
#else
        slabs[lev] = makeSlabs(boxes);
#endif
        const int ns = static_cast<int>(slabs[lev].size());
        count[lev].assign(ns, 0);
        for (const int g : index) nCells_grid[lev][g] = 0;
#ifdef AMREX_USE_GPU
        for (int s = 0; s < ns; s++)
        {
            const Slab &sl = slabs[lev][s];
            amrex::Array4<CellNumber const> const &id = cell_id_[lev][index[sl.b]].const_array();
            amrex::ReduceOps<amrex::ReduceOpSum> op;
            amrex::ReduceData<int> data(op);
            using T = typename decltype(data)::Type;
            op.eval(sl.bx, data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> T { return {static_cast<int>(id(i, j, k))}; });
            count[lev][s] = amrex::get<0>(data.value(op));
        }
#else
        threadEach(ns, [&](int s)
        {
            const Slab &sl = slabs[lev][s];
            amrex::Array4<CellNumber const> const id = cell_id_[lev][index[sl.b]].const_array();
            CellNumber n = 0;
            amrex::LoopOnCpu(sl.bx, [&](int i, int j, int k) { n += id(i, j, k); });
            count[lev][s] = static_cast<int>(n);
        });
#endif
        for (int s = 0; s < ns; s++) nCells_grid[lev][index[slabs[lev][s].b]] += count[lev][s];
        for (const int g : index) nCells_proc += nCells_grid[lev][g];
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

    //! fill: the numbers, box after box and cell after cell (i fastest). A cell without a number keeps the lowest number
    //! that there is, plus its box's offset
    constexpr CellNumber none = std::numeric_limits<CellNumber>::lowest();
    for (int lev = 0; lev < nlevels; lev++)
    {
        const auto &index = cell_id_[lev].IndexArray();
        const int ns = static_cast<int>(slabs[lev].size());
#ifdef AMREX_USE_GPU
        for (int s = 0; s < ns; s++)
        {
            const amrex::Box bx = slabs[lev][s].bx;
            const int g = index[slabs[lev][s].b];
            const CellNumber offset = offset_[lev][g];
            amrex::Array4<CellNumber> const id = cell_id_[lev][g].array();
            //! the number of marked cells before each cell
            amrex::Gpu::DeviceVector<int> before(bx.numPts());
            int *const before_p = before.data();
            amrex::Scan::PrefixSum<int>(static_cast<int>(bx.numPts()),
                [=] AMREX_GPU_DEVICE(int n) -> int
                {
                    const auto iv = bx.atOffset3d(n);
                    return static_cast<int>(id(iv[0], iv[1], iv[2]));
                },
                [=] AMREX_GPU_DEVICE(int n, int const &x) { before_p[n] = x; },
                amrex::Scan::Type::exclusive, amrex::Scan::noRetSum);
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const amrex::Long n = bx.index(amrex::IntVect(i, j, k));
                id(i, j, k) = (id(i, j, k) == 1) ? offset + before_p[n] : none + offset;
            });
            amrex::Gpu::streamSynchronize();
        }
#else
        std::vector<CellNumber> first(ns);   //! the first number of each slab
        for (int s = 0; s < ns; s++)
        {
            const bool same_box = s > 0 && slabs[lev][s].b == slabs[lev][s - 1].b;
            first[s] = same_box ? first[s - 1] + count[lev][s - 1] : offset_[lev][index[slabs[lev][s].b]];
        }
        threadEach(ns, [&](int s)
        {
            const Slab &sl = slabs[lev][s];
            const CellNumber offset = offset_[lev][index[sl.b]];
            amrex::Array4<CellNumber> const id = cell_id_[lev][index[sl.b]].array();
            CellNumber next = first[s];
            amrex::LoopOnCpu(sl.bx, [&](int i, int j, int k)
            {
                id(i, j, k) = (id(i, j, k) == 1) ? next++ : none + offset;
            });
        });
#endif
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

