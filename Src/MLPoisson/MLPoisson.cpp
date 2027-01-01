#include "MLPoisson.H"
#include <cstdint>
#include <unordered_map>
#include <AMReX_ParmParse.H>
#include <LagrangeInterpolation.H>
#include <ProfileCells.H>
#include <KernelTools.H>
#include <ThreadFor.H>

namespace mycode
{

MLPoisson::MLPoisson
(
    MPI_Comm comm,
    amrex::Vector<amrex::Geometry> *geom,
    amrex::Vector<amrex::BoxArray> *grid,
    amrex::Vector<amrex::DistributionMapping> *dmap,
    amrex::Vector<std::vector<std::unique_ptr<Interface>>>* IF
)
:
comm_(comm),
geom_(geom),
grid_(grid),
dmap_(dmap),
interfaces(IF)
{
    /// read params
    amrex::ParmParse pp("LinearSolver");
    std::string lib = "hypre";
    pp.query("solver_lib", lib);
    if (lib == "HYPRE" || lib == "hypre" || lib == "Hypre")
    {
        solver_lib = LinearSolver::linear_solver_lib::HYPRE;
    }
    else if (lib == "PETSC" || lib == "petsc" || lib == "Petsc")
    {
        solver_lib = LinearSolver::linear_solver_lib::PETSC;
    }

    pp.query("hypre_inputs_check", hypre_inputs_check);
    {
        std::vector<amrex::Real> p;
        if (pp.queryarr("pin_point", p) && static_cast<int>(p.size()) == AMREX_SPACEDIM)
        {
            has_pin_point_ = true;
            for (int d = 0; d < AMREX_SPACEDIM; d++) pin_point_[d] = p[d];
        }
    }

    amrex::ParmParse pp1;
    pp1.get("stencil", stencil_);

    mask_.resize(geom_->size());
    sys_size_lev.resize(geom->size());

    for (int i = 0; i < mask_.size(); i++)
    {
        mask_[i] = nullptr;
    }
}

MLPoisson::~MLPoisson()
{}

const amrex::BoxArray &MLPoisson::coarsenedGrid(const amrex::BoxArray &fgrid)
{
    auto it = coarsened_grid_cache_.find(&fgrid);
    if (it == coarsened_grid_cache_.end())
    {
        amrex::BoxArray cba(fgrid);
        cba.coarsen(2);
        it = coarsened_grid_cache_.emplace(&fgrid, std::move(cba)).first;
    }
    return it->second;
}

//! the quadratic's coarse part at one c/f ghost cell: three lines of three coarse cells each. Line n starts at c[n] and runs
//! in direction d; w[3 n + q] is the weight of its cell q. Plain numbers: no memory of their own to ask for (entry 0061)
struct MLPoisson::CoarseWts
{
    int d;
    amrex::IntVect c[3];
    amrex::Real w[9];
};

//! R1-8: one c/f ghost cell filled by fillBoundaryFine: the ghost cell g and the fine cells a (next to g) and b (next to
//! a) of the quadratic. Round 3, GPU step 2 (docs/r3-gpu-port.md, section 4.2): the coarse part is three lines of three
//! cells each, starting at c[0..2] and running in direction d, with their nine weights w (copied from the weight cache
//! below), so that the list is plain data that a GPU kernel can read
struct MLPoisson::FbfCell
{
    int box;            //!< local number of the box that owns the ghost cell
    int d;
    amrex::IntVect g, a, b;
    amrex::IntVect c[3];
    amrex::Real w[9];
};

namespace
{
    //! cache of the coarse interpolation weights of c/f ghost cells (they depend only on the
    //! grids): per fine level, valid for one fine BoxArray (dropped when the grid changes)
    struct CoarseWtsCache
    {
        //! the cached grid is kept alive (refcounted copy), so its RefID (a pointer) cannot be
        //! reused by a new BoxArray while the entry exists
        amrex::BoxArray grid;
        amrex::BoxArray::RefID grid_id;
        std::unordered_map<std::uint64_t, MLPoisson::CoarseWts> wts;
        long gen = -1;   //! R1-8: changes whenever the weights are dropped (fill lists that point to them are then rebuilt)
    };
    std::map<int, CoarseWtsCache> coarse_wts_cache;
    long coarse_wts_generation = 0;
    //! the weights that getCoarseWts has computed since the last keepNewCoarseWts: [thread][fine level]
    std::vector<std::vector<std::unordered_map<std::uint64_t, MLPoisson::CoarseWts>>> new_coarse_wts;

    //! R1-8: the c/f ghost cells that fillBoundaryFine fills on one fine level, box after box (in MFIter order). Valid
    //! for one fine grid and distribution map and one generation of the weight cache, that is until the next regrid.
    using FbfCell = MLPoisson::FbfCell;
    struct FbfList
    {
        amrex::BoxArray grid, soln_grid;   //! kept alive: their RefIDs cannot be reused
        amrex::BoxArray::RefID grid_id, soln_grid_id;
        amrex::DistributionMapping dm;
        long wts_gen = -1;
        amrex::Gpu::DeviceVector<FbfCell> cells;
    };
    std::map<int, FbfList> fbf_lists;

    //! the caches hold AMReX objects (BoxArray, device memory): they must be emptied inside
    //! amrex::Finalize, before AMReX's memory arenas are destroyed (a static destroyed at
    //! program exit would free into a dead arena)
    bool coarse_wts_cache_registered = false;
    void clearCoarseWtsCache()
    {
        fbf_lists.clear();
        new_coarse_wts.clear();
        coarse_wts_cache.clear();
        coarse_wts_cache_registered = false;
    }

    //! the cache of fine level flev, emptied first if its grid is no longer fgrid
    CoarseWtsCache &coarseWtsCache(int flev, const amrex::BoxArray &fgrid)
    {
        if (!coarse_wts_cache_registered)
        {
            amrex::ExecOnFinalize(clearCoarseWtsCache);
            coarse_wts_cache_registered = true;
        }
        CoarseWtsCache &c = coarse_wts_cache[flev];
        if (!(c.grid_id == fgrid.getRefID()))
        {
            c.wts.clear();
            c.grid = fgrid;
            c.grid_id = fgrid.getRefID();
            c.gen = ++coarse_wts_generation;
        }
        return c;
    }

    inline std::uint64_t cwtsKey(const amrex::IntVect &iv, int dir)
    {
        constexpr std::int64_t off = std::int64_t(1) << 20;
        return ((std::uint64_t(iv[0] + off) << 42) | (std::uint64_t(iv[1] + off) << 21) | std::uint64_t(iv[2] + off)) * 4
               + std::uint64_t(dir);
    }
}

const MLPoisson::CoarseWts &MLPoisson::getCoarseWts
(
    int flev,
    int clev,
    int dir,
    const amrex::IntVect &gcell,
    const amrex::BoxArray &fgrid,
    const amrex::Box &fdomain
)
{
    //! no thread changes the cache here; an entry of these maps keeps its address when its map grows
    const auto &known = coarse_wts_cache.find(flev)->second.wts;
    const std::uint64_t key = cwtsKey(gcell, dir);
    const auto it = known.find(key);
    if (it != known.end()) return it->second;
    auto &own = new_coarse_wts[amrex::OpenMP::get_thread_num()][flev];
    auto jt = own.find(key);
    if (jt == own.end())
    {
        jt = own.emplace(key, computeCoarseWts(flev, clev, dir, gcell, fgrid, fdomain)).first;
    }
    return jt->second;
}

void MLPoisson::prepareCoarseWts()
{
    const int nlevels = static_cast<int>(geom_->size());
    for (int flev = 1; flev < nlevels; flev++)
    {
        coarseWtsCache(flev, (*grid_)[flev]);
        coarsenedGrid((*grid_)[flev]);
    }
    new_coarse_wts.resize(std::max(1, amrex::OpenMP::get_max_threads()));
    for (auto &own : new_coarse_wts) own.resize(nlevels);
}

void MLPoisson::keepNewCoarseWts()
{
    threadEach(static_cast<int>(geom_->size()), [&](int flev)
    {
        for (auto &own : new_coarse_wts)
        {
            if (own[flev].empty()) continue;
            coarse_wts_cache.find(flev)->second.wts.merge(own[flev]);
            own[flev].clear();
        }
    });
}

MLPoisson::CoarseWts MLPoisson::computeCoarseWts
(
    int flev, // fine level
    int clev, // coarse level
    int dir,
    const amrex::IntVect &gcell, // fine ghost cell
    const amrex::BoxArray &fgrid,
    const amrex::Box &fdomain
)
{
    //! get the cells involved in crse wts computation
    amrex::IntVect lo(gcell), hi(gcell), gcell_crse(gcell);
    lo.coarsen(2);
    hi.coarsen(2);
    gcell_crse.coarsen(2);

    for (int i = 0; i < AMREX_SPACEDIM; i++)
    {
        if (i != dir)
        {
            lo.shift(i, -1);
            hi.shift(i, 1);
        }
    }
    amrex::Box crse_bx(lo, hi);

    //! coarse domain
    amrex::Box cdomain(fdomain);
    cdomain.coarsen(2);

    INCFSI_CELL_PROFILE("MLPoisson::computeCoarseWts()");
    //! coarsened fine grid box array (cached: same for every ghost cell of this solve)
    const amrex::BoxArray &fgrid_coarsened = coarsenedGrid(fgrid);
    //! R1-8: every cell tested below lies in crse_bx. The boxes of the coarsened fine grid that touch crse_bx are
    //! found once; a cell of crse_bx is covered exactly when one of them contains it, which is the answer of
    //! fgrid_coarsened.contains without a hashed search (and an allocation) per cell.
    std::vector<std::pair<int, amrex::Box>> near_boxes;
    fgrid_coarsened.intersections(crse_bx, near_boxes);
    auto covered = [&](const amrex::IntVect &iv) -> bool
    {
        for (const auto &nb : near_boxes)
        {
            if (nb.second.contains(iv)) return true;
        }
        return false;
    };

    amrex::Array<amrex::Box, 3> crse_wts_arr_box; // the cells of the three lines
    amrex::Box crse_wts_gcell_box;
    int cross_dir[2], ni = 0;
    for (int i = 0; i < AMREX_SPACEDIM; i++)
    {
        if (i != dir)
        {
            cross_dir[ni] = i;
            ni++;
        }
    }

    //! create 3 boxes depending on the cells covered
    //! there are 20 possible configurations
    //! #   entire box shifted in cross dir in lo/hi side (2 dir and 2 sides => 4 configurations)
    //!     this happens when all cells @ face of crse_bx are covered
    //! #   when 2 consicutive cells @ face of crse_bx are covered ( 2 possible conf for each face => total 8 )
    //! #   when corner cell is covered ( 4 configurations)

    //! # other 4 possiblities are when all cells at 2 faces of crse_bx are covered ( covered cells = 5, L shaped covered region )
    //!   in these cases need to shift the entire box in diagonal direction

    //! first find the number of cells covered
    int ncovered = 0;
    amrex::Vector<amrex::IntVect> covered_cells;
    for (amrex::BoxIterator bit(crse_bx); bit.ok(); ++bit)
    {
        if (covered(bit()) || !cdomain.contains(bit())) //! check if cells are covered or outside domain
        {
            covered_cells.push_back(bit());
            ncovered++;
        }
    }

    //! if there is any covered cell
    int shift_cross_dir = 0; //! the chosen boxes directionality (rows/col of crse box)
    int non_shift_cross_dir = 0;
    int shift_side = 1;
    if (ncovered > 3)
    {
        //! ncovered will be 5 in this case (L shaped covered region)
        //! here we need to shift in both the cross directions
        //! only find if the shift is in +ve or -ve side

        amrex::Array<int, 2> shift_sides;
        //! check the nbr of gcell covered
        for (int i = 0; i < 2; i++)
        {
            amrex::IntVect ivp(gcell_crse), ivm(gcell_crse);
            ivp.shift(cross_dir[i], 1);
            ivm.shift(cross_dir[i], -1);
            if (covered(ivp) || !cdomain.contains(ivp))
            {
                shift_sides[i] = -1;
            }
            else if (covered(ivm) || !cdomain.contains(ivm))
            {
                shift_sides[i] = 1;
            }
        }

        //! crse_wts_gcell_box
        {
            //! as both dir are shifted, regular crse_wts_gcell_box considered in 1st cross direction
            amrex::IntVect lo_iv(gcell_crse), hi_iv(gcell_crse);
            lo_iv.shift(cross_dir[0], -1);
            hi_iv.shift(cross_dir[0], 1);
            crse_wts_gcell_box = amrex::Box(lo_iv, hi_iv);

            //! shift the regular crse_wts_gcell_box in 1st cross dir
            crse_wts_gcell_box.shift(cross_dir[0], shift_sides[0]);
            //! set the non shift dir as dir of crse_wts_gcell_box and shift_cross_dir as other
            non_shift_cross_dir = 0;
            shift_cross_dir = 1;
        }

        //! now shift the regular crse_bx in the two directions by 'shift_sides'
        for (int i = 0; i < 2; i++)
        {
            crse_bx.shift(cross_dir[i], shift_sides[i]);
        }

        //! now get 3 boxes in 2nd cross direction (row or col of boxes)
        for (int i = 0; i < 3; i++)
        {
            crse_wts_arr_box[i] = crse_bx;
            crse_wts_arr_box[i].makeSlab(cross_dir[0], crse_bx.smallEnd(cross_dir[0]) + i);
        }
    }   
    else if (ncovered >= 2)    
    {
        //! check the nbr of gcell covered
        for (int i = 0; i < 2; i++)
        {
            amrex::IntVect ivp(gcell_crse), ivm(gcell_crse);
            ivp.shift(cross_dir[i], 1);
            ivm.shift(cross_dir[i], -1);
            if (covered(ivp) || !cdomain.contains(ivp))
            {
                shift_cross_dir = i;
                shift_side = -1;
                break;
            }
            else if (covered(ivm) || !cdomain.contains(ivm))
            {
                shift_cross_dir = i;
                shift_side = 1;
                break;
            }
        }

        non_shift_cross_dir = (int)(!shift_cross_dir);
        //! crse_wts_gcell_box
        {
            amrex::IntVect lo_iv(gcell_crse), hi_iv(gcell_crse);
            lo_iv.shift(cross_dir[non_shift_cross_dir], -1);
            hi_iv.shift(cross_dir[non_shift_cross_dir], 1);
            crse_wts_gcell_box = amrex::Box(lo_iv, hi_iv);
        }

        amrex::IntVect tmphi(crse_bx.smallEnd());
        tmphi.shift(cross_dir[shift_cross_dir], 2);
        amrex::Box bx(crse_bx.smallEnd(), tmphi); // lower row/col
        crse_wts_arr_box[0] = bx;
        for (int i = 1; i < 3; i++)
        {
            bx.shift(cross_dir[non_shift_cross_dir], 1);
            crse_wts_arr_box[i] = bx;
        }

        //! now shift those boxes which have covered cell
        if (ncovered == 3) //! 4 configs
        {
            //! shift all
            for (int i = 0; i < 3; i++)
                crse_wts_arr_box[i].shift(cross_dir[shift_cross_dir], shift_side);
        }
        else //! 8 configs
        {
            for (int i = 0; i < 3; i++)
            {
                for (auto &&c_cell : covered_cells)
                {
                    if (crse_wts_arr_box[i].contains(c_cell))
                    {
                        crse_wts_arr_box[i].shift(cross_dir[shift_cross_dir], shift_side);
                        break;
                    }
                }
            }
        }
    }
    else //! 4 corners configs + the regular box
    {
        //! assume shift dir 1st cross dir
        shift_cross_dir = 0;
        non_shift_cross_dir = 1;

        //! crse_wts_gcell_box
        {
            amrex::IntVect lo_iv(gcell_crse), hi_iv(gcell_crse);
            lo_iv.shift(cross_dir[non_shift_cross_dir], -1);
            hi_iv.shift(cross_dir[non_shift_cross_dir], 1);
            crse_wts_gcell_box = amrex::Box(lo_iv, hi_iv);
        }

        amrex::IntVect tmphi(crse_bx.smallEnd());
        tmphi.shift(cross_dir[shift_cross_dir], 2);
        amrex::Box bx(crse_bx.smallEnd(), tmphi); // lower row/col
        crse_wts_arr_box[0] = bx;
        for (int i = 1; i < AMREX_SPACEDIM; i++)
        {
            bx.shift(cross_dir[non_shift_cross_dir], 1);
            crse_wts_arr_box[i] = bx;
        }

        if (ncovered == 1) //! 4 corners configs
        {
            //! check the covered cell is at hi/lo in 1sr cross dir
            if (covered_cells[0][cross_dir[shift_cross_dir]] == crse_bx.smallEnd(cross_dir[shift_cross_dir]))
                shift_side = 1;
            else
            {
                shift_side = -1;
            }

            for (int i = 0; i < AMREX_SPACEDIM; i++)
            {
                for (auto &&c_cell : covered_cells)
                {
                    if(crse_wts_arr_box[i].contains(c_cell))
                        crse_wts_arr_box[i].shift(cross_dir[shift_cross_dir], shift_side);
                }
            }
        }
    }

    CoarseWts crse_wts; // The final wts
    crse_wts.d = cross_dir[shift_cross_dir];

    //! ref pt
    const amrex::Real *fprob_lo = (*geom_)[flev].ProbLo();
    const amrex::Real *fdx = (*geom_)[flev].CellSize();

    //! pts in 2 cross dir
    const amrex::Real *cprob_lo = (*geom_)[clev].ProbLo();
    const amrex::Real *cdx = (*geom_)[clev].CellSize();

    //! compute lagrange wts
    //! first compute in non_shift_cross_dir
    amrex::Vector<amrex::Real> L_gcell;
    {
        const amrex::Box &bx = crse_wts_gcell_box;
        int idir = cross_dir[non_shift_cross_dir];

        amrex::Real Xc = fprob_lo[idir] + (gcell[idir] + 0.5) * fdx[idir];
        amrex::Vector<amrex::Real> X(3);
        int count = 0;
        for (int n = bx.smallEnd(idir); n <= bx.bigEnd(idir); n++)
        {
            X[count] = cprob_lo[idir] + (n + 0.5) * cdx[idir];
            count++;
        }
        L_gcell = LagrangeInterpolation(X, Xc);
    }

    //! in shift_cross_dir for 3 boxes
    for (int i = 0; i < 3; i++)
    {
        const amrex::Box &bx = crse_wts_arr_box[i];
        crse_wts.c[i] = bx.smallEnd();

        int idir = cross_dir[shift_cross_dir];
        amrex::Real Xc = fprob_lo[idir] + (gcell[idir] + 0.5) * fdx[idir];

        amrex::Vector<amrex::Real> X(3);
        int count = 0;
        for (int n = bx.smallEnd(idir); n <= bx.bigEnd(idir); n++)
        {
            X[count] = cprob_lo[idir] + (n + 0.5) * cdx[idir];
            count++;
        }

        amrex::Vector<amrex::Real> L = LagrangeInterpolation(X, Xc);

        AMREX_ALWAYS_ASSERT(bx.numPts() == 3 && bx.length(idir) == 3);
        for (int q = 0; q < 3; q++) crse_wts.w[3 * i + q] = L[q] * L_gcell[i];
    }

    return crse_wts;
}

mycode::Stencil MLPoisson::getGhostStencil
(
    int flev, // fine level
    int clev, // coarse level
    int dir,
    int side,                    // lo or hi (i.e. 0 => cell P is at lo face, 1 => at hi face) // side of fine grid
    const amrex::IntVect &gcell, // fine ghost cell
    const amrex::BoxArray &fgrid,
    const amrex::Box &fdomain,
    amrex::Array4<CellNumber const> const &cell_id_f,
    amrex::Array4<CellNumber const> const &cell_id_c
)
{
    INCFSI_CELL_PROFILE("MLPoisson::getGhostStencil()");
    const CoarseWts &cwts = getCoarseWts(flev, clev, dir, gcell, fgrid, fdomain);
    mycode::Stencil st;
    st.reserve(11);   //! nine coarse cells, two fine ones
    for (int ni = 0; ni < 3; ni++)
    {
        amrex::IntVect iv(cwts.c[ni]);
        for (int q = 0; q < 3; q++)
        {
            st.addToColEntry(cell_id_c(iv), (8.0 / 15.0) * cwts.w[3 * ni + q]);
            iv[cwts.d]++;
        }
    }

    amrex::IntVect Pcell(gcell), NbrCell(gcell);

    if (side == 0)
    {
        Pcell.shift(dir, 1);
        NbrCell.shift(dir, 2);
    }
    else
    {
        Pcell.shift(dir, -1);
        NbrCell.shift(dir, -2);
    }

    st.addToColEntry(cell_id_f(Pcell), 10.0 / 15.0);
    st.addToColEntry(cell_id_f(NbrCell), -3.0 / 15.0);

    st.setRowId(cell_id_f(Pcell));
    st.setSource(0.0);
    return st;
}

//! fill the fine level ghost cells using quadratic interpolation
//! this will be required for getting grad of solution
//! as in the projection of velocity
void MLPoisson::fillBoundaryFine()
{
    BL_PROFILE("MLPoisson::fillBoundaryFine()");
    int nlevels = geom_->size();
    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        soln_[ilev]->FillBoundary();
    }

    for (int ilev = 1; ilev < nlevels; ilev++)
    {
        //! need crse solution
        //! boxArray of fine level coarsened
        const amrex::BoxArray &fba = soln_[ilev]->boxArray();
        amrex::BoxArray cba(fba);
        cba.coarsen(2);

        //! dmap is same as fine level, thus desired data on each process
        //! as the coarse level covered cells are not the valid cells for
        //! solution, only desired data is that of ghost cells
        int nghost = soln_[ilev]->nGrow();
        amrex::MultiFab crse_soln(cba, soln_[ilev]->DistributionMap(), 1, nghost);

        //! parallel copy
        crse_soln.ParallelCopy(*soln_[ilev - 1], 0, 0, 1, nghost, nghost);

        //! R1-8: the c/f ghost cells of this level and their weights, listed at the first call after a regrid
        const amrex::Box &domain = (*geom_)[ilev].Domain();
        const auto &cells = fbfCells(ilev, domain);

        const FbfCell *const cells_p = cells.data();
        const auto phif_all = soln_[ilev]->arrays();
        const auto phic_all = crse_soln.const_arrays();

        //! one loop over the ghost cells of all boxes. A ghost cell reads cells inside its own box and coarse cells, and
        //! writes itself: the cells are independent of each other
        threadFor(static_cast<int>(cells.size()), [=] AMREX_GPU_DEVICE(int m) noexcept
        {
            const FbfCell &c = cells_p[m];
            const amrex::Array4<amrex::Real> &phif = phif_all[c.box];
            const amrex::Array4<amrex::Real const> &phic = phic_all[c.box];

            amrex::Real val = 0.0;
            for (int ni = 0; ni < 3; ni++)
            {
                amrex::IntVect iv(c.c[ni]);
                for (int q = 0; q < 3; q++)
                {
                    val += phic(iv) * (8.0 / 15.0) * c.w[3 * ni + q];
                    iv[c.d]++;
                }
            }

            val += (10.0 / 15.0) * phif(c.a) - (3.0 / 15.0) * phif(c.b);
            phif(c.g) = val;
        });
        amrex::Gpu::streamSynchronize();
    }
}

//! R1-8: the c/f ghost cells of fine level ilev that fillBoundaryFine fills. Built by the scan that fillBoundaryFine made
//! at every call before R1-8 (same cells, same order, same weights), then kept until the grid, the distribution map or the
//! weight cache changes. Round 3, GPU step 2: the scan, the missing weights and the list are made by threads.
const amrex::Gpu::DeviceVector<MLPoisson::FbfCell> &MLPoisson::fbfCells(int ilev, const amrex::Box &domain)
{
    FbfList &L = fbf_lists[ilev];
    const amrex::BoxArray &grid = (*grid_)[ilev];
    const amrex::BoxArray &sgrid = soln_[ilev]->boxArray();
    const amrex::DistributionMapping &dm = soln_[ilev]->DistributionMap();
    //! generation of this level's weight cache (0: no weights computed for it, e.g. no c/f ghost cells)
    auto wtsGen = [&]() -> long
    {
        auto cw = coarse_wts_cache.find(ilev);
        return (cw != coarse_wts_cache.end()) ? cw->second.gen : 0;
    };
    const bool valid = L.wts_gen >= 0 && L.grid_id == grid.getRefID() && L.soln_grid_id == sgrid.getRefID() && L.dm == dm
                       && L.wts_gen == wtsGen();
    if (valid) return L.cells;

    BL_PROFILE("MLPoisson::fbfCells()_build");
    const std::vector<amrex::Box> boxes = validBoxes(*soln_[ilev]);
    const int nb = static_cast<int>(boxes.size());

    //! 1. the ghost cells of each face of each box, faces in the order xlo, ylo, zlo, xhi, yhi, zhi: the cells next to the
    //! box, over its extent in the other two directions (outer loop over the higher one), that lie inside the domain and
    //! outside the level's grids (c/f boundary only)
    struct Ghost { amrex::IntVect g; int dir, sign; };
    std::vector<std::vector<Ghost>> found(6 * nb);
    threadEach(6 * nb, [&](int task)
    {
        const amrex::Box &bx = boxes[task / 6];
        const int dir = (task % 6) % 3, sign = (task % 6 < 3) ? -1 : 1;
        const int at = (sign < 0) ? bx.smallEnd(dir) : bx.bigEnd(dir);
        const bool inside = (sign < 0) ? (at > domain.smallEnd(dir)) : (at < domain.bigEnd(dir));
        if (!inside) return;
        amrex::Box layer(bx);
        layer.setRange(dir, at + sign);
        //! the boxes of the level's grid that touch this layer: a ghost cell is in the grid exactly when one of them
        //! contains it (grid.contains without a hashed search per cell)
        std::vector<std::pair<int, amrex::Box>> near_boxes;
        grid.intersections(layer, near_boxes);
        amrex::LoopOnCpu(layer, [&](int i, int j, int k)
        {
            const amrex::IntVect g(i, j, k);
            for (const auto &nb : near_boxes)
            {
                if (nb.second.contains(g)) return;
            }
            found[task].push_back({g, dir, sign});
        });
    });
    std::vector<Ghost> ghosts;
    std::vector<int> box_of;
    for (int task = 0; task < 6 * nb; task++)
    {
        ghosts.insert(ghosts.end(), found[task].begin(), found[task].end());
        box_of.insert(box_of.end(), found[task].size(), task / 6);
    }
    const int n = static_cast<int>(ghosts.size());

    //! 2. their weights: those that the cache lacks are computed by threads and then put into it one by one
    if (n > 0)
    {
        CoarseWtsCache &cache = coarseWtsCache(ilev, grid);
        coarsenedGrid(grid);   //! made before the threads need it
        std::vector<int> missing;
        for (int m = 0; m < n; m++)
        {
            if (cache.wts.find(cwtsKey(ghosts[m].g, ghosts[m].dir)) == cache.wts.end()) missing.push_back(m);
        }
        std::vector<CoarseWts> wts(missing.size());
        cpuFor(static_cast<int>(missing.size()), [&](int q)
        {
            const Ghost &gh = ghosts[missing[q]];
            wts[q] = computeCoarseWts(ilev, ilev - 1, gh.dir, gh.g, grid, domain);
        });
        for (std::size_t q = 0; q < missing.size(); q++)
        {
            const Ghost &gh = ghosts[missing[q]];
            cache.wts.emplace(cwtsKey(gh.g, gh.dir), wts[q]);
        }
    }

    //! 3. the list
    amrex::Gpu::HostVector<FbfCell> list(n);
    cpuFor(n, [&](int m)
    {
        const Ghost &gh = ghosts[m];
        FbfCell c;
        c.box = box_of[m];
        c.g = gh.g;
        c.a = gh.g;
        c.a.shift(gh.dir, -gh.sign);
        c.b = gh.g;
        c.b.shift(gh.dir, -2 * gh.sign);
        const CoarseWts &w = coarse_wts_cache.find(ilev)->second.wts.find(cwtsKey(gh.g, gh.dir))->second;
        c.d = w.d;
        for (int ni = 0; ni < 3; ni++) c.c[ni] = w.c[ni];
        for (int q = 0; q < 9; q++) c.w[q] = w.w[q];
        list[m] = c;
    });
    L.cells.resize(n);
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, list.begin(), list.end(), L.cells.begin());
    amrex::Gpu::streamSynchronize();

    L.grid = grid;
    L.grid_id = grid.getRefID();
    L.soln_grid = sgrid;
    L.soln_grid_id = sgrid.getRefID();
    L.dm = dm;
    L.wts_gen = wtsGen();   //! the weights the list was made from (unchanged during the scan: one grid throughout)
    return L.cells;
}

void MLPoisson::setBoundaryFunc(BoundaryFunc f)
{
    for (size_t i = 0; i < boundary_funcs.size(); i++)
    {
        boundary_funcs[i] = f;
    }
}

void MLPoisson::setBoundaryFunc(int i, BoundaryFunc f)
{
    boundary_funcs[i] = f;
}

} /*End namespace mycode */

