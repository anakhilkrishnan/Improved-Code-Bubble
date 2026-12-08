#include "MLPoisson.H"
#include <cstdint>
#include <unordered_map>
#include <AMReX_ParmParse.H>
#include <LagrangeInterpolation.H>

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
        std::unordered_map<std::uint64_t, amrex::Vector<amrex::FArrayBox>> wts;
    };
    std::map<int, CoarseWtsCache> coarse_wts_cache;

    //! the cache holds AMReX objects (FArrayBox, BoxArray): it must be emptied inside
    //! amrex::Finalize, before AMReX's memory arenas are destroyed (a static destroyed at
    //! program exit would free into a dead arena)
    bool coarse_wts_cache_registered = false;
    void clearCoarseWtsCache() { coarse_wts_cache.clear(); coarse_wts_cache_registered = false; }

    inline std::uint64_t cwtsKey(const amrex::IntVect &iv, int dir)
    {
        constexpr std::int64_t off = std::int64_t(1) << 20;
        return ((std::uint64_t(iv[0] + off) << 42) | (std::uint64_t(iv[1] + off) << 21) | std::uint64_t(iv[2] + off)) * 4
               + std::uint64_t(dir);
    }
}

const amrex::Vector<amrex::FArrayBox> &MLPoisson::getCoarseWts
(
    int flev,
    int clev,
    int dir,
    const amrex::IntVect &gcell,
    const amrex::BoxArray &fgrid,
    const amrex::Box &fdomain
)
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
    }
    const std::uint64_t key = cwtsKey(gcell, dir);
    auto it = c.wts.find(key);
    if (it == c.wts.end())
    {
        it = c.wts.emplace(key, computeCoarseWts(flev, clev, dir, gcell, fgrid, fdomain)).first;
    }
    return it->second;
}

amrex::Vector<amrex::FArrayBox> MLPoisson::computeCoarseWts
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

    BL_PROFILE("MLPoisson::computeCoarseWts()");
    //! coarsened fine grid box array (cached: same for every ghost cell of this solve)
    const amrex::BoxArray &fgrid_coarsened = coarsenedGrid(fgrid);

    amrex::Vector<amrex::FArrayBox> crse_wts_vec; // The final wts
    crse_wts_vec.reserve(3);
    amrex::Array<amrex::Box, 3> crse_wts_arr_box; // box of above FArrayBox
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
        if (fgrid_coarsened.contains(bit()) || !cdomain.contains(bit())) //! check if cells are covered or outside domain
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
            if (fgrid_coarsened.contains(ivp) || !cdomain.contains(ivp))
            {
                shift_sides[i] = -1;
            }
            else if (fgrid_coarsened.contains(ivm) || !cdomain.contains(ivm))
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
            if (fgrid_coarsened.contains(ivp) || !cdomain.contains(ivp))
            {
                shift_cross_dir = i;
                shift_side = -1;
                break;
            }
            else if (fgrid_coarsened.contains(ivm) || !cdomain.contains(ivm))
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

    //! create FArrayBox out of these boxes
    for (int i = 0; i < 3; i++)
    {
        crse_wts_vec.emplace_back(amrex::FArrayBox(crse_wts_arr_box[i]));
    }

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
        const amrex::Box &bx = crse_wts_vec[i].box();
        amrex::Array4<amrex::Real> const &f = crse_wts_vec[i].array();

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

        count = 0;
        for (amrex::BoxIterator bit(bx); bit.ok(); ++bit)
        {
            const amrex::IntVect &iv = bit();
            f(iv) = L[count] * L_gcell[i];
            count++;
        }
    }

    return crse_wts_vec;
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
    amrex::Array4<int const> const &cell_id_f,
    amrex::Array4<int const> const &cell_id_c
)
{
    BL_PROFILE("MLPoisson::getGhostStencil()");
    const amrex::Vector<amrex::FArrayBox> &cwts = getCoarseWts(flev, clev, dir, gcell, fgrid, fdomain);
    mycode::Stencil st;
    for (int ni = 0; ni < 3; ni++)
    {
        auto crse_bx = cwts[ni].box();
        amrex::Array4<amrex::Real const> const &f = cwts[ni].const_array();
        amrex::ParallelFor(crse_bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            st.addToColEntry(cell_id_c(i, j, k), (8.0 / 15.0) * f(i, j, k));
        });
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

        const amrex::Box &domain = (*geom_)[ilev].Domain();
        auto dlo = amrex::lbound(domain);
        auto dhi = amrex::ubound(domain);

        for (amrex::MFIter mfi(*soln_[ilev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &phif = soln_[ilev]->array(mfi);
            amrex::Array4<amrex::Real> const &phic = crse_soln.array(mfi);

            auto lo = amrex::lbound(bx);
            auto hi = amrex::ubound(bx);

            //! xlo
            {
                int i = lo.x;
                int dir = 0;
                for (int k = lo.z; k <= hi.z; k++)
                {
                    for (int j = lo.y; j <= hi.y; j++)
                    {
                        amrex::IntVect gcell(AMREX_D_DECL(i - 1, j, k));
                        //! interpolate at c/f bndry only
                        if (i > dlo.x && !(*grid_)[ilev].contains(gcell))
                        {
                            const amrex::Vector<amrex::FArrayBox> &crse_wts = getCoarseWts(ilev, ilev - 1, dir, gcell, (*grid_)[ilev], domain);

                            amrex::Real val = 0.0;
                            for (int ni = 0; ni < 3; ni++)
                            {
                                auto crse_bx = crse_wts[ni].box();
                                amrex::Array4<amrex::Real const> const &f = crse_wts[ni].const_array();
                                amrex::ParallelFor(crse_bx,
                                                   [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                                                   {
                                                       val += phic(i, j, k) * (8.0 / 15.0) * f(i, j, k);
                                                   });
                            }

                            val += (10.0 / 15.0) * phif(i, j, k) - (3.0 / 15.0) * phif(i + 1, j, k);
                            phif(gcell) = val;
                        }
                    }
                }
            }

            //! ylo
            {
                int j = lo.y;
                int dir = 1;
                for (int k = lo.z; k <= hi.z; k++)
                {
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::IntVect gcell(AMREX_D_DECL(i, j - 1, k));
                        if (j > dlo.y && !(*grid_)[ilev].contains(gcell))
                        {
                            const amrex::Vector<amrex::FArrayBox> &crse_wts = getCoarseWts(ilev, ilev - 1, dir, gcell, (*grid_)[ilev], domain);

                            amrex::Real val = 0.0;
                            for (int ni = 0; ni < 3; ni++)
                            {
                                auto crse_bx = crse_wts[ni].box();
                                amrex::Array4<amrex::Real const> const &f = crse_wts[ni].const_array();
                                amrex::ParallelFor(crse_bx,
                                                   [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                                                   {
                                                       val += phic(i, j, k) * (8.0 / 15.0) * f(i, j, k);
                                                   });
                            }

                            val += (10.0 / 15.0) * phif(i, j, k) - (3.0 / 15.0) * phif(i, j + 1, k);
                            phif(gcell) = val;
                        }
                    }
                }
            }

            //! zlo
            {
                int k = lo.z;
                int dir = 2;
                for (int j = lo.y; j <= hi.y; j++)
                {
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::IntVect gcell(AMREX_D_DECL(i, j, k - 1));
                        if (k > dlo.z && !(*grid_)[ilev].contains(gcell))
                        {
                            const amrex::Vector<amrex::FArrayBox> &crse_wts = getCoarseWts(ilev, ilev - 1, dir, gcell, (*grid_)[ilev], domain);

                            amrex::Real val = 0.0;
                            for (int ni = 0; ni < 3; ni++)
                            {
                                auto crse_bx = crse_wts[ni].box();
                                amrex::Array4<amrex::Real const> const &f = crse_wts[ni].const_array();
                                amrex::ParallelFor(crse_bx,
                                                   [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                                                   {
                                                       val += phic(i, j, k) * (8.0 / 15.0) * f(i, j, k);
                                                   });
                            }

                            val += (10.0 / 15.0) * phif(i, j, k) - (3.0 / 15.0) * phif(i, j, k + 1);
                            phif(gcell) = val;
                        }
                    }
                }
            }

            //! xhi
            {
                int i = hi.x;
                int dir = 0;
                for (int k = lo.z; k <= hi.z; k++)
                {
                    for (int j = lo.y; j <= hi.y; j++)
                    {
                        amrex::IntVect gcell(AMREX_D_DECL(i + 1, j, k));
                        //! interpolate at c/f bndry only
                        if (i < dhi.x && !(*grid_)[ilev].contains(gcell))
                        {
                            const amrex::Vector<amrex::FArrayBox> &crse_wts = getCoarseWts(ilev, ilev - 1, dir, gcell, (*grid_)[ilev], domain);

                            amrex::Real val = 0.0;
                            for (int ni = 0; ni < 3; ni++)
                            {
                                auto crse_bx = crse_wts[ni].box();
                                amrex::Array4<amrex::Real const> const &f = crse_wts[ni].const_array();
                                amrex::ParallelFor(crse_bx,
                                                   [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                                                   {
                                                       val += phic(i, j, k) * (8.0 / 15.0) * f(i, j, k);
                                                   });
                            }

                            val += (10.0 / 15.0) * phif(i, j, k) - (3.0 / 15.0) * phif(i - 1, j, k);
                            phif(gcell) = val;
                        }
                    }
                }
            }

            //! yhi
            {
                int j = hi.y;
                int dir = 1;
                for (int k = lo.z; k <= hi.z; k++)
                {
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::IntVect gcell(AMREX_D_DECL(i, j + 1, k));
                        if (j < dhi.y && !(*grid_)[ilev].contains(gcell))
                        {
                            const amrex::Vector<amrex::FArrayBox> &crse_wts = getCoarseWts(ilev, ilev - 1, dir, gcell, (*grid_)[ilev], domain);

                            amrex::Real val = 0.0;
                            for (int ni = 0; ni < 3; ni++)
                            {
                                auto crse_bx = crse_wts[ni].box();
                                amrex::Array4<amrex::Real const> const &f = crse_wts[ni].const_array();
                                amrex::ParallelFor(crse_bx,
                                                   [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                                                   {
                                                       val += phic(i, j, k) * (8.0 / 15.0) * f(i, j, k);
                                                   });
                            }

                            val += (10.0 / 15.0) * phif(i, j, k) - (3.0 / 15.0) * phif(i, j - 1, k);
                            phif(gcell) = val;
                        }
                    }
                }
            }

            //! zhi
            {
                int k = hi.z;
                int dir = 2;
                for (int j = lo.y; j <= hi.y; j++)
                {
                    for (int i = lo.x; i <= hi.x; i++)
                    {
                        amrex::IntVect gcell(AMREX_D_DECL(i, j, k + 1));
                        if (k < dhi.z && !(*grid_)[ilev].contains(gcell))
                        {
                            const amrex::Vector<amrex::FArrayBox> &crse_wts = getCoarseWts(ilev, ilev - 1, dir, gcell, (*grid_)[ilev], domain);

                            amrex::Real val = 0.0;
                            for (int ni = 0; ni < 3; ni++)
                            {
                                auto crse_bx = crse_wts[ni].box();
                                amrex::Array4<amrex::Real const> const &f = crse_wts[ni].const_array();
                                amrex::ParallelFor(crse_bx,
                                                   [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                                                   {
                                                       val += phic(i, j, k) * (8.0 / 15.0) * f(i, j, k);
                                                   });
                            }

                            val += (10.0 / 15.0) * phif(i, j, k) - (3.0 / 15.0) * phif(i, j, k - 1);
                            phif(gcell) = val;
                        }
                    }
                }
            }
        }
    }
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

