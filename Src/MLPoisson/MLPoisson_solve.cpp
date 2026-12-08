#include <MLPoisson.H>
#include <HypreIJ.H>
//#include <PetscIJ.H>

#include <AMReX_IArrayBox.H>
#include <AMReX_ParmParse.H>

#include <GlobalVariables.H>

#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace mycode
{

namespace
{
    //! traverse index and its coarse/fine copies, kept across solves (poisson.index_cache, default 1). With the fixed
    //! numbering (number_all) the cell numbering depends only on the grids and distribution maps, so the cached
    //! objects equal freshly built ones until a regrid. The grids are kept alive, so their RefIDs cannot be reused.
    struct TrIndexCache
    {
        amrex::Vector<amrex::BoxArray> grids;
        amrex::Vector<amrex::BoxArray::RefID> grid_ids;
        amrex::Vector<amrex::DistributionMapping> dmaps;
        amrex::Vector<int> has_mask;
        int nghost = -1;
        std::unique_ptr<MLTraverseIndex> tri;
        amrex::Vector<std::unique_ptr<amrex::iMultiFab>> crse, fine;   //! getTrIndex(lev, lev - 1), getTrIndex(lev, lev + 1)
        //! c/f ghost stencils (getGhostStencil) of this numbering, per [fine level][fine/coarse row][dir][side], by cell
        std::vector<std::unordered_map<std::uint64_t, Stencil>> gst;
        bool registered = false;
        long builds = 0, reuses = 0;
    };
    TrIndexCache tr_cache;
    //! holds AMReX objects: emptied inside amrex::Finalize (see coarse_wts_cache)
    void clearTrIndexCache()
    {
        tr_cache.crse.clear();
        tr_cache.fine.clear();
        tr_cache.gst.clear();
        tr_cache.tri.reset();
        tr_cache.grids.clear();
        tr_cache.grid_ids.clear();
        tr_cache.dmaps.clear();
        tr_cache.registered = false;
    }

    //! unique 64-bit key of a cell index (|i|, |j|, |k| < 2^20)
    inline std::uint64_t cellKey(const amrex::IntVect &iv)
    {
        constexpr std::int64_t off = std::int64_t(1) << 20;
        return (std::uint64_t(iv[0] + off) << 42) | (std::uint64_t(iv[1] + off) << 21) | std::uint64_t(iv[2] + off);
    }
}

void MLPoisson::addGhostContro
(
    const amrex::IntVect &gcell,            /// the cut cell
    Stencil &st,                            /// st to which wts need to be added
    amrex::Array4<int const> const &cellid, /// the traverse index data
    const amrex::Real &fact,                /// scale factor
    const InterceptData &icpt,              /// intercept data @ cut cell (to get computed wts)
    amrex::Array4<int const> const &mask,   /// PMask
    const amrex::BoxArray& ba,
    const amrex::Box& vbx,                  /// valid box of the current fab (vbx is in ba)
    const amrex::Array4<int const> *cover   /// 1 where ba covers the cell, over vbx grown by stencil_ + 1 (nullptr: use ba.contains)
)
{
    amrex::Box bx(gcell, gcell);
    bx.grow(stencil_);
    //! set the rhs contro from interpolation wts corresponding to cut pts
    for (int i = 0; i < icpt.n_intercepts; i++)
    {
        st.addToSource(-icpt.Interpolation_weights[i] * icpt.P[i] * fact);
    }

    int i = icpt.n_intercepts;
    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit)
    {
        const amrex::IntVect &iv = bit();
        //! vbx.contains is a cheap test that gives the same answer as ba.contains for cells in vbx;
        //! the coverage array gives the same answer as ba.contains for every cell (iv is within stencil_ + 1 of vbx)
        if (mask(iv) == 1 && (cover ? (*cover)(iv) != 0 : (vbx.contains(iv) || ba.contains(iv))))
        {
            st.addToColEntry(cellid(iv), icpt.Interpolation_weights[i] * fact);
            i++;
        }
    }
}

void MLPoisson::solve(amrex::Real Time)
{
    BL_PROFILE("MLPoisson::solve()");

    amrex::Real start_time = amrex::second();

    // check if singular
    // search if any dirichlet bcs present
    auto itplo = std::find(lobc.begin(), lobc.end(), amrex::LinOpBCType::Dirichlet);
    auto itphi = std::find(hibc.begin(), hibc.end(), amrex::LinOpBCType::Dirichlet);
    auto itp_Int = std::find(intbc.begin(), intbc.end(), amrex::LinOpBCType::Dirichlet);

    if (itplo == lobc.end() && itphi == hibc.end() && itp_Int == intbc.end())
        singular_ = true;

    BL_PROFILE_VAR("MLPoisson::solve()_traverseIndex", bl_tridx);
    //! hypre.fixed_numbering (implied by hypre.amg_reuse): number every uncovered cell, so that
    //! the system size and numbering change only at a regrid (non-fluid cells get identity rows
    //! with b = 0, x = 0, which no fluid row references)
    bool number_all = false;
    {
        amrex::ParmParse pph("hypre");
        int fixed = 0, reuse = 1;   //! amg_reuse default 1 (as in HypreIJ)
        pph.query("fixed_numbering", fixed);
        pph.query("amg_reuse", reuse);
        number_all = (fixed != 0) || (reuse != 0);
    }
    //! Pin cell of a singular system given by location (LinearSolver.pin_point): the finest
    //! level whose grid contains the point's cell (so the cell is not covered by a finer level).
    //! Same choice on every rank (BoxArrays are global); only the owner pins.
    if (singular_ && has_pin_point_)
    {
        pin_lev_ = -1;
        for (int lev = static_cast<int>(geom_->size()) - 1; lev >= 0 && pin_lev_ < 0; lev--)
        {
            const amrex::Real *plo = (*geom_)[lev].ProbLo();
            const amrex::Real *pdx = (*geom_)[lev].CellSize();
            amrex::IntVect iv(AMREX_D_DECL(static_cast<int>(std::floor((pin_point_[0] - plo[0]) / pdx[0])),
                                           static_cast<int>(std::floor((pin_point_[1] - plo[1]) / pdx[1])),
                                           static_cast<int>(std::floor((pin_point_[2] - plo[2]) / pdx[2]))));
            if ((*grid_)[lev].contains(iv))
            {
                pin_lev_ = lev;
                pin_iv_ = iv;
            }
        }
        if (pin_lev_ < 0) amrex::Abort("MLPoisson: LinearSolver.pin_point is outside the grids");
    }

    //! F3: without a pin point a singular system is pinned at row 0, which must be a fluid row:
    //! keep the fluid-only numbering then (AMG reuse then rarely applies, but stays correct)
    if (number_all && singular_ && !has_pin_point_)
    {
        static bool warned = false;
        if (!warned)
        {
            amrex::PrintToFile("log") << "MLPoisson: singular system -> hypre.fixed_numbering disabled\n";
            warned = true;
        }
        number_all = false;
    }
    int nlevels = geom_->size();
    static int index_cache = -1;
    static int grid_cover = 1;   //! poisson.grid_cover (default 1): coverage array in the matrix build
    if (index_cache == -1)
    {
        index_cache = 1;
        amrex::ParmParse ppp("poisson");
        ppp.query("index_cache", index_cache);
        ppp.query("grid_cover", grid_cover);
    }
    const int tr_nghost = soln_[0]->nGrow() + 1;
    std::unique_ptr<MLTraverseIndex> tridx_local;
    amrex::Vector<std::unique_ptr<amrex::iMultiFab>> tridx_crse_local, tridx_fine_local;
    MLTraverseIndex *tridx_p = nullptr;
    amrex::Vector<const amrex::iMultiFab *> tridx_crse_p(nlevels, nullptr), tridx_fine_p(nlevels, nullptr);
    if (index_cache && number_all)
    {
        bool valid = tr_cache.tri && tr_cache.nghost == tr_nghost && static_cast<int>(tr_cache.grid_ids.size()) == nlevels;
        for (int lev = 0; valid && lev < nlevels; lev++)
        {
            valid = (tr_cache.grid_ids[lev] == (*grid_)[lev].getRefID()) && (tr_cache.dmaps[lev] == (*dmap_)[lev])
                    && (tr_cache.has_mask[lev] == (mask_[lev] != nullptr ? 1 : 0));
        }
        if (!valid)
        {
            if (!tr_cache.registered)
            {
                amrex::ExecOnFinalize(clearTrIndexCache);
                tr_cache.registered = true;
            }
            tr_cache.tri = std::make_unique<MLTraverseIndex>(*geom_, *grid_, *dmap_, mask_, tr_nghost, number_all);
            tr_cache.crse.clear();
            tr_cache.fine.clear();
            tr_cache.crse.resize(nlevels);
            tr_cache.fine.resize(nlevels);
            tr_cache.gst.assign(static_cast<size_t>(nlevels) * 12, {});
            for (int lev = 0; lev < nlevels; lev++)
            {
                if (lev > 0) tr_cache.crse[lev] = tr_cache.tri->getTrIndex(lev, lev - 1);
                if (lev < nlevels - 1) tr_cache.fine[lev] = tr_cache.tri->getTrIndex(lev, lev + 1);
            }
            tr_cache.grids.assign(grid_->begin(), grid_->end());
            tr_cache.grid_ids.clear();
            for (const auto &g : tr_cache.grids) tr_cache.grid_ids.push_back(g.getRefID());
            tr_cache.dmaps.assign(dmap_->begin(), dmap_->end());
            tr_cache.has_mask.resize(nlevels);
            for (int lev = 0; lev < nlevels; lev++) tr_cache.has_mask[lev] = (mask_[lev] != nullptr ? 1 : 0);
            tr_cache.nghost = tr_nghost;
            tr_cache.builds++;
        }
        else
        {
            tr_cache.reuses++;
        }
        tridx_p = tr_cache.tri.get();
        for (int lev = 0; lev < nlevels; lev++)
        {
            tridx_crse_p[lev] = tr_cache.crse[lev].get();
            tridx_fine_p[lev] = tr_cache.fine[lev].get();
        }
    }
    else
    {
        tridx_local = std::make_unique<MLTraverseIndex>(*geom_, *grid_, *dmap_, mask_, tr_nghost, number_all);
        tridx_p = tridx_local.get();
        tridx_crse_local.resize(nlevels);
        tridx_fine_local.resize(nlevels);
        for (int lev = 0; lev < nlevels; lev++)
        {
            if (lev > 0) tridx_crse_local[lev] = tridx_p->getTrIndex(lev, lev - 1);
            if (lev < nlevels - 1) tridx_fine_local[lev] = tridx_p->getTrIndex(lev, lev + 1);
            tridx_crse_p[lev] = tridx_crse_local[lev].get();
            tridx_fine_p[lev] = tridx_fine_local[lev].get();
        }
    }
    MLTraverseIndex &tridx = *tridx_p;
    global_sys_size = tridx.getWorldSize();
    BL_PROFILE_VAR_STOP(bl_tridx);

    //! c/f ghost stencil: from the cache of this numbering (same numbers as getGhostStencil computes again), else computed.
    //! row_lev = level of the row being assembled (the fine level for a fine row, the coarse level for a coarse row)
    const bool gst_cache = (tridx_p == tr_cache.tri.get());
    auto ghostStencil = [&](int row_lev, int flev, int clev, int dir, int side, const amrex::IntVect &gcell,
                            const amrex::BoxArray &fgrid, const amrex::Box &fdomain,
                            amrex::Array4<int const> const &cell_id_f, amrex::Array4<int const> const &cell_id_c) -> mycode::Stencil
    {
        if (!gst_cache) return getGhostStencil(flev, clev, dir, side, gcell, fgrid, fdomain, cell_id_f, cell_id_c);
        const int ctx = (row_lev == flev) ? 0 : 1;
        auto &m = tr_cache.gst[((flev * 2 + ctx) * 3 + dir) * 2 + side];
        const std::uint64_t key = cellKey(gcell);
        auto it = m.find(key);
        if (it == m.end())
        {
            it = m.emplace(key, getGhostStencil(flev, clev, dir, side, gcell, fgrid, fdomain, cell_id_f, cell_id_c)).first;
        }
        return it->second;
    };

    BL_PROFILE_VAR("MLPoisson::solve()_cfmask", bl_cfmask);
    amrex::Vector<CFMask> cfmask_(nlevels);
    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        cfmask_[ilev].define(ilev, *geom_, *grid_, *dmap_);
        sys_size_lev[ilev] = tridx.getLevSize(ilev);
    }
    BL_PROFILE_VAR_STOP(bl_cfmask);

    BL_PROFILE_VAR("MLPoisson::solve()_createSolver", bl_create);

    if (solver_lib == LinearSolver::linear_solver_lib::HYPRE)
    {
        solver = std::make_unique<HypreIJ>(comm_, geom_, grid_, dmap_, &cfmask_, mask_, &tridx);
        //! F3: no AMG reuse without the fixed numbering (numbering may change between solves)
        if (!number_all)
        {
            static_cast<HypreIJ *>(solver.get())->setAMGReuse(false);
        }
    }
    else
    {
        //solver = std::make_unique<PetscIJ>(comm_, geom_, grid_, dmap_, &cfmask_, mask_, &tridx);
        //if (singular_)
        //{
        //    solver->singularSystem(true);
        //}
    }

    BL_PROFILE_VAR_STOP(bl_create);

    int n_pinned = 0;   //! rows pinned on this rank (singular systems)
    BL_PROFILE_VAR("MLPoisson::solve()_assemble", bl_assemble);
    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        /// setup system and solve
        const amrex::Real *dx      = (*geom_)[ilev].CellSize();
        const amrex::Real *dxinv   = (*geom_)[ilev].InvCellSize();
        const amrex::Box &domain   = (*geom_)[ilev].Domain();
        const amrex::Real *prob_lo = (*geom_)[ilev].ProbLo();
        const amrex::Real *prob_hi = (*geom_)[ilev].ProbHi();

        amrex::Real scale_fact = dx[0] * dx[0];

        //! set values of A, x, b
        {
            amrex::Real E_coeff = dxinv[0] * dxinv[0];
            amrex::Real W_coeff = dxinv[0] * dxinv[0];
            amrex::Real N_coeff = dxinv[1] * dxinv[1];
            amrex::Real S_coeff = dxinv[1] * dxinv[1];
            amrex::Real F_coeff = dxinv[2] * dxinv[2];
            amrex::Real B_coeff = dxinv[2] * dxinv[2];

            // scale both sides of equation by h^2
            E_coeff = 1.0;
            W_coeff = 1.0;
            N_coeff *= scale_fact;
            S_coeff *= scale_fact;
            F_coeff *= scale_fact;
            B_coeff *= scale_fact;
            amrex::Real P_coeff = -(E_coeff + W_coeff + N_coeff + S_coeff + F_coeff + B_coeff);

            amrex::Array4<int const> mask;
            amrex::IArrayBox mask_fab;
            amrex::IArrayBox cover_fab;
            std::vector<std::pair<int, amrex::Box>> cover_isects;

            //! get the index of unknowns on curr, crse and fine level (built above, or cached)
            const amrex::iMultiFab *tridx_crse = tridx_crse_p[ilev];
            const amrex::iMultiFab *tridx_fine = tridx_fine_p[ilev];
            const amrex::iMultiFab &tridx_curr = tridx.getTrIndex(ilev);

            amrex::Array4<int const> cell_id_crse;
            amrex::Array4<int const> cell_id_fine;

            for (amrex::MFIter mfi(*soln_[ilev]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();

                amrex::Array4<amrex::Real> const &phi = soln_[ilev]->array(mfi);
                amrex::Array4<amrex::Real const> const &rhs = rhs_[ilev]->const_array(mfi);
                amrex::Array4<int const> const &cellid = tridx_curr.const_array(mfi);
                amrex::Array4<int const> const &cfmask = cfmask_[ilev].Mask().const_array(mfi);

                if (tridx_crse)
                {
                    cell_id_crse = tridx_crse->const_array(mfi);
                }
                if (tridx_fine)
                {
                    cell_id_fine = tridx_fine->const_array(mfi);
                }

                if (mask_[ilev])
                {
                    mask = mask_[ilev]->const_array(mfi);
                }
                else
                {
                    mask_fab.resize(bx);
                    mask_fab.setVal(1);
                    mask = mask_fab.const_array();
                }

                //! level grid containment: test the current valid box first (cheap);
                //! BoxArray::contains (hashed search) only for cells outside it
                const amrex::BoxArray &ba_lev = (*grid_)[ilev];
                //! poisson.grid_cover: coverage of the box grown by stencil_ + 1 (the farthest cell any lookup of this box's rows
                //! reaches: a face neighbour's +-stencil_ cut-cell stencil) from one intersections call; replaces the
                //! BoxArray::contains calls of in_grid and addGhostContro, same answers (docs/theory_lsq.md)
                const amrex::Array4<int const> *cover_p = nullptr;
                amrex::Array4<int const> cover;
                if (grid_cover)
                {
                    const amrex::Box gbx = amrex::grow(bx, stencil_ + 1);
                    cover_fab.resize(gbx, 1);
                    cover_fab.setVal<amrex::RunOn::Host>(0);
                    ba_lev.intersections(gbx, cover_isects);
                    for (const auto &is : cover_isects) cover_fab.setVal<amrex::RunOn::Host>(1, is.second);
                    cover = cover_fab.const_array();
                    cover_p = &cover;
                }
                auto in_grid = [&](const amrex::IntVect &iv) -> bool
                {
                    return cover_p ? cover(iv) != 0 : (bx.contains(iv) || ba_lev.contains(iv));
                };

                //! intercept data lookup by cell: map cell -> first InterceptData with that cell
                //! (same element std::find_if over the vector returned)
                std::vector<std::unordered_map<std::uint64_t, const InterceptData *>> icpt_map(
                    interfaces ? (*interfaces)[ilev].size() : 0);
                if (interfaces)
                {
                    int s = 0;
                    for (auto &&solid : (*interfaces)[ilev])
                    {
                        const auto &icpt_data = solid->getInterceptData()[mfi];
                        icpt_map[s].reserve(icpt_data.size());
                        for (const auto &idt : icpt_data)
                        {
                            icpt_map[s].emplace(cellKey(idt.cellid_), &idt);
                        }
                        s++;
                    }
                }
                //! add the ghost contribution of cut cell gcell for every interface that has it
                auto add_cut_cell = [&](Stencil &st, const amrex::IntVect &gcell, const amrex::Real &coeff)
                {
                    for (size_t s = 0; s < icpt_map.size(); s++)
                    {
                        auto itr = icpt_map[s].find(cellKey(gcell));
                        if (itr != icpt_map[s].end())
                        {
                            addGhostContro(gcell, st, cellid, coeff, *itr->second, mask, ba_lev, bx, cover_p);
                        }
                    }
                };

                amrex::ParallelFor(bx,
                [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    if (mask(i, j, k) == 1 && cfmask(i,j,k) != CFMask::covered)
                    {
                        amrex::IntVect diag_iv(AMREX_D_DECL(i, j, k));
                        amrex::IntVect bottom_iv(AMREX_D_DECL(i, j - 1, k));
                        amrex::IntVect left_iv(AMREX_D_DECL(i - 1, j, k));
                        amrex::IntVect right_iv(AMREX_D_DECL(i + 1, j, k));
                        amrex::IntVect top_iv(AMREX_D_DECL(i, j + 1, k));
                        amrex::IntVect front_iv(AMREX_D_DECL(i, j, k - 1));
                        amrex::IntVect back_iv(AMREX_D_DECL(i, j, k + 1));
                        
                        int P = cellid(i, j, k);
                        int W = cellid(i - 1, j, k);
                        int S = cellid(i, j - 1, k);
                        int F = cellid(i, j, k - 1);
                        int E = cellid(i + 1, j, k);
                        int N = cellid(i, j + 1, k);
                        int B = cellid(i, j, k + 1);

                        /// create Stencil object
                        /// this is done to simplify setup Matrix row entries when we have cut cell with too many wts
                        Stencil st;
                        st.reserve(7);

                        /// P_coeff
                        st.push_back_colEntry(P, P_coeff);

                        /// scale rhs by h^2
                        st.setSource(rhs(i, j, k) * scale_fact);
                        st.setRowId(P);

                        //! W_coeff
                        {
                            /// W outside domain
                            if (i - 1 < domain.smallEnd(0))
                            {
                                amrex::Real x = prob_lo[0];
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[0](x, y, z, Time);
                                if (lobc[0] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_w = P_p - dx * P_b
                                    st.addToColEntry(P, W_coeff);
                                    st.addToSource(P_b * dx[0] * W_coeff);
                                }
                                else if (lobc[0] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_w = 2*P_b - P_p
                                    st.addToColEntry(P, -W_coeff);
                                    st.addToSource(-2.0 * P_b * W_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc left");
                                }
                            }

                            //! W is out of this level grid
                            //! as i-1 is not out of domain but left cell is outside grid
                            //! => coarse mesh @ left ... lev/lev-1 bndry
                            else if (!in_grid(left_iv))
                            {
                                int dir = 0, side = 0;
                                mycode::Stencil gst = ghostStencil(ilev, ilev, ilev - 1, dir, side, left_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                //! flux on west face = phi_p - phi_g
                                //! => 1/dx^2 * (phi_g)
                                st += gst * W_coeff;
                            }

                            //! W is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(left_iv) == CFMask::covered )
                            {
                                int dir = 0, side = 1;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                hi.shift(dir, -1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face

                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell
                                    phi_g[n] = ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    gcell.shift(dir, -1);                                   
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[0]);

                                //! as coeff corresponding to col P contains -2*W_coeff
                                //! remove W_coeff as W cell is not present
                                st.addToColEntry(P, W_coeff);

                                //! add flux contro of W
                                st += Flux * (-scale_fact / dx[0]);
                            }

                            //! W is cutcell
                            else if (mask(i - 1, j, k) == 2)
                            {
                                //! the intercept data is specific to each interface:
                                //! add the contribution from each interface that has this cut cell
                                add_cut_cell(st, left_iv, W_coeff);
                            }

                            /// W is regular cell
                            else
                            {
                                st.addToColEntry(W, W_coeff);
                            }
                        }

                        //! S coeff
                        {
                            /// S out
                            if (j - 1 < domain.smallEnd(1))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_lo[1];
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[1](x, y, z, Time);
                                if (lobc[1] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_s = P_p - P_b * dy
                                    st.addToColEntry(P, S_coeff);
                                    st.addToSource(P_b * dx[1] * S_coeff);
                                }
                                else if (lobc[1] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_s = 2.0*P_b - P_p
                                    st.addToColEntry(P, -S_coeff);
                                    st.addToSource(-2.0 * P_b * S_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc bottom");
                                }
                            }

                            //! S is out of this level grid
                            //! as j-1 is not out of domain but bottom cell is outside grid
                            //! => coarse mesh @ bottom ... lev/lev-1 bndry
                            else if (!in_grid(bottom_iv))
                            {
                                int dir = 1, side = 0;
                                mycode::Stencil gst = ghostStencil(ilev, ilev, ilev - 1, dir, side, bottom_iv,
                                                                  (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * S_coeff;
                            }

                            //! S is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(bottom_iv) == CFMask::covered)
                            {
                                int dir = 1, side = 1;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                hi.shift(dir, -1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face

                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell
                                    phi_g[n] = ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    //! flux = phi_g - phi_p
                                    //! so subtract controution correspondng to nbr fine cell
                                    gcell.shift(dir, -1);                                   
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[1]);

                                //! as coeff corresponding to col P contains -2*S_coeff
                                //! remove S_coeff as S cell is not present
                                st.addToColEntry(P, S_coeff);

                                //! add flux contro of S
                                st += Flux * (-scale_fact / dx[1]);
                            }

                            //! S is cut cell
                            else if (mask(i, j - 1, k) == 2)
                            {
                                /// find the interceptData corresponding to S
                                add_cut_cell(st, bottom_iv, S_coeff);
                            }

                            //! S is regular cell
                            else
                            {
                                st.addToColEntry(S, S_coeff);
                            }
                        }

                        //! F coeff
                        {
                            /// F out
                            if (k - 1 < domain.smallEnd(2))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_lo[2];
                                amrex::Real P_b = boundary_funcs[2](x, y, z, Time);
                                if (lobc[2] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_s = P_p - P_b * dy
                                    st.addToColEntry(P, F_coeff);
                                    st.addToSource(P_b * dx[2] * F_coeff);
                                }
                                else if (lobc[2] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_s = 2.0*P_b - P_p
                                    st.addToColEntry(P, -F_coeff);
                                    st.addToSource(-2.0 * P_b * F_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG Poisson : invalid bc front");
                                }
                            }

                            //! F is out of this level grid
                            //! as k-1 is not out of domain but front cell is outside grid
                            //! => coarse mesh @ front ... lev/lev-1 bndry
                            else if (!in_grid(front_iv))
                            {
                                int dir = 2, side = 0;
                                mycode::Stencil gst = ghostStencil(ilev, ilev, ilev - 1, dir, side, front_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * F_coeff;
                            }
                        
                            //! F is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(front_iv) == CFMask::covered)
                            {
                                int dir = 2, side = 1;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                hi.shift(dir, -1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face

                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell
                                    phi_g[n] = ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell,
                                                            (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                            cell_id_fine, cellid);

                                    //! flux = phi_g - phi_p
                                    //! so subtract controution correspondng to nbr fine cell
                                    gcell.shift(dir, -1);                                   
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[2]);

                                //! as coeff corresponding to col P contains -2*F_coeff
                                //! remove F_coeff as F cell is not present
                                st.addToColEntry(P, F_coeff);

                                //! add flux contro of S
                                st += Flux * (-scale_fact / dx[2]);
                            }

                            //! F is cutcell
                            else if (mask(i, j, k - 1) == 2)
                            {
                                add_cut_cell(st, front_iv, F_coeff);
                            }

                            //! F is regular cell
                            else
                            {
                                st.addToColEntry(F, F_coeff);
                            }
                        }

                        //! E coeff
                        {
                            // E outside domain
                            if (i + 1 > domain.bigEnd(0))
                            {
                                amrex::Real x = prob_hi[0];
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[3](x, y, z, Time);
                                if (hibc[0] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_E = P_b * dx + P_p
                                    st.addToColEntry(P, E_coeff);
                                    st.addToSource(-P_b * dx[0] * E_coeff);
                                }
                                else if (hibc[0] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_E = 2.0*P_b - P_p
                                    st.addToColEntry(P, -E_coeff);
                                    st.addToSource(-2.0 * P_b * E_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc right");
                                }
                            }
                            
                            //! E is out of this level grid
                            //! as i+1 is not out of domain but right cell is outside grid
                            //! => coarse mesh @ right ... lev/lev-1 bndry
                            else if (!in_grid(right_iv))
                            {
                                int dir = 0, side = 1;
                                mycode::Stencil gst = ghostStencil(ilev, ilev, ilev - 1, dir, side, right_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * E_coeff;
                            }

                            //! E is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(right_iv) == CFMask::covered)
                            {
                                int dir = 0, side = 0;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                lo.shift(dir, 1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face
                            
                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell

                                    phi_g[n] = ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    gcell.shift(dir, 1);
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[0]);
                                
                                //! as coeff corresponding to col P contains -2*E_coeff
                                //! remove E_coeff as E cell is not present
                                st.addToColEntry(P, E_coeff);

                                //! add flux contro of E
                                //! here -ve sign is due to fine face flux 
                                st += Flux * (-scale_fact / dx[0]);
                            }

                            //! E is cut cell
                            else if (mask(i + 1, j, k) == 2)
                            {
                                /// find the interceptData corresponding to E
                                add_cut_cell(st, right_iv, E_coeff);
                            }

                            /// E is regular cell
                            else
                            {
                                st.addToColEntry(E, E_coeff);
                            }
                        }

                        /// N coeff
                        {
                            // N out
                            if (j + 1 > domain.bigEnd(1))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_hi[1];
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[4](x, y, z, Time);
                                if (hibc[1] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_n = P_b * dy + P_p
                                    st.addToColEntry(P, N_coeff);
                                    st.addToSource(-P_b * dx[1] * N_coeff);
                                }
                                else if (hibc[1] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_n = 2.0 * P_b - P_p
                                    st.addToColEntry(P, -N_coeff);
                                    st.addToSource(-2.0 * P_b * N_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc top");
                                }
                            }

                            //! N is out of this level grid
                            //! as j+1 is not out of domain but top cell is outside grid
                            //! => coarse mesh @ top ... lev/lev-1 bndry
                            else if (!in_grid(top_iv))
                            {
                                int dir = 1, side = 1;
                                mycode::Stencil gst = ghostStencil(ilev, ilev, ilev - 1, dir, side, top_iv,
                                                                  (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * N_coeff;  
                            }

                            //! N is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(top_iv) == CFMask::covered)
                            {
                                int dir = 1, side = 0;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                lo.shift(dir, 1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face
                            
                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell

                                    phi_g[n] = ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    gcell.shift(dir, 1);
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[1]);
                                
                                //! as coeff corresponding to col P contains -2*N_coeff
                                //! remove N_coeff as N cell is not present
                                st.addToColEntry(P, N_coeff);

                                //! add flux contro of N
                                st += Flux * (-scale_fact / dx[1]);
                            }

                            //! N is cut cell
                            else if (mask(i, j + 1, k) == 2)
                            {
                                /// find the interceptData corresponding to N
                                add_cut_cell(st, top_iv, N_coeff);
                            }

                            /// N is regular cell
                            else
                            {
                                st.addToColEntry(N, N_coeff);
                            }
                        }

                        /// B_coeff
                        {
                            // B out
                            if (k + 1 > domain.bigEnd(2))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_hi[2];
                                amrex::Real P_b = boundary_funcs[5](x, y, z, Time);
                                if (hibc[2] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_B = P_b * dz + P_p
                                    st.addToColEntry(P, B_coeff);
                                    st.addToSource(-P_b * dx[2] * B_coeff);
                                }
                                else if (hibc[2] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_B = 2.0 * P_b - P_p
                                    st.addToColEntry(P, -B_coeff);
                                    st.addToSource(-2.0 * P_b * B_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG Poisson : invalid bc back");
                                }
                            }

                            //! B is out of this level grid
                            //! as k+1 is not out of domain but back cell is outside grid
                            //! => coarse mesh @ back ... lev/lev-1 bndry
                            else if (!in_grid(back_iv))
                            {
                                int dir = 2, side = 1;
                                mycode::Stencil gst = ghostStencil(ilev, ilev, ilev - 1, dir, side, back_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * B_coeff;
                            }

                            //! B is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(back_iv) == CFMask::covered)
                            {
                                int dir = 2, side = 0;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                lo.shift(dir, 1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face
                                
                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell

                                    phi_g[n] = ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell,
                                                            (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                            cell_id_fine, cellid);

                                    gcell.shift(dir, 1);
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[2]);

                                //! as coeff corresponding to col P contains -2*B_coeff
                                //! remove B_coeff as B cell is not present
                                st.addToColEntry(P, B_coeff);

                                //! add flux contro of N
                                st += Flux * (-scale_fact / dx[2]);
                            }

                            //! B is cutcell
                            else if (mask(i, j, k + 1) == 2)
                            {
                                add_cut_cell(st, back_iv, B_coeff);
                            }
                            
                            /// N is regular cell
                            else
                            {
                                st.addToColEntry(B, B_coeff);
                            }
                        }

                        const bool pin_here = has_pin_point_
                                                  ? (ilev == pin_lev_ && i == pin_iv_[0] && j == pin_iv_[1] && k == pin_iv_[2])
                                                  : (P == 0);
                        if (singular_ && pin_here)
                        {
                            n_pinned++;
                            int row = cellid(i, j, k);
                            amrex::Real b_val = 0.0;
                            amrex::Real x_val = phi(i, j, k);

                            int cols[] = {P};
                            double values[] = {1.0};
                            int nnz = 1;

                            solver->set_A_Val(&nnz, &row, cols, values);
                            solver->set_x_Val(&row, &x_val);
                            solver->set_b_Val(&row, &b_val);
                        }
                        else
                        {
                            int row = cellid(i, j, k);
                            amrex::Real b_val = st.getSource();
                            amrex::Real x_val = phi(i, j, k);

                            const auto &entries = st.getColEntry();

                            //! check inputs for valid values
                            if (hypre_inputs_check)
                            {
                                for (auto &&e : entries)
                                {
                                    const amrex::Real v = e.second;
                                    if (std::isnan(v) || std::isinf(v))
                                    {
                                        ERROR_LOG << "MLPoisson::solve:\ninf/nan in A"
                                                  << "\tlev:" << ilev << "\t"
                                                  << "\tcell:" << diag_iv << "\n";
                                        exit(1);
                                    }
                                }

                                for (auto &&e : entries)
                                {
                                    //! (col indices are ints: they cannot be inf/nan)
                                    const int c = e.first;
                                    if (c < 0)
                                    {
                                        ERROR_LOG << "MLPoisson::solve:\n-ve col index"
                                                  << "\tlev:" << ilev << "\t"
                                                  << "\tcell:" << diag_iv << "\n";
                                        exit(1);
                                    }
                                }

                                if (std::isnan(b_val) || std::isinf(b_val))
                                {
                                    ERROR_LOG << "MLPoisson::solve:\ninf/nan in b"
                                              << "\tlev:" << ilev << "\t"
                                              << "\tcell:" << diag_iv << "\n";
                                    exit(1);
                                }

                                if (std::isnan(x_val) || std::isinf(x_val))
                                {
                                    ERROR_LOG << "MLPoisson::solve:\ninf/nan in x"
                                              << "\tlev:" << ilev << "\t"
                                              << "\tcell:" << diag_iv << "\n";
                                    exit(1);
                                }
                            }

                            solver->set_A_Row(row, entries);
                            solver->set_x_Val(&row, &x_val);
                            solver->set_b_Val(&row, &b_val);
                        }
                    }
                    else if (number_all && cfmask(i, j, k) != CFMask::covered)
                    {
                        //! non-fluid cell (inside the interface / cut cell): decoupled identity row
                        int row = cellid(i, j, k);
                        amrex::Real zero = 0.0;
                        int cols[] = {row};
                        double values[] = {1.0};
                        int nnz = 1;
                        solver->set_A_Val(&nnz, &row, cols, values);
                        solver->set_x_Val(&row, &zero);
                        solver->set_b_Val(&row, &zero);
                    }
                });
            }
        }
    }

    BL_PROFILE_VAR_STOP(bl_assemble);

    if (singular_)
    {
        amrex::ParallelDescriptor::ReduceIntSum(n_pinned);
        if (n_pinned != 1)
        {
            amrex::Abort(has_pin_point_ ? "MLPoisson: the LinearSolver.pin_point cell is not a fluid cell (PMask != 1)"
                                        : "MLPoisson: singular system but no row pinned");
        }
    }

    solver->solve(soln_);
    residue_ = solver->getResidue();
    num_iterations = solver->getNIterations();
    

    amrex::Real stop_time = amrex::second() - start_time;
    const int IOProc = amrex::ParallelDescriptor::IOProcessorNumber();
    amrex::ParallelDescriptor::ReduceRealMax(stop_time,IOProc);

    if (WriteLogNow)
    {
        amrex::PrintToFile("log") << "MLPoisson system size : " << global_sys_size << std::endl;
        amrex::PrintToFile("log") << "MLPoisson solve Time : " << stop_time << std::endl;
    }
}

} // namespace mycode
