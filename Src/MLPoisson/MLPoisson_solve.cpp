#include <MLPoisson.H>
#include <HypreIJ.H>
//#include <PetscIJ.H>

#include <AMReX_IArrayBox.H>
#include <AMReX_ParmParse.H>

#include <GlobalVariables.H>
#include <AMReX_OpenMP.H>
#include <ThreadFor.H>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <deque>
#include <tuple>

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
        amrex::Vector<std::unique_ptr<CellNumberFab>> crse, fine;   //! getTrIndex(lev, lev - 1), getTrIndex(lev, lev + 1)
        //! c/f ghost stencils (getGhostStencil) of this numbering, per [fine level][fine/coarse row][dir][side], by cell
        std::vector<std::unordered_map<std::uint64_t, Stencil>> gst;
        //! Round 3: per level, 1 once a whole assembly of that level's rows has filled gst (no entry is erased until
        //! the cache is rebuilt): the level's later assemblies look entries up without a lock (section 9.3)
        std::vector<char> gst_complete;
        //! R1-8: the coarse/fine masks of these grids (built at the first solve after the cache is rebuilt)
        amrex::Vector<CFMask> cfmask;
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
        tr_cache.gst_complete.clear();
        tr_cache.cfmask.clear();
        tr_cache.tri.reset();
        tr_cache.grids.clear();
        tr_cache.grid_ids.clear();
        tr_cache.dmaps.clear();
        tr_cache.registered = false;
    }

    //! R1-8: a scratch row of (column, value) entries and a right-hand side, with the arithmetic of mycode::Stencil
    //! (add: add to the entry of the same column, else append; addRow = Stencil::operator+=; divide = operator/).
    //! Used for the faces next to the finer level; its capacity is kept from row to row.
    struct SparseRow
    {
        std::vector<CellNumber> cols;
        std::vector<amrex::Real> vals;
        amrex::Real source = 0.0;

        void assign(const Stencil &st)
        {
            const auto &e = st.getColEntry();
            cols.resize(e.size());
            vals.resize(e.size());
            for (std::size_t q = 0; q < e.size(); q++)
            {
                cols[q] = e[q].first;
                vals[q] = e[q].second;
            }
            source = st.getSource();
        }
        void add(CellNumber col, amrex::Real v)
        {
            for (std::size_t q = 0; q < cols.size(); q++)
            {
                if (cols[q] == col)
                {
                    vals[q] += v;
                    return;
                }
            }
            cols.push_back(col);
            vals.push_back(v);
        }
        void addRow(const SparseRow &r)
        {
            for (std::size_t q = 0; q < r.cols.size(); q++) add(r.cols[q], r.vals[q]);
            source += r.source;
        }
        void divide(amrex::Real d)
        {
            for (auto &v : vals) v /= d;
            source /= d;
        }
    };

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
    IJRowBuffer &row,                       /// the row to which the weights are added
    amrex::Real &source,                    /// the row's right-hand side
    amrex::Array4<CellNumber const> const &cellid, /// the traverse index data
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
    const amrex::Real *const wts = icpt.interpolationWeights();
    //! set the rhs contro from interpolation wts corresponding to cut pts
    for (int i = 0; i < icpt.n_intercepts; i++)
    {
        source += -wts[i] * icpt.P[i] * fact;
    }

    int i = icpt.n_intercepts;
    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit)
    {
        const amrex::IntVect &iv = bit();
        //! vbx.contains is a cheap test that gives the same answer as ba.contains for cells in vbx;
        //! the coverage array gives the same answer as ba.contains for every cell (iv is within stencil_ + 1 of vbx)
        if (mask(iv) == 1 && (cover ? (*cover)(iv) != 0 : (vbx.contains(iv) || ba.contains(iv))))
        {
            row.add(cellid(iv), wts[i] * fact);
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
    amrex::Vector<std::unique_ptr<CellNumberFab>> tridx_crse_local, tridx_fine_local;
    MLTraverseIndex *tridx_p = nullptr;
    amrex::Vector<const CellNumberFab *> tridx_crse_p(nlevels, nullptr), tridx_fine_p(nlevels, nullptr);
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
            tr_cache.gst_complete.assign(static_cast<size_t>(nlevels), 0);
            tr_cache.cfmask.clear();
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

    //! c/f ghost stencil: from the cache of this numbering (same numbers as getGhostStencil computes again), else computed
    //! into gst_scratch. row_lev = level of the row being assembled (the fine level for a fine row, the coarse level for a
    //! coarse row). R1-8: returns a reference, not a copy; it stays valid until the next call, and every caller has used
    //! it by then.
    const bool gst_cache = (tridx_p == tr_cache.tri.get());
    //! Round 3 (docs/r3-openmp.md, section 9.3): the assembly below runs on threads. The cache and getGhostStencil's
    //! coarse-weight cache are filled on first use. A stencil depends only on its arguments, so whichever thread computes
    //! it gets the same numbers. Two ways to reach the cache:
    //! - once a whole assembly of the row's level has filled the cache (gst_complete), no thread inserts during that
    //!   level's assembly, so lookups need no lock. A cell new to the level's rows since then (the fluid mask moved) is
    //!   computed (the coarse-weight cache inside one critical section) into the thread's own list, and added to the
    //!   cache after the level, on one thread;
    //! - otherwise a thread looks up and fills the cache inside one critical section.
    //! Map elements keep their address when a map grows, so references stay valid. Without the cache each thread computes
    //! into its own scratch stencil.
    const int gst_threads = std::max(1, amrex::OpenMP::get_max_threads());
    std::vector<mycode::Stencil> gst_scratch(gst_threads);
    std::vector<std::deque<std::tuple<int, std::uint64_t, mycode::Stencil>>> gst_missed(gst_threads);
    auto ghostStencil = [&](int row_lev, int flev, int clev, int dir, int side, const amrex::IntVect &gcell,
                            const amrex::BoxArray &fgrid, const amrex::Box &fdomain,
                            amrex::Array4<CellNumber const> const &cell_id_f, amrex::Array4<CellNumber const> const &cell_id_c)
        -> const mycode::Stencil &
    {
        const int tid = amrex::OpenMP::get_thread_num();
        if (gst_cache && tr_cache.gst_complete[row_lev])
        {
            const int ctx = (row_lev == flev) ? 0 : 1;
            const int mi = ((flev * 2 + ctx) * 3 + dir) * 2 + side;
            const std::uint64_t key = cellKey(gcell);
            const auto &m = tr_cache.gst[mi];
            auto it = m.find(key);
            if (it != m.end()) return it->second;
            auto &dq = gst_missed[tid];
#ifdef AMREX_USE_OMP
#pragma omp critical(mlpoisson_gst)
#endif
            dq.emplace_back(mi, key, getGhostStencil(flev, clev, dir, side, gcell, fgrid, fdomain, cell_id_f, cell_id_c));
            return std::get<2>(dq.back());
        }
        const mycode::Stencil *res = nullptr;
#ifdef AMREX_USE_OMP
#pragma omp critical(mlpoisson_gst)
#endif
        {
            if (!gst_cache)
            {
                mycode::Stencil &sc = gst_scratch[tid];
                sc = getGhostStencil(flev, clev, dir, side, gcell, fgrid, fdomain, cell_id_f, cell_id_c);
                res = &sc;
            }
            else
            {
                const int ctx = (row_lev == flev) ? 0 : 1;
                auto &m = tr_cache.gst[((flev * 2 + ctx) * 3 + dir) * 2 + side];
                const std::uint64_t key = cellKey(gcell);
                auto it = m.find(key);
                if (it == m.end())
                {
                    it = m.emplace(key, getGhostStencil(flev, clev, dir, side, gcell, fgrid, fdomain, cell_id_f, cell_id_c)).first;
                }
                res = &it->second;
            }
        }
        return *res;
    };
    //! after a level: the stencils computed outside the completed cache go into it (one thread; same values in any order)
    auto flushMissedStencils = [&]()
    {
        for (auto &dq : gst_missed)
        {
            for (auto &t : dq) tr_cache.gst[std::get<0>(t)].emplace(std::get<1>(t), std::move(std::get<2>(t)));
            dq.clear();
        }
    };

    BL_PROFILE_VAR("MLPoisson::solve()_cfmask", bl_cfmask);
    //! R1-8: the coarse/fine masks depend only on the grids and distribution maps. With the cached numbering they are
    //! kept in the cache until the next regrid (the cache is emptied when the grids change), else built for this solve.
    amrex::Vector<CFMask> cfmask_local;
    amrex::Vector<CFMask> *cfmask_p = &cfmask_local;
    if (gst_cache)
    {
        if (static_cast<int>(tr_cache.cfmask.size()) != nlevels)
        {
            tr_cache.cfmask = amrex::Vector<CFMask>(nlevels);   //! (CFMask can be neither copied nor moved)
            for (int ilev = 0; ilev < nlevels; ilev++) tr_cache.cfmask[ilev].define(ilev, *geom_, *grid_, *dmap_);
        }
        cfmask_p = &tr_cache.cfmask;
    }
    else
    {
        cfmask_local = amrex::Vector<CFMask>(nlevels);
        for (int ilev = 0; ilev < nlevels; ilev++) cfmask_local[ilev].define(ilev, *geom_, *grid_, *dmap_);
    }
    amrex::Vector<CFMask> &cfmask_ = *cfmask_p;
    for (int ilev = 0; ilev < nlevels; ilev++)
    {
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

    //! R1-8: the rows go straight into the arrays that are handed to hypre (IJRowBuffer, docs/r1-8-amrex-hypre-guide.md)
    IJRowBuffer *rb_p = solver ? solver->rowBuffer() : nullptr;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rb_p != nullptr, "MLPoisson: the linear solver gives no row buffer (hypre only)");
    IJRowBuffer &rb = *rb_p;

    //! the six faces of a cell, in the order the rows have always been built: W, S, F (low side in x, y, z), then
    //! E, N, B (high side). Face f has direction f % 3 and side f / 3; boundary_funcs[f] is its boundary value.
    static const char *const invalid_bc[6] = {"AMG MLPoisson : invalid bc left", "AMG MLPoisson : invalid bc bottom",
                                              "AMG Poisson : invalid bc front",  "AMG MLPoisson : invalid bc right",
                                              "AMG MLPoisson : invalid bc top",  "AMG Poisson : invalid bc back"};
    //! Three steps (docs/r3-gpu-scan.md, "mark, count, fill"); the rows and their order are those of one loop over all
    //! levels, boxes and cells, for any number of threads:
    //!   mark   find each cell's kind of row. The rows next to a cut cell, a coarse/fine boundary or the domain's
    //!          boundary (row_special) are built here, by each thread in a buffer of its own;
    //!   count  a prefix sum over the slabs (some planes of a box) gives every slab its place in the arrays;
    //!   fill   every slab writes its rows in place. A regular row is seven numbers, known from the cell alone.
    enum : unsigned char { row_none = 0, row_identity, row_regular, row_special };

    //! one box of the assembly: its data, and the kind of row of each cell
    struct AsmBox
    {
        amrex::Box bx, inner;   //! inner: the cells whose six neighbours are all in bx
        amrex::Array4<amrex::Real const> phi, rhs;
        amrex::Array4<CellNumber const> cellid, cell_id_crse, cell_id_fine;
        amrex::Array4<int const> cfmask, mask, cover;
        amrex::IArrayBox mask_fab, cover_fab;
        amrex::BaseFab<unsigned char> kind;
        //! intercept data by cell, for each interface
        std::vector<std::unordered_map<std::uint64_t, const InterceptData *>> icpt_map;
    };
    //! one slab: its box, where its special rows are (thread t's buffer) and where its rows and entries go
    struct AsmSlab
    {
        const AsmBox *a = nullptr;
        amrex::Box bx;
        int lev = 0, t = 0, n_pinned = 0;
        std::size_t special_row = 0, special_entry = 0, nrows = 0, nentries = 0, row = 0, entry = 0;
    };
    const int asm_threads = std::max(1, amrex::OpenMP::get_max_threads());
    std::vector<IJRowBuffer> special(asm_threads);
    for (auto &c : special) c.resetChunk(rb.ilower(), rb.iupper());
    //! scratch rows for the faces covered by the finer level (capacity kept from row to row); one pair per thread
    std::vector<SparseRow> flux_t(asm_threads), phi_g_t(asm_threads);
    std::vector<std::vector<std::unique_ptr<AsmBox>>> asm_boxes(nlevels);
    std::vector<AsmSlab> asm_slabs;
    std::vector<amrex::GpuArray<amrex::Real, 7>> asm_coeff(nlevels);   //! P, then the six faces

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
            //! the coefficient of each face, in face order
            const amrex::Real face_coeff[6] = {W_coeff, S_coeff, F_coeff, E_coeff, N_coeff, B_coeff};

            asm_coeff[ilev] = {P_coeff, W_coeff, S_coeff, F_coeff, E_coeff, N_coeff, B_coeff};

            //! get the index of unknowns on curr, crse and fine level (built above, or cached)
            const CellNumberFab *tridx_crse = tridx_crse_p[ilev];
            const CellNumberFab *tridx_fine = tridx_fine_p[ilev];
            const CellNumberFab &tridx_curr = tridx.getTrIndex(ilev);
            //! level grid containment: test the current valid box first (cheap);
            //! BoxArray::contains (hashed search) only for cells outside it
            const amrex::BoxArray &ba_lev = (*grid_)[ilev];

            //! the level's boxes on this rank
            auto &boxes = asm_boxes[ilev];
            std::vector<amrex::Box> bxs;
            std::vector<std::vector<const std::vector<InterceptData> *>> icpt_lists;
            for (amrex::MFIter mfi(*soln_[ilev]); mfi.isValid(); ++mfi)
            {
                boxes.push_back(std::make_unique<AsmBox>());
                AsmBox &a = *boxes.back();
                a.bx = mfi.validbox();
                a.inner = amrex::grow(a.bx, -1);
                a.phi = soln_[ilev]->const_array(mfi);
                a.rhs = rhs_[ilev]->const_array(mfi);
                a.cellid = tridx_curr.const_array(mfi);
                a.cfmask = cfmask_[ilev].Mask().const_array(mfi);
                if (tridx_crse) a.cell_id_crse = tridx_crse->const_array(mfi);
                if (tridx_fine) a.cell_id_fine = tridx_fine->const_array(mfi);
                if (mask_[ilev]) a.mask = mask_[ilev]->const_array(mfi);
                bxs.push_back(a.bx);
                icpt_lists.emplace_back();
                if (interfaces)
                {
                    for (auto &&solid : (*interfaces)[ilev]) icpt_lists.back().push_back(&solid->getInterceptData()[mfi]);
                }
            }
            threadEach(static_cast<int>(boxes.size()), [&](int n)
            {
                AsmBox &a = *boxes[n];
                a.kind.resize(a.bx, 1);
                if (!mask_[ilev])
                {
                    a.mask_fab.resize(amrex::grow(a.bx, 1), 1);
                    a.mask_fab.setVal<amrex::RunOn::Host>(1);
                    a.mask = a.mask_fab.const_array();
                }
                //! poisson.grid_cover: coverage of the box grown by stencil_ + 1 (the farthest cell any lookup of this box's rows
                //! reaches: a face neighbour's +-stencil_ cut-cell stencil) from one intersections call; replaces the
                //! BoxArray::contains calls of in_grid and addGhostContro, same answers (docs/theory_lsq.md)
                if (grid_cover)
                {
                    const amrex::Box gbx = amrex::grow(a.bx, stencil_ + 1);
                    std::vector<std::pair<int, amrex::Box>> cover_isects;
                    a.cover_fab.resize(gbx, 1);
                    a.cover_fab.setVal<amrex::RunOn::Host>(0);
                    ba_lev.intersections(gbx, cover_isects);
                    for (const auto &is : cover_isects) a.cover_fab.setVal<amrex::RunOn::Host>(1, is.second);
                    a.cover = a.cover_fab.const_array();
                }
                //! intercept data lookup by cell: map cell -> first InterceptData with that cell
                //! (same element std::find_if over the vector returned)
                a.icpt_map.resize(icpt_lists[n].size());
                for (std::size_t s = 0; s < a.icpt_map.size(); s++)
                {
                    a.icpt_map[s].reserve(icpt_lists[n][s]->size());
                    for (const auto &idt : *icpt_lists[n][s]) a.icpt_map[s].emplace(cellKey(idt.cellid_), &idt);
                }
            });
            auto in_grid = [&](const AsmBox &a, const amrex::IntVect &iv) -> bool
            {
                return grid_cover ? a.cover(iv) != 0 : (a.bx.contains(iv) || ba_lev.contains(iv));
            };
            //! is this the pinned row of a singular system?
            auto pin_here = [&](const AsmBox &a, int i, int j, int k) -> bool
            {
                return has_pin_point_ ? (ilev == pin_lev_ && i == pin_iv_[0] && j == pin_iv_[1] && k == pin_iv_[2])
                                      : (a.cellid(i, j, k) == tridx.getFirstRow());
            };

            {
                //! add the ghost contribution of cut cell gcell for every interface that has it
                auto add_cut_cell = [&](const AsmBox &a, IJRowBuffer &rbt, amrex::Real &source, const amrex::IntVect &gcell, const amrex::Real &coeff)
                {
                    for (size_t s = 0; s < a.icpt_map.size(); s++)
                    {
                        auto itr = a.icpt_map[s].find(cellKey(gcell));
                        if (itr != a.icpt_map[s].end())
                        {
                            addGhostContro(gcell, rbt, source, a.cellid, coeff, *itr->second, a.mask, ba_lev, a.bx,
                                           grid_cover ? &a.cover : nullptr);
                        }
                    }
                };

                //! any row of a fluid cell (i, j, k), built in rbt with the scratch rows flux and phi_g; npin counts pinned rows
                auto build_row = [&](const AsmBox &a, IJRowBuffer &rbt, SparseRow &flux, SparseRow &phi_g, int &npin, int i, int j, int k)
                {
                    const auto &mask = a.mask;
                    const auto &cfmask = a.cfmask;
                    const auto &cellid = a.cellid;
                    const auto &cell_id_crse = a.cell_id_crse;
                    const auto &cell_id_fine = a.cell_id_fine;
                    const auto &phi = a.phi;
                    const auto &rhs = a.rhs;
                    {
                        const amrex::IntVect diag_iv(AMREX_D_DECL(i, j, k));
                        const CellNumber P = cellid(i, j, k);

                        //! the row of cell P: its diagonal entry first, then one face after the other. Entries of the
                        //! same column are added up (IJRowBuffer::add), in the order of the faces.
                        rbt.beginRow(P);
                        rbt.push(P, P_coeff);

                        /// scale rhs by h^2
                        amrex::Real source = rhs(i, j, k) * scale_fact;

                        for (int f = 0; f < 6; f++)
                        {
                            const int dir = f % 3;
                            const bool hi_side = (f >= 3);
                            const amrex::Real &coeff = face_coeff[f];
                            amrex::IntVect nb(diag_iv);
                            nb.shift(dir, hi_side ? 1 : -1);

                            //! the neighbour is outside the domain: boundary condition
                            if (hi_side ? (nb[dir] > domain.bigEnd(dir)) : (nb[dir] < domain.smallEnd(dir)))
                            {
                                //! the point on the boundary face
                                amrex::Real xb[AMREX_SPACEDIM];
                                for (int d = 0; d < AMREX_SPACEDIM; d++)
                                {
                                    xb[d] = (d == dir) ? (hi_side ? prob_hi[d] : prob_lo[d])
                                                       : prob_lo[d] + dx[d] * (diag_iv[d] + 0.5);
                                }
                                amrex::Real P_b = boundary_funcs[f](xb[0], xb[1], xb[2], Time);
                                const amrex::LinOpBCType bc = hi_side ? hibc[dir] : lobc[dir];
                                if (bc == amrex::LinOpBCType::Neumann)
                                {
                                    /// low side: P_w = P_p - dx * P_b; high side: P_e = P_p + dx * P_b
                                    rbt.add(P, coeff);
                                    if (hi_side) source += -P_b * dx[dir] * coeff;
                                    else         source += P_b * dx[dir] * coeff;
                                }
                                else if (bc == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_w = 2*P_b - P_p
                                    rbt.add(P, -coeff);
                                    source += -2.0 * P_b * coeff;
                                }
                                else
                                {
                                    amrex::Abort(invalid_bc[f]);
                                }
                            }

                            //! the neighbour is inside the domain but outside this level's grids:
                            //! coarse/fine boundary with level ilev - 1. Its ghost value is a combination
                            //! of coarse and fine cells (getGhostStencil); flux on the face = phi_p - phi_g
                            else if (!in_grid(a, nb))
                            {
                                const mycode::Stencil &gst = ghostStencil(ilev, ilev, ilev - 1, dir, hi_side ? 1 : 0, nb,
                                                                          (*grid_)[ilev], domain, cellid, cell_id_crse);
                                //! (row += gst * coeff)
                                for (const auto &e : gst.getColEntry())
                                {
                                    rbt.add(e.first, e.second * coeff);
                                }
                                source += gst.getSource() * coeff;
                            }

                            //! the neighbour is covered by the finer level: coarse/fine boundary with level ilev + 1.
                            //! The flux on this face is the average of the fluxes on the 4 fine faces.
                            else if (cfmask(nb) == CFMask::covered)
                            {
                                const int side = hi_side ? 0 : 1;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! the 4 fine cells of this coarse cell next to the face; their neighbours across
                                //! the face are fine cells inside nb
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);
                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                if (hi_side) lo.shift(dir, 1);
                                else         hi.shift(dir, -1);
                                amrex::Box ffbox(lo, hi);

                                //! phi_g[n] = ghost stencil of fine cell n minus its fine neighbour (flux = phi_g - phi_nb),
                                //! summed as ((phi_g[0] + phi_g[1]) + phi_g[2]) + phi_g[3]
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit, ++n)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell
                                    const mycode::Stencil &g = ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell,
                                                                            (*grid_)[ilev + 1], (*geom_)[ilev + 1].Domain(),
                                                                            cell_id_fine, cellid);
                                    gcell.shift(dir, hi_side ? 1 : -1);
                                    SparseRow &pg = (n == 0) ? flux : phi_g;
                                    pg.assign(g);
                                    pg.add(cell_id_fine(gcell), -1.0);
                                    if (n > 0) flux.addRow(phi_g);
                                }

                                //! average flux on the face
                                flux.divide(4.0 * dxf[dir]);

                                //! the P entry holds -2 coeff for this direction: remove one coeff, as the
                                //! neighbour cell itself is not used
                                rbt.add(P, coeff);

                                //! add the flux (here the -ve sign is due to the fine face flux)
                                const amrex::Real fm = -scale_fact / dx[dir];
                                for (std::size_t q = 0; q < flux.cols.size(); q++)
                                {
                                    rbt.add(flux.cols[q], flux.vals[q] * fm);
                                }
                                source += flux.source * fm;
                            }

                            //! the neighbour is a cut cell: the intercept data is specific to each interface,
                            //! add the contribution from each interface that has this cut cell
                            else if (mask(nb) == 2)
                            {
                                add_cut_cell(a, rbt, source, nb, coeff);
                            }

                            //! the neighbour is a regular cell
                            else
                            {
                                rbt.add(cellid(nb), coeff);
                            }
                        }

                        if (singular_ && pin_here(a, i, j, k))
                        {
                            //! pinned row: identity, x = its current value, b = 0
                            npin++;
                            rbt.clearRow();
                            rbt.push(P, 1.0);
                            rbt.endRow(phi(i, j, k), 0.0);
                        }
                        else
                        {
                            const amrex::Real b_val = source;
                            const amrex::Real x_val = phi(i, j, k);

                            //! check inputs for valid values
                            if (hypre_inputs_check)
                            {
                                const std::size_t nent = rbt.rowSize();
                                for (std::size_t q = 0; q < nent; q++)
                                {
                                    const amrex::Real v = rbt.rowVals()[q];
                                    if (std::isnan(v) || std::isinf(v))
                                    {
                                        ERROR_LOG << "MLPoisson::solve:\ninf/nan in A"
                                                  << "\tlev:" << ilev << "\t"
                                                  << "\tcell:" << diag_iv << "\n";
                                        amrex::Abort("MLPoisson::solve: inf/nan in A (details in ErrorLog)");
                                    }
                                }

                                for (std::size_t q = 0; q < nent; q++)
                                {
                                    //! (col indices are ints: they cannot be inf/nan)
                                    if (rbt.rowCols()[q] < 0)
                                    {
                                        ERROR_LOG << "MLPoisson::solve:\n-ve col index"
                                                  << "\tlev:" << ilev << "\t"
                                                  << "\tcell:" << diag_iv << "\n";
                                        amrex::Abort("MLPoisson::solve: negative column index (details in ErrorLog)");
                                    }
                                }

                                if (std::isnan(b_val) || std::isinf(b_val))
                                {
                                    ERROR_LOG << "MLPoisson::solve:\ninf/nan in b"
                                              << "\tlev:" << ilev << "\t"
                                              << "\tcell:" << diag_iv << "\n";
                                    amrex::Abort("MLPoisson::solve: inf/nan in b (details in ErrorLog)");
                                }

                                if (std::isnan(x_val) || std::isinf(x_val))
                                {
                                    ERROR_LOG << "MLPoisson::solve:\ninf/nan in x"
                                              << "\tlev:" << ilev << "\t"
                                              << "\tcell:" << diag_iv << "\n";
                                    amrex::Abort("MLPoisson::solve: inf/nan in x (details in ErrorLog)");
                                }
                            }

                            rbt.endRow(x_val, b_val);
                        }
                    }
                };

                //! the kind of row of a cell of box a, as a function (i, j, k) that holds copies of the array descriptors
                auto row_kind_of = [&](const AsmBox &a)
                {
                    const auto mask = a.mask;
                    const auto cfmask = a.cfmask;
                    const auto cellid = a.cellid;
                    const auto phi = a.phi;
                    const auto rhs = a.rhs;
                    const amrex::Box inner = a.inner;
                    const bool numbered = number_all, check = hypre_inputs_check, pin = singular_, coeff_ok = std::isfinite(P_coeff);
                    return [=, &a, &in_grid, &pin_here, &domain](int i, int j, int k) -> unsigned char
                    {
                        if (cfmask(i, j, k) == CFMask::covered) return row_none;
                        //! non-fluid cell (inside the interface / cut cell): decoupled identity row, x = 0, b = 0
                        if (mask(i, j, k) != 1) return numbered ? row_identity : row_none;
                        if (pin && pin_here(a, i, j, k)) return row_special;
                        //! next to the box's surface: is the neighbour in the domain and on this level's grids?
                        if (!inner.contains(i, j, k))
                        {
                            for (int f = 0; f < 6; f++)
                            {
                                amrex::IntVect nb(AMREX_D_DECL(i, j, k));
                                nb.shift(f % 3, f >= 3 ? 1 : -1);
                                if (!a.bx.contains(nb) && !(domain.contains(nb) && in_grid(a, nb))) return row_special;
                            }
                        }
                        const auto other = [&](int ii, int jj, int kk) -> bool
                        {
                            return mask(ii, jj, kk) == 2 || cfmask(ii, jj, kk) == CFMask::covered || cellid(ii, jj, kk) < 0;
                        };
                        if (other(i - 1, j, k) || other(i + 1, j, k) || other(i, j - 1, k) || other(i, j + 1, k) ||
                            other(i, j, k - 1) || other(i, j, k + 1)) return row_special;
                        //! a value that hypre must not get: build_row finds it, reports it and stops (hypre_inputs_check)
                        if (check && !(coeff_ok && cellid(i, j, k) >= 0 && std::isfinite(rhs(i, j, k) * scale_fact) &&
                                       std::isfinite(phi(i, j, k)))) return row_special;
                        return row_regular;
                    };
                };

                //! mark, and build the special rows
                const std::vector<Slab> slabs = makeSlabs(bxs);
                const std::size_t s0 = asm_slabs.size();
                asm_slabs.resize(s0 + slabs.size());
                threadEach(static_cast<int>(slabs.size()), [&](int n)
                {
                    AsmSlab &sl = asm_slabs[s0 + n];
                    const AsmBox &a = *boxes[slabs[n].b];
                    const int t = amrex::OpenMP::get_thread_num();
                    IJRowBuffer &sp = special[t];
                    sl.a = &a;
                    sl.bx = slabs[n].bx;
                    sl.lev = ilev;
                    sl.t = t;
                    sl.special_row = sp.nRows();
                    sl.special_entry = sp.nEntries();
                    std::size_t nr = 0, ne = 0;
                    const amrex::Array4<unsigned char> kind = boxes[slabs[n].b]->kind.array();
                    const auto row_kind = row_kind_of(a);
                    amrex::LoopOnCpu(sl.bx, [&](int i, int j, int k)
                    {
                        const unsigned char kd = row_kind(i, j, k);
                        kind(i, j, k) = kd;
                        if (kd == row_special) build_row(a, sp, flux_t[t], phi_g_t[t], sl.n_pinned, i, j, k);
                        nr += (kd != row_none);
                        ne += (kd == row_regular) ? 7 : (kd == row_identity) ? 1 : 0;
                    });
                    sl.nrows = nr;
                    sl.nentries = ne + (sp.nEntries() - sl.special_entry);
                });
                flushMissedStencils();
            }
        }
        //! every c/f ghost stencil this level's rows need is now in the cache
        if (gst_cache) tr_cache.gst_complete[ilev] = 1;
    }

    //! count: every slab's place in the arrays
    std::size_t nrows = 0, nentries = 0;
    for (AsmSlab &sl : asm_slabs)
    {
        sl.row = nrows;
        sl.entry = nentries;
        nrows += sl.nrows;
        nentries += sl.nentries;
        n_pinned += sl.n_pinned;
    }
    rb.allocate(nrows, nentries);

    //! fill: every slab writes its rows
    const IJRowView rows = rb.view();
    threadEach(static_cast<int>(asm_slabs.size()), [&](int n)
    {
        const AsmSlab &sl = asm_slabs[n];
        const auto cellid = sl.a->cellid;
        const auto phi = sl.a->phi;
        const auto rhs = sl.a->rhs;
        const amrex::Array4<unsigned char const> kind = sl.a->kind.const_array();
        const amrex::GpuArray<amrex::Real, 7> coeff = asm_coeff[sl.lev];
        const amrex::Real scale_fact = (*geom_)[sl.lev].CellSize(0) * (*geom_)[sl.lev].CellSize(0);
        const IJRowBuffer &sp = special[sl.t];
        std::size_t r = sl.row, e = sl.entry, rc = sl.special_row, ec = sl.special_entry;
        amrex::LoopOnCpu(sl.bx, [&](int i, int j, int k)
        {
            switch (kind(i, j, k))
            {
                case row_regular:
                {
                    //! the diagonal, then the faces in their order: W, S, F, E, N, B
                    const CellNumber col[7] = {cellid(i, j, k), cellid(i - 1, j, k), cellid(i, j - 1, k), cellid(i, j, k - 1),
                                               cellid(i + 1, j, k), cellid(i, j + 1, k), cellid(i, j, k + 1)};
                    for (int q = 0; q < 7; q++)
                    {
                        rows.cols[e + q] = col[q];
                        rows.vals[e + q] = coeff[q];
                    }
                    //! right-hand side scaled by h^2
                    rows.setRow(r, e, col[0], 7, phi(i, j, k), rhs(i, j, k) * scale_fact);
                    e += 7;
                    r++;
                    break;
                }
                case row_identity:
                    rows.cols[e] = cellid(i, j, k);
                    rows.vals[e] = 1.0;
                    rows.setRow(r, e, cellid(i, j, k), 1, 0.0, 0.0);
                    e++;
                    r++;
                    break;
                case row_special:
                {
                    const HYPRE_Int ne = sp.copyRow(rc, ec, rows, r, e);
                    rc++;
                    ec += ne;
                    e += ne;
                    r++;
                    break;
                }
                default: break;
            }
        });
        AMREX_ASSERT(r == sl.row + sl.nrows && e == sl.entry + sl.nentries);
    });
    asm_slabs.clear();
    asm_boxes.clear();
    special.clear();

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
