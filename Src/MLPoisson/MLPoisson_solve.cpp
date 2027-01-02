#include <MLPoisson.H>
#include <HypreIJ.H>
//#include <PetscIJ.H>

#include <AMReX_IArrayBox.H>
#include <AMReX_ParmParse.H>

#include <GlobalVariables.H>
#include <AMReX_OpenMP.H>
#include <ThreadFor.H>
#include <HostDevice.H>
#include <DeviceRows.H>
#include <SpecialRows.H>
#include <BoundaryTable.H>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace mycode
{

namespace
{
    //! the arrays that depend on the grids only, for the loops of the assembly that run on the CPU: the fields themselves in
    //! a CPU build, copies in CPU memory in a GPU build (HostDevice.H)
    struct GridViews
    {
        std::vector<HostCopy<CellNumberFab::fab_type>> cellid, crse, fine;
        std::vector<HostCopy<amrex::IArrayBox>> cfmask;
#ifdef AMREX_USE_GPU
        //! where the level's grids cover the cells of a box and the cells around it that a row can reach, for kernels
        std::vector<amrex::iMultiFab> cover;
        //! the faces at a coarse/fine boundary with what they add to their rows (SpecialRows.H), and the boundary functions'
        //! values at the domain's faces
        std::vector<FaceStencils> faces;
        std::vector<BoundaryTable> bvalues;
        //! a mask of ones for a level without a mask
        std::vector<amrex::iMultiFab> fluid;
        //! for the CPU: the mask of the latest solve, and per box the arrays that AsmBox needs (a CPU build makes them in
        //! each solve and gives the memory back)
        std::vector<HostCopy<amrex::IArrayBox>> mask;
        struct HostBox { amrex::IArrayBox cover{cpuArena()}, ones{cpuArena()}; };
        std::vector<std::vector<std::unique_ptr<HostBox>>> box;
#endif
        void clear() { *this = GridViews(); }
    };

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
        //! R1-8: the coarse/fine masks of these grids (built at the first solve after the cache is rebuilt)
        amrex::Vector<CFMask> cfmask;
        GridViews views;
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
        tr_cache.cfmask.clear();
        tr_cache.views.clear();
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

    //! flux := the average flux through a face between coarse cell iv of level ilev and the finer level: over the 4 fine
    //! faces, the ghost stencil of the fine cell next to it minus the fine neighbour across it. stencil(side, gcell): the
    //! ghost stencil of fine cell gcell; id_fine: the fine cells' numbers; dxf: the fine cell size in direction dir
    template <typename F>
    void fineFaceFlux(const amrex::IntVect &iv, int dir, bool hi_side, SparseRow &flux, SparseRow &phi_g,
                      F const &stencil, const amrex::Array4<CellNumber const> &id_fine, amrex::Real dxf)
    {
        const int side = hi_side ? 0 : 1;
        //! the 4 fine cells of this coarse cell next to the face; their neighbours across the face are fine cells inside the
        //! coarse neighbour
        amrex::Box fbox(iv, iv);
        fbox.refine(2);
        amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
        if (hi_side) lo.shift(dir, 1);
        else         hi.shift(dir, -1);
        const amrex::Box ffbox(lo, hi);

        //! phi_g[n] = ghost stencil of fine cell n minus its fine neighbour (flux = phi_g - phi_nb),
        //! summed as ((phi_g[0] + phi_g[1]) + phi_g[2]) + phi_g[3]
        int n = 0;
        for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit, ++n)
        {
            amrex::IntVect gcell = bit(); // fine ghost cell
            const mycode::Stencil &g = stencil(side, gcell);
            gcell.shift(dir, hi_side ? 1 : -1);
            SparseRow &pg = (n == 0) ? flux : phi_g;
            pg.assign(g);
            pg.add(id_fine(gcell), -1.0);
            if (n > 0) flux.addRow(phi_g);
        }

        //! average flux on the face
        flux.divide(4.0 * dxf);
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

#ifdef AMREX_USE_GPU
//! lists[lev][s]: the cut cells of interface s with their pressure fits, or nullptr if it has none there. False if some cut
//! cell has no fit in flat arrays of the present geometry (ghost.cut_fit_cache other than 3, say)
bool MLPoisson::cutFitsForKernels(std::vector<std::vector<CutFits *>> &lists)
{
    const int nlevels = static_cast<int>(geom_->size());
    lists.assign(nlevels, {});
    if (!interfaces) return true;
    for (int lev = 0; lev < nlevels; lev++)
    {
        auto &level = (*interfaces)[lev];
        for (std::size_t s = 0; s < level.size(); s++)
        {
            std::size_t total = 0;
            const InterceptData *first = nullptr;
            for (amrex::MFIter mfi(*soln_[lev]); mfi.isValid(); ++mfi)
            {
                const auto &icpt = level[s]->getInterceptData()[mfi];
                if (!first && !icpt.empty()) first = icpt.data();
                total += icpt.size();
            }
            lists[lev].push_back(nullptr);
            if (total == 0) continue;
            if (!cut_fits_ || static_cast<int>(cut_fits_->size()) <= lev || (*cut_fits_)[lev].size() <= s) return false;
            CutFits &F = (*cut_fits_)[lev][s];
            if (!F.with_p || F.rec.size() != total || F.rec[0] != first || first->poly == 0) return false;
            for (const int q : F.direct)
                if (F.rec[q]->Interpolation_weights.size() < static_cast<std::size_t>(F.cell[q].m + F.cell[q].N)) return false;
            lists[lev].back() = &F;
        }
    }
    return true;
}

//! the cut cells' pressure weights in CPU memory, for the rows that the CPU makes
void MLPoisson::weightsToHost()
{
    if (!cut_fits_) return;
    for (auto &level : *cut_fits_)
    {
        for (CutFits &F : level)
        {
            if (!F.with_p || F.w_on_host || F.rec.empty()) continue;
            F.w.toHost(F.w_host);
            for (std::size_t q = 0; q < F.rec.size(); q++)
                if (F.cell[q].ok) F.rec[q]->poly_w = F.w_host.data() + F.cell[q].w0;
            F.w_on_host = true;
        }
    }
}

//! what the kernels of SpecialRows.H read, brought to the GPU; then the rows. False: see makeSpecialRows
bool MLPoisson::specialRowsByKernels(DeviceRows &rb, std::vector<std::vector<RowKind>> const &kinds,
                                     std::vector<amrex::GpuArray<amrex::Real, 7>> const &coeff, std::vector<FaceStencils> const &faces,
                                     std::vector<BoundaryTable> &bvalues, std::vector<std::vector<CutFits *>> const &cuts,
                                     amrex::Real Time, int &n_pinned)
{
    const int nlevels = static_cast<int>(kinds.size());
    bvalues.resize(nlevels);
    Mirrored<SpecialLevel> level;
    level.renew(nlevels);
    std::vector<Mirrored<SpecialBox>> box(nlevels);
    std::vector<Mirrored<CutView>> cut(nlevels);
    for (int lev = 0; lev < nlevels; lev++)
    {
        SpecialLevel &L = level[lev];
        L.coeff = coeff[lev];
        L.dx = (*geom_)[lev].CellSizeArray();
        L.r = stencil_;
        bool periodic_or_other = false;
        for (int f = 0; f < 6; f++)
        {
            const amrex::LinOpBCType bc = (f >= 3) ? hibc[f % 3] : lobc[f % 3];
            L.value_given[f] = (bc == amrex::LinOpBCType::Dirichlet) ? 1 : 0;
            periodic_or_other = periodic_or_other || (bc != amrex::LinOpBCType::Dirichlet && bc != amrex::LinOpBCType::Neumann);
        }
        if (periodic_or_other) return false;   //! (the CPU's code names the face)

        //! the boundary functions at the centres of the domain's faces, called once per point and solve
        bvalues[lev].clear();
        bvalues[lev].update(*soln_[lev], (*geom_)[lev], boundary_funcs, Time, 0, true);
        box[lev].renew(kinds[lev].size());
        for (std::size_t b = 0; b < kinds[lev].size(); b++)
        {
            box[lev][b].kd = kinds[lev][b];
            for (int f = 0; f < 6; f++) box[lev][b].g[f] = bvalues[lev].values(static_cast<int>(b), f);
        }
        box[lev].upload();
        L.box = box[lev].device();

        const FaceStencils &F = faces[lev];
        L.fbegin = F.begin.device();
        L.fkey = F.key.device();
        L.fst = F.st.device();
        L.fcols = F.cols.device();
        L.fvals = F.vals.device();

        std::vector<CutView> views;
        for (CutFits *C : cuts[lev])
        {
            if (!C) continue;
            //! today's interface pressures, and the weights of the cells with a direct fit, which the CPU has computed
            cpuFor(static_cast<int>(C->rec.size()), [&](int q)
            {
                for (int i = 0; i < C->cell[q].m; i++) C->P[static_cast<std::size_t>(cutfit::MAXC) * q + i] = C->rec[q]->P[i];
            });
            C->P.upload();
            directWeights(*C);
            views.push_back(CutView{C->cell.device(), C->begin.device(), C->w.device(), C->P.device()});
        }
        cut[lev].renew(views.size());
        std::copy(views.begin(), views.end(), cut[lev].host());
        cut[lev].upload();
        L.n_if = static_cast<int>(views.size());
        L.cut = cut[lev].device();
    }
    level.upload();
    const bool good = makeSpecialRows(rb, level.device());
    n_pinned = 0;
    if (singular_)
    {
        Pinned<SpecialCell> cells;
        rb.specialToHost(cells);
        for (const SpecialCell &c : cells) n_pinned += SpecialLevel::pinned(kinds[c.level][c.box], c) ? 1 : 0;
    }
    return good;
}

//! the pressure weights of the cells with a direct fit, put where the kernels find those of the others
void MLPoisson::directWeights(CutFits &F)
{
    const int n = static_cast<int>(F.direct.size());
    if (n == 0) return;
    Mirrored<Piece> piece;
    Mirrored<double> w;
    piece.renew(n);
    amrex::Long total = 0;
    for (int d = 0; d < n; d++)
    {
        const CutFitCell &c = F.cell[F.direct[d]];
        piece[d] = Piece{total, c.w0, c.m + c.N};
        total += piece[d].n;
    }
    w.renew(total);
    for (int d = 0; d < n; d++)
    {
        const std::vector<amrex::Real> &from = F.rec[F.direct[d]]->Interpolation_weights;
        std::copy(from.begin(), from.begin() + piece[d].n, w.host() + piece[d].from);
    }
    piece.upload();
    w.upload();
    scatterPieces(n, piece.device(), w.device(), F.w.deviceForWriting());
    amrex::Gpu::streamSynchronize();
}

//! poisson.special_rows = 2: the same rows made by kernels (a) and by the CPU (b)
void MLPoisson::compareRows(DeviceRows &a, DeviceRows &b)
{
    IJRowBuffer ha, hb;
    ha.reset(b.firstRow(), b.firstRow() + b.nRows() - 1);
    hb.reset(b.firstRow(), b.firstRow() + b.nRows() - 1);
    a.toHost(ha);
    b.toHost(hb);
    long size = 0, cols = 0, differ = 0;
    amrex::Real largest = 0.0, rhs = 0.0;
    std::size_t ea = 0, eb = 0;
    for (HYPRE_Int r = 0; r < hb.nRows(); r++)
    {
        const HYPRE_Int na = ha.ncols()[r], nb = hb.ncols()[r];
        if (na != nb) size++;
        else
        {
            for (HYPRE_Int q = 0; q < na; q++)
            {
                if (ha.cols()[ea + q] != hb.cols()[eb + q]) cols++;
                const amrex::Real d = std::abs(ha.vals()[ea + q] - hb.vals()[eb + q]);
                if (d > 0.0) differ++;
                largest = std::max(largest, d);
            }
        }
        rhs = std::max(rhs, std::abs(ha.bvals()[r] - hb.bvals()[r]) / (1.0e-300 + std::max(std::abs(ha.bvals()[r]), std::abs(hb.bvals()[r]))));
        ea += na;
        eb += nb;
    }
    amrex::ParallelDescriptor::ReduceLongSum({size, cols, differ});
    amrex::ParallelDescriptor::ReduceRealMax({largest, rhs});
    amrex::Print() << "poisson.special_rows = 2: " << a.nSpecial() << " special rows on rank 0; rows of another length: " << size
                   << ", other columns: " << cols << ", values that differ: " << differ << ", by at most " << largest
                   << "; right-hand sides by at most " << rhs << " of their size\n";
}
#endif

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
            tr_cache.cfmask.clear();
            tr_cache.views.clear();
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
    //! Round 3 (docs/r3-openmp.md, section 9.3): the assembly below runs on threads, without locks. While a level is being
    //! assembled, no thread changes the cache. A stencil that it lacks (all of them after a regrid, later those of cells
    //! that the moving interface has uncovered) is computed into a list of the thread's own, and the lists join the cache
    //! after the level (keepNewStencils). The coarse weights behind the stencils are kept in the same way (getCoarseWts).
    //! A stencil depends only on its arguments, so it does not matter which thread computes it. Entries of these maps keep
    //! their address when a map grows, so references stay valid.
    const int gst_threads = std::max(1, amrex::OpenMP::get_max_threads());
    const int gst_maps = gst_cache ? static_cast<int>(tr_cache.gst.size()) : 0;
    std::vector<std::vector<std::unordered_map<std::uint64_t, mycode::Stencil>>> gst_new(gst_threads);
    for (auto &own : gst_new) own.resize(gst_maps);
    //! without the cache: each thread's latest stencil
    std::vector<mycode::Stencil> gst_scratch(gst_threads);
    prepareCoarseWts();
    auto ghostStencil = [&](int row_lev, int flev, int clev, int dir, int side, const amrex::IntVect &gcell,
                            const amrex::BoxArray &fgrid, const amrex::Box &fdomain,
                            amrex::Array4<CellNumber const> const &cell_id_f, amrex::Array4<CellNumber const> const &cell_id_c)
        -> const mycode::Stencil &
    {
        const int tid = amrex::OpenMP::get_thread_num();
        if (!gst_cache)
        {
            gst_scratch[tid] = getGhostStencil(flev, clev, dir, side, gcell, fgrid, fdomain, cell_id_f, cell_id_c);
            return gst_scratch[tid];
        }
        const int ctx = (row_lev == flev) ? 0 : 1;
        const int mi = ((flev * 2 + ctx) * 3 + dir) * 2 + side;
        const std::uint64_t key = cellKey(gcell);
        const auto &known = tr_cache.gst[mi];
        const auto it = known.find(key);
        if (it != known.end()) return it->second;
        auto &own = gst_new[tid][mi];
        auto jt = own.find(key);
        if (jt == own.end())
        {
            jt = own.emplace(key, getGhostStencil(flev, clev, dir, side, gcell, fgrid, fdomain, cell_id_f, cell_id_c)).first;
        }
        return jt->second;
    };
    //! after a level: the threads' new stencils and weights go into the caches (moved, not copied), each map by one thread
    auto keepNewStencils = [&]()
    {
        threadEach(gst_maps, [&](int mi)
        {
            std::size_t n = 0;
            for (const auto &own : gst_new) n += own[mi].size();
            if (n == 0) return;
            auto &known = tr_cache.gst[mi];
            known.reserve(known.size() + n);
            for (auto &own : gst_new)
            {
                known.merge(own[mi]);
                own[mi].clear();
            }
        });
        keepNewCoarseWts();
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
    GridViews views_local;
    GridViews &views = gst_cache ? tr_cache.views : views_local;
    if (views.cellid.empty())
    {
        views.cellid.resize(nlevels);
        views.crse.resize(nlevels);
        views.fine.resize(nlevels);
        views.cfmask.resize(nlevels);
        for (int ilev = 0; ilev < nlevels; ilev++)
        {
            views.cellid[ilev].update(tridx.getTrIndex(ilev));
            if (tridx_crse_p[ilev]) views.crse[ilev].update(*tridx_crse_p[ilev]);
            if (tridx_fine_p[ilev]) views.fine[ilev].update(*tridx_fine_p[ilev]);
            views.cfmask[ilev].update(cfmask_[ilev].Mask());
#ifdef AMREX_USE_GPU
            views.cover.emplace_back((*grid_)[ilev], (*dmap_)[ilev], 1, stencil_ + 1);
            views.cover[ilev].setVal(0);
            views.cover[ilev].setVal(1, 0, 1, 0);
            views.cover[ilev].FillBoundary();   //! (not periodic: as BoxArray::contains)
#endif
        }
#ifdef AMREX_USE_GPU
        views.fluid.resize(nlevels);
        views.mask.resize(nlevels);
        views.box.resize(nlevels);
#endif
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

    //! R1-8: the rows go straight into the arrays that are handed to hypre (IJRowBuffer, docs/r1-8-amrex-hypre-guide.md);
    //! in a GPU build into the same arrays in GPU memory (DeviceRows.H, docs/r3-gpu-port.md, section 8)
#ifdef AMREX_USE_GPU
    DeviceRows *rb_p = solver ? solver->deviceRows() : nullptr;
#else
    IJRowBuffer *rb_p = solver ? solver->rowBuffer() : nullptr;
#endif
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rb_p != nullptr, "MLPoisson: the linear solver gives no row buffer (hypre only)");
    auto &rb = *rb_p;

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
    //! In a GPU build "mark" and "fill" are kernels and the prefix sum runs over the rows; the special rows, which need the
    //! interface's records, are built by the CPU's threads as above and then put in place (DeviceRows.H).

    //! one box of the assembly: its data, and the kind of row of each cell (RowKind)
    struct AsmBox
    {
        amrex::Box bx, inner;   //! inner: the cells whose six neighbours are all in bx
        amrex::Array4<amrex::Real const> phi, rhs;
        amrex::Array4<CellNumber const> cellid, cell_id_crse, cell_id_fine;
        amrex::Array4<int const> cfmask, mask, cover;
        amrex::IArrayBox mask_fab, cover_fab;   //! (a GPU build: GridViews::HostBox)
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
#ifdef AMREX_USE_GPU
    //! (a GPU build keeps these from solve to solve: with the few ranks of a GPU run they are large, and the system would
    //! hand the memory out page by page each time)
    static std::vector<IJRowBuffer> special;
    special.resize(asm_threads);
#else
    std::vector<IJRowBuffer> special(asm_threads);
#endif
    for (auto &c : special) c.resetChunk(tridx.getProcBegin(), tridx.getProcEnd() - 1);
    //! scratch rows for the faces covered by the finer level (capacity kept from row to row); one pair per thread
    std::vector<SparseRow> flux_t(asm_threads), phi_g_t(asm_threads);
    std::vector<std::vector<std::unique_ptr<AsmBox>>> asm_boxes(nlevels);
    std::vector<AsmSlab> asm_slabs;
    std::vector<amrex::GpuArray<amrex::Real, 7>> asm_coeff(nlevels);   //! P, then the six faces W, S, F, E, N, B
    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        const amrex::Real *dxinv = (*geom_)[ilev].InvCellSize();
        const amrex::Real scale_fact = (*geom_)[ilev].CellSize()[0] * (*geom_)[ilev].CellSize()[0];
        // scale both sides of equation by h^2
        const amrex::Real E_coeff = 1.0, W_coeff = 1.0;
        const amrex::Real N_coeff = dxinv[1] * dxinv[1] * scale_fact, S_coeff = N_coeff;
        const amrex::Real F_coeff = dxinv[2] * dxinv[2] * scale_fact, B_coeff = F_coeff;
        const amrex::Real P_coeff = -(E_coeff + W_coeff + N_coeff + S_coeff + F_coeff + B_coeff);
        asm_coeff[ilev] = {P_coeff, W_coeff, S_coeff, F_coeff, E_coeff, N_coeff, B_coeff};
    }
    //! what the kind of a cell's row depends on, for the cells of box bx; the arrays are still to be set
    auto row_kind_on = [&](int ilev, const amrex::Box &bx) -> RowKind
    {
        RowKind kd;
        kd.bx = bx;
        kd.inner = amrex::grow(bx, -1);
        kd.domain = (*geom_)[ilev].Domain();
        kd.scale = (*geom_)[ilev].CellSize()[0] * (*geom_)[ilev].CellSize()[0];
        kd.numbered = number_all;
        kd.check = hypre_inputs_check;
        kd.coeff_ok = std::isfinite(asm_coeff[ilev][0]);
        kd.pin = singular_ && (!has_pin_point_ || ilev == pin_lev_);
        kd.pin_at_point = has_pin_point_;
        kd.pin_iv = pin_iv_;
        kd.pin_row = tridx.getFirstRow();
        return kd;
    };
#ifdef AMREX_USE_GPU
    //! the cells that need a special row, level after level, and what the threads make of them: n rows, in thread t's buffer
    Pinned<SpecialCell> special_cells;
    struct SpecialRun { int t = 0, n = 0; std::size_t row = 0, entry = 0, nentries = 0; };
    std::vector<SpecialRun> special_runs;
#endif

#ifdef AMREX_USE_GPU
    //! The special rows as kernels (SpecialRows.H), if everything that they need is there: the numbering of the cells is
    //! kept (poisson.index_cache), and the cut cells have their fits in flat arrays (ghost.cut_fit_cache = 3). Otherwise the
    //! CPU makes them, as in a CPU build. poisson.special_rows: 1 (default) kernels; 0 the CPU; 2 both, and the largest
    //! difference goes to the log (the CPU's rows are then used)
    static int special_rows = -1;
    if (special_rows == -1)
    {
        special_rows = 1;
        amrex::ParmParse ppp("poisson");
        ppp.query("special_rows", special_rows);
    }
    std::vector<std::vector<CutFits *>> cut_lists;
    const bool rows_by_kernels = special_rows != 0 && gst_cache && cutFitsForKernels(cut_lists);
    //! the coarse/fine faces of every level with what they add to their cells' rows: the arithmetic of build_row below
    auto makeFaceStencils = [&]()
    {
        BL_PROFILE("MLPoisson::faceStencils()_build");
        views.faces.resize(nlevels);
        for (int ilev = 0; ilev < nlevels; ilev++)
        {
            const amrex::Real *dx = (*geom_)[ilev].CellSize();
            const amrex::Real scale_fact = dx[0] * dx[0];
            const amrex::Box &domain = (*geom_)[ilev].Domain();
            const bool has_crse = tridx_crse_p[ilev] != nullptr, has_fine = tridx_fine_p[ilev] != nullptr;
            const std::vector<amrex::Box> bxs = validBoxes(*soln_[ilev]);
            std::vector<amrex::IArrayBox> cover(bxs.size());
            threadEach(static_cast<int>(bxs.size()), [&](int b)
            {
                const amrex::Box gbx = amrex::grow(bxs[b], 1);
                cover[b] = amrex::IArrayBox(gbx, 1, cpuArena());
                cover[b].setVal<amrex::RunOn::Host>(0);
                std::vector<std::pair<int, amrex::Box>> isects;
                (*grid_)[ilev].intersections(gbx, isects);
                for (const auto &is : isects) cover[b].setVal<amrex::RunOn::Host>(1, is.second);
            });
            //! each slab's faces, in the order of the loop
            struct Part
            {
                std::vector<amrex::Long> key;
                std::vector<FaceStencil> st;
                std::vector<CellNumber> cols;
                std::vector<amrex::Real> vals;
            };
            const std::vector<Slab> slabs = makeSlabs(bxs);
            std::vector<Part> parts(slabs.size());
            threadEach(static_cast<int>(slabs.size()), [&](int m)
            {
                const int b = slabs[m].b, t = amrex::OpenMP::get_thread_num();
                Part &p = parts[m];
                SparseRow &flux = flux_t[t], &phi_g = phi_g_t[t];
                const auto in_grid = cover[b].const_array();
                const auto cfmask = views.cfmask[ilev].const_array(b);
                const auto cellid = views.cellid[ilev].const_array(b);
                const auto id_crse = has_crse ? views.crse[ilev].const_array(b) : amrex::Array4<CellNumber const>();
                const auto id_fine = has_fine ? views.fine[ilev].const_array(b) : amrex::Array4<CellNumber const>();
                amrex::LoopOnCpu(slabs[m].bx, [&](int i, int j, int k)
                {
                    if (cfmask(i, j, k) == CFMask::covered) return;
                    const amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                    for (int f = 0; f < 6; f++)
                    {
                        const amrex::IntVect nb = SpecialLevel::neighbour(iv, f);
                        const int dir = f % 3;
                        const bool hi_side = (f >= 3);
                        const amrex::Real coeff = asm_coeff[ilev][1 + f];
                        if (!domain.contains(nb)) continue;
                        FaceStencil st{static_cast<amrex::Long>(p.cols.size()), 0, 0, 0.0};
                        if (in_grid(nb) == 0)
                        {
                            const mycode::Stencil &gst = ghostStencil(ilev, ilev, ilev - 1, dir, hi_side ? 1 : 0, nb, (*grid_)[ilev], domain, cellid, id_crse);
                            for (const auto &e : gst.getColEntry())
                            {
                                p.cols.push_back(e.first);
                                p.vals.push_back(e.second * coeff);
                            }
                            st.source = gst.getSource() * coeff;
                        }
                        else if (cfmask(nb) == CFMask::covered)
                        {
                            fineFaceFlux(iv, dir, hi_side, flux, phi_g, [&](int side, const amrex::IntVect &gcell) -> const mycode::Stencil &
                            {
                                return ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell, (*grid_)[ilev + 1], (*geom_)[ilev + 1].Domain(), id_fine, cellid);
                            }, id_fine, (*geom_)[ilev + 1].CellSize()[dir]);
                            const amrex::Real fm = -scale_fact / dx[dir];
                            for (std::size_t q = 0; q < flux.cols.size(); q++)
                            {
                                p.cols.push_back(flux.cols[q]);
                                p.vals.push_back(flux.vals[q] * fm);
                            }
                            st.source = flux.source * fm;
                            st.fine = 1;
                        }
                        else continue;
                        st.n = static_cast<int>(static_cast<amrex::Long>(p.cols.size()) - st.at);
                        p.key.push_back(FaceStencils::keyOf(bxs[b], iv, f));
                        p.st.push_back(st);
                    }
                });
            });
            keepNewStencils();
            //! in one piece
            FaceStencils &F = views.faces[ilev];
            std::vector<std::size_t> face0(parts.size() + 1, 0), entry0(parts.size() + 1, 0);
            F.begin.renew(bxs.size() + 1);
            std::fill(F.begin.host(), F.begin.host() + bxs.size() + 1, 0);
            for (std::size_t m = 0; m < parts.size(); m++)
            {
                face0[m + 1] = face0[m] + parts[m].key.size();
                entry0[m + 1] = entry0[m] + parts[m].cols.size();
                F.begin[slabs[m].b + 1] += static_cast<int>(parts[m].key.size());
            }
            for (std::size_t b = 0; b < bxs.size(); b++) F.begin[b + 1] += F.begin[b];
            F.key.renew(face0.back());
            F.st.renew(face0.back());
            F.cols.renew(entry0.back());
            F.vals.renew(entry0.back());
            threadEach(static_cast<int>(parts.size()), [&](int m)
            {
                const Part &p = parts[m];
                std::copy(p.key.begin(), p.key.end(), F.key.host() + face0[m]);
                for (std::size_t q = 0; q < p.st.size(); q++)
                {
                    F.st[face0[m] + q] = p.st[q];
                    F.st[face0[m] + q].at += static_cast<amrex::Long>(entry0[m]);
                }
                std::copy(p.cols.begin(), p.cols.end(), F.cols.host() + entry0[m]);
                std::copy(p.vals.begin(), p.vals.end(), F.vals.host() + entry0[m]);
            });
            F.upload();
        }
        amrex::Gpu::streamSynchronize();
    };
#endif

    int n_pinned = 0;   //! rows pinned on this rank (singular systems)
    BL_PROFILE_VAR("MLPoisson::solve()_assemble", bl_assemble);
#ifdef AMREX_USE_GPU
    std::vector<std::vector<RowKind>> all_kinds;   //! per level and box
    {
        //! mark: kernels, on the fields themselves
        BL_PROFILE("MLPoisson::solve()_mark");
        all_kinds.resize(nlevels);
        for (int ilev = 0; ilev < nlevels; ilev++)
        {
            amrex::iMultiFab &fluid = views.fluid[ilev];
            if (!mask_[ilev] && fluid.empty())
            {
                fluid.define((*grid_)[ilev], (*dmap_)[ilev], 1, 1);
                fluid.setVal(1);
            }
            std::vector<RowKind> &kinds = all_kinds[ilev];
            for (amrex::MFIter mfi(*soln_[ilev]); mfi.isValid(); ++mfi)
            {
                RowKind kd = row_kind_on(ilev, mfi.validbox());
                kd.mask = (mask_[ilev] ? *mask_[ilev] : fluid).const_array(mfi);
                kd.cfmask = cfmask_[ilev].Mask().const_array(mfi);
                kd.cover = views.cover[ilev].const_array(mfi);
                kd.cellid = tridx.getTrIndex(ilev).const_array(mfi);
                kd.phi = soln_[ilev]->const_array(mfi);
                kd.rhs = rhs_[ilev]->const_array(mfi);
                kinds.push_back(kd);
            }
            rb.addLevel(*soln_[ilev], kinds, asm_coeff[ilev]);
        }
        rb.mark();
    }
    bool rows_done = false;
    if (rows_by_kernels)
    {
        if (views.faces.empty()) makeFaceStencils();
        BL_PROFILE("MLPoisson::solve()_special");
        rows_done = specialRowsByKernels(rb, all_kinds, asm_coeff, views.faces, views.bvalues, cut_lists, Time, n_pinned);
        //! (not done: hypre must not get one of the values. The CPU, below, finds the cell and writes the message)
    }
    DeviceRows by_kernels;
    if (rows_done && special_rows == 2)
    {
        by_kernels = rb;
        rows_done = false;
        n_pinned = 0;
    }
    const int nlevels_cpu = rows_done ? 0 : nlevels;   //! levels whose special rows the CPU makes
    if (!rows_done)
    {
        BL_PROFILE("MLPoisson::solve()_copyMask");
        rb.specialToHost(special_cells);
        weightsToHost();
        for (int ilev = 0; ilev < nlevels; ilev++)
            if (mask_[ilev]) views.mask[ilev].update(*mask_[ilev]);
    }
#else
    const int nlevels_cpu = nlevels;
#endif
    for (int ilev = 0; ilev < nlevels_cpu; ilev++)
    {
        /// setup system and solve
        const amrex::Real *dx      = (*geom_)[ilev].CellSize();
        const amrex::Box &domain   = (*geom_)[ilev].Domain();
        const amrex::Real *prob_lo = (*geom_)[ilev].ProbLo();
        const amrex::Real *prob_hi = (*geom_)[ilev].ProbHi();

        amrex::Real scale_fact = dx[0] * dx[0];

        //! set values of A, x, b
        {
            const amrex::Real P_coeff = asm_coeff[ilev][0];
            //! the coefficient of each face, in face order
            const amrex::Real *const face_coeff = asm_coeff[ilev].data() + 1;

            //! get the index of unknowns on curr, crse and fine level (built above, or cached)
            const bool has_crse = tridx_crse_p[ilev] != nullptr, has_fine = tridx_fine_p[ilev] != nullptr;
#ifdef AMREX_USE_GPU
            const HostCopy<amrex::IArrayBox> &mask_view = views.mask[ilev];
            auto &host_box = views.box[ilev];
            const bool new_boxes = static_cast<int>(host_box.size()) != soln_[ilev]->local_size();   //! the first solve on these grids
            if (new_boxes)
            {
                host_box.clear();
                for (int n = 0; n < soln_[ilev]->local_size(); n++) host_box.push_back(std::make_unique<GridViews::HostBox>());
            }
#else
            HostCopy<amrex::IArrayBox> mask_view;
            if (mask_[ilev]) mask_view.update(*mask_[ilev]);
#endif
            //! level grid containment: test the current valid box first (cheap);
            //! BoxArray::contains (hashed search) only for cells outside it
            const amrex::BoxArray &ba_lev = (*grid_)[ilev];

            //! the level's boxes on this rank
            auto &boxes = asm_boxes[ilev];
            std::vector<amrex::Box> bxs;
            std::vector<std::vector<const std::vector<InterceptData> *>> icpt_lists;
            for (amrex::MFIter mfi(*soln_[ilev]); mfi.isValid(); ++mfi)
            {
                const int li = mfi.LocalIndex();
                boxes.push_back(std::make_unique<AsmBox>());
                AsmBox &a = *boxes.back();
                a.bx = mfi.validbox();
                a.inner = amrex::grow(a.bx, -1);
                a.phi = soln_[ilev]->const_array(mfi);
                a.rhs = rhs_[ilev]->const_array(mfi);
                a.cellid = views.cellid[ilev].const_array(li);
                a.cfmask = views.cfmask[ilev].const_array(li);
                if (has_crse) a.cell_id_crse = views.crse[ilev].const_array(li);
                if (has_fine) a.cell_id_fine = views.fine[ilev].const_array(li);
                if (mask_[ilev]) a.mask = mask_view.const_array(li);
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
#ifdef AMREX_USE_GPU
                amrex::IArrayBox &mask_fab = host_box[n]->ones, &cover_fab = host_box[n]->cover;
                const bool make = new_boxes;
#else
                a.kind.resize(a.bx, 1);
                amrex::IArrayBox &mask_fab = a.mask_fab, &cover_fab = a.cover_fab;
                const bool make = true;
#endif
                if (!mask_[ilev])
                {
                    if (!mask_fab.isAllocated())
                    {
                        mask_fab.resize(amrex::grow(a.bx, 1), 1);
                        mask_fab.setVal<amrex::RunOn::Host>(1);
                    }
                    a.mask = mask_fab.const_array();
                }
                //! poisson.grid_cover: coverage of the box grown by stencil_ + 1 (the farthest cell any lookup of this box's rows
                //! reaches: a face neighbour's +-stencil_ cut-cell stencil) from one intersections call; replaces the
                //! BoxArray::contains calls of in_grid and addGhostContro, same answers (docs/theory_lsq.md). (RowKind reads it in
                //! any case; with poisson.grid_cover = 0 the other two do not)
                if (make)
                {
                    const amrex::Box gbx = amrex::grow(a.bx, stencil_ + 1);
                    std::vector<std::pair<int, amrex::Box>> cover_isects;
                    cover_fab.resize(gbx, 1);
                    cover_fab.setVal<amrex::RunOn::Host>(0);
                    ba_lev.intersections(gbx, cover_isects);
                    for (const auto &is : cover_isects) cover_fab.setVal<amrex::RunOn::Host>(1, is.second);
                }
                a.cover = cover_fab.const_array();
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
                //! x_val: the cell's value of the solution; rhs_val: of the right-hand side
                auto build_row = [&](const AsmBox &a, IJRowBuffer &rbt, SparseRow &flux, SparseRow &phi_g, int &npin, int i, int j, int k,
                                     const amrex::Real x_val, const amrex::Real rhs_val)
                {
                    const auto &mask = a.mask;
                    const auto &cfmask = a.cfmask;
                    const auto &cellid = a.cellid;
                    const auto &cell_id_crse = a.cell_id_crse;
                    const auto &cell_id_fine = a.cell_id_fine;
                    {
                        const amrex::IntVect diag_iv(AMREX_D_DECL(i, j, k));
                        const CellNumber P = cellid(i, j, k);

                        //! the row of cell P: its diagonal entry first, then one face after the other. Entries of the
                        //! same column are added up (IJRowBuffer::add), in the order of the faces.
                        rbt.beginRow(P);
                        rbt.push(P, P_coeff);

                        /// scale rhs by h^2
                        amrex::Real source = rhs_val * scale_fact;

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
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                fineFaceFlux(diag_iv, dir, hi_side, flux, phi_g, [&](int side, const amrex::IntVect &gcell) -> const mycode::Stencil &
                                {
                                    return ghostStencil(ilev, ilev + 1, ilev, dir, side, gcell, (*grid_)[ilev + 1],
                                                        (*geom_)[ilev + 1].Domain(), cell_id_fine, cellid);
                                }, cell_id_fine, dxf[dir]);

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
                            rbt.endRow(x_val, 0.0);
                        }
                        else
                        {
                            const amrex::Real b_val = source;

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

#ifdef AMREX_USE_GPU
                //! the special rows on the CPU's threads, a run of this level's cells each
                BL_PROFILE("MLPoisson::solve()_special");
                const auto before = [&](int lev)
                {
                    return static_cast<int>(std::partition_point(special_cells.begin(), special_cells.end(),
                                                                 [lev](const SpecialCell &c) { return c.level < lev; }) - special_cells.begin());
                };
                const int c0 = before(ilev);
                constexpr int run_cells = 64;
                const int nc = before(ilev + 1) - c0;
                const std::size_t r0 = special_runs.size();
                special_runs.resize(r0 + (nc + run_cells - 1) / run_cells);
                std::vector<int> npin_t(asm_threads, 0);
                threadEach(static_cast<int>(special_runs.size() - r0), [&](int m)
                {
                    SpecialRun &run = special_runs[r0 + m];
                    const int t = run.t = amrex::OpenMP::get_thread_num();
                    IJRowBuffer &sp = special[t];
                    run.row = sp.nRows();
                    run.entry = sp.nEntries();
                    const int b = m * run_cells, e = std::min(nc, b + run_cells);
                    run.n = e - b;
                    for (int q = b; q < e; q++)
                    {
                        const SpecialCell &c = special_cells[c0 + q];
                        build_row(*boxes[c.box], sp, flux_t[t], phi_g_t[t], npin_t[t], c.iv[0], c.iv[1], c.iv[2], c.x, c.b);
                    }
                    run.nentries = sp.nEntries() - run.entry;
                });
                for (const int np : npin_t) n_pinned += np;
#else
                //! the kind of row of a cell of box a, as a function (i, j, k) with copies of the array descriptors
                auto row_kind_of = [&](const AsmBox &a) -> RowKind
                {
                    RowKind kd = row_kind_on(ilev, a.bx);
                    kd.mask = a.mask;
                    kd.cfmask = a.cfmask;
                    kd.cover = a.cover;
                    kd.cellid = a.cellid;
                    kd.phi = a.phi;
                    kd.rhs = a.rhs;
                    return kd;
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
                        if (kd == row_special) build_row(a, sp, flux_t[t], phi_g_t[t], sl.n_pinned, i, j, k, a.phi(i, j, k), a.rhs(i, j, k));
                        nr += (kd != row_none);
                        ne += (kd == row_regular) ? 7 : (kd == row_identity) ? 1 : 0;
                    });
                    sl.nrows = nr;
                    sl.nentries = ne + (sp.nEntries() - sl.special_entry);
                });
#endif
                keepNewStencils();
            }
        }
    }

#ifdef AMREX_USE_GPU
    //! the special rows in one piece, and over to the GPU; then count and fill (kernels)
    BL_PROFILE_VAR("MLPoisson::solve()_place", bl_place);
    SpecialRows sr;
    if (!rows_done)
    {
        const int nrun = static_cast<int>(special_runs.size());
        std::vector<std::size_t> row0(nrun + 1, 0), entry0(nrun + 1, 0);
        for (int m = 0; m < nrun; m++)
        {
            row0[m + 1] = row0[m] + special_runs[m].n;
            entry0[m + 1] = entry0[m] + special_runs[m].nentries;
        }
        sr.renew(row0[nrun], entry0[nrun]);
        threadEach(nrun, [&](int m)
        {
            const SpecialRun &run = special_runs[m];
            IJRowBuffer &sp = special[run.t];
            std::size_t at = entry0[m];
            for (int q = 0; q < run.n; q++)
            {
                const std::size_t to = row0[m] + q, from = run.row + q;
                sr.n[to] = sp.ncols()[from];
                sr.at[to] = static_cast<amrex::Long>(at);
                sr.row[to] = sp.rows()[from];
                sr.b[to] = sp.bvals()[from];
                at += static_cast<std::size_t>(sr.n[to]);
            }
            std::copy(sp.cols() + run.entry, sp.cols() + run.entry + run.nentries, sr.cols.host() + entry0[m]);
            std::copy(sp.vals() + run.entry, sp.vals() + run.entry + run.nentries, sr.vals.host() + entry0[m]);
        });
    }
    if (!rows_done)
    {
        sr.upload();
        rb.finish(sr);
        if (by_kernels.filled()) compareRows(by_kernels, rb);
    }
    rb.releaseScratch();
    BL_PROFILE_VAR_STOP(bl_place);
#else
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
#endif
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
