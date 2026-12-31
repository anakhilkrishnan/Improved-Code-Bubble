#include <incFSI.H>
#include <AMReX_ParmParse.H>
#include <BoundaryTable.H>
#include <ThreadFor.H>

namespace mycode
{

namespace
{
//! ghost.bc_fill_beside_box (default 0): 1 lets PMaskBC and CollocatedVelBoundaryConditions also fill the ghost cells
//! outside a domain face that lie beside the box (in the neighbouring boxes' span, inside the domain sideways). With 0
//! those cells are left as they were, so a fit that reaches them (the outer-layer ghost-fluid fits near a wall) sees
//! values that depend on how the level is cut into boxes. With 1 every box layout fills exactly the cells, with exactly
//! the values, that a single box covering the domain fills today: results no longer depend on the boxes, and runs whose
//! levels are one box each are unchanged bit for bit (docs/r3-max-grid-size.md, section 11).
int bcFillBesideBox()
{
    static int v = -1;
    if (v == -1)
    {
        v = 0;
        amrex::ParmParse ppg("ghost");
        ppg.query("bc_fill_beside_box", v);
    }
    return v;
}
}
    
BoundaryTable &incFSI::boundaryTable(int lev, BoundaryField field)
{
    if (static_cast<int>(bc_tables_.size()) <= lev) bc_tables_.resize(lev + 1);
    return bc_tables_[lev][field];
}

void incFSI::clearBoundaryTables()
{
    for (auto &level : bc_tables_)
    {
        for (auto &table : level) table.clear();
    }
}

//! Round 3, GPU step 2 (docs/r3-gpu-port.md, section 4): the four functions below were six hand-written face loops each. The
//! formulas are in applyDomainBC, the values of the boundary functions in a table (BoundaryTable.H). As before, each face's
//! loop also covers one row of points beside the box on every side, outside the domain too (the edges)
void incFSI::XVelBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("XVelBoundaryConditions()");
    /// fill internal ghost cells
    mf.FillBoundary();
    BoundaryTable &table = boundaryTable(lev, BF_XVEL);
    table.update(mf, geom[lev], u_bcf, Time, 1, false);
    applyDomainBC(mf, 0, lobc_u, hibc_u, table, geom[lev], "xvel");
}

void incFSI::YVelBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("YVelBoundaryConditions()");
    mf.FillBoundary();
    BoundaryTable &table = boundaryTable(lev, BF_YVEL);
    table.update(mf, geom[lev], v_bcf, Time, 1, false);
    applyDomainBC(mf, 0, lobc_v, hibc_v, table, geom[lev], "yvel");
}

void incFSI::ZVelBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("ZVelBoundaryConditions()");
    mf.FillBoundary();
    BoundaryTable &table = boundaryTable(lev, BF_ZVEL);
    table.update(mf, geom[lev], w_bcf, Time, 1, false);
    applyDomainBC(mf, 0, lobc_w, hibc_w, table, geom[lev], "zvel");
}

void incFSI::PressureBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("PressureBoundaryConditions()");
    mf.FillBoundary();
    BoundaryTable &table = boundaryTable(lev, BF_PRESSURE);
    table.update(mf, geom[lev], p_bcf, Time, 1, false);
    applyDomainBC(mf, 0, lobc_p, hibc_p, table, geom[lev], "pressure");
}

void incFSI::PMaskBC(int lev)
{
    BL_PROFILE("PMaskBC()");

    PMask[lev].FillBoundary();
    PMaskTemp[lev].FillBoundary();

    const amrex::Box &domain = geom[lev].Domain();
    const int ngrow = PMask[lev].nGrow();

    //! the mirror image of the first ngrow layers across each domain face, one kernel per face (left, bottom, front, right,
    //! top, back). Sideways a face covers the box's own extent, or with ghost.bc_fill_beside_box = 1 also the ngrow ghost
    //! cells beside it that lie inside the domain (filled above by FillBoundary from the neighbours)
    const int tng = bcFillBesideBox() ? ngrow : 0;
    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        const amrex::Box sideways = amrex::grow(bx, tng) & domain;

        amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
        amrex::Array4<int> const &pmask_temp = PMaskTemp[lev].array(mfi);

        for (int m = 0; m < 2 * AMREX_SPACEDIM; m++)
        {
            const int d = m % AMREX_SPACEDIM;
            const bool low = m < AMREX_SPACEDIM;
            const int at = low ? bx.smallEnd(d) : bx.bigEnd(d);
            if (at != (low ? domain.smallEnd(d) : domain.bigEnd(d))) continue;
            amrex::Box ghost = sideways;
            ghost.setRange(d, low ? at - ngrow : at + 1, ngrow);
            //! ghost index n mirrors 2 at - 1 - n (low side) or 2 at + 1 - n (high side)
            const int mirror = low ? 2 * at - 1 : 2 * at + 1;
            threadBoxFor(ghost, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                const int im = (d == 0) ? mirror - i : i, jm = (d == 1) ? mirror - j : j, km = (d == 2) ? mirror - k : k;
                pmask(i, j, k) = pmask(im, jm, km);
                pmask_temp(i, j, k) = pmask_temp(im, jm, km);
            });
        }
    }
}

void incFSI::CollocatedVelBoundaryConditions(int lev, int ngrow)
{
    BL_PROFILE("CollocatedVelBoundaryConditions()");

    if (ngrow < 0 || ngrow >= U[lev].nGrow())
    {
        U[lev].FillBoundary();
    }
    else
    {
        //! partial halo exchange (only the first ngrow ghost cells); the physical-boundary
        //! fill below touches only the first ghost layer at domain faces (and, with
        //! ghost.bc_fill_beside_box = 1, the first ngrow cells beside the box)
        U[lev].FillBoundary(0, U[lev].nComp(), amrex::IntVect(ngrow), amrex::Periodicity::NonPeriodic());
    }

    //! sideways a face covers the box's own extent, or with ghost.bc_fill_beside_box = 1 also the exchanged ghost cells
    //! beside it that lie inside the domain (filled above by FillBoundary from the neighbours)
    const int tng = bcFillBesideBox() ? ((ngrow < 0 || ngrow >= U[lev].nGrow()) ? U[lev].nGrow() : ngrow) : 0;
    //! the tables cover the widest case, so that calls with different ngrow at one time share them; each call fills its part
    const int widest = bcFillBesideBox() ? U[lev].nGrow() : 0;

    BoundaryTable &tu = boundaryTable(lev, BF_COLL_U);
    BoundaryTable &tv = boundaryTable(lev, BF_COLL_V);
    BoundaryTable &tw = boundaryTable(lev, BF_COLL_W);
    tu.update(U[lev], geom[lev], u_bcf, Time, widest, true);
    tv.update(U[lev], geom[lev], v_bcf, Time, widest, true);
    tw.update(U[lev], geom[lev], w_bcf, Time, widest, true);
    applyDomainBC(U[lev], 0, lobc_u, hibc_u, tu, geom[lev], "u", tng);
    applyDomainBC(U[lev], 1, lobc_v, hibc_v, tv, geom[lev], "v", tng);
    applyDomainBC(U[lev], 2, lobc_w, hibc_w, tw, geom[lev], "w", tng);
}

} // namespace mycode
