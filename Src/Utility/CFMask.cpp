#include "CFMask.H"
#include "FineCover.H"

namespace mycode
{

CFMask::CFMask()
{
}

CFMask::CFMask
(
    int lev,
    const amrex::Vector<amrex::Geometry> &geom,
    const amrex::Vector<amrex::BoxArray> &grid,
    const amrex::Vector<amrex::DistributionMapping> &dmap,
    int nghost
)
{
    define(lev, geom, grid, dmap, nghost);
}

void CFMask::define
(
    int lev,
    const amrex::Vector<amrex::Geometry>& geom,
    const amrex::Vector<amrex::BoxArray> &grid,
    const amrex::Vector<amrex::DistributionMapping> &dmap,
    int nghost
)
{
    BL_PROFILE("CFMask::define()");
    int finest_level = grid.size() - 1;
    mask_.define(grid[lev], dmap[lev], 1, nghost);

    //! per cell (grown box):  not in grid[lev]                     -> out_of_grid
    //!                         in grid[lev] and 2*cell in grid[lev+1] -> covered (ref ratio 2)
    //!                         otherwise                              -> valid
    //! built from box intersections instead of BoxArray::contains per cell (same result)
    const amrex::BoxArray &cba = grid[lev];
    for (amrex::MFIter mfi(mask_); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.growntilebox();
        amrex::Array4<int> const &mask = mask_.array(mfi);

        mask_[mfi].setVal(out_of_grid, bx);
        for (const auto &is : cba.intersections(bx))
        {
            mask_[mfi].setVal(valid, is.second);
        }

        if (lev < finest_level)
        {
            forEachFineCovered(grid[lev + 1], bx, [&](int i, int j, int k)
            {
                if (mask(i, j, k) == valid)
                {
                    mask(i, j, k) = covered;
                }
            });
        }
    }
    //! getermine c/f bndry cell
    if (lev < finest_level)
    {
        // amrex::AllPrintToFile("log") << "lev " << lev << "\n";
        for (amrex::MFIter mfi(mask_); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<int> const &mask = mask_.array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                if (mask(i, j, k) == valid)
                {
                    //! check 6 nbrs
                    //! if any of them is covered => at c/f
                    if (
                        mask(i + 1, j, k) == covered ||
                        mask(i, j + 1, k) == covered ||
                        mask(i, j, k + 1) == covered ||
                        mask(i - 1, j, k) == covered ||
                        mask(i, j - 1, k) == covered ||
                        mask(i, j, k - 1) == covered)
                    {
                        mask(i, j, k) = cfbndry;
                    }
                }
            });
        }
    }

    mask_.FillBoundary(geom[lev].periodicity());
}

CFMask::~CFMask()
{
}

} /*End namespace mycode */

