#include "Utility.H"

namespace mycode
{

std::pair<double, double> queryMinMax
(
    const amrex::Vector<amrex::MultiFab> &mf, 
    amrex::Vector<CFMask> &cfmask_vec, 
    const amrex::Vector<amrex::iMultiFab> &PMask
)
{
    // initialize min with max double value and max with min double value    
    std::pair<double, double> minmax(std::numeric_limits<double>::max(), std::numeric_limits<double>::min());

    int nlevels = mf.size();

    for (int lev = 0; lev < nlevels; lev++)
    {
        for (amrex::MFIter mfi(mf[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            const auto &f = mf[lev].const_array(mfi);
            const auto &mask = PMask[lev].const_array(mfi);
            const auto &cfmask = cfmask_vec[lev].Mask().const_array(mfi);

            //! on the CPU in every build: no part of the solver calls this function (docs/r3-gpu-port.md, section 9)
            amrex::LoopOnCpu(bx,
            [&](int i, int j, int k) noexcept
            {
                if (mask(i,j,k) == 1 && cfmask(i,j,k) != CFMask::covered)
                {
                    minmax.first = std::min(minmax.first, f(i, j, k));
                    minmax.second = std::max(minmax.first, f(i, j, k));
                }
            });
        }
    }

    //! get min/max over all procs
    amrex::ParallelDescriptor::ReduceRealMin(minmax.first);
    amrex::ParallelDescriptor::ReduceRealMax(minmax.second);
    return minmax;
}

} // namespace mycode
