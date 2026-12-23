#include "InterfaceAdvect.H"
#include <AMReX_ParmParse.H>
#include <LevelSetKernels.H>
#include <ThreadFor.H>

namespace mycode
{

InterfaceAdvect::InterfaceAdvect
(
    const amrexMesh &mesh,
    const std::string& name
) 
: 
Interface(mesh, name)
{
    Mask_.define(mesh.grid(), mesh.dmap(), 1, 0);
    Index_.define(mesh.grid(), mesh.dmap());
    Source.define(mesh.grid(), mesh.dmap());

    amrex::ParmParse pp;
    pp.query("L_BETA", L_BETA_LAYERS);
    pp.query("L_GAMMA", L_GAMMA_LAYERS);
    pp.query("HOUC", HOUC);
    
    const amrex::Real *dx = mesh.geometry().CellSize();
    L_BETA = L_BETA_LAYERS * dx[0];
    L_GAMMA = L_GAMMA_LAYERS * dx[0];

    is_advect_ls = true;
}

InterfaceAdvect::~InterfaceAdvect() {}

void InterfaceAdvect::TubeIdentification()
{
    BL_PROFILE("InterfaceAdvect::TubeIdentification()");

    NTube_ = 0;
    TTube_ = 0;

    const amrex::Real *prob_lo = mesh_.geometry().ProbLo();
    const amrex::Real *prob_hi = mesh_.geometry().ProbHi();
    const amrex::Real far = prob_hi[0] - prob_lo[0];
    const amrex::Box domain = mesh_.geometry().Domain();
    const amrex::Real l_beta = L_BETA, l_gamma = L_GAMMA;

    //! R1-9. Mask: 3 where |psi| < L_BETA, 2 where |psi| < L_GAMMA, 1 for the other cells with a cell of |psi| < L_GAMMA in
    //! the domain among their 26 neighbours, 0 elsewhere. The neighbour test (27 reads per cell before) is now a flag
    //! field over the box grown by one, widened by one cell in x, y and z in turn (three separable max filters), so 9
    //! reads per cell. The list holds the cells of masks 3 and 2, then those of mask 1, each in the box's cell order, as
    //! before; then psi is set to +-(domain length) away from the tube.
    for (amrex::MFIter mfi(Mask_); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int> const &mask = Mask_.array(mfi);
        amrex::Array4<amrex::Real> const &Psi = psi.array(mfi);

        auto &index = Index_[mfi];
        //! the capacity is kept from call to call (it was freed and grown again every call)
        index.clear();

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            const amrex::Real a = std::fabs(Psi(i, j, k));
            mask(i, j, k) = (a < l_beta) ? 3 : ((a < l_gamma) ? 2 : 0);
        });

        const amrex::Box b0 = amrex::grow(bx, 1);
        const amrex::Box b1 = amrex::grow(bx, amrex::IntVect(AMREX_D_DECL(0, 1, 1)));
        const amrex::Box b2 = amrex::grow(bx, amrex::IntVect(AMREX_D_DECL(0, 0, 1)));
        amrex::IArrayBox fa(b0, 1, amrex::The_Async_Arena());
        amrex::IArrayBox fb(b1, 1, amrex::The_Async_Arena());
        amrex::Array4<int> const &near = fa.array();
        amrex::Array4<int> const &wx = fb.array();
        amrex::ParallelFor(b0, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            near(i, j, k) = (domain.contains(amrex::IntVect(AMREX_D_DECL(i, j, k))) && std::fabs(Psi(i, j, k)) < l_gamma) ? 1 : 0;
        });
        amrex::ParallelFor(b1, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            wx(i, j, k) = near(i - 1, j, k) | near(i, j, k) | near(i + 1, j, k);
        });
        //! the y-widened flags go back into fa (its x-pass values are no longer needed)
        amrex::ParallelFor(b2, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            near(i, j, k) = wx(i, j - 1, k) | wx(i, j, k) | wx(i, j + 1, k);
        });
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (mask(i, j, k) == 0 && (near(i, j, k - 1) | near(i, j, k) | near(i, j, k + 1))) { mask(i, j, k) = 1; }
        });

        lsk::appendCells(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { return mask(i, j, k) >= 2; }, index);
        TTube_ += static_cast<int>(index.size());
        lsk::appendCells(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { return mask(i, j, k) == 1; }, index);
        NTube_ += static_cast<int>(index.size());

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (mask(i, j, k) == 0)
            {
                if (Psi(i, j, k) > 0.0)
                {
                    Psi(i, j, k) = far;
                }
                else
                {
                    Psi(i, j, k) = -far;
                }
            }
        });
    }
    PhaseFieldBC();

    NTubes_global = NTube_;
    amrex::ParallelDescriptor::ReduceIntSum(NTubes_global);

    // amrex::Print() << Name << " NTubes = " << NTubes_global << "\n";
}

void InterfaceAdvect::TubeAdvectLevelSet
(
    const amrex::MultiFab &xvel, 
    const amrex::MultiFab &yvel, 
    const amrex::MultiFab &zvel, 
    const amrex::Real &dt
)
{
    BL_PROFILE("InterfaceAdvect::TubeAdvectLevelSet()");

    const auto dx = mesh_.geometry().CellSizeArray();
    const bool houc = HOUC;
    const amrex::Real dtv = dt;

    //! R1-9: the per-cell arithmetic is lsk::advectSource (LevelSetKernels.H); the list holds exactly the cells with mask
    //! 1, 2 or 3, so the check of the mask that stopped the run here is an assertion now (debug builds). All sources are
    //! computed before psi changes, as before
    for (amrex::MFIter mfi(Mask_); mfi.isValid(); ++mfi)
    {
        amrex::Array4<int const> const &mask = Mask_.const_array(mfi);
        amrex::Array4<amrex::Real const> const &Psi = psi.const_array(mfi);
        amrex::Array4<amrex::Real const> const &u = xvel.const_array(mfi);
        amrex::Array4<amrex::Real const> const &v = yvel.const_array(mfi);
        amrex::Array4<amrex::Real const> const &w = zvel.const_array(mfi);
        const auto &index = Index_[mfi];
        const int n = static_cast<int>(index.size());
        const amrex::IntVect *cells = index.data();
        auto &source = Source[mfi];
        source.resize(n);
        amrex::Real *src = source.data();

        //! Round 3: the tube cells shared among threads (ThreadFor.H); each cell writes only its own source
        threadFor(n, [=] AMREX_GPU_DEVICE(int m) noexcept
        {
            const amrex::IntVect cell = cells[m];
            AMREX_ASSERT(mask(cell) == 1 || mask(cell) == 2 || mask(cell) == 3);
            src[m] = lsk::advectSource(Psi, u, v, w, cell[0], cell[1], cell[2], mask(cell), houc, dx, dtv);
        });
    }

    for (amrex::MFIter mfi(Mask_); mfi.isValid(); ++mfi)
    {
        amrex::Array4<amrex::Real> const &Psi = psi.array(mfi);
        const auto &index = Index_[mfi];
        const int n = static_cast<int>(index.size());
        const amrex::IntVect *cells = index.data();
        const amrex::Real *src = Source[mfi].data();

        threadFor(n, [=] AMREX_GPU_DEVICE(int m) noexcept
        {
            Psi(cells[m]) += src[m];
        });
    }

    PhaseFieldBC();
}

} /*End namespace mycode */

