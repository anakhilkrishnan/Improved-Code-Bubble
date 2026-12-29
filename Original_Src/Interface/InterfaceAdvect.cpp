#include "InterfaceAdvect.H"
#include <AMReX_ParmParse.H>
#include <AdvectLS_helper.H>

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

    Mask_.setVal(0);
    NTube_ = 0;
    TTube_ = 0;

    const amrex::Real *prob_lo = mesh_.geometry().ProbLo();
    const amrex::Real *prob_hi = mesh_.geometry().ProbHi();

    for (amrex::MFIter mfi(Mask_); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int> const &mask = Mask_.array(mfi);
        amrex::Array4<amrex::Real> const &Psi = psi.array(mfi);

        auto &index = Index_[mfi];

        //! NOTE : before adding cell index to vector
        //!        we should clear already present data if any
        //!        otherwise in each iteration new cell index will be added to vector
        //!        and it will keep on growing
        if (!index.empty())
        {
            index.clear();
            index.shrink_to_fit();
        }
        index.reserve(100);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if ( fabs(Psi(i,j,k)) < L_BETA)
            {
                mask(i, j, k) = 3;
                index.emplace_back(AMREX_D_DECL(i, j, k));
            }
            else if (fabs(Psi(i,j,k)) < L_GAMMA)
            {
                mask(i, j, k) = 2;
                index.emplace_back(AMREX_D_DECL(i, j, k));
            }            
        });
        TTube_ += index.size();

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            amrex::IntVect iv(AMREX_D_DECL(i,j,k));
            amrex::Box onelayer(iv, iv);
            onelayer.grow(1);
            if (mask(i,j,k) == 0)
            {
                if (nbrTTube(Psi,onelayer))
                {
                    mask(i, j, k) = 1;
                    index.emplace_back(iv);
                }
            }
        });
        NTube_ += index.size();

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (mask(i,j,k) == 0)
            {
                if (Psi(i,j,k) > 0.0)
                {
                    Psi(i, j, k) = prob_hi[0] - prob_lo[0];
                }
                else
                {
                    Psi(i, j, k) = -(prob_hi[0] - prob_lo[0]);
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

    amrex::Real u_Mid, v_Mid, w_Mid, Psix, Psiy, Psiz;
    amrex::Real Psix_R, Psix_L, Psiy_L, Psiy_R, Psiz_L, Psiz_R;

    const amrex::Real *dx = mesh_.geometry().CellSize();
    for (amrex::MFIter mfi(Mask_); mfi.isValid(); ++mfi)
    {
        amrex::Array4<int> const &mask = Mask_.array(mfi);
        amrex::Array4<amrex::Real> const &Psi = psi.array(mfi);
        amrex::Array4<amrex::Real const> const &u = xvel.const_array(mfi);
        amrex::Array4<amrex::Real const> const &v = yvel.const_array(mfi);
        amrex::Array4<amrex::Real const> const &w = zvel.const_array(mfi);
        auto &index = Index_[mfi];
        auto &source = Source[mfi];
        source.resize(index.size());

        int n = 0;
        for (auto &&cell : index)
        {
            int i = cell[0], j = cell[1], k = cell[2];
            if (mask(cell) != 3 && mask(cell) != 2 && mask(cell) != 1)
            {
                amrex::PrintToFile("log") << "Trouble in defining mask for tube T \n";
                amrex::PrintToFile("log") << mask(cell) << "\t" << cell << "\n";
                exit(1);
            }
            u_Mid = 0.5 * (u(i, j, k) + u(i + 1, j, k));
            v_Mid = 0.5 * (v(i, j, k) + v(i, j + 1, k));
            w_Mid = 0.5 * (w(i, j, k) + w(i, j, k + 1));

            if (HOUC)
            {
                if (mask(cell) == 3)
                {
                    HOUC5_LS(Psix_L, Psix_R, Psiy_L, Psiy_R, Psiz_L,Psiz_R, i, j, k, dx, Psi);
                }
                else if (mask(cell) == 2)
                {
                    HOUC3_LS(Psix_L, Psix_R, Psiy_L, Psiy_R, Psiz_L,Psiz_R, i, j, k, dx, Psi);
                }
                else if (mask(cell) == 1)
                {
                    Psix_R = (Psi(i + 1, j, k) - Psi(i, j, k)) / dx[0];
                    Psix_L = (Psi(i, j, k) - Psi(i - 1, j, k)) / dx[0];
                    Psiy_R = (Psi(i, j + 1, k) - Psi(i, j, k)) / dx[1];
                    Psiy_L = (Psi(i, j, k) - Psi(i, j - 1, k)) / dx[1];
                    Psiz_R = (Psi(i, j, k + 1) - Psi(i, j, k)) / dx[2];
                    Psiz_L = (Psi(i, j, k) - Psi(i, j, k - 1)) / dx[2];
                }
            }
            else
            {
                if (mask(cell) == 3)
                {
                    WENO5_LS(Psix_L, Psix_R, Psiy_L, Psiy_R, Psiz_L,Psiz_R, i, j, k, dx, Psi);
                }
                else if (mask(cell) == 2 || mask(cell) == 1)
                {
                    Psix_R = (Psi(i + 1, j, k) - Psi(i, j, k)) / dx[0];
                    Psix_L = (Psi(i, j, k) - Psi(i - 1, j, k)) / dx[0];
                    Psiy_R = (Psi(i, j + 1, k) - Psi(i, j, k)) / dx[1];
                    Psiy_L = (Psi(i, j, k) - Psi(i, j - 1, k)) / dx[1];
                    Psiz_R = (Psi(i, j, k + 1) - Psi(i, j, k)) / dx[2];
                    Psiz_L = (Psi(i, j, k) - Psi(i, j, k - 1)) / dx[2];
                }
            }
            
            if (u_Mid > 0.0)
                Psix = Psix_L;
            else
                Psix = Psix_R;
            if (v_Mid > 0.0)
                Psiy = Psiy_L;
            else
                Psiy = Psiy_R;
            if (w_Mid > 0.0)
                Psiz = Psiz_L;
            else
                Psiz = Psiz_R;

            source[n] = -dt * (u_Mid * Psix + v_Mid * Psiy + w_Mid * Psiz);
            n++;
        }
    }

    for (amrex::MFIter mfi(Mask_); mfi.isValid(); ++mfi)
    {
        amrex::Array4<amrex::Real> const &Psi = psi.array(mfi);
        auto &index = Index_[mfi];
        auto &source = Source[mfi];

        int n = 0;
        for (auto &&cell : index)
        {
            Psi(cell) += source[n];
            n++;
        }
    }

    PhaseFieldBC();
}

bool InterfaceAdvect::nbrTTube(amrex::Array4<amrex::Real> const &Psi, const amrex::Box &bx)
{
    const amrex::Box &domain = mesh_.geometry().Domain();
    bool nbr_ttube = false;
    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit)
    {
        amrex::IntVect iv(bit());
        if (domain.contains(iv) && fabs(Psi(iv)) < L_GAMMA)
        {
            nbr_ttube = true;
            break;
        }
    }
    
    return nbr_ttube;
}

} /*End namespace mycode */

