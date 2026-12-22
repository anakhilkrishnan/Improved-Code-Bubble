#include <AdvectLS_helper.H>
#include <LevelSetKernels.H>

namespace mycode
{

void WENO3_LS
(
    double &Psix_L, double &Psix_R, 
    double &Psiy_L, double &Psiy_R, 
    double &Psiz_L, double &Psiz_R, 
    int i, int j, int k,
    const amrex::Real* dx,
    amrex::Array4<amrex::Real const> const &Psi
)
{
    // double Dxp_im, Dxp_i, Dxp_im2, Dxp_ip;
    // double Dyp_jm, Dyp_j, Dyp_jm2, Dyp_jp;
    // double Dzp_km, Dzp_k, Dzp_km2, Dzp_kp;
    double wm, rm, D2m, D2, D2p, wp, rp;

    const double TOL = 1e-10;

    {
        D2 = (Psi(i+1,j,k) - 2.0 * Psi(i,j,k) + Psi(i-1,j,k));
        D2m = (Psi(i,j,k) - 2.0 * Psi(i-1,j,k) + Psi(i-2,j,k));

        rm = (TOL + D2m * D2m) / (TOL + D2 * D2);
        wm = 1.0 / (1.0 + 2.0 * rm * rm);

        Psix_L = (Psi(i + 1, j, k) - Psi(i - 1, j, k)) / (2.0 * dx[0]) 
               - 0.5 * wm * (Psi(i + 1, j, k) - 3.0 * Psi(i, j, k) + 3.0 * Psi(i - 1, j, k) - Psi(i - 2, j, k)) / dx[0];

        D2 = (Psi(i+1,j,k) - 2.0 * Psi(i,j,k) + Psi(i-1,j,k));
        D2p = (Psi(i+2,j,k) - 2.0 * Psi(i+1,j,k) + Psi(i,j,k));

        rp = (TOL + D2p * D2p) / (TOL + D2 * D2);
        wp = 1.0 / (1.0 + 2.0 * rp * rp);

        Psix_R = (Psi(i + 1, j, k) - Psi(i - 1, j, k)) / (2.0 * dx[0]) 
               - 0.5 * wp * (Psi(i + 2, j, k) - 3.0 * Psi(i + 1, j, k) + 3.0 * Psi(i, j, k) - Psi(i - 1, j, k)) / dx[0];
    }

    {
        D2 = (Psi(i, j + 1, k) - 2.0 * Psi(i, j, k) + Psi(i, j - 1, k));
        D2m = (Psi(i, j, k) - 2.0 * Psi(i, j - 1, k) + Psi(i, j - 2, k));

        rm = (TOL + D2m * D2m) / (TOL + D2 * D2);
        wm = 1.0 / (1.0 + 2.0 * rp * rp);

        Psiy_L = (Psi(i, j + 1, k) - Psi(i, j - 1, k)) / (2.0 * dx[1]) 
               - 0.5 * wm * (Psi(i, j + 1, k) - 3.0 * Psi(i, j, k) + 3.0 * Psi(i, j - 1, k) - Psi(i, j - 2, k)) / dx[1];

        D2 = (Psi(i, j + 1, k) - 2.0 * Psi(i, j, k) + Psi(i, j - 1, k));
        D2p = (Psi(i, j + 2, k) - 2.0 * Psi(i, j + 1, k) + Psi(i, j, k));

        rp = (TOL + D2p * D2p) / (TOL + D2 * D2);
        wp = 1.0 / (1.0 + 2.0 * rp * rp);

        Psiy_R = (Psi(i, j + 1, k) - Psi(i, j - 1, k)) / (2.0 * dx[1]) 
               - 0.5 * wp * (Psi(i, j + 2, k) - 3.0 * Psi(i, j + 1, k) + 3.0 * Psi(i, j, k) - Psi(i, j - 1, k)) / dx[1];
    }

    {
        D2 = (Psi(i, j, k + 1) - 2.0 * Psi(i, j, k) + Psi(i, j, k - 1));
        D2m = (Psi(i, j, k) - 2.0 * Psi(i, j, k - 1) + Psi(i, j, k - 2));

        rm = (TOL + D2m * D2m) / (TOL + D2 * D2);
        wm = 1.0 / (1.0 + 2.0 * rp * rp);

        Psiz_L = (Psi(i, j, k + 1) - Psi(i, j, k - 1)) / (2.0 * dx[2]) 
               - 0.5 * wm * (Psi(i, j, k + 1) - 3.0 * Psi(i, j, k) + 3.0 * Psi(i, j, k - 1) - Psi(i, j, k - 2)) / dx[2];

        D2 = (Psi(i, j, k + 1) - 2.0 * Psi(i, j, k) + Psi(i, j, k - 1));
        D2p = (Psi(i, j, k + 2) - 2.0 * Psi(i, j, k + 1) + Psi(i, j, k));

        rp = (TOL + D2p * D2p) / (TOL + D2 * D2);
        wp = 1.0 / (1.0 + 2.0 * rp * rp);

        Psiz_R = (Psi(i, j, k + 1) - Psi(i, j, k - 1)) / (2.0 * dx[2]) 
               - 0.5 * wp * (Psi(i, j, k + 2) - 3.0 * Psi(i, j, k + 1) + 3.0 * Psi(i, j, k) - Psi(i, j, k - 1)) / dx[2];
    }
}

//! WENO5_LS, HOUC3_LS and HOUC5_LS are defined once, as forced-inline kernels in LevelSetKernels.H (R1-9); these keep the
//! old interface for callers outside the tube loops (none at present)
void WENO5_LS
(
    double &Psix_L, double &Psix_R, 
    double &Psiy_L, double &Psiy_R, 
    double &Psiz_L, double &Psiz_R, 
    int i, int j, int k,
    const amrex::Real* dx,
    amrex::Array4<amrex::Real const> const &Psi
)
{
    double d[6];
    lsk::weno5(Psi, i, j, k, amrex::GpuArray<amrex::Real, 3>{dx[0], dx[1], dx[2]}, d);
    Psix_L = d[0]; Psix_R = d[1]; Psiy_L = d[2]; Psiy_R = d[3]; Psiz_L = d[4]; Psiz_R = d[5];
}

void HOUC3_LS
(
    double& Psix_L, double& Psix_R, 
    double& Psiy_L, double& Psiy_R, 
    double& Psiz_L, double& Psiz_R, 
    int i, int j, int k,
    const amrex::Real *dx,
    amrex::Array4<amrex::Real const> const &Psi
)
{
    double d[6];
    lsk::houc3(Psi, i, j, k, amrex::GpuArray<amrex::Real, 3>{dx[0], dx[1], dx[2]}, d);
    Psix_L = d[0]; Psix_R = d[1]; Psiy_L = d[2]; Psiy_R = d[3]; Psiz_L = d[4]; Psiz_R = d[5];
}

void HOUC5_LS
(
    double& Psix_L, double& Psix_R, 
    double& Psiy_L, double& Psiy_R, 
    double& Psiz_L, double& Psiz_R, 
    int i, int j, int k,
    const amrex::Real *dx,
    amrex::Array4<amrex::Real const> const &Psi
)
{
    double d[6];
    lsk::houc5(Psi, i, j, k, amrex::GpuArray<amrex::Real, 3>{dx[0], dx[1], dx[2]}, d);
    Psix_L = d[0]; Psix_R = d[1]; Psiy_L = d[2]; Psiy_R = d[3]; Psiz_L = d[4]; Psiz_R = d[5];
}

} // namespace mycode
