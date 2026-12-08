#ifndef _Adevct_LS_Helper_
#define _Adevct_LS_Helper_

#include <AMReX_Array4.H>

namespace mycode
{

void WENO3_LS
(
    double &Psix_L, double &Psix_R,
    double &Psiy_L, double &Psiy_R,
    double &Psiz_L, double &Psiz_R,
    int i, int j, int k,
    const amrex::Real *dx,
    amrex::Array4<amrex::Real const> const &Psi
);

void WENO5_LS
(
    double &Psix_L, double &Psix_R,
    double &Psiy_L, double &Psiy_R,
    double &Psiz_L, double &Psiz_R,
    int i, int j, int k,
    const amrex::Real *dx,
    amrex::Array4<amrex::Real const> const &Psi
);

void HOUC5_LS
(
    double& Psix_L, double& Psix_R, 
    double& Psiy_L, double& Psiy_R, 
    double& Psiz_L, double& Psiz_R, 
    int i, int j, int k,
    const amrex::Real *dx,
    amrex::Array4<amrex::Real const> const &Psi
);

void HOUC3_LS
(
    double& Psix_L, double& Psix_R, 
    double& Psiy_L, double& Psiy_R, 
    double& Psiz_L, double& Psiz_R, 
    int i, int j, int k,
    const amrex::Real *dx,
    amrex::Array4<amrex::Real const> const &Psi
);

} // namespace mycode

#endif