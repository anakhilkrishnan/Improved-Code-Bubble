#include <AdvectLS_helper.H>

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
    double Dxp_im2, Dxp_im, Dxp_i, Dxp_ip, Dxc_im2, Dxc_im, Dxc_i, Dxc_ip, Dxc_ip2;
    double Dyp_jm2, Dyp_jm, Dyp_j, Dyp_jp, Dyc_jm2, Dyc_jm, Dyc_j, Dyc_jp, Dyc_jp2;
    double Dzp_km2, Dzp_km, Dzp_k, Dzp_kp, Dzc_km2, Dzc_km, Dzc_k, Dzc_kp, Dzc_kp2;
    double w0, w2, a0, a1, a2, a, b, c, d, IS0, IS1, IS2;

    const double TOL = 1e-10;

     //  ------------------------   x  direction -------------------------------------------
    {
        Dxp_im2 = (Psi(i - 1, j, k) - Psi(i - 2, j, k)) / dx[0];
        Dxp_im = (Psi(i, j, k) - Psi(i - 1, j, k)) / dx[0];
        Dxp_i = (Psi(i + 1, j, k) - Psi(i, j, k)) / dx[0];
        Dxp_ip = (Psi(i + 2, j, k) - Psi(i + 1, j, k)) / dx[0];

        Dxc_im2 = (Psi(i - 3, j, k) - 2.0 * Psi(i - 2, j, k) + Psi(i - 1, j, k)) / dx[0];
        Dxc_im = (Psi(i - 2, j, k) - 2.0 * Psi(i - 1, j, k) + Psi(i, j, k)) / dx[0];
        Dxc_i = (Psi(i - 1, j, k) - 2.0 * Psi(i, j, k) + Psi(i + 1, j, k)) / dx[0];
        Dxc_ip = (Psi(i, j, k) - 2.0 * Psi(i + 1, j, k) + Psi(i + 2, j, k)) / dx[0];
        Dxc_ip2 = (Psi(i + 1, j, k) - 2.0 * Psi(i + 2, j, k) + Psi(i + 3, j, k)) / dx[0];

        Psix_L = Psix_R = (1.0 / 12.0) * (-Dxp_im2 + 7.0 * Dxp_im + 7.0 * Dxp_i - Dxp_ip);

        a = Dxc_im2;
        b = Dxc_im;
        c = Dxc_i;
        d = Dxc_ip;

        IS0 = 13.0 * (a - b) * (a - b) + 3.0 * (a - 3.0 * b) * (a - 3.0 * b);
        IS1 = 13.0 * (b - c) * (b - c) + 3.0 * (b + c) * (b + c);
        IS2 = 13.0 * (c - d) * (c - d) + 3.0 * (3.0 * c - d) * (3.0 * c - d);

        a0 = 1.0 / ((TOL + IS0) * (TOL + IS0));
        a1 = 6.0 / ((TOL + IS1) * (TOL + IS1));
        a2 = 3.0 / ((TOL + IS2) * (TOL + IS2));
        w0 = a0 / (a0 + a1 + a2);
        w2 = a2 / (a0 + a1 + a2);

        Psix_L -= (w0 / 3.0) * (a - 2.0 * b + c) + ((w2 - 0.5) / 6.0) * (b - 2.0 * c + d);

        a = Dxc_ip2;
        b = Dxc_ip;
        c = Dxc_i;
        d = Dxc_im;

        IS0 = 13.0 * (a - b) * (a - b) + 3.0 * (a - 3.0 * b) * (a - 3.0 * b);
        IS1 = 13.0 * (b - c) * (b - c) + 3.0 * (b + c) * (b + c);
        IS2 = 13.0 * (c - d) * (c - d) + 3.0 * (3.0 * c - d) * (3.0 * c - d);

        a0 = 1.0 / ((TOL + IS0) * (TOL + IS0));
        a1 = 6.0 / ((TOL + IS1) * (TOL + IS1));
        a2 = 3.0 / ((TOL + IS2) * (TOL + IS2));
        w0 = a0 / (a0 + a1 + a2);
        w2 = a2 / (a0 + a1 + a2);

        Psix_R += (w0 / 3.0) * (a - 2.0 * b + c) + ((w2 - 0.5) / 6.0) * (b - 2.0 * c + d);
    }

    //  ------------------------   y  direction -------------------------------------------
    {
        Dyp_jm2 = (Psi(i, j - 1, k) - Psi(i, j - 2, k)) / dx[1];
        Dyp_jm = (Psi(i, j, k) - Psi(i, j - 1, k)) / dx[1];
        Dyp_j = (Psi(i, j + 1, k) - Psi(i, j, k)) / dx[1];
        Dyp_jp = (Psi(i, j + 2, k) - Psi(i, j + 1, k)) / dx[1];

        Dyc_jm2 = (Psi(i, j - 3, k) - 2.0 * Psi(i, j - 2, k) + Psi(i, j - 1, k)) / dx[1];
        Dyc_jm = (Psi(i, j - 2, k) - 2.0 * Psi(i, j - 1, k) + Psi(i, j, k)) / dx[1];
        Dyc_j = (Psi(i, j - 1, k) - 2.0 * Psi(i, j, k) + Psi(i, j + 1, k)) / dx[1];
        Dyc_jp = (Psi(i, j, k) - 2.0 * Psi(i, j + 1, k) + Psi(i, j + 2, k)) / dx[1];
        Dyc_jp2 = (Psi(i, j + 1, k) - 2.0 * Psi(i, j + 2, k) + Psi(i, j + 3, k)) / dx[1];

        Psiy_L = Psiy_R = (1.0 / 12.0) * (-Dyp_jm2 + 7.0 * Dyp_jm + 7.0 * Dyp_j - Dyp_jp);

        a = Dyc_jm2;
        b = Dyc_jm;
        c = Dyc_j;
        d = Dyc_jp;

        IS0 = 13.0 * (a - b) * (a - b) + 3.0 * (a - 3.0 * b) * (a - 3.0 * b);
        IS1 = 13.0 * (b - c) * (b - c) + 3.0 * (b + c) * (b + c);
        IS2 = 13.0 * (c - d) * (c - d) + 3.0 * (3.0 * c - d) * (3.0 * c - d);

        a0 = 1.0 / ((TOL + IS0) * (TOL + IS0));
        a1 = 6.0 / ((TOL + IS1) * (TOL + IS1));
        a2 = 3.0 / ((TOL + IS2) * (TOL + IS2));
        w0 = a0 / (a0 + a1 + a2);
        w2 = a2 / (a0 + a1 + a2);

        Psiy_L -= (w0 / 3.0) * (a - 2.0 * b + c) + ((w2 - 0.5) / 6.0) * (b - 2.0 * c + d);

        a = Dyc_jp2;
        b = Dyc_jp;
        c = Dyc_j;
        d = Dyc_jm;

        IS0 = 13.0 * (a - b) * (a - b) + 3.0 * (a - 3.0 * b) * (a - 3.0 * b);
        IS1 = 13.0 * (b - c) * (b - c) + 3.0 * (b + c) * (b + c);
        IS2 = 13.0 * (c - d) * (c - d) + 3.0 * (3.0 * c - d) * (3.0 * c - d);

        a0 = 1.0 / ((TOL + IS0) * (TOL + IS0));
        a1 = 6.0 / ((TOL + IS1) * (TOL + IS1));
        a2 = 3.0 / ((TOL + IS2) * (TOL + IS2));
        w0 = a0 / (a0 + a1 + a2);
        w2 = a2 / (a0 + a1 + a2);

        Psiy_R += (w0 / 3.0) * (a - 2.0 * b + c) + ((w2 - 0.5) / 6.0) * (b - 2.0 * c + d);
    }

    //  ------------------------   z  direction -------------------------------------------
    {
        Dzp_km2 = (Psi(i, j, k - 1) - Psi(i, j, k - 2)) / dx[2];
        Dzp_km = (Psi(i, j, k) - Psi(i, j, k - 1)) / dx[2];
        Dzp_k = (Psi(i, j, k + 1) - Psi(i, j, k)) / dx[2];
        Dzp_kp = (Psi(i, j, k + 2) - Psi(i, j, k + 1)) / dx[2];

        Dzc_km2 = (Psi(i, j, k - 3) - 2.0 * Psi(i, j, k - 2) + Psi(i, j, k - 1)) / dx[2];
        Dzc_km = (Psi(i, j, k - 2) - 2.0 * Psi(i, j, k - 1) + Psi(i, j, k)) / dx[2];
        Dzc_k = (Psi(i, j, k - 1) - 2.0 * Psi(i, j, k) + Psi(i, j, k + 1)) / dx[2];
        Dzc_kp = (Psi(i, j, k) - 2.0 * Psi(i, j, k + 1) + Psi(i, j, k + 2)) / dx[2];
        Dzc_kp2 = (Psi(i, j, k + 1) - 2.0 * Psi(i, j, k + 2) + Psi(i, j, k + 3)) / dx[2];

        Psiz_L = Psiz_R = (1.0 / 12.0) * (-Dzp_km2 + 7.0 * Dzp_km + 7.0 * Dzp_k - Dzp_kp);

        a = Dzc_km2;
        b = Dzc_km;
        c = Dzc_k;
        d = Dzc_kp;

        IS0 = 13.0 * (a - b) * (a - b) + 3.0 * (a - 3.0 * b) * (a - 3.0 * b);
        IS1 = 13.0 * (b - c) * (b - c) + 3.0 * (b + c) * (b + c);
        IS2 = 13.0 * (c - d) * (c - d) + 3.0 * (3.0 * c - d) * (3.0 * c - d);

        a0 = 1.0 / ((TOL + IS0) * (TOL + IS0));
        a1 = 6.0 / ((TOL + IS1) * (TOL + IS1));
        a2 = 3.0 / ((TOL + IS2) * (TOL + IS2));
        w0 = a0 / (a0 + a1 + a2);
        w2 = a2 / (a0 + a1 + a2);

        Psiz_L -= (w0 / 3.0) * (a - 2.0 * b + c) + ((w2 - 0.5) / 6.0) * (b - 2.0 * c + d);

        a = Dzc_kp2;
        b = Dzc_kp;
        c = Dzc_k;
        d = Dzc_km;

        IS0 = 13.0 * (a - b) * (a - b) + 3.0 * (a - 3.0 * b) * (a - 3.0 * b);
        IS1 = 13.0 * (b - c) * (b - c) + 3.0 * (b + c) * (b + c);
        IS2 = 13.0 * (c - d) * (c - d) + 3.0 * (3.0 * c - d) * (3.0 * c - d);

        a0 = 1.0 / ((TOL + IS0) * (TOL + IS0));
        a1 = 6.0 / ((TOL + IS1) * (TOL + IS1));
        a2 = 3.0 / ((TOL + IS2) * (TOL + IS2));
        w0 = a0 / (a0 + a1 + a2);
        w2 = a2 / (a0 + a1 + a2);

        Psiz_R += (w0 / 3.0) * (a - 2.0 * b + c) + ((w2 - 0.5) / 6.0) * (b - 2.0 * c + d);
    }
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
    Psix_L = (2.0 * Psi(i + 1, j, k) + 3.0 * Psi(i, j, k) - 6.0 * Psi(i - 1, j, k) + Psi(i - 2, j, k)) / (6.0 * dx[0]);
    Psix_R = (-2.0 * Psi(i - 1, j, k) - 3.0 * Psi(i, j, k) + 6.0 * Psi(i + 1, j, k) - Psi(i + 2, j, k)) / (6.0 * dx[0]);

    Psiy_L = (2.0 * Psi(i, j + 1, k) + 3.0 * Psi(i, j, k) - 6.0 * Psi(i, j - 1, k) + Psi(i, j - 2, k)) / (6.0 * dx[1]);
    Psiy_R = (-2.0 * Psi(i, j - 1, k) - 3.0 * Psi(i, j, k) + 6.0 * Psi(i, j + 1, k) - Psi(i, j + 2, k)) / (6.0 * dx[1]);

    Psiz_L = (2.0 * Psi(i, j, k + 1) + 3.0 * Psi(i, j, k) - 6.0 * Psi(i, j, k - 1) + Psi(i, j, k - 2)) / (6.0 * dx[2]);
    Psiz_R = (-2.0 * Psi(i, j, k - 1) - 3.0 * Psi(i, j, k) + 6.0 * Psi(i, j, k + 1) - Psi(i, j, k + 2)) / (6.0 * dx[2]);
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
    Psix_L = (-3.0 * Psi(i + 2, j, k) + 30.0 * Psi(i + 1, j, k) + 20.0 * Psi(i, j, k) - 60.0 * Psi(i - 1, j, k) + 15.0 * Psi(i - 2, j, k) - 2.0 * Psi(i - 3, j, k)) / (60.0 * dx[0]);
    Psix_R = (3.0 * Psi(i - 2, j, k) - 30.0 * Psi(i - 1, j, k) - 20.0 * Psi(i, j, k) + 60.0 * Psi(i + 1, j, k) - 15.0 * Psi(i + 2, j, k) + 2.0 * Psi(i + 3, j, k)) / (60.0 * dx[0]);

    Psiy_L = (-3.0 * Psi(i, j + 2, k) + 30.0 * Psi(i, j + 1, k) + 20.0 * Psi(i, j, k) - 60.0 * Psi(i, j - 1, k) + 15.0 * Psi(i, j - 2, k) - 2.0 * Psi(i, j - 3, k)) / (60.0 * dx[0]);
    Psiy_R = (3.0 * Psi(i, j - 2, k) - 30.0 * Psi(i, j - 1, k) - 20.0 * Psi(i, j, k) + 60.0 * Psi(i, j + 1, k) - 15.0 * Psi(i, j + 2, k) + 2.0 * Psi(i, j + 3, k)) / (60.0 * dx[0]);

    Psiz_L = (-3.0 * Psi(i, j, k + 2) + 30.0 * Psi(i, j, k + 1) + 20.0 * Psi(i, j, k) - 60.0 * Psi(i, j, k - 1) + 15.0 * Psi(i, j, k - 2) - 2.0 * Psi(i, j, k - 3)) / (60.0 * dx[2]);
    Psiz_R = (3.0 * Psi(i, j, k - 2) - 30.0 * Psi(i, j, k - 1) - 20.0 * Psi(i, j, k) + 60.0 * Psi(i, j, k + 1) - 15.0 * Psi(i, j, k + 2) + 2.0 * Psi(i, j, k + 3)) / (60.0 * dx[2]);
}

} // namespace mycode
