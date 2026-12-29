#include <incFSI.H>
#include <WeightedENO.h>
// #include <qr.h>
#include <Viscosity.H>
#include <AMReX_MultiFabUtil.H>

#include <boost/math/special_functions/spherical_harmonic.hpp>
#include <filesystem>

#include <constraintLeastSquares.H>

namespace mycode
{

namespace
{

const double exp_ = 0.0;

std::vector<int> getBubbleDistribution(int N, int nprocs)
{
    std::vector<int> proc_owner(N);

    int base_count = N / nprocs;
    int extra = N % nprocs;

    int current = 0;
    for (int i = 0; i < nprocs; ++i)
    {
        int count = base_count + (i < extra ? 1 : 0);
        for (int j = 0; j < count; ++j)
        {
            proc_owner[current++] = i;
        }
    }

    return proc_owner;
}

//! Regularization of curvature
void RegularizeCurvature
(
    InterceptData& idata,
    const amrex::Real* dx
)
{
    double h = std::min(std::min(dx[0], dx[1]), dx[2]);
    double alpha = 100.0;

    for (int ni = 0; ni < idata.n_intercepts; ni++)
    {
        double kh = idata.kappa_[ni] * h;
        int sign_kh = (kh > 0) ? 1 : ((kh < 0) ? -1 : 0);
        double exp_term = 1 / (1 + exp(alpha * (kh * kh - 1)));
        double k_mod = (sign_kh + (kh - sign_kh) * exp_term) / h;

        // update the curvature
        idata.kappa_[ni] = k_mod;
    }
}

int Cubic_Solve(double& x_, double a_, double b_, double c_, double d_) 
{
    int iter_cu = 0;
    double a, b, c, d, Res, den, x_o;

    x_o = x_;
    if (fabs(x_o) > 1.0)
    {
        amrex::PrintToFile("log") << "\n"
                                  << "Second-order estimate out of bounds! " << "\n";
        exit(1);
    }
    // Note the negative signs compared to Nourgialev, .. h * theta = x_i - xI
    a = -(3.0 * (b_ - c_) - a_ + d_) / 6.0;
    b = (c_ + a_ - 2.0 * b_) / 2.0;
    c = (3.0 * b_ + 2.0 * a_ - 6.0 * c_ + d_) / 6.0;
    d = b_;

    double x_L, x_U, F_L, F_U, x_m, F_m;
    x_L = 0.0;
    x_U = Sign(x_);
    x_m = x_;
    bool STOP = false;
    F_L = a * x_L * x_L * x_L + b * x_L * x_L + c * x_L + d;
    F_U = a * x_U * x_U * x_U + b * x_U * x_U + c * x_U + d;
    F_m = a * x_m * x_m * x_m + b * x_m * x_m + c * x_m + d;

    if (F_L * F_m < 0.0)
    {
        x_U = x_m;
        F_U = F_m;
    }
    else if (F_U * F_m < 0.0)
    {
        x_L = x_m;
        F_L = F_m;
    }
    else
    {
        amrex::PrintToFile("log") << "\n Found the root without iterations!" << "\n";
        if (fabs(F_L) < 1.0E-15)
        {
            x_ = x_L;
            STOP = true;
        }
        else if (fabs(F_U) < 1.0E-15)
        {
            x_ = x_U;
            STOP = true;
        }
        else if (fabs(F_m) < 1.0E-15)
        {
            x_ = x_m;
            STOP = true;
        }
    }

    do
    {
        if (fabs(F_L) < 1.0E-15)
        {
            x_ = x_L;
            STOP = true;
        }
        else if (fabs(F_U) < 1.0E-15)
        {
            x_ = x_U;
            STOP = true;
        }
        else
        {
            x_m = 0.5 * (x_L + x_U);
            F_m = a * x_m * x_m * x_m + b * x_m * x_m + c * x_m + d;
            if (fabs(F_m) < 1.0E-15)
            {
                x_ = x_m;
                STOP = true;
            }
            if (I_DSign(F_m) == I_DSign(F_L))
            {
                x_L = x_m;
                F_L = F_m;
            }
            if (I_DSign(F_m) == I_DSign(F_U))
            {
                x_U = x_m;
                F_U = F_m;
            }
        }
        iter_cu++;
        //        amrex::PrintToFile("log") << iter_cu << "\t" << F_m << "\t" << x_m <<  "\n" ;
    } while (iter_cu < 10 && !STOP);
    x_ = 0.5 * (x_L + x_U);

    do
    {
        den = 3.0 * a * x_ * x_ + 2.0 * b * x_ + c;
        if (fabs(den) < 1.0E-12)
        {
            return -1;
        }
        Res = (a * x_ * x_ * x_ + b * x_ * x_ + c * x_ + d) / den;
        x_ -= Res;
        iter_cu++;
    } while (iter_cu < 21 && fabs(Res) > 1.0E-12);

    if (fabs(x_) > 1.0)
    {
        amrex::PrintToFile("log") << "\n"
                                  << "Cubic solve out of bounds!" << "\n";
        amrex::PrintToFile("log") << "\n"
                                  << "Number of Newton's iterations: " << iter_cu << "\n";
        amrex::PrintToFile("log") << x_o << "\t" << x_ << "\n";
        amrex::PrintToFile("log") << a_ << "\t" << b_ << "\t" << c_ << "\t" << d_ << "\n";
        amrex::PrintToFile("log") << "Cubic: " << a << "\t" << b << "\t" << c << "\t" << d << "\n";
        exit(1);
    }

    return iter_cu;
}

void Compute_Normal_Curvature
(
    amrex::Real* dPsi, 
    amrex::Real& Curv, 
    int i, int j, int k,
    amrex::Array4<amrex::Real const> const& Psi,
    const amrex::Real& deltax,
    const amrex::Real* dx,
    const amrex::Real* prob_lo
) 
{
    amrex::Real Psi_xx, Psi_xy, Psi_yy, Psi_zz, Psi_xz, Psi_yz;
    dPsi[0] = 0.5 * (Psi(i + 1, j, k) - Psi(i - 1, j, k));
    dPsi[1] = 0.5 * (Psi(i, j + 1, k) - Psi(i, j - 1, k));
    dPsi[2] = 0.5 * (Psi(i, j, k + 1) - Psi(i, j, k - 1));
    Psi_xx = Psi(i + 1, j, k) - 2.0 * Psi(i, j, k) + Psi(i - 1, j, k);
    Psi_yy = Psi(i, j + 1, k) - 2.0 * Psi(i, j, k) + Psi(i, j - 1, k);
    Psi_zz = Psi(i, j, k + 1) - 2.0 * Psi(i, j, k) + Psi(i, j, k - 1);
    Psi_xy = 0.25 * (Psi(i + 1, j + 1, k) - Psi(i + 1, j - 1, k) 
                   - Psi(i - 1, j + 1, k) + Psi(i - 1, j - 1, k));
    Psi_xz = 0.25 * (Psi(i + 1, j, k + 1) - Psi(i + 1, j, k - 1) 
                   - Psi(i - 1, j, k + 1) + Psi(i - 1, j, k - 1));
    Psi_yz = 0.25 * (Psi(i, j + 1, k + 1) - Psi(i, j + 1, k - 1) 
                   - Psi(i, j - 1, k + 1) + Psi(i, j - 1, k - 1));

    Curv = (Psi_xx * (dPsi[1] * dPsi[1] + dPsi[2] * dPsi[2]) 
          + Psi_yy * (dPsi[0] * dPsi[0] + dPsi[2] * dPsi[2]) 
          + Psi_zz * (dPsi[0] * dPsi[0] + dPsi[1] * dPsi[1]) 
          - 2.0 * dPsi[0] * dPsi[1] * Psi_xy 
          - 2.0 * dPsi[1] * dPsi[2] * Psi_yz 
          - 2.0 * dPsi[0] * dPsi[2] * Psi_xz) 
          / (deltax * pow(dPsi[0] * dPsi[0] + dPsi[1] * dPsi[1] + dPsi[2] * dPsi[2] + 1.0E-14, 1.5));
}

} // namespace

void incFSI::GhostCellIdentification(int lev)
{
    BL_PROFILE("GhostCellIdentification()");

    amrex::ParallelDescriptor::Barrier();

    PMask[lev].setVal(1);

    const amrex::Real *dx = geom[lev].CellSize();
    const amrex::Real *prob_lo = geom[lev].ProbLo();

    amrex::Real dPsi_L[AMREX_SPACEDIM], dPsi_R[AMREX_SPACEDIM];
    amrex::Real frac, Curv_L, Curv_R;
    amrex::Real cu_;
    amrex::Real distance;
    const amrex::Real dist_TOL = dx[0];
    bool Is_Intersect, Retain;

    for (auto &&solid : interfaces[lev])
    {
        int &N_Intercept = solid->N_Intercept();
        N_Intercept = 0;

        int l = 0;
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
            amrex::Array4<int> const &pmask_temp = PMaskTemp[lev].array(mfi);
            //amrex::Array4<int> const &indicator = Indicator.array(mfi);
            amrex::Array4<amrex::Real const> const &psi = solid->Psi().const_array(mfi);

            auto &icpt_data = solid->getInterceptData()[mfi];

            //! NOTE : before computing intercept data and adding it to vector
            //!        we should clear already present data if any
            //!        otherwise in each iteration new interceptData will be added to vector
            //!        and it will keep on growing

            if (!icpt_data.empty())
            {
                icpt_data.clear();
                // icpt_data.shrink_to_fit();
            }
            else
            {
                icpt_data.reserve(100);
            }

            //! we need intercept data at 1 grown box
            //! rather than communicating later.. just compute on grown box
            //! this will add only few extra cells to be computed (1 or 2 in a direction)
            amrex::Box gbx(bx);
            gbx.grow(1);

            /// take intersection with domain box as we do not want to compute for cells outside domain
            amrex::Box isect = gbx & geom[lev].Domain();

            amrex::ParallelFor(isect,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                if (psi(i, j, k) >= 0.0)
                {
                    pmask(i, j, k) = 0;
                    Is_Intersect = false;
                    int i_ = 0;
                    InterceptData idata;

                    /// check 6 nbrs
                    if (psi(i - 1, j, k) < 0.0)
                    {
                        Is_Intersect = true;
                        frac = psi(i, j, k) / (psi(i, j, k) - psi(i - 1, j, k));

                        if (CUBIC_SOLVE)
                        {
                            frac = frac - 1.0;
                            cu_ = Cubic_Solve(frac, psi(i - 2, j, k), psi(i - 1, j, k), psi(i, j, k), psi(i + 1, j, k));
                            frac = frac + 1.0;
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nX Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac < 0.0 || frac > 1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: i,i-1" << psi(i, j, k) / (psi(i, j, k) - psi(i - 1, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i - 2, j, k) << "\t" << psi(i - 1, j, k) << "\t" << psi(i, j, k) << "\t" << psi(i + 1, j, k) << "\n";
                            exit(1);
                        }
                        idata.type_[i_] = 0;
                        idata.frac_[i_] = frac;
                        // Note we are not storing curvature or normals
                        // This can lead to redundant calculations at
                        // overlapping nodes but memory requirement will be low
                        Compute_Normal_Curvature(dPsi_L, Curv_L, i - 1, j, k, psi, dx[0], dx, prob_lo);
                        Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[0], dx, prob_lo);

                        idata.psix_[i_] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                        idata.psiy_[i_] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                        idata.psiz_[i_] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                        idata.kappa_[i_] = frac * Curv_L + (1.0 - frac) * Curv_R;
                        i_++;
                    }

                    if (psi(i + 1, j, k) < 0.0)
                    {
                        Is_Intersect = true;
                        frac = psi(i, j, k) / (psi(i + 1, j, k) - psi(i, j, k));
                        if (CUBIC_SOLVE)
                        {
                            cu_ = Cubic_Solve(frac, psi(i - 1, j, k), psi(i, j, k), psi(i + 1, j, k), psi(i + 2, j, k));
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nX Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac > 0.0 || frac < -1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: i,i+1" << psi(i, j, k) / (psi(i + 1, j, k) - psi(i, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i - 1, j, k) << "\t" << psi(i, j, k) << "\t" << psi(i + 1, j, k) << "\t" << psi(i + 2, j, k) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ == 1)
                        {
                            Retain = false;
                            distance = fabs(frac - idata.frac_[0]);
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;

                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 0;
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[0], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i + 1, j, k, psi, dx[0], dx, prob_lo);

                                idata.psix_[i_] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            else
                            {
                                /// latest data will be in index 0
                                idata.type_[i_] = idata.type_[i_ - 1];
                                idata.frac_[i_] = idata.frac_[i_ - 1];
                                idata.psix_[i_] = idata.psix_[i_ - 1];
                                idata.psiy_[i_] = idata.psiy_[i_ - 1];
                                idata.psiz_[i_] = idata.psiz_[i_ - 1];
                                idata.kappa_[i_] = idata.kappa_[i_ - 1];

                                idata.type_[i_ - 1] = 0;
                                idata.frac_[i_ - 1] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[0], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i + 1, j, k, psi, dx[0], dx, prob_lo);
                                idata.psix_[i_ - 1] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_ - 1] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_ - 1] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_ - 1] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            i_++;
                        }
                    }

                    if (psi(i, j - 1, k) < 0.0)
                    {
                        Is_Intersect = true;
                        frac = psi(i, j, k) / (psi(i, j, k) - psi(i, j - 1, k));
                        if (CUBIC_SOLVE)
                        {
                            frac = frac - 1.0;
                            cu_ = Cubic_Solve(frac, psi(i, j - 2, k), psi(i, j - 1, k), psi(i, j, k), psi(i, j + 1, k));
                            frac = frac + 1.0;
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nY Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac < 0.0 || frac > 1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: j,j-1" << psi(i, j, k) / (psi(i, j, k) - psi(i, j - 1, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j - 2, k) << "\t" << psi(i, j - 1, k) << "\t" << psi(i, j, k) << "\t" << psi(i, j + 1, k) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;

                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 1; // 1 for y..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j - 1, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[i_] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[i_] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[i_] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[i_] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            else
                            {
                                for (int j_ = i_; j_ > 0; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];
                                }
                                
                                idata.type_[0] = 1; // 1 for y..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j - 1, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[0] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[0] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[0] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[0] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            i_++;
                        }
                    }

                    if (psi(i, j + 1, k) < 0.0)
                    {
                        Is_Intersect = true;
                        frac = psi(i, j, k) / (psi(i, j + 1, k) - psi(i, j, k));
                        if (CUBIC_SOLVE)
                        {
                            cu_ = Cubic_Solve(frac, psi(i, j - 1, k), psi(i, j, k), psi(i, j + 1, k), psi(i, j + 2, k));
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nY Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac > 0.0 || frac < -1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: j,j+1" << psi(i, j, k) / (psi(i, j + 1, k) - psi(i, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j - 1, k) << "\t" << psi(i, j, k) << "\t" << psi(i, j + 1, k) << "\t" << psi(i, j + 2, k) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            
                            if(idata.type_[0] == 0)
                            {
                                distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            }
                            else 
                            {
                                distance = fabs(frac - idata.frac_[0]);
                            }
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;
                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 1; // 1 for y..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j + 1, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[i_] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            else
                            {
                                for(int j_ = i_ ; j_ > 0 ; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];

                                }
                                
                                idata.type_[0] = 1; // 1 for y..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[1], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j + 1, k, psi, dx[1], dx, prob_lo);
                                idata.psix_[0] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[0] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[0] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[0] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            i_++;
                        }
                    }

                    if (psi(i, j, k - 1) < 0.0)
                    {
                        Is_Intersect = true;
                        frac = psi(i, j, k) / (psi(i, j, k) - psi(i, j, k - 1));
                        if (CUBIC_SOLVE)
                        {
                            frac = frac - 1.0;
                            cu_ = Cubic_Solve(frac, psi(i, j, k - 2), psi(i, j, k - 1), psi(i, j, k), psi(i, j, k + 1));
                            frac = frac + 1.0;
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nZ Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac < 0.0 || frac > 1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: k,k-1" << psi(i, j, k) / (psi(i, j, k) - psi(i, j, k - 1)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j, k - 2) << "\t" << psi(i, j, k - 1) << "\t" << psi(i, j, k) << "\t" << psi(i, j, k + 1) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            if (idata.type_[0] == 0 || idata.type_[0] == 1)
                            {
                                distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            }
                            else
                            {
                                distance = fabs(frac - idata.frac_[0]);
                            }
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;

                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 2; // 2 for z..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k - 1, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[2], dx, prob_lo);
                                idata.psix_[i_] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[i_] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[i_] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[i_] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            else
                            {
                                for (int j_ = i_; j_ > 0; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];
                                }
                                
                                idata.type_[0] = 2; // 2 for z..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k - 1, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k, psi, dx[2], dx, prob_lo);
                                idata.psix_[0] = frac * dPsi_L[0] + (1.0 - frac) * dPsi_R[0];
                                idata.psiy_[0] = frac * dPsi_L[1] + (1.0 - frac) * dPsi_R[1];
                                idata.psiz_[0] = frac * dPsi_L[2] + (1.0 - frac) * dPsi_R[2];
                                idata.kappa_[0] = frac * Curv_L + (1.0 - frac) * Curv_R;
                            }
                            i_++;
                        }
                    }
                    
                    if (psi(i, j, k + 1) < 0.0)
                    {
                        Is_Intersect = true;
                        frac = psi(i, j, k) / (psi(i, j, k + 1) - psi(i, j, k));
                        if (CUBIC_SOLVE)
                        {
                            cu_ = Cubic_Solve(frac, psi(i, j, k - 1), psi(i, j, k), psi(i, j, k + 1), psi(i, j, k + 2));
                            if (cu_ == -1)
                            {
                                amrex::PrintToFile("log") << "\nZ Intercept: " << frac << "\n";
                                exit(1);
                            }
                        }
                        // sanity check....
                        if (frac > 0.0 || frac < -1.0)
                        {
                            amrex::PrintToFile("log") << "\nIntercept out of bounds!" << frac << "\n";
                            amrex::PrintToFile("log") << "frac linear: k,k+1" << psi(i, j, k) / (psi(i, j, k + 1) - psi(i, j, k)) << "\n";
                            amrex::PrintToFile("log") << psi(i, j, k - 1) << "\t" << psi(i, j, k) << "\t" << psi(i, j, k + 1) << "\t" << psi(i, j, k + 2) << "\n";
                            exit(1);
                        }
                        // check for the distance....
                        if (i_ > 0)
                        {
                            Retain = false;
                            
                            if(idata.type_[0] == 0 || idata.type_[0] == 1)
                            {
                                distance = sqrt(frac * frac + idata.frac_[0] * idata.frac_[0]); // even if i_ = 2, 1 and 0 will be sorted. therefore compare only with index 0.
                            }
                            else 
                            {
                                distance = fabs(frac - idata.frac_[0]);
                            }
                            if (distance > dist_TOL)
                                Retain = true;
                        }
                        else
                            Retain = true;
                        if (Retain)
                        {
                            if ((i_ == 0) || (fabs(frac) > fabs(idata.frac_[0])))
                            {
                                idata.type_[i_] = 2; // 2 for z..
                                idata.frac_[i_] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k + 1, psi, dx[2], dx, prob_lo);
                                idata.psix_[i_] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[i_] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[i_] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[i_] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            else
                            {
                                for(int j_ = i_ ; j_ > 0 ; j_--)
                                {
                                    idata.type_[j_] = idata.type_[j_ - 1];
                                    idata.frac_[j_] = idata.frac_[j_ - 1];
                                    idata.psix_[j_] = idata.psix_[j_ - 1];
                                    idata.psiy_[j_] = idata.psiy_[j_ - 1];
                                    idata.psiz_[j_] = idata.psiz_[j_ - 1];
                                    idata.kappa_[j_] = idata.kappa_[j_ - 1];

                                }
                                
                                idata.type_[0] = 2; // 2 for z..
                                idata.frac_[0] = frac;
                                Compute_Normal_Curvature(dPsi_L, Curv_L, i, j, k, psi, dx[2], dx, prob_lo);
                                Compute_Normal_Curvature(dPsi_R, Curv_R, i, j, k + 1, psi, dx[2], dx, prob_lo);
                                idata.psix_[0] = -frac * dPsi_R[0] + (1.0 + frac) * dPsi_L[0];
                                idata.psiy_[0] = -frac * dPsi_R[1] + (1.0 + frac) * dPsi_L[1];
                                idata.psiz_[0] = -frac * dPsi_R[2] + (1.0 + frac) * dPsi_L[2];
                                idata.kappa_[0] = -frac * Curv_R + (1.0 + frac) * Curv_L;
                            }
                            i_++;
                        }
                    }

                    if (Is_Intersect)
                    {
                        pmask(i, j, k) = 2;
                        idata.cellid_ = amrex::IntVect(AMREX_D_DECL(i, j, k));
                        idata.n_intercepts = i_;
                        //indicator(i, j, k) = l;

                        //! 31/12/2023
                        //! Regularization of the curvaure
                        if (do_curvature_regularization)
                            RegularizeCurvature(idata, dx);

                        N_Intercept++;
                        l++;

                        /// add idata to icpt_data vect
                        icpt_data.push_back(std::move(idata));
                    }
                }
                pmask_temp(i, j, k) = pmask(i, j, k);
            });

            icpt_data.shrink_to_fit();
        }
        amrex::ParallelDescriptor::ReduceIntSum(N_Intercept);
    }

    PMaskBC(lev);

    for (int outer = 0; outer < LAYERS; outer++)
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
            amrex::Array4<int> const &pmask_temp = PMaskTemp[lev].array(mfi);
            auto &Index_Additional_Layers = Index_Additional_Layers_LD[lev][mfi];

            if (!Index_Additional_Layers[outer].empty())
            {
                Index_Additional_Layers[outer].clear();
                // Index_Additional_Layers[outer].shrink_to_fit();
            }
            else
            {
                Index_Additional_Layers[outer].reserve(100);
            }
            
            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (pmask_temp(i,j,k) == 0)
                {
                    if (outer == 0)
                    {
                        if
                        (
                            pmask_temp(i+1,j,k) == 1 || pmask_temp(i-1,j,k) == 1 || 
                            pmask_temp(i,j+1,k) == 1 || pmask_temp(i,j-1,k) == 1 || 
                            pmask_temp(i,j,k+1) == 1 || pmask_temp(i,j,k-1) == 1
                        ) 
                        {
                            amrex::PrintToFile("log") << "\n Detected a problem with PMask \n"
                                           << "PMasks assigned one and zero are neighbors\n";
                            exit(1);
                        }
                        else if 
                        (
                            pmask_temp(i+1,j,k) > 1 || pmask_temp(i-1,j,k) > 1 || 
                            pmask_temp(i,j+1,k) > 1 || pmask_temp(i,j-1,k) > 1 ||
                            pmask_temp(i,j,k+1) > 1 || pmask_temp(i,j,k-1) > 1
                        )
                        {
                            pmask(i, j, k) = 100;
                            amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                            Index_Additional_Layers[outer].push_back(std::move(iv));
                        }
                    }
                    else
                    {
                        if 
                        (
                            pmask_temp(i + 1, j, k) == 99+outer || pmask_temp(i - 1, j, k) == 99+outer || 
                            pmask_temp(i, j + 1, k) == 99+outer || pmask_temp(i, j - 1, k) == 99+outer ||
                            pmask_temp(i, j, k + 1) == 99+outer || pmask_temp(i, j, k - 1) == 99+outer
                        )
                        {
                            pmask(i, j, k) = 100+outer;
                            amrex::IntVect iv(AMREX_D_DECL(i, j, k));
                            Index_Additional_Layers[outer].push_back(std::move(iv));
                        }
                    }
                }
            });

            Index_Additional_Layers[outer].shrink_to_fit();
        }

        amrex::iMultiFab::Copy(PMaskTemp[lev], PMask[lev], 0, 0, 1, 0);
        PMaskBC(lev);
    }

    /// UMask
    UMask[lev].setVal(1);
    for(amrex::MFIter mfi(UMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<int> const &umask = UMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (pmask(i, j, k) != 1 && pmask(i - 1, j, k) != 1)
            {
                umask(i, j, k) = 0;
            }
        });
    }
    UMask[lev].FillBoundary();

    /// VMask
    VMask[lev].setVal(1);
    for(amrex::MFIter mfi(VMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<int> const &vmask = VMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (pmask(i, j, k) != 1 && pmask(i, j - 1, k) != 1)
            {
                vmask(i, j, k) = 0;
            }
        });
    }
    VMask[lev].FillBoundary();

    /// VMask
    WMask[lev].setVal(1);
    for(amrex::MFIter mfi(WMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<int> const &wmask = WMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (pmask(i, j, k) != 1 && pmask(i, j, k - 1) != 1)
            {
                wmask(i, j, k) = 0;
            }
        });
    }
    WMask[lev].FillBoundary();
}

void incFSI::SetInterfacePressureVel(int lev)
{
    amrex::Real mu_ = 1.0;
    int p = 0;
    for (auto &&solid : interfaces[lev])
    {
        bool is_bubble = false;
        if (solid->isAdvectLS())
        {
            //! check if the interface name contains bubble
            is_bubble = solid->name().find("bubble") != std::string::npos;
            if (is_bubble)
            {
                P_interface[p] = P_interface0[p] * pow((solid->Volume_0() / solid->Volume()), Polytropic_Index);
            }
            else
            {
                // P_interface[p] = P_interface0[p];
                P_interface[p] = P_interface0[p] * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * Time));
            }
        }
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            auto &icpt_data = solid->getInterceptData()[mfi];

            for (auto &&idt : icpt_data)
            {
                for (int ni = 0; ni < idt.n_intercepts; ni++)
                {
                    idt.P[ni] = P_interface[p] + SIGMA * idt.kappa_[ni] + mu_ * idt.norm_shear_[ni];
                }
            }
        }
        p++;
    }
}

// using ghostPressure, CLS and LS class
void incFSI::FillInGhost(int lev)
{
    BL_PROFILE("FillInGhostCLS()");

    /// fill internal ghost values for pressure
    Pressure[lev].FillBoundary();

    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        ghost_P.setInterfaceBCType(p_int_bc[nsolid]);

        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);
            amrex::Array4<amrex::Real> const &P = Pressure[lev].array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            for (auto &&idt : icpt_data)
            {
                ghost_P.setInterfaceData(idt, pmask, P, grids[lev], dx, prob_lo);

                idt.Interpolation_weights.resize(ghost_P.getNTotal());

                ghost_P.fillGhostAndComputeWeights(P, idt);
            }
        }
        nsolid++;
    }

    /// as pressure values are updated
    /// fill the internal ghost values
    Pressure[lev].FillBoundary();
}

void incFSI::FillInVelocityComponents(int lev)
{
    BL_PROFILE("FillInVelocityComponents()");

    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(U[lev]); mfi.isValid(); ++mfi)
        {
            amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);
            amrex::Array4<amrex::Real> const &Vel = U[lev].array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            for (auto &&idt : icpt_data)
            {
                ghost_U.fillGhostVelocity(idt, pmask, Vel, grids[lev], dx, prob_lo, Mu);

                bool contains_nan = false;
                {
                    amrex::Real ug = Vel(idt.cellid_, 0);
                    amrex::Real vg = Vel(idt.cellid_, 1);
                    amrex::Real wg = Vel(idt.cellid_, 2);
                    if (std::isnan(ug) || std::isinf(ug))
                    {
                        contains_nan = true;
                    }
                    else if (std::isnan(vg) || std::isinf(vg))
                    {
                        contains_nan = true;
                    }
                    else if (std::isnan(wg) || std::isinf(wg))
                    {
                        contains_nan = true;
                    }

                    if (contains_nan)
                    {
                        ERROR_LOG
                            << "incFSI::FillInVelocityComponents:\ninf/nan in ghost vel"
                            << "\tcell:" << idt.cellid_ << "\n"
                            << "\t" << ug << ", " << vg << ", " << wg << "\n";
                        exit(1);
                    }
                }
            }
        }
    }

    CollocatedVelBoundaryConditions(lev);

    for (int outer = 0; outer < LAYERS; outer++)
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
            amrex::Array4<amrex::Real> const &Vel = U[lev].array(mfi);
            auto &Index_Additional_Layers = Index_Additional_Layers_LD[lev][mfi];

            for (auto &&cell : Index_Additional_Layers[outer])
            {
                ghost_U.setOuterLayerData(outer, cell, pmask, Vel, dx, prob_lo);
                ghost_U.fillOuterLayerVelocity(outer, cell, Vel);
            }
        }
        CollocatedVelBoundaryConditions(lev);
    }
}

void incFSI::ComputeForces(int RKStage)
{
    if (computeFourier)
    {
        ComputeForcesAndFourier(RKStage);
        return;
    }

    int lev = finest_level;

    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    //! define a struct of required data so that the sorting can be efficient
    struct cut_face_data
    {
        amrex::Real x_loc, y_loc, p_loc, x_visc_loc, y_visc_loc, nx_loc, ny_loc;
        int tag; // 0 if ghost, 1 if valid
    };

    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        solid->FPx = 0.0;
        solid->FPy = 0.0;
        solid->FVx = 0.0;
        solid->FVy = 0.0;
        solid->MomP_z = 0.0;
        solid->MomV_z = 0.0;
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &P = Pressure[lev].const_array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! compute force only if any cut cells are present
            if (!icpt_data.empty())
            {
                // each cut cell will have atleast 1 cut.. so reserve that much space
                int npts = icpt_data.size();
                std::vector<cut_face_data> cfdata_vec;
                cfdata_vec.reserve(npts);

                bool ghost_cut_present = false;

                //! collect cut data in vector
                for (auto &&idt : icpt_data)
                {
                    if (!bx.contains(idt.cellid_))
                    {
                        ghost_cut_present = true;
                    }

                    for (int i = 0; i < idt.n_intercepts; i++)
                    {
                        int i0 = idt.cellid_[0], j0 = idt.cellid_[1], k0 = 0;
                        cut_face_data cfdata;
                        if (idt.type_[i] == 0)
                        {
                            cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5 - idt.frac_[i]);
                            cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5);

                            //! P_Int using wt avg if Do not want Least-Squares
                            if (!PInt_LS)
                            {
                                if (idt.frac_[i] > 0.0)
                                {
                                    idt.P_Int[i] = idt.frac_[i] * P(i0 - 1, j0, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                }
                                else
                                {
                                    idt.P_Int[i] = -idt.frac_[i] * P(i0 + 1, j0, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                }
                            }
                        }
                        else if (idt.type_[i] == 1)
                        {
                            cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5);
                            cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5 - idt.frac_[i]);

                            //! P_Int using wt avg if Do not want Least-Squares
                            if (!PInt_LS)
                            {
                                if (idt.frac_[i] > 0.0)
                                {
                                    idt.P_Int[i] = idt.frac_[i] * P(i0, j0 - 1, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                }
                                else
                                {
                                    idt.P_Int[i] = -idt.frac_[i] * P(i0, j0 + 1, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                }
                            }                            
                        }
                        cfdata.p_loc = idt.P_Int[i];
                        cfdata.x_visc_loc = idt.X_Visc_Int[i];
                        cfdata.y_visc_loc = idt.Y_Visc_Int[i];

                        amrex::Real nx = idt.psix_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                        amrex::Real ny = idt.psiy_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                        cfdata.nx_loc = nx;
                        cfdata.ny_loc = ny;

                        //! add tag for ghost and valid cut
                        if (bx.contains(idt.cellid_))
                        {
                            cfdata.tag = 1;
                        }
                        else
                        {
                            cfdata.tag = 0;
                        }

                        cfdata_vec.push_back(std::move(cfdata));
                    }
                }

                //! sort all collected values
                amrex::Real delx, dely, dist;
                {
                    unsigned int i0 = 0;
                    for (size_t j = 0; j < cfdata_vec.size() - 1; j++)
                    {
                        amrex::Real dist_min = 1.0e10;
                        for (size_t i = j; i < cfdata_vec.size() - 1; i++)
                        {
                            delx = cfdata_vec[i + 1].x_loc - cfdata_vec[j].x_loc;
                            dely = cfdata_vec[i + 1].y_loc - cfdata_vec[j].y_loc;
                            dist = std::hypot(delx, dely);
                            if (dist < dist_min)
                            {
                                dist_min = dist;
                                i0 = i + 1;
                            }
                        }
    
                        if (i0 != j + 1)
                        {
                            std::swap(cfdata_vec[j + 1], cfdata_vec[i0]);
                        }
                    }
                }

                //! if the sorting begins at some intermediate pt and we move in certain direction
                //! find distance between pts.. if it is > 2*dx => there is change of dir
                //! => all entries after that pt should be before 1st pt.. (as those will be on other side of begining pt)
                //! this is needed only if interface is divided by boxes .. so check if ghost present
                if (ghost_cut_present)
                {
                    amrex::Real dist_max = 2.0 * dx[0];
                    unsigned int i0 = 0;
                    for (size_t j = 0; j < cfdata_vec.size() - 1; j++)
                    {
                        delx = cfdata_vec[j].x_loc - cfdata_vec[j + 1].x_loc;
                        dely = cfdata_vec[j].y_loc - cfdata_vec[j + 1].y_loc;
                        dist = std::hypot(delx, dely);
                        if (dist > dist_max)
                        {
                            dist_max = dist;
                            i0 = j;
                        }
                    }

                    //! check the i0+1 pt and 0th pt dist
                    amrex::Real dist = std::hypot(cfdata_vec[i0 + 1].x_loc - cfdata_vec[0].x_loc, cfdata_vec[i0 + 1].y_loc - cfdata_vec[0].y_loc);

                    if (dist < 2.0 * dx[0]) //! => the 0th pt and i0 + 1 pts should be nbrs
                    {
                        std::vector<cut_face_data> cfdata_vec_temp(cfdata_vec.size());
                        int n = 0;
                        //! place the last entries in reverse order at the begining
                        for (size_t i = cfdata_vec.size() - 1; i > i0; i--)
                        {
                            cfdata_vec_temp[n] = cfdata_vec[i];
                            n++;
                        }

                        for (size_t i = 0; i <= i0; i++)
                        {
                            cfdata_vec_temp[i + n] = cfdata_vec[i];
                        }
                        //! copy temp data to cfdata_vec
                        cfdata_vec = cfdata_vec_temp;
                    }
                }

                //! compute forces
                //! if the interface is divided by boxes there will be ghost data present
                //! 1st and last will belong to ghost
                //! if any additional then check tag
                if (ghost_cut_present)
                {
                    for (size_t i = 1; i < cfdata_vec.size() - 1; i++)
                    {
                        if (cfdata_vec[i].tag == 1)
                        {
                            amrex::Real ds1 = 0.0, ds2 = 0.0;

                            ds1 = std::hypot(cfdata_vec[i + 1].x_loc - cfdata_vec[i].x_loc, cfdata_vec[i + 1].y_loc - cfdata_vec[i].y_loc);
                            ds2 = std::hypot(cfdata_vec[i].x_loc - cfdata_vec[i - 1].x_loc, cfdata_vec[i].y_loc - cfdata_vec[i - 1].y_loc);

                            amrex::Real fact = (ds1 + ds2) * 0.5;
                            amrex::Real fpx = cfdata_vec[i].p_loc * cfdata_vec[i].nx_loc * fact;
                            amrex::Real fpy = cfdata_vec[i].p_loc * cfdata_vec[i].ny_loc * fact;
                            amrex::Real fvx = cfdata_vec[i].x_visc_loc * fact;
                            amrex::Real fvy = cfdata_vec[i].y_visc_loc * fact;

                            solid->FPx += fpx;
                            solid->FPy += fpy;
                            solid->FVx -= fvx;
                            solid->FVy -= fvy;
                            solid->MomP_z += (cfdata_vec[i].x_loc - solid->Xcp()) * fpy;
                            solid->MomP_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * fpx;
                            solid->MomV_z += (cfdata_vec[i].x_loc - solid->Xcp()) * (-fvy);
                            solid->MomV_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * (-fvx);
                        }
                    }
                }
                //! if the entire interface is within a single box => no ghost data
                //! and the 1st and last cuts are the nbrs
                else
                {
                    for (size_t i = 0; i < cfdata_vec.size(); i++)
                    {
                        amrex::Real ds1 = 0.0, ds2 = 0.0;

                        if (i == 0)
                        {
                            ds2 = std::hypot(cfdata_vec[i].x_loc - cfdata_vec[cfdata_vec.size() - 1].x_loc, cfdata_vec[i].y_loc - cfdata_vec[cfdata_vec.size() - 1].y_loc);
                        }
                        else
                        {
                            ds2 = std::hypot(cfdata_vec[i].x_loc - cfdata_vec[i - 1].x_loc, cfdata_vec[i].y_loc - cfdata_vec[i - 1].y_loc);
                        }
                        if (i == cfdata_vec.size() - 1)
                        {
                            ds1 = std::hypot(cfdata_vec[0].x_loc - cfdata_vec[i].x_loc, cfdata_vec[0].y_loc - cfdata_vec[i].y_loc);
                        }
                        else
                        {
                            ds1 = std::hypot(cfdata_vec[i + 1].x_loc - cfdata_vec[i].x_loc, cfdata_vec[i + 1].y_loc - cfdata_vec[i].y_loc);
                        }

                        amrex::Real fact = (ds1 + ds2) * 0.5;
                        amrex::Real fpx = cfdata_vec[i].p_loc * cfdata_vec[i].nx_loc * fact;
                        amrex::Real fpy = cfdata_vec[i].p_loc * cfdata_vec[i].ny_loc * fact;
                        amrex::Real fvx = cfdata_vec[i].x_visc_loc * fact;
                        amrex::Real fvy = cfdata_vec[i].y_visc_loc * fact;

                        solid->FPx += fpx;
                        solid->FPy += fpy;
                        solid->FVx -= fvx;
                        solid->FVy -= fvy;
                        solid->MomP_z += (cfdata_vec[i].x_loc - solid->Xcp()) * fpy;
                        solid->MomP_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * fpx;
                        solid->MomV_z += (cfdata_vec[i].x_loc - solid->Xcp()) * (-fvy);
                        solid->MomV_z -= (cfdata_vec[i].y_loc - solid->Ycp()) * (-fvx);
                    }
                }
            }
        }
        //! sum forces computed over all procs
        amrex::ParallelDescriptor::ReduceRealSum(solid->FPx);
        amrex::ParallelDescriptor::ReduceRealSum(solid->FPy);
        amrex::ParallelDescriptor::ReduceRealSum(solid->FVx);
        amrex::ParallelDescriptor::ReduceRealSum(solid->FVy);
        amrex::ParallelDescriptor::ReduceRealSum(solid->MomP_z);
        amrex::ParallelDescriptor::ReduceRealSum(solid->MomV_z);

        std::string force_file = "Output/forces_" + std::to_string(nsolid) + ".dat";
        if (amrex::ParallelDescriptor::IOProcessor() && RKStage == 2)
        {
            std::ofstream ofs(force_file, std::ofstream::out | std::ofstream::app);
            ofs.flags(std::ios::dec | std::ios::scientific);
            ofs.precision(6);
            ofs << Time << "\t" << solid->FPx << "\t" << solid->FPy << "\t"
                << solid->FVx << "\t" << solid->FVy << "\t"
                << solid->MomP_z << "\t" << solid->MomV_z << "\t"
                << solid->ddt_xcp() << "\t" << solid->ddt_ycp() << "\t" << solid->ddt_thetacp() << "\t" 
                << solid->Xcp() << "\t" << solid->Ycp() << "\t" << solid->Thetacp() << "\n";

            ofs.close();
        }

        nsolid++;
    }
}

//! NOT USED
void incFSI::ComputeForcesAndFourier(int RKStage)
{
    /*
    const amrex::Real *prob_lo = geom_.ProbLo();
    const amrex::Real *dx = geom_.CellSize();

    //! define a struct of required data so that the sorting can be efficient
    struct cut_face_data
    {
        amrex::Real x_loc, y_loc, p_loc, x_visc_loc, y_visc_loc, nx_loc, ny_loc;
    };

    int nsolid = 0;
    for (auto &&solid : interfaces)
    {
        solid->FPx = 0.0;
        solid->FPy = 0.0;
        solid->FVx = 0.0;
        solid->FVy = 0.0;
        solid->MomP_z = 0.0;
        solid->MomV_z = 0.0;

        //! total no of cut pts on a process
        int ncuts = 0;
        int local_npts = 0;
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! this will include ghost cuts also..
            if (!icpt_data.empty())
            {
                ncuts += icpt_data.size();
            }
        }

        std::vector<cut_face_data> cfdata_vec;
        cfdata_vec.reserve(ncuts);

        //! collect local cut face data into vector
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! compute force only if any cut cells are present
            if (!icpt_data.empty())
            {
                //! collect cut data in vector
                for (auto &&idt : icpt_data)
                {
                    //! exclude the ghost cut cells
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            int i0 = idt.cellid_[0], j0 = idt.cellid_[1], k0 = 0;
                            cut_face_data cfdata;
                            if (idt.type_[i] == 0)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5 - idt.frac_[i]);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0 - 1, j0, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0 + 1, j0, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            else if (idt.type_[i] == 1)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5 - idt.frac_[i]);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0, j0 - 1, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0, j0 + 1, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            cfdata.p_loc = idt.P_Int[i];
                            cfdata.x_visc_loc = idt.X_Visc_Int[i];
                            cfdata.y_visc_loc = idt.Y_Visc_Int[i];

                            amrex::Real nx = idt.psix_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            amrex::Real ny = idt.psiy_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            cfdata.nx_loc = nx;
                            cfdata.ny_loc = ny;

                            cfdata_vec.push_back(std::move(cfdata));
                            local_npts++;
                        }
                    }
                }
            }
        }

        //! collect all cfdata_vec into I/O process !//
        int global_npts;
        int nprocs = amrex::ParallelDescriptor::NProcs();
        MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();
        std::vector<cut_face_data> cfdata_global;

        {
            //! get total number of cuts
            MPI_Allreduce(&local_npts, &global_npts, 1, MPI_INT, MPI_SUM, globalComm);

            //! array of local number of cuts
            int local_size_per_proc[nprocs];
            MPI_Allgather(&local_npts, 1, MPI_INT, local_size_per_proc, 1, MPI_INT, globalComm);

            //! the begining index on each process
            int disp[nprocs];
            int proc_begin_ = 0;
            for (int i = 0; i < amrex::ParallelDescriptor::MyProc(); ++i)
            {
                proc_begin_ += local_size_per_proc[i];
            }
            MPI_Allgather(&proc_begin_, 1, MPI_INT, disp, 1, MPI_INT, globalComm);

            //! as we are transfering struct... need a custum data type
            // 1- Here, create all the properties to call MPI_Type_create_struct
            int ndata = 7;
            MPI_Aint displacements[ndata] = {
                offsetof(cut_face_data, x_loc),
                offsetof(cut_face_data, y_loc),
                offsetof(cut_face_data, p_loc),
                offsetof(cut_face_data, x_visc_loc),
                offsetof(cut_face_data, y_visc_loc),
                offsetof(cut_face_data, nx_loc),
                offsetof(cut_face_data, ny_loc)
            };
            int block_lengths[ndata] = {1, 1, 1, 1, 1, 1, 1};
            MPI_Datatype types[ndata] = {
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE
            };
            MPI_Datatype custom_dt;

            // 2- Create the type, and commit it
            MPI_Type_create_struct(ndata, block_lengths, displacements, types, &custom_dt);
            MPI_Type_commit(&custom_dt);

            //! gather all data on I/o process
            //! the last and first entry is same so global_npts + 1 size
            cfdata_global.resize(global_npts + 1);
            MPI_Gatherv(cfdata_vec.data(), local_npts, custom_dt, 
                        cfdata_global.data(), local_size_per_proc, disp, custom_dt, 
                        amrex::ParallelDescriptor::IOProcessorNumber(), globalComm);

        }

        //! compute forces and Fourier terms on I/O process
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            amrex::RealArray origin = solid->getOrigin();

            amrex::Real dist_min = 1.0E10;
            amrex::Real dist, delx, dely;
            std::vector<amrex::Real> Len_loc(global_npts + 1);
            int j_ = -100;
            int NUM_TOTAL = global_npts;
            for (int i = 0; i < NUM_TOTAL; i++)
            {
                delx = (cfdata_global[i].x_loc - origin[0]);
                dely = (cfdata_global[i].y_loc - origin[1]);
                dist = std::hypot(delx, dely);

                // only for points *above* the axis.....
                if (dely * cos(solid->Thetacp()) - delx * sin(solid->Thetacp()) > 0)
                {
                    if (dist < dist_min)
                    {
                        dist_min = dist;
                        j_ = i;
                    }
                }
            }
            if (j_ < 0)
            {
                amrex::PrintToFile("log") << "\nProblem finding closest neighbor to axis.\n";
                amrex::PrintToFile("log") << "origin : (" << origin[0] << ", " << origin[1] << ")\n";
                amrex::PrintToFile("log") << "The index found is j_ " << j_ << "\n";
                amrex::PrintToFile("log") << dist << "\t" << dist_min << "\n";
                exit(1);
            }
            else if (j_ != 0)
            {
                std::swap(cfdata_global[0], cfdata_global[j_]);
            }

            Len_loc[0] = dist_min;
            j_ = 0;

            do
            {
                dist_min = 1.0E10;
                int i0 = -100;
                for (int i = j_; i < NUM_TOTAL - 1; i++)
                {
                    delx = (cfdata_global[i + 1].x_loc - cfdata_global[j_].x_loc);
                    dely = (cfdata_global[i + 1].y_loc - cfdata_global[j_].y_loc);
                    dist = std::hypot(delx, dely);
                    if (dist < dist_min)
                    {
                        dist_min = dist;
                        i0 = i + 1;
                    }
                }

                if (i0 != j_ + 1 && i0 > 0)
                {
                    std::swap(cfdata_global[j_+1], cfdata_global[i0]);
                }

                Len_loc[j_ + 1] = Len_loc[j_] + dist_min;
                j_++;

            } while (j_ < NUM_TOTAL-1);

            {
                delx = (cfdata_global[NUM_TOTAL - 1].x_loc - cfdata_global[0].x_loc);
                dely = (cfdata_global[NUM_TOTAL - 1].y_loc - cfdata_global[0].y_loc);
                Len_loc[NUM_TOTAL] = Len_loc[NUM_TOTAL - 1] + std::hypot(delx, dely);

                cfdata_global[NUM_TOTAL].x_loc = cfdata_global[0].x_loc;
                cfdata_global[NUM_TOTAL].y_loc = cfdata_global[0].y_loc;
                cfdata_global[NUM_TOTAL].p_loc = cfdata_global[0].p_loc;
                cfdata_global[NUM_TOTAL].x_visc_loc = cfdata_global[0].x_visc_loc;
                cfdata_global[NUM_TOTAL].y_visc_loc = cfdata_global[0].y_visc_loc;
                cfdata_global[NUM_TOTAL].nx_loc = cfdata_global[0].nx_loc;
                cfdata_global[NUM_TOTAL].ny_loc = cfdata_global[0].ny_loc;
            }

            //! Modal analysis
            // First find radius
            std::vector<double> Rad (NUM_TOTAL + 1);
            std::vector<double> theta (NUM_TOTAL + 1);
            std::vector<double> FPl_x (NUM_TOTAL + 1);
            std::vector<double> FPl_y (NUM_TOTAL + 1);
            std::vector<double> Fvl_x (NUM_TOTAL + 1);
            std::vector<double> Fvl_y (NUM_TOTAL + 1);
            std::vector<double> Moml_Pz (NUM_TOTAL + 1);
            std::vector<double> Moml_Vz (NUM_TOTAL + 1);

            for (int i = 0; i <= NUM_TOTAL; i++)
            {
                theta[i] = 2.0 * M_PI * Len_loc[i] / Len_loc[NUM_TOTAL];
                delx = cfdata_global[i].x_loc - solid->Xcp();
                dely = cfdata_global[i].y_loc - solid->Ycp();
                Rad[i] = std::hypot(delx, dely);
                // normal points inwards and hence the negative signs
                FPl_x[i] = cfdata_global[i].p_loc * cfdata_global[i].nx_loc;
                FPl_y[i] = cfdata_global[i].p_loc * cfdata_global[i].ny_loc;
                Fvl_x[i] = -cfdata_global[i].x_visc_loc;
                Fvl_y[i] = -cfdata_global[i].y_visc_loc;

                // normals are negative, moment is r X F = xF_y - yF_x
                Moml_Pz[i] = delx * FPl_y[i];
                Moml_Pz[i] -= dely * FPl_x[i];

                Moml_Vz[i] = delx * Fvl_y[i];
                Moml_Vz[i] -= dely * Fvl_x[i];
            }

            // Modal analysis begins...........
            if (2 * M + 1 > NUM_TOTAL)
            {
                amrex::PrintToFile("log") << "\nError in modal analysis, 2M+1 > NUM_TOTAL\n";
                exit(1);
            }

            // QR decomposition based.......
            double **Mat, *Vec_;
            Allocate_2D_R(Mat, NUM_TOTAL, 2 * M + 1);
            Vec_ = new double[NUM_TOTAL];

            for (int k = 0; k < NUM_TOTAL; k++)
            {
                Mat[k][0] = 1.0;
                for (int j = 1; j <= M; j++)
                {
                    Mat[k][j] = cos(j * theta[k]);
                    Mat[k][j + M] = sin(j * theta[k]);
                }
                Vec_[k] = cfdata_global[k].x_loc;
            }
            QRdcmp<double> QR(Mat, NUM_TOTAL, 2 * M + 1);

            QR.solve(Vec_, XSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].y_loc;
            QR.solve(Vec_, YSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].p_loc;
            QR.solve(Vec_, PSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = FPl_x[k];
            QR.solve(Vec_, FxpSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Fvl_x[k];
            QR.solve(Vec_, FxvSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = FPl_y[k];
            QR.solve(Vec_, FypSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Fvl_y[k];
            QR.solve(Vec_, FyvSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Moml_Pz[k];
            QR.solve(Vec_, MzpSol);
            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Moml_Vz[k];
            QR.solve(Vec_, MzvSol);

            solid->Fourier.FPx    = Len_loc[NUM_TOTAL] * FxpSol[0];
            solid->Fourier.FPy    = Len_loc[NUM_TOTAL] * FypSol[0];
            solid->Fourier.FVx    = Len_loc[NUM_TOTAL] * FxvSol[0];
            solid->Fourier.FVy    = Len_loc[NUM_TOTAL] * FyvSol[0];
            solid->Fourier.MomP_z = Len_loc[NUM_TOTAL] * MzpSol[0];
            solid->Fourier.MomV_z = Len_loc[NUM_TOTAL] * MzvSol[0];

            for (int i = 0; i < NUM_TOTAL; i++)
            {
                delete[] Mat[i];
            }
            delete[] Mat;
            delete[] Vec_;

            //! forces
            // Trapezoidal rule for forces...
            amrex::Real ds1, ds2;
            for (int i = 0; i < NUM_TOTAL; i++)
            {
                ds1 = Len_loc[i + 1] - Len_loc[i];
                if (i == 0)
                    ds2 = Len_loc[NUM_TOTAL] - Len_loc[NUM_TOTAL - 1];
                else
                    ds2 = Len_loc[i] - Len_loc[i - 1];

                // Note that normal points inward here.....
                amrex::Real fact = 0.5 * (ds1 + ds2);
                amrex::Real fpx = cfdata_global[i].p_loc * cfdata_global[i].nx_loc * fact;
                amrex::Real fpy = cfdata_global[i].p_loc * cfdata_global[i].ny_loc * fact;
                amrex::Real fvx = cfdata_global[i].x_visc_loc * fact;
                amrex::Real fvy = cfdata_global[i].y_visc_loc * fact;

                solid->FPx += fpx;
                solid->FPy += fpy;
                solid->FVx -= fvx;
                solid->FVy -= fvy;

                delx = cfdata_global[i].x_loc - solid->Xcp();
                dely = cfdata_global[i].y_loc - solid->Ycp();

                solid->MomP_z += delx * fpy;
                solid->MomP_z -= dely * fpx;
                solid->MomV_z += delx * (-fvy);
                solid->MomV_z -= dely * (-fvx);
            }

            std::string force_file = "Output/forces_F_" + std::to_string(nsolid) + ".dat";
            if (RKStage == 2)
            {
                std::ofstream ofs(force_file, std::ofstream::out | std::ofstream::app);
                ofs.flags(std::ios::dec | std::ios::scientific);
                ofs.precision(6);
                ofs << Time << "\t" << solid->FPx << "\t" << solid->FPy << "\t"
                    << solid->FVx << "\t" << solid->FVy << "\t"
                    << solid->MomP_z << "\t" << solid->MomV_z << "\t"
                    << solid->Fourier.FPx << "\t" << solid->Fourier.FPy << "\t"
                    << solid->Fourier.FVx << "\t" << solid->Fourier.FVy << "\t"
                    << solid->Fourier.MomP_z << "\t" << solid->Fourier.MomV_z << "\t"
                    << solid->ddt_xcp() << "\t" << solid->ddt_ycp() << "\t" << solid->ddt_thetacp() << "\t"
                    << solid->Xcp() << "\t" << solid->Ycp() << "\t" << solid->Thetacp() << "\n";

                ofs.close();
            }
        }

        //! bcast the values from I/O process to all processes
        int proc_id = amrex::ParallelDescriptor::IOProcessorNumber();
        amrex::ParallelDescriptor::Bcast(&solid->FPx, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->FPy, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->FVx, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->FVy, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->MomP_z, 1, proc_id);
        amrex::ParallelDescriptor::Bcast(&solid->MomV_z, 1, proc_id);

        nsolid++;
    }
    */
}

//! NOT USED
/*
void incFSI::CycleAverage()
{
    amrex::Real dissipation = 0.0;
    amrex::Real ux, uy, vx, vy;
    int MaxT = 1000;

    const amrex::Real *dx = geom_.CellSize();

    for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int const> const &mask = PMask.const_array(mfi);
        amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v.const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (mask(i, j, k) == 1)
            {
                ux = (xvel(i + 1, j, k) - xvel(i, j, k)) / dx[0];
                uy = 0.5 * (xvel(i, j + 1, k) - xvel(i, j - 1, k)) / dx[1] + 0.5 * (xvel(i + 1, j + 1, k) - xvel(i, j - 1, k)) / dx[1];
                vx = 0.5 * (yvel(i + 1, j + 1, k) - yvel(i - 1, j + 1, k)) / dx[0] + 0.5 * (yvel(i + 1, j, k) - yvel(i - 1, j, k)) / dx[0];
                vy = (yvel(i, j + 1, k) - yvel(i, j, k)) / dx[1];
                dissipation += 2.0 * (ux * ux + vy * vy) + (uy + vx) * (uy + vx);
            }
        });
    }
    dissipation *= dx[0] * dx[1] * Mu;

    //! get sum over all processors
    amrex::ParallelDescriptor::ReduceRealSum(dissipation);

    //! only on I/O process
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        amrex::Real ht;
        Time_init = Time_period * int(Time / Time_period);
        ht = (dt_curr + dt_next) / (2.0 * Time_period);

        if (fabs(Time_init - Time_final) < 0.5 * Time_period)
        {
            std::ofstream ofs("Output/Average.dat", std::ostream::out | std::ostream::app);
            ofs.flags(std::ostream::dec | std::ostream::scientific);
            ofs.precision(8);
            ofs << int(Time / Time_period) << "\t"
                << Av_dxdt << "\t" << Av_dydt << "\t"
                << Av_FPx << "\t" << Av_FPy << "\t"
                << Av_FVx << "\t" << Av_FVy << "\t"
                << Av_MomPz << "\t" << Av_MomVz << "\t"
                << Av_Power_FxP << "\t" << Av_Power_FyP << "\t"
                << Av_Power_FxV << "\t" << Av_Power_FyV << "\t"
                << Av_Power_MzP << "\t" << Av_Power_MzV << "\t"
                << Av_Dissipation << "\n";
            ofs.close();

            if (computeFourier)
            {
                std::string Favg_file = "Output/F-Interface" + std::to_string(Iter) + ".dat";

                std::ofstream ofsF(Favg_file, std::ostream::out);
                ofsF.flags(std::ostream::dec | std::ostream::scientific);
                ofsF.precision(8);
                amrex::Real thetai, xsi, ysi, Psi, fpxi, fpyi, fvxi, fvyi, Mompi, Momvi;
                for (int i = 0; i <= MaxT; i++)
                {
                    thetai = 2.0 * M_PI * i / double(MaxT);
                    xsi = X_Av[0];
                    ysi = Y_Av[0];
                    Psi = P_Av[0];
                    fpxi = Fxp_Av[0];
                    fpyi = Fyp_Av[0];
                    fvxi = Fxv_Av[0];
                    fvyi = Fyv_Av[0];
                    Mompi = Mzp_Av[0];
                    Momvi = Mzv_Av[0];
                    for (int j = 0; j <= M; j++)
                    {
                        xsi += X_Av[j] * cos(j * thetai) + X_Av[j + M] * sin(j * thetai);
                        ysi += Y_Av[j] * cos(j * thetai) + Y_Av[j + M] * sin(j * thetai);
                        Psi += P_Av[j] * cos(j * thetai) + P_Av[j + M] * sin(j * thetai);
                        fpxi += Fxp_Av[j] * cos(j * thetai) + Fxp_Av[j + M] * sin(j * thetai);
                        fpyi += Fyp_Av[j] * cos(j * thetai) + Fyp_Av[j + M] * sin(j * thetai);
                        fvxi += Fxv_Av[j] * cos(j * thetai) + Fxv_Av[j + M] * sin(j * thetai);
                        fvyi += Fyv_Av[j] * cos(j * thetai) + Fyv_Av[j + M] * sin(j * thetai);
                        Mompi += Mzp_Av[j] * cos(j * thetai) + Mzp_Av[j + M] * sin(j * thetai);
                        Momvi += Mzv_Av[j] * cos(j * thetai) + Mzv_Av[j + M] * sin(j * thetai);
                    }
                    ofsF << thetai << "\t" << xsi << "\t" << ysi << "\t" << fpxi << "\t" << fpyi << "\t"
                         << fvxi << "\t" << fvyi << "\t" << Mompi << "\t" << Momvi << "\t" << Psi << "\n";
                }

                ofsF.close();
            }

            Av_FPx = interfaces[0]->FPx * ht;
            Av_FPy = interfaces[0]->FPy * ht;
            Av_FVx = interfaces[0]->FVx * ht;
            Av_FVy = interfaces[0]->FVy * ht;
            Av_MomPz = interfaces[0]->MomP_z * ht;
            Av_MomVz = interfaces[0]->MomV_z * ht;

            Av_Power_FxP = interfaces[0]->FPx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyP = interfaces[0]->FPy * ht * interfaces[0]->ddt_ycp();
            Av_Power_FxV = interfaces[0]->FVx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyV = interfaces[0]->FVy * ht * interfaces[0]->ddt_ycp();
            Av_Power_MzP = interfaces[0]->MomP_z * ht * interfaces[0]->ddt_thetacp();
            Av_Power_MzV = interfaces[0]->MomV_z * ht * interfaces[0]->ddt_thetacp();

            Av_dxdt = interfaces[0]->ddt_xcp() * ht;
            Av_dydt = interfaces[0]->ddt_ycp() * ht;
            Av_Dissipation = dissipation * ht;

            if (computeFourier)
            {
                Total_Samples = 1;
                for (int i = 0; i <= 2 * M; i++)
                {
                    P_Av[i] = PSol[i] * ht;
                    Fxp_Av[i] = FxpSol[i] * ht;
                    Fyp_Av[i] = FypSol[i] * ht;
                    Fxv_Av[i] = FxvSol[i] * ht;
                    Fyv_Av[i] = FyvSol[i] * ht;
                    Mzp_Av[i] = MzpSol[i] * ht;
                    Mzv_Av[i] = MzvSol[i] * ht;
                }
            }
        }
        else
        {
            Av_FPx += interfaces[0]->FPx * ht;
            Av_FPy += interfaces[0]->FPy * ht;
            Av_FVx += interfaces[0]->FVx * ht;
            Av_FVy += interfaces[0]->FVy * ht;
            Av_MomPz += interfaces[0]->MomP_z * ht;
            Av_MomVz += interfaces[0]->MomV_z * ht;

            Av_Power_FxP += interfaces[0]->FPx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyP += interfaces[0]->FPy * ht * interfaces[0]->ddt_ycp();
            Av_Power_FxV += interfaces[0]->FVx * ht * interfaces[0]->ddt_xcp();
            Av_Power_FyV += interfaces[0]->FVy * ht * interfaces[0]->ddt_ycp();
            Av_Power_MzP += interfaces[0]->MomP_z * ht * interfaces[0]->ddt_thetacp();
            Av_Power_MzV += interfaces[0]->MomV_z * ht * interfaces[0]->ddt_thetacp();

            Av_dxdt += interfaces[0]->ddt_xcp() * ht;
            Av_dydt += interfaces[0]->ddt_ycp() * ht;
            Av_Dissipation += dissipation * ht;

            if (computeFourier)
            {
                Total_Samples++;
                for (int i = 0; i <= 2 * M; i++)
                {
                    P_Av[i] += PSol[i] * ht;
                    Fxp_Av[i] += FxpSol[i] * ht;
                    Fyp_Av[i] += FypSol[i] * ht;
                    Fxv_Av[i] += FxvSol[i] * ht;
                    Fyv_Av[i] += FyvSol[i] * ht;
                    Mzp_Av[i] += MzpSol[i] * ht;
                    Mzv_Av[i] += MzvSol[i] * ht;
                }
            }
        }
        Time_final = Time_init + Time_period;
    }
}
*/

void incFSI::WriteInterface()
{
    int lev = finest_level;
    amrex::Real L2Error = 0.0, MaxError = 0.0;
    int l = 0;
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    //! sequentially operation
    int nproc = amrex::ParallelDescriptor::NProcs();
    int myid = amrex::ParallelDescriptor::MyProc();
    for (int i = 0; i < nproc; i++)
    {
        if (i == myid)
        {
            int nsolid = 0;
            for (auto &&solid : interfaces[lev])
            {
                strcpy(s1, "Output/Interface-");
                sprintf(s, "%d", nsolid); strcat(s1, s); strcat(s1, "-");
                sprintf(s, "%2.10f", float(Time));
                strcat(s1, s);
                strcat(s1, ".dat");
                std::ofstream ofs(s1, std::ofstream::out | std::ofstream::app);
                ofs.flags(std::ios::dec | std::ios::scientific);
                ofs.precision(5);

                for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
                {
                    const amrex::Box &bx = mfi.validbox();
                    auto &icpt_data = solid->getInterceptData()[mfi];

                    for (auto &&idt : icpt_data)
                    {
                        if (bx.contains(idt.cellid_))
                        {
                            for (int ni = 0; ni < idt.n_intercepts; ni++)
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (idt.cellid_[0] + 0.5);
                                amrex::Real y = prob_lo[1] + dx[1] * (idt.cellid_[1] + 0.5);
                                amrex::Real z = prob_lo[2] + dx[2] * (idt.cellid_[2] + 0.5);
                                if (idt.type_[ni] == 0)
                                {
                                    x += -idt.frac_[ni] * dx[0];
                                }
                                else if (idt.type_[ni] == 1)
                                {
                                    y += -idt.frac_[ni] * dx[1];
                                }
                                //! BUG FIX 24/01/2024 (idt.type_[ni] == 1 ---> idt.type_[ni] == 2)
                                else if (idt.type_[ni] == 2)
                                {
                                    z += -idt.frac_[ni] * dx[2];
                                }
                                ofs << x << "\t" << y << "\t" << z << "\t" << idt.P[ni] << "\t" << idt.P_comp[ni] - idt.P[ni] << "\t"
                                    << idt.psix_[ni] << "\t" << idt.psiy_[ni] << "\t" << idt.psiz_[ni] << "\t"
                                    << idt.kappa_[ni] << "\t" << ni << "\t" << idt.n_intercepts << "\n";

                                L2Error += (idt.P_comp[ni] - idt.P[ni]) * (idt.P_comp[ni] - idt.P[ni]);
                                MaxError = std::max(MaxError, fabs(idt.P_comp[ni] - idt.P[ni]));
                            }
                            l++;
                        }
                    }
                }
                nsolid++;
                ofs.close();
            }
        }
        amrex::ParallelDescriptor::Barrier();
    }

    amrex::ParallelDescriptor::ReduceIntSum(l);
    amrex::ParallelDescriptor::ReduceRealSum(L2Error);
    amrex::ParallelDescriptor::ReduceRealMax(MaxError);
    amrex::PrintToFile("log") << "Errors, max and L2 in enforcing constraint: " << MaxError << "\t" << std::sqrt(L2Error / l) << "\t over " << l << " points.\n";

    /*
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        int nsolid = 0;
        for (auto &&solid : interfaces)
        {
            strcpy(s1, "Output/Interface-");
            sprintf(s, "%d", nsolid); strcat(s1, s); strcat(s1, "-");
            sprintf(s, "%2.10f", float(Time));
            strcat(s1, s);
            strcat(s1, ".dat");
            std::ofstream ofs(s1, std::ofstream::out | std::ofstream::app);
            ofs.flags(std::ios::dec | std::ios::scientific);
            ofs.precision(5);

            std::vector<cut_face_data> &cfdata_global = cfdata_global_perInt[nsolid];
            for (size_t i = 0; i < cfdata_global.size(); i++)
            {
                ofs << cfdata_global[i].x_loc << "\t"
                    << cfdata_global[i].y_loc << "\t"
                    << cfdata_global[i].nx_loc << "\t"
                    << cfdata_global[i].ny_loc << "\t"
                    << cfdata_global[i].p_loc << "\t"
                    << cfdata_global[i].shear_loc << "\t"
                    << cfdata_global[i].norm_stress_loc << "\t"
                    << cfdata_global[i].gamma_dot_loc << "\t"
                    << cfdata_global[i].kappa_loc << "\t"
                    << cfdata_global[i].len_loc << "\n";
            }
            ofs.close();

            strcpy(s1, "Fou/F-Interface-");
            sprintf(s, "%d", nsolid);
            strcat(s1, s);
            strcat(s1, "-");
            sprintf(s, "%2.10f", float(Time));
            strcat(s1, s);
            strcat(s1, ".dat");

            std::ofstream OFile(s1, std::ofstream::out | std::ofstream::app);
            OFile.flags(std::ios::dec | std::ios::scientific);
            OFile.precision(5);

            double x_, y_, R_;
            for (int i = 0; i <= 1000; i++)
            {
                x_ = XSol[nsolid][0];
                y_ = YSol[nsolid][0];
                R_ = RSol[nsolid][0];
                for (int j = 1; j <= M; j++)
                {
                    x_ += XSol[nsolid][j] * cos(j * 2.0 * M_PI * i / 1000.0) + XSol[nsolid][j + M] * sin(j * 2.0 * M_PI * i / 1000.0);
                    y_ += YSol[nsolid][j] * cos(j * 2.0 * M_PI * i / 1000.0) + YSol[nsolid][j + M] * sin(j * 2.0 * M_PI * i / 1000.0);
                    R_ += RSol[nsolid][j] * cos(j * 2.0 * M_PI * i / 1000.0) + RSol[nsolid][j + M] * sin(j * 2.0 * M_PI * i / 1000.0);
                }
                OFile << x_ << "\t" << y_ << "\t" << R_ << "\n";
            }
            OFile.close();

            nsolid++;
        }
    }
    */
}

void incFSI::ErrorInterface()
{
    int lev = finest_level;
    Max_P_Comp = Max_Vel_Comp = 0.0;
    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpt_data = solid->getInterceptData()[mfi];

            for (auto &&idt : icpt_data)
            {
                if (bx.contains(idt.cellid_))
                {
                    for (int i = 0; i < idt.n_intercepts; i++)
                    {
                        if (Max_P_Comp < fabs(idt.P_comp[i] - idt.P[i]))
                        {
                            Max_P_Comp = fabs(idt.P_comp[i] - idt.P[i]);
                        }
                        if (Max_Vel_Comp < fabs(idt.U_comp[i] + idt.V_comp[i]))
                        {
                            Max_Vel_Comp = fabs(idt.U_comp[i] + idt.V_comp[i]);
                        }
                    }
                }
            }
        }
    }
    amrex::ParallelDescriptor::ReduceRealMax(Max_P_Comp);
    amrex::ParallelDescriptor::ReduceRealMax(Max_Vel_Comp);
}

void incFSI::SortInterface()
{
    /*
    const amrex::Real *prob_lo = geom_.ProbLo();
    const amrex::Real *dx = geom_.CellSize();

    int nsolid = 0;
    for (auto &&solid : interfaces)
    {
        std::vector<cut_face_data> &cfdata_global = cfdata_global_perInt[nsolid];

        //! total no of cut pts on a process
        int ncuts = 0;
        int local_npts = 0;
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! this will include ghost cuts also..
            if (!icpt_data.empty())
            {
                ncuts += icpt_data.size();
            }
        }

        std::vector<cut_face_data> cfdata_vec;
        cfdata_vec.reserve(ncuts);

        //! collect local cut face data into vector
        for (amrex::MFIter mfi(PMask); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);
            auto &icpt_data = solid->getInterceptData()[mfi];

            //! compute force only if any cut cells are present
            if (!icpt_data.empty())
            {
                //! collect cut data in vector
                for (auto &&idt : icpt_data)
                {
                    //! exclude the ghost cut cells
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            int i0 = idt.cellid_[0], j0 = idt.cellid_[1], k0 = 0;
                            cut_face_data cfdata;
                            if (idt.type_[i] == 0)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5 - idt.frac_[i]);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0 - 1, j0, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0 + 1, j0, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            else if (idt.type_[i] == 1)
                            {
                                cfdata.x_loc = prob_lo[0] + dx[0] * (i0 + 0.5);
                                cfdata.y_loc = prob_lo[1] + dx[1] * (j0 + 0.5 - idt.frac_[i]);

                                //! P_Int using wt avg if Do not want Least-Squares
                                if (!PInt_LS)
                                {
                                    if (idt.frac_[i] > 0.0)
                                    {
                                        idt.P_Int[i] = idt.frac_[i] * P(i0, j0 - 1, k0) + (1.0 - idt.frac_[i]) * P(idt.cellid_);
                                    }
                                    else
                                    {
                                        idt.P_Int[i] = -idt.frac_[i] * P(i0, j0 + 1, k0) + (1.0 + idt.frac_[i]) * P(idt.cellid_);
                                    }
                                }
                            }
                            // cfdata.p_loc = idt.P_Int[i];
                            cfdata.p_loc = idt.P[i];
                            cfdata.shear_loc = idt.tan_shear_[i];
                            cfdata.norm_stress_loc = idt.norm_shear_[i];
                            cfdata.gamma_dot_loc = idt.Gamma_dot_Int[i];

                            amrex::Real nx = idt.psix_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            amrex::Real ny = idt.psiy_[i] / (std::hypot(idt.psix_[i], idt.psiy_[i]) + 1e-12);
                            cfdata.nx_loc = nx;
                            cfdata.ny_loc = ny;

                            cfdata.kappa_loc = idt.kappa_[i];

                            cfdata_vec.push_back(std::move(cfdata));
                            local_npts++;
                        }
                    }
                }
            }
        }

        //! collect all cfdata_vec into I/O process !//
        int global_npts;
        int nprocs = amrex::ParallelDescriptor::NProcs();
        MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();

        {
            //! get total number of cuts
            MPI_Allreduce(&local_npts, &global_npts, 1, MPI_INT, MPI_SUM, globalComm);

            //! array of local number of cuts
            int local_size_per_proc[nprocs];
            MPI_Allgather(&local_npts, 1, MPI_INT, local_size_per_proc, 1, MPI_INT, globalComm);

            //! the begining index on each process
            int disp[nprocs];
            int proc_begin_ = 0;
            for (int i = 0; i < amrex::ParallelDescriptor::MyProc(); ++i)
            {
                proc_begin_ += local_size_per_proc[i];
            }
            MPI_Allgather(&proc_begin_, 1, MPI_INT, disp, 1, MPI_INT, globalComm);

            //! as we are transfering struct... need a custum data type
            // 1- Here, create all the properties to call MPI_Type_create_struct
            int ndata = 10;
            
            MPI_Aint displacements[ndata] = {
                offsetof(cut_face_data, x_loc),
                offsetof(cut_face_data, y_loc),
                offsetof(cut_face_data, nx_loc),
                offsetof(cut_face_data, ny_loc),
                offsetof(cut_face_data, p_loc),
                offsetof(cut_face_data, kappa_loc),
                offsetof(cut_face_data, shear_loc),
                offsetof(cut_face_data, norm_stress_loc),
                offsetof(cut_face_data, gamma_dot_loc),
                offsetof(cut_face_data, len_loc)
            };

            int block_lengths[ndata] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            MPI_Datatype types[ndata] = {
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE,
                MPI_DOUBLE
            };
            MPI_Datatype custom_dt;

            // 2- Create the type, and commit it
            MPI_Type_create_struct(ndata, block_lengths, displacements, types, &custom_dt);
            MPI_Type_commit(&custom_dt);

            //! gather all data on I/o process
            //! the last and first entry is same so global_npts + 1 size

            if(amrex::ParallelDescriptor::IOProcessor())
                cfdata_global.resize(global_npts + 1);
            MPI_Gatherv(cfdata_vec.data(), local_npts, custom_dt, 
                        cfdata_global.data(), local_size_per_proc, disp, custom_dt, 
                        amrex::ParallelDescriptor::IOProcessorNumber(), globalComm);

        }

        //! compute Fourier terms on I/O process
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            amrex::Real dist_min = 1.0E10;
            amrex::Real dist, delx, dely;
            // std::vector<amrex::Real> Len_loc(global_npts + 1);
            int k = -100;
            int NUM_TOTAL = global_npts;
            amrex::Real y_min = 1.0e5;
            for (int i = 0; i < NUM_TOTAL; i++)
            {
                //! find min y
                if (fabs(cfdata_global[i].y_loc) < y_min)
                {
                    k = i;
                    y_min = fabs(cfdata_global[i].y_loc);
                }               
            }
            if (k < 0)
            {
                amrex::PrintToFile("log") << "\nProblem finding closest neighbor to axis.\n";
                amrex::PrintToFile("log") << "The index found is k " << k << "\n";
                WriteInterface();
                exit(1);
            }
            else if (k != 0)
            {
                std::swap(cfdata_global[0], cfdata_global[k]);
            }

            cfdata_global[0].len_loc = y_min;
            int i_ = 0;
            do
            {
                dist_min = 1.0E10;
                int i0 = -100;
                for (int i = i_; i < NUM_TOTAL - 1; i++)
                {
                    delx = (cfdata_global[i + 1].x_loc - cfdata_global[i_].x_loc);
                    dely = (cfdata_global[i + 1].y_loc - cfdata_global[i_].y_loc);
                    dist = std::hypot(delx, dely);
                    if (dist < dist_min)
                    {
                        dist_min = dist;
                        i0 = i + 1;
                    }
                }

                if (i0 != i_ + 1 && i0 > 0)
                {
                    std::swap(cfdata_global[i_ + 1], cfdata_global[i0]);
                }

                cfdata_global[i_ + 1].len_loc = cfdata_global[i_].len_loc + dist_min;
                i_++;

            } while (i_ < NUM_TOTAL - 1);

            {
                delx = (cfdata_global[NUM_TOTAL - 1].x_loc - cfdata_global[0].x_loc);
                dely = (cfdata_global[NUM_TOTAL - 1].y_loc - cfdata_global[0].y_loc);
                cfdata_global[NUM_TOTAL].len_loc = cfdata_global[NUM_TOTAL - 1].len_loc + std::hypot(delx, dely);

                cfdata_global[NUM_TOTAL].x_loc = cfdata_global[0].x_loc;
                cfdata_global[NUM_TOTAL].y_loc = cfdata_global[0].y_loc;
                cfdata_global[NUM_TOTAL].nx_loc = cfdata_global[0].nx_loc;
                cfdata_global[NUM_TOTAL].ny_loc = cfdata_global[0].ny_loc;
                cfdata_global[NUM_TOTAL].p_loc = cfdata_global[0].p_loc;
                cfdata_global[NUM_TOTAL].kappa_loc = cfdata_global[0].kappa_loc;
                cfdata_global[NUM_TOTAL].shear_loc = cfdata_global[0].shear_loc;
                cfdata_global[NUM_TOTAL].norm_stress_loc = cfdata_global[0].norm_stress_loc;
                cfdata_global[NUM_TOTAL].gamma_dot_loc = cfdata_global[0].gamma_dot_loc;
            }

            //! Modal analysis
            // First find radius
            std::vector<double> Rad(NUM_TOTAL + 1);
            std::vector<double> theta(NUM_TOTAL + 1);

            for (int i = 0; i <= NUM_TOTAL; i++)
            {
                theta[i] = 2.0 * M_PI * cfdata_global[i].len_loc / cfdata_global[NUM_TOTAL].len_loc;
                delx = cfdata_global[i].x_loc - solid->Xcp();
                dely = cfdata_global[i].y_loc - solid->Ycp();
                Rad[i] = std::hypot(delx, dely);
            }

            // Modal analysis begins...........
            if (2 * M + 1 > NUM_TOTAL)
            {
                amrex::PrintToFile("log") << "\tNUM_TOTAL = " << NUM_TOTAL << "\n";
                amrex::PrintToFile("log") << "\nError in modal analysis, 2M+1 > NUM_TOTAL\n";
                exit(1);
            }

            // QR decomposition based.......
            double **Mat, *Vec_, *Sol_;
            Allocate_2D_R(Mat, NUM_TOTAL, 2 * M + 1);
            Vec_ = new double[NUM_TOTAL];
            Sol_ = new double[NUM_TOTAL];

            for (int k = 0; k < NUM_TOTAL; k++)
            {
                Mat[k][0] = 1.0;
                for (int j = 1; j <= M; j++)
                {
                    Mat[k][j] = cos(j * theta[k]);
                    Mat[k][j + M] = sin(j * theta[k]);
                }
                Vec_[k] = cfdata_global[k].x_loc;
            }
            QRdcmp<double> QR(Mat, NUM_TOTAL, 2 * M + 1);

            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                XSol[nsolid][i] = Sol_[i];
            }

            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].y_loc;
            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                YSol[nsolid][i] = Sol_[i];
            }

            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = cfdata_global[k].p_loc;
            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                PSol[nsolid][i] = Sol_[i];
            }

            for (int k = 0; k < NUM_TOTAL; k++)
                Vec_[k] = Rad[k];
            QR.solve(Vec_, Sol_);
            for (size_t i = 0; i < 2 * M + 1; i++)
            {
                RSol[nsolid][i] = Sol_[i];
            }

            for (int i = 0; i < NUM_TOTAL; i++)
            {
                delete[] Mat[i];
            }
            delete[] Mat;
            delete[] Vec_;
            delete[] Sol_;

            //! write to file
            {
                std::string file = "Fou/Modes-" + std::to_string(nsolid) + ".dat";
                std::ofstream ofs(file, std::ofstream::out | std::ofstream::app);
                ofs.flags(std::ios::dec | std::ios::scientific);
                ofs.precision(6);
                ofs << Time << "\t";
                for (size_t i = 0; i < 30; i++)
                {
                    ofs << fabs(RSol[nsolid][i]) << "\t";
                }
                for (size_t i = 0; i < 30; i++)
                {
                    ofs << fabs(RSol[nsolid][i+M+1]) << "\t";
                }
                ofs << "\n";
                ofs.close();
            }
        }
    }
    */
}

// for now only compute the CoM, mean radius, deviation 
void incFSI::ComputeBubbleDetails()
{
    amrex::Vector<amrex::Real> vol_(N_IF);
    // amrex::Vector<amrex::Real> R_eq(N_IF);

    for (int lev = 0; lev <= finest_level; lev++)
    {
        const amrex::Real *dx = geom[lev].CellSize();
        const amrex::Real *prob_lo = geom[lev].ProbLo();
        const amrex::Real *prob_hi = geom[lev].ProbHi();
        amrex::Real cell_vol = dx[0] * dx[1] * dx[2];

        CFMask cfmask(lev, geom, grids, dmap);

        int nsolid = 0;
        for (auto &&bubble : interfaces[lev])
        {
            //! initialise these values only once on lev 0
            if (lev == 0)
            {
                vol_[nsolid] = 0.0;
                BubbleDetails_[nsolid].Rad_dev = 0.0;
                BubbleDetails_[nsolid].Rad_mean = 0.0;
                BubbleDetails_[nsolid].MAX_Rad = 0.0;
                BubbleDetails_[nsolid].MIN_Rad = (prob_hi[0] - prob_lo[0]);
                BubbleDetails_[nsolid].Xc = 0.0;
                BubbleDetails_[nsolid].Yc = 0.0;
                BubbleDetails_[nsolid].Zc = 0.0;
            }

            for (amrex::MFIter mfi(Pressure[lev]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();
                amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);
                amrex::Array4<int const> const &cfmask_ = cfmask.Mask().const_array(mfi);

                amrex::ParallelFor(bx,
                [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    if (cfmask_(i, j, k) != CFMask::covered)
                    {
                        amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                        amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                        amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                        amrex::Real fact_ = cell_vol * bubble->ComputePhiFromPsi(f(i, j, k));
                        vol_[nsolid] += fact_;
                        BubbleDetails_[nsolid].Xc += fact_ * x;
                        BubbleDetails_[nsolid].Yc += fact_ * y;
                        BubbleDetails_[nsolid].Zc += fact_ * z;
                    }
                });
            }

            nsolid++;
        }
    }

    for (int i = 0; i < N_IF; i++)
    {
        amrex::ParallelDescriptor::ReduceRealSum(vol_[i]);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[i].Xc);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[i].Yc);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[i].Zc);

        BubbleDetails_[i].Xc /= vol_[i];
        BubbleDetails_[i].Yc /= vol_[i];
        BubbleDetails_[i].Zc /= vol_[i];
        // R_eq[i] = pow((3.0 * vol_[i] / (4.0 * M_PI)), (1.0 / 3.0));
    }

    // compute mean radius and deviation in radius
    const amrex::Real *fdx = geom[finest_level].CellSize();
    const amrex::Real *fprob_lo = geom[finest_level].ProbLo();

    // mean radius
    {
        int p = 0;
        for (auto &&bubble : interfaces[finest_level])
        {
            int count_ = 0;
            for (amrex::MFIter mfi(Pressure[finest_level]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();
                auto &icpdata_vec = bubble->getInterceptData()[mfi];

                for (auto &&idt : icpdata_vec)
                {
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            amrex::Real xloc = fprob_lo[0] + fdx[0] * (idt.cellid_[0] + 0.5);
                            amrex::Real yloc = fprob_lo[1] + fdx[1] * (idt.cellid_[1] + 0.5);
                            amrex::Real zloc = fprob_lo[2] + fdx[2] * (idt.cellid_[2] + 0.5);
                            if (idt.type_[i] == 0)
                            {
                                xloc += -idt.frac_[i] * fdx[0];
                            }
                            else if (idt.type_[i] == 1)
                            {
                                yloc += -idt.frac_[i] * fdx[1];
                            }
                            else if (idt.type_[i] == 2)
                            {
                                zloc += -idt.frac_[i] * fdx[2];
                            }
                            amrex::Real rad_ = std::sqrt( (xloc - BubbleDetails_[p].Xc) * (xloc - BubbleDetails_[p].Xc) 
                                                        + (yloc - BubbleDetails_[p].Yc) * (yloc - BubbleDetails_[p].Yc)
                                                        + (zloc - BubbleDetails_[p].Zc) * (zloc - BubbleDetails_[p].Zc));

                            BubbleDetails_[p].Rad_mean += rad_;
                            BubbleDetails_[p].MAX_Rad = std::max(rad_, BubbleDetails_[p].MAX_Rad);
                            BubbleDetails_[p].MIN_Rad = std::min(rad_, BubbleDetails_[p].MIN_Rad);

                            count_++;
                        }
                    }
                }
            }
            amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_mean);
            amrex::ParallelDescriptor::ReduceRealMax(BubbleDetails_[p].MAX_Rad);
            amrex::ParallelDescriptor::ReduceRealMin(BubbleDetails_[p].MIN_Rad);
            amrex::ParallelDescriptor::ReduceIntSum(count_);
            if (count_ > 0)
            {
                BubbleDetails_[p].Rad_mean /= count_;
            }
            p++;
        }
    }

    // mean radius deviation
    {
        int p = 0;
        for (auto &&bubble : interfaces[finest_level])
        {
            int count_ = 0;
            for (amrex::MFIter mfi(Pressure[finest_level]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();
                auto &icpdata_vec = bubble->getInterceptData()[mfi];

                for (auto &&idt : icpdata_vec)
                {
                    if (bx.contains(idt.cellid_))
                    {
                        for (int i = 0; i < idt.n_intercepts; i++)
                        {
                            amrex::Real xloc = fprob_lo[0] + fdx[0] * (idt.cellid_[0] + 0.5);
                            amrex::Real yloc = fprob_lo[1] + fdx[1] * (idt.cellid_[1] + 0.5);
                            amrex::Real zloc = fprob_lo[2] + fdx[2] * (idt.cellid_[2] + 0.5);
                            if (idt.type_[i] == 0)
                            {
                                xloc += -idt.frac_[i] * fdx[0];
                            }
                            else if (idt.type_[i] == 1)
                            {
                                yloc += -idt.frac_[i] * fdx[1];
                            }
                            else if (idt.type_[i] == 2)
                            {
                                zloc += -idt.frac_[i] * fdx[2];
                            }
                            amrex::Real rad_ = std::sqrt( (xloc - BubbleDetails_[p].Xc) * (xloc - BubbleDetails_[p].Xc) 
                                                        + (yloc - BubbleDetails_[p].Yc) * (yloc - BubbleDetails_[p].Yc)
                                                        + (zloc - BubbleDetails_[p].Zc) * (zloc - BubbleDetails_[p].Zc));

                            BubbleDetails_[p].Rad_dev += ((rad_ - BubbleDetails_[p].Rad_mean) * (rad_ - BubbleDetails_[p].Rad_mean));

                            count_++;
                        }
                    }
                }
            }
            amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_dev);
            amrex::ParallelDescriptor::ReduceIntSum(count_);
            if (count_ > 0)
            {
                BubbleDetails_[p].Rad_dev = sqrt(BubbleDetails_[p].Rad_dev / count_);
            }
            p++;
        }
    }
}

/*
void incFSI::ComputeBubbleDetails(double &Sigma_n, double &Sigma_t)
{
    double vol_, fact_, ux, uy, vx, vy, MU, dGamma_dt, R_eq, Curv_L, Curv_R;
    double dPsi_L[2], dPsi_R[2];

    const amrex::Box &domain = geom_.Domain();
    const amrex::Real *dx = geom_.CellSize();
    const amrex::Real *prob_lo = geom_.ProbLo();
    const amrex::Real *prob_hi = geom_.ProbHi();

    //! at the left wall
    Sigma_n = Sigma_t = 0.0;
    for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v.const_array(mfi);
        amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);

        if (bx.smallEnd(0) == domain.smallEnd(0))
        {
            auto &wall_qty_ = WallQty_[mfi];
            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);

            int i = domain.smallEnd(0);
            int k = 0;
            int n = 0;
            for (int j = lo.y; j <= hi.y; j++)
            {
                // ux = (xvel(i + 1, j, k) - xvel(i - 1, j, k)) / (2.0 * dx[0]);
                ux = (xvel(i + 1, j, k) - xvel(i, j, k)) / dx[0];
                uy = (xvel(i, j + 1, k) - xvel(i, j - 1, k)) / (2.0 * dx[1]);
                vx = (yvel(i, j, k) - yvel(i - 1, j, k) + yvel(i, j + 1, k) - yvel(i - 1, j + 1, k)) / (2.0 * dx[0]);
                vy = (yvel(i, j + 1, k) - yvel(i, j, k)) / dx[1];

                dGamma_dt = visc_.ComputeGammaDot(ux, 0.5 * (uy + vx), vy);
                MU = visc_.GetViscosity(dGamma_dt);
                wall_qty_[n].s_n = -P(i, j, k) + 2.0 * MU * ux;
                wall_qty_[n].s_t = MU * (uy + vx);
                wall_qty_[n].Vor_Wall = vx - uy;
                //	Visc_Wall[j] = MU ;
                wall_qty_[n].Visc_Wall = dGamma_dt;
                if (Sigma_n < fabs(wall_qty_[n].s_n))
                    Sigma_n = fabs(wall_qty_[n].s_n);
                if (Sigma_t < fabs(wall_qty_[n].s_t))
                    Sigma_t = fabs(wall_qty_[n].s_t);
                n++;
            }
        }
    }

    int p = 0;
    for (auto &&bubble : interfaces)
    {
        vol_ = 0.0;
        BubbleDetails_[p].Rad_dev = 0.0;
        BubbleDetails_[p].Rad_mean = 0.0;
        BubbleDetails_[p].MAX_Rad = 0.0;
        BubbleDetails_[p].MIN_Rad = (prob_hi[0] - prob_lo[0]);
        BubbleDetails_[p].Xc = 0.0;

        //! vol
        for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);

            amrex::ParallelFor(bx,
                               [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                   amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                   amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                   fact_ = M_PI * dx[0] * dx[1] * fabs(y) * bubble->ComputePhiFromPsi(f(i, j, k));
                                   vol_ += fact_;
                                   BubbleDetails_[p].Xc += fact_ * x;
                               });
        }

        amrex::ParallelDescriptor::ReduceRealSum(vol_);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Xc);

        BubbleDetails_[p].Xc /= vol_;
        R_eq = pow((3.0 * vol_ / (4.0 * M_PI)), (1.0 / 3.0));

        int iu_ = -20;
        int id_ = -20;
        int myid = amrex::ParallelDescriptor::MyProc();

        for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);

            amrex::Dim3 lo = amrex::lbound(bx);
            amrex::Dim3 hi = amrex::ubound(bx);
            int j = domain.length(1) / 2;
            int k = 0;

            if (j >= lo.y && j <= hi.y)
            {
                for (int i = lo.x; i <= hi.x; i++)
                {
                    int i_temp = -20;
                    if (iu_ == -20)
                    {
                        if (fabs(f(i, j, k)) < 1.0E-10)
                            i_temp = i;
                        else if (f(i, j, k) * f(i + 1, j, k) < 0.0)
                            i_temp = i;
                    }
                    else if (id_ == -20)
                    {
                        if (fabs(f(i, j, k)) < 1.0E-10)
                            i_temp = i;
                        else if (f(i, j, k) * f(i + 1, j, k) < 0.0)
                            i_temp = i;
                    }

                    //! if cell is at interface 4 cases
                    //! case 1 : psi_{i-1} < 0 & psi_{i} < 0 & psi_{i+1} > 0
                    //! case 2 : psi_{i-1} < 0 & psi_{i} > 0 & psi_{i+1} > 0
                    //! case 3 : psi_{i-1} > 0 & psi_{i} < 0 & psi_{i+1} < 0
                    //! case 4 : psi_{i-1} > 0 & psi_{i} > 0 & psi_{i+1} < 0

                    if (i_temp >= 0)
                    {
                        //! case 1 or case 4
                        if (f(i, j, k) * f(i + 1, j, k) < 0.0)
                        {
                            // check sign of psi_i+1
                            int sign_ = copysign(1.0, f(i + 1, j, k));
                            //! case 4
                            if (sign_ < 0)
                            {
                                id_ = i_temp;
                            }
                            //! case 1
                            else
                            {
                                iu_ = i_temp;
                            }
                        }
                        //! case 2 or case 3
                        else if (f(i, j, k) * f(i - 1, j, k))
                        {
                            // check sign of psi_i-1
                            int sign_ = copysign(1.0, f(i - 1, j, k));
                            //! case 2
                            if (sign_ < 0)
                            {
                                iu_ = i_temp;
                            }
                            //! case 3
                            else
                            {
                                id_ = i_temp;
                            }
                        }
                        else
                        {
                            amrex::PrintToFile("log", myid) << "logical error in finding upstream/downstream pt\n";
                            amrex::PrintToFile("log", myid) << "cell : (" << i << "," << j << ")\t"
                                                            << f(i - 1, j, k) << "\t" << f(i, j, k) << "\t" << f(i + 1, j, k) << "\n";
                            exit(1);
                            // amrex::Abort("logical error in finding upstream/downstream pt");
                        }
                    }
                }
            }

            //! if this box contains j
            // if (j >= lo.y && j <= hi.y)
            // {
            //     for (int i = lo.x; i <= hi.x; i++)
            //     {
            //         if (iu_ == -20)
            //         {
            //             if (fabs(f(i,j,k)) < 1.0E-10)
            //                 iu_ = i;
            //             else if (f(i, j, k) * f(i+1, j, k) < 0.0)
            //                 iu_ = i;
            //         }
            //         // else if (id_ == -20)
            //         if (id_ == -20)
            //         {
            //             if (fabs(f(i, j, k)) < 1.0E-10)
            //                 id_ = i;
            //             else if (f(i, j, k) * f(i + 1, j, k) < 0.0)
            //                 id_ = i;
            //         }
            //     }
            // }
        }

        //! find the process which contains iu_ and id_
        int proc_iu_ = -100, proc_id_ = -100;
        {
            //! get the root process to BCast the Pwall data
            int j = domain.length(1) / 2;
            int k = 0;
            amrex::IntVect celliu_(AMREX_D_DECL(iu_, j, k));
            amrex::IntVect cellid_(AMREX_D_DECL(id_, j, k));
            for (size_t i = 0; i < grid_.size(); i++)
            {
                if (grid_[i].contains(celliu_))
                {
                    proc_iu_ = dmap_[i];
                }
                if (grid_[i].contains(cellid_))
                {
                    proc_id_ = dmap_[i];
                }
            }
        }

        if (amrex::ParallelDescriptor::MyProc() == proc_iu_)
        {
            if (iu_ == -20)
            {
                BubbleDetails_[p].Xu = -20;
                BubbleDetails_[p].Vu = 0.0;
                BubbleDetails_[p].Curvature_u = 0.0;
            }
            else if (iu_ < 0 || iu_ > domain.bigEnd(0))
            {
                BubbleDetails_[p].Xu = -10;
                BubbleDetails_[p].Vu = 0.0;
                BubbleDetails_[p].Curvature_u = 0.0;
            }
            else
            {
                for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
                {
                    const amrex::Box &bx = mfi.validbox();
                    amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);
                    amrex::Array4<amrex::Real const> const &Vel = U.const_array(mfi);
                    amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);

                    int j = domain.length(1) / 2;
                    int k = 0;
                    amrex::IntVect cell(AMREX_D_DECL(iu_, j, k));
                    if (bx.contains(cell))
                    {
                        Compute_Normal_Curvature(dPsi_L, Curv_L, iu_, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        Compute_Normal_Curvature(dPsi_R, Curv_R, iu_ + 1, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        amrex::Real x1 = prob_lo[0] + dx[0] * (iu_ + 0.5);
                        amrex::Real x2 = prob_lo[0] + dx[0] * (iu_ + 1 + 0.5);
                        if (fabs(f(iu_, j, k)) < 1.0E-10)
                        {
                            BubbleDetails_[p].Xu = x1;
                            BubbleDetails_[p].Vu = Vel(iu_, j, k, 0);
                            BubbleDetails_[p].Curvature_u = Curv_L;
                        }
                        else if (fabs(f(iu_ + 1, j, k)) < 1.0E-10)
                        {
                            BubbleDetails_[p].Xu = x2;
                            BubbleDetails_[p].Vu = Vel(iu_ + 1, j, k, 0);
                            BubbleDetails_[p].Curvature_u = Curv_R;
                        }
                        else
                        {
                            fact_ = (0.0 - f(iu_, j, k)) / (f(iu_ + 1, j, k) - f(iu_, j, k));
                            BubbleDetails_[p].Xu = x1 + fact_ * (x2 - x1);
                            BubbleDetails_[p].Vu = 0.5 * (xvel(iu_, j, k) + xvel(iu_ + 1, j, k)) + fact_ * (0.5 * xvel(iu_ + 2, j, k) - 0.5 * xvel(iu_, j, k));
                            BubbleDetails_[p].Curvature_u = Curv_L + fact_ * (Curv_R - Curv_L);
                        }
                    }
                }
            }
        }

        if (amrex::ParallelDescriptor::MyProc() == proc_id_)
        {
            if (id_ == -20)
            {
                BubbleDetails_[p].Xd = -20;
                BubbleDetails_[p].Vd = 0.0;
                BubbleDetails_[p].Curvature_d = 0.0;
            }
            else if (id_ < 0 || id_ > domain.bigEnd(0))
            {
                BubbleDetails_[p].Xd = -10;
                BubbleDetails_[p].Vd = 0.0;
                BubbleDetails_[p].Curvature_d = 0.0;
            }
            else
            {
                for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
                {
                    const amrex::Box &bx = mfi.validbox();
                    amrex::Array4<amrex::Real const> const &f = bubble->Psi().const_array(mfi);
                    amrex::Array4<amrex::Real const> const &Vel = U.const_array(mfi);
                    amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);

                    int j = domain.length(1) / 2;
                    int k = 0;
                    amrex::IntVect cell(AMREX_D_DECL(id_, j, k));
                    if (bx.contains(cell))
                    {
                        Compute_Normal_Curvature(dPsi_L, Curv_L, id_, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        Compute_Normal_Curvature(dPsi_R, Curv_R, id_ + 1, j, f, dx[0], dx, prob_lo, isAxisymmetric);
                        amrex::Real x1 = prob_lo[0] + dx[0] * (id_ + 0.5);
                        amrex::Real x2 = prob_lo[0] + dx[0] * (id_ + 1 + 0.5);

                        if (fabs(f(id_, j, k)) < 1.0E-8)
                        {
                            BubbleDetails_[p].Xd = x1;
                            BubbleDetails_[p].Vd = Vel(id_, j, k, 0);
                            BubbleDetails_[p].Curvature_d = Curv_L;
                        }
                        else if (fabs(f(id_ + 1, j, k)) < 1.0E-8)
                        {
                            BubbleDetails_[p].Xd = x2;
                            BubbleDetails_[p].Vd = Vel(id_ + 1, j, k, 0);
                            BubbleDetails_[p].Curvature_d = Curv_R;
                        }
                        else
                        {
                            fact_ = (0.0 - f(id_, j, k)) / (f(id_ + 1, j, k) - f(id_, j, k));
                            BubbleDetails_[p].Xd = x1 + fact_ * (x2 - x1);
                            BubbleDetails_[p].Vd = 0.5 * (xvel(id_, j, k) + xvel(id_ + 1, j, k)) + fact_ * (0.5 * xvel(id_ + 2, j, k) - 0.5 * xvel(id_, j, k));
                            BubbleDetails_[p].Curvature_d = Curv_L + fact_ * (Curv_R - Curv_L);
                        }
                    }
                }
            }
        }

        //! need to know the process from which process to Bcast
        int nprocs = amrex::ParallelDescriptor::NProcs();
        MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();
        int ioproc = amrex::ParallelDescriptor::IOProcessorNumber();
        std::vector<int> all_proc_iu(nprocs);
        std::vector<int> all_proc_id(nprocs);
        MPI_Allgather(&proc_iu_, 1, MPI_INT, all_proc_iu.data(), 1, MPI_INT, globalComm);
        MPI_Allgather(&proc_id_, 1, MPI_INT, all_proc_id.data(), 1, MPI_INT, globalComm);

        auto itr_iu = std::find_if(all_proc_iu.begin(), all_proc_iu.end(),
                                   [&](const int &rp) {
                                       return rp >= 0;
                                   });

        //! Now can Bcast data
        //! BCast the Xu,Vu,curvature_u
        if (itr_iu != all_proc_iu.end())
        {
            amrex::ParallelDescriptor::Barrier();
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Xu, 1, *itr_iu);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Vu, 1, *itr_iu);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Curvature_u, 1, *itr_iu);
        }

        auto itr_id = std::find_if(all_proc_id.begin(), all_proc_id.end(),
                                   [&](const int &rp) {
                                       return rp >= 0;
                                   });

        //! BCast the Xd,Vd,curvature_d
        if (itr_id != all_proc_id.end())
        {
            amrex::ParallelDescriptor::Barrier();
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Xd, 1, *itr_id);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Vd, 1, *itr_id);
            amrex::ParallelDescriptor::Bcast(&BubbleDetails_[p].Curvature_d, 1, *itr_id);
        }

        int count_ = 0;
        for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            auto &icpdata_vec = bubble->getInterceptData()[mfi];

            for (auto &&idt : icpdata_vec)
            {
                if (bx.contains(idt.cellid_))
                {
                    for (int i = 0; i < idt.n_intercepts; i++)
                    {
                        amrex::Real xloc = prob_lo[0] + dx[0] * (idt.cellid_[0] + 0.5);
                        amrex::Real yloc = prob_lo[1] + dx[1] * (idt.cellid_[1] + 0.5);
                        if (idt.type_[i] == 0)
                        {
                            xloc += -idt.frac_[i] * dx[0];
                        }
                        else if (idt.type_[i] == 1)
                        {
                            yloc += -idt.frac_[i] * dx[1];
                        }
                        amrex::Real rad_ = std::sqrt((xloc - BubbleDetails_[p].Xc) * (xloc - BubbleDetails_[p].Xc) + yloc * yloc);
                        BubbleDetails_[p].Rad_dev += ((rad_ - R_eq) * (rad_ - R_eq));
                        BubbleDetails_[p].Rad_mean += rad_;
                        if (BubbleDetails_[p].MAX_Rad < rad_)
                            BubbleDetails_[p].MAX_Rad = rad_;
                        if (BubbleDetails_[p].MIN_Rad > rad_)
                            BubbleDetails_[p].MIN_Rad = rad_;

                        count_++;
                    }
                }
            }
        }
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_dev);
        amrex::ParallelDescriptor::ReduceRealSum(BubbleDetails_[p].Rad_mean);
        amrex::ParallelDescriptor::ReduceRealMax(BubbleDetails_[p].MAX_Rad);
        amrex::ParallelDescriptor::ReduceRealMin(BubbleDetails_[p].MIN_Rad);
        amrex::ParallelDescriptor::ReduceIntSum(count_);
        if (count_ > 0)
        {
            BubbleDetails_[p].Rad_dev = sqrt(BubbleDetails_[p].Rad_dev / count_);
            BubbleDetails_[p].Rad_mean /= count_;
        }
        p++;
    }
}
*/

void incFSI::ErrorFile()
{
    int NUM_STAGE, Order_RK = 6; // Number of stages in the RK method.
    double **ERK, **A_RK;        // Coefficients of Runge Kutta method.
    double RK[2];
    int inner, stage;
    double dt_ = 1E-5, F_T = Time, Initial_t_, t_;

    if (Order_RK == 1)
        NUM_STAGE = 1;
    else if (Order_RK == 4)
        NUM_STAGE = 4;
    else if (Order_RK == 5)
        NUM_STAGE = 6;
    else if (Order_RK == 6)
        NUM_STAGE = 7;
    else if (Order_RK == 8)
        NUM_STAGE = 13;

    std::vector<double> c_RK(NUM_STAGE), B_RK(NUM_STAGE), B_Hat_RK(NUM_STAGE);
    Allocate_2D_R(A_RK, NUM_STAGE, NUM_STAGE);
    Allocate_2D_R(ERK, 2, NUM_STAGE);

    // ------------ Set the coefficients -----------------------------------------------------------
    if (Order_RK == 1)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 1.0;
    }
    else if (Order_RK == 4)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 1.0 / 6.0;
        // Stage - 2 ;
        c_RK[1] = 0.5;
        B_RK[1] = 2.0 / 6.0;
        A_RK[1][0] = 0.5;
        // Stage - 3 ;
        c_RK[2] = 0.5;
        B_RK[2] = 2.0 / 6.0;
        A_RK[2][0] = 0.0;
        A_RK[2][1] = 0.5;
        // Stage - 4 ;
        c_RK[3] = 1.0;
        B_RK[3] = 1.0 / 6.0;
        A_RK[3][0] = 0.0;
        A_RK[3][1] = 0.0;
        A_RK[3][2] = 1.0;
    }
    else if (Order_RK == 5)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 35.0 / 384.0;
        // Stage - 2 ;
        c_RK[1] = 1.0 / 5.0;
        B_RK[1] = 0.0;
        A_RK[1][0] = 1.0 / 5.0;
        // Stage - 3 ;
        c_RK[2] = 3.0 / 10.0;
        B_RK[2] = 500.0 / 1113.0;
        A_RK[2][0] = 3.0 / 40.0;
        A_RK[2][1] = 9.0 / 40.0;
        // Stage - 4 ;
        c_RK[3] = 4.0 / 5.0;
        B_RK[3] = 125.0 / 192.0;
        A_RK[3][0] = 44.0 / 45.0;
        A_RK[3][1] = -56.0 / 15.0;
        A_RK[3][2] = 32.0 / 9.0;
        // Stage - 5 ;
        c_RK[4] = 8.0 / 9.0;
        B_RK[4] = -2187.0 / 6784.0;
        A_RK[4][0] = 19372.0 / 6561.0;
        A_RK[4][1] = -25360.0 / 2187.0;
        A_RK[4][2] = 64448.0 / 6561.0;
        A_RK[4][3] = -212.0 / 729.0;
        // Stage - 6 ;
        c_RK[5] = 1.0;
        B_RK[5] = 11.0 / 84.0;
        A_RK[5][0] = 9017.0 / 3168.0;
        A_RK[5][1] = -355.0 / 33.0;
        A_RK[5][2] = 46732.0 / 5247.0;
        A_RK[5][3] = 49.0 / 176.0;
        A_RK[5][4] = -5103.0 / 18656.0;
    }
    else if (Order_RK == 6)
    {
        // Stage - 1 ;
        c_RK[0] = 0.0;
        B_RK[0] = 9.0 / 180.0;
        // Stage - 2 ;
        c_RK[1] = 1.0;
        B_RK[1] = 0.0;
        A_RK[1][0] = 1.0;
        // Stage - 3 ;
        c_RK[2] = 0.5;
        B_RK[2] = 64.0 / 180.0;
        A_RK[2][0] = 3.0 / 8.0;
        A_RK[2][1] = 1.0 / 8.0;
        // Stage - 4 ;
        c_RK[3] = 2.0 / 3.0;
        B_RK[3] = 0.0;
        A_RK[3][0] = 8.0 / 27.0;
        A_RK[3][1] = 2.0 / 27.0;
        A_RK[3][2] = 8.0 / 27.0;
        // Stage - 5 ;
        c_RK[4] = (7.0 - sqrt(21.0)) / 14.0;
        B_RK[4] = 49.0 / 180.0;
        A_RK[4][0] = (9.0 * sqrt(21.0) - 21.0) / 392.0;
        A_RK[4][1] = -8.0 * (7.0 - sqrt(21.0)) / 392.0;
        A_RK[4][2] = 48.0 * (7.0 - sqrt(21.0)) / 392.0;
        A_RK[4][3] = -3.0 * (21.0 - sqrt(21.0)) / 392.0;
        // Stage - 6 ;
        c_RK[5] = (7.0 + sqrt(21.0)) / 14.0;
        B_RK[5] = 49.0 / 180.0;
        A_RK[5][0] = -5.0 * (231.0 + 51.0 * sqrt(21.0)) / 1960.0;
        A_RK[5][1] = -40.0 * (7.0 + sqrt(21.0)) / 1960.0;
        A_RK[5][2] = -320.0 * sqrt(21.0) / 1960.0;
        A_RK[5][3] = 3.0 * (21.0 + 121.0 * sqrt(21.0)) / 1960.0;
        A_RK[5][4] = 392.0 * (6.0 + sqrt(21.0)) / 1960.0;
        // Stage - 7 ;
        c_RK[6] = 1.0;
        B_RK[6] = 9.0 / 180.0;
        A_RK[6][0] = 15.0 * (22.0 + 7.0 * sqrt(21.0)) / 180.0;
        A_RK[6][1] = 120.0 / 180.0;
        A_RK[6][2] = 40.0 * (7.0 * sqrt(21.0) - 5.0) / 180.0;
        A_RK[6][3] = -63.0 * (3.0 * sqrt(21.0) - 2.0) / 180.0;
        A_RK[6][4] = -14.0 * (49.0 + 9.0 * sqrt(21.0)) / 180.0;
        A_RK[6][5] = 70.0 * (7.0 - sqrt(21.0)) / 180.0;
    }
    else if (Order_RK == 8)
    {
        // Stage - 1
        c_RK[0] = 0.0;
        B_RK[0] = 13451932.0 / 455176623.0;
        B_Hat_RK[0] = 14005451.0 / 335480064.0;
        // Stage - 2
        c_RK[1] = 1.0 / 18.0;
        B_RK[1] = 0.0;
        B_Hat_RK[1] = 0.0;
        A_RK[1][0] = 1.0 / 18.0;
        // Stage - 3
        c_RK[2] = 1.0 / 12.0;
        B_RK[2] = 0.0;
        B_Hat_RK[2] = 0.0;
        A_RK[2][0] = 1.0 / 48.0;
        A_RK[2][1] = 1.0 / 16.0;
        // Stage - 4
        c_RK[3] = 1.0 / 8.0;
        B_RK[3] = 0.0;
        B_Hat_RK[3] = 0.0;
        A_RK[3][0] = 1.0 / 32.0;
        A_RK[3][1] = 0.0;
        A_RK[3][2] = 3.0 / 32.0;
        // Stage - 5
        c_RK[4] = 5.0 / 16.0;
        B_RK[4] = 0.0;
        B_Hat_RK[4] = 0.0;
        A_RK[4][0] = 5.0 / 16.0;
        A_RK[4][1] = 0.0;
        A_RK[4][2] = -75.0 / 64.0;
        A_RK[4][3] = 75.0 / 64.0;
        // Stage - 6
        c_RK[5] = 3.0 / 8.0;
        B_RK[5] = -808719846.0 / 976000145.0;
        B_Hat_RK[5] = -59238493.0 / 1068277825.0;
        A_RK[5][0] = 3.0 / 80.0;
        A_RK[5][1] = 0.0;
        A_RK[5][2] = 0.0;
        A_RK[5][3] = 3.0 / 16.0;
        A_RK[5][4] = 3.0 / 20.0;
        // Stage - 7
        c_RK[6] = 59.0 / 200.0;
        B_RK[6] = 1757004468.0 / 5645159321.0;
        B_Hat_RK[6] = 181606767.0 / 758867731.0;
        A_RK[6][0] = 29443841.0 / 614563906;
        A_RK[6][1] = 0.0;
        A_RK[6][2] = 0.0;
        A_RK[6][3] = 77736538.0 / 692538347.0;
        A_RK[6][4] = -28693883.0 / 1125.0e6;
        A_RK[6][5] = 23124283.0 / 18.0e8;
        // Stage - 8
        c_RK[7] = 93.0 / 200.0;
        B_RK[7] = 656045339.0 / 265891186.0;
        B_Hat_RK[7] = 561292985.0 / 797845732.0;
        A_RK[7][0] = 16016141.0 / 946692911.0;
        A_RK[7][1] = 0.0;
        A_RK[7][2] = 0.0;
        A_RK[7][3] = 61564180.0 / 158732637.0;
        A_RK[7][4] = 22789713.0 / 633445777.0;
        A_RK[7][5] = 545815736.0 / 2771057229.0;
        A_RK[7][6] = -180193667.0 / 1043307555.0;
        // Stage - 9
        c_RK[8] = 5490023248.0 / 9719169821.0;
        B_RK[8] = -3867574721.0 / 1518517206.0;
        B_Hat_RK[8] = -1041891430.0 / 1371343529.0;
        A_RK[8][0] = 39632708.0 / 573591083.0;
        A_RK[8][1] = 0.0;
        A_RK[8][2] = 0.0;
        A_RK[8][3] = -433636366.0 / 683701615.0;
        A_RK[8][4] = -421739975.0 / 2616292301.0;
        A_RK[8][5] = 100302831.0 / 723423059.0;
        A_RK[8][6] = 790204164.0 / 839813087.0;
        A_RK[8][7] = 800635310.0 / 3783071287.0;
        // Stage - 10
        c_RK[9] = 13.0 / 20.0;
        B_RK[9] = 465885868.0 / 322736535.0;
        B_Hat_RK[9] = 760417239.0 / 1151165299.0;
        A_RK[9][0] = 246121993.0 / 1340847787.0;
        A_RK[9][1] = 0.0;
        A_RK[9][2] = 0.0;
        A_RK[9][3] = -37695042795.0 / 15268766246.0;
        A_RK[9][4] = -309121744.0 / 1061227803.0;
        A_RK[9][5] = -12992083.0 / 490766935.0;
        A_RK[9][6] = 6005943493.0 / 2108947869.0;
        A_RK[9][7] = 393006217.0 / 1396673457.0;
        A_RK[9][8] = 123872331.0 / 1001029789.0;
        // Stage - 11
        c_RK[10] = 1201146811.0 / 1299019798.0;
        B_RK[10] = 53011238.0 / 667516719.0;
        B_Hat_RK[10] = 118820643.0 / 751138087.0;
        A_RK[10][0] = -1028468189.0 / 846180014.0;
        A_RK[10][1] = 0.0;
        A_RK[10][2] = 0.0;
        A_RK[10][3] = 8478235783.0 / 508512852.0;
        A_RK[10][4] = 1311729495.0 / 1432422823.0;
        A_RK[10][5] = -10304129995.0 / 1701304382.0;
        A_RK[10][6] = -48777925059.0 / 3047939560.0;
        A_RK[10][7] = 15336726248.0 / 1032824649.0;
        A_RK[10][8] = -45442868181.0 / 3398467696.0;
        A_RK[10][9] = 3065993473.0 / 597172653.0;
        // Stage - 12
        c_RK[11] = 1.0;
        B_RK[11] = 2.0 / 45.0;
        B_Hat_RK[11] = -528747749.0 / 2220607170.0;
        A_RK[11][0] = 185892177.0 / 718116043.0;
        A_RK[11][1] = 0.0;
        A_RK[11][2] = 0.0;
        A_RK[11][3] = -3185094517.0 / 667107341.0;
        A_RK[11][4] = -477755414.0 / 1098053517.0;
        A_RK[11][5] = -703635378.0 / 230739211.0;
        A_RK[11][6] = 5731566787.0 / 1027545527.0;
        A_RK[11][7] = 5232866602.0 / 850066563.0;
        A_RK[11][8] = -4093664535.0 / 808688257.0;
        A_RK[11][9] = 3962137247.0 / 1805957418.0;
        A_RK[11][10] = 65686358.0 / 487910083.0;
        // Stage - 13
        c_RK[12] = 1.0;
        B_RK[12] = 0.0;
        B_Hat_RK[12] = 0.25;
        A_RK[12][0] = 403863854.0 / 491063109.0;
        A_RK[12][1] = 0.0;
        A_RK[12][2] = 0.0;
        A_RK[12][3] = -5068492393.0 / 434740067.0;
        A_RK[12][4] = -411421997.0 / 543043805.0;
        A_RK[12][5] = 652783627.0 / 914296604.0;
        A_RK[12][6] = 11173962825.0 / 925320556.0;
        A_RK[12][7] = -13158990841.0 / 6184727034.0;
        A_RK[12][8] = 3936647629.0 / 1978049680.0;
        A_RK[12][9] = -160528059.0 / 685178525.0;
        A_RK[12][10] = 248638103.0 / 1413531060.0;
        A_RK[12][11] = 0.0;
    }

    // ------------------------------------------------------------------------------

    double Pl_o, Pl_i, R_dot_dot_i, Rdot_i;
    // double Rdot_o;
    double R, y_;
    // double R_dot, y_dot, fac1, fac2, fac3, fac4, P_i, P_o, MU;
    double R_dot, y_dot, fac1, fac4, MU;
    t_ = 0.0;
    R = R_i0;
    y_ = 0.0;
    double R_outer;
    // double log_fac;
    MU = Mu;
    do
    {
        // copy initial data
        RK[0] = y_;
        RK[1] = R;
        Initial_t_ = t_;
        for (stage = 0; stage < NUM_STAGE; stage++)
        {
            // set time of the stage.
            t_ = Initial_t_ + c_RK[stage] * dt_;
            y_ = RK[0];
            R = RK[1];
            for (inner = 0; inner < stage; inner++)
            {
                y_ += A_RK[stage][inner] * ERK[0][inner];
                R += A_RK[stage][inner] * ERK[1][inner];
            }
            R_outer = pow((R * R * R + R_o0 * R_o0 * R_o0 - R_i0 * R_i0 * R_i0), 1.0 / 3.0);
            fac1 = 1.0 - R / R_outer;
            // fac2 = 1.0 + R / R_outer;
            // fac3 = (R_o0 * R_o0 * R_o0 - R_i0 * R_i0 * R_i0) / (R_outer * R_outer * R_outer);
            fac4 = 1.0 - pow((R / R_outer), 4.0);
            PB = PB_0 * (pow((R_i0 / R), 3.0 * 1.4));
            // Pl_o = p_inf - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
            
            //! Bugfix 31/05/2023, should use t_ and not Time
            //Pl_o = p_inf * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * Time)) - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
            Pl_o = p_inf * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * t_)) - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
            Pl_i = PB - 4.0 * MU * y_ / R - 2.0 * SIGMA / R;
            y_dot = (Pl_i - Pl_o) / (R * fac1) - 2.0 * y_ * y_ / R + 0.5 * y_ * y_ * fac4 / (R * fac1);
            R_dot = y_;
            ERK[0][stage] = dt_ * y_dot;
            ERK[1][stage] = dt_ * R_dot;
        }
        y_ = RK[0];
        R = RK[1];
        R_dot_dot_i = 0.0;
        for (stage = 0; stage < NUM_STAGE; stage++)
        {
            y_ += B_RK[stage] * ERK[0][stage];
            R += B_RK[stage] * ERK[1][stage];
            R_dot_dot_i += B_RK[stage] * ERK[0][stage] / dt_;
        }
        t_ = Initial_t_ + dt_;
    } while (t_ < F_T);

    R_i = R;
    R_o = pow((R * R * R + R_o0 * R_o0 * R_o0 - R_i0 * R_i0 * R_i0), 1.0 / 3.0);
    Rdot_i = y_;
    // Rdot_o = Rdot_i * R_i / R_o;
    PB = PB_0 * (pow((R_i0 / R), 3.0 * 1.4));
    // Pl_o = p_inf - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
    Pl_o = p_inf * (1.0 + drop_P0_dp * sin(2.0 * M_PI * drop_P0_freq * Time)) - 4.0 * MU * y_ * R * R / (R_outer * R_outer * R_outer) + 2.0 * SIGMA / R_outer;
    Pl_i = PB - 4.0 * MU * y_ / R - 2.0 * SIGMA / R;

    int N_P = 0, N_U = 0, N_V = 0, N_W = 0;
    double r_, P_Exact, U_Exact, V_Exact, W_Exact;
    P_Max_Error = 0.0;
    P_L2_Error = 0.0;
    U_Max_Error = 0.0;
    U_L2_Error = 0.0;
    V_Max_Error = 0.0;
    V_L2_Error = 0.0;
    W_Max_Error = 0.0;
    W_L2_Error = 0.0;

    int lev = finest_level;

    const amrex::Real *dx = geom[lev].CellSize();
    const amrex::Real *prob_lo = geom[lev].ProbLo();

    for (amrex::MFIter mfi(Pressure[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &P = Pressure[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &xvel = u[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &zvel = w[lev].const_array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);
        amrex::Array4<int const> const &umask = UMask[lev].const_array(mfi);
        amrex::Array4<int const> const &vmask = VMask[lev].const_array(mfi);
        amrex::Array4<int const> const &wmask = WMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) == 1)
            {
                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                r_ = std::sqrt(x * x + y * y + z * z);
                P_Exact = Pl_i - 0.5 * Rdot_i * Rdot_i * (R * R * R * R / (r_ * r_ * r_ * r_) - 1.0) + (0.5 * Rdot_i * Rdot_i * (R * R * R * R / (R_o * R_o * R_o * R_o) - 1.0) + Pl_o - Pl_i) * (1.0 / R - 1.0 / r_) / (1.0 / R - 1.0 / R_o);

                if (P_Max_Error < fabs(P(i, j, k) - P_Exact))
                    P_Max_Error = fabs(P(i, j, k) - P_Exact);
                P_L2_Error += (P(i, j, k) - P_Exact) * (P(i, j, k) - P_Exact);
                N_P++;
            }
            if (umask(i, j, k) == 1)
            {
                amrex::Real x = prob_lo[0] + dx[0] * i;
                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                r_ = std::sqrt(x * x + y * y + z * z);
                U_Exact = (Rdot_i * R * R / (r_ * r_)) * (x / r_);
                if (U_Max_Error < fabs(xvel(i, j, k) - U_Exact))
                    U_Max_Error = fabs(xvel(i, j, k) - U_Exact);
                U_L2_Error += (xvel(i, j, k) - U_Exact) * (xvel(i, j, k) - U_Exact);
                N_U++;
            }
            if (vmask(i, j, k) == 1)
            {
                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                amrex::Real y = prob_lo[1] + dx[1] * j;
                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                r_ = std::sqrt(x * x + y * y + z * z);
                V_Exact = (Rdot_i * R * R / (r_ * r_)) * (y / r_);
                if (V_Max_Error < fabs(yvel(i, j, k) - V_Exact))
                    V_Max_Error = fabs(yvel(i, j, k) - V_Exact);
                V_L2_Error += (yvel(i, j, k) - V_Exact) * (yvel(i, j, k) - V_Exact);
                N_V++;
            }
            if (wmask(i, j, k) == 1)
            {
                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                amrex::Real z = prob_lo[2] + dx[2] * k;
                r_ = std::sqrt(x * x + y * y + z * z);
                W_Exact = (Rdot_i * R * R / (r_ * r_)) * (z / r_);
                if (W_Max_Error < fabs(zvel(i, j, k) - W_Exact))
                    W_Max_Error = fabs(zvel(i, j, k) - W_Exact);
                W_L2_Error += (zvel(i, j, k) - W_Exact) * (zvel(i, j, k) - W_Exact);
                N_W++;
            }
        });
    }

    //! max and sum over all processes
    amrex::ParallelDescriptor::ReduceRealMax(P_Max_Error);
    amrex::ParallelDescriptor::ReduceRealMax(U_Max_Error);
    amrex::ParallelDescriptor::ReduceRealMax(V_Max_Error);
    amrex::ParallelDescriptor::ReduceRealMax(W_Max_Error);
    amrex::ParallelDescriptor::ReduceRealSum(P_L2_Error);
    amrex::ParallelDescriptor::ReduceRealSum(U_L2_Error);
    amrex::ParallelDescriptor::ReduceRealSum(V_L2_Error);
    amrex::ParallelDescriptor::ReduceRealSum(W_L2_Error);
    amrex::ParallelDescriptor::ReduceIntSum(N_P);
    amrex::ParallelDescriptor::ReduceIntSum(N_U);
    amrex::ParallelDescriptor::ReduceIntSum(N_V);
    amrex::ParallelDescriptor::ReduceIntSum(N_W);

    P_L2_Error = std::sqrt(P_L2_Error / N_P);
    U_L2_Error = std::sqrt(U_L2_Error / N_U);
    V_L2_Error = std::sqrt(V_L2_Error / N_V);
    W_L2_Error = std::sqrt(W_L2_Error / N_W);

    for (int i = 0; i < NUM_STAGE; i++)
        delete[] A_RK[i];

    for (int i = 0; i < 2; i++)
        delete[] ERK[i];

    delete[] A_RK;
    delete[] ERK;
}

//! compute mask on a level
void incFSI::ComputeMasks(int lev)
{
    amrex::ParallelDescriptor::Barrier();
    PMask[lev].setVal(1);

    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
            amrex::Array4<int> const &pmask_temp = PMaskTemp[lev].array(mfi);
            amrex::Array4<amrex::Real const> const &psi = solid->Psi().const_array(mfi);

            amrex::Box gbx(bx);
            gbx.grow(1);

            /// take intersection with domain box as we do not want to compute for cells outside domain
            amrex::Box isect = gbx & geom[lev].Domain();

            amrex::ParallelFor(isect,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (psi(i, j, k) >= 0.0)
                {
                    pmask(i, j, k) = 0;

                    /// check 6 nbrs
                    if 
                    (
                        psi(i - 1, j, k) < 0.0 ||
                        psi(i + 1, j, k) < 0.0 ||
                        psi(i, j - 1, k) < 0.0 ||
                        psi(i, j + 1, k) < 0.0 ||
                        psi(i, j, k - 1) < 0.0 ||
                        psi(i, j, k + 1) < 0.0 
                    )
                    {
                        pmask(i, j, k) = 2;
                    }
                }
                pmask_temp(i, j, k) = pmask(i, j, k);
            });
        }
    }

    PMaskBC(lev);

    /// UMask
    UMask[lev].setVal(1);
    for (amrex::MFIter mfi(UMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int> const &umask = UMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i - 1, j, k) != 1)
            {
                umask(i, j, k) = 0;
            }
        });
    }
    UMask[lev].FillBoundary();

    /// VMask
    VMask[lev].setVal(1);
    for (amrex::MFIter mfi(VMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int> const &vmask = VMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i, j - 1, k) != 1)
            {
                vmask(i, j, k) = 0;
            }
        });
    }
    VMask[lev].FillBoundary();

    /// VMask
    WMask[lev].setVal(1);
    for (amrex::MFIter mfi(WMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int> const &wmask = WMask[lev].array(mfi);
        amrex::Array4<int const> const &pmask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (pmask(i, j, k) != 1 && pmask(i, j - 1, k) != 1)
            {
                wmask(i, j, k) = 0;
            }
        });
    }
    WMask[lev].FillBoundary();
}

void incFSI::ComputeNodalMask(int lev, amrex::iMultiFab &ndmask_)
{
    ndmask_.setVal(1);

    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(ndmask_); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<int> const &ndmask = ndmask_.array(mfi);
            amrex::Array4<amrex::Real const> const &psi = solid->Psi().const_array(mfi);

            amrex::ParallelFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                amrex::Real psi_avg = (psi(i, j, k)     + psi(i - 1, j, k)     + psi(i - 1, j - 1, k)     + psi(i, j - 1, k) +
                                       psi(i, j, k - 1) + psi(i - 1, j, k - 1) + psi(i - 1, j - 1, k - 1) + psi(i, j - 1, k - 1))/8.0;
                if (psi_avg >= 0.0)
                {
                    ndmask(i, j, k) = 0;
                }
            });
        }
    }
}

void incFSI::MoveInterface(int RKStage)
{
    if (N_IF > 0 && movingInterface)
    {
        //! do interface related operations only on finest level
        {
            int lev = finest_level;
            int nsolid = 0;
            for (auto &&solid : interfaces[lev])
            {
                if (solid->isAdvectLS())
                {
                    if (RKStage == 2)
                    {
                        solid->TubeAdvectLevelSet(u[lev], v[lev], w[lev], dt);
                        RK2Avg_Psi(solid->Psi(), FRK_Psi[lev][nsolid]);
                        solid->Reinit();
                    }
                    else
                    {
                        //! copy new Psi in FRK_psi
                        if (RKOrder == 2)
                        {
                            CopyFRKPsi(FRK_Psi[lev][nsolid], solid->Psi());
                        }
                        solid->TubeIdentification();
                        solid->TubeAdvectLevelSet(u[lev], v[lev], w[lev], dt);

                        //! only if Euler time stepping is used
                        if (RKOrder == 1)
                        {
                            solid->Reinit();
                        }
                    }
                    nsolid++;
                }
                else
                {
                    solid->ComputeLevelSetMotion(Time, dt, RKStage);
                    
                    //* NOTE : As these steps are removed from computePsi function
                    //*        of interfaces needs to be added here.
                    solid->Reinit();
                    solid->PhaseFieldBC();
                }
            }

            for (auto &&solid : interfaces[lev])
            {
                if (solid->isAdvectLS())
                    solid->TubeIdentification();
            }

            GhostCellIdentification(lev);
        }
        
        {
            //! do an average down of the psi
            for (int i = 0; i < N_IF; i++)
            {
                for (int ilev = finest_level; ilev > 0; ilev--)
                {
                    auto &&solid_f = interfaces[ilev][i]; 
                    amrex::MultiFab &psi_f = solid_f->Psi();

                    auto &&solid_c = interfaces[ilev - 1][i];
                    amrex::MultiFab &psi_c = solid_c->Psi();

                    amrex::average_down(psi_f, psi_c, 0, 1, refRatio(ilev - 1));
                    psi_c.FillBoundary();                
                }
            }

            //! as GhostCellIdentfication is done only on finest level
            //! need these masks on coarse levels
            for (int ilev = finest_level; ilev > 0; ilev--)
            {
                ComputeMasks(ilev - 1);
            }
        }
        //! as the interface is moved compute P and vel in newly formed cut cells and faces
        //! compute vol first using all levels data
        ComputeVolume(false);

        //! NOTE: In computation of the P_interface value norm_shear_ is required on interface
        //!       which is computed in FillInVelocityComponents so do ComputeCutFaceVel first
        //!       Earlier it was done after FillInGhost (but since these operations were repeated so results would be same )
        ComputeCutFaceVel(finest_level);
        SetInterfacePressureVel(finest_level);
        FillInGhost(finest_level);
    }
    else
    {
        for (int lev = 0; lev <= finest_level; lev++)
        {
            PMask[lev].setVal(1);
            UMask[lev].setVal(1);
            VMask[lev].setVal(1);
            WMask[lev].setVal(1);
        }
    }
}

//! modal analysis
//! Before doing modal analysis, need to collect the interface data on one processor
//! The required data is only the cut point position and the data need not be sorted
void incFSI::SpHModalAnalysis()
{
    struct cutPoint
    {
        cutPoint()
        :
        x(0.0),
        y(0.0),
        z(0.0)
        {}

        cutPoint(const double& xi, const double& yi, const double& zi)
        :
        x(xi),
        y(yi),
        z(zi)
        {}
        double x, y, z;
    };

    //! collect the data for each interface
    std::vector<std::vector<cutPoint>> local_cut_points(N_IF);
    std::vector<int> local_npoint(N_IF, 0);

    int lev = finest_level;
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();

    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            std::vector<cutPoint> &points = local_cut_points[nsolid];
            points.reserve(bx.length(0));

            auto &icpt_data = solid->getInterceptData()[mfi];
            for (auto &&idt : icpt_data)
            {
                if (bx.contains(idt.cellid_))
                {
                    for (int ni = 0; ni < idt.n_intercepts; ni++)
                    {
                        amrex::Real x = prob_lo[0] + dx[0] * (idt.cellid_[0] + 0.5);
                        amrex::Real y = prob_lo[1] + dx[1] * (idt.cellid_[1] + 0.5);
                        amrex::Real z = prob_lo[2] + dx[2] * (idt.cellid_[2] + 0.5);
                        if (idt.type_[ni] == 0)
                        {
                            x += -idt.frac_[ni] * dx[0];
                        }
                        else if (idt.type_[ni] == 1)
                        {
                            y += -idt.frac_[ni] * dx[1];
                        }
                        else if (idt.type_[ni] == 2)
                        {
                            z += -idt.frac_[ni] * dx[2];
                        }

                        points.emplace_back(x, y, z);
                    }
                }
            }
        }
        local_npoint[nsolid] = local_cut_points[nsolid].size();
        nsolid++;
    }

    //! now collect the data on processor from 'getBubbleDistribution'
    std::vector<std::vector<cutPoint>> global_cut_points(N_IF);
    std::vector<int> global_npoints(N_IF);
    int nprocs = amrex::ParallelDescriptor::NProcs();
    int myrank = amrex::ParallelDescriptor::MyProc();
    MPI_Comm globalComm = amrex::ParallelContext::CommunicatorAll();

    // BubbleProcMap vector<int> => which processor will process the given bubble
    auto BubbleProcMap = getBubbleDistribution(N_IF, nprocs);
    {
        //! create a custum data type for transferring struct of 3 doubles
        int ndata = 3;

        MPI_Aint displacements[ndata] = {
            offsetof(cutPoint, x),
            offsetof(cutPoint, y),
            offsetof(cutPoint, z)};

        int block_lengths[ndata] = {1, 1, 1};
        MPI_Datatype types[ndata] = {
            MPI_DOUBLE,
            MPI_DOUBLE,
            MPI_DOUBLE};
        MPI_Datatype pointType;

        // 2- Create the type, and commit it
        MPI_Type_create_struct(ndata, block_lengths, displacements, types, &pointType);
        MPI_Type_commit(&pointType);

        for(int nsolid = 0; nsolid < N_IF; nsolid++)
        {
            //! get total number of points
            MPI_Allreduce(&local_npoint[nsolid], &global_npoints[nsolid], 1, MPI_INT, MPI_SUM, globalComm);

            //! array of local number of cuts
            int local_size_per_proc[nprocs];
            MPI_Allgather(&local_npoint[nsolid], 1, MPI_INT, local_size_per_proc, 1, MPI_INT, globalComm);

            //! the begining index on each process
            int disp[nprocs];
            int proc_begin_ = 0;
            for (int i = 0; i < myrank; ++i)
            {
                proc_begin_ += local_size_per_proc[i];
            }
            MPI_Allgather(&proc_begin_, 1, MPI_INT, disp, 1, MPI_INT, globalComm);

            if (BubbleProcMap[nsolid] == myrank)
                global_cut_points[nsolid].resize(global_npoints[nsolid]);

            MPI_Gatherv(local_cut_points[nsolid].data(), local_npoint[nsolid], pointType,
                        global_cut_points[nsolid].data(), local_size_per_proc, disp, pointType,
                        BubbleProcMap[nsolid], globalComm);
        }
        MPI_Type_free(&pointType);
    }

    //! now the global_cut_points on ioproc has all the data required
    //! now we can perform the modal analysis
    nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        if (myrank == BubbleProcMap[nsolid])
        {
            // double **Mat, *Vec, *Sol;
            int nrows = global_cut_points[nsolid].size();
            int ncols = sph_l * sph_l;
            // Allocate_2D_R(Mat, nrows, ncols);
            // Vec = new double[nrows];
            // Sol = new double[ncols];

            Eigen::MatrixXd Mat(nrows, ncols);
            Eigen::VectorXd Vec(nrows);
            // Eigen::VectorXd Sol(ncols);

            amrex::Real meanRad = 0;
            //! fill the matrix
            for (int i = 0; i < nrows; i++)
            {
                const cutPoint &cP = global_cut_points[nsolid][i];
                amrex::Real x = cP.x - solid->Xcp();
                amrex::Real y = cP.y - solid->Ycp();
                amrex::Real z = cP.z - solid->Zcp();
                amrex::Real r = std::sqrt(x * x + y * y + z * z);

                amrex::Real th = std::acos(z / r);
                amrex::Real ph = std::atan2(y, x);

                meanRad += r;
                Vec[i] = r;

                Mat(i, 0) = 1.0;
                int l = 1;
                for (int j = 1; j < sph_l; j++)
                {
                    for (int k = 0; k <= j; k++)
                    {
                        std::complex<double> Y = boost::math::spherical_harmonic(j, k, th, ph);
                        if (k == 0)
                        {
                            Mat(i, l) = Y.real();
                            l++;
                        }
                        else
                        {
                            Mat(i, l) = Y.real();
                            l++;
                            Mat(i, l) = -Y.imag();
                            l++;
                        }
                    }
                }
            }

            leastSquares ls(Mat);
            Eigen::VectorXd Sol = ls.getSolutionVec(Vec);

            // QRdcmp<double> QR(Mat, nrows, ncols);
            // QR.solve(Vec, Sol);
            Vec[0] = Sol[0];
            int l = 1;
            for (int j = 1; j < sph_l; j++)
            {
                Vec[j] = 0.0;
                for (int k = 0; k <= j; k++)
                {
                    if (k == 0)
                    {
                        Vec[j] += Sol[l] * Sol[l];
                        l++;
                    }
                    else
                    {
                        Vec[j] += Sol[l] * Sol[l];
                        l++;
                        Vec[j] += Sol[l] * Sol[l];
                        l++;
                    }
                }
                Vec[j] = sqrt(Vec[j]);
            }
            meanRad /= nrows;

            //! write the modes to file
            {
                std::string dirPath = "Output/modes";
                if (!std::filesystem::exists(dirPath))
                {
                    // Create the directory
                    if (std::filesystem::create_directories(dirPath))
                    {
                        amrex::PrintToFile("log") << "Directory created: " << dirPath << std::endl;
                    }
                    else
                    {
                        std::cerr << "Failed to create directory: " << dirPath << std::endl;
                    }
                }
                // else
                // {
                //     std::cout << "Directory already exists: " << dirPath << std::endl;
                // }

                std::string filename = dirPath  + "/" + solid->name() + ".dat";
                std::ofstream ofs(filename, std::ofstream::out | std::ofstream::app);
                ofs.flags(std::ofstream::dec | std::ofstream::scientific);
                ofs.precision(6);
                if (!ofs)
                {
                    std::cerr << "Error: failed to open file " << filename << '\n';
                    exit(1);
                }

                //! instead of norms write the actual modes itself
                ofs << Time << '\t';

                for (int i = 0; i < ncols; i++)
                {
                    ofs << Sol[i] << '\t';
                }
                ofs << '\n';
                ofs.close();
            }

            // for (int i = 0; i < nrows; i++)
            // {
            //     delete[] Mat[i];
            // }
            // delete[] Mat;
            // delete[] Vec;
            // delete[] Sol;
        }
        nsolid++;
    }   
}

} // namespace mycode
