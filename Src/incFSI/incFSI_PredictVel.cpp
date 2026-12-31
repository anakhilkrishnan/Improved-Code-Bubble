#include <incFSI.H>
#include <KernelTools.H>

namespace mycode
{

//! Round 3 (docs/r3-openmp.md, section 9.4): the box loops of this file run on threads through threadBoxFor
//! (ThreadFor.H): each cell writes only its own value and reads only other fields, so any thread count gives the same bits.
void incFSI::ComputeIntermediateVelocity(int lev)
{
    BL_PROFILE("ComputeIntermediateVelocity()");

    //! constants of the kernels: a GPU kernel cannot read members of this object or CPU pointers, so they are copied to
    //! local constants of the same name (docs/r3-gpu-port.md, section 3)
    const auto dx = geom[lev].CellSizeArray();
    const amrex::Real Mu = this->Mu, dt = this->dt;
    const bool Projection = this->Projection;

    /// compute x-component
    for(amrex::MFIter mfi(u[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &xvel = uold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = vold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &zvel = wold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &P = Pressure[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &ustar = u[lev].array(mfi);
        amrex::Array4<int const> const &umask = UMask[lev].const_array(mfi);

        amrex::Box box = get_valid_face_box(lev, bx, 0);

        threadBoxFor(box,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if(umask(i,j,k) == 1)
            {
                amrex::Real ue = 0.5 * (xvel(i, j, k) + xvel(i + 1, j, k));
                amrex::Real ux_e = (xvel(i + 1, j, k) - xvel(i, j, k)) / dx[0];
                amrex::Real fe = ue * ue - 2.0 * Mu * ux_e;

                amrex::Real uw = 0.5 * (xvel(i, j, k) + xvel(i - 1, j, k));
                amrex::Real ux_w = (xvel(i, j, k) - xvel(i - 1, j, k)) / dx[0];
                amrex::Real fw = uw * uw - 2.0 * Mu * ux_w;

                amrex::Real un = 0.5 * (xvel(i, j, k) + xvel(i, j + 1, k));
                amrex::Real vn = 0.5 * (yvel(i - 1, j + 1, k) + yvel(i, j + 1, k));
                amrex::Real uy_n = (xvel(i, j + 1, k) - xvel(i, j, k)) / dx[1];
                amrex::Real vx_n = (yvel(i, j + 1, k) - yvel(i - 1, j + 1, k)) / dx[0];
                amrex::Real fn = un * vn - Mu * (uy_n + vx_n);

                amrex::Real us = 0.5 * (xvel(i, j, k) + xvel(i, j - 1, k));
                amrex::Real vs = 0.5 * (yvel(i - 1, j, k) + yvel(i, j, k));
                amrex::Real uy_s = (xvel(i, j, k) - xvel(i, j - 1, k)) / dx[1];
                amrex::Real vx_s = (yvel(i, j, k) - yvel(i - 1, j, k)) / dx[0];
                amrex::Real fs = us * vs - Mu * (uy_s + vx_s);

                amrex::Real uf = 0.5 * (xvel(i, j, k) + xvel(i, j, k + 1));
                amrex::Real wf = 0.5 * (zvel(i - 1, j, k + 1) + zvel(i, j, k + 1));
                amrex::Real uz_f = (xvel(i, j, k + 1) - xvel(i, j, k)) / dx[2];
                amrex::Real wx_f = (zvel(i, j, k + 1) - zvel(i - 1, j, k + 1)) / dx[0];
                amrex::Real ff = uf * wf - Mu * (uz_f + wx_f);

                amrex::Real ub = 0.5 * (xvel(i, j, k) + xvel(i, j, k - 1));
                amrex::Real wb = 0.5 * (zvel(i - 1, j, k) + zvel(i, j, k));
                amrex::Real uz_b = (xvel(i, j, k) - xvel(i, j, k - 1)) / dx[2];
                amrex::Real wx_b = (zvel(i, j, k) - zvel(i - 1, j, k)) / dx[0];
                amrex::Real fb = ub * wb - Mu * (uz_b + wx_b);

                ustar(i, j, k) += dt * ((fw - fe) / dx[0] + (fs - fn) / dx[1] + (fb - ff) / dx[2]);

                if (Projection)
                {
                    amrex::Real dpdx = (P(i, j, k) - P(i - 1, j, k)) / dx[0];
                    ustar(i, j, k) -= dt * dpdx;
                }                
            }
        });
    }

    /// compute y component
    for(amrex::MFIter mfi(v[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &xvel = uold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = vold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &zvel = wold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &P = Pressure[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &vstar = v[lev].array(mfi);
        amrex::Array4<int const> const &vmask = VMask[lev].const_array(mfi);

        amrex::Box box = get_valid_face_box(lev, bx, 1);

        threadBoxFor(box,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if(vmask(i,j,k) == 1)
            {
                amrex::Real ue = 0.5 * (xvel(i + 1, j, k) + xvel(i + 1, j - 1, k));
                amrex::Real ve = 0.5 * (yvel(i, j, k) + yvel(i + 1, j, k));
                amrex::Real uy_e = (xvel(i + 1, j, k) - xvel(i + 1, j - 1, k)) / dx[1];
                amrex::Real vx_e = (yvel(i + 1, j, k) - yvel(i, j, k)) / dx[0];
                amrex::Real fe = ue * ve - Mu * (uy_e + vx_e);

                amrex::Real uw = 0.5 * (xvel(i, j, k) + xvel(i, j - 1, k));
                amrex::Real vw = 0.5 * (yvel(i, j, k) + yvel(i - 1, j, k));
                amrex::Real uy_w = (xvel(i, j, k) - xvel(i, j - 1, k)) / dx[1];
                amrex::Real vx_w = (yvel(i, j, k) - yvel(i - 1, j, k)) / dx[0];
                amrex::Real fw = uw * vw - Mu * (uy_w + vx_w);

                amrex::Real vn = 0.5 * (yvel(i, j, k) + yvel(i, j + 1, k));
                amrex::Real vy_n = (yvel(i, j + 1, k) - yvel(i, j, k)) / dx[1];
                amrex::Real fn = vn * vn - 2.0 * Mu * vy_n;

                amrex::Real vs = 0.5 * (yvel(i, j, k) + yvel(i, j - 1, k));
                amrex::Real vy_s = (yvel(i, j, k) - yvel(i, j - 1, k)) / dx[1];
                amrex::Real fs = vs * vs - 2.0 * Mu * vy_s;

                amrex::Real wf = 0.5 * (zvel(i, j, k + 1) + zvel(i, j - 1, k + 1));
                amrex::Real vf = 0.5 * (yvel(i, j, k) + yvel(i, j, k + 1));
                amrex::Real wy_f = (zvel(i, j, k + 1) - zvel(i, j - 1, k + 1)) / dx[1];
                amrex::Real vz_f = (yvel(i, j, k + 1) - yvel(i, j, k)) / dx[2];
                amrex::Real ff = wf * vf - Mu * (wy_f + vz_f);

                amrex::Real wb = 0.5 * (zvel(i, j, k) + zvel(i, j - 1, k));
                amrex::Real vb = 0.5 * (yvel(i, j, k) + yvel(i, j, k - 1));
                amrex::Real wy_b = (zvel(i, j, k) - zvel(i, j - 1, k)) / dx[1];
                amrex::Real vz_b = (yvel(i, j, k) - yvel(i, j, k - 1)) / dx[2];
                amrex::Real fb = wb * vb - Mu * (wy_b + vz_b);

                vstar(i, j, k) += dt * ((fw - fe) / dx[0] + (fs - fn) / dx[1] + (fb - ff) / dx[2]);

                if (Projection)
                {
                    amrex::Real dpdy = (P(i, j, k) - P(i, j - 1, k)) / dx[1];
                    vstar(i, j, k) -= dt * dpdy;
                }
            }
        });
    }

    /// compute z component
    for (amrex::MFIter mfi(w[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &xvel = uold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = vold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &zvel = wold[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &P = Pressure[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &wstar = w[lev].array(mfi);
        amrex::Array4<int const> const &wmask = WMask[lev].const_array(mfi);

        amrex::Box box = get_valid_face_box(lev, bx, 2);

        threadBoxFor(box,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (wmask(i,j,k) == 1)
            {
                amrex::Real ue = 0.5 * (xvel(i + 1, j, k) + xvel(i + 1, j, k - 1));
                amrex::Real we = 0.5 * (zvel(i, j, k) + zvel(i + 1, j, k));
                amrex::Real uz_e = (xvel(i + 1, j, k) - xvel(i + 1, j, k - 1)) / dx[2];
                amrex::Real wx_e = (zvel(i + 1, j, k) - zvel(i, j, k)) / dx[0];
                amrex::Real fe = ue * we - Mu * (uz_e + wx_e);

                amrex::Real uw = 0.5 * (xvel(i, j, k) + xvel(i, j, k - 1));
                amrex::Real ww = 0.5 * (zvel(i, j, k) + zvel(i - 1, j, k));
                amrex::Real uz_w = (xvel(i, j, k) - xvel(i, j, k - 1)) / dx[2];
                amrex::Real wx_w = (zvel(i, j, k) - zvel(i - 1, j, k)) / dx[0];
                amrex::Real fw = uw * ww - Mu * (uz_w + wx_w);

                amrex::Real wn = 0.5 * (zvel(i, j, k) + zvel(i, j + 1, k));
                amrex::Real vn = 0.5 * (yvel(i, j + 1, k) + yvel(i, j + 1, k - 1));
                amrex::Real wy_n = (zvel(i, j + 1, k) - zvel(i, j, k)) / dx[1];
                amrex::Real vz_n = (yvel(i, j + 1, k) - yvel(i, j + 1, k - 1)) / dx[2];
                amrex::Real fn = wn * vn - Mu * (wy_n + vz_n);

                amrex::Real ws = 0.5 * (zvel(i, j, k) + zvel(i, j - 1, k));
                amrex::Real vs = 0.5 * (yvel(i, j, k) + yvel(i, j, k - 1));
                amrex::Real wy_s = (zvel(i, j, k) - zvel(i, j - 1, k)) / dx[1];
                amrex::Real vz_s = (yvel(i, j, k) - yvel(i, j, k - 1)) / dx[2];
                amrex::Real fs = ws * vs - Mu * (wy_s + vz_s);

                amrex::Real wf = 0.5 * (zvel(i, j, k) + zvel(i, j, k + 1));
                amrex::Real wz_f = (zvel(i, j, k + 1) - zvel(i, j, k)) / dx[2];
                amrex::Real ff = wf * wf - 2.0 * Mu * wz_f;

                amrex::Real wb = 0.5 * (zvel(i, j, k) + zvel(i, j, k - 1));
                amrex::Real wz_b = (zvel(i, j, k) - zvel(i, j, k - 1)) / dx[2];
                amrex::Real fb = wb * wb - 2.0 * Mu * wz_b;

                wstar(i, j, k) += dt * ((fw - fe) / dx[0] + (fs - fn) / dx[1] + (fb - ff) / dx[2]);

                if (Projection)
                {
                    amrex::Real dpdz = (P(i, j, k) - P(i, j, k - 1)) / dx[2];
                    wstar(i, j, k) -= dt * dpdz;
                } 
            }
        });
    }
}

void incFSI::ComputeCollocatedVelocityField(int lev)
{
    BL_PROFILE("ComputeCollocatedVelocityField()");

    U[lev].setVal(0.0);
    const amrex::Box domain = geom[lev].Domain();

    //! a face that is neither fluid nor wall on both sides stops the run after the loop (KernelTools.H)
    KernelFlag bad_x, bad_y, bad_z;
    int *const bad_xp = bad_x.ptr(), *const bad_yp = bad_y.ptr(), *const bad_zp = bad_z.ptr();

    for (amrex::MFIter mfi(U[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &xvel = u[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &zvel = w[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &vel = U[lev].array(mfi);
        amrex::Array4<int const> const &mask = PMask[lev].const_array(mfi);
        amrex::Array4<int const> const &umask = UMask[lev].const_array(mfi);
        amrex::Array4<int const> const &vmask = VMask[lev].const_array(mfi);
        amrex::Array4<int const> const &wmask = WMask[lev].const_array(mfi);

        threadBoxFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (mask(i,j,k) == 1)
            {
                /// x component
                if (umask(i,j,k) == 1 && umask(i+1,j,k) == 1)
                {
                    vel(i, j, k, 0) = 0.5 * (xvel(i, j, k) + xvel(i + 1, j, k));
                }
                else if (umask(i,j,k) == 1 && umask(i+1,j,k) == 0)
                {
                    if (umask(i-1,j,k) == 1 && i > domain.smallEnd(0))
                    {
                        vel(i, j, k, 0) = 1.5 * (xvel(i, j, k) - 0.5 * xvel(i - 1, j, k));
                    }                    
                }
                else if (umask(i,j,k) == 0 && umask(i+1,j,k) == 1)
                {
                    if (umask(i+2,j,k) == 1 && i < domain.bigEnd(0))
                    {
                        vel(i, j, k, 0) = 1.5 * (xvel(i + 1, j, k) - 0.5 * xvel(i + 2, j, k));
                    }
                }
                else
                {
                    KernelFlag::raise(bad_xp);
                }

                /// y compoonent
                if (vmask(i,j,k) == 1 && vmask(i,j+1,k) == 1)
                {
                    vel(i, j, k, 1) = 0.5 * (yvel(i, j, k) + yvel(i, j + 1, k));
                }
                else if (vmask(i,j,k) == 1 && vmask(i,j+1,k) == 0)
                {
                    if (vmask(i,j-1,k) == 1 && j > domain.smallEnd(1))
                    {
                        vel(i, j, k, 1) = 1.5 * (yvel(i, j, k) - 0.5 * yvel(i, j - 1, k));
                    }
                }
                else if (vmask(i,j,k) == 0 && vmask(i,j+1,k) == 1)
                {
                    if (vmask(i,j+2,k) == 1 && j < domain.bigEnd(1))
                    {
                        vel(i, j, k, 1) = 1.5 * (yvel(i, j + 1, k) - 0.5 * yvel(i, j + 2, k));
                    }
                }
                else
                {
                    KernelFlag::raise(bad_yp);
                }

                /// z compoonent
                if (wmask(i,j,k) == 1 && wmask(i,j,k+1) == 1)
                {
                    vel(i, j, k, 2) = 0.5 * (zvel(i, j, k) + zvel(i, j, k + 1));
                }
                else if (wmask(i,j,k) == 1 && wmask(i,j,k+1) == 0)
                {
                    if (wmask(i,j,k-1) == 1 && k > domain.smallEnd(2))
                    {
                        vel(i, j, k, 2) = 1.5 * (zvel(i, j, k) - 0.5 * zvel(i, j, k - 1));
                    }
                }
                else if (wmask(i,j,k) == 0 && wmask(i,j,k+1) == 1)
                {
                    if (wmask(i,j,k+2) == 1 && k < domain.bigEnd(2))
                    {
                        vel(i, j, k, 2) = 1.5 * (zvel(i, j, k + 1) - 0.5 * zvel(i, j, k + 2));
                    }
                }
                else
                {
                    KernelFlag::raise(bad_zp);
                }
            }
        });
    }

    if (bad_x.raised()) amrex::Abort("Problem computing collocated x component of velocity");
    if (bad_y.raised()) amrex::Abort("Problem computing collocated y component of velocity");
    if (bad_z.raised()) amrex::Abort("Problem computing collocated z component of velocity");

    CollocatedVelBoundaryConditions(lev);
}

void incFSI::ComputeStaggeredVelocityField(int lev)
{
    BL_PROFILE("ComputeStaggeredVelocityField()");

    for(amrex::MFIter mfi(U[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &vel = U[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &xvel = u[lev].array(mfi);
        amrex::Array4<amrex::Real> const &yvel = v[lev].array(mfi);
        amrex::Array4<amrex::Real> const &zvel = w[lev].array(mfi);

        amrex::Array4<int const> const &umask = UMask[lev].const_array(mfi);
        amrex::Array4<int const> const &vmask = VMask[lev].const_array(mfi);
        amrex::Array4<int const> const &wmask = WMask[lev].const_array(mfi);

        /// grown cc box by 1 cell at hi side
        amrex::Box gbx(bx);
        for (int dir = 0; dir < AMREX_SPACEDIM; dir++)
        {
            gbx.growHi(dir, 1);
        }

        threadBoxFor(gbx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (umask(i,j,k) != 1)
            {
                xvel(i, j, k) = 0.5 * (vel(i, j, k, 0) + vel(i - 1, j, k, 0));
            }
            
            if (vmask(i,j,k) != 1)
            {
                yvel(i, j, k) = 0.5 * (vel(i, j, k, 1) + vel(i, j - 1, k, 1));
            }  

            if (wmask(i,j,k) != 1)
            {
                zvel(i, j, k) = 0.5 * (vel(i, j, k, 2) + vel(i, j, k - 1, 2));
            }           
        });
    }
}

} // namespace mycode
