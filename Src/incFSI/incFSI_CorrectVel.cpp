#include <incFSI.H>
#include <MLPoisson.H>
#include <AMReX_MultiFabUtil.H>
#include <ThreadFor.H>

namespace mycode
{

void incFSI::AMGPressurePoisson()
{
    BL_PROFILE("AMGPressurePoisson()");

    for (int lev = 0; lev <= finest_level; lev++)
    {
        const amrex::Real *dxinv = geom[lev].InvCellSize();

        for(amrex::MFIter mfi(RHS[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &rhs = RHS[lev].array(mfi);
            amrex::Array4<amrex::Real const> const &xvel = u[lev].const_array(mfi);
            amrex::Array4<amrex::Real const> const &yvel = v[lev].const_array(mfi);
            amrex::Array4<amrex::Real const> const &zvel = w[lev].const_array(mfi);
            amrex::Array4<int const> const &mask = PMask[lev].const_array(mfi);

            //! Round 3: on threads (ThreadFor.H); each cell writes only its own right-hand side
            threadBoxFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                if (mask(i,j,k) == 1)
                {
                    rhs(i, j, k) = dxinv[0] * (xvel(i + 1, j, k) - xvel(i, j, k)) 
                                + dxinv[1] * (yvel(i, j + 1, k) - yvel(i, j, k))
                                + dxinv[2] * (zvel(i, j, k + 1) - zvel(i, j, k));

                    if (!Projection)
                    {
                        rhs(i, j, k) /= dt;
                    }
                }
            });
        }
    }

    //! use MLPoisson
    MPI_Comm global_comm = amrex::ParallelContext::CommunicatorAll();
    MLPoisson PEqn(global_comm, &geom, &grids, &dmap, &interfaces);
    PEqn.setBCs(lobc_p, hibc_p);

    //! this has no effect on poisson solve as the Interfaces sent in have 
    //! wts already computed taking into account the bcs.
    //! only used to determine if the problem is singular
    PEqn.setIntBCs(p_int_bc);

    for (size_t i = 0; i < 2 * AMREX_SPACEDIM; i++)
    {
        PEqn.setBoundaryFunc(i, p_bcf[i]);
    }

    //! not used as wts are already computed
    // PEqn.setIntBoundaryFunc
    // (
    //     [](amrex::Real x, amrex::Real y, amrex::RealArray n, amrex::Real t) -> amrex::Real
    //     { 
    //         return 0.0; 
    //     }
    // );

    PEqn.setMask(amrex::GetVecOfPtrs(PMask));
    PEqn.setRhs(amrex::GetVecOfPtrs(RHS));
    PEqn.setSoln(amrex::GetVecOfPtrs(Pressure));
    PEqn.solve(Time);

    poisson_iter = PEqn.getNIterations();
    system_size = PEqn.getSystemSize();
    poisson_tol = PEqn.getResidue();

    if (N_IF > 0)
    {
        for (int lev = 0; lev <= finest_level; lev++)
        {
            bool IsBubble = false;
            std::vector<amrex::Array4<amrex::Real const>> psi_fab(N_IF);
            for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();
                amrex::Array4<amrex::Real> const &P = Pressure[lev].array(mfi);
                amrex::Array4<int const> const &mask = PMask[lev].const_array(mfi);

                for (int i = 0; i < N_IF; i++)
                {
                    psi_fab[i] = interfaces[lev][i]->Psi().const_array(mfi);
                }

                amrex::ParallelFor(bx,
                [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    if (mask(i,j,k) == 0)
                    {
                        IsBubble = false;
                        for (int p = 0; p < N_IF; p++)
                        {
                            if (psi_fab[p](i, j, k) > 0.0)
                            {
                                if (IsBubble)
                                {
                                    amrex::Print() << " Encountered merger!\n";
                                    exit(1);
                                }
                                P(i, j, k) = P_interface[p];
                                IsBubble = true;
                            }
                        }
                        if (!IsBubble)
                        {
                            amrex::Print() << " Didn't find any bubble!\n";
                            exit(1);
                        }
                    }
                });
            }
        }       
    }

    //! Avg down Pressure
    for (int lev = finest_level; lev > 0; lev--)
    {
        amrex::average_down(Pressure[lev], Pressure[lev - 1], 0, 1, ref_ratio[lev-1][0]);
    }

    //! fill one layer of the ghost cells on fine levels with quadratic interpolation
    PEqn.fillBoundaryFine();

    //* NOTE : do not want to overwrite c/f values filled in "fillBoundaryFine"
    //*        So not doing any fillPatch operations till final vel is found
    //* We have to make sure that there are 5 valid cells around any cut cell on
    //* finest level. Thus for pressure fillPatch will not be required

    /// need pressure values in cut cells before correction to velocity
    if(N_IF > 0)
        FillInGhost(finest_level);
    for (int lev = 0; lev <= finest_level; lev++)
    {
        /// fill the outer ghost cells ... needed before correction to velocity
        PressureBoundaryConditions(lev, Time, Pressure[lev]);
    }
}

//! Round 3 (docs/r3-openmp.md, section 9.4): the box loops run on threads through threadBoxFor (ThreadFor.H); the
//! pressure gradient of a face is now a variable of the cell's own (it was one variable shared by all cells of a loop,
//! written and read within each cell: the same values, now safe on threads)
void incFSI::ComputeFinalVelocityField(int lev)
{
    BL_PROFILE("ComputeFinalVelocityField()");

    const amrex::Real *dx = geom[lev].CellSize();

    /// correct x-component
    for (amrex::MFIter mfi(u[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &p = Pressure[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &xvel = u[lev].array(mfi);
        amrex::Array4<int const> const &umask = UMask[lev].const_array(mfi);

        amrex::Box box = get_valid_face_box(lev, bx, 0);

        threadBoxFor(box,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (umask(i,j,k) == 1)
            {
                const amrex::Real gradPx = (p(i, j, k) - p(i - 1, j, k)) / dx[0];
                if (Projection)
                {
                    xvel(i, j, k) -= gradPx;
                }
                else
                {
                    xvel(i, j, k) -= dt * gradPx;
                }
            }
        });
    }

    /// compute y-component
    for (amrex::MFIter mfi(v[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &p = Pressure[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &yvel = v[lev].array(mfi);
        amrex::Array4<int const> const &vmask = VMask[lev].const_array(mfi);

        amrex::Box box = get_valid_face_box(lev, bx, 1);

        threadBoxFor(box,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (vmask(i,j,k) == 1)
            {
                const amrex::Real gradPy = (p(i, j, k) - p(i, j - 1, k)) / dx[1];
                if (Projection)
                {
                    yvel(i, j, k) -= gradPy;
                }
                else
                {
                    yvel(i, j, k) -= dt * gradPy;
                }
            }
        });
    }

    /// compute z-component
    for (amrex::MFIter mfi(w[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &p = Pressure[lev].const_array(mfi);
        amrex::Array4<amrex::Real> const &zvel = w[lev].array(mfi);
        amrex::Array4<int const> const &wmask = WMask[lev].const_array(mfi);

        amrex::Box box = get_valid_face_box(lev, bx, 2);

        threadBoxFor(box,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
        {
            if (wmask(i,j,k) == 1)
            {
                const amrex::Real gradPz = (p(i, j, k) - p(i, j, k - 1)) / dx[2];
                if (Projection)
                {
                    zvel(i, j, k) -= gradPz;
                }
                else
                {
                    zvel(i, j, k) -= dt * gradPz;
                }
            }
        });
    }

    /// increment P
    /// if Projection  P = P/dt + Pstar
    /// if Projection is false .. the output of poisson solve is itself Pressure and not PStar
    if (Projection)
    {
        for (amrex::MFIter mfi(Pressure[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &p = Pressure[lev].array(mfi);
            amrex::Array4<amrex::Real const> const &pstar = Pstar[lev].const_array(mfi);
            amrex::Array4<int const> const &mask = PMask[lev].const_array(mfi);

            threadBoxFor(bx,
            [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept 
            {
                if (mask(i, j, k) == 1)
                {
                    p(i, j, k) = pstar(i, j, k) + p(i, j, k) / dt;
                }
            });
        }
        //! outer ghost values for updated P
        PressureBoundaryConditions(lev, Time, Pressure[lev]);
    }
}

} // namespace mycode
