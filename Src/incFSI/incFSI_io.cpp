#include <incFSI.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_MultiFabUtil.H>

#include <Utility.H>
#include <KernelTools.H>
#include <LevelSetKernels.H>
#include <AMReX_GpuAsyncArray.H>

namespace mycode
{

void incFSI::WriteFile()
{
    BL_PROFILE("incFSI::WriteFile()");
    /// derived fields
    Derive();

    if (write_cc)
    {
        WriteFile_cc();
        return;
    }

    int ncomp = 8;
    // const std::string& pltfile = amrex::Concatenate("Output/plt",Iter);
    sprintf(s, "%2.10f", float(Time));
    strcpy(s1, "Output/plt");
    strcat(s1, s);
    std::string pltfile(s1);

    amrex::Vector<amrex::MultiFab> plotmf(finest_level + 1);
    for (int lev = 0; lev <= finest_level; lev++)
    {
        plotmf[lev].define(amrex::convert(grids[lev], amrex::IndexType::TheNodeType()), dmap[lev], ncomp, 0);
        plotmf[lev].setVal(0.0);

        const auto dx = geom[lev].CellSizeArray();
        const int n_if = N_IF;
        std::vector<amrex::Array4<amrex::Real const>> psi_h(n_if);

        amrex::iMultiFab ndmask_(amrex::convert(grids[lev], amrex::IndexType::TheNodeType()), dmap[lev], 1, 0);
        ComputeNodalMask(lev, ndmask_);

        for (amrex::MFIter mfi(plotmf[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &f = plotmf[lev].array(mfi);

            amrex::Array4<amrex::Real const> const &xvel = u[lev].const_array(mfi);
            amrex::Array4<amrex::Real const> const &yvel = v[lev].const_array(mfi);
            amrex::Array4<amrex::Real const> const &zvel = w[lev].const_array(mfi);
            amrex::Array4<amrex::Real const> const &P = Pressure[lev].const_array(mfi);

            amrex::Array4<int const> const &mask_nd = ndmask_.const_array(mfi);

            for (int i = 0; i < N_IF; i++)
            {
                psi_h[i] = interfaces[lev][i]->Psi().const_array(mfi);
            }
            amrex::Gpu::AsyncArray<amrex::Array4<amrex::Real const>> psi_a(psi_h.data(), n_if);
            amrex::Array4<amrex::Real const> const *const psi_fab = psi_a.data();

            threadBoxFor(bx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (mask_nd(i, j, k) == 1)
                {
                    //! nodal vel
                    f(i, j, k, 0) = 0.25 * (xvel(i, j, k) + xvel(i, j - 1, k) 
                                          + xvel(i, j, k - 1) + xvel(i, j - 1, k - 1));
                    f(i, j, k, 1) = 0.25 * (yvel(i, j, k) + yvel(i - 1, j, k) 
                                          + yvel(i, j, k - 1) + yvel(i - 1, j, k - 1));
                    f(i, j, k, 2) = 0.25 * (zvel(i, j, k) + zvel(i - 1, j, k) 
                                          + zvel(i, j - 1, k) + zvel(i - 1, j - 1, k));
                    f(i, j, k, 3) = 0.125 * (P(i, j, k) + P(i - 1, j, k) + P(i - 1, j - 1, k) + P(i, j - 1, k)
                                           + P(i, j, k - 1) + P(i - 1, j, k - 1) + P(i - 1, j - 1, k - 1) + P(i, j - 1, k - 1));

					//! 11/06/2023 BUGFIX : Wy + Vz --> Wy - Vz
                    // omega_x = Wy - Vz
                    f(i, j, k, 4) = 0.5 * (zvel(i, j, k) - zvel(i, j - 1, k) + zvel(i - 1, j, k) - zvel(i - 1, j - 1, k)) / dx[1] 
                                  - 0.5 * (yvel(i, j, k) - yvel(i, j, k - 1) + yvel(i - 1, j, k) - yvel(i - 1, j, k - 1)) / dx[2];

					//! 11/06/2023 BUGFIX : Uz + Wx --> Uz - Wx
                    // omega_y = Uz - Wx
                    f(i, j, k, 5) = 0.5 * (xvel(i, j, k) - xvel(i, j, k - 1) + xvel(i, j - 1, k) - xvel(i, j - 1, k - 1)) / dx[2] 
                                  - 0.5 * (zvel(i, j, k) - zvel(i - 1, j, k) + zvel(i, j - 1, k) - zvel(i - 1, j - 1, k)) / dx[0];

					//! 11/06/2023 BUGFIX : Vx + Uy --> Vx - Uy
                    // omega_z = Vx - Uy
                    f(i, j, k, 6) = 0.5 * (yvel(i, j, k) - yvel(i - 1, j, k) + yvel(i, j, k - 1) - yvel(i - 1, j, k - 1)) / dx[0] 
                                  - 0.5 * (xvel(i, j, k) - xvel(i, j - 1, k) + xvel(i, j, k - 1) - xvel(i, j - 1, k - 1)) / dx[1];
                }

                //! nodal phi
                {
                    amrex::Real psi_avg = 0.0;
                    amrex::Real phi = 0.0;
                    for (int p = 0; p < n_if; p++)
                    {
                        psi_avg = 0.125 * (psi_fab[p](i, j, k) + psi_fab[p](i - 1, j, k) + psi_fab[p](i - 1, j - 1, k) + psi_fab[p](i, j - 1, k)
                                        +  psi_fab[p](i, j, k - 1) + psi_fab[p](i - 1, j, k - 1) + psi_fab[p](i - 1, j - 1, k - 1) + psi_fab[p](i, j - 1, k - 1));
                        phi += 0.5 + 0.5 * tanh(psi_avg / (2.0 * dx[0]));
                    }
                    f(i, j, k, 7) = phi;
                }
            });
        }
    }

    amrex::Vector<std::string> varname = {"vel_x", "vel_y", "vel_z", "P", "omega_x", "omega_y", "omega_z", "phi"};

    amrex::VisMF::SetNOutFiles(N_out_files);
    amrex::WriteMultiLevelPlotfile(pltfile, finest_level + 1, amrex::GetVecOfConstPtrs(plotmf),
                                   varname, geom, Time, amrex::Vector<int>(finest_level + 1, Iter),
                                   ref_ratio);
}

void incFSI::WriteFile_cc()
{
    int ncomp = 8;
    // const std::string& pltfile = amrex::Concatenate("Output/plt",Iter);
    sprintf(s, "%2.10f", float(Time));
    strcpy(s1, "Output/plt");
    strcat(s1, s);
    std::string pltfile(s1);

    amrex::Vector<amrex::MultiFab> plotmf(finest_level + 1);
    for (int lev = 0; lev <= finest_level; lev++)
    {
        plotmf[lev].define(grids[lev], dmap[lev], ncomp, 0);
        amrex::MultiFab::Copy(plotmf[lev], U[lev],           0, 0, 1, 0);
        amrex::MultiFab::Copy(plotmf[lev], U[lev],           1, 1, 1, 0);
        amrex::MultiFab::Copy(plotmf[lev], U[lev],           2, 2, 1, 0);
        amrex::MultiFab::Copy(plotmf[lev], Pressure[lev],    0, 3, 1, 0);
        amrex::MultiFab::Copy(plotmf[lev], Vorticity[lev],   0, 4, 1, 0);
        amrex::MultiFab::Copy(plotmf[lev], Vorticity[lev],   1, 5, 1, 0);
        amrex::MultiFab::Copy(plotmf[lev], Vorticity[lev],   2, 6, 1, 0);

        setInterfaceZero(lev, plotmf[lev]);

        const auto dx = geom[lev].CellSizeArray();
        const int n_if = N_IF;
        std::vector<amrex::Array4<amrex::Real const>> psi_h(n_if);
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &psi = plotmf[lev].array(mfi);

            for (int i = 0; i < N_IF; i++)
            {
                psi_h[i] = interfaces[lev][i]->Psi().const_array(mfi);
            }
            amrex::Gpu::AsyncArray<amrex::Array4<amrex::Real const>> psi_a(psi_h.data(), n_if);
            amrex::Array4<amrex::Real const> const *const psi_fab = psi_a.data();

            threadBoxFor(bx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                amrex::Real phi = 0.0;
                for (int p = 0; p < n_if; p++)
                {
                    phi += 0.5 + 0.5 * tanh(psi_fab[p](i, j, k) / (2.0 * dx[0]));
                }            
                // psi(i, j, k, 9) = phi;
                psi(i, j, k, 7) = phi;
            });
        }

        // amrex::MultiFab mask = amrex::ToMultiFab(PMask[lev]);
        // amrex::MultiFab::Copy(plotmf[lev], mask, 0, 8, 1, 0);

        //TODO remove this once the check is done
        // amrex::MultiFab layermask = amrex::ToMultiFab(interfaces[lev][0]->Mask());
        // amrex::MultiFab::Copy(plotmf[lev], layermask, 0, 9, 1, 0);
    }
    

    // amrex::Vector<std::string> varname = {"u", "v", "w", "P", "velmag", "omega_x", "omega_y", "omega_z", "mag_vort", "phi", "mask"};
    // amrex::Vector<std::string> varname = {"vel_x", "vel_y", "vel_z", "P", "omega_x", "omega_y", "omega_z", "phi", "mask", "layer_mask"};
    amrex::Vector<std::string> varname = {"vel_x", "vel_y", "vel_z", "P", "omega_x", "omega_y", "omega_z", "phi"};

    amrex::VisMF::SetNOutFiles(N_out_files);
    amrex::WriteMultiLevelPlotfile(pltfile, finest_level + 1, amrex::GetVecOfConstPtrs(plotmf),
                                   varname, geom, Time, amrex::Vector<int>(finest_level + 1, Iter),
                                   ref_ratio);
}

void incFSI::Derive()
{
    FillPatchAroundBox();

    MaxU = 0.0;
    for (int lev = 0; lev <= finest_level; lev++)
    {
        const auto dx = geom[lev].CellSizeArray();

        for (amrex::MFIter mfi(Umag[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            amrex::Array4<amrex::Real> const &vel = U[lev].array(mfi);
            amrex::Array4<amrex::Real> const &vel_mag = Umag[lev].array(mfi);
            amrex::Array4<int const> const &mask = PMask[lev].const_array(mfi);

            amrex::Array4<amrex::Real> const &omega = Vorticity[lev].array(mfi);
            amrex::Array4<amrex::Real> const &mag_vort = MagVort[lev].array(mfi);
            amrex::Array4<amrex::Real const> const &xvel = u[lev].const_array(mfi);
            amrex::Array4<amrex::Real const> const &yvel = v[lev].const_array(mfi);
            amrex::Array4<amrex::Real const> const &zvel = w[lev].const_array(mfi);

            threadBoxFor(bx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                if (mask(i,j,k) == 1)
                {
                    vel(i, j, k, 0) = 0.5 * (xvel(i + 1, j, k) + xvel(i, j, k));
                    vel(i, j, k, 1) = 0.5 * (yvel(i, j + 1, k) + yvel(i, j, k));
                    vel(i, j, k, 2) = 0.5 * (zvel(i, j, k + 1) + zvel(i, j, k));

                    vel_mag(i, j, k) = std::sqrt(vel(i, j, k, 0) * vel(i, j, k, 0) 
                                            + vel(i, j, k, 1) * vel(i, j, k, 1)
                                            + vel(i, j, k, 2) * vel(i, j, k, 2));

                    // vorticity computation
                    const amrex::Real uy = 0.25 * (xvel(i, j + 1, k) - xvel(i, j - 1, k) + xvel(i + 1, j + 1, k) - xvel(i + 1, j - 1, k)) / dx[1];
                    const amrex::Real uz = 0.25 * (xvel(i, j, k + 1) - xvel(i, j, k - 1) + xvel(i + 1, j, k + 1) - xvel(i + 1, j, k - 1)) / dx[2];

                    const amrex::Real vx = 0.25 * (yvel(i + 1, j + 1, k) - yvel(i - 1, j + 1, k) + yvel(i + 1, j, k) - yvel(i - 1, j, k)) / dx[0];
                    const amrex::Real vz = 0.25 * (yvel(i, j + 1, k + 1) - yvel(i, j + 1, k - 1) + yvel(i, j, k + 1) - yvel(i, j, k - 1)) / dx[2];

                    const amrex::Real wx = 0.25 * (zvel(i + 1, j, k + 1) - zvel(i - 1, j, k + 1) + zvel(i + 1, j, k) - zvel(i - 1, j, k)) / dx[0];
                    const amrex::Real wy = 0.25 * (zvel(i, j + 1, k) - zvel(i, j - 1, k) + zvel(i, j + 1, k + 1) - zvel(i, j - 1, k + 1)) / dx[1];

                    omega(i, j, k, 0) = (wy - vz);
                    omega(i, j, k, 1) = (uz - wx);
                    omega(i, j, k, 2) = (vx - uy);

                    mag_vort(i, j, k) = std::sqrt(omega(i, j, k, 0) * omega(i, j, k, 0)
                                                + omega(i, j, k, 1) * omega(i, j, k, 1)
                                                + omega(i, j, k, 2) * omega(i, j, k, 2));
                }
            });
        }

        //! the largest velocity magnitude over the fluid cells (after the loop above: a reduction of its own)
        const auto &vmag = Umag[lev].const_arrays();
        const auto &pmask = PMask[lev].const_arrays();
        const amrex::Real r = amrex::ParReduce(amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{}, Umag[lev],
        amrex::IntVect(0), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real>
        {
            return {pmask[b](i, j, k) == 1 ? vmag[b](i, j, k) : amrex::Real(0.0)};
        });
        MaxU = std::max(MaxU, r);
    }

    amrex::ParallelDescriptor::ReduceRealMax(MaxU);
    amrex::PrintToFile("log") << "max vel in domain = " << MaxU << "\n";
}

void incFSI::ComputeVorticity(int lev)
{
    const auto dx = geom[lev].CellSizeArray();

    for (amrex::MFIter mfi(Vorticity[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<int const> const &mask = PMask[lev].const_array(mfi);

        amrex::Array4<amrex::Real> const &mag_vort = MagVort[lev].array(mfi);
        amrex::Array4<amrex::Real const> const &xvel = u[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v[lev].const_array(mfi);
        amrex::Array4<amrex::Real const> const &zvel = w[lev].const_array(mfi);

        threadBoxFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (mask(i, j, k) == 1)
            {
                // vorticity computation
                const amrex::Real uy = 0.25 * (xvel(i, j + 1, k) - xvel(i, j - 1, k) + xvel(i + 1, j + 1, k) - xvel(i + 1, j - 1, k)) / dx[1];
                const amrex::Real uz = 0.25 * (xvel(i, j, k + 1) - xvel(i, j, k - 1) + xvel(i + 1, j, k + 1) - xvel(i + 1, j, k - 1)) / dx[2];

                const amrex::Real vx = 0.25 * (yvel(i + 1, j + 1, k) - yvel(i - 1, j + 1, k) + yvel(i + 1, j, k) - yvel(i - 1, j, k)) / dx[0];
                const amrex::Real vz = 0.25 * (yvel(i, j + 1, k + 1) - yvel(i, j + 1, k - 1) + yvel(i, j, k + 1) - yvel(i, j, k - 1)) / dx[2];

                const amrex::Real wx = 0.25 * (zvel(i + 1, j, k + 1) - zvel(i - 1, j, k + 1) + zvel(i + 1, j, k) - zvel(i - 1, j, k)) / dx[0];
                const amrex::Real wy = 0.25 * (zvel(i, j + 1, k) - zvel(i, j - 1, k) + zvel(i, j + 1, k + 1) - zvel(i, j - 1, k + 1)) / dx[1];

                const amrex::Real omega_x = (wy - vz);
                const amrex::Real omega_y = (uz - wx);
                const amrex::Real omega_z = (vx - uy);

                mag_vort(i, j, k) = std::sqrt(omega_x * omega_x + omega_y * omega_y + omega_z * omega_z);
            }
        });
    }
}

amrex::Real incFSI::ComputeVolIntegralKE()
{
    amrex::Vector<amrex::MultiFab> VolFractField(finest_level + 1);
    for (int lev = 0; lev <= finest_level; lev++)
    {
        VolFractField[lev].define(grids[lev], dmap[lev], 1, 0);

        const int n_if = N_IF;
        const auto lev_dx = geom[lev].CellSizeArray();
        //! 2 eps of Interface::ComputePhiFromPsi (every interface of a level has the level's cell size)
        const amrex::Real two_eps = 2.0 * (0.75 * std::min({lev_dx[0], lev_dx[1], lev_dx[2]}));
        std::vector<amrex::Array4<amrex::Real const>> psi_h(n_if);

        for (amrex::MFIter mfi(VolFractField[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();

            amrex::Array4<amrex::Real> const &vol_frac = VolFractField[lev].array(mfi);
            for (int ni = 0; ni < n_if; ni++)
            {
                psi_h[ni] = interfaces[lev][ni]->Psi().const_array(mfi);
            }
            amrex::Gpu::AsyncArray<amrex::Array4<amrex::Real const>> psi_a(psi_h.data(), n_if);
            amrex::Array4<amrex::Real const> const *const psi_fab = psi_a.data();

            threadBoxFor(bx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                //! the largest level-set value of all interfaces
                amrex::Real psi_max = psi_fab[0](i, j, k);
                for (int ni = 1; ni < n_if; ni++)
                {
                    const amrex::Real psi_ni = psi_fab[ni](i, j, k);
                    if (psi_max < psi_ni) psi_max = psi_ni;
                }
                vol_frac(i, j, k) = lsk::phiFromPsi(psi_max, two_eps);
            });
        }
    }

    amrex::Real KE = 0.0;
    amrex::Vector<CFMask> cfmask_(finest_level + 1);
    for (int lev = 0; lev <= finest_level; lev++)
    {
        cfmask_[lev].define(lev, geom, grids, dmap);

        const amrex::Real *dx = geom[lev].CellSize();
        const amrex::Real cell_vol = dx[0] * dx[1] * dx[1];

        //! one running sum over the levels, boxes and cells, in the order of the plain loops (KernelTools.H)
        const auto &xvel = u[lev].const_arrays();
        const auto &yvel = v[lev].const_arrays();
        const auto &zvel = w[lev].const_arrays();
        const auto &vol_frac = VolFractField[lev].const_arrays();
        const auto &cfmask = cfmask_[lev].Mask().const_arrays();
        const auto r = orderedReduce(amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{}, U[lev],
                                     amrex::GpuTuple<amrex::Real>{KE},
        [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real>
        {
            if (cfmask[b](i, j, k) == CFMask::covered) return {0.0};
            const amrex::Real ui = 0.5 * (xvel[b](i, j, k) + xvel[b](i + 1, j, k));
            const amrex::Real vi = 0.5 * (yvel[b](i, j, k) + yvel[b](i, j + 1, k));
            const amrex::Real wi = 0.5 * (zvel[b](i, j, k) + zvel[b](i, j, k + 1));

            const amrex::Real KEi = 0.5 * (ui * ui + vi * vi + wi * wi);
            return {KEi * cell_vol * (1.0 - vol_frac[b](i, j, k))};
        });
        KE = amrex::get<0>(r);
    }

    amrex::ParallelDescriptor::ReduceRealSum(KE);

    return KE;
}

void incFSI::WriteWallAxis()
{
    /*
    strcpy(s1, "Output/Axis-");
    sprintf(s, "%2.10f", float(Time));
    strcat(s1, s);
    strcat(s1, ".dat");

    std::ofstream XFile(s1, std::ofstream::out | std::ofstream::app);
    XFile.flags(std::ios::dec | std::ios::scientific);
    XFile.precision(5);

    const amrex::Box &domain = geom_.Domain();
    const amrex::Real *dx = geom_.CellSize();
    const amrex::Real *prob_lo = geom_.ProbLo();

    for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);
        amrex::Array4<amrex::Real const> const &xvel = u.const_array(mfi);
        amrex::Array4<amrex::Real const> const &yvel = v.const_array(mfi);

        amrex::Dim3 lo = amrex::lbound(bx);
        amrex::Dim3 hi = amrex::ubound(bx);
        int j = domain.length(1) / 2;
        int k = 0;

        //! if this box contains j
        if (j >= lo.y && j <= hi.y)
        {
            amrex::Real y = prob_lo[1] + dx[1] * j;
            for (int i = lo.x; i <= hi.x; i++)
            {
                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                amrex::Real uavg = 0.25 * (xvel(i, j, k) + xvel(i + 1, j, k) + xvel(i, j - 1, k) + xvel(i + 1, j - 1, k));
                amrex::Real Pavg = 0.5 * (P(i, j, k) + P(i, j - 1, k));
                XFile << x << "\t" << y << "\t" 
                      << uavg << "\t" << yvel(i, j, k) << "\t" 
                      << Pavg << "\t" << dx[0] << "\n";
            }
        }
    }
    XFile.close();

    strcpy(s1, "Output/Wall-");
    sprintf(s, "%2.10f", float(Time));
    strcat(s1, s);
    strcat(s1, ".dat");

    std::ofstream YFile(s1, std::ofstream::out | std::ofstream::app);
    YFile.flags(std::ios::dec | std::ios::scientific);
    YFile.precision(5);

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
            amrex::Real x = prob_lo[0];
            for (int j = lo.y; j <= hi.y; j++)
            {
                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                amrex::Real vavg = 0.25 * (yvel(i, j, k) + yvel(i - 1, j, k) + yvel(i, j + 1, k) + yvel(i - 1, j + 1, k));
                amrex::Real Pavg = 0.5 * (P(i, j, k) + P(i - 1, j, k));
                YFile << x << "\t" << y << "\t"
                      << xvel(i, j, k) << "\t" << vavg << "\t" << Pavg << "\t"
                      << wall_qty_[n].s_n << "\t" << wall_qty_[n].s_t << "\t"
                      << wall_qty_[n].Visc_Wall << "\t" << wall_qty_[n].Vor_Wall << "\t" << dx[1] << "\n";
                n++;
            }
        }
    }
    YFile.close();
    */
}

void incFSI::WriteDataFile()
{
    BL_PROFILE("incFSI::WriteDataFile()");
    ComputeBubbleDetails();
    amrex::Real KE = ComputeVolIntegralKE();
    
    //! additional info in Data.dat
    //! min/max of pressure and max of vel magnitude in the domain
    amrex::Vector<CFMask> cfmask_(finest_level+1);
    for (int lev = 0; lev <= finest_level; lev++)
    {
        cfmask_[lev].define(lev, geom, grids, dmap);
    }

    std::pair<double, double> minmaxP(std::numeric_limits<double>::max(), std::numeric_limits<double>::min());
    double maxUmag = std::numeric_limits<double>::min();

    //! compute vel mag first
    for (int lev = 0; lev <= finest_level; lev++)
    {
        Umag[lev].setVal(0.0);
        const auto &vel_mag = Umag[lev].arrays();
        const auto &xvel = u[lev].const_arrays();
        const auto &yvel = v[lev].const_arrays();
        const auto &zvel = w[lev].const_arrays();
        const auto &p = Pressure[lev].const_arrays();
        const auto &mask = PMask[lev].const_arrays();
        const auto &cfmask = cfmask_[lev].Mask().const_arrays();
        const double p_first = minmaxP.first, p_second = minmaxP.second, u_first = maxUmag;
        const auto r = amrex::ParReduce(amrex::TypeList<amrex::ReduceOpMin, amrex::ReduceOpMax, amrex::ReduceOpMax>{},
                                        amrex::TypeList<double, double, double>{}, Umag[lev], amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<double, double, double>
        {
            if (mask[b](i, j, k) != 1 || cfmask[b](i, j, k) == CFMask::covered) return {p_first, p_second, u_first};
            const double vx = 0.5 * (xvel[b](i + 1, j, k) + xvel[b](i, j, k));
            const double vy = 0.5 * (yvel[b](i, j + 1, k) + yvel[b](i, j, k));
            const double vz = 0.5 * (zvel[b](i, j, k + 1) + zvel[b](i, j, k));

            vel_mag[b](i, j, k) = std::sqrt(vx * vx + vy * vy + vz * vz);
            return {p[b](i, j, k), p[b](i, j, k), vel_mag[b](i, j, k)};
        });
        minmaxP.first = std::min(minmaxP.first, amrex::get<0>(r));
        minmaxP.second = std::max(minmaxP.second, amrex::get<1>(r));
        maxUmag = std::max(maxUmag, amrex::get<2>(r));
    }

    amrex::ParallelDescriptor::ReduceRealMin(minmaxP.first);
    amrex::ParallelDescriptor::ReduceRealMax(minmaxP.second);
    amrex::ParallelDescriptor::ReduceRealMax(maxUmag);

    //! Find min/max od pressure on bubble interface
    std::vector<std::pair<double, double>> minmaxP_Int(N_IF);
    {
        int lev = finest_level;

        int p = 0;
        for (auto &&solid : interfaces[lev])
        {
            minmaxP_Int[p] = std::pair<double, double>(std::numeric_limits<double>::max(), std::numeric_limits<double>::min());
            for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
            {
                auto &icpt_data = solid->getInterceptData()[mfi];

                for (auto &&idt : icpt_data)
                {
                    for (int ni = 0; ni < idt.n_intercepts; ni++)
                    {

                        minmaxP_Int[p].first = std::min(minmaxP_Int[p].first, idt.P[ni]);
                        minmaxP_Int[p].second = std::max(minmaxP_Int[p].second, idt.P[ni]);
                    }
                }
            }
            p++;
        }

        for (int i = 0; i < N_IF; i++)
        {
            amrex::ParallelDescriptor::ReduceRealMin(minmaxP_Int[i].first);
            amrex::ParallelDescriptor::ReduceRealMax(minmaxP_Int[i].second);
        }
    }

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        int lev = finest_level;
        std::ofstream iofile("Data.dat", std::ofstream::out | std::ofstream::app);
        iofile.flags(std::ofstream::dec | std::ofstream::scientific);
        iofile.precision(16);
        if (!iofile)
        {
            std::cerr << "Error: Output file for time trace could not be opened.\n";
            exit(1);
        }

        iofile << "\n"
               << Time << "\t";

        int nsolid = 0;
        for (auto &&solid : interfaces[lev])
        {
            iofile << solid->Volume() << "\t" << pow((3.0 * solid->Volume() / (4.0 * M_PI)), (1.0 / 3.0)) << "\t"
                   << P_interface[nsolid] << "\t" << solid->Volume_0() << "\t"
                   << P_interface0[nsolid] << "\t" << solid->Vol_Diff() << "\t"
                   << BubbleDetails_[nsolid].Xc << '\t'
                   << BubbleDetails_[nsolid].Yc << '\t'
                   << BubbleDetails_[nsolid].Zc << '\t'
                   << BubbleDetails_[nsolid].Rad_mean << '\t'
                   << BubbleDetails_[nsolid].Rad_dev << '\t'
                   << BubbleDetails_[nsolid].MAX_Rad << '\t'
                   << BubbleDetails_[nsolid].MIN_Rad << '\t';
            nsolid++;
        }

        iofile << poisson_iter << "\t" << system_size << "\t"
               << Max_P_Comp << "\t" << Max_Vel_Comp << "\t" << poisson_tol << "\t"
               << dt << "\t" << dt_adv << "\t" << dt_diff << "\t";
               //    << ls_reinit.getNumReintIter() << "\t" << ls_reinit.getLSReinitTolerance() << "\t"
        if(ErrorCheck)
        {
            iofile << PB << "\t" << R_i << "\t" << R_o << "\t" 
                   << P_Max_Error << "\t" << P_L2_Error << "\t" << U_Max_Error << "\t" << U_L2_Error << "\t"
                   << V_Max_Error << "\t" << V_L2_Error << "\t" << W_Max_Error << "\t" << W_L2_Error << "\t";
        }

        iofile << KE << '\t';

        iofile << minmaxP.first << '\t' << minmaxP.second << '\t' << maxUmag;

        for (int i = 0; i < N_IF; i++)
        {
            iofile << '\t' << minmaxP_Int[i].first << '\t' << minmaxP_Int[i].second;
        }

        iofile.close();
    }
}

/*
void incFSI::WriteDataFile()
{
    amrex::Real Pw_0, Pw_1, Pw_2, Pwn_1, Pwn_2, s_n, s_t;
    amrex::Real Pwall[5];
    ComputeBubbleDetails(s_n, s_t);
    const amrex::Box &domain = geom_.Domain();
    const amrex::Real *dx = geom_.CellSize();
    const amrex::Real *prob_lo = geom_.ProbLo();

    //! get the root process to BCast the Pwall data
    int i = domain.smallEnd(0);
    int j = domain.length(1) / 2;
    int k = 0;
    amrex::IntVect cell(AMREX_D_DECL(i, j, k));
    int cell_proc = -1;
    for (size_t i = 0; i < grid_.size(); i++)
    {
        if (grid_[i].contains(cell))
        {
            cell_proc = dmap_[i];
        }
    }

    for (amrex::MFIter mfi(Pressure); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &P = Pressure.const_array(mfi);
        
        if (bx.contains(cell))
        {
            cell_proc = amrex::ParallelDescriptor::MyProc();
            amrex::Real x = prob_lo[0];
            amrex::Real x1 = prob_lo[0] + dx[0] * (i + 1 + 0.5);
            amrex::Real x2 = prob_lo[0] + dx[0] * (i + 2 + 0.5);
            amrex::Real x3 = prob_lo[0] + dx[0] * (i + 3 + 0.5);

            amrex::Real y = prob_lo[1] + dx[1] * j;
            amrex::Real y1 = prob_lo[1] + dx[1] * (j + 1);
            amrex::Real y2 = prob_lo[1] + dx[1] * (j + 2);
            amrex::Real y3 = prob_lo[1] + dx[1] * (j + 3);

            Pw_0 = P(i, j, k);
            //! Lagrange interpolation
            Pw_1 = ((x - x2) * P(i + 1, j, k) - (x - x1) * P(i + 2, j, k)) / (x1 - x2);
            Pw_2 = ((x - x3) * P(i + 2, j, k) - (x - x2) * P(i + 3, j, k)) / (x2 - x3);
            Pwn_1 = ((y - y2) * P(i, j + 1, k) - (y - y1) * P(i, j + 2, k)) / (y1 - y2);
            Pwn_2 = ((y - y3) * P(i, j + 2, k) - (y - y2) * P(i, j + 3, k)) / (y2 - y3);

            //! copied for BCast
            Pwall[0] = Pw_0;
            Pwall[1] = Pw_1;
            Pwall[2] = Pw_2;
            Pwall[3] = Pwn_1;
            Pwall[4] = Pwn_2;
        }
    }   

    //! Bcast the values from cell_proc
    amrex::ParallelDescriptor::Barrier();
    amrex::ParallelDescriptor::Bcast(Pwall, 5, cell_proc);

    if (amrex::ParallelDescriptor::IOProcessor())
    {
        std::ofstream iofile("Data.dat", std::ofstream::out | std::ofstream::app);
        iofile.flags(std::ofstream::dec | std::ofstream::scientific);
        iofile.precision(16);
        if (!iofile)
        {
            std::cerr << "Error: Output file for time trace could not be opened.\n";
            exit(1);
        }

        iofile << std::endl
               << Time << "\t"
               << BubbleDetails_[0].Xc << "\t"
               << BubbleDetails_[0].Xu << "\t"
               << BubbleDetails_[0].Xd << "\t"
               << BubbleDetails_[0].Vu << "\t"
               << BubbleDetails_[0].Vd << "\t"
               << BubbleDetails_[0].Curvature_u << "\t"
               << BubbleDetails_[0].Curvature_d << "\t"
               << interfaces[i]->Volume() << "\t"
               << pow((3.0 * interfaces[i]->Volume() / (4.0 * M_PI)), (1.0 / 3.0)) << "\t"
               << P_interface[0] << "\t"
               //    << Pw_0 << "\t" << Pw_1 << "\t" << Pw_2 << "\t" << Pwn_1 << "\t" << Pwn_2 << "\t"
               << Pwall[0] << "\t" << Pwall[1] << "\t" << Pwall[2] << "\t" << Pwall[3] << "\t" << Pwall[4] << "\t"
               << s_n << "\t" << s_t << "\t"
               << interfaces[0]->Volume_0() << "\t"
               << P_interface0[0] << "\t"
               << poisson_iter << "\t" << system_size << "\t"
               << Max_P_Comp << "\t" << Max_Vel_Comp << "\t" << poisson_tol << "\t"
               << interfaces[0]->Vol_Diff() << "\t"
               << BubbleDetails_[0].Rad_mean << "\t" << BubbleDetails_[0].MAX_Rad << "\t"
               << BubbleDetails_[0].MIN_Rad << "\t" << BubbleDetails_[0].Rad_dev << "\t"
               << dt << "\t" << dt_adv << "\t" << dt_diff;

        // for (int i = 0; i < N_Bub; i++)
        //     iofile << "\t" << interfaces[i]->Volume();
        // for (int i = 0; i < N_Bub; i++)
        //     iofile << "\t" << interfaces[i]->Vol_Diff();
        // for (int i = 0; i < N_Bub; i++)
        //     iofile << "\t" << P_interface[i];
        iofile.close();
    }
}
*/

//!Restart
void incFSI::WriteCheckpointFile(const std::string &dir)
{
    BL_PROFILE("incFSI::WriteCheckpointFile()");
    std::string checkpointname = dir + "/chk_tmp";
    amrex::PrintToFile("log") << "writing checkpoint file " << checkpointname << "\n";

    const int nlevels = finest_level + 1;
    amrex::PreBuildDirectorHierarchy(checkpointname, "Level_", nlevels, true);
    // write Header file
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        std::string HeaderFileName(checkpointname + "/Header");
        amrex::VisMF::IO_Buffer io_buffer(amrex::VisMF::IO_Buffer_Size);
        std::ofstream HeaderFile;
        HeaderFile.rdbuf()->pubsetbuf(io_buffer.dataPtr(), io_buffer.size());
        HeaderFile.open(HeaderFileName.c_str(), std::ofstream::out |
                                                    std::ofstream::trunc |
                                                    std::ofstream::binary);
        if (!HeaderFile.good())
        {
            amrex::FileOpenFailed(HeaderFileName);
        }

        HeaderFile.precision(17);

        // write out title line
        HeaderFile << "Checkpoint file for incFSI\n";

        // write out finest_level
        HeaderFile << finest_level << "\n";

        // write out Iter
        HeaderFile << Iter;
        HeaderFile << "\n";

        // write out dt
        //! note that dt is corresponding to next step
        HeaderFile << dt;
        HeaderFile << "\n";

        // write out time
        //! note that time is corresponding to Iter
        HeaderFile << Time;
        HeaderFile << "\n";

        // write the BoxArray at each level
        for (int lev = 0; lev <= finest_level; ++lev) 
        {
            boxArray(lev).writeOn(HeaderFile);
            HeaderFile << '\n';
        }

        //! for coupled problem forces on interfaces will be required
        // no. of interfaces
        HeaderFile << N_IF;
        HeaderFile << '\n';

        //! only write for level zero as same on all levels

        // for (int lev = 0; lev <= finest_level; ++lev)
        {
            for (auto &&solid : interfaces[0])
            {
                if (!solid->isAdvectLS())
                {
                    HeaderFile << solid->FPx << " " << solid->FPy << " "
                            << solid->FVx << " " << solid->FVy << " "
                            << solid->MomP_z << " " << solid->MomV_z;
                    HeaderFile << '\n';
                }            
            }
        }

        //! also the position, translational vel, rotational vel are required
        //! only write for level zero as same on all levels

        // for (int lev = 0; lev <= finest_level; ++lev)
        {
            for (auto &&solid : interfaces[0])
            {
                if (!solid->isAdvectLS())
                {
                    HeaderFile << solid->Xcp() << " " << solid->Ycp() << " " << solid->Thetacp() << " "
                               << solid->ddt_xcp() << " " << solid->ddt_ycp() << " " << solid->ddt_thetacp() << " " << solid->d2dt2_thetacp();
                    HeaderFile << '\n';
                }               
            }
        }

        //! write vol and P_interface for advecting interfaces
        //! only write for level zero as same on all levels
                
        // for (int lev = 0; lev <= finest_level; ++lev)
        {
            int nsolid = 0;
            for (auto &&solid : interfaces[0])
            {
                if (solid->isAdvectLS())
                {
                    HeaderFile << solid->Volume_0() << " " << solid->Volume() << " " << P_interface0[nsolid] << " " << P_interface[nsolid];
                    HeaderFile << '\n';
                    nsolid++;
                }
            }
        }

        //! cycle avg related qty
        // if (do_cycle_avg)
        // {
        //     //! Time
        //     HeaderFile << Time_period << " " << Time_init << " " << Time_final << " " << dt_curr << " " << dt_next;
        //     HeaderFile << '\n';

        //     //! avg qty
        //     HeaderFile << Av_dxdt << " " << Av_dydt << " "
        //                << Av_FPx << " " << Av_FPy << " "
        //                << Av_FVx << " " << Av_FVy << " "
        //                << Av_MomPz << " " << Av_MomVz << " "
        //                << Av_Power_FxP << " " << Av_Power_FyP << " "
        //                << Av_Power_FxV << " " << Av_Power_FyV << " "
        //                << Av_Power_MzP << " " << Av_Power_MzV << " "
        //                << Av_Dissipation;
        //     HeaderFile << '\n';
        // }
    }

    //
    // In checkpoint files always write out FABs in NATIVE format.
    //
    amrex::FABio::Format thePrevFormat = amrex::FArrayBox::getFormat();
    amrex::FArrayBox::setFormat(amrex::FABio::FAB_NATIVE);

    amrex::VisMF::SetNOutFiles(N_out_files);
    //! write data
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        amrex::VisMF::Write(u[lev], amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "u"));
        amrex::VisMF::Write(v[lev], amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "v"));
        amrex::VisMF::Write(w[lev], amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "w"));
        amrex::VisMF::Write(Pressure[lev], amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "P"));
    }

    //! for interfaces with advection of level set Psi will also be required 
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        for (auto &&solid : interfaces[lev])
        {
            if (solid->isAdvectLS())
            {
                std::string var_name = solid->name() + "_Psi";
                amrex::VisMF::Write(solid->Psi(), amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", var_name));
            }
        }   
    }
    //
    // Restore the previous FAB format.
    //
    amrex::FArrayBox::setFormat(thePrevFormat);
}
namespace
{
    // utility to skip to next line in Header
    void GotoNextLine(std::istream &is)
    {
        constexpr std::streamsize bl_ignore_max{100000};
        is.ignore(bl_ignore_max, '\n');
    }

    void GetCheckFileName(std::string &check_file)
    {
        //! check status in InputR/status.dat and Input/status.dat
        int stat = 0, statR = 0;
        amrex::Real T = 0.0, TR = 0.0;
        // Input/status
        {
            std::string File("Input/status.dat");
            std::string word;
            std::ifstream dataFile(File);

            std::string lineContents;
            while (getline(dataFile, lineContents))
            {
                std::stringstream ss(lineContents);
                ss >> word; // time
                T = std::stod(word);
                ss >> word; // status
                stat = std::stoi(word);
            }
            dataFile.close();
        }
        // InputR/status
        {
            std::string File("InputR/status.dat");
            std::string word;
            std::ifstream dataFile(File);

            std::string lineContents;
            while (getline(dataFile, lineContents))
            {
                std::stringstream ss(lineContents);
                ss >> word; // time
                TR = std::stod(word);
                ss >> word; // status
                statR = std::stoi(word);
            }
            dataFile.close();
        }

        if (stat == 1 && statR == 1)
        {
            if (T > TR)
            {
                check_file = "Input/chk";
            }
            else
            {
                check_file = "InputR/chk";
            }
        }
        else if (stat == 1)
        {
            check_file = "Input/chk";
        }
        else if (statR == 1)
        {
            check_file = "InputR/chk";
        }
        else
        {
            amrex::Abort("chk files are currupted.. can not restart");
        }
    }

} // namespace

void incFSI::ReadCheckpointFile()
{
    GetCheckFileName(chk_file);
    amrex::PrintToFile("log") << "Restart from checkpoint " << chk_file << "\n";

    // Header
    std::string File(chk_file + "/Header");

    amrex::VisMF::IO_Buffer io_buffer(amrex::VisMF::GetIOBufferSize());

    amrex::Vector<char> fileCharPtr;
    amrex::ParallelDescriptor::ReadAndBcastFile(File, fileCharPtr);
    std::string fileCharPtrString(fileCharPtr.dataPtr());
    std::istringstream is(fileCharPtrString, std::istringstream::in);

    std::string line, word;

    // read in title line
    std::getline(is, line);

    // read in finest_level
    is >> finest_level;
    GotoNextLine(is);

    // read in istep
    is >> Iter;

    // read in dt
    is >> dt;

    // read in time
    is >> Time;

    // read BoxArray
    for (int lev = 0; lev <= finest_level; ++lev) 
    {
        // read in level 'lev' BoxArray from Header
        amrex::BoxArray ba;
        ba.readFrom(is);
        GotoNextLine(is);

        // create a distribution mapping
        amrex::DistributionMapping dm { ba, amrex::ParallelDescriptor::NProcs() };

        // set BoxArray grids and DistributionMapping dmap in AMReX_AmrMesh.H class
        //! set only if the  finest_level <= max_level
        if (lev <= max_level)
        {
            SetBoxArray(lev, ba);
            SetDistributionMap(lev, dm);

            //! Before reading interface data
            //! interface should be created first
            AllocateMemoryInterface(lev, ba, dm);
        }        
    }

    //! now as the box array is read can set the finest_level = max_level if finest_level > max_level
    bool do_reinit = false;
    if (finest_level > max_level)
    {
        finest_level = max_level;
        do_reinit = true;
    }

    //! read interface forces
    int n;
    is >> n;
    GotoNextLine(is);

    //! Read for level 0
    // for (int lev = 0; lev <= finest_level; ++lev)
    {
        for (int i = 0; i < n; i++)
        {
            if (!interfaces[0][i]->isAdvectLS())
            {
                // read in array of forces
                std::getline(is, line);
                {
                    std::istringstream lis(line);
                    lis >> word;
                    interfaces[0][i]->FPx = std::stod(word);
                    lis >> word;
                    interfaces[0][i]->FPy = std::stod(word);
                    lis >> word;
                    interfaces[0][i]->FVx = std::stod(word);
                    lis >> word;
                    interfaces[0][i]->FVy = std::stod(word);
                    lis >> word;
                    interfaces[0][i]->MomP_z = std::stod(word);
                    lis >> word;
                    interfaces[0][i]->MomV_z = std::stod(word);
                }
            }
        }
    }

    //! set for other levels
    for (int lev = 1; lev <= finest_level; ++lev)
    {
        for (int i = 0; i < n; i++)
        {
            if (!interfaces[lev][i]->isAdvectLS())
            {
                interfaces[lev][i]->FPx = interfaces[0][i]->FPx;
                interfaces[lev][i]->FPy = interfaces[0][i]->FPy;
                interfaces[lev][i]->FVx = interfaces[0][i]->FVx;
                interfaces[lev][i]->FVy = interfaces[0][i]->FVy;
                interfaces[lev][i]->MomP_z = interfaces[0][i]->MomP_z;
                interfaces[lev][i]->MomV_z = interfaces[0][i]->MomV_z;
            }
        }
    }

    //! read interface posn, vel on level 0
    // for (int lev = 0; lev <= finest_level; ++lev)
    {
        for (int i = 0; i < n; i++)
        {
            if (!interfaces[0][i]->isAdvectLS())
            {
                std::getline(is, line);
                {
                    std::istringstream lis(line);
                    lis >> word;
                    interfaces[0][i]->SetXcp(std::stod(word));
                    lis >> word;
                    interfaces[0][i]->SetYcp(std::stod(word));
                    lis >> word;
                    interfaces[0][i]->SetThetacp(std::stod(word));
                    lis >> word;
                    interfaces[0][i]->SetDdt_xcp(std::stod(word));
                    lis >> word;
                    interfaces[0][i]->SetDdt_ycp(std::stod(word));
                    lis >> word;
                    interfaces[0][i]->SetDdt_thetacp(std::stod(word));
                    lis >> word;
                    interfaces[0][i]->SetD2dt2_thetacp(std::stod(word));
                }
            }        
        }
    }

    //! set interface posn, vel on other levels
    for (int lev = 1; lev <= finest_level; ++lev)
    {
        for (int i = 0; i < n; i++)
        {
            if (!interfaces[lev][i]->isAdvectLS())
            {
                interfaces[lev][i]->SetXcp(interfaces[0][i]->Xcp());
                interfaces[lev][i]->SetYcp(interfaces[0][i]->Ycp());
                interfaces[lev][i]->SetThetacp(interfaces[0][i]->Thetacp());
                interfaces[lev][i]->SetDdt_xcp(interfaces[0][i]->ddt_xcp());
                interfaces[lev][i]->SetDdt_ycp(interfaces[0][i]->ddt_ycp());
                interfaces[lev][i]->SetDdt_thetacp(interfaces[0][i]->ddt_thetacp());
                interfaces[lev][i]->SetD2dt2_thetacp(interfaces[0][i]->d2dt2_thetacp());
            }        
        }
    }

    //! Read vol and P_interface for advecting interfaces on lev 0
    // for (int lev = 0; lev <= finest_level; ++lev)
    {
        int nsolid = 0;
        for (auto &&solid : interfaces[0])
        {
            if (solid->isAdvectLS())
            {
                std::getline(is, line);
                {
                    std::istringstream lis(line);
                    lis >> word;
                    solid->setVolume0(std::stod(word));
                    lis >> word;
                    solid->setVolume(std::stod(word));
                    lis >> word;
                    P_interface0[nsolid] = std::stod(word);
                    lis >> word;
                    P_interface[nsolid] = std::stod(word);
                }
                nsolid++;
            }
        }
    }

    //! Set vol for advecting interfaces on other levels
    for (int lev = 1; lev <= finest_level; ++lev)
    {
        int nsolid = 0;
        for (auto &&solid : interfaces[lev])
        {
            if (solid->isAdvectLS())
            {
                std::getline(is, line);
                {
                    solid->setVolume0(interfaces[0][nsolid]->Volume_0());
                    solid->setVolume(interfaces[0][nsolid]->Volume());
                }
                nsolid++;
            }
        }
    }

    //! Read cycle avg related qty
    // if (do_cycle_avg)
    // {
    //     //! Time
    //     std::getline(is, line);
    //     {
    //         std::istringstream lis(line);
    //         lis >> word;
    //         Time_period = std::stod(word);
    //         lis >> word;
    //         Time_init = std::stod(word);
    //         lis >> word;
    //         Time_final = std::stod(word);
    //         lis >> word;
    //         dt_curr = std::stod(word);
    //         lis >> word;
    //         dt_next = std::stod(word);
    //     }
    //     //! avg qty
    //     std::getline(is, line);
    //     {
    //         std::istringstream lis(line);
    //         lis >> word;
    //         Av_dxdt = std::stod(word);
    //         lis >> word;
    //         Av_dydt = std::stod(word);
    //         lis >> word;
    //         Av_FPx = std::stod(word);
    //         lis >> word;
    //         Av_FPy = std::stod(word);
    //         lis >> word;
    //         Av_FVx = std::stod(word);
    //         lis >> word;
    //         Av_FVy = std::stod(word);
    //         lis >> word;
    //         Av_MomPz = std::stod(word);
    //         lis >> word;
    //         Av_MomVz = std::stod(word);
    //         lis >> word;
    //         Av_Power_FxP = std::stod(word);
    //         lis >> word;
    //         Av_Power_FyP = std::stod(word);
    //         lis >> word;
    //         Av_Power_FxV = std::stod(word);
    //         lis >> word;
    //         Av_Power_FyV = std::stod(word);
    //         lis >> word;
    //         Av_Power_MzP = std::stod(word);
    //         lis >> word;
    //         Av_Power_MzV = std::stod(word);
    //         lis >> word;
    //         Av_Dissipation = std::stod(word);
    //     }
    // }

    //! allocate memory
    for (int lev = 0; lev <= finest_level; ++lev)
        AllocateMemory(lev, grids[lev], dmap[lev]);

    //! read u, v, and Pressure
    for (int lev = 0; lev <= finest_level; ++lev)
    {
        amrex::VisMF::Read(u[lev], amrex::MultiFabFileFullPrefix(lev, chk_file, "Level_", "u"));
        amrex::VisMF::Read(v[lev], amrex::MultiFabFileFullPrefix(lev, chk_file, "Level_", "v"));
        amrex::VisMF::Read(w[lev], amrex::MultiFabFileFullPrefix(lev, chk_file, "Level_", "w"));
        amrex::VisMF::Read(Pressure[lev], amrex::MultiFabFileFullPrefix(lev, chk_file, "Level_", "P"));
    }

    for (int lev = 0; lev <= finest_level; ++lev)
    {
        //! read Psi
        for (auto &&solid : interfaces[lev])
        {
            if (solid->isAdvectLS())
            {
                std::string var_name = solid->name() + "_Psi";
                amrex::VisMF::Read(solid->Psi(), amrex::MultiFabFileFullPrefix(lev, chk_file, "Level_", var_name));
            }
        }
    }

    if (do_reinit)
    {
        for (auto &&solid : interfaces[finest_level])
        {
            if (solid->isAdvectLS())
            {
                solid->Reinit();
            }
        }
    }
    
    //! if fixed interface then in scheme these are not called so needs to be called here
    //if (!movingInterface)
    {
        for (int lev = 0; lev <= finest_level; ++lev)
        {
            for (auto &&solid : interfaces[lev])
            {
                if(!solid->isAdvectLS())
                    solid->ComputeLevelSetMotion(Time + dt, dt, 1);

                // //! 16/06/2022
                // //! this is required if regrid is immediately after restart
                // else if (tag_tube && (lev == finest_level - 1))
                // {
                //     solid->TubeIdentification();
                // }
            }
            if (lev == finest_level)
                GhostCellIdentification(lev);
            else
                ComputeMasks(lev);
        }
        
        //! as the interface is moved compute P and vel in newly formed cut cells and faces
        ComputeCutFaceVel(finest_level);
        SetInterfacePressureVel(finest_level);
        FillInGhost(finest_level);
        // ComputeCutFaceVel(finest_level);
    }
}

void incFSI::ChkFile(const std::string& dir)
{
    BL_PROFILE("incFSI::ChkFile()");
    std::string status_file = dir + "/status.dat";

    //! status of chk file before writing is 0
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        //! write out the status of chk file
        std::ofstream ofs(status_file, std::ofstream::out);
        ofs << Time << "\t0\n";
        ofs.close();
    }

    WriteCheckpointFile(dir);
    //! old chk files will be renamed to new directories named like chk00350.old.46576787980.
    //! need to remove these old files
    amrex::ParallelDescriptor::Barrier();
    if (amrex::ParallelDescriptor::IOProcessor())
    {
        //! now remove directory named chk (if exist) and rename chk_tmp to chk
        std::string checkpointname = dir + "/chk";
        if (amrex::FileSystem::Exists(checkpointname))
        {
            amrex::FileSystem::RemoveAll(checkpointname);
        }

        std::string checkpointname_tmp = dir + "/chk_tmp";
        std::rename(checkpointname_tmp.c_str(), checkpointname.c_str());

        //! status of chk file after writing is 1
        std::ofstream ofs(status_file, std::ofstream::out);
        ofs << Time << "\t1\n";
        ofs.close();
    }
}

void incFSI::setInterfaceZero(int lev, amrex::MultiFab &mf)
{
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (amrex::MFIter mfi(mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.tilebox();
        amrex::Array4<amrex::Real> const &f = mf.array(mfi);
        amrex::Array4<int const> const &mask = PMask[lev].const_array(mfi);

        amrex::ParallelFor(bx, mf.nComp(),
        [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept
        {
            if (mask(i,j,k) != 1)
            {
                f(i, j, k, n) = 0.0;
            }            
        });
    }
}

/// only for debugging purpose
// void incFSI::writeMultiFab(const std::string &filename, const amrex::MultiFab &mf, const amrex::Vector<std::string>& var)
// {
//     assert(mf.nComp() == var.size());

//     amrex::MultiFab mask = amrex::ToMultiFab(PMask);

//     int ncomp = mf.nComp() + 1;

//     amrex::MultiFab plotmf;
//     plotmf.define(grid_, dmap_, ncomp, 0);

//     for (int i = 0; i < mf.nComp(); i++)
//     {
//         amrex::MultiFab::Copy(plotmf, mf, i, i, 1, 0);
//     }
//     amrex::MultiFab::Copy(plotmf, mask, 0, mf.nComp(), 1, 0);

//     amrex::Vector<std::string> varname = var;
//     varname.push_back("mask");

//     amrex::WriteSingleLevelPlotfile(filename, plotmf, varname, geom_, Time, Iter);
// }

} // namespace mycode
