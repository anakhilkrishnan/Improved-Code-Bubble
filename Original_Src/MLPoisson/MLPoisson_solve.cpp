#include <MLPoisson.H>
#include <HypreIJ.H>
//#include <PetscIJ.H>

#include <AMReX_IArrayBox.H>

#include <GlobalVariables.H>

namespace mycode
{

void MLPoisson::addGhostContro
(
    const amrex::IntVect &gcell,            /// the cut cell
    Stencil &st,                            /// st to which wts need to be added
    amrex::Array4<int const> const &cellid, /// the traverse index data
    const amrex::Real &fact,                /// scale factor
    const InterceptData &icpt,              /// intercept data @ cut cell (to get computed wts)
    amrex::Array4<int const> const &mask,   /// PMask
    const amrex::BoxArray& ba
)
{
    amrex::Box bx(gcell, gcell);
    bx.grow(stencil_);
    //! set the rhs contro from interpolation wts corresponding to cut pts
    for (int i = 0; i < icpt.n_intercepts; i++)
    {
        st.addToSource(-icpt.Interpolation_weights[i] * icpt.P[i] * fact);
    }

    int i = icpt.n_intercepts;
    for (amrex::BoxIterator bit(bx); bit.ok(); ++bit)
    {
        const amrex::IntVect &iv = bit();
        if (mask(iv) == 1 && ba.contains(iv))
        {
            st.addToColEntry(cellid(iv), icpt.Interpolation_weights[i] * fact);
            i++;
        }
    }
}

void MLPoisson::solve(amrex::Real Time)
{
    BL_PROFILE("MLPoisson::solve()");

    amrex::Real start_time = amrex::second();

    // check if singular
    // search if any dirichlet bcs present
    auto itplo = std::find(lobc.begin(), lobc.end(), amrex::LinOpBCType::Dirichlet);
    auto itphi = std::find(hibc.begin(), hibc.end(), amrex::LinOpBCType::Dirichlet);
    auto itp_Int = std::find(intbc.begin(), intbc.end(), amrex::LinOpBCType::Dirichlet);

    if (itplo == lobc.end() && itphi == hibc.end() && itp_Int == intbc.end())
        singular_ = true;

    MLTraverseIndex tridx(*geom_, *grid_, *dmap_, mask_, soln_[0]->nGrow()+1);
    global_sys_size = tridx.getWorldSize();

    int nlevels = geom_->size();
    amrex::Vector<CFMask> cfmask_(nlevels);
    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        cfmask_[ilev].define(ilev, *geom_, *grid_, *dmap_);
        sys_size_lev[ilev] = tridx.getLevSize(ilev);
    }

    if (solver_lib == LinearSolver::linear_solver_lib::HYPRE)
    {
        solver = std::make_unique<HypreIJ>(comm_, geom_, grid_, dmap_, &cfmask_, mask_, &tridx);
    }
    else
    {
        //solver = std::make_unique<PetscIJ>(comm_, geom_, grid_, dmap_, &cfmask_, mask_, &tridx);
        //if (singular_)
        //{
        //    solver->singularSystem(true);
        //}
    }

    for (int ilev = 0; ilev < nlevels; ilev++)
    {
        /// setup system and solve
        const amrex::Real *dx      = (*geom_)[ilev].CellSize();
        const amrex::Real *dxinv   = (*geom_)[ilev].InvCellSize();
        const amrex::Box &domain   = (*geom_)[ilev].Domain();
        const amrex::Real *prob_lo = (*geom_)[ilev].ProbLo();
        const amrex::Real *prob_hi = (*geom_)[ilev].ProbHi();

        amrex::Real scale_fact = dx[0] * dx[0];

        //! set values of A, x, b
        {
            amrex::Real E_coeff = dxinv[0] * dxinv[0];
            amrex::Real W_coeff = dxinv[0] * dxinv[0];
            amrex::Real N_coeff = dxinv[1] * dxinv[1];
            amrex::Real S_coeff = dxinv[1] * dxinv[1];
            amrex::Real F_coeff = dxinv[2] * dxinv[2];
            amrex::Real B_coeff = dxinv[2] * dxinv[2];

            // scale both sides of equation by h^2
            E_coeff = 1.0;
            W_coeff = 1.0;
            N_coeff *= scale_fact;
            S_coeff *= scale_fact;
            F_coeff *= scale_fact;
            B_coeff *= scale_fact;
            amrex::Real P_coeff = -(E_coeff + W_coeff + N_coeff + S_coeff + F_coeff + B_coeff);

            amrex::Array4<int const> mask;
            amrex::IArrayBox mask_fab;

            //! get the index of unknowns on curr, crse and fine level
            std::unique_ptr<amrex::iMultiFab> tridx_crse;
            std::unique_ptr<amrex::iMultiFab> tridx_fine;
            const amrex::iMultiFab &tridx_curr = tridx.getTrIndex(ilev);

            if (ilev > 0)
            {
                tridx_crse = tridx.getTrIndex(ilev, ilev - 1);
            }
            if (ilev < nlevels-1)
            {
                tridx_fine = tridx.getTrIndex(ilev, ilev + 1);
            }

            amrex::Array4<int const> cell_id_crse;
            amrex::Array4<int const> cell_id_fine;

            for (amrex::MFIter mfi(*soln_[ilev]); mfi.isValid(); ++mfi)
            {
                const amrex::Box &bx = mfi.validbox();

                amrex::Array4<amrex::Real> const &phi = soln_[ilev]->array(mfi);
                amrex::Array4<amrex::Real const> const &rhs = rhs_[ilev]->const_array(mfi);
                amrex::Array4<int const> const &cellid = tridx_curr.const_array(mfi);
                amrex::Array4<int const> const &cfmask = cfmask_[ilev].Mask().const_array(mfi);

                if (tridx_crse)
                {
                    cell_id_crse = tridx_crse->const_array(mfi);
                }
                if (tridx_fine)
                {
                    cell_id_fine = tridx_fine->const_array(mfi);
                }

                if (mask_[ilev])
                {
                    mask = mask_[ilev]->const_array(mfi);
                }
                else
                {
                    mask_fab.resize(bx);
                    mask_fab.setVal(1);
                    mask = mask_fab.const_array();
                }

                amrex::ParallelFor(bx,
                [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                {
                    if (mask(i, j, k) == 1 && cfmask(i,j,k) != CFMask::covered)
                    {
                        amrex::IntVect diag_iv(AMREX_D_DECL(i, j, k));
                        amrex::IntVect bottom_iv(AMREX_D_DECL(i, j - 1, k));
                        amrex::IntVect left_iv(AMREX_D_DECL(i - 1, j, k));
                        amrex::IntVect right_iv(AMREX_D_DECL(i + 1, j, k));
                        amrex::IntVect top_iv(AMREX_D_DECL(i, j + 1, k));
                        amrex::IntVect front_iv(AMREX_D_DECL(i, j, k - 1));
                        amrex::IntVect back_iv(AMREX_D_DECL(i, j, k + 1));
                        
                        int P = cellid(i, j, k);
                        int W = cellid(i - 1, j, k);
                        int S = cellid(i, j - 1, k);
                        int F = cellid(i, j, k - 1);
                        int E = cellid(i + 1, j, k);
                        int N = cellid(i, j + 1, k);
                        int B = cellid(i, j, k + 1);

                        /// create Stencil object
                        /// this is done to simplify setup Matrix row entries when we have cut cell with too many wts
                        Stencil st;

                        /// P_coeff
                        st.push_back_colEntry(P, P_coeff);

                        /// scale rhs by h^2
                        st.setSource(rhs(i, j, k) * scale_fact);
                        st.setRowId(P);

                        //! W_coeff
                        {
                            /// W outside domain
                            if (i - 1 < domain.smallEnd(0))
                            {
                                amrex::Real x = prob_lo[0];
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[0](x, y, z, Time);
                                if (lobc[0] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_w = P_p - dx * P_b
                                    st.addToColEntry(P, W_coeff);
                                    st.addToSource(P_b * dx[0] * W_coeff);
                                }
                                else if (lobc[0] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_w = 2*P_b - P_p
                                    st.addToColEntry(P, -W_coeff);
                                    st.addToSource(-2.0 * P_b * W_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc left");
                                }
                            }

                            //! W is out of this level grid
                            //! as i-1 is not out of domain but left cell is outside grid
                            //! => coarse mesh @ left ... lev/lev-1 bndry
                            else if (!(*grid_)[ilev].contains(left_iv))
                            {
                                int dir = 0, side = 0;
                                mycode::Stencil gst = getGhostStencil(ilev, ilev-1, dir, side, left_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                //! flux on west face = phi_p - phi_g
                                //! => 1/dx^2 * (phi_g)
                                st += gst * W_coeff;
                            }

                            //! W is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(left_iv) == CFMask::covered )
                            {
                                int dir = 0, side = 1;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                hi.shift(dir, -1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face

                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell
                                    phi_g[n] = getGhostStencil(ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    gcell.shift(dir, -1);                                   
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[0]);

                                //! as coeff corresponding to col P contains -2*W_coeff
                                //! remove W_coeff as W cell is not present
                                st.addToColEntry(P, W_coeff);

                                //! add flux contro of W
                                st += Flux * (-scale_fact / dx[0]);
                            }

                            //! W is cutcell
                            else if (mask(i - 1, j, k) == 2)
                            {
                                //! the intercept data is specific to each interface
                                //! iterate over interfaces and find the intercept data for corresponding cell
                                //! need a better way, but for now working

                                for (auto &&solid : (*interfaces)[ilev])
                                {
                                    const auto &icpt_data = solid->getInterceptData()[mfi];
                                    if (!icpt_data.empty())
                                    {
                                        auto itr = std::find_if(icpt_data.begin(), icpt_data.end(),
                                                                [&](const InterceptData &idt) {
                                                                    return idt.cellid_ == left_iv;
                                                                });

                                        if (itr != icpt_data.end())
                                        {
                                            addGhostContro(left_iv, st, cellid, W_coeff, *itr, mask, (*grid_)[ilev]);
                                        }                                
                                    }
                                }
                            }

                            /// W is regular cell
                            else
                            {
                                st.addToColEntry(W, W_coeff);
                            }
                        }

                        //! S coeff
                        {
                            /// S out
                            if (j - 1 < domain.smallEnd(1))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_lo[1];
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[1](x, y, z, Time);
                                if (lobc[1] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_s = P_p - P_b * dy
                                    st.addToColEntry(P, S_coeff);
                                    st.addToSource(P_b * dx[1] * S_coeff);
                                }
                                else if (lobc[1] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_s = 2.0*P_b - P_p
                                    st.addToColEntry(P, -S_coeff);
                                    st.addToSource(-2.0 * P_b * S_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc bottom");
                                }
                            }

                            //! S is out of this level grid
                            //! as j-1 is not out of domain but bottom cell is outside grid
                            //! => coarse mesh @ bottom ... lev/lev-1 bndry
                            else if (!(*grid_)[ilev].contains(bottom_iv))
                            {
                                int dir = 1, side = 0;
                                mycode::Stencil gst = getGhostStencil(ilev, ilev-1, dir, side, bottom_iv,
                                                                  (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * S_coeff;
                            }

                            //! S is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(bottom_iv) == CFMask::covered)
                            {
                                int dir = 1, side = 1;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                hi.shift(dir, -1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face

                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell
                                    phi_g[n] = getGhostStencil(ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    //! flux = phi_g - phi_p
                                    //! so subtract controution correspondng to nbr fine cell
                                    gcell.shift(dir, -1);                                   
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[1]);

                                //! as coeff corresponding to col P contains -2*S_coeff
                                //! remove S_coeff as S cell is not present
                                st.addToColEntry(P, S_coeff);

                                //! add flux contro of S
                                st += Flux * (-scale_fact / dx[1]);
                            }

                            //! S is cut cell
                            else if (mask(i, j - 1, k) == 2)
                            {
                                /// find the interceptData corresponding to S
                                for (auto &&solid : (*interfaces)[ilev])
                                {
                                    const auto &icpt_data = solid->getInterceptData()[mfi];

                                    if (!icpt_data.empty())
                                    {
                                        auto itr = std::find_if(icpt_data.begin(), icpt_data.end(),
                                                                [&](const InterceptData &idt) {
                                                                    return idt.cellid_ == bottom_iv;
                                                                });
                                        
                                        if (itr != icpt_data.end())
                                        {
                                            addGhostContro(bottom_iv, st, cellid, S_coeff, *itr, mask, (*grid_)[ilev]);
                                        }
                                    }
                                }
                            }

                            //! S is regular cell
                            else
                            {
                                st.addToColEntry(S, S_coeff);
                            }
                        }

                        //! F coeff
                        {
                            /// F out
                            if (k - 1 < domain.smallEnd(2))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_lo[2];
                                amrex::Real P_b = boundary_funcs[2](x, y, z, Time);
                                if (lobc[2] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_s = P_p - P_b * dy
                                    st.addToColEntry(P, F_coeff);
                                    st.addToSource(P_b * dx[2] * F_coeff);
                                }
                                else if (lobc[2] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_s = 2.0*P_b - P_p
                                    st.addToColEntry(P, -F_coeff);
                                    st.addToSource(-2.0 * P_b * F_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG Poisson : invalid bc front");
                                }
                            }

                            //! F is out of this level grid
                            //! as k-1 is not out of domain but front cell is outside grid
                            //! => coarse mesh @ front ... lev/lev-1 bndry
                            else if (!(*grid_)[ilev].contains(front_iv))
                            {
                                int dir = 2, side = 0;
                                mycode::Stencil gst = getGhostStencil(ilev, ilev-1, dir, side, front_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * F_coeff;
                            }
                        
                            //! F is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(front_iv) == CFMask::covered)
                            {
                                int dir = 2, side = 1;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                hi.shift(dir, -1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face

                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell
                                    phi_g[n] = getGhostStencil(ilev + 1, ilev, dir, side, gcell,
                                                            (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                            cell_id_fine, cellid);

                                    //! flux = phi_g - phi_p
                                    //! so subtract controution correspondng to nbr fine cell
                                    gcell.shift(dir, -1);                                   
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[2]);

                                //! as coeff corresponding to col P contains -2*F_coeff
                                //! remove F_coeff as F cell is not present
                                st.addToColEntry(P, F_coeff);

                                //! add flux contro of S
                                st += Flux * (-scale_fact / dx[2]);
                            }

                            //! F is cutcell
                            else if (mask(i, j, k - 1) == 2)
                            {
                                for (auto &&solid : (*interfaces)[ilev])
                                {
                                    const auto &icpt_data = solid->getInterceptData()[mfi];
                                    if (!icpt_data.empty())
                                    {
                                        auto itr = std::find_if(icpt_data.begin(), icpt_data.end(),
                                                                [&](const InterceptData &idt) {
                                                                    return idt.cellid_ == front_iv;
                                                                });

                                        if (itr != icpt_data.end())
                                        {
                                            addGhostContro(front_iv, st, cellid, F_coeff, *itr, mask, (*grid_)[ilev]);
                                        }                                
                                    }
                                }
                            }

                            //! F is regular cell
                            else
                            {
                                st.addToColEntry(F, F_coeff);
                            }
                        }

                        //! E coeff
                        {
                            // E outside domain
                            if (i + 1 > domain.bigEnd(0))
                            {
                                amrex::Real x = prob_hi[0];
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[3](x, y, z, Time);
                                if (hibc[0] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_E = P_b * dx + P_p
                                    st.addToColEntry(P, E_coeff);
                                    st.addToSource(-P_b * dx[0] * E_coeff);
                                }
                                else if (hibc[0] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_E = 2.0*P_b - P_p
                                    st.addToColEntry(P, -E_coeff);
                                    st.addToSource(-2.0 * P_b * E_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc right");
                                }
                            }
                            
                            //! E is out of this level grid
                            //! as i+1 is not out of domain but right cell is outside grid
                            //! => coarse mesh @ right ... lev/lev-1 bndry
                            else if (!(*grid_)[ilev].contains(right_iv))
                            {
                                int dir = 0, side = 1;
                                mycode::Stencil gst = getGhostStencil(ilev, ilev - 1, dir, side, right_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * E_coeff;
                            }

                            //! E is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(right_iv) == CFMask::covered)
                            {
                                int dir = 0, side = 0;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                lo.shift(dir, 1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face
                            
                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell

                                    phi_g[n] = getGhostStencil(ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    gcell.shift(dir, 1);
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[0]);
                                
                                //! as coeff corresponding to col P contains -2*E_coeff
                                //! remove E_coeff as E cell is not present
                                st.addToColEntry(P, E_coeff);

                                //! add flux contro of E
                                //! here -ve sign is due to fine face flux 
                                st += Flux * (-scale_fact / dx[0]);
                            }

                            //! E is cut cell
                            else if (mask(i + 1, j, k) == 2)
                            {
                                /// find the interceptData corresponding to E
                                for (auto &&solid : (*interfaces)[ilev])
                                {
                                    const auto &icpt_data = solid->getInterceptData()[mfi];

                                    if (!icpt_data.empty())
                                    {
                                        auto itr = std::find_if(icpt_data.begin(), icpt_data.end(),
                                                                [&](const InterceptData &idt) {
                                                                    return idt.cellid_ == right_iv;
                                                                });

                                        if (itr != icpt_data.end())
                                        {
                                            addGhostContro(right_iv, st, cellid, E_coeff, *itr, mask, (*grid_)[ilev]);
                                        }
                                    }
                                }
                            }

                            /// E is regular cell
                            else
                            {
                                st.addToColEntry(E, E_coeff);
                            }
                        }

                        /// N coeff
                        {
                            // N out
                            if (j + 1 > domain.bigEnd(1))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_hi[1];
                                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);
                                amrex::Real P_b = boundary_funcs[4](x, y, z, Time);
                                if (hibc[1] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_n = P_b * dy + P_p
                                    st.addToColEntry(P, N_coeff);
                                    st.addToSource(-P_b * dx[1] * N_coeff);
                                }
                                else if (hibc[1] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_n = 2.0 * P_b - P_p
                                    st.addToColEntry(P, -N_coeff);
                                    st.addToSource(-2.0 * P_b * N_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG MLPoisson : invalid bc top");
                                }
                            }

                            //! N is out of this level grid
                            //! as j+1 is not out of domain but top cell is outside grid
                            //! => coarse mesh @ top ... lev/lev-1 bndry
                            else if (!(*grid_)[ilev].contains(top_iv))
                            {
                                int dir = 1, side = 1;
                                mycode::Stencil gst = getGhostStencil(ilev, ilev-1, dir, side, top_iv,
                                                                  (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * N_coeff;  
                            }

                            //! N is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(top_iv) == CFMask::covered)
                            {
                                int dir = 1, side = 0;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                lo.shift(dir, 1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face
                            
                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell

                                    phi_g[n] = getGhostStencil(ilev + 1, ilev, dir, side, gcell,
                                                               (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                               cell_id_fine, cellid);

                                    gcell.shift(dir, 1);
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[1]);
                                
                                //! as coeff corresponding to col P contains -2*N_coeff
                                //! remove N_coeff as N cell is not present
                                st.addToColEntry(P, N_coeff);

                                //! add flux contro of N
                                st += Flux * (-scale_fact / dx[1]);
                            }

                            //! N is cut cell
                            else if (mask(i, j + 1, k) == 2)
                            {
                                /// find the interceptData corresponding to N
                                for (auto &&solid : (*interfaces)[ilev])
                                {
                                    const auto &icpt_data = solid->getInterceptData()[mfi];

                                    if (!icpt_data.empty())
                                    {
                                        auto itr = std::find_if(icpt_data.begin(), icpt_data.end(),
                                                                [&](const InterceptData &idt) noexcept {
                                                                    return idt.cellid_ == top_iv;
                                                                });

                                        if (itr != icpt_data.end())
                                        {
                                            addGhostContro(top_iv, st, cellid, N_coeff, *itr, mask, (*grid_)[ilev]);
                                        }
                                    }
                                }
                            }

                            /// N is regular cell
                            else
                            {
                                st.addToColEntry(N, N_coeff);
                            }
                        }

                        /// B_coeff
                        {
                            // B out
                            if (k + 1 > domain.bigEnd(2))
                            {
                                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                                amrex::Real z = prob_hi[2];
                                amrex::Real P_b = boundary_funcs[5](x, y, z, Time);
                                if (hibc[2] == amrex::LinOpBCType::Neumann)
                                {
                                    /// P_B = P_b * dz + P_p
                                    st.addToColEntry(P, B_coeff);
                                    st.addToSource(-P_b * dx[2] * B_coeff);
                                }
                                else if (hibc[2] == amrex::LinOpBCType::Dirichlet)
                                {
                                    /// P_B = 2.0 * P_b - P_p
                                    st.addToColEntry(P, -B_coeff);
                                    st.addToSource(-2.0 * P_b * B_coeff);
                                }
                                else
                                {
                                    amrex::Abort("AMG Poisson : invalid bc back");
                                }
                            }

                            //! B is out of this level grid
                            //! as k+1 is not out of domain but back cell is outside grid
                            //! => coarse mesh @ back ... lev/lev-1 bndry
                            else if (!(*grid_)[ilev].contains(back_iv))
                            {
                                int dir = 2, side = 1;
                                mycode::Stencil gst = getGhostStencil(ilev, ilev-1, dir, side, back_iv,
                                                                      (*grid_)[ilev], domain, cellid, cell_id_crse);

                                st += gst * B_coeff;
                            }

                            //! B is covered by fine mesh
                            //! lev/lev+1 bndry
                            else if (cfmask(back_iv) == CFMask::covered)
                            {
                                int dir = 2, side = 0;
                                const amrex::Real *dxf = (*geom_)[ilev + 1].CellSize();
                                //! get 4 ghost fine cells at coarse cell W face
                                amrex::Box fbox(diag_iv, diag_iv);
                                fbox.refine(2);

                                amrex::IntVect lo(fbox.smallEnd()), hi(fbox.bigEnd());
                                lo.shift(dir, 1);
                                amrex::Box ffbox(lo, hi); // box with 4 cells at coarse cell face
                                
                                //! iterate over these 4 cells to get fluxes
                                amrex::Vector<mycode::Stencil> phi_g(4);
                                int n = 0;
                                for (amrex::BoxIterator bit(ffbox); bit.ok(); ++bit)
                                {
                                    amrex::IntVect gcell = bit(); // fine ghost cell

                                    phi_g[n] = getGhostStencil(ilev + 1, ilev, dir, side, gcell,
                                                            (*grid_)[ilev+1], (*geom_)[ilev + 1].Domain(), 
                                                            cell_id_fine, cellid);

                                    gcell.shift(dir, 1);
                                    phi_g[n].addToColEntry(cell_id_fine(gcell), -1.0);
                                    n++;
                                }

                                //! get avg flux at west face
                                mycode::Stencil Flux = (phi_g[0] + phi_g[1] + phi_g[2] + phi_g[3]) / (4.0 * dxf[2]);

                                //! as coeff corresponding to col P contains -2*B_coeff
                                //! remove B_coeff as B cell is not present
                                st.addToColEntry(P, B_coeff);

                                //! add flux contro of N
                                st += Flux * (-scale_fact / dx[2]);
                            }

                            //! B is cutcell
                            else if (mask(i, j, k + 1) == 2)
                            {
                                for (auto &&solid : (*interfaces)[ilev])
                                {
                                    const auto &icpt_data = solid->getInterceptData()[mfi];
                                    if (!icpt_data.empty())
                                    {
                                        auto itr = std::find_if(icpt_data.begin(), icpt_data.end(),
                                                                [&](const InterceptData &idt) {
                                                                    return idt.cellid_ == back_iv;
                                                                });

                                        if (itr != icpt_data.end())
                                        {
                                            addGhostContro(back_iv, st, cellid, B_coeff, *itr, mask, (*grid_)[ilev]);
                                        }                                
                                    }
                                }
                            }
                            
                            /// N is regular cell
                            else
                            {
                                st.addToColEntry(B, B_coeff);
                            }
                        }

                        if (singular_ && P == 0)
                        {
                            int row = cellid(i, j, k);
                            amrex::Real b_val = 0.0;
                            amrex::Real x_val = phi(i, j, k);

                            int cols[] = {P};
                            double values[] = {1.0};
                            int nnz = 1;

                            solver->set_A_Val(&nnz, &row, cols, values);
                            solver->set_x_Val(&row, &x_val);
                            solver->set_b_Val(&row, &b_val);
                        }
                        else
                        {
                            int row = cellid(i, j, k);
                            amrex::Real b_val = st.getSource();
                            amrex::Real x_val = phi(i, j, k);

                            std::vector<int> cols = st.getColIdVec();
                            std::vector<amrex::Real> values = st.getCoeffVec();
                            int nnz = st.size();

                            //! check inputs for valid values
                            if (hypre_inputs_check)
                            {
                                for (auto &&v : values)
                                {
                                    if (std::isnan(v) || std::isinf(v))
                                    {
                                        ERROR_LOG << "MLPoisson::solve:\ninf/nan in A"
                                                  << "\tlev:" << ilev << "\t"
                                                  << "\tcell:" << diag_iv << "\n";
                                        exit(1);
                                    }
                                }

                                for (auto &&c : cols)
                                {
                                    if (std::isnan(c) || std::isinf(c))
                                    {
                                        ERROR_LOG << "MLPoisson::solve:\ninf/nan in col index"
                                                  << "\tlev:" << ilev << "\t"
                                                  << "\tcell:" << diag_iv << "\n";
                                        exit(1);
                                    }
                                    else if (c < 0)
                                    {
                                        ERROR_LOG << "MLPoisson::solve:\n-ve col index"
                                                  << "\tlev:" << ilev << "\t"
                                                  << "\tcell:" << diag_iv << "\n";
                                        exit(1);
                                    }
                                }

                                if (std::isnan(b_val) || std::isinf(b_val))
                                {
                                    ERROR_LOG << "MLPoisson::solve:\ninf/nan in b"
                                              << "\tlev:" << ilev << "\t"
                                              << "\tcell:" << diag_iv << "\n";
                                    exit(1);
                                }

                                if (std::isnan(x_val) || std::isinf(x_val))
                                {
                                    ERROR_LOG << "MLPoisson::solve:\ninf/nan in x"
                                              << "\tlev:" << ilev << "\t"
                                              << "\tcell:" << diag_iv << "\n";
                                    exit(1);
                                }
                            }

                            solver->set_A_Val(&nnz, &row, cols.data(), values.data());
                            solver->set_x_Val(&row, &x_val);
                            solver->set_b_Val(&row, &b_val);
                        }
                    }
                });
            }
        }
    }

    solver->solve(soln_);
    residue_ = solver->getResidue();
    num_iterations = solver->getNIterations();
    

    amrex::Real stop_time = amrex::second() - start_time;
    const int IOProc = amrex::ParallelDescriptor::IOProcessorNumber();
    amrex::ParallelDescriptor::ReduceRealMax(stop_time,IOProc);

    if (WriteLogNow)
        amrex::PrintToFile("log") << "MLPoisson solve Time : " << stop_time << std::endl;
}

} // namespace mycode
