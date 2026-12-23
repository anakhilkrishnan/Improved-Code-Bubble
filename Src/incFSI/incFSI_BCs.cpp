#include <incFSI.H>
#include <AMReX_ParmParse.H>

namespace mycode
{

namespace
{
//! ghost.bc_fill_beside_box (default 0): 1 lets PMaskBC and CollocatedVelBoundaryConditions also fill the ghost cells
//! outside a domain face that lie beside the box (in the neighbouring boxes' span, inside the domain sideways). With 0
//! those cells are left as they were, so a fit that reaches them (the outer-layer ghost-fluid fits near a wall) sees
//! values that depend on how the level is cut into boxes. With 1 every box layout fills exactly the cells, with exactly
//! the values, that a single box covering the domain fills today: results no longer depend on the boxes, and runs whose
//! levels are one box each are unchanged bit for bit (docs/r3-max-grid-size.md, section 11).
int bcFillBesideBox()
{
    static int v = -1;
    if (v == -1)
    {
        v = 0;
        amrex::ParmParse ppg("ghost");
        ppg.query("bc_fill_beside_box", v);
    }
    return v;
}
}
    
void incFSI::XVelBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("XVelBoundaryConditions()");

    /// fill internal ghost cells
    mf.FillBoundary();

    const amrex::Box &domain = geom[lev].Domain();
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real* prob_hi = geom[lev].ProbHi();
    const amrex::Real* dx = geom[lev].CellSize();

    amrex::Real x, y, z;

    auto dlo = amrex::lbound(domain);
    auto dhi = amrex::ubound(domain);

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real> const &xvel = mf.array(mfi);

        auto lo = amrex::lbound(bx);
        auto hi = amrex::ubound(bx);

        amrex::Box gbx(bx);
        gbx.grow(1);

        auto glo = amrex::lbound(gbx);
        auto ghi = amrex::ubound(gbx);

        /// xlo
        if (lo.x == dlo.x)
        { 
            x = prob_lo[0];
            int i = lo.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    if (lobc_u[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        xvel(i, j, k) = u_bcf[0](x, y, z, Time);
                    }
                    else if (lobc_u[0] == amrex::LinOpBCType::Neumann)
                    {
                        xvel(i - 1, j, k) = xvel(i + 1, j, k) - 2.0 * dx[0] * u_bcf[0](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for xvel on xlo face");
                    }
                }
            }
        }

        /// ylo
        if (lo.y == dlo.y)
        {
            y = prob_lo[1];
            int j = lo.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * i; //! u is face centered in x
                    if (lobc_u[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        xvel(i, j - 1, k) = 2.0 * u_bcf[1](x, y, z, Time) - xvel(i, j, k);
                    }
                    else if (lobc_u[1] == amrex::LinOpBCType::Neumann)
                    {
                        xvel(i, j - 1, k) = xvel(i, j, k) - dx[1] * u_bcf[1](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for xvel on ylo face");
                    } 
                }
            }
        }

        /// zlo
        if (lo.z == dlo.z)
        {
            z = prob_lo[2];
            int k = lo.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * i;
                    if (lobc_u[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        xvel(i, j, k - 1) = 2.0 * u_bcf[2](x, y, z, Time) - xvel(i, j, k);
                    }
                    else if (lobc_u[2] == amrex::LinOpBCType::Neumann)
                    {
                        xvel(i, j, k - 1) = xvel(i, j, k) - dx[2] * u_bcf[2](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for xvel on zlo face");
                    } 
                }
            }
        }

        /// xhi
        if (hi.x > dhi.x)
        {
            x = prob_hi[0];
            int i = hi.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    if (hibc_u[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        xvel(i, j, k) = u_bcf[3](x, y, z, Time);
                    }
                    else if (hibc_u[0] == amrex::LinOpBCType::Neumann)
                    {
                        xvel(i + 1, j, k) = xvel(i - 1, j, k) + 2.0 * dx[0] * u_bcf[3](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for xvel on xhi face");
                    }
                }
            }
        }
 
        /// yhi
        if (hi.y == dhi.y)
        {
            y = prob_hi[1];
            int j = hi.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * i;
                    if (hibc_u[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        xvel(i, j + 1, k) = 2.0 * u_bcf[4](x, y, z, Time) - xvel(i, j, k);
                    }
                    else if (hibc_u[1] == amrex::LinOpBCType::Neumann)
                    {
                        xvel(i, j + 1, k) = xvel(i, j, k) + dx[1] * u_bcf[4](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for xvel on yhi face");
                    }                
                }
            }            
        }

        /// zhi
        if (hi.z == dhi.z)
        {
            z = prob_hi[2];
            int k = hi.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * i;
                    if (hibc_u[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        xvel(i, j, k + 1) = 2.0 * u_bcf[5](x, y, z, Time) - xvel(i, j, k);
                    }
                    else if (hibc_u[2] == amrex::LinOpBCType::Neumann)
                    {
                        xvel(i, j, k + 1) = xvel(i, j, k) + dx[2] * u_bcf[5](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for xvel on zhi face");
                    }                
                }
            } 
        }
    }
}

void incFSI::YVelBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("YVelBoundaryConditions()");

    mf.FillBoundary();

    const amrex::Box &domain = geom[lev].Domain();
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real* prob_hi = geom[lev].ProbHi();
    const amrex::Real* dx = geom[lev].CellSize();

    amrex::Real x, y, z;

    auto dlo = amrex::lbound(domain);
    auto dhi = amrex::ubound(domain);

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real> const &yvel = mf.array(mfi);

        auto lo = amrex::lbound(bx);
        auto hi = amrex::ubound(bx);

        amrex::Box gbx(bx);
        gbx.grow(1);

        auto glo = amrex::lbound(gbx);
        auto ghi = amrex::ubound(gbx);

        /// xlo
        if (lo.x == dlo.x)
        {
            x = prob_lo[0];
            int i = lo.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * j;
                    if (lobc_v[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        yvel(i - 1, j, k) = 2.0 * v_bcf[0](x, y, z, Time) - yvel(i, j, k);
                    }
                    else if (lobc_v[0] == amrex::LinOpBCType::Neumann)
                    {
                        yvel(i - 1, j, k) = yvel(i, j, k) - dx[0] * v_bcf[0](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for yvel on xlo face");
                    }
                }
            }            
        }

        /// ylo
        if (lo.y == dlo.y)
        {
            y = prob_lo[1];
            int j = lo.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (lobc_v[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        yvel(i, j, k) = v_bcf[1](x, y, z, Time);
                    }
                    else if (lobc_v[1] == amrex::LinOpBCType::Neumann)
                    {
                        yvel(i, j - 1, k) = yvel(i, j + 1, k) - 2.0 * dx[1] * v_bcf[1](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for yvel on ylo face");
                    }
                }
            }
        }

        /// zlo
        if (lo.z == dlo.z)
        {
            z = prob_lo[2];
            int k = lo.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * j;
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (lobc_v[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        yvel(i, j, k - 1) = 2.0 * v_bcf[2](x, y, z, Time) - yvel(i, j, k);
                    }
                    else if (lobc_v[2] == amrex::LinOpBCType::Neumann)
                    {
                        yvel(i, j, k - 1) = yvel(i, j, k) - dx[2] * v_bcf[2](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for yvel on zlo face");
                    }
                }
            } 
        }
        
        /// xhi
        if (hi.x == dhi.x)
        {
            x = prob_hi[0];
            int i = hi.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * j;
                    if (hibc_v[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        yvel(i + 1, j, k) = 2.0 * v_bcf[3](x, y, z, Time) - yvel(i, j, k);
                    }
                    else if (hibc_v[0] == amrex::LinOpBCType::Neumann)
                    {
                        yvel(i + 1, j, k) = yvel(i, j, k) + dx[0] * v_bcf[3](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for yvel on xhi face");
                    }
                }
            }
        }

        /// yhi
        if (hi.y > dhi.y)
        {
            y = prob_hi[1];
            int j = hi.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (hibc_v[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        yvel(i, j, k) = v_bcf[4](x, y, z, Time);
                    }
                    else if (hibc_v[1] == amrex::LinOpBCType::Neumann)
                    {
                        yvel(i, j + 1, k) = yvel(i, j - 1, k) + 2.0 * dx[1] * v_bcf[4](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for yvel on yhi face");
                    }
                }
            }
        }

        /// zhi
        if (hi.z == dhi.z)
        {
            z = prob_hi[2];
            int k = hi.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * j;
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (hibc_v[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        yvel(i, j, k + 1) = 2.0 * v_bcf[5](x, y, z, Time) - yvel(i, j, k);
                    }
                    else if (hibc_v[2] == amrex::LinOpBCType::Neumann)
                    {
                        yvel(i, j, k + 1) = yvel(i, j, k) + dx[2] * v_bcf[5](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for yvel on zhi face");
                    }
                }
            }
        }
    }
}
    
void incFSI::ZVelBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("ZVelBoundaryConditions()");

    /// fill internal ghost cells
    mf.FillBoundary();

    const amrex::Box &domain = geom[lev].Domain();
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real* prob_hi = geom[lev].ProbHi();
    const amrex::Real* dx = geom[lev].CellSize();

    amrex::Real x, y, z;

    auto dlo = amrex::lbound(domain);
    auto dhi = amrex::ubound(domain);

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real> const &zvel = mf.array(mfi);

        auto lo = amrex::lbound(bx);
        auto hi = amrex::ubound(bx);

        amrex::Box gbx(bx);
        gbx.grow(1);

        auto glo = amrex::lbound(gbx);
        auto ghi = amrex::ubound(gbx);

        /// xlo
        if (lo.x == dlo.x)
        {
            x = prob_lo[0];
            int i = lo.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * k;  //! face centered in z
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    if (lobc_w[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        zvel(i - 1, j, k) = 2.0 * w_bcf[0](x, y, z, Time) - zvel(i, j, k);
                    }
                    else if (lobc_w[0] == amrex::LinOpBCType::Neumann)
                    {
                        zvel(i - 1, j, k) = zvel(i, j, k) - dx[0] * w_bcf[0](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for zvel on xlo face");
                    }
                }
            }
        }

        /// ylo
        if (lo.y == dlo.y)
        {
            y = prob_lo[1];
            int j = lo.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * k;
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5); //! u is face centered in x
                    if (lobc_w[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        zvel(i, j - 1, k) = 2.0 * w_bcf[1](x, y, z, Time) - zvel(i, j, k);
                    }
                    else if (lobc_w[1] == amrex::LinOpBCType::Neumann)
                    {
                        zvel(i, j - 1, k) = zvel(i, j, k) - dx[1] * w_bcf[1](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for zvel on ylo face");
                    }
                }
            }
        }

        /// zlo
        if (lo.z == dlo.z)
        {
            z = prob_lo[2];
            int k = lo.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (lobc_w[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        zvel(i, j, k) = w_bcf[2](x, y, z, Time);
                    }
                    else if (lobc_w[2] == amrex::LinOpBCType::Neumann)
                    {
                        zvel(i, j, k - 1) = zvel(i, j, k + 1) - 2.0 * dx[2] * w_bcf[2](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for zvel on zlo face");
                    }
                }
            }
        }

        /// xhi
        if (hi.x == dhi.x)
        {
            x = prob_hi[0];
            int i = hi.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * k;
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    if (hibc_w[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        zvel(i + 1, j, k) = 2.0 * w_bcf[3](x, y, z, Time) - zvel(i, j, k);
                    }
                    else if (hibc_w[0] == amrex::LinOpBCType::Neumann)
                    {
                        zvel(i + 1, j, k) = zvel(i, j, k) + dx[0] * w_bcf[3](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for zvel on xhi face");
                    }
                }
            }
        }
 
        /// yhi
        if (hi.y == dhi.y)
        {
            y = prob_hi[1];
            int j = hi.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * k;
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (hibc_w[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        zvel(i, j + 1, k) = 2.0 * w_bcf[4](x, y, z, Time) - zvel(i, j, k);
                    }
                    else if (hibc_w[1] == amrex::LinOpBCType::Neumann)
                    {
                        zvel(i, j + 1, k) = zvel(i, j, k) + dx[1] * w_bcf[4](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for zvel on yhi face");
                    }                
                }
            }            
        }

        /// zhi
        if (hi.z > dhi.z)
        {
            z = prob_hi[2];
            int k = hi.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (hibc_w[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        zvel(i, j, k) = w_bcf[5](x, y, z, Time);
                    }
                    else if (hibc_w[2] == amrex::LinOpBCType::Neumann)
                    {
                        zvel(i, j, k + 1) = zvel(i, j, k - 1) + 2.0 * dx[2] * w_bcf[5](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for zvel on zhi face");
                    }                
                }
            } 
        }
    }
}

void incFSI::PressureBoundaryConditions(int lev, amrex::Real Time, amrex::MultiFab& mf)
{
    BL_PROFILE("PressureBoundaryConditions()");

    mf.FillBoundary();

    const amrex::Box &domain = geom[lev].Domain();
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real* prob_hi = geom[lev].ProbHi();
    const amrex::Real* dx = geom[lev].CellSize();

    amrex::Real x, y, z;

    auto dlo = amrex::lbound(domain);
    auto dhi = amrex::ubound(domain);

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real> const &P = mf.array(mfi);

        auto lo = amrex::lbound(bx);
        auto hi = amrex::ubound(bx);

        amrex::Box gbx(bx);
        gbx.grow(1);

        auto glo = amrex::lbound(gbx);
        auto ghi = amrex::ubound(gbx);

        /// xlo
        if (lo.x == dlo.x)
        {
            x = prob_lo[0];
            int i = lo.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    if (lobc_p[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        P(i - 1, j, k) = 2.0 * p_bcf[0](x, y, z, Time) - P(i, j, k);
                    }
                    else if (lobc_p[0] == amrex::LinOpBCType::Neumann)
                    {
                        P(i - 1, j, k) = P(i, j, k) - dx[0] * p_bcf[0](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for pressure on xlo face");
                    }
                }
            }
        }

        /// ylo
        if (lo.y == dlo.y)
        {
            y = prob_lo[1];
            int j = lo.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (lobc_p[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        P(i, j - 1, k) = 2.0 * p_bcf[1](x, y, z, Time) - P(i, j, k);
                    }
                    else if (lobc_p[1] == amrex::LinOpBCType::Neumann)
                    {
                        P(i, j - 1, k) = P(i, j, k) - dx[1] * p_bcf[1](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for pressure on ylo face");
                    }
                }
            }
        }

        /// zlo
        if (lo.z == dlo.z)
        {
            z = prob_lo[2];
            int k = lo.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (lobc_p[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        P(i, j, k - 1) = 2.0 * p_bcf[2](x, y, z, Time) - P(i, j, k);
                    }
                    else if (lobc_p[2] == amrex::LinOpBCType::Neumann)
                    {
                        P(i, j, k - 1) = P(i, j, k) - dx[2] * p_bcf[2](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for pressure on zlo face");
                    }
                }
            }
        }

        /// xhi
        if (hi.x == dhi.x)
        {
            x = prob_hi[0];
            int i = hi.x;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    if (hibc_p[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        P(i + 1, j, k) = 2.0 * p_bcf[3](x, y, z, Time) - P(i, j, k);
                    }
                    else if (hibc_p[0] == amrex::LinOpBCType::Neumann)
                    {
                        P(i + 1, j, k) = dx[0] * p_bcf[3](x, y, z, Time) + P(i, j, k);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for pressure on xhi face");
                    }
                }
            }
        }

        /// yhi
        if (hi.y == dhi.y)
        {
            y = prob_hi[1];
            int j = hi.y;
            for (int k = glo.z; k <= ghi.z; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (hibc_p[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        P(i, j + 1, k) = 2.0 * p_bcf[4](x, y, z, Time) - P(i, j, k);
                    }
                    else if (hibc_p[1] == amrex::LinOpBCType::Neumann)
                    {
                        P(i, j + 1, k) = dx[1] * p_bcf[4](x, y, z, Time) + P(i, j, k);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for pressure on yhi face");
                    }
                }
            }    
        }

        /// zhi
        if (hi.z == dhi.z)
        {
            z = prob_hi[2];
            int k = hi.z;
            for (int j = glo.y; j <= ghi.y; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = glo.x; i <= ghi.x; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    if (hibc_p[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        P(i, j, k + 1) = 2.0 * p_bcf[5](x, y, z, Time) - P(i, j, k);
                    }
                    else if (hibc_p[2] == amrex::LinOpBCType::Neumann)
                    {
                        P(i, j, k + 1) = dx[2] * p_bcf[5](x, y, z, Time) + P(i, j, k);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for pressure on zhi face");
                    }
                }
            }    
        }
    }
}

void incFSI::PMaskBC(int lev)
{
    BL_PROFILE("PMaskBC()");

    PMask[lev].FillBoundary();
    PMaskTemp[lev].FillBoundary();

    const amrex::Box &domain = geom[lev].Domain();
    int ngrow = PMask[lev].nGrow();
    auto dlo = amrex::lbound(domain);
    auto dhi = amrex::ubound(domain);

    for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        auto lo = amrex::lbound(bx);
        auto hi = amrex::ubound(bx);

        //! sideways range of the face fills below: the box's own extent, or with ghost.bc_fill_beside_box = 1 also the
        //! ngrow ghost cells beside it that lie inside the domain (filled above by FillBoundary from the neighbours)
        const int tng = bcFillBesideBox() ? ngrow : 0;
        const int tlx = std::max(lo.x - tng, dlo.x), thx = std::min(hi.x + tng, dhi.x);
        const int tly = std::max(lo.y - tng, dlo.y), thy = std::min(hi.y + tng, dhi.y);
        const int tlz = std::max(lo.z - tng, dlo.z), thz = std::min(hi.z + tng, dhi.z);

        amrex::Array4<int> const &pmask = PMask[lev].array(mfi);
        amrex::Array4<int> const &pmask_temp = PMaskTemp[lev].array(mfi);

        /// left
        if (lo.x == dlo.x)
        {
            for (int k = tlz; k <= thz; k++)
            {
                for (int j = tly; j <= thy; j++)
                {
                    int ig = lo.x - 1;
                    for (int i = lo.x; i < lo.x + ngrow; i++)
                    {
                        pmask(ig, j, k) = pmask(i, j, k);
                        pmask_temp(ig, j, k) = pmask_temp(i, j, k);
                        ig--;
                    }
                }
            }
        }

        /// bottom
        if (lo.y == dlo.y)
        {
            for (int k = tlz; k <= thz; k++)
            {
                int jg = lo.y - 1;
                for (int j = lo.y; j < lo.y + ngrow; j++)
                {
                    for (int i = tlx; i <= thx; i++)
                    {
                        pmask(i, jg, k) = pmask(i, j, k);
                        pmask_temp(i, jg, k) = pmask_temp(i, j, k);
                    }
                    jg--;
                }
            }
        }

        /// front
        if (lo.z == dlo.z)
        {
            int kg = lo.z - 1;
            for (int k = lo.z; k < lo.z + ngrow; k++)
            {
                for (int j = tly; j <= thy; j++)
                {
                    for (int i = tlx; i <= thx; i++)
                    {
                        pmask(i, j, kg) = pmask(i, j, k);
                        pmask_temp(i, j, kg) = pmask_temp(i, j, k);
                    }
                }
                kg--;
            }
        }

        /// right
        if (hi.x == dhi.x)
        {
            for (int k = tlz; k <= thz; k++)
            {
                for (int j = tly; j <= thy; j++)
                {
                    int ig = hi.x + 1;
                    for (int i = hi.x; i > hi.x - ngrow; i--)
                    {
                        pmask(ig, j, k) = pmask(i, j, k);
                        pmask_temp(ig, j, k) = pmask_temp(i, j, k);
                        ig++;
                    }
                }
            }
        }

        /// top
        if (hi.y == dhi.y)
        {
            for (int k = tlz; k <= thz; k++)
            {
                int jg = hi.y + 1;
                for (int j = hi.y; j > hi.y - ngrow; j--)
                {
                    for (int i = tlx; i <= thx; i++)
                    {
                        pmask(i, jg, k) = pmask(i, j, k);
                        pmask_temp(i, jg, k) = pmask_temp(i, j, k);
                    }
                    jg++;
                }
            }
        }
        
        /// back
        if (hi.z == dhi.z)
        {
            int kg = hi.z + 1;
            for (int k = hi.z; k > hi.z - ngrow; k--)
            {
                for (int j = tly; j <= thy; j++)
                {
                    for (int i = tlx; i <= thx; i++)
                    {
                        pmask(i, j, kg) = pmask(i, j, k);
                        pmask_temp(i, j, kg) = pmask_temp(i, j, k);
                    }
                }
                kg++;
            }
        } 
    }
}

void incFSI::CollocatedVelBoundaryConditions(int lev, int ngrow)
{
    BL_PROFILE("CollocatedVelBoundaryConditions()");

    if (ngrow < 0 || ngrow >= U[lev].nGrow())
    {
        U[lev].FillBoundary();
    }
    else
    {
        //! partial halo exchange (only the first ngrow ghost cells); the physical-boundary
        //! fill below touches only the first ghost layer at domain faces (and, with
        //! ghost.bc_fill_beside_box = 1, the first ngrow cells beside the box)
        U[lev].FillBoundary(0, U[lev].nComp(), amrex::IntVect(ngrow), amrex::Periodicity::NonPeriodic());
    }

    const amrex::Box   &domain = geom[lev].Domain();
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *prob_hi = geom[lev].ProbHi();
    const amrex::Real      *dx = geom[lev].CellSize();

    amrex::Real x, y, z;

    auto dlo = amrex::lbound(domain);
    auto dhi = amrex::ubound(domain);

    for (amrex::MFIter mfi(U[lev]); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real> const &vel = U[lev].array(mfi);

        auto lo = amrex::lbound(bx);
        auto hi = amrex::ubound(bx);

        //! sideways range of the face fills below: the box's own extent, or with ghost.bc_fill_beside_box = 1 also the
        //! exchanged ghost cells beside it that lie inside the domain (filled above by FillBoundary from the neighbours)
        const int tng = bcFillBesideBox() ? ((ngrow < 0 || ngrow >= U[lev].nGrow()) ? U[lev].nGrow() : ngrow) : 0;
        const int tlx = std::max(lo.x - tng, dlo.x), thx = std::min(hi.x + tng, dhi.x);
        const int tly = std::max(lo.y - tng, dlo.y), thy = std::min(hi.y + tng, dhi.y);
        const int tlz = std::max(lo.z - tng, dlo.z), thz = std::min(hi.z + tng, dhi.z);

        /// xlo
        if (lo.x == dlo.x)
        {
            x = prob_lo[0];
            int i = lo.x;
            for (int k = tlz; k <= thz; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = tly; j <= thy; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    /// x comp
                    if (lobc_u[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i - 1, j, k, 0) = 2.0 * u_bcf[0](x, y, z, Time) - vel(i, j, k, 0);
                    }
                    else if (lobc_u[0] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i - 1, j, k, 0) = vel(i, j, k, 0) - dx[0] * u_bcf[0](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for u on xlo face");
                    }

                    // y comp
                    if (lobc_v[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i - 1, j, k, 1) = 2.0 * v_bcf[0](x, y, z, Time) - vel(i, j, k, 1);
                    }
                    else if (lobc_v[0] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i - 1, j, k, 1) = vel(i, j, k, 1) - dx[0] * v_bcf[0](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for v on xlo face");
                    }

                    // z comp
                    if (lobc_w[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i - 1, j, k, 2) = 2.0 * w_bcf[0](x, y, z, Time) - vel(i, j, k, 2);
                    }
                    else if (lobc_w[0] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i - 1, j, k, 2) = vel(i, j, k, 2) - dx[0] * w_bcf[0](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for w on xlo face");
                    }
                }
            }
        }

        /// ylo
        if (lo.y == dlo.y)
        {
            y = prob_lo[1];
            int j = lo.y;
            for (int k = tlz; k <= thz; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = tlx; i <= thx; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    // x comp
                    if (lobc_u[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j - 1, k, 0) = 2.0 * u_bcf[1](x, y, z, Time) - vel(i, j, k, 0);
                    }
                    else if (lobc_u[1] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j - 1, k, 0) = vel(i, j, k, 0) - dx[1] * u_bcf[1](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for u on ylo face");
                    }

                    // y comp
                    if (lobc_v[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j - 1, k, 1) = 2.0 * v_bcf[1](x, y, z, Time) - vel(i, j, k, 1);
                    }
                    else if (lobc_v[1] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j - 1, k, 1) = vel(i, j, k, 1) - dx[1] * v_bcf[1](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for v on ylo face");
                    }

                    // z comp
                    if (lobc_w[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j - 1, k, 2) = 2.0 * w_bcf[1](x, y, z, Time) - vel(i, j, k, 2);
                    }
                    else if (lobc_w[1] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j - 1, k, 2) = vel(i, j, k, 2) - dx[1] * w_bcf[1](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for v on ylo face");
                    }
                }
            }
        }

        /// zlo
        if (lo.z == dlo.z)
        {
            z = prob_lo[2];
            int k = lo.z;
            for (int j = tly; j <= thy; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = tlx; i <= thx; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);
                    // x comp
                    if (lobc_u[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j, k - 1, 0) = 2.0 * u_bcf[2](x, y, z, Time) - vel(i, j, k, 0);
                    }
                    else if (lobc_u[2] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j, k - 1, 0) = vel(i, j, k, 0) - dx[2] * u_bcf[2](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for u on zlo face");
                    }

                    // y comp
                    if (lobc_v[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j, k - 1, 1) = 2.0 * v_bcf[2](x, y, z, Time) - vel(i, j, k, 1);
                    }
                    else if (lobc_v[2] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j, k - 1, 1) = vel(i, j, k, 1) - dx[2] * v_bcf[2](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for v on zlo face");
                    }

                    // z comp
                    if (lobc_w[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j, k - 1, 2) = 2.0 * w_bcf[2](x, y, z, Time) - vel(i, j, k, 2);
                    }
                    else if (lobc_w[2] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j, k - 1, 2) = vel(i, j, k, 2) - dx[2] * w_bcf[2](x, y, z, Time);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for w on zlo face");
                    }
                }
            }
        }

        /// xhi
        if (hi.x == dhi.x)
        {
            x = prob_hi[0];
            int i = hi.x;
            for (int k = tlz; k <= thz; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int j = tly; j <= thy; j++)
                {
                    y = prob_lo[1] + dx[1] * (j + 0.5);
                    // x comp
                    if (hibc_u[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i + 1, j, k, 0) = 2.0 * u_bcf[3](x, y, z, Time) - vel(i, j, k, 0);
                    }
                    else if (hibc_u[0] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i + 1, j, k, 0) = dx[0] * u_bcf[3](x, y, z, Time) + vel(i, j, k, 0);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for u on xhi face");
                    }

                    // y comp
                    if (hibc_v[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i + 1, j, k, 1) = 2.0 * v_bcf[3](x, y, z, Time) - vel(i, j, k, 1);
                    }
                    else if (hibc_v[0] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i + 1, j, k, 1) = dx[0] * v_bcf[3](x, y, z, Time) + vel(i, j, k, 1);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for v on xhi face");
                    }

                    // z comp
                    if (hibc_w[0] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i + 1, j, k, 2) = 2.0 * w_bcf[3](x, y, z, Time) - vel(i, j, k, 2);
                    }
                    else if (hibc_w[0] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i + 1, j, k, 2) = dx[0] * w_bcf[3](x, y, z, Time) + vel(i, j, k, 2);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for w on xhi face");
                    }
                }
            }
        }

        /// yhi
        if (hi.y == dhi.y)
        {
            y = prob_hi[1];
            int j = hi.y;
            for (int k = tlz; k <= thz; k++)
            {
                z = prob_lo[2] + dx[2] * (k + 0.5);
                for (int i = tlx; i <= thx; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);

                    // x comp
                    if (hibc_u[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j + 1, k, 0) = 2.0 * u_bcf[4](x, y, z, Time) - vel(i, j, k, 0);
                    }
                    else if (hibc_u[1] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j + 1, k, 0) = dx[1] * u_bcf[4](x, y, z, Time) + vel(i, j, k, 0);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for u on yhi face");
                    }

                    // y comp
                    if (hibc_v[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j + 1, k, 1) = 2.0 * v_bcf[4](x, y, z, Time) - vel(i, j, k, 1);
                    }
                    else if (hibc_v[1] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j + 1, k, 1) = dx[1] * v_bcf[4](x, y, z, Time) + vel(i, j, k, 1);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for v on yhi face");
                    }

                    // z comp
                    if (hibc_w[1] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j + 1, k, 2) = 2.0 * w_bcf[4](x, y, z, Time) - vel(i, j, k, 2);
                    }
                    else if (hibc_w[1] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j + 1, k, 2) = dx[1] * w_bcf[4](x, y, z, Time) + vel(i, j, k, 2);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for w on yhi face");
                    }
                }
            }
        }
    
        /// zhi
        if (hi.z == dhi.z)
        {
            z = prob_hi[2];
            int k = hi.z;
            for (int j = tly; j <= thy; j++)
            {
                y = prob_lo[1] + dx[1] * (j + 0.5);
                for (int i = tlx; i <= thx; i++)
                {
                    x = prob_lo[0] + dx[0] * (i + 0.5);

                    // x comp
                    if (hibc_u[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j, k + 1, 0) = 2.0 * u_bcf[5](x, y, z, Time) - vel(i, j, k, 0);
                    }
                    else if (hibc_u[2] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j, k + 1, 0) = dx[2] * u_bcf[5](x, y, z, Time) + vel(i, j, k, 0);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for u on zhi face");
                    }

                    // y comp
                    if (hibc_v[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j, k + 1, 1) = 2.0 * v_bcf[5](x, y, z, Time) - vel(i, j, k, 1);
                    }
                    else if (hibc_v[2] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j, k + 1, 1) = dx[2] * v_bcf[5](x, y, z, Time) + vel(i, j, k, 1);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for v on zhi face");
                    }

                    // z comp
                    if (hibc_w[2] == amrex::LinOpBCType::Dirichlet)
                    {
                        vel(i, j, k + 1, 2) = 2.0 * w_bcf[5](x, y, z, Time) - vel(i, j, k, 2);
                    }
                    else if (hibc_w[2] == amrex::LinOpBCType::Neumann)
                    {
                        vel(i, j, k + 1, 2) = dx[2] * w_bcf[5](x, y, z, Time) + vel(i, j, k, 2);
                    }
                    else
                    {
                        amrex::Abort("invalid bc for w on zhi face");
                    }
                }
            }
        }
    }
}

} // namespace mycode
