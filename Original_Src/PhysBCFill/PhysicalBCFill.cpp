#include "PhysicalBCFill.H"

namespace mycode
{

PhysicalBCFill::PhysicalBCFill()
{
}

PhysicalBCFill::PhysicalBCFill(const amrex::IntVect &idx)
:
nodality(idx)
{}

PhysicalBCFill::~PhysicalBCFill()
{
}

void PhysicalBCFill::cc_fill
(
    const amrex::IntVect &iv,
    amrex::Array4<amrex::Real> const &f,
    amrex::GeometryData const &geom,
    const amrex::Real Time
) const
{
    const int i = iv[0];
    const int j = iv[1];
#if (AMREX_SPACEDIM == 3)
    const int k = iv[2];
#else
    const int k = 0;
#endif

    const amrex::Real *prob_lo = geom.ProbLo();
    const amrex::Real *prob_hi = geom.ProbHi();
    const amrex::Real *dx = geom.CellSize();

    amrex::Real x, y, z;

    const amrex::Box &domain_box = geom.Domain();
    // xlo
    if (i < domain_box.smallEnd(0))
    {
        x = prob_lo[0];
        y = prob_lo[1] + dx[1] * (j + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);
        if (lobc[0] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[0](x, y, z, Time) - f(i + 1, j, k);
        }
        else if (lobc[0] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i + 1, j, k) - dx[0] * bcf[0](x, y, z, Time);
        }
        else
        {
            amrex::Abort("invalid bc for pressure on xlo face");
        }
    }

    // ylo
    if (j < domain_box.smallEnd(1))
    {
        y = prob_lo[1];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);
        if (lobc[1] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[1](x, y, z, Time) - f(i, j + 1, k);
        }
        else if (lobc[1] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i, j + 1, k) - dx[1] * bcf[1](x, y, z, Time);
        }
        else
        {
            amrex::Abort("invalid bc for pressure on ylo face");
        }
    }

    // zlo
    if (k < domain_box.smallEnd(2))
    {
        z = prob_lo[2];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        y = prob_lo[1] + dx[1] * (j + 0.5);
        if (lobc[2] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[2](x, y, z, Time) - f(i, j, k + 1);
        }
        else if (lobc[2] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i, j, k + 1) - dx[2] * bcf[2](x, y, z, Time);
        }
        else
        {
            amrex::Abort("invalid bc for pressure on zlo face");
        }
    }

    // xhi
    if (i > domain_box.bigEnd(0))
    {
        x = prob_hi[0];
        y = prob_lo[1] + dx[1] * (j + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);
        if (hibc[0] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[3](x, y, z, Time) - f(i - 1, j, k);
        }
        else if (hibc[0] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = dx[0] * bcf[3](x, y, z, Time) + f(i - 1, j, k);
        }
        else
        {
            amrex::Abort("invalid bc for pressure on xhi face");
        }
    }

    // yhi
    if (j > domain_box.bigEnd(1))
    {
        y = prob_hi[1];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);
        if (hibc[1] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[4](x, y, z, Time) - f(i, j - 1, k);
        }
        else if (hibc[1] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = dx[1] * bcf[4](x, y, z, Time) + f(i, j - 1, k);
        }
        else
        {
            amrex::Abort("invalid bc for pressure on yhi face");
        }
    }

    // zhi
    if (k > domain_box.bigEnd(2))
    {
        z = prob_hi[2];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        y = prob_lo[1] + dx[1] * (j + 0.5);
        if (hibc[2] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[5](x, y, z, Time) - f(i, j, k - 1);
        }
        else if (hibc[2] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = dx[2] * bcf[5](x, y, z, Time) + f(i, j, k - 1);
        }
        else
        {
            amrex::Abort("invalid bc for pressure on yhi face");
        }
    }
}

void PhysicalBCFill::xnd_fill
(
    const amrex::IntVect &iv,
    amrex::Array4<amrex::Real> const &f,
    amrex::GeometryData const &geom,
    const amrex::Real Time
) const
{
    const int i = iv[0];
    const int j = iv[1];
#if (AMREX_SPACEDIM == 3)
    const int k = iv[2];
#else
    const int k = 0;
#endif

    const amrex::Box &domain = geom.Domain();
    const amrex::Real *prob_lo = geom.ProbLo();
    const amrex::Real *prob_hi = geom.ProbHi();
    const amrex::Real *dx = geom.CellSize();

    amrex::Real x, y, z;

    /// xlo
    if (i <= domain.smallEnd(0))
    {
        x = prob_lo[0];
        y = prob_lo[1] + dx[1] * (j + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);

        if (lobc[0] == amrex::LinOpBCType::Dirichlet)
        {
            if (i == domain.smallEnd(0))
            {
                f(i, j, k) = bcf[0](x, y, z, Time);
            }
            else
            {
                f(i, j, k) = 2.0 * bcf[0](x, y, z, Time) - f(i + 2, j, k);
            }
        }
        else if (lobc[0] == amrex::LinOpBCType::Neumann)
        {
            if (i == domain.smallEnd(0))
            {
            }
            else
            {
                f(i, j, k) = f(i + 2, j, k) - 2.0 * dx[0] * bcf[0](x, y, z, Time);
                // f(i - 2, j, k) = f(i + 2, j, k) - 4.0 * dx[0] * bcf[0](x, y, Time);
            }
        }
        else
        {
            amrex::Abort("invalid bc for xvel on xlo face");
        }
    }

    /// ylo
    if (j < domain.smallEnd(1))
    {
        y = prob_lo[1];
        x = prob_lo[0] + dx[0] * i;
        z = prob_lo[2] + dx[2] * (k + 0.5);
        {
            if (lobc[1] == amrex::LinOpBCType::Dirichlet)
            {
                f(i, j, k) = 2.0 * bcf[1](x, y, z, Time) - f(i, j + 1, k);
                // f(i, j - 2, k) = 2.0 * bcf[1](x, y, Time) - f(i, j + 1, k);
            }
            else if (lobc[1] == amrex::LinOpBCType::Neumann)
            {
                f(i, j, k) = f(i, j + 1, k) - dx[1] * bcf[1](x, y, z, Time);
                // f(i, j - 2, k) = f(i, j + 1, k) - 3.0 * dx[1] * bcf[1](x, y, Time);
            }
            else
            {
                amrex::Abort("invalid bc for xvel on ylo face");
            }
        }
    }

    /// zlo
    if (k < domain.smallEnd(2))
    {
        z = prob_lo[2];
        x = prob_lo[0] + dx[0] * i;
        y = prob_lo[1] + dx[1] * (j + 0.5);
        {
            if (lobc[2] == amrex::LinOpBCType::Dirichlet)
            {
                f(i, j, k) = 2.0 * bcf[2](x, y, z, Time) - f(i, j, k + 1);
                // f(i, j - 2, k) = 2.0 * bcf[1](x, y, Time) - f(i, j + 1, k);
            }
            else if (lobc[2] == amrex::LinOpBCType::Neumann)
            {
                f(i, j, k) = f(i, j, k + 1) - dx[2] * bcf[2](x, y, z, Time);
                // f(i, j - 2, k) = f(i, j + 1, k) - 3.0 * dx[1] * bcf[1](x, y, Time);
            }
            else
            {
                amrex::Abort("invalid bc for xvel on zlo face");
            }
        }
    }

    /// xhi
    if (i > domain.bigEnd(0))
    {
        x = prob_hi[0];
        y = prob_lo[1] + dx[1] * (j + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);

        if (hibc[0] == amrex::LinOpBCType::Dirichlet)
        {
            if (i == domain.bigEnd(0) + 1)
            {
                f(i, j, k) = bcf[3](x, y, z, Time);
            }
            else
            {
                f(i, j, k) = 2.0 * bcf[3](x, y, z, Time) - f(i - 2, j, k);
            }
        }
        else if (hibc[0] == amrex::LinOpBCType::Neumann)
        {
            if (i == domain.bigEnd(0) + 1)
            {
            }
            else
            {
                f(i, j, k) = f(i - 2, j, k) + 2.0 * dx[0] * bcf[3](x, y, z, Time);
                // f(i + 2, j, k) = f(i - 2, j, k) + 4.0 * dx[0] * bcf[2](x, y, Time);
            }
        }
        else
        {
            amrex::Abort("invalid bc for xvel on xhi face");
        }
    }

    // yhi
    if (j > domain.bigEnd(1))
    {
        y = prob_hi[1];
        x = prob_lo[0] + dx[0] * i;
        z = prob_lo[2] + dx[2] * (k + 0.5);

        {
            if (hibc[1] == amrex::LinOpBCType::Dirichlet)
            {
                f(i, j, k) = 2.0 * bcf[4](x, y, z, Time) - f(i, j - 1, k);
                // f(i, j + 2, k) = 2.0 * bcf[3](x, y, Time) - f(i, j - 1, k);
            }
            else if (hibc[1] == amrex::LinOpBCType::Neumann)
            {
                f(i, j, k) = f(i, j - 1, k) + dx[1] * bcf[4](x, y, z, Time);
                // f(i, j + 2, k) = f(i, j - 1, k) + 3.0 * dx[1] * bcf[3](x, y, Time);
            }
            else
            {
                amrex::Abort("invalid bc for xvel on yhi face");
            }
        }
    }

    // zhi
    if (k > domain.bigEnd(2))
    {
        z = prob_hi[2];
        x = prob_lo[0] + dx[0] * i;
        y = prob_lo[1] + dx[1] * (j + 0.5);

        {
            if (hibc[2] == amrex::LinOpBCType::Dirichlet)
            {
                f(i, j, k) = 2.0 * bcf[5](x, y, z, Time) - f(i, j, k - 1);
                // f(i, j + 2, k) = 2.0 * bcf[3](x, y, Time) - f(i, j - 1, k);
            }
            else if (hibc[2] == amrex::LinOpBCType::Neumann)
            {
                f(i, j, k) = f(i, j, k - 1) + dx[2] * bcf[5](x, y, z, Time);
                // f(i, j + 2, k) = f(i, j - 1, k) + 3.0 * dx[1] * bcf[3](x, y, Time);
            }
            else
            {
                amrex::Abort("invalid bc for xvel on zhi face");
            }
        }
    }
}

void PhysicalBCFill::ynd_fill
(
    const amrex::IntVect &iv,
    amrex::Array4<amrex::Real> const &f,
    amrex::GeometryData const &geom,
    const amrex::Real Time
) const
{
    const int i = iv[0];
    const int j = iv[1];
#if (AMREX_SPACEDIM == 3)
    const int k = iv[2];
#else
    const int k = 0;
#endif

    const amrex::Box &domain = geom.Domain();
    const amrex::Real *prob_lo = geom.ProbLo();
    const amrex::Real *prob_hi = geom.ProbHi();
    const amrex::Real *dx = geom.CellSize();

    amrex::Real x, y, z;

    /// xlo
    if (i < domain.smallEnd(0))
    {
        x = prob_lo[0];
        y = prob_lo[1] + dx[1] * j;
        z = prob_lo[2] + dx[2] * (k + 0.5);

        if (lobc[0] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[0](x, y, z, Time) - f(i + 1, j, k);
            // f(i - 2, j, k) = 2.0 * bcf[0](x, y, Time) - f(i + 1, j, k);
        }
        else if (lobc[0] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i + 1, j, k) - dx[0] * bcf[0](x, y, z, Time);
            // f(i - 2, j, k) = f(i + 1, j, k) - 3.0 * dx[0] * bcf[0](x, y, Time);
        }
        else
        {
            amrex::Abort("invalid bc for yvel on xlo face");
        }
    }

    /// ylo
    if (j <= domain.smallEnd(1))
    {
        y = prob_lo[1];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);

        if (lobc[1] == amrex::LinOpBCType::Dirichlet)
        {
            if (j == domain.smallEnd(1))
                f(i, j, k) = bcf[1](x, y, z, Time);
            else
                f(i, j, k) = 2.0 * bcf[1](x, y, z, Time) - f(i, j + 2, k);
        }
        else if (lobc[1] == amrex::LinOpBCType::Neumann)
        {
            if (j == domain.smallEnd(1))
            {
            }
            else
            {
                f(i, j, k) = f(i, j + 2, k) - 2.0 * dx[1] * bcf[1](x, y, z, Time);
                // f(i, j - 2, k) = f(i, j + 2, k) - 4.0 * dx[1] * bcf[1](x, y, Time);
            }
        }
        else
        {
            amrex::Abort("invalid bc for yvel on ylo face");
        }
    }

    /// zlo
    if (k < domain.smallEnd(2))
    {
        z = prob_lo[2];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        y = prob_lo[1] + dx[1] * j;

        if (lobc[2] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[2](x, y, z, Time) - f(i, j, k + 1);
            // f(i - 2, j, k) = 2.0 * bcf[0](x, y, Time) - f(i + 1, j, k);
        }
        else if (lobc[2] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i, j, k + 1) - dx[2] * bcf[2](x, y, z, Time);
            // f(i - 2, j, k) = f(i + 1, j, k) - 3.0 * dx[0] * bcf[0](x, y, Time);
        }
        else
        {
            amrex::Abort("invalid bc for yvel on zlo face");
        }
    }

    /// xhi
    if (i > domain.bigEnd(0))
    {
        x = prob_hi[0];
        y = prob_lo[1] + dx[1] * j;
        z = prob_lo[2] + dx[2] * (k + 0.5);

        if (hibc[0] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[3](x, y, z, Time) - f(i - 1, j, k);
            // f(i + 2, j, k) = 2.0 * bcf[2](x, y, Time) - f(i - 1, j, k);
        }
        else if (hibc[0] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i - 1, j, k) + dx[0] * bcf[3](x, y, z, Time);
            // f(i + 2, j, k) = f(i - 1, j, k) + 3.0 * dx[0] * bcf[2](x, y, Time);
        }
        else
        {
            amrex::Abort("invalid bc for yvel on xhi face");
        }
    }

    /// yhi
    if (j > domain.bigEnd(1))
    {
        y = prob_hi[1];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        z = prob_lo[2] + dx[2] * (k + 0.5);

        if (hibc[1] == amrex::LinOpBCType::Dirichlet)
        {
            if (j == domain.bigEnd(1) + 1)
                f(i, j, k) = bcf[4](x, y, z, Time);
            else
                f(i, j, k) = 2.0 * bcf[4](x, y, z, Time) - f(i, j - 2, k);
        }
        else if (hibc[1] == amrex::LinOpBCType::Neumann)
        {
            if (j == domain.bigEnd(1) + 1)
            {
            }
            else
            {
                f(i, j, k) = f(i, j - 2, k) + 2.0 * dx[1] * bcf[4](x, y, z, Time);
                // f(i, j + 2, k) = f(i, j - 2, k) + 4.0 * dx[1] * bcf[3](x, y, Time);
            }
        }
        else
        {
            amrex::Abort("invalid bc for yvel on yhi face");
        }
    }

    /// zhi
    if (k > domain.bigEnd(2))
    {
        z = prob_hi[2];
        y = prob_lo[1] + dx[1] * j;
        x = prob_lo[0] + dx[0] * (i + 0.5);

        if (hibc[2] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[5](x, y, z, Time) - f(i, j, k - 1);
            // f(i + 2, j, k) = 2.0 * bcf[2](x, y, Time) - f(i - 1, j, k);
        }
        else if (hibc[2] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i, j, k - 1) + dx[2] * bcf[5](x, y, z, Time);
            // f(i + 2, j, k) = f(i - 1, j, k) + 3.0 * dx[0] * bcf[2](x, y, Time);
        }
        else
        {
            amrex::Abort("invalid bc for yvel on zhi face");
        }
    }
}

void PhysicalBCFill::znd_fill
(
    const amrex::IntVect &iv,
    amrex::Array4<amrex::Real> const &f,
    amrex::GeometryData const &geom,
    const amrex::Real Time
) const
{
    const int i = iv[0];
    const int j = iv[1];
#if (AMREX_SPACEDIM == 3)
    const int k = iv[2];
#else
    const int k = 0;
#endif

    const amrex::Box &domain = geom.Domain();
    const amrex::Real *prob_lo = geom.ProbLo();
    const amrex::Real *prob_hi = geom.ProbHi();
    const amrex::Real *dx = geom.CellSize();

    amrex::Real x, y, z;

    /// xlo
    if (i < domain.smallEnd(0))
    {
        x = prob_lo[0];
        y = prob_lo[1] + dx[1] * (j + 0.5);
        z = prob_lo[2] + dx[2] * k;

        if (lobc[0] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[0](x, y, z, Time) - f(i + 1, j, k);
            // f(i - 2, j, k) = 2.0 * bcf[0](x, y, Time) - f(i + 1, j, k);
        }
        else if (lobc[0] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i + 1, j, k) - dx[0] * bcf[0](x, y, z, Time);
            // f(i - 2, j, k) = f(i + 1, j, k) - 3.0 * dx[0] * bcf[0](x, y, Time);
        }
        else
        {
            amrex::Abort("invalid bc for zvel on xlo face");
        }
    }

    /// ylo
    if (j < domain.smallEnd(1))
    {
        y = prob_lo[1];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        z = prob_lo[2] + dx[2] * k;
        {
            if (lobc[1] == amrex::LinOpBCType::Dirichlet)
            {
                f(i, j, k) = 2.0 * bcf[1](x, y, z, Time) - f(i, j + 1, k);
                // f(i, j - 2, k) = 2.0 * bcf[1](x, y, Time) - f(i, j + 1, k);
            }
            else if (lobc[1] == amrex::LinOpBCType::Neumann)
            {
                f(i, j, k) = f(i, j + 1, k) - dx[1] * bcf[1](x, y, z, Time);
                // f(i, j - 2, k) = f(i, j + 1, k) - 3.0 * dx[1] * bcf[1](x, y, Time);
            }
            else
            {
                amrex::Abort("invalid bc for zvel on ylo face");
            }
        }
    }

    /// zlo
    if (k <= domain.smallEnd(2))
    {
        z = prob_lo[2];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        y = prob_lo[1] + dx[1] * (j + 0.5);

        if (lobc[2] == amrex::LinOpBCType::Dirichlet)
        {
            if (k == domain.smallEnd(2))
            {
                f(i, j, k) = bcf[2](x, y, z, Time);
            }
            else
            {
                f(i, j, k) = 2.0 * bcf[2](x, y, z, Time) - f(i, j, k + 2);
            }
        }
        else if (lobc[2] == amrex::LinOpBCType::Neumann)
        {
            if (k == domain.smallEnd(2))
            {
            }
            else
            {
                f(i, j, k) = f(i, j, k + 2) - 2.0 * dx[2] * bcf[2](x, y, z, Time);
                // f(i - 2, j, k) = f(i + 2, j, k) - 4.0 * dx[0] * bcf[0](x, y, Time);
            }
        }
        else
        {
            amrex::Abort("invalid bc for zvel on zlo face");
        }
    }

    /// xhi
    if (i > domain.bigEnd(0))
    {
        x = prob_hi[0];
        y = prob_lo[1] + dx[1] * (j + 0.5);
        z = prob_lo[2] + dx[2] * k;

        if (hibc[0] == amrex::LinOpBCType::Dirichlet)
        {
            f(i, j, k) = 2.0 * bcf[3](x, y, z, Time) - f(i - 1, j, k);
            // f(i + 2, j, k) = 2.0 * bcf[2](x, y, Time) - f(i - 1, j, k);
        }
        else if (hibc[0] == amrex::LinOpBCType::Neumann)
        {
            f(i, j, k) = f(i - 1, j, k) + dx[0] * bcf[3](x, y, z, Time);
            // f(i + 2, j, k) = f(i - 1, j, k) + 3.0 * dx[0] * bcf[2](x, y, Time);
        }
        else
        {
            amrex::Abort("invalid bc for zvel on xhi face");
        }
    }

    // yhi
    if (j > domain.bigEnd(1))
    {
        y = prob_hi[1];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        z = prob_lo[2] + dx[2] * k;

        {
            if (hibc[1] == amrex::LinOpBCType::Dirichlet)
            {
                f(i, j, k) = 2.0 * bcf[4](x, y, z, Time) - f(i, j - 1, k);
                // f(i, j + 2, k) = 2.0 * bcf[3](x, y, Time) - f(i, j - 1, k);
            }
            else if (hibc[1] == amrex::LinOpBCType::Neumann)
            {
                f(i, j, k) = f(i, j - 1, k) + dx[1] * bcf[4](x, y, z, Time);
                // f(i, j + 2, k) = f(i, j - 1, k) + 3.0 * dx[1] * bcf[3](x, y, Time);
            }
            else
            {
                amrex::Abort("invalid bc for xvel on yhi face");
            }
        }
    }

    /// zhi
    if (k > domain.bigEnd(2))
    {
        z = prob_hi[2];
        x = prob_lo[0] + dx[0] * (i + 0.5);
        y = prob_lo[1] + dx[1] * (j + 0.5);

        if (hibc[2] == amrex::LinOpBCType::Dirichlet)
        {
            if (k == domain.bigEnd(2) + 1)
            {
                f(i, j, k) = bcf[5](x, y, z, Time);
            }
            else
            {
                f(i, j, k) = 2.0 * bcf[5](x, y, z, Time) - f(i, j, k - 2);
            }
        }
        else if (hibc[2] == amrex::LinOpBCType::Neumann)
        {
            if (k == domain.bigEnd(2) + 1)
            {
            }
            else
            {
                f(i, j, k) = f(i, j, k - 2) + 2.0 * dx[2] * bcf[5](x, y, z, Time);
                // f(i + 2, j, k) = f(i - 2, j, k) + 4.0 * dx[0] * bcf[2](x, y, Time);
            }
        }
        else
        {
            amrex::Abort("invalid bc for zvel on zhi face");
        }
    }
}

} /*End namespace mycode */

