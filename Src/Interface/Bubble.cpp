#include "Bubble.H"
#include <AMReX_ParmParse.H>

#include <boost/math/special_functions/spherical_harmonic.hpp>
#include <cmath>
#include <ThreadFor.H>

namespace mycode
{

std::complex<double> readClm(int l, int m, amrex::ParmParse& pp)
{
    std::string s_clm = "C_" + std::to_string(l) + std::to_string(m);
    amrex::Vector<amrex::Real> vec_clm;
    pp.getarr(s_clm.c_str(), vec_clm);
    return std::complex<double>(vec_clm[0], vec_clm[1]);
}

Bubble::Bubble
(
    const amrexMesh &mesh,
    const std::string& name
) 
: 
InterfaceAdvect(mesh, name)
{
    amrex::ParmParse pp(name);
    amrex::Vector<amrex::Real> cp(AMREX_SPACEDIM);
    pp.getarr("cp", cp);
    xcp = cp[0];
    ycp = cp[1];
    zcp = cp[2];

    pp.get("radius", radius);
    pp.get("is_fluid_in", is_fluid_in);
    pp.query("perturb", perturb);

    if (perturb)
    {
        pp.get("perturb_amp", perturb_amp);
        pp.query("use_spherical_harmonics", use_spherical_harmonics);
        if (use_spherical_harmonics)
        {
            //! get max l and set the size of coeff vector
            pp.get("sph_lmax", sph_lmax);

            for(int l = 0; l <= sph_lmax; l++)
            {
                for(int m = 0; m <= l; m++)
                {
                    std::string s_clm = "C_" + std::to_string(l) + std::to_string(m);
                    if (pp.contains(s_clm.c_str()))
                    {
                        amrex::Vector<amrex::Real> vec_clm;
                        pp.getarr(s_clm.c_str(), vec_clm);
                        SpHCoefficient coeff(l,m,std::complex<double>(vec_clm[0], vec_clm[1]));
                        Clm.push_back(coeff);
                    }
                }
            }

            for(auto &&c : Clm)
            {
                amrex::PrintToFile("log") << "Clm(" << c.l << "," << c.m << ") = " << c.value << std::endl;
            }
        }
        else
        {
            pp.get("perturb_freq", perturb_freq);
        }
    }
}

Bubble::~Bubble() {}

//TODO : origin is not supposed to be center or pivot.. it is point on the interface
//TODO : for now not used in Bubble case
amrex::RealArray Bubble::getOrigin()
{
    amrex::RealArray origin;
    origin[0] = xcp;
    origin[1] = ycp;
    return origin;
}

void Bubble::PrescribeLevelSetMotion(const amrex::Real& t)
{
    ComputePsi();
}

void Bubble::ComputeLevelSetMotion(const amrex::Real &t, const amrex::Real &dt, int RKStage)
{
    BL_PROFILE("Bubble::ComputeLevelSetMotion()");
    amrex::Abort("Bubble: ComputeLevelSetMotion(...) is specific to prescribed level set.. use TubeAdvectLevelSet()");
}

void Bubble::ComputePsi()
{
    BL_PROFILE("Bubble::ComputePsi()");
    //! constants of the kernel: a GPU kernel cannot read members of this object or CPU pointers, so they are copied to local
    //! constants of the same name
    const auto prob_lo = mesh_.geometry().ProbLoArray();
    const auto dx = mesh_.geometry().CellSizeArray();
    const amrex::Real xcp = this->xcp, ycp = this->ycp, zcp = this->zcp, radius = this->radius;

    int m_sign(is_fluid_in ? 1.0 : -1.0);

    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.growntilebox();
        amrex::Array4<amrex::Real> const &f = psi.array(mfi);

        if (!perturb)
        {
            //! a sphere
            threadBoxFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
                amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
                amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);

                amrex::Real x1 = x - xcp;
                amrex::Real y1 = y - ycp;
                amrex::Real z1 = z - zcp;

                amrex::Real r1 = std::sqrt(x1 * x1 + y1 * y1 + z1 * z1);
                r1 -= radius;

                f(i, j, k) = m_sign * r1;
            });
            continue;
        }

        //! a perturbed sphere: on the CPU in every build (Boost's spherical harmonics; only when an interface is set up).
        //! A GPU build computes it in CPU memory and copies it
#ifdef AMREX_USE_GPU
        amrex::FArrayBox host_fab(bx, 1, amrex::The_Pinned_Arena());
        amrex::Array4<amrex::Real> const &fh = host_fab.array();
#else
        amrex::Array4<amrex::Real> const &fh = f;
#endif
        cpuBoxFor(bx,
        [&](int i, int j, int k) noexcept
        {
            amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
            amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
            amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);

            amrex::Real x1 = x - xcp;
            amrex::Real y1 = y - ycp;
            amrex::Real z1 = z - zcp;

            amrex::Real r1 = std::sqrt(x1 * x1 + y1 * y1 + z1 * z1);

            {
                amrex::Real perturb_rad = 0.0;
                // using sperical harmonics
                if (use_spherical_harmonics)
                {
                    amrex::Real theta_ = std::acos(z1 / r1);
                    amrex::Real psi_ = std::atan2(y1, x1);

					amrex::Real sph_val = 0.0;
                    std::complex<double> sum(0.0, 0.0);
                    for(auto &&c : Clm)
                    {
                        std::complex<double> Ylm = boost::math::spherical_harmonic(c.l, c.m, theta_, psi_);
                        sum += c.value * Ylm;
                    }
                    sph_val = sum.real();

                    perturb_rad = perturb_amp * sph_val;
                }
                else
                {
                    amrex::Real th1_ = std::acos(x1 / r1);
                    amrex::Real th2_ = std::acos(y1 / r1);
                    amrex::Real th3_ = std::acos(z1 / r1);
                    amrex::Real pr1 = cos(perturb_freq[0] * th1_);
                    amrex::Real pr2 = cos(perturb_freq[1] * th2_);
                    amrex::Real pr3 = cos(perturb_freq[2] * th3_);
                    perturb_rad = perturb_amp * pr1 * pr2 * pr3;
                }

                r1 = r1 - (radius + perturb_rad);
            }

            fh(i, j, k) = m_sign * r1;
        });
#ifdef AMREX_USE_GPU
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { f(i, j, k) = fh(i, j, k); });
        amrex::Gpu::streamSynchronize();
#endif
    }

    // Reinit();
    // PhaseFieldBC();
}

std::unique_ptr<Bubble> MakeBubble
(
    const amrexMesh &mesh,
    const std::string &name
)
{
    auto f = std::make_unique<Bubble>(mesh, name);
    return f;
}

} /*End namespace mycode */

