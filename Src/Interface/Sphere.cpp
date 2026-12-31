#include "Sphere.H"
#include <AMReX_ParmParse.H>
#include <ThreadFor.H>

namespace mycode
{

Sphere::Sphere
(
    const amrexMesh &mesh,
    const std::string& name
) 
: 
Interface(mesh, name)
{
    amrex::ParmParse pp(name);
    amrex::Vector<amrex::Real> cp(AMREX_SPACEDIM);
    pp.getarr("cp", cp);
    xcp = cp[0];
    ycp = cp[1];
    zcp = cp[2];
    xcp0 = xcp;
    ycp0 = ycp;
    zcp0 = zcp;

    pp.get("thetacp", thetacp);
    pp.get("dtheta", dtheta);
    pp.get("Amp", Amp);
    pp.get("Freq", Freq);
    pp.get("Lp", Lp);
    pp.get("L0", L0);
    pp.get("radius", radius);
    pp.get("is_fluid_in", is_fluid_in);

    vel.resize(AMREX_SPACEDIM);
    pp.getarr("vel", vel);

    thetacp *= M_PI / 180;
    Amp *= M_PI / 180;

    is_advect_ls = false;
}

Sphere::~Sphere() {}

//TODO : origin is not supposed to be center or pivot.. it is point on the interface
//TODO : for now not used in cylinder case
amrex::RealArray Sphere::getOrigin()
{
    amrex::RealArray origin;
    origin[0] = xcp - radius;
    origin[1] = ycp;
    origin[2] = zcp;
    return origin;
}

void Sphere::PrescribeLevelSetMotion(const amrex::Real& t)
{
    thetacp += 0.0 * Amp * sin(Freq * 2.0 * M_PI * t + 0.5 * M_PI);
    dxcpdt = 0.0;
    dycpdt = 0.0;
    dzcpdt = 0.0;
    dthetacpdt = 0.0 * Freq * 2.0 * M_PI * Amp * cos(Freq * 2.0 * M_PI * t + 0.5 * M_PI);
    d2thetacpdt2 = -0.0 * (Freq * 2.0 * M_PI) * (Freq * 2.0 * M_PI) * thetacp;

    ComputePsi();
}

void Sphere::ComputeLevelSetMotion(const amrex::Real &t, const amrex::Real &dt, int RKStage)
{
    thetacp = 0.0 * Amp * sin(Freq * 2.0 * M_PI * t + 0.5 * M_PI);
    dxcpdt = vel[0];
    dycpdt = vel[1];
    dzcpdt = vel[2];
    dthetacpdt = 0.0 * Freq * 2.0 * M_PI * Amp * cos(Freq * 2.0 * M_PI * t + 0.5 * M_PI);
    d2thetacpdt2 = -0.0*(Freq * 2.0 * M_PI) * (Freq * 2.0 * M_PI) * thetacp;

    xcp = xcp0 + dxcpdt * t;
    ycp = ycp0 + dycpdt * t;
    zcp = zcp0 + dzcpdt * t;

    ComputePsi();
}

void Sphere::ComputePsi()
{
    //! constants of the kernel: a GPU kernel cannot read members of this object or CPU pointers, so they are copied to local
    //! constants of the same name
    const auto prob_lo = mesh_.geometry().ProbLoArray();
    const auto dx = mesh_.geometry().CellSizeArray();
    const auto xcp = this->xcp;
    const auto ycp = this->ycp;
    const auto zcp = this->zcp;
    const auto radius = this->radius;

	int m_sign(is_fluid_in ? 1.0 : -1.0);
    
    for(amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.growntilebox();
        amrex::Array4<amrex::Real> const &f = psi.array(mfi);

        threadBoxFor(bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            amrex::Real x = prob_lo[0] + dx[0] * (i + 0.5);
            amrex::Real y = prob_lo[1] + dx[1] * (j + 0.5);
            amrex::Real z = prob_lo[2] + dx[2] * (k + 0.5);

            amrex::Real r1 = std::sqrt((x-xcp)*(x-xcp) + (y-ycp)*(y-ycp) + (z-zcp)*(z-zcp));
            r1 = r1 - radius;

            f(i, j, k) = m_sign * r1;
        });
    }

    //Reinit();
    //PhaseFieldBC();
}

void Sphere::TubeIdentification()
{
    amrex::Abort("Sphere::TubeIdentification is specific to advected interfaces..");
}

void Sphere::TubeAdvectLevelSet(const amrex::MultiFab &u, const amrex::MultiFab &v, const amrex::MultiFab &w, const amrex::Real &dt)
{
    amrex::Abort("Sphere::TubeAdvectLevelSet is specific to advected interfaces..");
}

std::unique_ptr<Sphere> MakeSphere
(
    const amrexMesh &mesh,
    const std::string &name
)
{
    auto f = std::make_unique<Sphere>(mesh, name);
    return f;
}

} /*End namespace mycode */

