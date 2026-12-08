#include "Interface.H"
#include <AMReX_ParmParse.H>

namespace mycode
{

Interface::Interface(const amrexMesh &mesh, const std::string& name)
: 
mesh_(mesh),
Name(name)
{
    amrex::ParmParse pp;
    pp.get("Nghost", nghost);
    pp.query("LAYERS", LAYERS);
    pp.query("DOF", DOF);
    psi.define(mesh_.grid(), mesh_.dmap(), 1, nghost);
    psi.setVal(0.0);

    intercept_data.define(mesh_.grid(), mesh_.dmap());

    //! LSReinit
    LS_MAXITER = 20;
    use_FMM = false;
    amrex::ParmParse pp1("LS_Reinit");
    pp1.query("maxIter", LS_MAXITER);
    pp1.query("use_FMM", use_FMM);
    pp1.query("split_box", reinit_split_box_);

    if (!use_FMM)
    {
        LS_Gamma.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_S.define(mesh_.grid(), mesh_.dmap(), 6, 0);
        // LS_C.define(mesh_.grid(), mesh_.dmap(), 6, 0);
        LS_R.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_Dealta.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_Sum.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_Source.define(mesh_.grid(), mesh_.dmap(), 4, 0);
    }
}

Interface::~Interface() {}

void Interface::Reinit()
{
    BL_PROFILE("Interface::Reinit()");
    if (use_FMM)
    {
        AlgoimReinit();
    }
    else if (reinit_split_box_ > 0)
    {
        LSReinitSplit();
    }
    else
    {
        LSReinit();
    }
}

void Interface::PhaseFieldBC()
{
    PhaseFieldBC(psi.nGrow());
}

void Interface::PhaseFieldBC(int ng)
{
    BL_PROFILE("Interface::PhaseFieldBC()");

    if (ng >= psi.nGrow())
    {
        ng = psi.nGrow();
        psi.FillBoundary();
    }
    else
    {
        psi.FillBoundary(0, 1, amrex::IntVect(ng), mesh_.geometry().periodicity());
    }
    const amrex::Box &domain = mesh_.geometry().Domain();
    auto dlo = amrex::lbound(domain);
    auto dhi = amrex::ubound(domain);

    int ngrow = ng;
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        auto lo = amrex::lbound(bx);
        auto hi = amrex::ubound(bx);

        amrex::Box gbx(bx);
        gbx.grow(ngrow);
        auto glo = amrex::lbound(gbx);
        auto ghi = amrex::ubound(gbx);

        amrex::Array4<amrex::Real> const &f = psi.array(mfi);

        /// left
        if (lo.x == dlo.x)
        {
            for (int k = glo.z; k <= ghi.z; k++)
            {
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    int ig = lo.x - 1;
                    for (int i = lo.x; i < lo.x + ngrow; i++)
                    {
                        f(ig, j, k) = f(i, j, k);
                        ig--;
                    }
                }
            }
        }

        /// bottom
        if (lo.y == dlo.y)
        {
            for (int k = glo.z; k <= ghi.z; k++)
            {
                int jg = lo.y - 1;
                for (int j = lo.y; j < lo.y + ngrow; j++)
                {
                    for (int i = glo.x; i <= ghi.x; i++)
                    {
                        f(i, jg, k) = f(i, j, k);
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
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    for (int i = glo.x; i <= ghi.x; i++)
                    {
                        f(i, j, kg) = f(i, j, k);
                    }
                }
                kg--;
            }
        }

        /// right
        if (hi.x == dhi.x)
        {
            for (int k = glo.z; k <= ghi.z; k++)
            {
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    int ig = hi.x + 1;
                    for (int i = hi.x; i > hi.x - ngrow; i--)
                    {
                        f(ig, j, k) = f(i, j, k);
                        ig++;
                    }
                }
            }
        }

        /// top
        if (hi.y == dhi.y)
        {
            for (int k = glo.z; k <= ghi.z; k++)
            {
                int jg = hi.y + 1;
                for (int j = hi.y; j > hi.y - ngrow; j--)
                {
                    for (int i = glo.x; i <= ghi.x; i++)
                    {
                        f(i, jg, k) = f(i, j, k);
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
                for (int j = glo.y; j <= ghi.y; j++)
                {
                    for (int i = glo.x; i <= ghi.x; i++)
                    {
                        f(i, j, kg) = f(i, j, k);
                    }
                }
                kg++;
            }
        }               
    }
}

amrex::Real Interface::ComputePhiFromPsi(const amrex::Real &Ps)
{
    amrex::Real Ph;
    const amrex::Real *dx = mesh_.geometry().CellSize();
    amrex::Real EPS_LS = 0.75 * std::min({dx[0], dx[1], dx[2]});
    Ph = 0.5 + 0.5 * tanh(Ps / (2.0 * EPS_LS)); // this should read 0.5 + 0.5*tanh(Ps/(2.0*EPS_LS))
    return Ph;
}

//TODO ... for a case where there is fluid inside interface
//TODO ... this will give vol outside the interface
//* Note : for Volume_ computation move over the nodal box.. 
//*        the higher end of nodal box is not considered
//*        so owner mask is not required
void Interface::ComputeVolume(bool init)
{
    BL_PROFILE("Interface::ComputeVolume()");

    // amrex::Real dr_, xloc, yloc, lx_, ly_;
    // amrex::Real Vol = 0.0;
    const amrex::Real *dx = mesh_.geometry().CellSize();
    // const amrex::Box domain = mesh_.geometry().Domain();
    // amrex::Box nddomain = amrex::convert(domain, amrex::IntVect::TheNodeVector());

    Vol_Diff_ = Volume_ = 0.0;

    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            Vol_Diff_ += dx[0] * dx[1] * dx[2] * ComputePhiFromPsi(f(i,j,k));
        });
    }

    amrex::ParallelDescriptor::ReduceRealSum(Vol_Diff_);

    /*
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);

        //! Note : need to iterate on nodal box..
        //!        do not consider higher end nodes

        amrex::Box ndbx = amrex::convert(bx, amrex::IntVect::TheNodeVector());
        //! shrink the higher end by 1 cell in both x and y dir
        ndbx.growHi(0, -1);
        ndbx.growHi(1, -1);

        amrex::ParallelFor(ndbx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if(f(i,j,k) > 0.0 && f(i+1,j,k) > 0.0 && f(i,j+1,k) > 0.0 && f(i+1,j+1,k) > 0.0) 
            {   
                // all gas, CASE 1
                Vol += dx[0] * dx[1];
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) > 0.0)
            {   
                // only (i,j) is in liquid, CASE 2
                Vol += dx[0] * dx[1];
                lx_ = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                ly_ = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // only (i+1,j) is in liquid, CASE 3
                Vol += dx[0] * dx[1];
                lx_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // only (i,j+1) is in liquida, CASE 4
                Vol += dx[0] * dx[1];
                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                ly_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // only (i+1,j+1) is in liquid, CASE 5
                Vol += dx[0] * dx[1];
                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // nodes (i,j) and (i+1,j) are in liquid, CASE 6
                yloc = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (ly_ < 0.0 || yloc < 0.0)
                {
                    amrex::Print() << " ly_i: " << yloc << "  ly_{i+1}: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += dx[0] * (ly_ + yloc) / 2.0;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // nodes (i,j) and (i,j+1) are in liquid, CASE 7
                xloc = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                if (lx_ < 0.0 || xloc < 0.0)
                {
                    amrex::Print() << " lx_j: " << xloc << "  lx_{j+1}: " << lx_ << "\n";
                    exit(1);
                }
                else
                    Vol += dx[1] * (xloc + lx_) / 2.0;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // nodes (i,j) and (i+1,j+1) are in liquid, CASE 8
                Vol += dx[0] * dx[1];
                lx_ = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                ly_ = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;

                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // nodes (i+1,j) and (i,j+1) are in liquid, CASE 9
                Vol += dx[0] * dx[1];
                lx_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;

                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                ly_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // nodes (i+1,j) and (i+1,j+1) are in liquid, CASE 10
                xloc = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                Vol += dx[1] * (xloc + lx_) / 2.0;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { // nodes (i,j+1) and (i+1,j+1) are in liquid, CASE 11
                yloc = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                Vol += dx[0] * (ly_ + yloc) / 2.0;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // node (i,j) is in gas, CASE 12
                lx_ = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                ly_ = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // node (i+1,j) is in gas, CASE 13
                lx_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // node (i,j+1) is in gas, CASE 14
                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                ly_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // node (i+1,j+1) is in gas, CASE 15
                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // all liquid., CASE 16
            }
            else
            {
                amrex::Print() << "Logical error in phase identification for volume calculation" << "\n";
                exit(1);
            }
        });
    }

    */
    // Volume_ = Vol;
    // amrex::ParallelDescriptor::ReduceRealSum(Volume_);
    
    Volume_ = Vol_Diff_;
    if (init)
    {
        Volume0_ = Volume_;
        Vol_Diff0_ = Vol_Diff_;
    }
}

void Interface::ComputeVolume(const CFMask &cfmask, bool init)
{
    BL_PROFILE("Interface::ComputeVolume()");

    // amrex::Real dr_, xloc, yloc, lx_, ly_;
    // amrex::Real Vol = 0.0;
    const amrex::Real *dx = mesh_.geometry().CellSize();
    // const amrex::Box domain = mesh_.geometry().Domain();
    // amrex::Box nddomain = amrex::convert(domain, amrex::IntVect::TheNodeVector());

    Vol_Diff_ = Volume_ = 0.0;

    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);
        amrex::Array4<int const> const &cfmask_ = cfmask.Mask().const_array(mfi);

        amrex::ParallelFor(bx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (cfmask_(i, j, k) != CFMask::covered)
                Vol_Diff_ += dx[0] * dx[1] * dx[2] * ComputePhiFromPsi(f(i,j,k));
        });
    }

    amrex::ParallelDescriptor::ReduceRealSum(Vol_Diff_);

    /*
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);

        //! Note : need to iterate on nodal box..
        //!        do not consider higher end nodes

        amrex::Box ndbx = amrex::convert(bx, amrex::IntVect::TheNodeVector());
        //! shrink the higher end by 1 cell in both x and y dir
        ndbx.growHi(0, -1);
        ndbx.growHi(1, -1);

        amrex::ParallelFor(ndbx,
        [&] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if(f(i,j,k) > 0.0 && f(i+1,j,k) > 0.0 && f(i,j+1,k) > 0.0 && f(i+1,j+1,k) > 0.0) 
            {   
                // all gas, CASE 1
                Vol += dx[0] * dx[1];
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) > 0.0)
            {   
                // only (i,j) is in liquid, CASE 2
                Vol += dx[0] * dx[1];
                lx_ = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                ly_ = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // only (i+1,j) is in liquid, CASE 3
                Vol += dx[0] * dx[1];
                lx_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // only (i,j+1) is in liquida, CASE 4
                Vol += dx[0] * dx[1];
                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                ly_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // only (i+1,j+1) is in liquid, CASE 5
                Vol += dx[0] * dx[1];
                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // nodes (i,j) and (i+1,j) are in liquid, CASE 6
                yloc = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (ly_ < 0.0 || yloc < 0.0)
                {
                    amrex::Print() << " ly_i: " << yloc << "  ly_{i+1}: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += dx[0] * (ly_ + yloc) / 2.0;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // nodes (i,j) and (i,j+1) are in liquid, CASE 7
                xloc = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                if (lx_ < 0.0 || xloc < 0.0)
                {
                    amrex::Print() << " lx_j: " << xloc << "  lx_{j+1}: " << lx_ << "\n";
                    exit(1);
                }
                else
                    Vol += dx[1] * (xloc + lx_) / 2.0;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // nodes (i,j) and (i+1,j+1) are in liquid, CASE 8
                Vol += dx[0] * dx[1];
                lx_ = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                ly_ = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;

                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // nodes (i+1,j) and (i,j+1) are in liquid, CASE 9
                Vol += dx[0] * dx[1];
                lx_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;

                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                ly_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol -= 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // nodes (i+1,j) and (i+1,j+1) are in liquid, CASE 10
                xloc = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                Vol += dx[1] * (xloc + lx_) / 2.0;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { // nodes (i,j+1) and (i+1,j+1) are in liquid, CASE 11
                yloc = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                Vol += dx[0] * (ly_ + yloc) / 2.0;
            }
            else if (f(i, j, k) > 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // node (i,j) is in gas, CASE 12
                lx_ = (f(i, j, k) / (f(i, j, k) - f(i + 1, j, k))) * dx[0];
                ly_ = (f(i, j, k) / (f(i, j, k) - f(i, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) > 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // node (i+1,j) is in gas, CASE 13
                lx_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i, j, k))) * dx[0];
                ly_ = (f(i + 1, j, k) / (f(i + 1, j, k) - f(i + 1, j + 1, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) > 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // node (i,j+1) is in gas, CASE 14
                lx_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i + 1, j + 1, k))) * dx[0];
                ly_ = (f(i, j + 1, k) / (f(i, j + 1, k) - f(i, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) > 0.0)
            { 
                // node (i+1,j+1) is in gas, CASE 15
                lx_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i, j + 1, k))) * dx[0];
                ly_ = (f(i + 1, j + 1, k) / (f(i + 1, j + 1, k) - f(i + 1, j, k))) * dx[1];
                if (lx_ < 0.0 || ly_ < 0.0)
                {
                    amrex::Print() << " lx: " << lx_ << "  ly: " << ly_ << "\n";
                    exit(1);
                }
                else
                    Vol += 0.5 * lx_ * ly_;
            }
            else if (f(i, j, k) <= 0.0 && f(i + 1, j, k) <= 0.0 && f(i, j + 1, k) <= 0.0 && f(i + 1, j + 1, k) <= 0.0)
            { 
                // all liquid., CASE 16
            }
            else
            {
                amrex::Print() << "Logical error in phase identification for volume calculation" << "\n";
                exit(1);
            }
        });
    }

    */
    // Volume_ = Vol;
    // amrex::ParallelDescriptor::ReduceRealSum(Volume_);
    
    Volume_ = Vol_Diff_;
    if (init)
    {
        Volume0_ = Volume_;
        Vol_Diff0_ = Vol_Diff_;
    }
}

//! amr related functions
void Interface::ClearInterfaceData()
{
    psi.clear();
    intercept_data.clear();
    Mask_.clear();
    Index_.clear();
    Source.clear();

    if (!use_FMM)
    {
        LS_Gamma.clear();
        LS_S.clear();
        // LS_C.clear();
        LS_R.clear();
        LS_Dealta.clear();
        LS_Sum.clear();
        LS_Source.clear();
    }
}

void Interface::RemakeInterface(const amrexMesh &newmesh, const amrex::MultiFab &new_psi)
{
    BL_PROFILE("Interface::RemakeInterface()");
    mesh_ = newmesh;

    psi.define(mesh_.grid(), mesh_.dmap(), 1, nghost);
    psi.setVal(0.0);
    amrex::MultiFab::Copy(psi, new_psi, 0, 0, 1, nghost); 

    intercept_data.define(mesh_.grid(), mesh_.dmap());

    Mask_.define(mesh_.grid(), mesh_.dmap(), 1, 0);
    Mask_.setVal(0);

    Index_.define(mesh_.grid(), mesh_.dmap());
    Source.define(mesh_.grid(), mesh_.dmap());

    const amrex::Real *dx = mesh_.geometry().CellSize();
    L_BETA = L_BETA_LAYERS * dx[0];
    L_GAMMA = L_GAMMA_LAYERS * dx[0];

    if (!use_FMM)
    {
        LS_Gamma.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_S.define(mesh_.grid(), mesh_.dmap(), 6, 0);
        // LS_C.define(mesh_.grid(), mesh_.dmap(), 6, 0);
        LS_R.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_Dealta.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_Sum.define(mesh_.grid(), mesh_.dmap(), 1, 0);
        LS_Source.define(mesh_.grid(), mesh_.dmap(), 4, 0);

        LS_Gamma.setVal(0);
        LS_S.setVal(0);
        // LS_C.setVal(0);

        LS_R.setVal(0.0);
        LS_Dealta.setVal(0.0);
        LS_Sum.setVal(0.0);
        LS_Source.setVal(0.0);
    }
}


} /*End namespace mycode */

