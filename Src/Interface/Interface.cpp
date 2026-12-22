#include "Interface.H"
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>
#include <LevelSetKernels.H>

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
        //! per tube cell, sized by each reinitialisation (R1-9)
        LS_Tube_.define(mesh_.grid(), mesh_.dmap());
        LS_SMask_.define(mesh_.grid(), mesh_.dmap());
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

    //! the mirror of the first ng layers across each domain face, one kernel per face in the order left (x), bottom (y),
    //! front (z), right, top, back: a later face also writes edge and corner ghost cells that an earlier one wrote, from
    //! cells the earlier one filled. A face reads only cells on the inner side of the face, so its cells are independent
    //! (R1-9: was host loops, same order of faces)
    const int ngrow = ng;
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        const auto lo = amrex::lbound(bx);
        const auto hi = amrex::ubound(bx);
        const amrex::Box gbx = amrex::grow(bx, ngrow);

        amrex::Array4<amrex::Real> const &f = psi.array(mfi);

        /// left
        if (lo.x == dlo.x)
        {
            amrex::Box fb(gbx);
            fb.setRange(0, lo.x - ngrow, ngrow);
            const int m = 2 * lo.x - 1;
            amrex::ParallelFor(fb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { f(i, j, k) = f(m - i, j, k); });
        }

        /// bottom
        if (lo.y == dlo.y)
        {
            amrex::Box fb(gbx);
            fb.setRange(1, lo.y - ngrow, ngrow);
            const int m = 2 * lo.y - 1;
            amrex::ParallelFor(fb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { f(i, j, k) = f(i, m - j, k); });
        }

        /// front
        if (lo.z == dlo.z)
        {
            amrex::Box fb(gbx);
            fb.setRange(2, lo.z - ngrow, ngrow);
            const int m = 2 * lo.z - 1;
            amrex::ParallelFor(fb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { f(i, j, k) = f(i, j, m - k); });
        }

        /// right
        if (hi.x == dhi.x)
        {
            amrex::Box fb(gbx);
            fb.setRange(0, hi.x + 1, ngrow);
            const int m = 2 * hi.x + 1;
            amrex::ParallelFor(fb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { f(i, j, k) = f(m - i, j, k); });
        }

        /// top
        if (hi.y == dhi.y)
        {
            amrex::Box fb(gbx);
            fb.setRange(1, hi.y + 1, ngrow);
            const int m = 2 * hi.y + 1;
            amrex::ParallelFor(fb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { f(i, j, k) = f(i, m - j, k); });
        }

        /// back
        if (hi.z == dhi.z)
        {
            amrex::Box fb(gbx);
            fb.setRange(2, hi.z + 1, ngrow);
            const int m = 2 * hi.z + 1;
            amrex::ParallelFor(fb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { f(i, j, k) = f(i, j, m - k); });
        }
    }
}

amrex::Real Interface::ComputePhiFromPsi(const amrex::Real &Ps)
{
    const amrex::Real *dx = mesh_.geometry().CellSize();
    amrex::Real EPS_LS = 0.75 * std::min({dx[0], dx[1], dx[2]});
    return lsk::phiFromPsi(Ps, 2.0 * EPS_LS); // 0.5 + 0.5*tanh(Ps/(2.0*EPS_LS))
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

    //! R1-9: the cell volume and 2 eps are computed once per call. The order of the additions is part of the result (the
    //! bubble's pressure follows from its volume), so on the CPU the cells are added into one running sum, box after box
    //! and cell after cell, as before, with plain loops. ReduceOps does not promise an order: from AMReX 26 (checked with
    //! 26.04) its CPU box form sums each box into a subtotal of its own, which changed the last bits (0026). GPU builds
    //! use ReduceOps, whose order differs from the CPU's (round-off, the agreed Round 3 bar).
    const amrex::Real vol = dx[0] * dx[1] * dx[2];
    const amrex::Real two_eps = 2.0 * (0.75 * std::min({dx[0], dx[1], dx[2]}));
#ifdef AMREX_USE_GPU
    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);

        reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple
        {
            return {vol * lsk::phiFromPsi(f(i, j, k), two_eps)};
        });
    }
    Vol_Diff_ = amrex::get<0>(reduce_data.value(reduce_op));
#else
    amrex::Real sum = 0.0;
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const auto lo = amrex::lbound(mfi.validbox());
        const auto hi = amrex::ubound(mfi.validbox());
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);

        for (int k = lo.z; k <= hi.z; ++k)
            for (int j = lo.y; j <= hi.y; ++j)
                for (int i = lo.x; i <= hi.x; ++i)
                    sum += vol * lsk::phiFromPsi(f(i, j, k), two_eps);
    }
    Vol_Diff_ = sum;
#endif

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

    //! as ComputeVolume(bool): one running sum on the CPU, covered cells skipped as before; ReduceOps on GPU builds
    const amrex::Real vol = dx[0] * dx[1] * dx[2];
    const amrex::Real two_eps = 2.0 * (0.75 * std::min({dx[0], dx[1], dx[2]}));
#ifdef AMREX_USE_GPU
    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const amrex::Box &bx = mfi.validbox();
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);
        amrex::Array4<int const> const &cfmask_ = cfmask.Mask().const_array(mfi);

        reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple
        {
            return {(cfmask_(i, j, k) != CFMask::covered) ? vol * lsk::phiFromPsi(f(i, j, k), two_eps) : amrex::Real(0.0)};
        });
    }
    Vol_Diff_ = amrex::get<0>(reduce_data.value(reduce_op));
#else
    amrex::Real sum = 0.0;
    for (amrex::MFIter mfi(psi); mfi.isValid(); ++mfi)
    {
        const auto lo = amrex::lbound(mfi.validbox());
        const auto hi = amrex::ubound(mfi.validbox());
        amrex::Array4<amrex::Real const> const &f = psi.const_array(mfi);
        amrex::Array4<int const> const &cfmask_ = cfmask.Mask().const_array(mfi);

        for (int k = lo.z; k <= hi.z; ++k)
            for (int j = lo.y; j <= hi.y; ++j)
                for (int i = lo.x; i <= hi.x; ++i)
                    if (cfmask_(i, j, k) != CFMask::covered) { sum += vol * lsk::phiFromPsi(f(i, j, k), two_eps); }
    }
    Vol_Diff_ = sum;
#endif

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
        LS_Tube_.clear();
        LS_SMask_.clear();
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

    //! fresh objects (LayoutData::define keeps the vectors it already holds)
    Index_ = amrex::LayoutData<CellList>(mesh_.grid(), mesh_.dmap());
    Source = amrex::LayoutData<amrex::Gpu::DeviceVector<amrex::Real>>(mesh_.grid(), mesh_.dmap());

    const amrex::Real *dx = mesh_.geometry().CellSize();
    L_BETA = L_BETA_LAYERS * dx[0];
    L_GAMMA = L_GAMMA_LAYERS * dx[0];

    if (!use_FMM)
    {
        //! fresh objects: LayoutData::define keeps the vectors it already holds
        LS_Tube_ = amrex::LayoutData<amrex::Gpu::DeviceVector<amrex::Real>>(mesh_.grid(), mesh_.dmap());
        LS_SMask_ = amrex::LayoutData<amrex::Gpu::DeviceVector<int>>(mesh_.grid(), mesh_.dmap());
    }
}


} /*End namespace mycode */

