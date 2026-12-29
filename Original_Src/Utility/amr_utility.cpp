#include <amr_utility.H>

namespace mycode
{

void FillPatch 
(
    int lev, 
    amrex::Real time, 
    amrex::MultiFab& mf,                        // dest mf
    const amrex::Vector<amrex::MultiFab*>& cmf, // coarse mf
    const amrex::Vector<amrex::Real>& ct,       // coarse time
    const amrex::Vector<amrex::MultiFab*>& fmf, // fine mf
    const amrex::Vector<amrex::Real>& ft,       // fine time
    int icomp, int ncomp,
    amrex::Vector<amrex::Geometry>& geom,
    amrex::Vector<amrex::IntVect>& refRatio
)
{
    amrex::Interpolater *mapper = nullptr;
    if (mf.is_cell_centered())
    {
        mapper = &amrex::cell_cons_interp;
    }
    else if 
    (
        mf.ixType() == amrex::IndexType(amrex::IntVect::TheDimensionVector(0)) || 
        mf.ixType() == amrex::IndexType(amrex::IntVect::TheDimensionVector(1)) || 
        mf.ixType() == amrex::IndexType(amrex::IntVect::TheDimensionVector(2)) 
    )
    {
        mapper = &amrex::face_linear_interp;
    }

    //! No need to fill external boundary values
    amrex::Vector<amrex::BCRec> bcs(1);
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {
        bcs[0].setLo(idim, amrex::BCType::int_dir);
        bcs[0].setHi(idim, amrex::BCType::int_dir);
    }
    if (lev == 0)
    {
        amrex::PhysBCFunctNoOp physbc;
        amrex::FillPatchSingleLevel(mf, time, fmf, ft, 0, icomp, ncomp,
                                        geom[lev], physbc, 0);
    }
    else
    {
        amrex::PhysBCFunctNoOp cphysbc, fphysbc;
        amrex::FillPatchTwoLevels(mf, time, cmf, ct, fmf, ft,
                                      0, icomp, ncomp, geom[lev-1], geom[lev],
                                      cphysbc, 0, fphysbc, 0, refRatio[lev-1],
                                      mapper, bcs, 0);
    }
}

//! fill face centered mf
void FillPatch
(
    int lev,
    amrex::Real time,
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> const &mf,                 // dest mf
    const amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> &cmf, // coarse mf
    const amrex::Vector<amrex::Real> &ct,                                      // coarse time
    const amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> &fmf, // fine mf
    const amrex::Vector<amrex::Real> &ft,                                      // fine time
    int icomp, int ncomp,
    amrex::Vector<amrex::Geometry> &geom,
    amrex::Vector<amrex::IntVect> &refRatio,
    const PhysicalBCFill &phys_bc_fill_u,
    const PhysicalBCFill &phys_bc_fill_v,
    const PhysicalBCFill &phys_bc_fill_w,
    bool use_linear_mapper
)
{
    //! No need to fill external boundary values
    amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> bcs;
    for (int n = 0; n < AMREX_SPACEDIM; ++n)
    {
        bcs[n].resize(1);
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
        {
            bcs[n][0].setLo(idim, amrex::BCType::int_dir);
            bcs[n][0].setHi(idim, amrex::BCType::int_dir);
        }
    }

    if (lev == 0)
    {
        amrex::PhysBCFunctNoOp physbc;
        for (int dir = 0; dir < AMREX_SPACEDIM; dir++)
        {
            amrex::Vector<amrex::MultiFab *> fmf_tmp(fmf.size());
            for (int i = 0; i < fmf_tmp.size(); i++)
            {
                fmf_tmp[i] = fmf[i][dir];
            }
            amrex::FillPatchSingleLevel(*mf[dir], time, fmf_tmp, ft, 0, icomp, ncomp,
                                        geom[lev], physbc, 0);
        }
    }
    else
    {
        amrex::Interpolater *mapper = nullptr;
		if (use_linear_mapper)
		    mapper = &amrex::face_linear_interp;
		else
		    mapper = &amrex::face_divfree_interp;

        amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> bcs1;

        for (int n = 0; n < AMREX_SPACEDIM; ++n)
        {
            bcs1[n].resize(1);
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
            {
                bcs1[n][0].setLo(idim, amrex::BCType::ext_dir); // these are only dummy, not used to fill actual bcs
                bcs1[n][0].setHi(idim, amrex::BCType::ext_dir);
            }
        }

        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> cphysbc_u(geom[lev - 1], bcs1[0], phys_bc_fill_u);
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> cphysbc_v(geom[lev - 1], bcs1[0], phys_bc_fill_v);
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> cphysbc_w(geom[lev - 1], bcs1[0], phys_bc_fill_w);

        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> fphysbc_u(geom[lev], bcs1[0], phys_bc_fill_u);
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> fphysbc_v(geom[lev], bcs1[0], phys_bc_fill_v);
        amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> fphysbc_w(geom[lev], bcs1[0], phys_bc_fill_w);

        amrex::Array<amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>>, AMREX_SPACEDIM> cphysbc_arr = {cphysbc_u, cphysbc_v, cphysbc_w};
        //! BUG FIX 14/06/2022 cphysbc_w -> fphysbc_w
        amrex::Array<amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>>, AMREX_SPACEDIM> fphysbc_arr = {fphysbc_u, fphysbc_v, fphysbc_w};

        amrex::FillPatchTwoLevels(mf, time, cmf, ct, fmf, ft,
                                  0, icomp, ncomp, geom[lev - 1], geom[lev],
                                  cphysbc_arr, 0, fphysbc_arr, 0, refRatio[lev - 1],
                                  mapper, bcs1, 0);
    }
}

// fill an entire multifab by interpolating from the coarser level
// this comes into play when a new level of refinement appears
void FillCoarsePatch 
(
    int lev, 
    amrex::Real time, 
    amrex::MultiFab& mf, 
    const amrex::MultiFab& cmf, 
    int icomp, 
    int ncomp,
    amrex::Vector<amrex::Geometry>& geom,
    amrex::Vector<amrex::IntVect>& refRatio
)
{
    BL_ASSERT(lev > 0);

    amrex::Interpolater *mapper = nullptr;
    if (mf.is_cell_centered())
    {
        mapper = &amrex::cell_cons_interp;
    }
    else if 
    (
        mf.ixType() == amrex::IndexType(amrex::IntVect::TheDimensionVector(0)) || 
        mf.ixType() == amrex::IndexType(amrex::IntVect::TheDimensionVector(1)) ||
        mf.ixType() == amrex::IndexType(amrex::IntVect::TheDimensionVector(2))
    )
    {
        mapper = &amrex::face_linear_interp;
    }

    //! No need to fill external boundary values
    amrex::Vector<amrex::BCRec> bcs(1);
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
    {
        bcs[0].setLo(idim, amrex::BCType::int_dir);
        bcs[0].setHi(idim, amrex::BCType::int_dir);
    }

    amrex::PhysBCFunctNoOp cphysbc, fphysbc;
    amrex::InterpFromCoarseLevel(mf, time, cmf, 0, icomp, ncomp, geom[lev-1], geom[lev],
                                cphysbc, 0, fphysbc, 0, refRatio[lev-1],
                                mapper, bcs, 0);
}

void FillCoarsePatch
(
    int lev,
    amrex::Real time,
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> const &mf,
    const amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> &cmf,
    int icomp,
    int ncomp,
    amrex::Vector<amrex::Geometry> &geom,
    amrex::Vector<amrex::IntVect> &refRatio,
    const PhysicalBCFill &phys_bc_fill_u,
    const PhysicalBCFill &phys_bc_fill_v,
    const PhysicalBCFill &phys_bc_fill_w,
    bool use_linear_mapper
)
{
    BL_ASSERT(lev > 0);

	amrex::Interpolater *mapper = nullptr;
	if (use_linear_mapper)
	    mapper = &amrex::face_linear_interp;
	else
	    mapper = &amrex::face_divfree_interp;

    //! No need to fill external boundary values
    amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> bcs;

    for (int n = 0; n < AMREX_SPACEDIM; ++n)
    {
        bcs[n].resize(1);
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
        {
            bcs[n][0].setLo(idim, amrex::BCType::ext_dir); // these are only dummy, not used to fill actual bcs
            bcs[n][0].setHi(idim, amrex::BCType::ext_dir);
        }
    }

    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> cphysbc_u(geom[lev - 1], bcs[0], phys_bc_fill_u);
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> cphysbc_v(geom[lev - 1], bcs[0], phys_bc_fill_v);
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> cphysbc_w(geom[lev - 1], bcs[0], phys_bc_fill_w);

    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> fphysbc_u(geom[lev], bcs[0], phys_bc_fill_u);
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> fphysbc_v(geom[lev], bcs[0], phys_bc_fill_v);
    amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>> fphysbc_w(geom[lev], bcs[0], phys_bc_fill_w);

    amrex::Array<amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>>, AMREX_SPACEDIM> cphysbc_arr = {cphysbc_u, cphysbc_v, cphysbc_w};

    //! BUG FIX 14/06/2022 cphysbc_w -> fphysbc_w
    amrex::Array<amrex::PhysBCFunct<amrex::GpuBndryFuncFab<PhysicalBCFill>>, AMREX_SPACEDIM> fphysbc_arr = {fphysbc_u, fphysbc_v, fphysbc_w};

    amrex::InterpFromCoarseLevel(mf, time, cmf, 0, icomp, ncomp, geom[lev - 1], geom[lev],
                                 cphysbc_arr, 0, fphysbc_arr, 0, refRatio[lev - 1],
                                 mapper, bcs, 0);
}

} // namespace mycode
