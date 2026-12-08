#ifndef _amr_utility_H_
#define _amr_utility_H_

#include<AMReX_Vector.H>
#include <AMReX_MultiFab.H>
#include <AMReX_FillPatchUtil.H>
#include <PhysicalBCFill.H>

namespace mycode
{

void FillPatch
(
    int lev,
    amrex::Real time,
    amrex::MultiFab &mf,                         // dest mf
    const amrex::Vector<amrex::MultiFab *> &cmf, // coarse mf
    const amrex::Vector<amrex::Real> &ct,        // coarse time
    const amrex::Vector<amrex::MultiFab *> &fmf, // fine mf
    const amrex::Vector<amrex::Real> &ft,        // fine time
    int icomp, int ncomp,
    amrex::Vector<amrex::Geometry> &geom,
    amrex::Vector<amrex::IntVect> &refRatio
);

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
    bool use_linear_mapper = false
);

// fill an entire multifab by interpolating from the coarser level
// this comes into play when a new level of refinement appears
void FillCoarsePatch
(
    int lev,
    amrex::Real time,
    amrex::MultiFab &mf,
    const amrex::MultiFab &cmf,
    int icomp,
    int ncomp,
    amrex::Vector<amrex::Geometry> &geom,
    amrex::Vector<amrex::IntVect> &refRatio
);

//! fill face centered mf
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
    bool use_linear_mapper = false
);

} // namespace mycode

#endif
