#ifndef _Utility_H_
#define _Utility_H_

/*
    some post-processing utilities
*/

#include <utility>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>
#include <CFMask.H>

namespace mycode
{

std::pair<double, double> queryMinMax
(
    const amrex::Vector<amrex::MultiFab>& mf, 
    amrex::Vector<CFMask> &cfmask, 
    const amrex::Vector<amrex::iMultiFab> &PMask
);

} // namespace mycode

#endif