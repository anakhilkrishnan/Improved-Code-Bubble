#ifndef _InterceptData_H_
#define _InterceptData_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Fri Jan  1 10:32:22 2021


************************************************************************/

#include <AMReX_IntVect.H>
#include <AMReX_Array.H>
#include <utility>

namespace mycode
{

struct InterceptData
{
	/// the cell index of cut cell
	amrex::IntVect cellid_;

	/// how many faces of this cell are cut
	int n_intercepts;

	/// dir of cut face 0 => x, 1 => y
	amrex::Array<int, 2 * AMREX_SPACEDIM> type_;

	/// data related to location of cut and for normal computation
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> frac_;
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> psix_;
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> psiy_;
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> psiz_;
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> kappa_;
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> norm_shear_;
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> tan_shear_;

	/// values of field variables on interface
	/// P, u, v @ interface
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> P, u, v, w, P_comp, P_Int, U_comp, V_comp, W_comp, X_Visc_Int, Y_Visc_Int, Gamma_dot_Int;

	/// 
	std::vector<amrex::Real> Interpolation_weights;
};

} /*End namespace mycode */

#endif