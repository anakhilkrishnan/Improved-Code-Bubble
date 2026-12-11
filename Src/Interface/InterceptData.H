#ifndef _InterceptData_H_
#define _InterceptData_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Fri Jan  1 10:32:22 2021


************************************************************************/

#include <AMReX_IntVect.H>
#include <AMReX_Array.H>
#include <memory>
#include <utility>

namespace mycode
{

struct CutFitFactors;   //! R1-3b, ghostValueComputation/cutFitFactors.H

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

	/// A5/A6 cut-cell fit caches (ghost.cut_fit_cache): weights of the solution coefficients on the
	/// right-hand side, valid for this geometry (the struct is rebuilt by GhostCellIdentification).
	/// velocity: 3N x 26 (column-major) on the weighted stencil velocities; pressure: (p + m) x 10 on [d; b]
	std::vector<double> vel_fit_w, p_fit_w;
	/// stencil cells of the fits (selection order), recorded on the first pass so later passes skip the search
	std::vector<amrex::IntVect> vel_pts, p_pts;
	int vel_fit_rows = -1, p_fit_rows = -1;
	/// 1 once incFSI::distributeCutFitWeights has handled this cut cell (ghost.cut_fit_distribute)
	int cut_dist = 0;
	/// ghost.cut_fit_remote: the fit weights stay on helper rank remote_rank (slot remote_slot); every pass the owner sends the
	/// right-hand side and receives the solution coefficients (vel_sol: 26, p_sol: 10)
	int vel_remote = 0, p_remote = 0, remote_rank = -1, remote_slot = -1;
	std::vector<double> vel_sol, p_sol;
	/// R1-3b (ghost.cut_fit_cache = 2): factors of the velocity and pressure fits of this geometry, kept by the
	/// rank that evaluates the fit (the owner, or with the distribution the helper's CutRemoteEntry)
	std::shared_ptr<CutFitFactors> vel_fac, p_fac;
};

} /*End namespace mycode */

#endif