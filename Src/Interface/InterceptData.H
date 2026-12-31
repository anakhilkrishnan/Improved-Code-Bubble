#ifndef _InterceptData_H_
#define _InterceptData_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Fri Jan  1 10:32:22 2021


************************************************************************/

#include <AMReX_IntVect.H>
#include <AMReX_Array.H>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

namespace mycode
{

struct CutFitFactors;   //! R1-3b, ghostValueComputation/cutFitFactors.H

//! ghost.singular_check = 1: the fit a cut cell got for one field (ghostValueComputation/fitLadder.H). Found on the first
//! pass of a geometry, used by its later passes, and listed in recursive_order_drop.dat if the order is below PORDER
struct CutFitChoice
{
	int order = 0;        /// 0: not fitted directly (yet); 3 quadratic, 2 linear, 1 plain average (4: cubic, PORDER = 4)
	int first = 0;        /// the order tried first
	int nfluid = 0;       /// fluid cells in the stencil
	double pivot = -1.0;  /// smallest relative pivot of the fit tried first (-1: none was tried)
};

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
	/// ghost.cut_fit_cache = 3 (ghostValueComputation/cutFitPoly.H, docs/r3-cut-cell-poly.md): the fits of this geometry in
	/// reduced form. poly: 0 not built yet, 1 built, -1 this cell keeps the direct fits (too few or badly placed fluid
	/// cells). The numbers are in flat arrays for all cut cells (ghostValueComputation/FitStore.H); poly_w: this cell's
	/// pressure weights there, for the matrix
	int poly = 0;
	const double *poly_w = nullptr;
	/// the weights of the ghost pressure: of the interface pressures at the crossings, then of the stencil cells
	const amrex::Real *interpolationWeights() const { return poly_w ? poly_w : Interpolation_weights.data(); }
	/// ghost.singular_check = 1: the fits this cell got
	CutFitChoice vel_choice, p_choice;

	/// a new, empty record (zeros and the defaults above) that keeps the memory of its arrays: the fits of the next
	/// geometry fill arrays of about the same length, and giving back and asking again for several small arrays per cut
	/// cell at every step makes threads wait for each other
	void renew()
	{
		auto reals = std::make_tuple(std::move(Interpolation_weights), std::move(vel_fit_w), std::move(p_fit_w), std::move(vel_sol),
		                             std::move(p_sol));
		auto cells = std::make_tuple(std::move(vel_pts), std::move(p_pts));
		*this = InterceptData();
		std::tie(Interpolation_weights, vel_fit_w, p_fit_w, vel_sol, p_sol) = std::move(reals);
		std::tie(vel_pts, p_pts) = std::move(cells);
		for (auto *v : {&Interpolation_weights, &vel_fit_w, &p_fit_w, &vel_sol, &p_sol}) v->clear();
		vel_pts.clear();
		p_pts.clear();
	}

	/// ghost.singular_check = 1: zero in everything a fit or SetInterfacePressureVel writes later. A new cut cell
	/// otherwise starts with whatever was in memory, and the fits for fewer than 10 fluid cells never write norm_shear_,
	/// which goes into the interface pressure
	void clearFitValues()
	{
		for (auto *a : {&norm_shear_, &tan_shear_, &P, &u, &v, &w, &P_comp, &P_Int, &U_comp, &V_comp, &W_comp,
		                &X_Visc_Int, &Y_Visc_Int, &Gamma_dot_Int})
			a->fill(0.0);
	}
};

} /*End namespace mycode */

#endif