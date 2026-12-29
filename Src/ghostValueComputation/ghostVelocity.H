#ifndef _ghostVelocity_H_
#define _ghostVelocity_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Mon Jun 16 23:30:31 2025


************************************************************************/

#include <cstdint>
#include <algorithm>
#include "EigenConfig.H"   //! Eigen, with its own threading off (Src/Header/EigenConfig.H)

#include <AMReX_BoxArray.H>
#include <AMReX_Array4.H>
#include <InterceptData.H>
#include <cutFitFactors.H>
#include <fitLadder.H>

namespace mycode
{

class ghostVelocity
{
// public members
public:

// default constructor:
	ghostVelocity();

// destructor:
	~ghostVelocity();

/**************************** functions *********************************/

	void setInterfaceData
	(
		InterceptData &idt,
		amrex::Array4<int const> const &pmask,
		amrex::Array4<amrex::Real> const &U,
		const amrex::BoxArray &grid,
		const amrex::Real *dx,
		const amrex::Real *prob_lo,
		const amrex::Box &vbx = amrex::Box(),	/// optional: a box of grid (cheap containment test first)
		const amrex::Array4<int const> *cover = nullptr	/// optional: 1 where grid covers the cell (replaces the containment test)
	);

	void setOuterLayerData
	(
		int layer,
		const amrex::IntVect& cell,
		amrex::Array4<int const> const &pmask,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real *dx,
		const amrex::Real *prob_lo,
		std::vector<amrex::IntVect> *pts = nullptr   //! optional: record the stencil cells used (in order)
	);

	//! A4 outer-layer fit cache (see docs/design_outer_fit_cache.md)
	int porder() const { return PORDER; }
	int stencilSize() const { return stencilSize_; }
	//! The stencil rule of the outer-layer fits: a cell of layer `layer` uses a neighbour whose pmask value is pm
	//! if this returns true (used by setOuterLayerData and by incFSI::OuterFitPatternStats)
	static bool inOuterLayerStencil(int layer, int pm)
	{
		return (layer == 0) ? (pm >= 1 && pm <= 20) : (pm >= 1 && pm <= 99 + layer);
	}
	//! 3rd-order outer-layer fit as fillOuterLayerVelocity (PORDER == 3), also returning the weights
	//! wts[(a*3 + comp)*N + i] of output a (u, v, w at the cell) on velocity component comp at stencil cell i
	//! cut-cell fit cache (ghost.cut_fit_cache): 0 none, 1 weights (A6, InterceptData::vel_fit_w),
	//! 2 factors (R1-3b, InterceptData::vel_fac; every pass bit-identical to 0)
	void setCutFitCache(int on, int verify) { cut_fit_cache_ = on; cut_fit_verify_ = verify; }
	int cutFitCache() const { return cut_fit_cache_; }     //! Round 3: for the per-thread copies (incFSI::prepareFitThreads)
	int cutFitVerify() const { return cut_fit_verify_; }
	//! R1-3b: solution of the stored velocity fit for the right-hand side bw (as cachedFitRhs builds it), with the
	//! operations of the first-pass solve (u/v reduction of bw with the stored QR of V, then the constrained solve)
	static Eigen::VectorXd solveCutFitFactors(const CutFitFactors &f, const Eigen::Ref<const Eigen::VectorXd> &bw);
	//! right-hand side bw of the cached 3rd-order shear-free fit of idt, built as shearFree_Vel_Third_Order builds it
	//! (ghost.cut_fit_remote: sent to the helper rank that holds the weights)
	void cachedFitRhs(InterceptData &idt, amrex::Array4<int const> const &pmask, amrex::Array4<amrex::Real> const &U,
	                  const amrex::BoxArray &grid, const amrex::Real *dx, const amrex::Real *prob_lo, const amrex::Box &vbx,
	                  const amrex::Array4<int const> *cover, Eigen::VectorXd &bw);
	long cut_fit_cached_ = 0, cut_fit_computed_ = 0;   //! counters (reset by the caller)
	double cut_fit_verify_max_ = 0.0;                 //! verify mode: max |cached - direct| of the outputs
	//! Round 3: cut-cell fits that fell back to the plain average (computeWeightedAvg), counted (reset by the caller).
	//! With ghost.fallback_avg_fix = 0 (default) that average runs over the whole scratch vectors, so it also takes
	//! the entries an earlier, larger fit left beyond this fit's own (and, before any fit filled them, uninitialised
	//! memory): its value depends on which fits this object ran before. With threads that history depends on the
	//! schedule. 1: the average over this fit's own entries (results change where it is used). docs/r3-openmp.md, section 9.
	long fallback_avg_ = 0;
	//! ghost.singular_check (fitLadder.H): 1 = a fit that its cells do not determine is replaced by a lower order
	bool singularCheck() const { return singular_check_ != 0; }
	//! true if the stencil of the latest outer-layer fit does not determine a quadratic (the fit then took one of many
	//! solutions). Counted only: ghost.singular_check leaves the outer layers as they are
	bool outerFitDeficient() const { return outer_deficient_; }
	void fillOuterLayerVelocityWithWeights(amrex::IntVect &cell, amrex::Array4<amrex::Real> const &U, std::vector<double> &wts);
	//! apply cached weights: U(cell, a) = sum_i sum_comp wts[(a*3+comp)*N+i] * U(pts[i], comp)
	static void applyCachedFit(const amrex::IntVect &cell, amrex::Array4<amrex::Real> const &U,
	                           const std::vector<amrex::IntVect> &pts, const std::vector<double> &wts);
	//! R1-1b: the weighted sums of a stencil pattern (docs/r1-1-outer-fit-pattern-reuse.md, section 9).
	//! u points to U(cell, 0) and ns is U's component stride. The pattern's N stencil cells are given by their
	//! indices t in the (2r+1)^3 block around the cell (t = (i+r) + (j+r)(2r+1) + (k+r)(2r+1)^2, ascending, the
	//! collection order), and tab[t] is that block cell's offset in U (outerFitOffsetTable). w9 holds the weights
	//! point by point, w9[9 i + 3 a + comp] = wts[(3 a + comp) N + i] in applyCachedFit's layout. Every output gets
	//! the same products, summed in the same order, as applyCachedFit; the three outputs share one pass.
	static void applyCachedFitPattern(amrex::Real *u, amrex::Long ns, const amrex::Long *tab,
	                                  const std::uint16_t *cells, const double *w9, int N);
	//! R1-1b: tab[t] = offset in U of the cell (i, j, k) of the (2r+1)^3 block (index t as above), for U's strides.
	//! c is any cell of U whose neighbours at +1 in y and in z are also in U (the strides are read there)
	static void outerFitOffsetTable(int r, amrex::Array4<amrex::Real const> const &U, const amrex::IntVect &c,
	                                std::vector<amrex::Long> &tab);
	//! R1-1b: the weights of the outer-layer fit (fillOuterLayerVelocityWithWeights) for the stencil pattern `cells`
	//! (block indices around `cell`, ascending, radius stencilSize()), with nothing else: no velocities are read or
	//! written and the solve of the fit is skipped. The weights are the same, bit for bit: they depend only on the
	//! stencil geometry, which is built by the same arithmetic as setOuterLayerData + LSQParameters.
	void outerLayerPatternWeights(const amrex::IntVect &cell, const std::vector<std::uint16_t> &cells,
	                              const amrex::Real *dx, const amrex::Real *prob_lo, std::vector<double> &wts);

	void fillGhostVelocity
	(
		InterceptData &idt,
		amrex::Array4<int const> const& pmask,
		amrex::Array4<amrex::Real> const& U,
		const amrex::BoxArray& grid,
		const amrex::Real* dx,
		const amrex::Real* prob_lo,
		const amrex::Real &Mu,
		const amrex::Box &vbx = amrex::Box(),	/// optional: a box of grid (cheap containment test first)
		const amrex::Array4<int const> *cover = nullptr	/// optional: 1 where grid covers the cell (see setInterfaceData)
	);

	void fillOuterLayerVelocity
	(
		int layer,
		amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const& U
	);

	int nConstraints() { return  nConstraints_; }
	int nInternal() { return  nInternal_; }
	int nTotal() { return  nTotal_; }

	Eigen::MatrixXd &AC() { return AC_; }
	Eigen::VectorXd &b() { return b_; }
	Eigen::VectorXd &d() { return d_; }

	Eigen::VectorXd &get_x() { return x_; }
	Eigen::VectorXd &get_y() { return y_; }
	Eigen::VectorXd &get_z() { return z_; }
	Eigen::VectorXd &get_wi() { return wi_; }
	Eigen::VectorXd &get_U() { return U_; }
	Eigen::VectorXd &get_V() { return V_; }
	Eigen::VectorXd &get_W() { return W_; }

	/************************************************************************/

	// private members
	private :
	/**************************** functions *********************************/

	void resetSystem();

	//! the extent of AC_ handed out since the last resetSystem() is recorded, so that
	//! resetSystem() only zeroes that part (everything outside it is still zero)
	Eigen::Block<Eigen::MatrixXd> getAC_block(int startRow, int startCol, int nRows, int nCols)
	{
		usedRows_ = std::max(usedRows_, startRow + nRows);
		usedCols_ = std::max(usedCols_, startCol + nCols);
		return AC_.block(startRow, startCol, nRows, nCols);
	}

	Eigen::Block<Eigen::MatrixXd> getAC_block(int nRows, int nCols)
	{
		usedRows_ = std::max(usedRows_, nRows);
		usedCols_ = std::max(usedCols_, nCols);
		return AC_.topLeftCorner(nRows, nCols);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getb_block(int startRow, int nRows)
	{
		return b_.segment(startRow, nRows);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getb_block(int nRows)
	{
		return b_.head(nRows);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getd_block(int startRow, int nRows)
	{
		return d_.segment(startRow, nRows);
	}

	Eigen::VectorBlock<Eigen::VectorXd> getd_block(int nRows)
	{
		return d_.head(nRows);
	}

	void computeLSQWeights(double& weights_, double dist_);

	void LSQParameters
	(
		int ni,
		const amrex::IntVect& cell1,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real const> const &U, /// cc vel with 2 comp
		const amrex::Real *prob_lo,
		const amrex::Real *dx
	);

	//! R1-1b: the geometry part of LSQParameters (x_, y_, z_, wi_ of stencil point ni), without the velocities
	void LSQGeometry
	(
		int ni,
		const amrex::IntVect& cell1,
		const amrex::IntVect& cell,
		const amrex::Real *prob_lo,
		const amrex::Real *dx
	);

	void computeWeightedAvg
	(
		InterceptData &idt,
		amrex::Array4<amrex::Real> const& U
	);

	//! ghost.singular_check = 1: the cut cell's fit after setInterfaceData, from the highest order the number of fluid
	//! cells allows, downwards until one can be solved (fitLadder.H)
	void fillGhostVelocityChecked
	(
		InterceptData &idt,
		amrex::Array4<amrex::Real> const& U,
		const amrex::Real &Mu,
		const amrex::Real* dx
	);

	//! The fits below report through `sing`: with ghost.singular_check = 1 a fit that its cells do not determine sets it
	//! and returns before it writes anything. Without the check nothing sets it, as in the original code
	bool unsolvable(double pivot, bool &sing)
	{
		fit_pivot_ = pivot;
		sing = !(pivot > fitladder::pivot_tol);
		return sing;
	}

	void shearFree_Vel_Fourth_Order
	(
		bool &sing,
		InterceptData &idata,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real &MU_0,
		const amrex::Real *deltax
	);

	void shearFree_Vel_Third_Order
	(
		bool &sing,
		InterceptData &idata,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real &MU_0,
		const amrex::Real *deltax
	);

	void shearFreeThirdOutputs
	(
		InterceptData &idata,
		amrex::Array4<amrex::Real> const &U,
		const Eigen::VectorXd &Sol,
		const amrex::Real &MU_0,
		const amrex::Real *deltax
	);

	void shearFree_Vel_Second_Order
	(
		bool &sing,
		InterceptData &idata,
		amrex::Array4<amrex::Real> const &U,
		const amrex::Real &MU_0,
		const amrex::Real *deltax
	);

	void LS_Fourth_Order
	(
		bool &sing,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const &U
	);

	void LS_Third_Order
	(
		bool &sing,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const &U,
		std::vector<double> *wts = nullptr,  //! optional: also compute the solution weights (A4)
		bool weightsOnly = false,            //! R1-1b: only the weights (U, U_, V_, W_ are not used)
		bool check = false                   //! ghost.singular_check, for a cut cell: report through sing
	);

	void LS_Second_Order
	(
		bool &sing,
		const amrex::IntVect& cell,
		amrex::Array4<amrex::Real> const &U,
		bool check = false                   //! as in LS_Third_Order
	);

	/************************************************************************/

	/****************************   data    *********************************/

		const double exp_ = 0.0;

		int PORDER;
		int stencilSize_;
		int LAYERS;

		int nConstraints_;
		int nInternal_;
		int nTotal_;

		Eigen::VectorXd x_, y_, z_, wi_, U_, V_, W_;

		Eigen::MatrixXd AC_;

		int usedRows_ = 0, usedCols_ = 0; //! extent of AC_ used since the last resetSystem()

		//! reduced 3rd-order velocity system (lsqReduce.H) and its switch (ghost.reduce_uv)
		Eigen::MatrixXd AR_;
		Eigen::VectorXd bR_;
		Eigen::HouseholderQR<Eigen::MatrixXd> qrV_;   //! QR of V of the last reduced fit (A4 weights)
		Eigen::MatrixXd Vw_;                          //! R1-3: weights of the reduced cut-cell fit (reused storage)
		int reduce_uv_ = 1;
		int fallback_avg_fix_ = 0;   //! ghost.fallback_avg_fix (see fallback_avg_)
		int singular_check_ = 0;     //! ghost.singular_check (see singularCheck)
		double fit_pivot_ = -1.0;    //! smallest relative pivot of the latest checked fit
		bool outer_deficient_ = false;
		int cut_fit_cache_ = 0, cut_fit_verify_ = 0;
		Eigen::VectorXd b_, d_;

	/************************************************************************/

}; /*End class ghostVelocity */

} /*End namespace mycode */

#endif
