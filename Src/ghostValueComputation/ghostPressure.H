#ifndef _ghostPressure_H_
#define _ghostPressure_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Tue Jun 10 15:54:24 2025

	* Compute the ghost values for pressure


************************************************************************/

#include <vector>
#include <InterceptData.H>
#include <cutFitFactors.H>
#include <fitLadder.H>

#include <AMReX_MultiFab.H>
#include <AMReX_LO_BCTYPES.H>

#include "EigenConfig.H"   //! Eigen, with its own threading off (Src/Header/EigenConfig.H)

#include <leastSquares.H>
#include <constraintLeastSquares.H>
// #include <constraintLeastSquaresNullSpace.H>

namespace mycode
{

class ghostPressure
{
// public members
public:

// default constructor:
	ghostPressure();

// destructor:
	~ghostPressure();

/**************************** functions *********************************/

	int getNTotal() { return nTotal; }
	int getNConstraints() { return nConstraints; }

	void setInterfaceBCType(const amrex::LinOpBCType& bc)
	{
		IF_bc = bc;
	}
	amrex::LinOpBCType interfaceBCType() const { return IF_bc; }

	void setInterfaceData
	(
		InterceptData& idt,
		amrex::Array4<int const> const &pmask,
		amrex::Array4<amrex::Real> const &P,
		amrex::BoxArray &grid,
		const amrex::Real* dx,
		const amrex::Real* prob_lo,
		const amrex::Box &vbx = amrex::Box(),	/// optional: a box of grid (cheap containment test first)
		const amrex::Array4<int const> *cover = nullptr	/// optional: 1 where grid covers the cell (replaces the containment test)
	);

	void setP_i(int i, const amrex::Real& val)
	{
		P_[i] = val;
	}

	void fillGhostAndComputeWeights
	(
		amrex::Array4<amrex::Real> const &P,
		InterceptData& idt
	);

	/************************************************************************/

// private members
	//! cut-cell fit cache (ghost.cut_fit_cache): 0 none, 1 weights (A5, InterceptData::p_fit_w),
	//! 2 factors (R1-3b, InterceptData::p_fac; every pass bit-identical to 0)
	void setCutFitCache(int on, int verify) { cut_fit_cache_ = on; cut_fit_verify_ = verify; }
	int cutFitCache() const { return cut_fit_cache_; }     //! Round 3: for the per-thread copies (incFSI::prepareFitThreads)
	int cutFitVerify() const { return cut_fit_verify_; }
	//! R1-3b: solution of the stored pressure fit for rhs = [interface P; stencil P] (as cachedFitRhs builds it), with
	//! the solve of the first pass (constraintLeastSquares::getSolutionVec(b = stencil part, d = interface part))
	static Eigen::VectorXd solveCutFitFactors(const CutFitFactors &f, const Eigen::Ref<const Eigen::VectorXd> &rhs);
	//! right-hand side [interface P; stencil P] of the cached CLS fit of idt, as CLS uses it (ghost.cut_fit_remote)
	void cachedFitRhs(InterceptData &idt, amrex::Array4<int const> const &pmask, amrex::Array4<amrex::Real> const &P,
	                  amrex::BoxArray &grid, const amrex::Real *dx, const amrex::Real *prob_lo, const amrex::Box &vbx,
	                  const amrex::Array4<int const> *cover, Eigen::VectorXd &rhs);
	long cut_fit_cached_ = 0, cut_fit_computed_ = 0;   //! counters (reset by the caller)
	double cut_fit_verify_max_ = 0.0;                 //! verify mode: max |cached - direct| (P and P_comp)
	long fallback_avg_ = 0;   //! Round 3: fits that fell back to computeWeightedAvg (see ghostVelocity::fallback_avg_)

private:
/**************************** functions *********************************/

	void computeLSQWeights(double &weights, double dist);

	void LSQParameters
	(
		int ni,
		amrex::IntVect iv1,
		amrex::IntVect cell,
		const amrex::Real *prob_lo,
		const amrex::Real *dx
	);

	void computeWeightedAvg
	(
		amrex::Array4<amrex::Real> const& P,
		InterceptData &idata
	);

	//! ghost.singular_check = 1: the cut cell's fit after setInterfaceData, from the highest order the number of fluid
	//! cells allows, downwards until one can be solved (fitLadder.H)
	void fillGhostAndComputeWeightsChecked
	(
		amrex::Array4<amrex::Real> const& P,
		InterceptData &idata
	);

	//! with ghost.singular_check = 1 a fit that its cells do not determine sets `sing` and returns before it writes
	//! anything (see ghostVelocity::unsolvable)
	bool unsolvable(double pivot, bool &sing)
	{
		fit_pivot_ = pivot;
		sing = !(pivot > fitladder::pivot_tol);
		return sing;
	}

	void computePInterface
	(
		const Eigen::VectorXd& soln,
		InterceptData &idata,
		int order
	);

	void setupSystem_LS(int order);
	void setupSystem_CLS(int order);

	void LS
	(
		bool& sing,
		int order, 
		amrex::Array4<amrex::Real> const &P, 
		InterceptData &idata
	);

	void CLS
	(
		bool& sing,
		int order, 
		amrex::Array4<amrex::Real> const &P, 
		InterceptData &idata
	);

	/************************************************************************/

	/****************************   data    *********************************/

	const double exp_ = 0.0;

	amrex::LinOpBCType IF_bc;
	int fallback_avg_fix_ = 0;   //! ghost.fallback_avg_fix (see ghostVelocity::fallback_avg_)
	int singular_check_ = 0;     //! ghost.singular_check (see ghostVelocity::singularCheck)
	double fit_pivot_ = -1.0;    //! smallest relative pivot of the latest checked fit
	int cut_fit_cache_ = 0, cut_fit_verify_ = 0;

	// order of accuracy of the polynomial expansion of variable (Pressure)
	int PORDER;
	int stencilSize;

	// max possible evaluation points (max cells in stencil + 6 faces)
	int nMax;

	// evaluation location, least sqr weights(if any for weighted least sqr)
	// pressure values at the evaluation points
	Eigen::VectorXd x_, y_, z_, wi_, P_;

	// number of intersection points at which constrains will be applied
	// i.e. number of constraint equations
	int nConstraints;

	// total number of equations
	int nTotal;

	Eigen::MatrixXd AC;
	Eigen::VectorXd b, d;

	/************************************************************************/

}; /*End class ghostPressure */

} /*End namespace mycode */

#endif
