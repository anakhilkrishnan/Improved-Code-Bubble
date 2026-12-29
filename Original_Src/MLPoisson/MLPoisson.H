#ifndef _MLPoisson_H_
#define _MLPoisson_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Fri Jan 22 10:58:21 2021

	* Multi-Level poisson solver
	* If the level is not coarsest level then the solution_
	* should be initialised by interpolating from coarse data
	* including ghost cells at c/f bndry

************************************************************************/

#include <AMReX_MultiFab.H>
#include <AMReX_LO_BCTYPES.H>

#include <Stencil.H>
#include <Interface.H>
#include <InterceptData.H>
#include <defs.H>
#include <LinearSolver.H>

namespace mycode
{

class MLPoisson
{
// public members
public:

	// constructor:
	MLPoisson(MPI_Comm comm,
			  amrex::Vector<amrex::Geometry> *geom,
			  amrex::Vector<amrex::BoxArray> *grid,
			  amrex::Vector<amrex::DistributionMapping> *dmap,
			  amrex::Vector<std::vector<std::unique_ptr<Interface>>>* IF = nullptr);

	// destructor:
	~MLPoisson();

	/**************************** functions *********************************/
	
	/// set boundary conditions on outer domain
	void setBCs(const BCArray &lbc, const BCArray &hbc)
	{
		lobc = lbc;
		hibc = hbc;
	}

	/// set boundary condition on EB
	void setIntBCs(const std::vector<amrex::LinOpBCType> &bc) { intbc = bc; }

	/// set function to define interface boundary values
	void setIntBoundaryFunc(IntBoundaryFunc f) { int_boundary_fun = f; }

	void setBoundaryFunc(BoundaryFunc f);
	void setBoundaryFunc(int i, BoundaryFunc f);

	void setRhs(amrex::Vector<amrex::MultiFab*> mf) { rhs_ = mf; }

	void setSoln(amrex::Vector<amrex::MultiFab*> mf) { soln_ = mf; }

	void setMask(amrex::Vector<amrex::iMultiFab*> mask) { mask_ = mask; }

	void solve(amrex::Real Time);

	void fillBoundaryFine();

	int getSystemSize() { return global_sys_size; }

	int getSystemSize(int lev) { return sys_size_lev[lev]; }
	
	amrex::Real getResidue() { return residue_; }
	
	int getNIterations() { return num_iterations; }

	/************************************************************************/

	// private members
private:
	/**************************** functions *********************************/

	void addGhostContro
	(
		const amrex::IntVect &gcell,			/// the cut cell
		Stencil &st,							/// st to which wts need to be added
		amrex::Array4<int const> const &cellid, /// the traverse index data
		const amrex::Real &fact,				/// scale factor
		const InterceptData &icpt,				/// intercept data @ cut cell (to get computed wts)
		amrex::Array4<int const> const &mask,	/// PMask
		const amrex::BoxArray& ba
	);

    /**
	 *  get the wts for coarse cells using quadratic interpolation
	 *  when on fine level and nbr is on coarse level
	 */
    amrex::Vector<amrex::FArrayBox> getCoarseWts
    (
        int flevel,
        int clevel,
        int dir,
        const amrex::IntVect &gcell, // fine ghost cell
        const amrex::BoxArray &fgrid,
        const amrex::Box &fdomain
    );

    /**
	 *  get the coefficients when on fine level and nbr is on corser level  
	 * 
	 */
    mycode::Stencil getGhostStencil
    (
        int flevel,
        int clevel,
        int dir,
        int side,                    // lo or hi (i.e. 0 => cell P is at lo face, 1 => at hi face) .. side of fine grid
        const amrex::IntVect &gcell, // fine ghost cell
        const amrex::BoxArray &fgrid,
        const amrex::Box &fdomain, // to check if at domain bndry fine
        amrex::Array4<int const> const &cell_id_f,    // fine cellid
        amrex::Array4<int const> const &cell_id_c    // coarse cellid
    );

	/************************************************************************/

	/****************************   data    *********************************/
	MPI_Comm comm_;
	amrex::Vector<amrex::Geometry> *geom_;
	amrex::Vector<amrex::BoxArray> *grid_;
	amrex::Vector<amrex::DistributionMapping> *dmap_;

	/// Collection of interfaces in application
	amrex::Vector<std::vector<std::unique_ptr<Interface>>> *interfaces;

	/// rhs which is set by application code
	amrex::Vector<amrex::MultiFab*> rhs_;

	/// solution initialised by application code
	/// after solving Ax = b, x values are stored in soln_
	amrex::Vector<amrex::MultiFab*> soln_;

	/// mask to identify regular, ghost and covered cells
	amrex::Vector<amrex::iMultiFab*> mask_;

	BCArray lobc;
	BCArray hibc;
	std::vector<amrex::LinOpBCType> intbc;

	IntBoundaryFunc int_boundary_fun;
	amrex::Array<BoundaryFunc, 2*AMREX_SPACEDIM> boundary_funcs;

	/// soln parms
	amrex::Real abs_tol_;
	amrex::Real rel_tol_;
	int maxIter_;

	int stencil_ = 4;
	bool singular_ = false;
	int global_sys_size;
	amrex::Vector<int> sys_size_lev;
	amrex::Real residue_;
	int num_iterations;

	bool hypre_inputs_check = false;

	std::unique_ptr<LinearSolver> solver;
	LinearSolver::linear_solver_lib solver_lib;

	/************************************************************************/

}; /*End class MLPoisson */

} /*End namespace mycode */

#endif
