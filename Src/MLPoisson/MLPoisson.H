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
#include <IJRowBuffer.H>

#include <map>

namespace mycode
{

struct CutFits;        //! ghostValueComputation/FitStore.H
struct FaceStencils;   //! SpecialRows.H
class BoundaryTable;   //! PhysBCFill/BoundaryTable.H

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

	//! the cut cells' fits in flat arrays (incFSI::cut_fits_), for the kernels that make the matrix rows (GPU builds)
	void setCutFits(std::vector<std::vector<CutFits>> *f) { cut_fits_ = f; }

#ifdef AMREX_USE_GPU
	//! the special rows as kernels (SpecialRows.H); public, as the CUDA compiler wants it
	bool cutFitsForKernels(std::vector<std::vector<CutFits *>> &lists);
	void weightsToHost();
	bool specialRowsByKernels(DeviceRows &rb, std::vector<std::vector<RowKind>> const &kinds,
	                          std::vector<amrex::GpuArray<amrex::Real, 7>> const &coeff, std::vector<FaceStencils> const &faces,
	                          std::vector<BoundaryTable> &bvalues, std::vector<std::vector<CutFits *>> const &cuts,
	                          amrex::Real Time, int &n_pinned);
	void directWeights(CutFits &F);
	void compareRows(DeviceRows &a, DeviceRows &b);
#endif

	void fillBoundaryFine();

	CellNumber getSystemSize() { return global_sys_size; }

	CellNumber getSystemSize(int lev) { return sys_size_lev[lev]; }
	
	amrex::Real getResidue() { return residue_; }
	
	int getNIterations() { return num_iterations; }

	/************************************************************************/

	// private members
private:
	//! coarsened (by 2) copy of a fine-level BoxArray, built once per MLPoisson object
	//! (previously rebuilt inside getCoarseWts for every coarse/fine ghost cell)
	const amrex::BoxArray &coarsenedGrid(const amrex::BoxArray &fgrid);
	std::map<const amrex::BoxArray *, amrex::BoxArray> coarsened_grid_cache_;

	/**************************** functions *********************************/

	void addGhostContro
	(
		const amrex::IntVect &gcell,			/// the cut cell
		IJRowBuffer &row,						/// the row to which the weights are added (R1-8)
		amrex::Real &source,					/// the row's right-hand side
		amrex::Array4<CellNumber const> const &cellid, /// the traverse index data
		const amrex::Real &fact,				/// scale factor
		const InterceptData &icpt,				/// intercept data @ cut cell (to get computed wts)
		amrex::Array4<int const> const &mask,	/// PMask
		const amrex::BoxArray& ba,
		const amrex::Box& vbx,					/// valid box of the current fab (vbx is in ba)
		const amrex::Array4<int const> *cover	/// 1 where ba covers the cell, over vbx grown by stencil_ + 1 (nullptr: use ba.contains)
	);

public:
    //! the coarse cells and weights of the quadratic at one c/f ghost cell (defined in MLPoisson.cpp)
    struct CoarseWts;
private:
    /**
	 *  get the wts for coarse cells using quadratic interpolation
	 *  when on fine level and nbr is on coarse level
	 */
    //! cached (per fine level, valid while the fine BoxArray is unchanged). Any number of threads may call it at once,
    //! between prepareCoarseWts and keepNewCoarseWts: weights that the cache lacks go into a list of the thread's own
    const CoarseWts &getCoarseWts
    (
        int flevel,
        int clevel,
        int dir,
        const amrex::IntVect &gcell, // fine ghost cell
        const amrex::BoxArray &fgrid,
        const amrex::Box &fdomain
    );
    //! before the first getCoarseWts of a solve, on one thread: the caches of this solve's grids are there
    void prepareCoarseWts();
    //! after a loop that called getCoarseWts: the threads' new weights join the cache
    void keepNewCoarseWts();
    //! the actual computation (called once per ghost cell and grid)
    CoarseWts computeCoarseWts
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
public:
    //! R1-8: one c/f ghost cell filled by fillBoundaryFine (defined in MLPoisson.cpp)
    struct FbfCell;
private:
    //! R1-8: the c/f ghost cells of fine level ilev that fillBoundaryFine fills, box after box; kept until the next regrid
    const amrex::Gpu::DeviceVector<FbfCell> &fbfCells(int ilev, const amrex::Box &domain);

    mycode::Stencil getGhostStencil
    (
        int flevel,
        int clevel,
        int dir,
        int side,                    // lo or hi (i.e. 0 => cell P is at lo face, 1 => at hi face) .. side of fine grid
        const amrex::IntVect &gcell, // fine ghost cell
        const amrex::BoxArray &fgrid,
        const amrex::Box &fdomain, // to check if at domain bndry fine
        amrex::Array4<CellNumber const> const &cell_id_f,    // fine cellid
        amrex::Array4<CellNumber const> const &cell_id_c    // coarse cellid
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
	std::vector<std::vector<CutFits>> *cut_fits_ = nullptr;
	bool singular_ = false;

	//! singular systems: pin P = 0 in the cell containing this point (LinearSolver.pin_point = x y z)
	//! instead of global row 0; required to keep the fixed numbering (AMG reuse) for singular systems
	bool has_pin_point_ = false;
	amrex::RealArray pin_point_;
	int pin_lev_ = -1;
	amrex::IntVect pin_iv_;
	CellNumber global_sys_size;
	amrex::Vector<CellNumber> sys_size_lev;
	amrex::Real residue_;
	int num_iterations;

	bool hypre_inputs_check = false;

	std::unique_ptr<LinearSolver> solver;
	LinearSolver::linear_solver_lib solver_lib;

	/************************************************************************/

}; /*End class MLPoisson */

} /*End namespace mycode */

#endif
