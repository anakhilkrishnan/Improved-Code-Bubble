#ifndef _LinearSolver_H_
#define _LinearSolver_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Wed Mar 31 19:27:22 2021

	Interface for hypre and petsc linear solvers.
	The matrix A , vectors x and b should be filled from application code,
	one row at a time.

************************************************************************/

// #include <amrexMesh.H>
#include <MLTraverseIndex.H>
#include <IJRowBuffer.H>
#include <DeviceRows.H>
#include <AMReX_MultiFab.H>
#include <CFMask.H>

namespace mycode
{

class LinearSolver
{
// public members
public:
	enum linear_solver_lib
	{
		HYPRE,
		PETSC
	};

	// destructor:
	virtual ~LinearSolver();

/**************************** functions *********************************/
	void define
	(
		MPI_Comm,
		amrex::Vector<amrex::Geometry> *geom,
		amrex::Vector<amrex::BoxArray> *grid,
		amrex::Vector<amrex::DistributionMapping> *dmap,
		amrex::Vector<CFMask> *cfmask,
		amrex::Vector<amrex::iMultiFab *> &mask,
		MLTraverseIndex *tri = nullptr
	);


	void define(
		MPI_Comm,
		amrex::Vector<amrex::Geometry> *geom,
		amrex::Vector<amrex::BoxArray> *grid,
		amrex::Vector<amrex::DistributionMapping> *dmap,
		amrex::Vector<CFMask> *cfmask,
		MLTraverseIndex *tri = nullptr);

	void solve(amrex::Vector<amrex::MultiFab*> &soln);

	void setVerbose(int v) { verbose = v; }
	void printSystem(bool b) { print_system = b; }
	void singularSystem(bool b) { is_singular_ = b; }

	//! set 1 row at a time
	virtual void set_A_Val(int *ncols, CellNumber *row_id, CellNumber *col_id, amrex::Real *values) = 0;
	//! set 1 row given as (col, value) pairs, in order
	virtual void set_A_Row(CellNumber row_id, const std::vector<std::pair<CellNumber, double>> &entries)
	{
		std::vector<CellNumber> cols;
		std::vector<amrex::Real> vals;
		cols.reserve(entries.size());
		vals.reserve(entries.size());
		for (const auto &e : entries)
		{
			cols.push_back(e.first);
			vals.push_back(e.second);
		}
		int ncols = static_cast<int>(entries.size());
		set_A_Val(&ncols, &row_id, cols.data(), vals.data());
	}
	virtual void set_x_Val(CellNumber *row_id, amrex::Real *values) = 0;
	virtual void set_b_Val(CellNumber *row_id, amrex::Real *values) = 0;
	virtual void assembleSystem() = 0;
	//! R1-8: a solver that takes its rows from an IJRowBuffer returns it; rows can then be built in place
	//! (docs/r1-8-amrex-hypre-guide.md). nullptr: use set_A_Val/set_A_Row, set_x_Val and set_b_Val.
	virtual IJRowBuffer *rowBuffer() { return nullptr; }
#ifdef AMREX_USE_GPU
	//! Round 3, GPU step 5: the rows in GPU memory (DeviceRows.H). nullptr if the solver does not support this
	virtual DeviceRows *deviceRows() { return nullptr; }
#endif

	CellNumber getSystemSize()
	{
		return tridx->getWorldSize();
	}
	
	int getNIterations() { return num_iterations; }
	amrex::Real getResidue() { return res; }

	//! the solution vector back into the cells (public: the CUDA compiler wants that of a function with a kernel in it)
	void getSolution(amrex::Vector<amrex::MultiFab*> &soln);

	/************************************************************************/

	// protected members
protected:
	/**************************** functions *********************************/

	virtual void getVecVal(void *x, int nrows, CellNumber *row_id, amrex::Real *values) = 0;
	//! the values of all n rows of this rank, in the order of their numbers (GPU build: device memory)
	virtual void getLocalValues(void *x, int n, amrex::Real *values) = 0;
	virtual void preAssembleSystem() = 0;
	virtual void solverSetupAndSolve() = 0;

	/************************************************************************/

	/****************************   data    *********************************/
	void *Mat_A = nullptr;
	void *Vec_x = nullptr;
	void *Vec_b = nullptr;

	amrex::Vector<amrex::Geometry> *geom_;
	amrex::Vector<amrex::BoxArray> *grids_;
	amrex::Vector<amrex::DistributionMapping> *dmap_;

	amrex::Vector< amrex::iMultiFab*> MaskPtr_;
	MLTraverseIndex* tridx;
	amrex::Vector<CFMask> *cfmask_;

	int nlevels;

	int max_iter = 100;
	double rel_tolerance = 1e-10;
	double abs_tolerance = 0.0;
	amrex::Real res;
	int num_iterations;

	MPI_Comm comm_ = MPI_COMM_NULL;
	int verbose = 0;
	bool print_system = false;
	linear_solver_lib ls_lib_;
	bool is_singular_ = false;

	/************************************************************************/

}; /*End class LinearSolver */

} /*End namespace mycode */

#endif
