#ifndef _HypreIJ_H_
#define _HypreIJ_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Wed Mar 31 21:50:33 2021


************************************************************************/

#include <LinearSolver.H>
#include "HYPRE.h"
#include "_hypre_utilities.h"
#include "HYPRE_parcsr_ls.h"
#include "_hypre_parcsr_mv.h"
#include "HYPRE_krylov.h"

namespace mycode
{

class HypreIJ : public LinearSolver
{
// public members
public:
	enum solver
	{
		GMRES,
		AMG,
		PCG,
		PCG_AMG
	};

	HypreIJ(
		MPI_Comm,
		amrex::Vector<amrex::Geometry> *geom,
		amrex::Vector<amrex::BoxArray> *grid,
		amrex::Vector<amrex::DistributionMapping> *dmap,
		amrex::Vector<CFMask> *cfmask,
		amrex::Vector<amrex::iMultiFab *> &mask,
		MLTraverseIndex *tri = nullptr);

	HypreIJ(
		MPI_Comm,
		amrex::Vector<amrex::Geometry> *geom,
		amrex::Vector<amrex::BoxArray> *grid,
		amrex::Vector<amrex::DistributionMapping> *dmap,
		amrex::Vector<CFMask> *cfmask,
		MLTraverseIndex *tri = nullptr);

	// constructor:
	// HypreIJ(MPI_Comm, 
	// 		const amrex::Geometry *geom,
	// 		const amrex::BoxArray *grid,
	// 		const amrex::DistributionMapping *dmap, 
	// 		amrex::iMultiFab *mask = nullptr, 
	// 		MLTraverseIndex *tri = nullptr);

	// destructor:
	virtual ~HypreIJ();

	/**************************** functions *********************************/

	//! set 1 row at a time: set_A_Val (or set_A_Row), then set_x_Val, then set_b_Val, which ends the row.
	//! The rows go into the same buffer as rows built in place (rowBuffer()) and reach HYPRE in one call
	//! in assembleSystem().
	virtual void set_A_Val(int *ncols, CellNumber *row_id, CellNumber *col_id, amrex::Real *values);
	virtual void set_A_Row(CellNumber row_id, const std::vector<std::pair<CellNumber, double>> &entries);
	virtual void set_x_Val(CellNumber *row_id, amrex::Real *values);
	virtual void set_b_Val(CellNumber *row_id, amrex::Real *values);
	virtual void assembleSystem();
	//! R1-8: this rank's rows, to be built in place (docs/r1-8-amrex-hypre-guide.md)
	virtual IJRowBuffer *rowBuffer() override { return &rows_; }
#ifdef AMREX_USE_GPU
	//! GPU builds: the same in GPU memory (DeviceRows.H). MLPoisson uses this one; rows_ then stays empty
	virtual DeviceRows *deviceRows() override { return &device_rows_; }
#endif

	void setSolver(solver sid) { ls_solver_ = sid; }

	//! F3: AMG reuse requires the fixed numbering; MLPoisson switches it off otherwise
	void setAMGReuse(bool on) { amg_reuse_ = on ? amg_reuse_ : 0; }

	/************************************************************************/

	// protected members
protected:
/**************************** functions *********************************/
	virtual void getVecVal(void *x, int nrows, CellNumber *row_id, amrex::Real *values);
	virtual void getLocalValues(void *x, int n, amrex::Real *values);
	virtual void preAssembleSystem();
	virtual void solverSetupAndSolve();

	void AMGSolver();
	void GMRESSolver();
	void PCGSolver(bool preconditioner = false);

	void BoomerAMGPreconditioner();

	void init();

	/************************************************************************/

	/****************************   data    *********************************/

	HYPRE_IJMatrix HYPREMat_A = NULL;
	HYPRE_IJVector HYPREVec_b = NULL;
	HYPRE_IJVector HYPREVec_x = NULL;
	HYPRE_Solver HYPREsolver = NULL;
	HYPRE_Solver HYPREprecond = NULL;

	HYPRE_ParCSRMatrix par_A = NULL;
	HYPRE_ParVector par_b = NULL;
	HYPRE_ParVector par_x = NULL;
	solver ls_solver_;

	//! AMG PARAMETERS
	int bamg_smoother = 6;	 // symm GS hybrid
	int bamg_coarsening = 6; // Falgout
	int bamg_interp = 0;	 // classical modified
	amrex::Real strong_threshold = 0.25;

	//! AMG setup reuse across solves (hypre.amg_reuse, hypre.amg_reuse_max, hypre.amg_reuse_extra_its)
	//! default on since 2026-10-06 (verified: 40 steps np1 and 200 steps np4 within 1.6e-11 of the
	//! original); hypre.amg_reuse = 0 restores the original per-solve setup
	int amg_reuse_ = 1;
	int amg_reuse_max_ = 8;
	int amg_reuse_extra_its_ = 3;
	bool amgCacheValid() const;

	//! R1-8: this rank's matrix rows and vector entries, in the order they were set, in HYPRE's IJ layout
	IJRowBuffer rows_;
#ifdef AMREX_USE_GPU
	DeviceRows device_rows_;
#endif
	amrex::Real pending_x_ = 0.0;   //! set_x_Val of the row begun by set_A_Val, until set_b_Val ends it

	/************************************************************************/

}; /*End class HypreIJ */

} /*End namespace mycode */

#endif
