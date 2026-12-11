#ifndef _ProfileCells_H_
#define _ProfileCells_H_

/************************************************************************

	Profiler regions inside per-cell functions (R1-3).

	The interface fits (ghostVelocity, ghostPressure, constraintLeastSquares,
	leastSquares) run once per cut cell or layer cell and pass: millions of
	calls per run. A TinyProfiler region costs about 1 microsecond per call,
	which was about 8 % of a single-rank run at test size. So the regions in
	these functions use INCFSI_CELL_PROFILE, which is empty unless
	INCFSI_PROFILE_CELLS is set to 1. For an analysis build, either change
	the 0 below to 1, or build with

	  make ... CXXFLAGS="-O3 -std=c++17 -g -Wall -DFMM_ORDER=3 -DINCFSI_PROFILE_CELLS=1"

	The regions around whole passes (FillInVelocityComponents()_cutcells,
	FillInGhostCLS(), FIVC_layer_work, ...) are in every build. The setting
	has no effect on results.

************************************************************************/

#include <AMReX_BLProfiler.H>

#ifndef INCFSI_PROFILE_CELLS
#define INCFSI_PROFILE_CELLS 0
#endif

#if INCFSI_PROFILE_CELLS
#define INCFSI_CELL_PROFILE(name) BL_PROFILE(name)
#else
#define INCFSI_CELL_PROFILE(name) ((void)0)
#endif

#endif
