#ifndef _CellNumber_H_
#define _CellNumber_H_

/************************************************************************

	The type of the global cell numbers of the pressure system: the rows
	and columns of its matrix, counted over all ranks and levels
	(MLTraverseIndex), and the size of the system
	(docs/64-bit-cell-numbers.md).

	It is hypre's own type for global numbers. hypre's default build has
	32 bits there, so a system can have at most 2,147,483,647 unknowns.
	Built with --enable-mixedint (or --enable-bigint) hypre has 64 bits,
	and this code follows by being compiled against that build: there is
	nothing to set here. MLTraverseIndex stops with a message if a system
	does not fit into the type.

	Counts on one rank (cells of a box, rows of a rank) stay int.

************************************************************************/

#include "HYPRE_utilities.h"

#include <AMReX_BaseFab.H>
#include <AMReX_FabArray.H>

namespace mycode
{

using CellNumber = HYPRE_BigInt;

//! one global number per cell: an iMultiFab whose integers are CellNumbers
using CellNumberFab = amrex::FabArray<amrex::BaseFab<CellNumber>>;

} // namespace mycode

#endif
