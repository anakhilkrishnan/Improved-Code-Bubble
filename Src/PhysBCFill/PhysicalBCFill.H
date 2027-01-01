#ifndef _PhysicalBCFill_H_
#define _PhysicalBCFill_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Sun Dec 12 14:23:25 2021

	The boundary conditions of one velocity component, as the fills between
	levels need them (Utility/amr_utility.cpp): their kinds on the six
	faces of the domain, and the boundary functions of main.cpp. The ghost
	cells are set by DomainGhostFill (DomainGhostFill.H), which until entry
	0062 was done here, cell by cell.

************************************************************************/

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <BoundaryTable.H>
#include <defs.H>

#include <map>

namespace mycode
{

class PhysicalBCFill
{
// public members
public:

// default constructor:
	PhysicalBCFill() = default;

	PhysicalBCFill(const amrex::IntVect &idx) : nodality(idx) {}

/**************************** functions *********************************/

	void setNodality(const amrex::IndexType &idx) { nodality = idx; }
	void setNodality(const amrex::IntVect &idx) { nodality = amrex::IndexType(idx); }

	void setBCArrays(const BCArray &a_lobc, const BCArray &a_hibc)
	{
		lobc = a_lobc;
		hibc = a_hibc;
	}

	void setBCFuncArray(const amrex::Array<BoundaryFunc, 2 * AMREX_SPACEDIM> &a_bcf)
	{
		bcf = a_bcf;
		tables.clear();   //! their values came from the old functions
	}

	const amrex::IndexType &ixType() const { return nodality; }
	const BCArray &loBC() const { return lobc; }
	const BCArray &hiBC() const { return hibc; }
	const amrex::Array<BoundaryFunc, 2 * AMREX_SPACEDIM> &funcs() const { return bcf; }

	//! the boundary functions' values for one set of boxes, kept between calls. One table per level and use (key): the
	//! boxes of a level, and the coarse boxes from which the next finer level is filled, take turns
	BoundaryTable &table(int key) const { return tables[key]; }

	/************************************************************************/

// private members
private:
	/****************************   data    *********************************/
	/// nodality
	amrex::IndexType nodality;

	/// BCs
	/// on low faces (left and bottom)
	BCArray lobc;
	BCArray hibc;

	/// Boundary condition function
	amrex::Array<BoundaryFunc, 2 * AMREX_SPACEDIM> bcf;

	mutable std::map<int, BoundaryTable> tables;

	/************************************************************************/

}; /*End class PhysicalBCFill */

} /*End namespace mycode */

#endif
