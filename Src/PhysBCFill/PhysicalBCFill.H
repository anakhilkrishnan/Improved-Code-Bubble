#ifndef _PhysicalBCFill_H_
#define _PhysicalBCFill_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Sun Dec 12 14:23:25 2021


************************************************************************/

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_PhysBCFunct.H>

#include <defs.H>

namespace mycode
{

class PhysicalBCFill
{
// public members
public:

// default constructor:
	PhysicalBCFill();

	PhysicalBCFill(const amrex::IntVect &idx);

	// destructor:
	~PhysicalBCFill();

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
	}

/************************************************************************/


/**************************** operators *********************************/

    //! a CPU function: it calls the boundary functions of main.cpp (HostBndryFuncFab.H)
	void operator()(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &f,
					const int /*dcomp*/, const int /*numcomp*/,
					amrex::GeometryData const &geom, const amrex::Real Time,
					const amrex::BCRec *bcr, const int bcomp,
					const int /*orig_comp*/) const
	{
		if (nodality.cellCentered())
		{
			cc_fill(iv, f, geom, Time);
		}
		else if (nodality.nodeCentered(0))
		{
			xnd_fill(iv, f, geom, Time);
		}
		else if (nodality.nodeCentered(1))
		{
			ynd_fill(iv, f, geom, Time);
		}
		else if (nodality.nodeCentered(2))
		{
			znd_fill(iv, f, geom, Time);
		}
	}

	/************************************************************************/

// private members
private:
/**************************** functions *********************************/
	void cc_fill
	(
		const amrex::IntVect &iv, 
		amrex::Array4<amrex::Real> const &f,
		amrex::GeometryData const &geom, 
		const amrex::Real Time
	) const;

	void xnd_fill
	(
		const amrex::IntVect &iv, 
		amrex::Array4<amrex::Real> const &f,
		amrex::GeometryData const &geom, 
		const amrex::Real Time
	) const;

	void ynd_fill
	(
		const amrex::IntVect &iv, 
		amrex::Array4<amrex::Real> const &f,
		amrex::GeometryData const &geom, 
		const amrex::Real Time
	) const;

	void znd_fill
	(
		const amrex::IntVect &iv, 
		amrex::Array4<amrex::Real> const &f,
		amrex::GeometryData const &geom, 
		const amrex::Real Time
	) const;

	/************************************************************************/

	/****************************   data    *********************************/
	/// nodality
	amrex::IndexType nodality;

	/// BCs
	/// on low faces (left and bottom)
	BCArray lobc;
	BCArray hibc;

	/// Boundary condition function
	amrex::Array<BoundaryFunc, 2 * AMREX_SPACEDIM> bcf;

	/************************************************************************/

}; /*End class PhysicalBCFill */

} /*End namespace mycode */

#endif
