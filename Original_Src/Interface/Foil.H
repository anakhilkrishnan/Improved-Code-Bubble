#ifndef _Foil_H_
#define _Foil_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Wed Dec 30 19:13:41 2020


************************************************************************/

#include <Interface.H>

namespace mycode
{

class Foil : public Interface
{
// public members
public:

// constructor:
	Foil(const amrexMesh &, const std::string &);

	// destructor:
	virtual ~Foil();

	/**************************** functions *********************************/

	void PrescribeLevelSetMotion(const amrex::Real& t);

	void ComputeLevelSetMotion(const amrex::Real &t, const amrex::Real &dt, int RKStage);

	amrex::RealArray getOrigin();
	
	void ComputePsi();

	//! functions for advected levelset
	void TubeIdentification();
	void TubeAdvectLevelSet(const amrex::MultiFab &u, const amrex::MultiFab &v, const amrex::MultiFab &w, const amrex::Real &dt);
	/************************************************************************/

	// private members
private:

/**************************** functions *********************************/

/************************************************************************/

/****************************   data    *********************************/
	amrex::Real N_Shape_1, N_Shape_2;
	amrex::Real Lp, L0, Len_foil, PreFactor;
	amrex::Real Phase;
	amrex::Real rhoArea;

/************************************************************************/

}; /*End class Foil */

std::unique_ptr<Foil> MakeFoil(const amrexMesh &, const std::string &);

} /*End namespace mycode */

#endif
