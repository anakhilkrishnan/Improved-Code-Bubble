#ifndef _Sphere_H_
#define _Sphere_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Wed Dec 30 19:13:41 2020


************************************************************************/

#include <Interface.H>

namespace mycode
{

class Sphere : public Interface
{
// public members
public:

// constructor:
	Sphere(const amrexMesh &mesh, const std::string& name);

	// destructor:
	virtual ~Sphere();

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
	amrex::Real Lp, L0, radius;
	amrex::Vector<amrex::Real> vel;

/************************************************************************/

}; /*End class Sphere */

std::unique_ptr<Sphere> MakeSphere(const amrexMesh &, const std::string &);

} /*End namespace mycode */

#endif
