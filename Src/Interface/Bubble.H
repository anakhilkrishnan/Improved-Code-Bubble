#ifndef _Bubble_H_
#define _Bubble_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Wed Dec 30 19:13:41 2020


************************************************************************/

#include <InterfaceAdvect.H>
#include <AMReX_iMultiFab.H>
#include <complex>

namespace mycode
{

struct SpHCoefficient 
{
    int l;                             // Degree
    int m;                             // Order
    std::complex<double> value;        // Complex coefficient

    SpHCoefficient(int degree, int order, std::complex<double> coeff)
        : l(degree), m(order), value(coeff) {}
};


class Bubble : public InterfaceAdvect
{
// public members
public:

// constructor:
	Bubble(const amrexMesh &mesh, const std::string& name);

	// destructor:
	virtual ~Bubble();

/**************************** functions *********************************/

	void PrescribeLevelSetMotion(const amrex::Real& t);

	void ComputeLevelSetMotion(const amrex::Real &t, const amrex::Real &dt, int RKStage);

	amrex::RealArray getOrigin();
	
	void ComputePsi();

	/************************************************************************/

	// private members
private:
	/**************************** functions *********************************/

	/************************************************************************/

	/****************************   data    *********************************/

	amrex::Real radius;
	bool perturb = false;
	
	bool use_spherical_harmonics = true;
	int sph_lmax;
	amrex::Real perturb_amp;
	amrex::Vector<SpHCoefficient> Clm;

	// if using direction cosines
	amrex::RealArray perturb_freq;

	/************************************************************************/

}; /*End class Bubble */

std::unique_ptr<Bubble> MakeBubble(const amrexMesh &, const std::string &);

} /*End namespace mycode */

#endif
