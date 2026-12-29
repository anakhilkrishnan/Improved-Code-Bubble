#ifndef _Viscosity_H_
#define _Viscosity_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Sun Mar 21 21:25:55 2021

	* compute variable viscosity
	* created a class so different models can also be added in future

************************************************************************/

namespace mycode
{

class Viscosity
{
// public members
public:

// default constructor:
	Viscosity();

// destructor:
	~Viscosity();

	/**************************** functions *********************************/

	double MU() { return Mu_; }
	double MUMax() { return Mu_max; }
	double MUMin() { return Mu_min; }
	void setMuMin(const double &m) { Mu_min = m; }
	void setMuMax(const double &m) { Mu_max = m; }
	double GetViscosity(const double &S11, const double &S12, const double &S22);
	double GetViscosity(const double &);
	double ComputeGammaDot(const double &S11, const double &S12, const double &S22);

	/************************************************************************/

	// private members
private:
	/**************************** functions *********************************/


	/************************************************************************/


	/****************************   data    *********************************/
	
	double Mu_;
	double Mu_min, Mu_max;
	double lambda;
	double N;

	/************************************************************************/

}; /*End class Viscosity */

} /*End namespace mycode */

#endif
