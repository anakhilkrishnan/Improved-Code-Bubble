#ifndef _leastSquares_H_
#define _leastSquares_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Thu Jun 12 12:52:59 2025


************************************************************************/

#include <Eigen/Dense>
#include <vector>

namespace mycode
{

class leastSquares
{
// public members
public:

// default constructor:
	leastSquares(const Eigen::Ref<const Eigen::MatrixXd> &A);

	// destructor:
	~leastSquares();

/**************************** functions *********************************/
	Eigen::VectorXd getSolutionVec(const Eigen::Ref<const Eigen::VectorXd> &b);

	// assuming the incoming vector has size m
	void getWts(std::vector<double> &);

	/************************************************************************/

	// private members
private:
/**************************** functions *********************************/


/************************************************************************/


/****************************   data    *********************************/
	unsigned int m, n;

	Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr_A;

	/************************************************************************/

}; /*End class leastSquares */

} /*End namespace mycode */

#endif
