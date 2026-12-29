#ifndef _constraintLeastSquares_H_
#define _constraintLeastSquares_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Tue Jun 10 19:05:14 2025


************************************************************************/

#include <Eigen/Dense>
#include <vector>

namespace mycode
{

class constraintLeastSquares
{
// public members
public:
	// constructor:
	constraintLeastSquares(const Eigen::Ref<const Eigen::MatrixXd> &AC, int p);

	// destructor:
	~constraintLeastSquares();

	/**************************** functions *********************************/

	Eigen::MatrixXd &getQ1() { return Q1; }
	Eigen::MatrixXd &getR() { return R; }
	Eigen::MatrixXd &getQ2T() { return Q2T; }
	Eigen::MatrixXd &getQbar() { return Qbar; }
	Eigen::MatrixXd &getRbar() { return Rbar; }

	// get only a0
	// double getSolution(Eigen::VectorXd &b, Eigen::VectorXd &d);
	Eigen::VectorXd getSolutionVec(const Eigen::Ref<const Eigen::VectorXd> &b, const Eigen::Ref<const Eigen::VectorXd> &d);

	// get solution vector when vector d is zero but b is non-zero
	Eigen::VectorXd getSolutionVec_b(const Eigen::Ref<const Eigen::VectorXd> &b);

	// // get solution vector when vector b is zero but d is non zero
	Eigen::VectorXd getSolutionVec_d(const Eigen::Ref<const Eigen::VectorXd> &d);

	// assuming the incoming vector has size p_+ m_
	// the wts will be in order [p_, m_]
	void getWts(std::vector<double> &);


/************************************************************************/


// private members
private:
/**************************** functions *********************************/


/************************************************************************/


/****************************   data    *********************************/

	unsigned int mp_, n_, p_;
	unsigned int m_;

	//! QR decomposition

	Eigen::MatrixXd Q1, Q2T, R; // QR decomposition of AC
	Eigen::MatrixXd Qbar, Rbar; // QR decomposition of Q2T

	/************************************************************************/

}; /*End class constraintLeastSquares */

} /*End namespace mycode */

#endif
