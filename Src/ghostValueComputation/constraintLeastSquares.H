#ifndef _constraintLeastSquares_H_
#define _constraintLeastSquares_H_


/************************************************************************

Author: Mahesh K Sawardekar
Date: Tue Jun 10 19:05:14 2025


************************************************************************/

#include <fitLadder.H>
#include "EigenConfig.H"   //! Eigen, with its own threading off (Src/Header/EigenConfig.H)
#include <vector>

namespace mycode
{

class constraintLeastSquares
{
// public members
public:
	/**
	 * min ||A x - b||  subject to  C x = d,  with AC = [A; C] (m + p rows, n cols).
	 * AC = Q R (Householder QR, Q kept implicitly as reflectors);
	 * Q = [Q1; Q2] (Q1: m x n, Q2: p x n);  Q2^T = Qbar Rbar.
	 * Only Q1^T b and the small Q2 are needed, so Q is never formed explicitly.
	 */
	constraintLeastSquares(const Eigen::Ref<const Eigen::MatrixXd> &AC, int p);

	// R1-3b: an empty object, factored later with compute() (kept in a CutFitFactors)
	constraintLeastSquares() = default;
	constraintLeastSquares(const constraintLeastSquares &) = default;
	constraintLeastSquares(constraintLeastSquares &&) = default;
	constraintLeastSquares &operator=(const constraintLeastSquares &) = default;
	constraintLeastSquares &operator=(constraintLeastSquares &&) = default;
	~constraintLeastSquares() = default;

	// the factorization the constructor does
	void compute(const Eigen::Ref<const Eigen::MatrixXd> &AC, int p);
	int p() const { return static_cast<int>(p_); }
	//! ghost.singular_check: smallest relative pivot (fitLadder.H) of the two triangular factors. R: do the cells and
	//! the conditions together determine every coefficient; Rbar: are the conditions independent of each other
	double smallestPivot() const
	{
		return std::min(fitladder::smallestPivot(R, static_cast<int>(n_)), fitladder::smallestPivot(Rbar, static_cast<int>(p_)));
	}
	//! compute() needs at least as many rows as unknowns, and no more conditions than unknowns
	static bool sizesFit(int mp, int n, int p) { return mp >= n && p <= n; }

	/**************************** functions *********************************/

	Eigen::MatrixXd &getR() { return R; }
	Eigen::MatrixXd &getQ2T() { return Q2T; }
	Eigen::MatrixXd &getQbar() { return Qbar; }
	Eigen::MatrixXd &getRbar() { return Rbar; }

	Eigen::VectorXd getSolutionVec(const Eigen::Ref<const Eigen::VectorXd> &b, const Eigen::Ref<const Eigen::VectorXd> &d) const;

	// get solution vector when vector d is zero but b is non-zero
	Eigen::VectorXd getSolutionVec_b(const Eigen::Ref<const Eigen::VectorXd> &b);

	// get solution vector when vector b is zero but d is non zero
	Eigen::VectorXd getSolutionVec_d(const Eigen::Ref<const Eigen::VectorXd> &d);

	// weights of x[0] = sum_i wts[i] * [d; b]_i  (size p_ + m_, order [p_, m_])
	void getWts(std::vector<double> &);

	// A5/A6: weights of the first nc solution coefficients,  x_c = Wd(:,c)^T d + Wb(:,c)^T b,
	// Wd: p x nc, Wb: m x nc (closed form as getWts, for nc columns at once)
	void coeffWeightsAll(int nc, Eigen::MatrixXd &Wd, Eigen::MatrixXd &Wb) const;

	// R1-3: the same weights without the copy of Wb: V (mp x nc) receives Q [G - Qbar K; 0], whose first m
	// rows are Wb; Wd is computed only if a matrix is given (the velocity fits do not use it)
	void coeffWeights(int nc, Eigen::MatrixXd *Wd, Eigen::MatrixXd &V) const;
	int m() const { return static_cast<int>(m_); }

	/************************************************************************/

// private members
private:
	//! Q1^T b, i.e. the first n entries of Q^T [b; 0]
	Eigen::VectorXd Q1Tb(const Eigen::Ref<const Eigen::VectorXd> &b) const;

	/****************************   data    *********************************/

	unsigned int mp_ = 0, n_ = 0, p_ = 0;
	unsigned int m_ = 0;

	Eigen::HouseholderQR<Eigen::MatrixXd> qr_ac_; // QR decomposition of AC
	Eigen::MatrixXd Q2T, R;                       // Q2^T (n x p), R (n x n)
	Eigen::MatrixXd Qbar, Rbar;                   // QR decomposition of Q2T

	/************************************************************************/

}; /*End class constraintLeastSquares */

} /*End namespace mycode */

#endif
