#ifndef _cutFitFactors_H_
#define _cutFitFactors_H_

/************************************************************************

	R1-3b: factorization cache of a cut-cell fit (ghost.cut_fit_cache = 2).

	The first pass after an interface move assembles and factors the fit, as
	without a cache. The factors are kept here, so every later pass of the
	same geometry repeats only the solve: it builds the right-hand side from
	the current data and runs the same solve on the same factors. The result
	of every pass is therefore the same, bit for bit, as with
	ghost.cut_fit_cache = 0, where every pass assembles and factors again
	(the factorization of the same matrix gives the same numbers).

	velocity (ghostVelocity::shearFree_Vel_Third_Order): the QR of the shared
	N x 10 Vandermonde matrix of the u/v reduction (if the reduction was used)
	and the constrained QR of the (reduced) system, p = 2 x intercepts rows.
	pressure (ghostPressure::CLS, 3rd order, Dirichlet): the constrained QR,
	p = intercepts rows.

	See docs/r1-3-cut-cell-fits.md, section 7.

************************************************************************/

#include "EigenConfig.H"   //! Eigen, with its own threading off (Src/Header/EigenConfig.H)
#include <constraintLeastSquares.H>

namespace mycode
{

struct CutFitFactors
{
	bool reduced = false;                         //! velocity: the u/v reduction was used (qrV valid)
	int N = 0;                                    //! stencil cells
	int p = 0;                                    //! constraint rows
	Eigen::HouseholderQR<Eigen::MatrixXd> qrV;    //! velocity: QR of the shared Vandermonde V
	constraintLeastSquares cls;                   //! constrained QR of the (reduced) system
};

} /*End namespace mycode */

#endif
