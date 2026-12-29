#ifndef _fitLadder_H_
#define _fitLadder_H_

/************************************************************************

	ghost.singular_check = 1: which fit a cut cell gets
	(docs/singular-fits.md)

	The value in a cut cell (velocity or pressure) comes from a
	polynomial fitted to the fluid cells around it. The more fluid cells
	there are, the higher the order that can be asked for:

	  fluid cells   first choice (order)              then
	  -----------   -------------------------------   ----------------
	  10 or more    the interface conditions exact,   order - 1, ..., 2,
	                order PORDER (3: quadratic)       average
	  6 to 9        plain least squares, 3            2, average
	  3 to 5        plain least squares, 2            average
	  0 to 2        average (order 1)

	Enough cells is not all: they must also lie well. If they all lie in
	two planes, say (a needle's tip, a thin film), no quadratic is fixed
	by them, and solving for one divides by zero or by rounding noise.
	Every fit therefore reports whether its cells determine it. If not, it
	has written nothing, and the next lower order is tried.

	How a fit knows: a QR factorization works through the columns of the
	matrix one by one. What is left of a column after the earlier ones are
	taken out is the diagonal entry of R. If that is a tiny part of the
	column (the relative pivot), the column depends on the others. On
	20,529 test cells the pivots of the fits that cannot be solved were
	all below 1.2e-12, and all others were above 2e-5. The limit lies between.

************************************************************************/

#include "EigenConfig.H"   //! Eigen, with its own threading off (Src/Header/EigenConfig.H)

#include <InterceptData.H>

#include <algorithm>
#include <cmath>

namespace mycode
{
namespace fitladder
{

//! a fit whose smallest relative pivot is not above this cannot be solved
constexpr double pivot_tol = 1.0e-8;

//! smallest |R(k,k)| / |column k of R| of an upper triangular factor (the entries below the diagonal are not read). The
//! columns of R have the lengths of the matrix's own columns, as Q only turns them. 0 for a zero column or a NaN
template <class Mat>
double smallestPivot(const Mat &R, int n)
{
	double s = 1.0;
	for (int k = 0; k < n; k++)
	{
		const double r = std::abs(R(k, k)) / R.col(k).head(k + 1).norm();
		if (!(r > 0.0)) return 0.0;
		s = std::min(s, r);
	}
	return s;
}

//! the order tried first for a cut cell with nfluid fluid cells in its stencil (table above); 1 is the average
inline int firstOrder(int nfluid, int porder)
{
	if (nfluid >= 10) return porder;
	if (nfluid >= 6) return 3;
	if (nfluid >= 3) return 2;
	return 1;
}

//! Tries fit(order, pivot) from the first choice downwards until one can be solved. Returns its order, or 1 if none
//! could: the caller then takes the average. Whether a fit can be solved depends only on where the cells and the
//! crossings lie, so the later passes of the same geometry go straight to the order found on the first pass (c.order).
template <class Fit>
int lowerUntilSolvable(CutFitChoice &c, int nfluid, int porder, Fit &&fit)
{
	if (c.order == 0)
	{
		c.nfluid = nfluid;
		c.first = c.order = firstOrder(nfluid, porder);
	}
	for (; c.order > 1; c.order--)
	{
		double pivot = -1.0;
		const bool solved = fit(c.order, pivot);
		if (c.pivot < 0.0) c.pivot = pivot;   //! of the first fit tried
		if (solved) break;
	}
	return c.order;
}

} // namespace fitladder
} // namespace mycode

#endif
