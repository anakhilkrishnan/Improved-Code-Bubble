#include <ProfileCells.H>
#include "leastSquares.H"
#include <algorithm>
#include <cassert>

namespace mycode
{

leastSquares::leastSquares(const Eigen::Ref<const Eigen::MatrixXd> &A)
:
m(A.rows()),
n(A.cols())
{
    INCFSI_CELL_PROFILE("leastSquares::factor()");
    qr_A.compute(A);
}

leastSquares::~leastSquares()
{
}

Eigen::VectorXd leastSquares::getSolutionVec(const Eigen::Ref<const Eigen::VectorXd> &b)
{
    INCFSI_CELL_PROFILE("leastSquares::getSolutionVec()");
    return qr_A.solve(b);
}

// weights of x[0] = sum_i wts[i] * b_i (size m), in closed form (previously one full
// solve per unit vector). Mirrors ColPivHouseholderQR::solve: A P = Q R with rank r,
// x(perm(i)) = z(i) for i < r (0 otherwise), z = R_r^-1 (Q^T b)_r
//   => x[0] = z(i0) if perm(i0) == 0 with i0 < r, and  wts = Q [R_r^-T e_i0; 0]
void leastSquares::getWts(std::vector<double> &wts)
{
    INCFSI_CELL_PROFILE("leastSquares::getWts()");
    assert(wts.size() == m);

    const int r = qr_A.nonzeroPivots();
    const auto &perm = qr_A.colsPermutation().indices();
    int i0 = -1;
    for (int i = 0; i < r; i++)
    {
        if (perm(i) == 0) { i0 = i; break; }
    }
    if (i0 < 0)
    {
        std::fill(wts.begin(), wts.end(), 0.0);
        return;
    }

    Eigen::VectorXd e = Eigen::VectorXd::Zero(r);
    e(i0) = 1.0;
    Eigen::VectorXd v = Eigen::VectorXd::Zero(m);
    v.head(r) = qr_A.matrixQR().topLeftCorner(r, r).triangularView<Eigen::Upper>().transpose().solve(e);
    v.applyOnTheLeft(qr_A.householderQ().setLength(qr_A.nonzeroPivots()));
    for (unsigned int i = 0; i < m; i++)
    {
        wts[i] = v(i);
    }
}

void leastSquares::coeffWeights(int c, Eigen::VectorXd &w) const
{
    const int r = qr_A.nonzeroPivots();
    const auto &perm = qr_A.colsPermutation().indices();
    w = Eigen::VectorXd::Zero(m);
    int ic = -1;
    for (int i = 0; i < r; i++)
    {
        if (perm(i) == c) { ic = i; break; }
    }
    if (ic < 0) return;
    Eigen::VectorXd e = Eigen::VectorXd::Zero(r);
    e(ic) = 1.0;
    w.head(r) = qr_A.matrixQR().topLeftCorner(r, r).triangularView<Eigen::Upper>().transpose().solve(e);
    w.applyOnTheLeft(qr_A.householderQ().setLength(qr_A.nonzeroPivots()));
}

} /*End namespace mycode */

