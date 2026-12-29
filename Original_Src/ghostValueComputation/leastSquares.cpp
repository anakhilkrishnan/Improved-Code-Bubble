#include "leastSquares.H"

namespace mycode
{

leastSquares::leastSquares(const Eigen::Ref<const Eigen::MatrixXd> &A)
:
m(A.rows()),
n(A.cols())
{
    qr_A.compute(A);
}

leastSquares::~leastSquares()
{
}

Eigen::VectorXd leastSquares::getSolutionVec(const Eigen::Ref<const Eigen::VectorXd> &b)
{
    return qr_A.solve(b);
}

// assuming the incoming vector has size m
void leastSquares::getWts(std::vector<double> &wts)
{
    assert(wts.size() == m);

    // for p constraint points => b = 0
    Eigen::VectorXd b(m);
    b.setZero();
    for (unsigned int i = 0; i < m; i++)
    {
        b.setZero();
        b(i) = 1.0;
        Eigen::VectorXd soln = getSolutionVec(b);
        wts[i] = soln[0];
    }
}

} /*End namespace mycode */

