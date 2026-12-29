#include "constraintLeastSquares.H"
#include <iostream>

namespace mycode
{

constraintLeastSquares::constraintLeastSquares
(
    const Eigen::Ref<const Eigen::MatrixXd>& AC, 
    int p
)
:
mp_(AC.rows()),
n_(AC.cols()),
p_(p)
{
    m_ = mp_ - p_;

    // QR decomposition of AC matrix

    Eigen::HouseholderQR<Eigen::MatrixXd> qr_ac(AC);
    Eigen::MatrixXd Q = qr_ac.householderQ() * Eigen::MatrixXd::Identity(mp_, n_);

    // Extract the n x n upper triangular matrix R from the QR decomposition.
    R = qr_ac.matrixQR().topRows(n_).triangularView<Eigen::Upper>();

    // Extract Q1 (m x n) and transpose of Q2 (p x n) from Q
    Q1 = Q.topRows(m_);
    Q2T = Q.bottomRows(p_).transpose();

    // QR decomposition of Q2T
    Eigen::HouseholderQR<Eigen::MatrixXd> qr_Q2T(Q2T);

    Qbar = qr_Q2T.householderQ() * Eigen::MatrixXd::Identity(n_, p_);
    Rbar = qr_Q2T.matrixQR().topRows(p).triangularView<Eigen::Upper>();
}

constraintLeastSquares::~constraintLeastSquares()
{
}

Eigen::VectorXd constraintLeastSquares::getSolutionVec
(
    const Eigen::Ref<const Eigen::VectorXd> &b,
    const Eigen::Ref<const Eigen::VectorXd> &d
)
{
    // step 1 : u = RbarT^-1 * d
    Eigen::VectorXd u = Rbar.transpose().triangularView<Eigen::Lower>().solve(d);

    // step 2: Q1.T() * b;
    Eigen::VectorXd q1Tb = Q1.transpose() * b;

    // step 3: rhs of --> Rbar w = 2.0 * ( Qbar.T() * q1Tb - u)
    Eigen::VectorXd rhs = Qbar.transpose() * q1Tb - u;

    // step 4: w = Rbar^-1 * rhs
    Eigen::VectorXd w = Rbar.triangularView<Eigen::Upper>().solve(rhs);   // w is actually 0.5 * w

    // step 5: rhs of --> R x = Q1.T() * b - 0.5 * Q2.T() * w
    Eigen::VectorXd rhs1 = q1Tb - Q2T * w;

    // step 6: x = R^-1 * rhs1
    Eigen::VectorXd soln = R.triangularView<Eigen::Upper>().solve(rhs1);

    return soln;
}

// solution vector when d is zero but b is non-zero
Eigen::VectorXd constraintLeastSquares::getSolutionVec_b
(
    const Eigen::Ref<const Eigen::VectorXd> &b
)
{
    // step 1 : u = RbarT^-1 * d
    // Eigen::VectorXd u = Rbar.transpose().triangularView<Eigen::Lower>().solve(d);

    // step 2: Q1.T() * b;
    Eigen::VectorXd q1Tb = Q1.transpose() * b;

    // step 3: rhs of --> Rbar w = 2.0 * ( Qbar.T() * q1Tb - u)
    Eigen::VectorXd rhs = Qbar.transpose() * q1Tb;

    // step 4: w = Rbat^-1 * rhs
    Eigen::VectorXd w = Rbar.triangularView<Eigen::Upper>().solve(rhs);   // w is actually 0.5 * w

    // step 5: rhs of --> R x = Q1.T() * b - 0.5 * Q2.T() * w
    Eigen::VectorXd rhs1 = q1Tb - Q2T * w;

    // step 6: x = R^-1 * rhs1
    Eigen::VectorXd soln = R.triangularView<Eigen::Upper>().solve(rhs1);

    return soln;
}

// soln vector when b is zero and d non-zero
Eigen::VectorXd constraintLeastSquares::getSolutionVec_d
(
    const Eigen::Ref<const Eigen::VectorXd> &d
)
{
    // step 1 : u = RbarT^-1 * d
    Eigen::VectorXd u = Rbar.transpose().triangularView<Eigen::Lower>().solve(d);

    // step 2: Q1.T() * b;
    // Eigen::VectorXd q1Tb = Q1.transpose() * b;

    // step 3: rhs of --> Rbar w = 2.0 * ( Qbar.T() * q1Tb - u)
    // Eigen::VectorXd rhs = Qbar.transpose() * q1Tb - u;
    Eigen::VectorXd rhs = - u;

    // step 4: w = Rbat^-1 * rhs
    Eigen::VectorXd w = Rbar.triangularView<Eigen::Upper>().solve(rhs);   // w is actually 0.5 * w

    // step 5: rhs of --> R x = Q1.T() * b - 0.5 * Q2.T() * w
    Eigen::VectorXd rhs1 = - Q2T * w;

    // step 6: x = R^-1 * rhs1
    Eigen::VectorXd soln = R.triangularView<Eigen::Upper>().solve(rhs1);

    return soln;
}

void constraintLeastSquares::getWts(std::vector<double> &wts)
{
    assert(wts.size() == mp_);

    // for p constraint points => b = 0
    Eigen::VectorXd d(p_);
    for (unsigned int i = 0; i < p_; i++)
    {
        d.setZero();
        d(i) = 1.0;
        Eigen::VectorXd soln = getSolutionVec_d(d);
        wts[i] = soln[0];
    }

    // for internal m points => d = 0
    Eigen::VectorXd b(m_);
    for (unsigned int i = 0; i < m_; i++)
    {
        b.setZero();
        b(i) = 1.0;
        Eigen::VectorXd soln = getSolutionVec_b(b);
        wts[i + p_] = soln[0];
    }
}

} /*End namespace mycode */

