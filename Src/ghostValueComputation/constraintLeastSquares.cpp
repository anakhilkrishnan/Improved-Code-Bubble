#include <ProfileCells.H>
#include "constraintLeastSquares.H"
#include <iostream>
#include <cassert>


namespace mycode
{

constraintLeastSquares::constraintLeastSquares
(
    const Eigen::Ref<const Eigen::MatrixXd>& AC, 
    int p
)
{
    compute(AC, p);
}

//! the factorization (R1-3b: callable on an empty object, so the factors can live in a CutFitFactors)
void constraintLeastSquares::compute
(
    const Eigen::Ref<const Eigen::MatrixXd>& AC,
    int p
)
{
    INCFSI_CELL_PROFILE("constraintLeastSquares::factor()");
    mp_ = AC.rows();
    n_ = AC.cols();
    p_ = p;
    m_ = mp_ - p_;

    // QR decomposition of AC matrix (Q kept as Householder reflectors)
    qr_ac_.compute(AC);

    // Extract the n x n upper triangular matrix R from the QR decomposition.
    R = qr_ac_.matrixQR().topRows(n_).triangularView<Eigen::Upper>();

    // Q2^T = rows m..mp-1 of the thin Q, transposed = first n rows of Q^T [0; I_p]
    Eigen::MatrixXd E = Eigen::MatrixXd::Zero(mp_, p_);
    E.bottomRows(p_).setIdentity();
    E.applyOnTheLeft(qr_ac_.householderQ().transpose());
    Q2T = E.topRows(n_);

    // QR decomposition of Q2T (n x p, small)
    Eigen::HouseholderQR<Eigen::MatrixXd> qr_Q2T(Q2T);

    Qbar = qr_Q2T.householderQ() * Eigen::MatrixXd::Identity(n_, p_);
    Rbar = qr_Q2T.matrixQR().topRows(p).triangularView<Eigen::Upper>();
}

Eigen::VectorXd constraintLeastSquares::Q1Tb(const Eigen::Ref<const Eigen::VectorXd> &b) const
{
    Eigen::VectorXd y(mp_);
    y.head(m_) = b;
    y.tail(p_).setZero();
    y.applyOnTheLeft(qr_ac_.householderQ().transpose());
    return y.head(n_);
}

Eigen::VectorXd constraintLeastSquares::getSolutionVec
(
    const Eigen::Ref<const Eigen::VectorXd> &b,
    const Eigen::Ref<const Eigen::VectorXd> &d
) const
{
    INCFSI_CELL_PROFILE("constraintLeastSquares::getSolutionVec()");
    // step 1 : u = RbarT^-1 * d
    Eigen::VectorXd u = Rbar.transpose().triangularView<Eigen::Lower>().solve(d);

    // step 2: Q1.T() * b;
    Eigen::VectorXd q1Tb = Q1Tb(b);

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
    Eigen::VectorXd q1Tb = Q1Tb(b);
    Eigen::VectorXd rhs = Qbar.transpose() * q1Tb;
    Eigen::VectorXd w = Rbar.triangularView<Eigen::Upper>().solve(rhs);
    Eigen::VectorXd rhs1 = q1Tb - Q2T * w;
    return R.triangularView<Eigen::Upper>().solve(rhs1);
}

// soln vector when b is zero and d non-zero
Eigen::VectorXd constraintLeastSquares::getSolutionVec_d
(
    const Eigen::Ref<const Eigen::VectorXd> &d
)
{
    Eigen::VectorXd u = Rbar.transpose().triangularView<Eigen::Lower>().solve(d);
    Eigen::VectorXd w = Rbar.triangularView<Eigen::Upper>().solve(-u);
    Eigen::VectorXd rhs1 = - Q2T * w;
    return R.triangularView<Eigen::Upper>().solve(rhs1);
}

// weights of x[0] = sum_i wts[i] * [d; b]_i, in closed form (previously one full
// solve per unit vector):  with g = R^-T e0, h = Q2 g, k = Rbar^-T h
//    wts_d = Rbar^-1 k,    wts_b = Q1 (g - Qbar k)
void constraintLeastSquares::getWts(std::vector<double> &wts)
{
    INCFSI_CELL_PROFILE("constraintLeastSquares::getWts()");
    assert(wts.size() == mp_);

    Eigen::VectorXd e0 = Eigen::VectorXd::Zero(n_);
    e0(0) = 1.0;
    Eigen::VectorXd g = R.transpose().triangularView<Eigen::Lower>().solve(e0);
    Eigen::VectorXd h = Q2T.transpose() * g;
    Eigen::VectorXd k = Rbar.transpose().triangularView<Eigen::Lower>().solve(h);
    Eigen::VectorXd wd = Rbar.triangularView<Eigen::Upper>().solve(k);

    // Q1 z = first m entries of Q [z; 0]
    Eigen::VectorXd v = Eigen::VectorXd::Zero(mp_);
    v.head(n_) = g - Qbar * k;
    v.applyOnTheLeft(qr_ac_.householderQ());

    for (unsigned int i = 0; i < p_; i++)
    {
        wts[i] = wd(i);
    }
    for (unsigned int i = 0; i < m_; i++)
    {
        wts[i + p_] = v(i);
    }
}

// x_c = g^T Q1^T b - h^T w  with g = R^-T e_c, h = Q2 g, k = Rbar^-T h:
//   Wb(:,c) = Q1 (g - Qbar k),   Wd(:,c) = Rbar^-1 k        (getWts is the case nc = 1)
void constraintLeastSquares::coeffWeightsAll(int nc, Eigen::MatrixXd &Wd, Eigen::MatrixXd &Wb) const
{
    Eigen::MatrixXd V;
    coeffWeights(nc, &Wd, V);
    Wb = V.topRows(m_);
}

//! R1-3: coeffWeightsAll without the final copy; Wd only on request. The operations on G, K and V are those of
//! coeffWeightsAll, in the same order (Wd is computed from K without changing it), so V is the same bit for bit.
void constraintLeastSquares::coeffWeights(int nc, Eigen::MatrixXd *Wd, Eigen::MatrixXd &V) const
{
    INCFSI_CELL_PROFILE("constraintLeastSquares::coeffWeightsAll()");
    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(n_, nc);
    R.transpose().triangularView<Eigen::Lower>().solveInPlace(G);
    Eigen::MatrixXd K = Q2T.transpose() * G;
    Rbar.transpose().triangularView<Eigen::Lower>().solveInPlace(K);
    if (Wd) *Wd = Rbar.triangularView<Eigen::Upper>().solve(K);
    V.setZero(mp_, nc);
    V.topRows(n_) = G - Qbar * K;
    V.applyOnTheLeft(qr_ac_.householderQ());
}

} /*End namespace mycode */
