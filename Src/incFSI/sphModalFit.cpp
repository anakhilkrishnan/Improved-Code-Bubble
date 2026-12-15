#include <sphModalFit.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_BLassert.H>
#include <algorithm>
#include <utility>

namespace mycode
{

namespace
{
//! QR of the rows of T (k x m), in place; T becomes the upper triangle (trapezoid) of its
//! first min(k, m) rows. With b as the last column, that keeps R and the first m entries of
//! Q^T b, which is all the least-squares solution needs.
void reduceRows (Eigen::MatrixXd &T)
{
    const Eigen::Index k = T.rows();
    const Eigen::Index m = T.cols();
    if (k == 0)
        return;
    {
        Eigen::HouseholderQR<Eigen::Ref<Eigen::MatrixXd>> qr(T);   // factors T in place
    }
    const Eigen::Index kk = std::min(k, m);
    Eigen::MatrixXd R = T.topRows(kk).triangularView<Eigen::Upper>();
    T = std::move(R);
}
} // namespace

bool sphTreeLeastSquares (Eigen::MatrixXd &W, int n, int root, int tag, MPI_Comm comm,
                          Eigen::VectorXd &coeff, double tol)
{
    int nprocs = 1;
    int rank = 0;
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &rank);
    const int m = n + 1;
    AMREX_ALWAYS_ASSERT(W.cols() == m);

    {
        BL_PROFILE("SpH_local_qr");
        reduceRows(W);
    }

    // Binary tree over the ranks, counted from root (position q = 0 is root). At the level
    // with distance step, the ranks at positions q = 0, 2 step, 4 step, ... receive the
    // triangle of position q + step, stack it under their own and factor again; the senders
    // are done. After the last level root holds one triangle for all rows.
    BL_PROFILE_VAR("SpH_tree", sph_tree);
    const int q = (rank - root + nprocs) % nprocs;
    for (int step = 1; step < nprocs; step *= 2)
    {
        if (q % (2 * step) == 0)
        {
            const int qp = q + step;
            if (qp >= nprocs)
                continue;
            const int partner = (qp + root) % nprocs;
            int kb = 0;
            MPI_Recv(&kb, 1, MPI_INT, partner, tag, comm, MPI_STATUS_IGNORE);
            if (kb > 0)
            {
                Eigen::MatrixXd B(kb, m);
                MPI_Recv(B.data(), kb * m, MPI_DOUBLE, partner, tag, comm, MPI_STATUS_IGNORE);
                Eigen::MatrixXd S(W.rows() + kb, m);
                S.topRows(W.rows()) = W;
                S.bottomRows(kb) = B;
                reduceRows(S);
                W = std::move(S);
            }
        }
        else
        {
            const int partner = (q - step + root) % nprocs;
            int k = static_cast<int>(W.rows());
            MPI_Send(&k, 1, MPI_INT, partner, tag, comm);
            if (k > 0)
                MPI_Send(W.data(), k * m, MPI_DOUBLE, partner, tag, comm);
            break;
        }
    }
    BL_PROFILE_VAR_STOP(sph_tree);

    int ok = 0;
    if (rank == root && W.rows() >= n)
    {
        const Eigen::VectorXd d = W.diagonal().head(n).cwiseAbs();
        if (d.minCoeff() > tol * d.maxCoeff())
        {
            coeff = W.topLeftCorner(n, n).triangularView<Eigen::Upper>().solve(W.col(n).head(n));
            ok = 1;
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, root, comm);
    return ok == 1;
}

} // namespace mycode
