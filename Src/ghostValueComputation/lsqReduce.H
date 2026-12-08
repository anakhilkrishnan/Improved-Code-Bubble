#ifndef _lsqReduce_H_
#define _lsqReduce_H_

/************************************************************************

	Row reduction of the 3rd-order velocity least-squares systems
	(ghostVelocity::LS_Third_Order, ghostVelocity::shearFree_Vel_Third_Order).

	Their objective rows are, for N stencil points,
	    u-block (rows 0..N-1)   : [ V  0  0 ] x = bu      (V: N x 10 weighted Vandermonde)
	    v-block (rows N..2N-1)  : [ 0  V  0 ] x = bv
	    w-block (rows 2N..3N-1) : [ H  K  G ] x = bw
	followed (constrained case) by p constraint rows.
	With V = Q_V R_V (Householder QR),  ||V a - bu||^2 = ||R_V a - (Q_V^T bu)_{0:k}||^2 + const,
	so the u- and v-blocks can be replaced by k = min(N,10) rows each:
	    [ R_V 0 0 ] x = (Q_V^T bu)_{0:k},   [ 0 R_V 0 ] x = (Q_V^T bv)_{0:k}
	The minimiser (with or without constraints) is unchanged; column norms are
	unchanged too (so column pivoting chooses the same pivots). Only round-off differs.
	The reduced system has 2k + N (+ p) rows instead of 3N (+ p).

************************************************************************/

#include <Eigen/Dense>
#include <algorithm>

namespace mycode
{

/**
 * @brief reduce the u- and v-blocks of a velocity LSQ system sharing V (see above)
 *
 * @param A      assembled system, rows: 3N objective rows, then p constraint rows; >= 20 cols
 * @param b      objective right-hand side, size 3N
 * @param N      number of stencil points
 * @param Ar     output matrix (resized if too small); rows [0, nr) hold the reduced system
 * @param br     output rhs (resized if too small); entries [0, nr - p) hold the reduced rhs
 * @return nr    number of rows of the reduced system (incl. constraint rows), or -1 if the
 *               u/v block structure is not present (caller then uses the full system)
 */
inline int reduceSharedVandermondeUV
(
	const Eigen::Ref<const Eigen::MatrixXd> &A,
	const Eigen::Ref<const Eigen::VectorXd> &b,
	int N,
	Eigen::MatrixXd &Ar,
	Eigen::VectorXd &br,
	Eigen::HouseholderQR<Eigen::MatrixXd> *qrV_out = nullptr   // optional: the QR of V (for weights)
)
{
	const int ncols = A.cols();
	const int p = A.rows() - 3 * N;
	if (N < 1 || ncols < 20 || p < 0 || b.size() != 3 * N) return -1;

	//! structure check: u rows only in cols [0,10), v rows only in [10,20), same V
	const auto Vu = A.block(0, 0, N, 10);
	const auto Vv = A.block(N, 10, N, 10);
	if (Vu != Vv) return -1;
	if (!A.block(0, 10, N, ncols - 10).isZero(0.0)) return -1;
	if (!A.block(N, 0, N, 10).isZero(0.0)) return -1;
	if (ncols > 20 && !A.block(N, 20, N, ncols - 20).isZero(0.0)) return -1;

	const int k = std::min(N, 10);
	const int nr = 2 * k + N + p;
	if (Ar.rows() < nr || Ar.cols() < ncols) Ar.resize(std::max<Eigen::Index>(Ar.rows(), nr), std::max<Eigen::Index>(Ar.cols(), ncols));
	if (br.size() < nr) br.resize(nr);

	Eigen::HouseholderQR<Eigen::MatrixXd> qr(Vu);

	auto Ab = Ar.topLeftCorner(nr, ncols);
	Ab.topRows(2 * k).setZero();
	Ab.block(0, 0, k, 10) = qr.matrixQR().topRows(k).template triangularView<Eigen::Upper>();
	Ab.block(k, 10, k, 10) = Ab.block(0, 0, k, 10);
	Ab.bottomRows(N + p) = A.bottomRows(N + p);  // w-block and constraint rows unchanged

	Eigen::VectorXd bu = b.segment(0, N), bv = b.segment(N, N);
	bu.applyOnTheLeft(qr.householderQ().transpose());
	bv.applyOnTheLeft(qr.householderQ().transpose());
	br.segment(0, k) = bu.head(k);
	br.segment(k, k) = bv.head(k);
	br.segment(2 * k, N) = b.segment(2 * N, N);

	if (qrV_out) *qrV_out = qr;
	return nr;
}

} /*End namespace mycode */

#endif
