#ifndef INCFSI_SPH_MODAL_FIT_H
#define INCFSI_SPH_MODAL_FIT_H

//! Distributed least squares for the spherical-harmonic modal analysis (R1-10,
//! docs/r1-10-modal-analysis.md, section 8).
//!
//! Each rank holds the rows of its own cut points. Instead of gathering all rows on one
//! rank, every rank factors its rows (Householder QR) down to a small triangle, and the
//! triangles are combined pairwise in a binary tree, so that no rank ever holds more than
//! its own rows and one (n+1) x (n+1) triangle.

#include "EigenConfig.H"   //! Eigen, with its own threading off (Src/Header/EigenConfig.H)
#include <mpi.h>

namespace mycode
{

//! Solve min |A c - b| over the rows of all ranks.
//!
//!   W      this rank's rows, N_p x (n + 1): the n columns of A, then b in the last column.
//!          N_p may be 0. W is overwritten.
//!   root   the rank that receives the result (the tree is rooted there)
//!   tag    an MPI tag that no other message on comm uses at the same time; every rank
//!          must pass the same value
//!   coeff  on root: the n coefficients, when the function returns true
//!   tol    a pivot of the final triangle at or below tol times the largest one counts as zero
//!   block  > 0: factor this rank's rows in blocks of about that many rows, which the threads share, and combine the
//!          blocks' triangles pairwise, as the ranks' ones. 0: all rows at once, on one thread. Two values of block give
//!          the same result up to rounding
//!
//! Collective over comm. Returns the same value on every rank: true if the rows of all
//! ranks determine every coefficient (at least n rows, no pivot at or below tol times the
//! largest); false otherwise, so that the caller can use the serial pivoted QR instead.
//! The result depends only on the rows, on the number of ranks and on block, never on timing or the number of threads.
bool sphTreeLeastSquares (Eigen::MatrixXd &W, int n, int root, int tag, MPI_Comm comm,
                          Eigen::VectorXd &coeff, double tol = 1.0e-10, int block = 0);

} // namespace mycode

#endif
