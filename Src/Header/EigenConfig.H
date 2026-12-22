#ifndef INCFSI_EIGEN_CONFIG_H
#define INCFSI_EIGEN_CONFIG_H

//! Every solver file includes Eigen through this header.
//!
//! In a build with OpenMP, Eigen threads its own large matrix products, and how it splits a product depends on
//! the thread count, which can change the last bits of the result. The solver keeps its results independent of
//! the thread count (docs/r3-openmp.md, section 4): it threads around the fits instead, and inside a parallel
//! region Eigen would run on one thread anyway. Without OpenMP this define changes nothing.
#ifndef EIGEN_DONT_PARALLELIZE
#define EIGEN_DONT_PARALLELIZE
#endif

#include <Eigen/Dense>

#endif
