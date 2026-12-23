#ifndef _ThreadFor_H_
#define _ThreadFor_H_

/************************************************************************

	Round 3, OpenMP step 2 (docs/r3-openmp.md, section 9): loops over the
	items of a list (the tube cells of a box, say), shared among threads.

	AMReX threads a box loop through MFIter: with tiling, each thread takes
	tiles of the boxes. The level-set work is a list of tube cells per box,
	and those cells lie in the one or two boxes that hold the interface, so
	sharing boxes or tiles among threads leaves most threads idle. These
	helpers share the items of one list instead.

	threadFor(n, f) calls f(m) for m = 0 .. n-1, as amrex::ParallelFor(n, f)
	does. In a CPU build with OpenMP, when more than one thread is available,
	no threaded region is active and n is large enough, the items are split
	into one contiguous range per thread. The caller guarantees that item m
	writes only its own outputs and reads nothing that another item writes:
	then the result is the same, bit for bit, for any number of threads.
	GPU builds and builds without OpenMP run amrex::ParallelFor(n, f).

	threadForMax(n, f) does the same with f returning a value, and returns
	the largest value, or 0 if there is none (all values must be >= 0). A
	maximum does not depend on the order in which it is taken. GPU builds
	keep their own reduction (amrex::ReduceOps) in the caller.

	threadBoxFor(bx, f) calls f(i, j, k) for the cells of bx, as
	amrex::ParallelFor(bx, f) does; with threads, bx is cut into one slab of
	planes (k) per thread. For box loops whose box is not the MFIter's own
	(face boxes chosen by the solver, say), where AMReX's tiling does not
	apply. The same guarantee is asked of f: cell (i, j, k) writes only its
	own outputs and reads nothing another cell writes.

************************************************************************/

#include <AMReX_Gpu.H>
#include <AMReX_OpenMP.H>
#include <AMReX_Extension.H>
#include <algorithm>

namespace mycode
{

//! fewest items per thread for which a threaded region is worth its start-up (a few microseconds): list items (a tube
//! cell's stencil arithmetic) and box cells (a few operations each)
constexpr int kThreadForMinPerThread = 64;
constexpr long kThreadBoxMinPerThread = 1024;

//! true if a list of n items is shared among threads (CPU build with OpenMP, more than one thread, no active region)
inline bool threadForActive(int n)
{
#if defined(AMREX_USE_OMP) && !defined(AMREX_USE_GPU)
	return amrex::OpenMP::get_max_threads() > 1 && n >= 2 * kThreadForMinPerThread && !amrex::OpenMP::in_parallel();
#else
	amrex::ignore_unused(n);
	return false;
#endif
}

template <typename F>
void threadFor(int n, F const &f)
{
#if defined(AMREX_USE_OMP) && !defined(AMREX_USE_GPU)
	if (threadForActive(n))
	{
#pragma omp parallel
		{
			const int t = amrex::OpenMP::get_thread_num(), nt = amrex::OpenMP::get_num_threads();
			const int b = static_cast<int>(static_cast<long>(n) * t / nt);
			const int e = static_cast<int>(static_cast<long>(n) * (t + 1) / nt);
			AMREX_PRAGMA_SIMD
			for (int m = b; m < e; m++) { f(m); }
		}
		return;
	}
#endif
	amrex::ParallelFor(n, f);
}

template <typename F>
void threadBoxFor(const amrex::Box &bx, F const &f)
{
#if defined(AMREX_USE_OMP) && !defined(AMREX_USE_GPU)
	const long npts = bx.ok() ? static_cast<long>(bx.numPts()) : 0;
	if (bx.length(2) > 1 && npts >= 2 * kThreadBoxMinPerThread && amrex::OpenMP::get_max_threads() > 1
	    && !amrex::OpenMP::in_parallel())
	{
		const int klo = bx.smallEnd(2), nk = bx.length(2);
#pragma omp parallel
		{
			const int t = amrex::OpenMP::get_thread_num(), nt = amrex::OpenMP::get_num_threads();
			const int kb = klo + static_cast<int>(static_cast<long>(nk) * t / nt);
			const int ke = klo + static_cast<int>(static_cast<long>(nk) * (t + 1) / nt) - 1;
			if (kb <= ke)
			{
				amrex::Box sub(bx);
				sub.setSmall(2, kb);
				sub.setBig(2, ke);
				amrex::ParallelFor(sub, f);
			}
		}
		return;
	}
#endif
	amrex::ParallelFor(bx, f);
}

#if !defined(AMREX_USE_GPU)
template <typename F>
amrex::Real threadForMax(int n, F const &f)
{
	amrex::Real r = 0.0;
#if defined(AMREX_USE_OMP)
	if (threadForActive(n))
	{
#pragma omp parallel for schedule(static) reduction(max : r)
		for (int m = 0; m < n; m++) { r = std::max(r, static_cast<amrex::Real>(f(m))); }
		return r;
	}
#endif
	for (int m = 0; m < n; m++) { r = std::max(r, static_cast<amrex::Real>(f(m))); }
	return r;
}
#endif

} /*End namespace mycode */

#endif
