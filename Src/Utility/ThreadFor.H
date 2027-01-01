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
	GPU builds run amrex::ParallelFor(n, f): f must then be a GPU kernel
	([=] AMREX_GPU_DEVICE, no CPU pointers, no members). Loops that are not
	kernels use cpuFor and cpuBoxFor, which run on the CPU in every build,
	with threads if the build has OpenMP. threadForDynamic and cpuForDynamic
	do the same for items of uneven cost: each thread takes a few items at a
	time instead of one fixed share.

	threadForMax(n, f) does the same with f returning a value, and returns
	the largest value, or 0 if there is none (all values must be >= 0). A
	maximum does not depend on the order in which it is taken. GPU builds
	keep their own reduction (amrex::ReduceOps) in the caller.

	threadBoxFor(bx, f) calls f(i, j, k) for the cells of bx, as
	amrex::ParallelFor(bx, f) does; with threads, bx is cut into one slab of
	planes per thread, along the longer of y and z. For box loops whose box is not the MFIter's own
	(face boxes chosen by the solver, say), where AMReX's tiling does not
	apply. The same guarantee is asked of f: cell (i, j, k) writes only its
	own outputs and reads nothing another cell writes.

	All boxes of a level at once (docs/r3-gpu-scan.md, "mark, count, fill").
	Sharing one box after the other among many threads costs a start and a
	wait per box. makeSlabs cuts all boxes into slabs of whole planes, in
	loop order, and threadEach hands the slabs to the threads as they get
	free. What a slab produces must not depend on which thread takes it.
	cellLists uses both to collect cells: for each box the cells that its
	mark function picks, in the order of the plain loop. In a GPU build
	the same mark function runs in one kernel over all boxes, which
	appends the cells it finds to one list; the CPU then sorts them into
	the order of the loop.

************************************************************************/

#include <AMReX_Gpu.H>
#include <AMReX_OpenMP.H>
#include <AMReX_Extension.H>
#include <AMReX_Loop.H>
#ifdef AMREX_USE_GPU
#include <AMReX_TagParallelFor.H>
#endif
#include "HostDevice.H"
#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace mycode
{

//! fewest items per thread for which a threaded region is worth its start-up (a few microseconds): list items (a tube
//! cell's stencil arithmetic) and box cells (a few operations each)
constexpr int kThreadForMinPerThread = 64;
constexpr long kThreadBoxMinPerThread = 1024;

//! true if a CPU loop over a list of n items is shared among threads (OpenMP, more than one thread, no active region)
inline bool threadForActive(int n)
{
#if defined(AMREX_USE_OMP)
	return amrex::OpenMP::get_max_threads() > 1 && n >= 2 * kThreadForMinPerThread && !amrex::OpenMP::in_parallel();
#else
	amrex::ignore_unused(n);
	return false;
#endif
}

//! true if a CPU loop over the cells of bx is shared among threads
inline bool threadBoxActive(const amrex::Box &bx)
{
#if defined(AMREX_USE_OMP)
	const long npts = bx.ok() ? static_cast<long>(bx.numPts()) : 0;
	return npts >= 2 * kThreadBoxMinPerThread && std::max(bx.length(1), bx.length(2)) > 1
	       && amrex::OpenMP::get_max_threads() > 1 && !amrex::OpenMP::in_parallel();
#else
	amrex::ignore_unused(bx);
	return false;
#endif
}

//! f(m) for m = 0 .. n-1 on the CPU in every build, shared among threads: for loops that are not GPU kernels
template <typename F>
void cpuFor(int n, F const &f)
{
#if defined(AMREX_USE_OMP)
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
	AMREX_PRAGMA_SIMD
	for (int m = 0; m < n; m++) { f(m); }
}

//! f(i, j, k) for the cells of bx on the CPU in every build, shared among threads in slabs of planes
template <typename F>
void cpuBoxFor(const amrex::Box &bx, F const &f)
{
#if defined(AMREX_USE_OMP)
	if (threadBoxActive(bx))
	{
		//! cut along the longer of y and z (a slab of ghost cells may be one cell thick in z)
		const int d = (bx.length(2) >= bx.length(1)) ? 2 : 1;
		const int klo = bx.smallEnd(d), nk = bx.length(d);
#pragma omp parallel
		{
			const int t = amrex::OpenMP::get_thread_num(), nt = amrex::OpenMP::get_num_threads();
			const int kb = klo + static_cast<int>(static_cast<long>(nk) * t / nt);
			const int ke = klo + static_cast<int>(static_cast<long>(nk) * (t + 1) / nt) - 1;
			if (kb <= ke)
			{
				amrex::Box sub(bx);
				sub.setSmall(d, kb);
				sub.setBig(d, ke);
				amrex::LoopConcurrentOnCpu(sub, f);
			}
		}
		return;
	}
#endif
	amrex::LoopConcurrentOnCpu(bx, f);
}

//! a GPU kernel over the items of a list in a GPU build, cpuFor in a CPU build
template <typename F>
void threadFor(int n, F const &f)
{
#if defined(AMREX_USE_GPU)
	amrex::ParallelFor(n, f);
#else
	cpuFor(n, f);
#endif
}

//! f(m) for m = 0 .. n-1 on the CPU in every build; threads take the next `chunk` items as they get free: for items of
//! uneven or large cost (a fit per item, say)
template <typename F>
void cpuForDynamic(int n, int chunk, F const &f)
{
#if defined(AMREX_USE_OMP)
	if (n > chunk && amrex::OpenMP::get_max_threads() > 1 && !amrex::OpenMP::in_parallel())
	{
#pragma omp parallel for schedule(dynamic, chunk)
		for (int m = 0; m < n; m++) { f(m); }
		return;
	}
#endif
	amrex::ignore_unused(chunk);
	for (int m = 0; m < n; m++) { f(m); }
}

//! a GPU kernel over the items of a list in a GPU build, cpuForDynamic in a CPU build
template <typename F>
void threadForDynamic(int n, int chunk, F const &f)
{
#if defined(AMREX_USE_GPU)
	amrex::ignore_unused(chunk);
	amrex::ParallelFor(n, f);
#else
	cpuForDynamic(n, chunk, f);
#endif
}

//! a GPU kernel over the cells of bx in a GPU build, cpuBoxFor in a CPU build
template <typename F>
void threadBoxFor(const amrex::Box &bx, F const &f)
{
#if defined(AMREX_USE_GPU)
	amrex::ParallelFor(bx, f);
#else
	cpuBoxFor(bx, f);
#endif
}

//! f(m) for m = 0 .. n-1, each taken by the next free thread: for few, large and uneven items (slabs, boxes)
template <typename F>
void threadEach(int n, F const &f)
{
#if defined(AMREX_USE_OMP)
	if (n > 1 && amrex::OpenMP::get_max_threads() > 1 && !amrex::OpenMP::in_parallel())
	{
#pragma omp parallel for schedule(dynamic, 1)
		for (int m = 0; m < n; m++) { f(m); }
		return;
	}
#endif
	for (int m = 0; m < n; m++) { f(m); }
}

//! some planes (k) of box b: what one thread takes at a time
struct Slab
{
	int b;
	amrex::Box bx;
};

//! all boxes cut into slabs, box after box and plane after plane: about 4096 cells each with threads, else whole boxes
inline std::vector<Slab> makeSlabs(const std::vector<amrex::Box> &boxes)
{
	std::vector<Slab> slabs;
	const bool cut = amrex::OpenMP::get_max_threads() > 1;
	for (int b = 0; b < static_cast<int>(boxes.size()); b++)
	{
		const amrex::Box &bx = boxes[b];
		if (!bx.ok()) continue;
		const long plane = static_cast<long>(bx.length(0)) * bx.length(1);
		const int nk = cut ? static_cast<int>(std::max(1L, 4096L / plane)) : bx.length(2);
		for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); k += nk)
		{
			amrex::Box s(bx);
			s.setSmall(2, k);
			s.setBig(2, std::min(k + nk - 1, bx.bigEnd(2)));
			slabs.push_back({b, s});
		}
	}
	return slabs;
}

//! a cell of box b
struct CellOfBox
{
	int b;
	amrex::IntVect iv;
};

//! lists[b] = the cells of boxes[b] that are marked, in loop order. markOf(b) returns the function (i, j, k) -> bool that
//! marks the cells of box b: a struct with a GPU_HOST_DEVICE operator() and copies of the array descriptors it needs (the
//! compiler then keeps them in registers, and a kernel needs them that way). It may also write data of its own cell (a
//! mask, say); in a GPU build it may run twice, so it must write the same values again
#ifdef AMREX_USE_GPU
template <typename MARK> struct CellListTag
{
	amrex::Box bx;
	int b;
	MARK mark;
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Box const &box() const noexcept { return bx; }
};

//! one kernel over the cells of all tags: the marked ones go into list (length room), *count is how many there are
template <typename MARK>
void markCells(amrex::Vector<CellListTag<MARK>> const &tags, CellOfBox *list, int room, int *count)
{
	amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int i, int j, int k, CellListTag<MARK> const &tag) noexcept
	{
		if (!tag.mark(i, j, k)) return;
		const int at = amrex::Gpu::Atomic::Add(count, 1);
		if (at < room) list[at] = CellOfBox{tag.b, amrex::IntVect(AMREX_D_DECL(i, j, k))};
	});
	amrex::Gpu::streamSynchronize();
}

template <typename F>
void cellLists(const std::vector<amrex::Box> &boxes, F const &markOf, std::vector<std::vector<amrex::IntVect>> &lists)
{
	using MARK = std::decay_t<decltype(markOf(0))>;
	const int nb = static_cast<int>(boxes.size());
	amrex::Vector<CellListTag<MARK>> tags;
	for (int b = 0; b < nb; b++)
		if (boxes[b].ok()) tags.push_back(CellListTag<MARK>{boxes[b], b, markOf(b)});

	static int room = 4096;   //! the list's length, kept from call to call
	Pinned<CellOfBox> found;
	while (!tags.empty())
	{
		amrex::Gpu::DeviceVector<CellOfBox> list(room);
		amrex::Gpu::Buffer<int> count({0});
		markCells(tags, list.data(), room, count.data());
		const int n = *count.copyToHost();
		if (n > room)
		{
			room = n + n / 8;   //! too short: again, with the right length
			continue;
		}
		found.resize(n);
		if (n > 0) amrex::Gpu::dtoh_memcpy(found.data(), list.data(), n * sizeof(CellOfBox));
		break;
	}

	std::vector<std::size_t> total(nb, 0);
	for (const CellOfBox &c : found) total[c.b]++;
	lists.resize(nb);
	for (int b = 0; b < nb; b++)
	{
		lists[b].clear();
		lists[b].reserve(total[b]);
	}
	for (const CellOfBox &c : found) lists[c.b].push_back(c.iv);
	threadEach(nb, [&](int b)
	{
		std::sort(lists[b].begin(), lists[b].end(), [](const amrex::IntVect &p, const amrex::IntVect &q)
		{
			return p[2] != q[2] ? p[2] < q[2] : p[1] != q[1] ? p[1] < q[1] : p[0] < q[0];
		});
	});
}
#else
template <typename F>
void cellLists(const std::vector<amrex::Box> &boxes, F const &markOf, std::vector<std::vector<amrex::IntVect>> &lists)
{
	const std::vector<Slab> slabs = makeSlabs(boxes);
	const int ns = static_cast<int>(slabs.size()), nb = static_cast<int>(boxes.size());

	//! mark and count: each thread keeps what it finds, each slab remembers where its cells are
	struct Part { int t = 0; std::size_t begin = 0, n = 0, to = 0; };
	std::vector<Part> part(ns);
	std::vector<std::vector<amrex::IntVect>> found(std::max(1, amrex::OpenMP::get_max_threads()));
	threadEach(ns, [&](int s)
	{
		const int t = amrex::OpenMP::get_thread_num(), b = slabs[s].b;
		std::vector<amrex::IntVect> &f = found[t];
		const std::size_t begin = f.size();
		const auto mark = markOf(b);
		amrex::LoopOnCpu(slabs[s].bx, [&](int i, int j, int k)
		{
			if (mark(i, j, k)) f.emplace_back(AMREX_D_DECL(i, j, k));
		});
		part[s].t = t;
		part[s].begin = begin;
		part[s].n = f.size() - begin;
	});

	//! prefix sum over the slabs of each box: where each slab's cells go
	std::vector<std::size_t> total(nb, 0);
	for (int s = 0; s < ns; s++)
	{
		part[s].to = total[slabs[s].b];
		total[slabs[s].b] += part[s].n;
	}

	//! fill
	lists.resize(nb);
	for (int b = 0; b < nb; b++) lists[b].resize(total[b]);
	threadEach(ns, [&](int s)
	{
		const auto from = found[part[s].t].begin() + static_cast<std::ptrdiff_t>(part[s].begin);
		std::copy(from, from + static_cast<std::ptrdiff_t>(part[s].n),
		          lists[slabs[s].b].begin() + static_cast<std::ptrdiff_t>(part[s].to));
	});
}
#endif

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
