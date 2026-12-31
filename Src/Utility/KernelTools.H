#ifndef _KernelTools_H_
#define _KernelTools_H_

/************************************************************************

	Round 3, GPU step 1 (docs/r3-gpu-port.md): two small tools for loops
	that run as GPU kernels and as (threaded) CPU loops from one source.

	orderedReduce(ops, types, fa, start, f)
	    Sums, maxima, minima and counts over the valid cells of all local
	    boxes of the FabArray fa. f(b, i, j, k) returns one GpuTuple per
	    cell (b: local box number, as in amrex::ParallelFor(MultiFab)), and
	    ops says how each entry is combined, as in amrex::ParReduce:

	        auto r = orderedReduce(amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpMax>{},
	                               amrex::TypeList<amrex::Real, amrex::Real>{}, mf,
	                               amrex::GpuTuple<amrex::Real, amrex::Real>{sum, largest},
	                               [=] AMREX_GPU_DEVICE (int b, int i, int j, int k) noexcept
	                                   -> amrex::GpuTuple<amrex::Real, amrex::Real> {...});

	    The result starts from `start` and is of this rank only.

	    Why not amrex::ParReduce: a sum of floating-point numbers depends
	    on the order of the additions. ParReduce adds per tile and thread,
	    so the last digits of a volume or an error norm would change with
	    the number of threads. Here, on the CPU, threads compute the values
	    of the cells (the expensive part: tanh, sqrt, ...) one slab of
	    planes at a time, and the slabs are added one after the other in
	    the order of the plain loop: box after box, cell after cell, into
	    one running value. The result is that of
	        for (box) for (k) for (j) for (i) value += f(b, i, j, k);
	    bit for bit, for any number of threads. A cell that does not take
	    part returns 0 for a sum, which changes nothing, and `start` (or
	    anything smaller) for a maximum.
	    On a GPU it is amrex::ParReduce: another order, equal to round-off.

	KernelFlag
	    exit(), Abort() and Print() do nothing useful inside a GPU kernel.
	    A kernel that finds an error raises a flag, and the CPU looks at it
	    after the loop, writes the message and stops:

	        KernelFlag bad;
	        int *const bad_p = bad.ptr();
	        ... [=] AMREX_GPU_DEVICE (...) { if (wrong) KernelFlag::raise(bad_p); } ...
	        if (bad.raised()) amrex::Abort("...");

	    raised() waits for the kernels of this stream.

************************************************************************/

#include "ThreadFor.H"

#include <AMReX_FabArrayBase.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuBuffer.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParReduce.H>
#include <AMReX_Reduce.H>
#include <AMReX_Tuple.H>

#include <cstddef>
#include <utility>
#include <vector>

namespace mycode
{

namespace kerneltools_detail
{
	//! r[I] = r[I] op v[I] for every entry
	template <typename R, typename... Ops, std::size_t... I>
	AMREX_FORCE_INLINE void combine(R &r, R const &v, amrex::TypeList<Ops...>, std::index_sequence<I...>)
	{
		(Ops().local_update(amrex::get<I>(r), amrex::get<I>(v)), ...);
	}
}

//! the valid boxes of the local fabs, in the order of their local index
inline std::vector<amrex::Box> validBoxes(const amrex::FabArrayBase &fa)
{
	std::vector<amrex::Box> boxes;
	boxes.reserve(fa.local_size());
	for (int b = 0; b < fa.local_size(); b++) boxes.push_back(fa.box(fa.IndexArray()[b]));
	return boxes;
}

template <typename... Ops, typename... Ts, typename FA, typename F>
amrex::GpuTuple<Ts...> orderedReduce(amrex::TypeList<Ops...> ops, amrex::TypeList<Ts...> types, FA const &fa,
                                     amrex::GpuTuple<Ts...> r, F const &f)
{
	const auto entries = std::make_index_sequence<sizeof...(Ts)>{};
#if defined(AMREX_USE_GPU)
	const amrex::GpuTuple<Ts...> v = amrex::ParReduce(ops, types, fa, amrex::IntVect(0), f);
	if (fa.local_size() > 0) kerneltools_detail::combine(r, v, ops, entries);
#else
	amrex::ignore_unused(types);
	const std::vector<Slab> slabs = makeSlabs(validBoxes(fa));
	const int ns = static_cast<int>(slabs.size());
#if defined(AMREX_USE_OMP)
	if (ns > 1 && amrex::OpenMP::get_max_threads() > 1 && !amrex::OpenMP::in_parallel())
	{
#pragma omp parallel
		{
			std::vector<amrex::GpuTuple<Ts...>> v;
#pragma omp for ordered schedule(static, 1)
			for (int s = 0; s < ns; s++)
			{
				const int b = slabs[s].b;
				v.clear();
				amrex::LoopOnCpu(slabs[s].bx, [&](int i, int j, int k) { v.push_back(f(b, i, j, k)); });
#pragma omp ordered
				for (const auto &x : v) kerneltools_detail::combine(r, x, ops, entries);
			}
		}
		return r;
	}
#endif
	for (int s = 0; s < ns; s++)
	{
		const int b = slabs[s].b;
		amrex::LoopOnCpu(slabs[s].bx, [&](int i, int j, int k) { kerneltools_detail::combine(r, f(b, i, j, k), ops, entries); });
	}
#endif
	return r;
}

class KernelFlag
{
public:
	KernelFlag() : flag_({0}) {}
	int *ptr() { return flag_.data(); }
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void raise(int *p) noexcept { amrex::HostDevice::Atomic::Add(p, 1); }
	bool raised()
	{
		return *flag_.copyToHost() != 0;
	}

private:
	amrex::Gpu::Buffer<int> flag_;
};

} /*End namespace mycode */

#endif
