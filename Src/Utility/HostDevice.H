#ifndef _HostDevice_H_
#define _HostDevice_H_

/************************************************************************

	Round 3, GPU (docs/r3-gpu-port.md, section 8): arrays that both the CPU
	and kernels need, without moving pages.

	The fields lie in managed memory: GPU and CPU can both read them, and
	a page of memory (64 KB to 2 MB) moves to the side that touches it.
	That is convenient and, for data that the two sides touch in turn,
	slow: on the first runs on a real GPU most of the time outside hypre
	went into such moves. So data that changes sides is kept twice, and
	copied over as one transfer when the other side needs it:

	Mirrored<T>    an array in CPU memory with a copy in GPU memory.
	               upload(): CPU to GPU; download(): GPU to CPU. The GPU
	               copy comes from AMReX's ordinary pool (DeviceVector):
	               the CPU never touches it, so it stays on the GPU,
	               unless hypre needs the room during a solve.
	KernelArray<T> an array that only kernels write and read: GPU memory in a
	               GPU build. toHost() copies it for the rare case that the
	               CPU needs it after all.
	HostCopy<FAB>  a field for CPU loops that only read it: a copy in CPU
	               memory, made by update().
	Pinned<T>      an array in CPU memory for such transfers: its pages
	               are fixed, so the GPU copies to and from it at full
	               speed.

	A kernel can also reach pinned memory directly, number by number, over
	the bus. Do not: each access is a small transfer of its own, and a
	million of them take longer than 100 MB in one piece (second GPU runs,
	docs/r3-gpu-port.md, section 8.10).

	In a CPU build a Mirrored, KernelArray or Pinned is an ordinary array,
	upload() and download() do nothing, and a HostCopy is the field itself.

************************************************************************/

#include <AMReX_Array4.H>
#include <AMReX_FabArray.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuDevice.H>

#include <cstddef>
#include <vector>

namespace mycode
{

//! CPU memory for transfers in one piece (not for kernels)
template <class T> using Pinned = amrex::Gpu::PinnedVector<T>;

//! new length, contents not kept and not set: every element must be written (the arrays are filled by threads)
template <class V> void renewArray(V &v, std::size_t n) { v.clear(); v.resize(n); }

template <class T> class Mirrored
{
public:
	//! new length; contents not kept and not set, on neither side
	void renew(std::size_t n) { renewArray(host_, n); }
	std::size_t size() const { return host_.size(); }

	//! the CPU's array
	T *host() { return host_.data(); }
	const T *host() const { return host_.data(); }
	T &operator[](std::size_t i) { return host_[i]; }
	const T &operator[](std::size_t i) const { return host_[i]; }

	//! the array for kernels that read it: as the last upload() or the last kernel left it
#ifdef AMREX_USE_GPU
	const T *device() const { return device_.data(); }
#else
	const T *device() const { return host_.data(); }
#endif

	//! the array for kernels that write it
	T *deviceForWriting()
	{
#ifdef AMREX_USE_GPU
		if (device_.size() != host_.size()) renewArray(device_, host_.size());
		return device_.data();
#else
		return host_.data();
#endif
	}

	//! hand the CPU's array to the kernels started after this call. The CPU may change it again after the next
	//! streamSynchronize (the copy itself does not wait)
	void upload()
	{
#ifdef AMREX_USE_GPU
		if (device_.size() != host_.size()) renewArray(device_, host_.size());
		if (!host_.empty()) amrex::Gpu::htod_memcpy_async(device_.data(), host_.data(), host_.size() * sizeof(T));
#endif
	}

	//! fetch what the kernels started before this call have written. Waits for them and for the copy
	void download()
	{
#ifdef AMREX_USE_GPU
		AMREX_ASSERT(device_.size() == host_.size());
		if (!host_.empty()) amrex::Gpu::dtoh_memcpy_async(host_.data(), device_.data(), host_.size() * sizeof(T));
		amrex::Gpu::streamSynchronize();
#endif
	}

private:
	Pinned<T> host_;
#ifdef AMREX_USE_GPU
	amrex::Gpu::DeviceVector<T> device_;
#endif
};

template <class T> class KernelArray
{
public:
	//! new length; contents not kept and not set
	void renew(std::size_t n) { renewArray(data_, n); }
	std::size_t size() const { return data_.size(); }
	const T *device() const { return data_.data(); }
	T *deviceForWriting() { return data_.data(); }
	//! a copy in CPU memory, as the kernels started before this call leave the array. Waits for them and for the copy
	void toHost(Pinned<T> &to) const
	{
#ifdef AMREX_USE_GPU
		renewArray(to, data_.size());
		if (!data_.empty()) amrex::Gpu::dtoh_memcpy_async(to.data(), data_.data(), data_.size() * sizeof(T));
		amrex::Gpu::streamSynchronize();
#else
		to = data_;
#endif
	}

private:
#ifdef AMREX_USE_GPU
	amrex::Gpu::DeviceVector<T> data_;
#else
	Pinned<T> data_;
#endif
};

template <class FAB> class HostCopy
{
public:
	using T = typename FAB::value_type;

	//! the field as it is now, ghost cells included. Waits for the kernels that write it
	void update(const amrex::FabArray<FAB> &fa)
	{
#ifdef AMREX_USE_GPU
		const int nb = fa.local_size();
		std::size_t n = 0;
		for (int b = 0; b < nb; b++) n += fa.atLocalIdx(b).size();
		renewArray(data_, n);
		arr_.resize(nb);
		n = 0;
		amrex::Gpu::streamSynchronizeAll();
		for (int b = 0; b < nb; b++)
		{
			const FAB &f = fa.atLocalIdx(b);
			arr_[b] = amrex::makeArray4<T const>(data_.data() + n, f.box(), f.nComp());
			amrex::Gpu::dtoh_memcpy_async(data_.data() + n, f.dataPtr(), f.size() * sizeof(T));
			n += f.size();
		}
		amrex::Gpu::streamSynchronize();
#else
		fa_ = &fa;
#endif
	}

	//! the values of local box b, for CPU loops
	amrex::Array4<T const> const_array(int b) const
	{
#ifdef AMREX_USE_GPU
		return arr_[b];
#else
		return fa_->atLocalIdx(b).const_array();
#endif
	}

private:
#ifdef AMREX_USE_GPU
	Pinned<T> data_;
	std::vector<amrex::Array4<T const>> arr_;
#else
	const amrex::FabArray<FAB> *fa_ = nullptr;
#endif
};

//! where FABs that only the CPU uses should lie (a GPU build's default is memory that moves between the two sides)
inline amrex::Arena *cpuArena()
{
#ifdef AMREX_USE_GPU
	return amrex::The_Cpu_Arena();
#else
	return amrex::The_Arena();
#endif
}

} /*End namespace mycode */

#endif
