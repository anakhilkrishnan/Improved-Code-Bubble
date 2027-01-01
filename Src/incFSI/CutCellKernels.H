#ifndef _CutCellKernels_H_
#define _CutCellKernels_H_

/************************************************************************

	Round 3, GPU (docs/r3-gpu-port.md, section 8): the parts of
	incFSI::GhostCellIdentification that read and write the fields, in a
	form that runs on the CPU and as a GPU kernel.

	CutCellMark   the mask of one box next to an interface; true for a cut
	              cell
	LayerMark     the label of one outer layer; true for a cell of it
	(both for cellLists, ThreadFor.H)
	PsiBlocks     the level set around each cut cell, for the CPU code that
	              computes the intercepts

************************************************************************/

#include <AMReX_Array4.H>
#include <AMReX_MultiFab.H>

#include "HostDevice.H"
#include "KernelTools.H"
#include "ThreadFor.H"

#include <vector>

namespace mycode
{

//! a cell inside the interface gets PMask 0, or 2 if a neighbour across a face is outside: a cut cell. Writes nothing but
//! the two masks of its own cell, and the same values if it runs twice
struct CutCellMark
{
	amrex::Array4<amrex::Real const> psi;
	amrex::Array4<int> pmask, pmask_temp;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	bool operator()(int i, int j, int k) const noexcept
	{
		bool cut = false;
		if (psi(i, j, k) >= 0.0)
		{
			cut = psi(i - 1, j, k) < 0.0 || psi(i + 1, j, k) < 0.0 || psi(i, j - 1, k) < 0.0 ||
			      psi(i, j + 1, k) < 0.0 || psi(i, j, k - 1) < 0.0 || psi(i, j, k + 1) < 0.0;
			pmask(i, j, k) = cut ? 2 : 0;
		}
		pmask_temp(i, j, k) = pmask(i, j, k);
		return cut;
	}
};

//! layer 0: the cells inside the interface (PMask 0) next to a cut cell; layer n: next to a cell of layer n - 1. Writes
//! nothing but the mask of its own cell. *bad (KernelFlag) is raised where a fluid cell touches a cell inside
struct LayerMark
{
	amrex::Array4<int> pmask;
	amrex::Array4<int const> pmask_temp;
	int outer;
	int *bad;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	bool operator()(int i, int j, int k) const noexcept
	{
		if (pmask_temp(i, j, k) != 0) return false;
		bool in_layer;
		if (outer == 0)
		{
			if (pmask_temp(i + 1, j, k) == 1 || pmask_temp(i - 1, j, k) == 1 || pmask_temp(i, j + 1, k) == 1 ||
			    pmask_temp(i, j - 1, k) == 1 || pmask_temp(i, j, k + 1) == 1 || pmask_temp(i, j, k - 1) == 1)
			{
				KernelFlag::raise(bad);
			}
			in_layer = pmask_temp(i + 1, j, k) > 1 || pmask_temp(i - 1, j, k) > 1 || pmask_temp(i, j + 1, k) > 1 ||
			           pmask_temp(i, j - 1, k) > 1 || pmask_temp(i, j, k + 1) > 1 || pmask_temp(i, j, k - 1) > 1;
		}
		else
		{
			const int prev = 99 + outer;
			in_layer = pmask_temp(i + 1, j, k) == prev || pmask_temp(i - 1, j, k) == prev ||
			           pmask_temp(i, j + 1, k) == prev || pmask_temp(i, j - 1, k) == prev ||
			           pmask_temp(i, j, k + 1) == prev || pmask_temp(i, j, k - 1) == prev;
		}
		if (in_layer) pmask(i, j, k) = 100 + outer;
		return in_layer;
	}
};

//! The intercepts of a cut cell are found on the CPU from the level set within two cells. In a GPU build a kernel copies
//! these 5 x 5 x 5 values for every cut cell into memory that the CPU can read, and the CPU never touches the field
class PsiBlocks
{
public:
	//! cells: (local box, cell) of every cut cell
	void gather(const amrex::MultiFab &psi, const std::vector<CellOfBox> &cells)
	{
#ifdef AMREX_USE_GPU
		cells_.renew(cells.size());
		std::copy(cells.begin(), cells.end(), cells_.host());
		cells_.upload();
		renewArray(v_, cells.size() * NV);
		fill(psi, static_cast<int>(cells.size()));
#else
		for (int b = 0; b < psi.local_size(); b++) arr_.push_back(psi.atLocalIdx(b).const_array());
		cells_ = &cells;
#endif
	}

	//! the level set as the code for cut cell m reads it, psi(i, j, k) with the cell numbers of the field
	amrex::Array4<amrex::Real const> operator[](int m) const
	{
#ifdef AMREX_USE_GPU
		return amrex::makeArray4<amrex::Real const>(v_.data() + static_cast<std::size_t>(m) * NV, amrex::grow(amrex::Box(cells_[m].iv, cells_[m].iv), R), 1);
#else
		return arr_[(*cells_)[m].b];
#endif
	}

#ifdef AMREX_USE_GPU
	void fill(const amrex::MultiFab &psi, int n)
	{
		const auto psi_ma = psi.const_arrays();
		const CellOfBox *const cells = cells_.device();
		amrex::Real *const v = v_.data();
		amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE(int m) noexcept
		{
			const amrex::Array4<amrex::Real const> &p = psi_ma[cells[m].b];
			const amrex::IntVect c = cells[m].iv;
			amrex::Real *to = v + static_cast<std::size_t>(m) * NV;
			for (int k = c[2] - R; k <= c[2] + R; k++)
				for (int j = c[1] - R; j <= c[1] + R; j++)
					for (int i = c[0] - R; i <= c[0] + R; i++) *to++ = p.contains(i, j, k) ? p(i, j, k) : 0.0;
		});
		amrex::Gpu::streamSynchronize();
	}

private:
	static constexpr int R = 2;
	static constexpr std::size_t NV = (2 * R + 1) * (2 * R + 1) * (2 * R + 1);
	Mirrored<CellOfBox> cells_;
	Pinned<amrex::Real> v_;
#else
private:
	std::vector<amrex::Array4<amrex::Real const>> arr_;
	const std::vector<CellOfBox> *cells_ = nullptr;
#endif
};

} /*End namespace mycode */

#endif
