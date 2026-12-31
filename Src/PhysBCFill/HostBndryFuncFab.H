#ifndef _HostBndryFuncFab_H_
#define _HostBndryFuncFab_H_

/************************************************************************

	Round 3, GPU step 2 (docs/r3-gpu-port.md, section 4.5).

	AMReX's level-to-level fill (FillPatchTwoLevels, InterpFromCoarseLevel)
	asks for a function that sets the ghost cells outside the domain, for
	the boxes that touch it. PhysicalBCFill is ours. It is called cell by
	cell through amrex::GpuBndryFuncFab, which in a GPU build runs it in a
	kernel. PhysicalBCFill cannot run there: it calls the boundary functions
	of main.cpp, which are CPU functions.

	HostBndryFuncFab takes the place of GpuBndryFuncFab in GPU builds and
	runs the same loops on the CPU: the ghost cells beside the six faces of
	the domain, then the twelve edges, then the eight corners, in the order
	of AMReX's own CPU version. (The order matters: with more than one layer
	of ghost cells a cell reads its neighbour further in, which may not be
	set yet.) The array must be readable by the CPU, as all fields are for
	now in a GPU build (amrex.the_arena_is_managed = 1).

	CPU builds use GpuBndryFuncFab as before: BndryFuncFab<F> is the one
	that fits the build.

************************************************************************/

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_PhysBCFunct.H>

#include <initializer_list>

namespace mycode
{

template <class F>
class HostBndryFuncFab
{
public:
	HostBndryFuncFab() = default;
	HostBndryFuncFab(F const &f) : f_(f) {}

	void operator()(amrex::Box const &bx, amrex::FArrayBox &dest, int dcomp, int numcomp, amrex::Geometry const &geom,
	                amrex::Real time, const amrex::Vector<amrex::BCRec> &bcr, int bcomp, int orig_comp)
	{
		const amrex::IntVect len = bx.length();
		const amrex::IndexType type = bx.ixType();
		amrex::Box gdomain = amrex::convert(geom.Domain(), type);
		for (int d = 0; d < AMREX_SPACEDIM; ++d)
		{
			if (geom.isPeriodic(d)) gdomain.grow(d, len[d]);
		}
		if (gdomain.contains(bx)) return;

		amrex::Gpu::streamSynchronize();   //! kernels may still be writing the interior
		amrex::Array4<amrex::Real> const &fab = dest.array();
		const auto geomdata = geom.data();
		const amrex::BCRec *bcr_p = bcr.data() + bcomp;

		//! the cells of bx outside the faces in the list (0, 1, 2: low side of x, y, z; 3, 4, 5: high side)
		auto fill = [&](std::initializer_list<int> faces)
		{
			amrex::Box b = gdomain;
			for (const int m : faces) b = (m < 3) ? amrex::adjCellLo(b, m, len[m]) : amrex::adjCellHi(b, m - 3, len[m - 3]);
			b = amrex::convert(b, type) & bx;
			if (!b.ok()) return;
			amrex::LoopOnCpu(b, [&](int i, int j, int k)
			{
				f_(amrex::IntVect(i, j, k), fab, dcomp, numcomp, geomdata, time, bcr_p, 0, orig_comp);
			});
		};
		for (int m = 0; m < 6; m++) fill({m});
		for (int d1 = 0; d1 < 2; d1++)
		{
			for (int d2 = d1 + 1; d2 < 3; d2++)
			{
				fill({d1, d2});
				fill({d1 + 3, d2});
				fill({d1, d2 + 3});
				fill({d1 + 3, d2 + 3});
			}
		}
		for (int c = 0; c < 8; c++) fill({(c & 1) ? 3 : 0, (c & 2) ? 4 : 1, (c & 4) ? 5 : 2});
	}

private:
	F f_;
};

#ifdef AMREX_USE_GPU
template <class F> using BndryFuncFab = HostBndryFuncFab<F>;
#else
template <class F> using BndryFuncFab = amrex::GpuBndryFuncFab<F>;
#endif

} /*End namespace mycode */

#endif
