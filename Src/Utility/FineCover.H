#ifndef _FineCover_H_
#define _FineCover_H_

/************************************************************************

	Mark the coarse cells of a box whose fine cell 2*cell (refinement
	ratio 2) lies in the fine BoxArray, using box intersections instead of
	one BoxArray::contains(2*cell) search per cell. Gives exactly the cells
	for which fba.contains(2*cell) is true (no alignment assumption).

************************************************************************/

#include <AMReX_BoxArray.H>
#include <AMReX_Array4.H>
#include <vector>

namespace mycode
{

namespace finecover_detail
{
	inline int floorDiv2(int a) { return (a >= 0) ? a / 2 : -((-a + 1) / 2); }
	inline int ceilDiv2(int a) { return -floorDiv2(-a); }
}

/**
 * @brief the coarse cells c in bx with fba.contains(2*c), as a list of boxes that do not overlap (the boxes of fba do
 *        not): for loops that run as kernels, one per box
 *
 * @param fba : fine level BoxArray
 * @param bx  : coarse box
 */
inline std::vector<amrex::Box> fineCoveredBoxes(const amrex::BoxArray &fba, const amrex::Box &bx)
{
	using namespace finecover_detail;
	std::vector<amrex::Box> boxes;
	if (fba.empty() || !bx.ok()) return boxes;

	const amrex::Box fbx = amrex::refine(bx, 2);
	const std::vector<std::pair<int, amrex::Box>> isects = fba.intersections(fbx);
	for (const auto &is : isects)
	{
		const amrex::Box &fb = is.second;
		//! coarse cells c with 2*c inside fb
		amrex::IntVect lo(AMREX_D_DECL(ceilDiv2(fb.smallEnd(0)), ceilDiv2(fb.smallEnd(1)), ceilDiv2(fb.smallEnd(2))));
		amrex::IntVect hi(AMREX_D_DECL(floorDiv2(fb.bigEnd(0)), floorDiv2(fb.bigEnd(1)), floorDiv2(fb.bigEnd(2))));
		amrex::Box cb(lo, hi);
		cb &= bx;
		if (cb.ok()) boxes.push_back(cb);
	}
	return boxes;
}

/**
 * @brief for every coarse cell c in bx with fba.contains(2*c): call f(i, j, k), on the CPU
 */
template <typename F>
void forEachFineCovered(const amrex::BoxArray &fba, const amrex::Box &bx, F &&f)
{
	for (const amrex::Box &cb : fineCoveredBoxes(fba, bx))
	{
		const auto clo = amrex::lbound(cb);
		const auto chi = amrex::ubound(cb);
		for (int k = clo.z; k <= chi.z; ++k)
			for (int j = clo.y; j <= chi.y; ++j)
				for (int i = clo.x; i <= chi.x; ++i)
					f(i, j, k);
	}
}

} /*End namespace mycode */

#endif
