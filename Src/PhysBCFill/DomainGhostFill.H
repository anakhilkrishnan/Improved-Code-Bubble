#ifndef _DomainGhostFill_H_
#define _DomainGhostFill_H_

/************************************************************************

	Round 3, GPU step 2 (docs/r3-gpu-port.md, section 4.5): the ghost
	cells outside the domain, as kernels.

	AMReX's level-to-level fills (FillPatchTwoLevels, InterpFromCoarseLevel)
	call a function object that sets the ghost cells outside the domain,
	for the boxes that reach out of it. This is ours, for one velocity
	component on one level.

	The formulas. With q the value inside, g the boundary function's value
	on the face and h the cell size:
	    value given (Dirichlet)    on the face itself:  q_face = g
	                               beyond it:           ghost = 2 g - q
	    gradient given (Neumann)   beyond it:           ghost = q -+ c h g
	    (- on the low side, + on the high side; c = 2 if the field is
	    stored on the faces of this direction, else 1)
	q is the next value towards the domain (the next but one if the field
	is stored on the faces of this direction). With more than one layer of
	ghost cells it is a ghost cell itself for all layers but the first.

	The order matters. Until entry 0062 the cells were set one after the
	other: region by region (beside the six faces, then the twelve edges,
	then the eight corners), and within a region with rising i, j, k. So on
	the high side a layer uses the one just set; on the low side it uses
	what was in its neighbour before, because the neighbour comes later.
	To get the same numbers:
	  - the regions follow one another, each with a kernel of its own;
	  - in a region, the cells that depend on each other form lines normal
	    to one face. The kernel runs over the lines, all at once, and along
	    a line with rising index.
	A cell that is outside of two or three faces gets the value of the last
	one in the order xlo, ylo, zlo, xhi, yhi, zhi, as before.

	The boundary functions of main.cpp are CPU functions. A BoundaryTable
	holds their values (BoundaryTable.H).

************************************************************************/

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <BoundaryTable.H>
#include <PhysicalBCFill.H>

#include <algorithm>
#include <array>
#include <initializer_list>

namespace mycode
{

class DomainGhostFill
{
public:
	//! table_key: see PhysicalBCFill::table
	DomainGhostFill(const amrex::Geometry &geom, const PhysicalBCFill &bc, int table_key)
	: geom_(geom), bc_(&bc), key_(table_key)
	{}

	//! component icomp of mf, in its ng ghost layers (the signature is AMReX's)
	void operator()(amrex::MultiFab &mf, int icomp, int ncomp, amrex::IntVect const &ng, amrex::Real time, int /*bccomp*/)
	{
		if (geom_.isAllPeriodic()) return;
		BL_PROFILE("PhysBCFunct::()");   //! the name that AMReX's own class has
		AMREX_ALWAYS_ASSERT(ncomp == 1 && mf.ixType() == bc_->ixType());

		BoundaryTable &table = bc_->table(key_);
		table.updateOutside(mf, geom_, bc_->funcs(), time, ng);

		const amrex::Box domain = amrex::convert(geom_.Domain(), mf.ixType());
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
		for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
		{
			const amrex::Box bx = amrex::grow(mfi.validbox(), ng);
			const amrex::IntVect len = bx.length();
			amrex::Box gdomain = domain;
			for (int d = 0; d < AMREX_SPACEDIM; ++d)
			{
				if (geom_.isPeriodic(d)) gdomain.grow(d, len[d]);
			}
			if (gdomain.contains(bx)) continue;

			const Target to{mf.array(mfi, icomp), &table, mfi.LocalIndex(), domain};
			//! the region outside of the faces in the list (0, 1, 2: low side of x, y, z; 3, 4, 5: high side), as AMReX
			//! cuts it: for a field that is stored on the faces it includes the points on the face
			auto fill = [&](std::initializer_list<int> list)
			{
				Faces faces;
				amrex::Box b = gdomain;
				for (const int m : list)
				{
					b = (m < 3) ? amrex::adjCellLo(b, m, len[m]) : amrex::adjCellHi(b, m - 3, len[m - 3]);
					faces.m[faces.n++] = m;
				}
				std::sort(faces.m.begin(), faces.m.begin() + faces.n);
				b = amrex::convert(b, mf.ixType()) & bx;
				if (b.ok()) region(to, faces, b);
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
	}

	struct Target
	{
		amrex::Array4<amrex::Real> q;
		const BoundaryTable *table;
		int b;               //!< local number of the box
		amrex::Box domain;   //!< of the field's index type
	};
	struct Faces
	{
		std::array<int, 3> m{};   //!< rising
		int n = 0;
	};

	//! the cells of b, which are outside of all the faces listed: the last one decides (public: holds kernels)
	void region(const Target &to, const Faces &faces, const amrex::Box &b) const
	{
		const int m = faces.m[faces.n - 1], d = m % AMREX_SPACEDIM;
		const bool low = m < AMREX_SPACEDIM, value_given = isDirichlet(m), on_face = b.ixType().nodeCentered(d);
		const amrex::Array4<amrex::Real> q = to.q;
		const amrex::Array4<amrex::Real const> g = to.table->values(to.b, m);
		const int at = low ? to.domain.smallEnd(d) : to.domain.bigEnd(d);   //! the table's plane

		//! the points on the face itself, if the field is stored there, and those beyond it. In the order of rising i, j, k
		//! the former come first on the high side and last on the low side
		amrex::Box beyond = b, on;
		if (on_face && b.smallEnd(d) <= at && b.bigEnd(d) >= at)
		{
			on = b;
			on.setRange(d, at);
			if (low) beyond.setBig(d, at - 1);
			else     beyond.setSmall(d, at + 1);
		}
		const auto set_on_face = [&]()
		{
			if (!on.ok()) return;
			if (value_given)
			{
				setValues(on, q, g);
			}
			else if (faces.n > 1)
			{
				//! a given gradient sets nothing on the face itself: the face before this one decides
				Faces rest = faces;
				rest.n--;
				region(to, rest, on);
			}
		};

		if (!low) set_on_face();
		if (beyond.ok())
		{
			//! points on a face of another direction n, where the field is stored: a given value there wins if that face
			//! comes later in the order
			int n = -1;
			for (int t = 0; t < AMREX_SPACEDIM; t++)
			{
				if (t != d && b.ixType().nodeCentered(t)) n = t;
			}
			bool lo_wins = false, hi_wins = false;
			int lo_at = 0, hi_at = 0;
			amrex::Array4<amrex::Real const> g_lo, g_hi;
			if (n >= 0 && !geom_.isPeriodic(n))
			{
				lo_at = to.domain.smallEnd(n);
				hi_at = to.domain.bigEnd(n);
				lo_wins = n > m && b.smallEnd(n) <= lo_at && b.bigEnd(n) >= lo_at && isDirichlet(n);
				hi_wins = n + 3 > m && b.smallEnd(n) <= hi_at && b.bigEnd(n) >= hi_at && isDirichlet(n + 3);
				if (lo_wins) g_lo = to.table->values(to.b, n);
				if (hi_wins) g_hi = to.table->values(to.b, n + 3);
			}
			const int in = (low ? 1 : -1) * (on_face ? 2 : 1);   //! the way to q
			const amrex::Real h = geom_.CellSize(d);
			const amrex::Real ch = (low ? -1.0 : 1.0) * (on_face ? 2.0 * h : h);
			const int first = beyond.smallEnd(d), last = beyond.bigEnd(d);
			amrex::Box lines = beyond;
			lines.setBig(d, first);
			amrex::ParallelFor(lines, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
			{
				amrex::IntVect p(AMREX_D_DECL(i, j, k));
				for (int s = first; s <= last; s++)
				{
					p[d] = s;
					if (lo_wins && p[n] == lo_at)
					{
						q(p) = g_lo(p);
					}
					else if (hi_wins && p[n] == hi_at)
					{
						q(p) = g_hi(p);
					}
					else
					{
						amrex::IntVect from(p), face(p);
						from[d] += in;
						face[d] = at;
						q(p) = value_given ? 2.0 * g(face) - q(from) : q(from) + ch * g(face);
					}
				}
			});
		}

		if (low) set_on_face();
	}

	static void setValues(const amrex::Box &b, amrex::Array4<amrex::Real> const &q, amrex::Array4<amrex::Real const> const &g)
	{
		amrex::ParallelFor(b, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { q(i, j, k) = g(i, j, k); });
	}

private:
	bool isDirichlet(int m) const
	{
		const amrex::LinOpBCType bc = (m < AMREX_SPACEDIM) ? bc_->loBC()[m] : bc_->hiBC()[m - AMREX_SPACEDIM];
		if (bc != amrex::LinOpBCType::Dirichlet && bc != amrex::LinOpBCType::Neumann)
		{
			static const char *const name[2 * AMREX_SPACEDIM] = {"xlo", "ylo", "zlo", "xhi", "yhi", "zhi"};
			amrex::Abort(std::string("DomainGhostFill: invalid bc on ") + name[m] + " face");
		}
		return bc == amrex::LinOpBCType::Dirichlet;
	}

	amrex::Geometry geom_;
	const PhysicalBCFill *bc_;
	int key_;
};

} /*End namespace mycode */

#endif
