#ifndef _BoundaryTable_H_
#define _BoundaryTable_H_

/************************************************************************

	Round 3, GPU step 2 (docs/r3-gpu-port.md, section 4): the boundary
	conditions on the faces of the domain, as kernels.

	main.cpp gives the solver C++ functions of (x, y, z, t) for the
	boundary values. A GPU kernel cannot call them. So they are called on
	the CPU, once per point, and their values are kept in a table that the
	kernels read:

	BoundaryTable: for each local box and each domain face it touches, the
	    values of the face's function at the points of the box on that
	    face (one plane of values). A table is made for one field (one
	    index type, one set of six functions) on one level. It is kept
	    until the time, the grid or the sideways width changes: the
	    boundary conditions are applied many times per step at the same
	    time, and the functions depend on (x, y, z, t) alone.
	    updateOutside makes the table for boxes that reach out of the
	    domain by any number of cells (DomainGhostFill.H).

	applyDomainBC: sets the ghost value next to each domain face from the
	    interior value next to it and the table. With q the interior
	    value, g the function's value, h the cell size:
	      value given (Dirichlet)    on the face itself:  q_face = g
	                                 half a cell away:    ghost = 2 g - q
	      gradient given (Neumann)   on the face itself:  ghost = q -+ 2 h g   (q: one cell inside)
	                                 half a cell away:    ghost = q -+ h g
	    ("on the face itself": a velocity component stored on the faces of
	    this direction; - on the low side, + on the high side.)
	    The faces follow one another in the order xlo, ylo, zlo, xhi, yhi,
	    zhi, one kernel each: a later face reads edge ghost cells that an
	    earlier one has set. Within a face every point is independent.

************************************************************************/

#include <AMReX_FArrayBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <ThreadFor.H>
#include <defs.H>

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace mycode
{

class BoundaryTable
{
public:
	using Funcs = amrex::Array<BoundaryFunc, 2 * AMREX_SPACEDIM>;

	//! forget the values (a boundary function was replaced)
	void clear() { filled_ = false; }

	//! make this the table of the functions f at `time` for the boxes of fa (their index type says where the points are),
	//! each face grown sideways by ng points, or by those of them that lie in the domain (inside_only)
	void update(const amrex::FabArrayBase &fa, const amrex::Geometry &geom, const Funcs &f, amrex::Real time, int ng,
	            bool inside_only)
	{
		make(fa, geom, f, time, amrex::IntVect(ng), inside_only ? beside_inside : beside);
	}

	//! the same for boxes that may reach out of the domain: for each box of fa, grown by ng, and each domain face that it
	//! touches or crosses, the values on that face at all points of the grown box, those beside the domain included
	void updateOutside(const amrex::FabArrayBase &fa, const amrex::Geometry &geom, const Funcs &f, amrex::Real time,
	                   const amrex::IntVect &ng)
	{
		make(fa, geom, f, time, ng, outside);
	}

	//! the points of local box b on face m (xlo, ylo, zlo, xhi, yhi, zhi): the interior points next to the face, or the
	//! points on it if the field is stored on the faces of this direction; not ok() if the box does not touch the face
	const amrex::Box &plane(int b, int m) const { return faces_[b][m].box(); }
	//! the function's values there
	amrex::Array4<amrex::Real const> values(int b, int m) const { return faces_[b][m].const_array(); }

private:
	enum Planes { beside, beside_inside, outside };

	void make(const amrex::FabArrayBase &fa, const amrex::Geometry &geom, const Funcs &f, amrex::Real time,
	          const amrex::IntVect &ng, Planes planes)
	{
		const bool same_layout = ba_.size() > 0 && ba_.getRefID() == fa.boxArray().getRefID() && type_ == fa.ixType()
		                         && dm_ == fa.DistributionMap() && ng_ == ng && planes_ == planes;
		if (same_layout && filled_ && time_ == time) return;
		if (!same_layout) layout(fa, geom, ng, planes);

		const auto dx = geom.CellSizeArray();
		const auto plo = geom.ProbLoArray();
		const auto phi = geom.ProbHiArray();
		const amrex::IndexType type = type_;
		std::vector<std::pair<int, int>> todo;   //! (box, face)
		for (int b = 0; b < static_cast<int>(faces_.size()); b++)
		{
			for (int m = 0; m < 2 * AMREX_SPACEDIM; m++)
			{
				if (faces_[b][m].box().ok()) todo.emplace_back(b, m);
			}
		}
#ifdef AMREX_USE_GPU
		std::vector<amrex::FArrayBox> host(todo.size());
		for (std::size_t n = 0; n < todo.size(); n++)
		{
			host[n] = amrex::FArrayBox(faces_[todo[n].first][todo[n].second].box(), 1, amrex::The_Pinned_Arena());
		}
#endif
		//! a face of one box has about a thousand points: threads share the faces
		threadEach(static_cast<int>(todo.size()), [&](int n)
		{
			amrex::FArrayBox &face = faces_[todo[n].first][todo[n].second];
			const int m = todo[n].second, d = m % AMREX_SPACEDIM;
			const amrex::Real wall = (m < AMREX_SPACEDIM) ? plo[d] : phi[d];
			const BoundaryFunc &func = f[m];
#ifdef AMREX_USE_GPU
			amrex::Array4<amrex::Real> const &g = host[n].array();
#else
			amrex::Array4<amrex::Real> const &g = face.array();
#endif
			amrex::LoopOnCpu(face.box(), [&](int i, int j, int k)
			{
				const int c[AMREX_SPACEDIM] = {i, j, k};
				amrex::Real x[AMREX_SPACEDIM];
				for (int t = 0; t < AMREX_SPACEDIM; t++)
				{
					x[t] = (t == d) ? wall : (type.nodeCentered(t) ? plo[t] + dx[t] * c[t] : plo[t] + dx[t] * (c[t] + 0.5));
				}
				g(i, j, k) = func(x[0], x[1], x[2], time);
			});
		});
#ifdef AMREX_USE_GPU
		for (std::size_t n = 0; n < todo.size(); n++)
		{
			amrex::FArrayBox &face = faces_[todo[n].first][todo[n].second];
			amrex::Gpu::htod_memcpy_async(face.dataPtr(), host[n].dataPtr(), face.nBytes());
		}
		amrex::Gpu::streamSynchronize();   //! the pinned copies are freed now
#endif
		time_ = time;
		filled_ = true;
	}

	void layout(const amrex::FabArrayBase &fa, const amrex::Geometry &geom, const amrex::IntVect &ng, Planes planes)
	{
		ba_ = fa.boxArray();
		dm_ = fa.DistributionMap();
		type_ = fa.ixType();
		ng_ = ng;
		planes_ = planes;
		filled_ = false;
		const amrex::Box domain = amrex::convert(geom.Domain(), type_);
#ifdef AMREX_USE_GPU
		amrex::Gpu::streamSynchronize();   //! kernels may still be reading the old planes
#endif
		faces_.clear();
		faces_.resize(fa.local_size());
		for (int b = 0; b < fa.local_size(); b++)
		{
			const amrex::Box bx = fa.box(fa.IndexArray()[b]);
			const amrex::Box grown = amrex::grow(bx, ng);
			for (int m = 0; m < 2 * AMREX_SPACEDIM; m++)
			{
				const int d = m % AMREX_SPACEDIM;
				const bool low = m < AMREX_SPACEDIM;
				const int at = low ? domain.smallEnd(d) : domain.bigEnd(d);   //! the plane on or next to the face
				if (planes == outside)
				{
					//! on the face is enough if the field is stored there, else the box must reach out of the domain
					const int out = type_.nodeCentered(d) ? 0 : 1;
					if (low ? (grown.smallEnd(d) > at - out) : (grown.bigEnd(d) < at + out)) continue;
				}
				else if ((low ? bx.smallEnd(d) : bx.bigEnd(d)) != at) continue;
				amrex::Box p = grown;
				if (planes == beside_inside) p &= domain;
				p.setRange(d, at);
				faces_[b][m].resize(p, 1);
			}
		}
	}

	bool filled_ = false;
	amrex::Real time_ = 0.0;
	//! what the table was made for (the BoxArray is kept so that its id stays its own)
	amrex::BoxArray ba_;
	amrex::DistributionMapping dm_;
	amrex::IndexType type_;
	amrex::IntVect ng_{-1};
	Planes planes_ = beside;
	std::vector<std::array<amrex::FArrayBox, 2 * AMREX_SPACEDIM>> faces_;
};

//! component comp of mf: its values on (Dirichlet, face-centred) or next to the domain faces; name: for the error message;
//! sideways >= 0: only the points at most that far beside the box (less than the table holds)
inline void applyDomainBC(amrex::MultiFab &mf, int comp, const BCArray &lobc, const BCArray &hibc, const BoundaryTable &table,
                          const amrex::Geometry &geom, const std::string &name, int sideways = -1)
{
	static const char *const face_name[2 * AMREX_SPACEDIM] = {"xlo", "ylo", "zlo", "xhi", "yhi", "zhi"};
	const auto dx = geom.CellSizeArray();
	for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
	{
		const int b = mfi.LocalIndex();
		amrex::Array4<amrex::Real> const q = mf.array(mfi, comp);
		for (int m = 0; m < 2 * AMREX_SPACEDIM; m++)
		{
			if (!table.plane(b, m).ok()) continue;
			const amrex::Box p = (sideways < 0) ? table.plane(b, m) : (table.plane(b, m) & amrex::grow(mfi.validbox(), sideways));
			const int d = m % AMREX_SPACEDIM;
			const bool low = m < AMREX_SPACEDIM;
			const amrex::LinOpBCType bc = low ? lobc[d] : hibc[d];
			if (bc != amrex::LinOpBCType::Dirichlet && bc != amrex::LinOpBCType::Neumann)
			{
				amrex::Abort("invalid bc for " + name + " on " + face_name[m] + " face");
			}
			const bool value_given = (bc == amrex::LinOpBCType::Dirichlet);
			const bool on_face = mf.ixType().nodeCentered(d);
			//! one step out of the domain
			amrex::IntVect e(0);
			e[d] = low ? -1 : 1;
			const amrex::Array4<amrex::Real const> g = table.values(b, m);
			//! the outward derivative's sign and size
			const amrex::Real sh = (low ? -1.0 : 1.0) * dx[d], s2h = (low ? -2.0 : 2.0) * dx[d];

			if (on_face && value_given)
			{
				threadBoxFor(p, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { q(i, j, k) = g(i, j, k); });
			}
			else if (on_face)
			{
				threadBoxFor(p, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
				{
					q(i + e[0], j + e[1], k + e[2]) = q(i - e[0], j - e[1], k - e[2]) + s2h * g(i, j, k);
				});
			}
			else if (value_given)
			{
				threadBoxFor(p, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
				{
					q(i + e[0], j + e[1], k + e[2]) = 2.0 * g(i, j, k) - q(i, j, k);
				});
			}
			else
			{
				threadBoxFor(p, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
				{
					q(i + e[0], j + e[1], k + e[2]) = q(i, j, k) + sh * g(i, j, k);
				});
			}
		}
	}
}

} /*End namespace mycode */

#endif
