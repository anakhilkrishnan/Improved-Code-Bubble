#ifndef _SpecialRows_H_
#define _SpecialRows_H_

/************************************************************************

	Round 3, GPU step 5, second part (docs/r3-gpu-port.md, section 8.19):
	the special rows of the pressure matrix as kernels. GPU builds only; a
	CPU build makes the same rows in MLPoisson::solve (build_row there).

	A special row is the row of a fluid cell next to a cut cell, to a
	coarse/fine boundary or to the domain's boundary. Each of the cell's
	six faces adds its part, in the order W, S, F, E, N, B, and parts with
	the same column are added up in that order, as on the CPU.

	What the faces need, where kernels can read it:

	FaceStencils   the faces at a coarse/fine boundary. What such a face
	               adds depends on the grids alone: 11 numbers next to the
	               coarser level, up to 48 next to the finer one. The CPU
	               makes them once after a regrid, for all of this rank's
	               faces, those of cells inside an interface included: the
	               interface may uncover them later.
	CutView        the cut cells of one interface with the weights of
	               their pressure fits (CutFits, FitStore.H).
	SpecialBox     one box: masks and numbers (RowKind) and the values of
	               the boundary functions at its domain faces.

	Merging. A cut cell adds up to 729 entries, and a row next to three of
	them meets most columns three times. Two ways to find the entry of a
	column, as on the CPU, where a hash table does it:
	  - rows without a coarse/fine face: every entry belongs to a cell
	    within 5 cells of the row's own. A table of these 11^3 cells says
	    which entry it is. Counting needs one bit per cell.
	  - the others: a search through the entries so far. They are few
	    (usually below 60). Their number is known only when they are made,
	    so they are made in a scratch array and then copied.

	Steps of makeSpecialRows: count (or bound) the entries of every row;
	make the rows with a coarse/fine face in the scratch array; give every
	row its place (DeviceRows::place); make the others in place.

************************************************************************/

#ifdef AMREX_USE_GPU

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Scan.H>

#include "DeviceRows.H"
#include "FitStore.H"
#include "HostDevice.H"
#include "KernelTools.H"

#include <cstdint>
#include <vector>

namespace mycode
{

//! what one face at a coarse/fine boundary adds to its cell's row: n entries from `at` on, and a part of the right-hand side
struct FaceStencil
{
	amrex::Long at;
	int n;
	int fine;              //!< 1: the finer level is beyond the face: the row's own cell gets the face's coefficient first
	amrex::Real source;
};

//! the coarse/fine faces of one level, box after box (begin), within a box by cell and face (key)
struct FaceStencils
{
	Mirrored<int> begin;
	Mirrored<amrex::Long> key;
	Mirrored<FaceStencil> st;
	Mirrored<CellNumber> cols;
	Mirrored<amrex::Real> vals;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	static amrex::Long keyOf(const amrex::Box &bx, const amrex::IntVect &iv, int f) noexcept { return 6 * bx.index(iv) + f; }

	void upload()
	{
		begin.upload();
		key.upload();
		st.upload();
		cols.upload();
		vals.upload();
	}
};

struct CutView
{
	const CutFitCell *cell;
	const int *begin;      //!< the cells of box b are begin[b] ... begin[b + 1] - 1, in loop order
	const double *w, *P;   //!< weights of the ghost pressure, and the interface pressure at each crossing

	//! the number of cell iv of box b in the list, or -1
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	int find(int b, const amrex::IntVect &iv) const noexcept
	{
		int lo = begin[b], hi = begin[b + 1];
		while (lo < hi)
		{
			const int mid = lo + (hi - lo) / 2;
			const amrex::IntVect &c = cell[mid].iv;
			const bool before = (c[2] != iv[2]) ? (c[2] < iv[2]) : (c[1] != iv[1]) ? (c[1] < iv[1]) : (c[0] < iv[0]);
			if (before) lo = mid + 1;
			else hi = mid;
		}
		return (lo < begin[b + 1] && cell[lo].iv == iv) ? lo : -1;
	}
};

struct SpecialBox
{
	RowKind kd;
	amrex::Array4<amrex::Real const> g[6];   //!< per domain face: the boundary function's values at the cells next to it
};

//! entries of the row being made. pos: for each of the 11^3 cells around `o`, 1 + the number of its entry, or 0; nullptr:
//! entries are found by a search
struct RowWriter
{
	static constexpr int R = 5, W = 2 * R + 1, W3 = W * W * W;
	HYPRE_BigInt *cols;
	amrex::Real *vals;
	std::uint16_t *pos;
	amrex::IntVect o;
	int n = 0;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	static int blockIndex(const amrex::IntVect &o, const amrex::IntVect &iv) noexcept
	{
		return (iv[0] - o[0] + R) + W * ((iv[1] - o[1] + R) + W * (iv[2] - o[2] + R));
	}
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	void append(HYPRE_BigInt col, amrex::Real v) noexcept
	{
		cols[n] = col;
		vals[n] = v;
		n++;
	}
	//! add v to the entry of column col, or append it
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	void add(HYPRE_BigInt col, amrex::Real v) noexcept
	{
		for (int q = 0; q < n; q++)
		{
			if (cols[q] == col)
			{
				vals[q] += v;
				return;
			}
		}
		append(col, v);
	}
	//! the same for a cell of the row's own level, whose column is col
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	void addCell(const amrex::IntVect &iv, HYPRE_BigInt col, amrex::Real v) noexcept
	{
		if (!pos)
		{
			add(col, v);
			return;
		}
		std::uint16_t &p = pos[blockIndex(o, iv)];
		if (p) vals[p - 1] += v;
		else
		{
			append(col, v);
			p = static_cast<std::uint16_t>(n);
		}
	}
};

//! one level, for the kernels
struct SpecialLevel
{
	amrex::GpuArray<amrex::Real, 7> coeff;   //!< the diagonal, then the six faces W, S, F, E, N, B
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx;
	amrex::GpuArray<int, 6> value_given;     //!< 1: Dirichlet, 0: Neumann, in the order of the faces
	int r;                                   //!< a cut cell's stencil reaches this far
	const SpecialBox *box;
	//! coarse/fine faces
	const int *fbegin;
	const amrex::Long *fkey;
	const FaceStencil *fst;
	const CellNumber *fcols;
	const amrex::Real *fvals;
	//! cut cells
	int n_if;
	const CutView *cut;

	enum Face { at_domain, at_level, at_cut, regular };

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	Face face(const RowKind &kd, const amrex::IntVect &nb) const noexcept
	{
		if (!kd.domain.contains(nb)) return at_domain;
		if (kd.cover(nb) == 0 || kd.cfmask(nb) == CFMask::covered) return at_level;
		return (kd.mask(nb) == 2) ? at_cut : regular;
	}
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	static amrex::IntVect neighbour(const amrex::IntVect &iv, int f) noexcept
	{
		amrex::IntVect nb(iv);
		nb.shift(f % 3, f >= 3 ? 1 : -1);
		return nb;
	}
	//! the stencil of face f of cell iv of box b, or -1 (which would be an error)
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	int findFace(int b, const amrex::IntVect &iv, int f) const noexcept
	{
		const amrex::Long k = FaceStencils::keyOf(box[b].kd.bx, iv, f);
		int lo = fbegin[b], hi = fbegin[b + 1];
		while (lo < hi)
		{
			const int mid = lo + (hi - lo) / 2;
			if (fkey[mid] < k) lo = mid + 1;
			else hi = mid;
		}
		return (lo < fbegin[b + 1] && fkey[lo] == k) ? lo : -1;
	}
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	static bool pinned(const RowKind &kd, const SpecialCell &c) noexcept
	{
		return kd.pin && (kd.pin_at_point ? (c.iv == kd.pin_iv) : (c.row == kd.pin_row));
	}

	//! the number of entries of cell c's row; if it has a coarse/fine face: minus a number that is at least as large
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	int count(const SpecialCell &c, int *bad) const noexcept
	{
		const RowKind &kd = box[c.box].kd;
		if (pinned(kd, c)) return 1;
		int bound = 1;
		bool linear = false;
		for (int f = 0; f < 6; f++)
		{
			const amrex::IntVect nb = neighbour(c.iv, f);
			const Face w = face(kd, nb);
			if (w == at_level)
			{
				linear = true;
				const int s = findFace(c.box, c.iv, f);
				if (s < 0) KernelFlag::raise(bad);
				else bound += fst[s].n;
			}
			else if (w == regular) bound++;
			else if (w == at_cut)
			{
				for (int i = 0; i < n_if; i++)
				{
					const int q = cut[i].find(c.box, nb);
					if (q >= 0) bound += cut[i].cell[q].N;
				}
			}
		}
		if (linear) return -bound;

		constexpr int NW = (RowWriter::W3 + 31) / 32;
		std::uint32_t seen[NW] = {};
		int n = 0;
		auto see = [&](const amrex::IntVect &iv)
		{
			const int t = RowWriter::blockIndex(c.iv, iv);
			const std::uint32_t bit = std::uint32_t(1) << (t & 31);
			if (!(seen[t >> 5] & bit)) n++;
			seen[t >> 5] |= bit;
		};
		see(c.iv);
		for (int f = 0; f < 6; f++)
		{
			const amrex::IntVect nb = neighbour(c.iv, f);
			const Face w = face(kd, nb);
			if (w == regular) see(nb);
			else if (w == at_cut)
			{
				bool any = false;
				for (int i = 0; i < n_if && !any; i++) any = cut[i].find(c.box, nb) >= 0;
				if (!any) continue;
				for (int k = nb[2] - r; k <= nb[2] + r; k++)
					for (int j = nb[1] - r; j <= nb[1] + r; j++)
						for (int i = nb[0] - r; i <= nb[0] + r; i++)
							if (kd.mask(i, j, k) == 1 && kd.cover(i, j, k) != 0) see(amrex::IntVect(AMREX_D_DECL(i, j, k)));
			}
		}
		return n;
	}

	//! the row of cell c, written through w; b: its right-hand side. *bad is raised for a value that hypre must not get
	//! (RowKind::check) and if the stored fit of a cut cell does not match the masks
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	void make(const SpecialCell &c, RowWriter &w, amrex::Real &b, int *bad) const noexcept
	{
		const RowKind &kd = box[c.box].kd;
		const HYPRE_BigInt P = c.row;
		if (pinned(kd, c))
		{
			//! pinned row: identity, x = its current value, b = 0
			w.append(P, 1.0);
			b = 0.0;
			return;
		}
		w.addCell(c.iv, P, coeff[0]);
		amrex::Real source = c.b * kd.scale;
		for (int f = 0; f < 6; f++)
		{
			const amrex::IntVect nb = neighbour(c.iv, f);
			const amrex::Real a = coeff[1 + f];
			const Face kind = face(kd, nb);
			if (kind == regular) w.addCell(nb, kd.cellid(nb), a);
			else if (kind == at_domain)
			{
				const int dir = f % 3;
				const amrex::Real P_b = box[c.box].g[f](c.iv);
				if (value_given[f])
				{
					//! P_w = 2*P_b - P_p
					w.addCell(c.iv, P, -a);
					source += -2.0 * P_b * a;
				}
				else
				{
					//! low side: P_w = P_p - dx * P_b; high side: P_e = P_p + dx * P_b
					w.addCell(c.iv, P, a);
					if (f >= 3) source += -P_b * dx[dir] * a;
					else        source += P_b * dx[dir] * a;
				}
			}
			else if (kind == at_level)
			{
				const int s = findFace(c.box, c.iv, f);
				if (s < 0) continue;   //! (reported by count)
				const FaceStencil &st = fst[s];
				if (st.fine) w.add(P, a);
				for (int q = 0; q < st.n; q++) w.add(fcols[st.at + q], fvals[st.at + q]);
				source += st.source;
			}
			else
			{
				//! the ghost pressure of the cut cell, for every interface that has it: a sum over the crossings, known
				//! from the interface pressure, and over the stencil cells
				for (int s = 0; s < n_if; s++)
				{
					const int q = cut[s].find(c.box, nb);
					if (q < 0) continue;
					const CutFitCell &cc = cut[s].cell[q];
					const double *const wts = cut[s].w + cc.w0, *const Pi = cut[s].P + static_cast<std::size_t>(cutfit::MAXC) * q;
					for (int i = 0; i < cc.m; i++) source += -wts[i] * Pi[i] * a;
					int t = cc.m;
					for (int k = nb[2] - r; k <= nb[2] + r; k++)
						for (int j = nb[1] - r; j <= nb[1] + r; j++)
							for (int i = nb[0] - r; i <= nb[0] + r; i++)
								if (kd.mask(i, j, k) == 1 && kd.cover(i, j, k) != 0 && t < cc.m + cc.N)
									w.addCell(amrex::IntVect(AMREX_D_DECL(i, j, k)), kd.cellid(i, j, k), wts[t++] * a);
					if (t != cc.m + cc.N) KernelFlag::raise(bad);
				}
			}
		}
		b = source;
		if (kd.check)
		{
			bool ok = RowKind::finite(b) && RowKind::finite(c.x);
			for (int q = 0; q < w.n; q++) ok = ok && RowKind::finite(w.vals[q]) && w.cols[q] >= 0;
			if (!ok) KernelFlag::raise(bad);
		}
	}
};

//! to[to + i] = from[from + i], i < n, for several pieces
struct Piece
{
	amrex::Long from, to;
	int n;
};
inline void scatterPieces(int n, const Piece *piece, const double *from, double *to)
{
	amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE(int q) noexcept
	{
		for (int i = 0; i < piece[q].n; i++) to[piece[q].to + i] = from[piece[q].from + i];
	});
}

//! the special rows that rb.mark() has listed. lev: in GPU memory, one per level. False: a value that hypre must not get
//! (the CPU then makes the rows again, finds the cell and says which)
inline bool makeSpecialRows(DeviceRows &rb, const SpecialLevel *lev)
{
	const int ns = rb.nSpecial();
	const SpecialCell *const cell = rb.special();
	KernelFlag bad;
	int *const bad_p = bad.ptr();

	//! sizes; a row with a coarse/fine face: minus the room that it needs
	amrex::Gpu::DeviceVector<HYPRE_Int> size(ns);
	HYPRE_Int *const n = size.data();
	amrex::ParallelFor(ns, [=] AMREX_GPU_DEVICE(int q) noexcept { n[q] = lev[cell[q].level].count(cell[q], bad_p); });

	//! the rows with a coarse/fine face, in the scratch array
	amrex::Gpu::DeviceVector<amrex::Long> scratch_at(ns);
	amrex::Long *const at = scratch_at.data();
	const amrex::Long room = amrex::Scan::PrefixSum<amrex::Long>(ns,
		[=] AMREX_GPU_DEVICE(int q) -> amrex::Long { return n[q] < 0 ? -n[q] : 0; },
		[=] AMREX_GPU_DEVICE(int q, amrex::Long const &s) { at[q] = (n[q] < 0) ? s : -1; },
		amrex::Scan::Type::exclusive);
	if (bad.raised()) return false;
	amrex::Gpu::DeviceVector<HYPRE_BigInt> scratch_cols(room);
	amrex::Gpu::DeviceVector<amrex::Real> scratch_vals(room);
	HYPRE_BigInt *const tcols = scratch_cols.data();
	amrex::Real *const tvals = scratch_vals.data();
	const HYPRE_BigInt first = rb.firstRow();
	amrex::Real *const b = rb.bvals();
	amrex::ParallelFor(ns, [=] AMREX_GPU_DEVICE(int q) noexcept
	{
		if (at[q] < 0) return;
		const SpecialCell &c = cell[q];
		RowWriter w{tcols + at[q], tvals + at[q], nullptr, c.iv};
		lev[c.level].make(c, w, b[c.row - first], bad_p);
		n[q] = w.n;
	});

	//! every row's place; then the others, in place
	rb.place(n);
	const amrex::Long *const begin = rb.begin();
	HYPRE_BigInt *const cols = rb.cols();
	amrex::Real *const vals = rb.vals();
	amrex::ParallelFor(ns, [=] AMREX_GPU_DEVICE(int q) noexcept
	{
		const SpecialCell &c = cell[q];
		const amrex::Long e = begin[c.row - first];
		if (at[q] >= 0)
		{
			for (int i = 0; i < n[q]; i++)
			{
				cols[e + i] = tcols[at[q] + i];
				vals[e + i] = tvals[at[q] + i];
			}
			return;
		}
		std::uint16_t pos[RowWriter::W3] = {};
		RowWriter w{cols + e, vals + e, pos, c.iv};
		lev[c.level].make(c, w, b[c.row - first], bad_p);
		if (w.n != n[q]) KernelFlag::raise(bad_p);
	});
	const bool good = !bad.raised();   //! (waits for the kernels)
	rb.ready();
	return good;
}

} /*End namespace mycode */

#endif
#endif
