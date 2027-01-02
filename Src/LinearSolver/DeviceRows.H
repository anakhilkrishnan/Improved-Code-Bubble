#ifndef _DeviceRows_H_
#define _DeviceRows_H_

/************************************************************************

	Round 3, GPU step 5 (docs/r3-gpu-port.md, section 8): the matrix rows
	of a solve, built where hypre reads them.

	RowKind      what kind of row a cell has. Nearly all rows are regular:
	             seven numbers that follow from the cell alone. Cells that
	             are not fluid get an identity row. A few per cent are
	             special: next to a cut cell, to a coarse/fine boundary or
	             to the domain's boundary. Used by the CPU build as well
	             (MLPoisson::solve, "mark, count, fill").
	DeviceRows   GPU builds only. The matrix, the right-hand side and the
	             first guess in GPU memory, in the layout of
	             HYPRE_IJMatrixSetValues. mark() notes the sizes of the
	             regular and identity rows and lists the special cells.
	             place() gives every row its place, from the sizes of the
	             special rows, and writes the others. The special rows are
	             made by kernels too (MLPoisson/SpecialRows.H), or by the
	             CPU, from which finish() takes them.

	A row's place follows from its number: row number P of this rank is
	row P - ilower of the arrays. So no order of the cells matters, and
	the rows are the same as the CPU build's (there they stand in the order
	of the cells; hypre sorts them by number in both cases).

************************************************************************/

#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Scan.H>

#include "IJRowBuffer.H"
#include "CFMask.H"
#include "HostDevice.H"
#include "KernelTools.H"
#include "MLTraverseIndex.H"

#include <limits>
#include <vector>

namespace mycode
{

enum : unsigned char { row_none = 0, row_identity, row_regular, row_special };

//! the kind of row of cell (i, j, k) of one box, with the box's arrays
struct RowKind
{
	amrex::Box bx, inner, domain;      //!< the box, its cells whose six neighbours are all in it, and the domain
	amrex::Array4<int const> mask, cfmask;
	amrex::Array4<int const> cover;    //!< not 0: the level's grids cover the cell (the box and one cell around it)
	amrex::Array4<CellNumber const> cellid;
	amrex::Array4<amrex::Real const> phi, rhs;
	amrex::Real scale;                 //!< h^2, by which the equation is multiplied
	bool numbered;                     //!< cells that are not fluid have a number too, and get an identity row
	bool check;                        //!< hypre must not get infinite or undefined values (hypre_inputs_check)
	bool coeff_ok;                     //!< the coefficients are finite
	bool pin, pin_at_point;            //!< a singular system: one row is pinned, given by its cell or by its number
	amrex::IntVect pin_iv;
	CellNumber pin_row;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	unsigned char operator()(int i, int j, int k) const noexcept
	{
		if (cfmask(i, j, k) == CFMask::covered) return row_none;
		//! non-fluid cell (inside the interface / cut cell): decoupled identity row, x = 0, b = 0
		if (mask(i, j, k) != 1) return numbered ? row_identity : row_none;
		if (pin && (pin_at_point ? (i == pin_iv[0] && j == pin_iv[1] && k == pin_iv[2]) : cellid(i, j, k) == pin_row)) return row_special;
		//! next to the box's surface: is the neighbour in the domain and on this level's grids?
		if (!inner.contains(i, j, k))
		{
			for (int f = 0; f < 6; f++)
			{
				amrex::IntVect nb(AMREX_D_DECL(i, j, k));
				nb.shift(f % 3, f >= 3 ? 1 : -1);
				if (!bx.contains(nb) && !(domain.contains(nb) && cover(nb) != 0)) return row_special;
			}
		}
		if (other(i - 1, j, k) || other(i + 1, j, k) || other(i, j - 1, k) || other(i, j + 1, k) ||
		    other(i, j, k - 1) || other(i, j, k + 1)) return row_special;
		//! a value that hypre must not get: the code for special rows finds it, reports it and stops
		if (check && !(coeff_ok && cellid(i, j, k) >= 0 && finite(rhs(i, j, k) * scale) && finite(phi(i, j, k)))) return row_special;
		return row_regular;
	}

	//! false for an infinite value and for nan
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	static bool finite(amrex::Real v) noexcept { return amrex::Math::abs(v) <= std::numeric_limits<amrex::Real>::max(); }

private:
	//! a neighbour that is not simply another unknown: a cut cell, a cell covered by the finer level, a cell without number
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	bool other(int i, int j, int k) const noexcept
	{
		return mask(i, j, k) == 2 || cfmask(i, j, k) == CFMask::covered || cellid(i, j, k) < 0;
	}
};

#ifdef AMREX_USE_GPU

//! a cell with a special row: its box (local number), its number, and the values that its row needs from the fields
struct SpecialCell
{
	amrex::IntVect iv;
	int level, box;
	CellNumber row;
	amrex::Real x, b;   //!< solution and right-hand side (not multiplied by h^2)
};

//! the special rows as the CPU has built them: row q has n[q] entries from at[q] on
struct SpecialRows
{
	Mirrored<HYPRE_Int> n;
	Mirrored<amrex::Long> at;
	Mirrored<HYPRE_BigInt> row, cols;
	Mirrored<amrex::Real> b, vals;

	void renew(std::size_t nrows, std::size_t nentries)
	{
		n.renew(nrows);
		at.renew(nrows);
		row.renew(nrows);
		b.renew(nrows);
		cols.renew(nentries);
		vals.renew(nentries);
	}
	void upload()
	{
		n.upload();
		at.upload();
		row.upload();
		b.upload();
		cols.upload();
		vals.upload();
	}
};

class DeviceRows
{
public:
	//! start a new matrix: this rank owns rows (and columns) ilower ... iupper
	void reset(HYPRE_BigInt ilower, HYPRE_BigInt iupper)
	{
		ilower_ = ilower;
		n_ = static_cast<int>(iupper - ilower + 1);
		levels_.clear();
		filled_ = false;
	}

	//! the cells of the next level. kinds: per local box; coeff: the diagonal, then the six faces W, S, F, E, N, B. fa: any
	//! field on the level's grids
	void addLevel(const amrex::MultiFab &fa, std::vector<RowKind> const &kinds, amrex::GpuArray<amrex::Real, 7> const &coeff)
	{
		levels_.emplace_back();
		Level &L = levels_.back();
		L.fa = &fa;
		L.coeff = coeff;
		L.kinds.renew(kinds.size());
		std::copy(kinds.begin(), kinds.end(), L.kinds.host());
		L.kinds.upload();
	}

	//! after the last addLevel: notes the size of every regular and identity row with its values of x and b, and lists the
	//! cells with special rows in the order of their rows: level after level, box after box, cell after cell
	void mark()
	{
		ncols_.resize(n_);
		x_.resize(n_);
		b_.resize(n_);
		KernelFlag bad;
		clear();
		for (const Level &L : levels_) markLevel(L, bad.ptr());
		amrex::Gpu::DeviceVector<int> place(n_);
		const int n = countSpecial(place.data());
		if (bad.raised()) amrex::Abort("MLPoisson: a fluid cell has no row number");
		special_.resize(n);
		for (std::size_t l = 0; l < levels_.size(); l++) listLevel(levels_[l], static_cast<int>(l), place.data(), special_.data());
		amrex::Gpu::streamSynchronize();
	}

	//! the cells with special rows, for kernels and for the CPU
	int nSpecial() const { return static_cast<int>(special_.size()); }
	const SpecialCell *special() const { return special_.data(); }
	void specialToHost(Pinned<SpecialCell> &cells) const
	{
		cells.resize(special_.size());
		if (!special_.empty()) amrex::Gpu::dtoh_memcpy_async(cells.data(), special_.data(), special_.size() * sizeof(SpecialCell));
		amrex::Gpu::streamSynchronize();
	}

	//! every row's place from a prefix sum over the sizes, n[q] being that of special row q; then the regular and identity
	//! rows. The special rows are to be written from begin()[row - firstRow()] on, and their right-hand sides; then ready()
	void place(HYPRE_Int const *n)
	{
		begin_.resize(n_);
		rows_.resize(n_);
		setSpecialSizes(n);
		sizes(begin_.data());
		cols_.resize(nentries_);
		vals_.resize(nentries_);
		for (const Level &L : levels_) fillLevel(L, begin_.data());
	}
	const amrex::Long *begin() const { return begin_.data(); }
	HYPRE_BigInt firstRow() const { return ilower_; }

	//! the special rows are written too
	void ready()
	{
		amrex::Gpu::streamSynchronize();
		filled_ = true;
	}

	//! the special rows that the CPU has made, uploaded, in the order of the list
	void finish(SpecialRows const &sp)
	{
		AMREX_ALWAYS_ASSERT(sp.n.size() == special_.size());
		place(sp.n.device());
		fillSpecial(sp, static_cast<int>(sp.n.size()), begin_.data());
		ready();
	}

	//! what only the assembly needs, after the last call of these
	void releaseScratch()
	{
		levels_.clear();
		special_ = amrex::Gpu::DeviceVector<SpecialCell>();
		begin_ = amrex::Gpu::DeviceVector<amrex::Long>();
	}

	bool filled() const { return filled_; }
	HYPRE_Int nRows() const { return n_; }
	std::size_t nEntries() const { return cols_.size(); }
	HYPRE_Int *ncols() { return ncols_.data(); }
	HYPRE_BigInt *rows() { return rows_.data(); }
	HYPRE_BigInt *cols() { return cols_.data(); }
	amrex::Real *vals() { return vals_.data(); }
	amrex::Real *xvals() { return x_.data(); }
	amrex::Real *bvals() { return b_.data(); }

	//! the rows of a CPU buffer (rows set one at a time, LinearSolver::set_A_Val)
	void fromHost(IJRowBuffer &h)
	{
		const std::size_t nr = h.nRows(), ne = h.nEntries();
		n_ = static_cast<int>(nr);
		auto put = [](auto &d, const auto *from, std::size_t n)
		{
			d.resize(n);
			if (n > 0) amrex::Gpu::htod_memcpy_async(d.data(), from, n * sizeof(*from));
		};
		put(ncols_, h.ncols(), nr);
		put(rows_, h.rows(), nr);
		put(cols_, h.cols(), ne);
		put(vals_, h.vals(), ne);
		put(x_, h.xvals(), nr);
		put(b_, h.bvals(), nr);
		amrex::Gpu::streamSynchronize();
		filled_ = true;
	}

	//! the other way, for a hypre that runs on the CPU
	void toHost(IJRowBuffer &h)
	{
		const std::size_t nr = static_cast<std::size_t>(n_), ne = nEntries();
		h.allocate(nr, ne);
		auto get = [](auto *to, const auto &d, std::size_t n) { if (n > 0) amrex::Gpu::dtoh_memcpy_async(to, d.data(), n * sizeof(*to)); };
		get(h.ncols(), ncols_, nr);
		get(h.rows(), rows_, nr);
		get(h.cols(), cols_, ne);
		get(h.vals(), vals_, ne);
		get(h.xvals(), x_, nr);
		get(h.bvals(), b_, nr);
		amrex::Gpu::streamSynchronize();
		h.countOnOffRank();
	}

	void release() { *this = DeviceRows(); }

	struct Level
	{
		const amrex::MultiFab *fa = nullptr;
		Mirrored<RowKind> kinds;
		amrex::GpuArray<amrex::Real, 7> coeff;
	};

	//! (functions with kernels must be public)
	void clear()
	{
		HYPRE_Int *const nc = ncols_.data();
		amrex::Real *const x = x_.data(), *const b = b_.data();
		//! (a row of this rank that no cell has would stay empty)
		amrex::ParallelFor(n_, [=] AMREX_GPU_DEVICE(int r) noexcept { nc[r] = 0; x[r] = 0.0; b[r] = 0.0; });
	}

	//! sizes of the rows; -1 for a special one until the CPU has made it
	void markLevel(Level const &L, int *bad)
	{
		const RowKind *const kinds = L.kinds.device();
		HYPRE_Int *const nc = ncols_.data();
		amrex::Real *const x = x_.data(), *const b = b_.data();
		const HYPRE_BigInt ilower = ilower_;
		const int nrows = n_;
		amrex::ParallelFor(*L.fa, amrex::IntVect(0), [=] AMREX_GPU_DEVICE(int ib, int i, int j, int k) noexcept
		{
			const RowKind &kd = kinds[ib];
			const unsigned char w = kd(i, j, k);
			if (w == row_none) return;
			const amrex::Long r = static_cast<amrex::Long>(kd.cellid(i, j, k)) - static_cast<amrex::Long>(ilower);
			if (r < 0 || r >= nrows)
			{
				KernelFlag::raise(bad);
				return;
			}
			if (w == row_special)
			{
				nc[r] = -1;
				return;
			}
			const bool regular = (w == row_regular);
			nc[r] = regular ? 7 : 1;
			x[r] = regular ? kd.phi(i, j, k) : 0.0;
			b[r] = regular ? kd.rhs(i, j, k) * kd.scale : 0.0;   //! right-hand side scaled by h^2
		});
	}

	//! place[r]: how many special rows come before row r; returns their number
	int countSpecial(int *place)
	{
		const HYPRE_Int *const nc = ncols_.data();
		return amrex::Scan::PrefixSum<int>(n_,
			[=] AMREX_GPU_DEVICE(int r) -> int { return nc[r] < 0 ? 1 : 0; },
			[=] AMREX_GPU_DEVICE(int r, int const &s) { place[r] = s; },
			amrex::Scan::Type::exclusive);
	}

	void listLevel(Level const &L, int level, const int *place, SpecialCell *list)
	{
		const RowKind *const kinds = L.kinds.device();
		const HYPRE_Int *const nc = ncols_.data();
		const HYPRE_BigInt ilower = ilower_;
		amrex::ParallelFor(*L.fa, amrex::IntVect(0), [=] AMREX_GPU_DEVICE(int ib, int i, int j, int k) noexcept
		{
			const RowKind &kd = kinds[ib];
			if (kd.cfmask(i, j, k) == CFMask::covered) return;
			const CellNumber P = kd.cellid(i, j, k);
			if (P < ilower) return;   //! a cell without a row
			const amrex::Long r = static_cast<amrex::Long>(P - ilower);
			if (nc[r] >= 0) return;
			list[place[r]] = SpecialCell{amrex::IntVect(AMREX_D_DECL(i, j, k)), level, ib, P, kd.phi(i, j, k), kd.rhs(i, j, k)};
		});
	}

	void setSpecialSizes(HYPRE_Int const *n)
	{
		HYPRE_Int *const nc = ncols_.data();
		amrex::Real *const x = x_.data();
		const SpecialCell *const cell = special_.data();
		const HYPRE_BigInt ilower = ilower_;
		amrex::ParallelFor(nSpecial(), [=] AMREX_GPU_DEVICE(int q) noexcept
		{
			const amrex::Long r = static_cast<amrex::Long>(cell[q].row - ilower);
			nc[r] = n[q];
			x[r] = cell[q].x;
		});
	}

	void sizes(amrex::Long *begin)
	{
		const HYPRE_Int *const nc = ncols_.data();
		HYPRE_BigInt *const rows = rows_.data();
		const HYPRE_BigInt ilower = ilower_;
		amrex::ParallelFor(n_, [=] AMREX_GPU_DEVICE(int r) noexcept { rows[r] = ilower + r; });
		nentries_ = static_cast<std::size_t>(amrex::Scan::PrefixSum<amrex::Long>(n_,
			[=] AMREX_GPU_DEVICE(int r) -> amrex::Long { return nc[r]; },
			[=] AMREX_GPU_DEVICE(int r, amrex::Long const &s) { begin[r] = s; },
			amrex::Scan::Type::exclusive));
	}

	void fillLevel(Level const &L, amrex::Long const *begin)
	{
		const RowKind *const kinds = L.kinds.device();
		const amrex::GpuArray<amrex::Real, 7> coeff = L.coeff;
		HYPRE_BigInt *const cols = cols_.data();
		amrex::Real *const vals = vals_.data();
		const HYPRE_BigInt ilower = ilower_;
		amrex::ParallelFor(*L.fa, amrex::IntVect(0), [=] AMREX_GPU_DEVICE(int ib, int i, int j, int k) noexcept
		{
			const RowKind &kd = kinds[ib];
			const unsigned char w = kd(i, j, k);
			if (w == row_none || w == row_special) return;
			const auto &id = kd.cellid;
			const CellNumber P = id(i, j, k);
			const amrex::Long e = begin[P - ilower];
			cols[e] = P;
			if (w == row_identity)
			{
				vals[e] = 1.0;
				return;
			}
			//! the diagonal, then the faces in their order: W, S, F, E, N, B
			cols[e + 1] = id(i - 1, j, k);
			cols[e + 2] = id(i, j - 1, k);
			cols[e + 3] = id(i, j, k - 1);
			cols[e + 4] = id(i + 1, j, k);
			cols[e + 5] = id(i, j + 1, k);
			cols[e + 6] = id(i, j, k + 1);
			for (int q = 0; q < 7; q++) vals[e + q] = coeff[q];
		});
	}

	void fillSpecial(SpecialRows const &sp, int ns, amrex::Long const *begin)
	{
		HYPRE_BigInt *const cols = cols_.data();
		amrex::Real *const vals = vals_.data();
		const HYPRE_BigInt ilower = ilower_;
		const HYPRE_Int *const sn = sp.n.device();
		const amrex::Long *const sat = sp.at.device();
		const HYPRE_BigInt *const srow = sp.row.device(), *const scols = sp.cols.device();
		const amrex::Real *const svals = sp.vals.device(), *const sb = sp.b.device();
		amrex::Real *const b = b_.data();
		amrex::ParallelFor(ns, [=] AMREX_GPU_DEVICE(int q) noexcept
		{
			const amrex::Long e = begin[srow[q] - ilower], from = sat[q];
			b[srow[q] - ilower] = sb[q];
			for (HYPRE_Int a = 0; a < sn[q]; a++)
			{
				cols[e + a] = scols[from + a];
				vals[e + a] = svals[from + a];
			}
		});
	}

private:
	HYPRE_BigInt ilower_ = 0;
	int n_ = 0;
	std::size_t nentries_ = 0;
	bool filled_ = false;
	std::vector<Level> levels_;
	amrex::Gpu::DeviceVector<HYPRE_Int> ncols_;
	amrex::Gpu::DeviceVector<HYPRE_BigInt> rows_, cols_;
	amrex::Gpu::DeviceVector<amrex::Real> vals_, x_, b_;
	amrex::Gpu::DeviceVector<SpecialCell> special_;   //!< in the order of their rows
	amrex::Gpu::DeviceVector<amrex::Long> begin_;     //!< where each row's entries begin
};

#endif

} /*End namespace mycode */

#endif
