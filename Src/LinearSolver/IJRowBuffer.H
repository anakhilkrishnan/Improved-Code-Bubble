#ifndef _IJRowBuffer_H_
#define _IJRowBuffer_H_
/************************************************************************

	IJRowBuffer (R1-8): this rank's rows of a sparse matrix, built
	directly in the arrays that are handed to hypre's IJ interface in one
	HYPRE_IJMatrixSetValues call, plus the solution and right-hand-side
	values of the same rows (docs/r1-8-amrex-hypre-guide.md).

	The arrays have hypre's IJ layout: ncols[r] entries of row rows[r]
	are cols[...] and vals[...], rows one after another, in the order they
	were built. While a row is built, the number of its entries that lie in
	this rank's column range (diag) and outside it (offd) is counted, which
	is what HYPRE_IJMatrixSetDiagOffdSizes needs.

	Merging entries. add(col, v) adds v to the row's entry of column col,
	or appends a new entry if the row has none: the rule of
	Stencil::addToColEntry, which built the rows before R1-8. The first
	entries are found by a linear search; once a row has more than
	kHashFrom entries (rows next to a cut cell have up to about 300), a
	small hash table finds them instead. Both find the same entry, so the
	row is the same, entry for entry and bit for bit.

	Two ways to fill it (docs/r3-gpu-scan.md, "mark, count, fill"):

	- allocate(nrows, nentries), then every row is written in place, in any
	  order and by any thread, through the plain pointers of view(). Rows
	  with the usual seven entries are written this way.
	- row by row with beginRow, push, add and endRow. This needs no size
	  beforehand and serves the few rows next to a cut cell or a coarse/fine
	  boundary: each thread builds them in a buffer of its own (resetChunk),
	  from which copyRow puts them in their place in the main buffer.

	The main buffer holds the on- and off-rank counts by row number, a
	chunk with its rows. The arrays are not initialised by allocate: the
	thread that writes a row is the first to touch its memory.

************************************************************************/

#include <AMReX.H>
#include <AMReX_REAL.H>
#include <AMReX_PODVector.H>
#include "HYPRE_utilities.h"

#include <cstddef>
#include <vector>

namespace mycode
{

//! the arrays of an IJRowBuffer as plain pointers, for writing rows in place: row r of the arrays, its entries from e on
struct IJRowView
{
	HYPRE_BigInt ilower, iupper;
	HYPRE_Int *ncols;
	HYPRE_BigInt *rows, *cols;
	amrex::Real *vals, *xvals, *bvals;
	HYPRE_Int *diag, *offd;

	//! row number `row` with n entries, solution value x and right-hand side b; counts its on- and off-rank entries
	//! (cols[e] ... cols[e + n - 1] must be set)
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
	void setRow(std::size_t r, std::size_t e, HYPRE_BigInt row, HYPRE_Int n, amrex::Real x, amrex::Real b) const
	{
		HYPRE_Int nd = 0;
		for (HYPRE_Int q = 0; q < n; q++) nd += (cols[e + q] >= ilower && cols[e + q] <= iupper) ? 1 : 0;
		ncols[r] = n;
		rows[r] = row;
		xvals[r] = x;
		bvals[r] = b;
		diag[row - ilower] = nd;
		offd[row - ilower] = n - nd;
	}
};

class IJRowBuffer
{
public:
	//! start a new matrix: this rank owns rows (and columns) ilower ... iupper
	void reset(HYPRE_BigInt ilower, HYPRE_BigInt iupper)
	{
		resetChunk(ilower, iupper);
		chunk_ = false;
	}

	//! room for nrows rows with nentries entries in all, not initialised; every one of them must be written (view())
	void allocate(std::size_t nrows, std::size_t nentries)
	{
		AMREX_ALWAYS_ASSERT(!chunk_ && rows_.empty());
		const std::size_t nlocal = static_cast<std::size_t>(iupper_ - ilower_ + 1);
		ncols_.resize(nrows);
		rows_.resize(nrows);
		xvals_.resize(nrows);
		bvals_.resize(nrows);
		cols_.resize(nentries);
		vals_.resize(nentries);
		//! a row of this rank without entries keeps the counts 0
		if (nrows == nlocal) { diag_.resize(nlocal); offd_.resize(nlocal); }
		else { diag_.resize(nlocal, 0); offd_.resize(nlocal, 0); }
	}
	IJRowView view()
	{
		return {ilower_, iupper_, ncols_.data(), rows_.data(), cols_.data(), vals_.data(), xvals_.data(), bvals_.data(),
		        diag_.data(), offd_.data()};
	}

	//! start (or empty) a chunk of rows for the same row range as the main buffer
	void resetChunk(HYPRE_BigInt ilower, HYPRE_BigInt iupper)
	{
		ilower_ = ilower;
		iupper_ = iupper;
		ncols_.clear();
		rows_.clear();
		cols_.clear();
		vals_.clear();
		xvals_.clear();
		bvals_.clear();
		diag_.clear();
		offd_.clear();
		row_begin_ = 0;
		in_row_ = false;
		chunk_ = true;
		if (hashed_) clearHash();
	}

	//! write row rc of this chunk, whose entries start at ec, to row r of v, entries from e on; returns its number of entries
	HYPRE_Int copyRow(std::size_t rc, std::size_t ec, const IJRowView &v, std::size_t r, std::size_t e) const
	{
		const HYPRE_Int n = ncols_[rc];
		for (HYPRE_Int q = 0; q < n; q++)
		{
			v.cols[e + q] = cols_[ec + q];
			v.vals[e + q] = vals_[ec + q];
		}
		v.setRow(r, e, rows_[rc], n, xvals_[rc], bvals_[rc]);
		return n;
	}

	HYPRE_BigInt ilower() const { return ilower_; }
	HYPRE_BigInt iupper() const { return iupper_; }

	//! rows built one by one, in a chunk:
	//! begin row `row` (global number, must be owned by this rank)
	void beginRow(HYPRE_BigInt row)
	{
		AMREX_ASSERT(chunk_ && !in_row_);
		row_ = row;
		row_begin_ = cols_.size();
		in_row_ = true;
		if (hashed_) clearHash();
	}

	//! append an entry without looking for an existing one (the caller knows the column is new in this row)
	void push(HYPRE_BigInt col, amrex::Real v)
	{
		cols_.push_back(col);
		vals_.push_back(v);
		const std::size_t n = cols_.size() - row_begin_;
		if (hashed_)
		{
			if (4 * n > 2 * (mask_ + 1)) rehash(n);   //! more than half full: twice as large
			else insertSlot(col, n - 1);
		}
		else if (n > kHashFrom)
		{
			rehash(n);
		}
	}

	//! add v to the entry of column col, or append (col, v) if the row has no such entry (Stencil::addToColEntry)
	void add(HYPRE_BigInt col, amrex::Real v)
	{
		const std::size_t n = cols_.size() - row_begin_;
		if (!hashed_)
		{
			HYPRE_BigInt *c = cols_.data() + row_begin_;
			for (std::size_t q = 0; q < n; q++)
			{
				if (c[q] == col)
				{
					vals_[row_begin_ + q] += v;
					return;
				}
			}
		}
		else
		{
			const long q = hashFind(col);
			if (q >= 0)
			{
				vals_[row_begin_ + static_cast<std::size_t>(q)] += v;
				return;
			}
		}
		push(col, v);
	}

	//! number of entries of the row being built, and its entries
	std::size_t rowSize() const { return cols_.size() - row_begin_; }
	const HYPRE_BigInt *rowCols() const { return cols_.data() + row_begin_; }
	const amrex::Real *rowVals() const { return vals_.data() + row_begin_; }

	//! drop the entries of the row being built (the row stays open)
	void clearRow()
	{
		cols_.resize(row_begin_);
		vals_.resize(row_begin_);
		if (hashed_) clearHash();
	}

	//! finish the row: store its solution and right-hand-side values (copyRow counts its on- and off-rank entries)
	void endRow(amrex::Real x, amrex::Real b)
	{
		AMREX_ASSERT(in_row_);
		AMREX_ALWAYS_ASSERT(row_ >= ilower_ && row_ <= iupper_);
		const std::size_t n = cols_.size() - row_begin_;
		ncols_.push_back(static_cast<HYPRE_Int>(n));
		rows_.push_back(row_);
		xvals_.push_back(x);
		bvals_.push_back(b);
		in_row_ = false;
	}

	//! the arrays for HYPRE_IJMatrixSetValues, HYPRE_IJMatrixSetDiagOffdSizes and HYPRE_IJVectorSetValues
	HYPRE_Int nRows() const { return static_cast<HYPRE_Int>(rows_.size()); }
	std::size_t nEntries() const { return cols_.size(); }
	HYPRE_Int *ncols() { return ncols_.data(); }
	HYPRE_BigInt *rows() { return rows_.data(); }
	HYPRE_BigInt *cols() { return cols_.data(); }
	amrex::Real *vals() { return vals_.data(); }
	amrex::Real *xvals() { return xvals_.data(); }
	amrex::Real *bvals() { return bvals_.data(); }
	HYPRE_Int *diagSizes() { return diag_.data(); }
	HYPRE_Int *offdSizes() { return offd_.data(); }

	//! the on- and off-rank counts of rows whose arrays were filled from elsewhere
	void countOnOffRank()
	{
		const IJRowView v = view();
		std::size_t e = 0;
		for (std::size_t r = 0; r < rows_.size(); r++)
		{
			v.setRow(r, e, rows_[r], ncols_[r], xvals_[r], bvals_[r]);
			e += static_cast<std::size_t>(ncols_[r]);
		}
	}

	//! free the arrays once hypre holds its own copy (before the solve, which needs the memory)
	void release()
	{
		amrex::PODVector<HYPRE_Int>().swap(ncols_);
		amrex::PODVector<HYPRE_BigInt>().swap(rows_);
		amrex::PODVector<HYPRE_BigInt>().swap(cols_);
		amrex::PODVector<amrex::Real>().swap(vals_);
		amrex::PODVector<amrex::Real>().swap(xvals_);
		amrex::PODVector<amrex::Real>().swap(bvals_);
		amrex::PODVector<HYPRE_Int>().swap(diag_);
		amrex::PODVector<HYPRE_Int>().swap(offd_);
	}

private:
	static constexpr std::size_t kHashFrom = 16;

	//! hash index of the row being built: column -> position in the row (open addressing, linear probing),
	//! rebuilt from the row's own entries with at most a quarter of the slots in use
	void rehash(std::size_t n)
	{
		if (hashed_) clearHash();
		std::size_t cap = 64;
		while (cap < 4 * n) cap *= 2;
		slot_col_.assign(cap, 0);
		slot_pos_.assign(cap, -1);
		used_.clear();
		mask_ = cap - 1;
		hashed_ = true;
		for (std::size_t q = 0; q < n; q++) insertSlot(cols_[row_begin_ + q], q);
	}
	void clearHash()
	{
		for (std::size_t s : used_) slot_pos_[s] = -1;
		used_.clear();
		hashed_ = false;
	}
	static std::size_t mix(HYPRE_BigInt c)
	{
		const unsigned long long h = static_cast<unsigned long long>(c) * 0x9E3779B97F4A7C15ULL;
		return static_cast<std::size_t>(h >> 32);
	}
	void insertSlot(HYPRE_BigInt col, std::size_t pos)
	{
		std::size_t s = mix(col) & mask_;
		while (slot_pos_[s] >= 0) s = (s + 1) & mask_;
		slot_col_[s] = col;
		slot_pos_[s] = static_cast<long>(pos);
		used_.push_back(s);
	}
	long hashFind(HYPRE_BigInt col) const
	{
		std::size_t s = mix(col) & mask_;
		while (slot_pos_[s] >= 0)
		{
			if (slot_col_[s] == col) return slot_pos_[s];
			s = (s + 1) & mask_;
		}
		return -1;
	}

	HYPRE_BigInt ilower_ = 0, iupper_ = -1;
	HYPRE_BigInt row_ = -1;
	std::size_t row_begin_ = 0;
	bool in_row_ = false;
	bool chunk_ = false;   //! rows built one by one (resetChunk); diag_ and offd_ are not used

	//! (a PODVector does not initialise what resize adds)
	amrex::PODVector<HYPRE_Int> ncols_;
	amrex::PODVector<HYPRE_BigInt> rows_;
	amrex::PODVector<HYPRE_BigInt> cols_;
	amrex::PODVector<amrex::Real> vals_;
	amrex::PODVector<amrex::Real> xvals_, bvals_;
	amrex::PODVector<HYPRE_Int> diag_, offd_;

	bool hashed_ = false;
	std::size_t mask_ = 0;
	std::vector<HYPRE_BigInt> slot_col_;
	std::vector<long> slot_pos_;
	std::vector<std::size_t> used_;
};

} /*End namespace mycode */

#endif
