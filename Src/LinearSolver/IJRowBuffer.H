#ifndef _IJRowBuffer_H_
#define _IJRowBuffer_H_
/************************************************************************

	IJRowBuffer (R1-8): this rank's rows of a sparse matrix, built row by
	row directly in the arrays that are handed to hypre's IJ interface in
	one HYPRE_IJMatrixSetValues call, plus the solution and right-hand-side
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

	Chunks (Round 3, OpenMP step 2; docs/r3-openmp.md, section 9.3). A
	thread builds its rows in a buffer of its own, started with
	resetChunk; appendChunk then appends that buffer's rows to the main
	buffer, in the order the chunks are appended. A chunk keeps each row's
	on- and off-rank counts with the row (the main buffer keeps them by row
	number), and appendChunk adds them to the main buffer's counts. Rows
	built in chunks and appended in the order of the one loop give the
	same arrays as rows built in the main buffer by that loop.

************************************************************************/

#include <AMReX.H>
#include <AMReX_REAL.H>
#include "HYPRE_utilities.h"

#include <cstddef>
#include <vector>

namespace mycode
{

class IJRowBuffer
{
public:
	//! start a new matrix: this rank owns rows (and columns) ilower ... iupper; nnz_hint entries are reserved
	void reset(HYPRE_BigInt ilower, HYPRE_BigInt iupper, std::size_t nnz_hint)
	{
		ilower_ = ilower;
		iupper_ = iupper;
		const std::size_t nlocal = static_cast<std::size_t>(iupper - ilower + 1);
		ncols_.clear();
		rows_.clear();
		cols_.clear();
		vals_.clear();
		xvals_.clear();
		bvals_.clear();
		ncols_.reserve(nlocal);
		rows_.reserve(nlocal);
		xvals_.reserve(nlocal);
		bvals_.reserve(nlocal);
		cols_.reserve(nnz_hint);
		vals_.reserve(nnz_hint);
		diag_.assign(nlocal, 0);
		offd_.assign(nlocal, 0);
		row_begin_ = 0;
		in_row_ = false;
		chunk_ = false;
	}

	//! Round 3: start (or empty) a chunk of rows for the same row range as the main buffer (ilower(), iupper())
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

	//! Round 3: append the rows of chunk c (built after resetChunk with this buffer's row range), in their order
	void appendChunk(const IJRowBuffer &c)
	{
		AMREX_ALWAYS_ASSERT(!chunk_ && c.chunk_ && !in_row_ && !c.in_row_ && c.ilower_ == ilower_ && c.iupper_ == iupper_);
		for (std::size_t r = 0; r < c.rows_.size(); r++)
		{
			const std::size_t lr = static_cast<std::size_t>(c.rows_[r] - ilower_);
			diag_[lr] += c.diag_[r];
			offd_[lr] += c.offd_[r];
		}
		ncols_.insert(ncols_.end(), c.ncols_.begin(), c.ncols_.end());
		rows_.insert(rows_.end(), c.rows_.begin(), c.rows_.end());
		cols_.insert(cols_.end(), c.cols_.begin(), c.cols_.end());
		vals_.insert(vals_.end(), c.vals_.begin(), c.vals_.end());
		xvals_.insert(xvals_.end(), c.xvals_.begin(), c.xvals_.end());
		bvals_.insert(bvals_.end(), c.bvals_.begin(), c.bvals_.end());
	}

	HYPRE_BigInt ilower() const { return ilower_; }
	HYPRE_BigInt iupper() const { return iupper_; }

	//! begin row `row` (global number, must be owned by this rank)
	void beginRow(HYPRE_BigInt row)
	{
		AMREX_ASSERT(!in_row_);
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

	//! finish the row: store its solution and right-hand-side values, count its on- and off-rank entries
	void endRow(amrex::Real x, amrex::Real b)
	{
		AMREX_ASSERT(in_row_);
		const HYPRE_BigInt lr = row_ - ilower_;
		AMREX_ALWAYS_ASSERT(lr >= 0 && lr <= iupper_ - ilower_);
		const std::size_t n = cols_.size() - row_begin_;
		const HYPRE_BigInt *c = cols_.data() + row_begin_;
		HYPRE_Int nd = 0, no = 0;
		for (std::size_t q = 0; q < n; q++)
		{
			if (c[q] >= ilower_ && c[q] <= iupper_) nd++;
			else no++;
		}
		if (chunk_)
		{
			diag_.push_back(nd);   //! a chunk keeps the counts with the row (appendChunk)
			offd_.push_back(no);
		}
		else
		{
			diag_[static_cast<std::size_t>(lr)] += nd;
			offd_[static_cast<std::size_t>(lr)] += no;
		}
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

	//! free the arrays once hypre holds its own copy (before the solve, which needs the memory)
	void release()
	{
		std::vector<HYPRE_Int>().swap(ncols_);
		std::vector<HYPRE_BigInt>().swap(rows_);
		std::vector<HYPRE_BigInt>().swap(cols_);
		std::vector<amrex::Real>().swap(vals_);
		std::vector<amrex::Real>().swap(xvals_);
		std::vector<amrex::Real>().swap(bvals_);
		std::vector<HYPRE_Int>().swap(diag_);
		std::vector<HYPRE_Int>().swap(offd_);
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
	bool chunk_ = false;   //! Round 3: a chunk (resetChunk): diag_ and offd_ hold one count per row, in row order

	std::vector<HYPRE_Int> ncols_;
	std::vector<HYPRE_BigInt> rows_;
	std::vector<HYPRE_BigInt> cols_;
	std::vector<amrex::Real> vals_;
	std::vector<amrex::Real> xvals_, bvals_;
	std::vector<HYPRE_Int> diag_, offd_;

	bool hashed_ = false;
	std::size_t mask_ = 0;
	std::vector<HYPRE_BigInt> slot_col_;
	std::vector<long> slot_pos_;
	std::vector<std::size_t> used_;
};

} /*End namespace mycode */

#endif
