#ifndef _FitStore_H_
#define _FitStore_H_

/************************************************************************

	Round 3, GPU step 4 (docs/r3-gpu-port.md, section 7): the fits near the
	interface as flat arrays, and the loops over them as kernels.

	After the fits of a new geometry are known, each pass over the velocity
	or the pressure is the same few sums for every cut cell and every cell
	of the outer layers: stencil values times stored numbers. These sums
	read and write the fields, so they should run where the fields are.
	What they need used to sit in std::vectors inside each cell's record,
	which a GPU cannot read. Here it sits in one array per quantity for all
	cells, and each cell knows where its part begins.

	    CutFits      the cut cells of one interface on one level with their
	                 fits in reduced form (ghost.cut_fit_cache = 3)
	    LayerFits    the cells of the outer layers of one level with the fit
	                 of their stencil pattern (ghost.outer_fit_patterns = 1)
	    BlockOffsets where the cells of a stencil block lie in memory

	The arithmetic is that of the loops they replace, operation by
	operation. The fits themselves are still computed on the CPU, from
	stencils that a kernel has read off the masks.

	Where the arrays lie in a GPU build (Utility/HostDevice.H): what the
	CPU computes once per geometry and the kernels read in every pass is
	Mirrored (a copy on each side); what one side writes and the other
	reads once is Pinned (CPU memory that kernels can reach). In a CPU
	build every one of them is an ordinary array.

************************************************************************/

#include <AMReX_Array4.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FabArray.H>
#include <AMReX_IntVect.H>

#include "HostDevice.H"
#include "ThreadFor.H"
#include "cutFitPoly.H"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace mycode
{

//! tab(b)[t]: where cell t of the (2r+1)^3 block around a cell lies in the array of local box b, counted from the cell
//! itself (t = (i+r) + (j+r)(2r+1) + (k+r)(2r+1)^2). Made again when the field's boxes change
class BlockOffsets
{
public:
	template <class FAB> void update(int r, const amrex::FabArray<FAB> &fa)
	{
		if (r == r_ && ba_.size() > 0 && ba_.getRefID() == fa.boxArray().getRefID() && dm_ == fa.DistributionMap() && ng_ == fa.nGrowVect()) return;
		r_ = r;
		ba_ = fa.boxArray();
		dm_ = fa.DistributionMap();
		ng_ = fa.nGrowVect();
		const int w = 2 * r + 1;
		W3_ = w * w * w;
		tab_.renew(static_cast<std::size_t>(fa.local_size()) * W3_);
		for (int b = 0; b < fa.local_size(); b++)
		{
			//! strides from element addresses: Array4's stride members have different names in different AMReX versions
			const auto a = fa.atLocalIdx(b).const_array();
			const amrex::IntVect c = fa.atLocalIdx(b).box().smallEnd();
			const auto *p0 = a.ptr(c[0], c[1], c[2]);
			const amrex::Long js = a.ptr(c[0], c[1] + 1, c[2]) - p0, ks = a.ptr(c[0], c[1], c[2] + 1) - p0;
			amrex::Long *t = tab_.host() + static_cast<std::size_t>(b) * W3_;
			for (int k = -r; k <= r; k++)
				for (int j = -r; j <= r; j++)
					for (int i = -r; i <= r; i++) *t++ = i + j * js + k * ks;
		}
		tab_.upload();
	}
	const amrex::Long *data() const { return tab_.device(); }   //!< for kernels
	int blockSize() const { return W3_; }

private:
	int r_ = -1, W3_ = 0;
	amrex::BoxArray ba_;   //!< kept, so that its id stays its own
	amrex::DistributionMapping dm_;
	amrex::IntVect ng_;
	Mirrored<amrex::Long> tab_;
};

//! ---- cut cells ----

struct CutFitCell
{
	amrex::IntVect iv;
	int box;            //!< local number of its box
	int m;              //!< crossings of the interface with the cell's faces
	int N;              //!< stencil cells
	int ok;             //!< 1: fitted here; 0: too few or badly placed stencil cells, the direct fit does it on the CPU
	amrex::Long c0, x0, w0;   //!< where its stencil, its velocity weights and its pressure weights begin
};

struct InterceptData;

struct CutFits
{
	static constexpr int NM = 4 * cutfit::NB + cutfit::MAXC;   //!< numbers per cell in moments

	long epoch = -1;                      //!< geometry that the arrays belong to (incFSI::geom_epoch_)
	bool with_p = false;                  //!< the pressure weights are there
	std::vector<InterceptData *> rec;     //!< the cells' records, on the CPU
	std::vector<int> direct;              //!< the cells with ok = 0
	Mirrored<CutFitCell> cell;
	Pinned<std::uint32_t> bits;           //!< while the fits are made: which block cells are in the stencil, NW words each
	Mirrored<std::uint16_t> stencil;      //!< block numbers of the stencil cells, ascending
	Mirrored<double> X;                   //!< velocity: 30 x (3 + m) numbers per cell (cutfit::velocityFit)
	Mirrored<double> w;                   //!< pressure: m weights of the interface pressures, then N of the stencil cells
	Pinned<double> stress;                //!< velocity pass: normal stress per crossing (6 places per cell)
	Pinned<double> P;                     //!< pressure pass: interface pressure per crossing (6 places per cell)
	Pinned<double> moments;               //!< of u, v, w (30) and P (10) in the latest passes, and P per crossing (6)
	int seen = 0;                         //!< which moments have not been measured yet: 1 velocity, 2 pressure
};

//! one pass of the velocity fit (docs/r3-cut-cell-poly.md): the moments of u, v, w over the stencil, then the outputs:
//! the ghost velocity and the normal stress at each crossing. u: the cell's place in the first component, ns: distance to
//! the next component; f: the basis at every block cell (cutfit::Tables::f)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void applyVelocityFit(amrex::Real *u, amrex::Long ns, const amrex::Long *tab, const double *ftab, const std::uint16_t *stencil,
                      int N, int m, const double *X, amrex::Real mu, double *stress, double *moments) noexcept
{
	constexpr int NB = cutfit::NB;
	const int K = 3 + m;
	double S[3 * NB] = {}, out[cutfit::MAXK] = {};
	for (int i = 0; i < N; i++)
	{
		const std::uint16_t t = stencil[i];
		const amrex::Real *q = u + tab[t];
		const double *f = &ftab[NB * static_cast<std::size_t>(t)];
		const double q0 = q[0], q1 = q[ns], q2 = q[2 * ns];
		for (int a = 0; a < NB; a++) S[a] += f[a] * q0;
		for (int a = 0; a < NB; a++) S[NB + a] += f[a] * q1;
		for (int a = 0; a < NB; a++) S[2 * NB + a] += f[a] * q2;
	}
	for (int a = 0; a < 3 * NB; a++, X += K)
		for (int k = 0; k < K; k++) out[k] += X[k] * S[a];
	u[0] = out[0];
	u[ns] = out[1];
	u[2 * ns] = out[2];
	for (int i = 0; i < m; i++) stress[i] = mu * out[3 + i];
	for (int a = 0; a < 3 * NB; a++) moments[a] = S[a];
}

//! one pass of the pressure fit: the ghost pressure, and the moments of P over the stencil (for the measured values)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void applyPressureFit(amrex::Real *p, const amrex::Long *tab, const double *ftab, const std::uint16_t *stencil,
                      int N, int m, const double *w, const double *P, double *moments) noexcept
{
	constexpr int NB = cutfit::NB;
	double s = 0.0;
	for (int i = 0; i < m; i++) s += w[i] * P[i];
	double S[NB] = {};
	for (int i = 0; i < N; i++)
	{
		const std::uint16_t t = stencil[i];
		const double q = p[tab[t]];
		const double *f = &ftab[NB * static_cast<std::size_t>(t)];
		s += w[m + i] * q;
		for (int a = 0; a < NB; a++) S[a] += f[a] * q;
	}
	p[0] = s;
	for (int a = 0; a < NB; a++) moments[3 * NB + a] = S[a];
	for (int i = 0; i < m; i++) moments[4 * NB + i] = P[i];
}

//! ---- outer layers ----

//! R1-1 (ghost.outer_fit_patterns): the fit of an outer-layer cell depends only on its stencil pattern (which
//! neighbours are used), when the offsets are exact (incFSI::outerFitOffsetsExact). One of these per pattern on each rank
//! (docs/r1-1-outer-fit-pattern-reuse.md). R1-1c: one that was not used in the latest ghost.outer_fit_pattern_keep
//! assignments is dropped (recomputed, identically, if its pattern returns)
struct OuterFitPattern
{
	std::vector<std::uint16_t> cells; //!< R1-1b: stencil cells as indices t of the (2r+1)^3 block around the cell
	                                  //!< (x fastest), in collection order (applyLayerFit)
	std::vector<double> w9;           //!< R1-1b: the 9N weights point by point, w9[9 i + 3 a + comp]
	long used = 0;                    //!< R1-1c: the latest assignment (outer_fit_patterns_gen_) that used it
	bool deficient = false;           //!< its cells do not determine a quadratic (ghostVelocity::outerFitDeficient)
#ifdef AMREX_USE_GPU
	int chunk = -1;                   //!< its place in the GPU's copy (PatternStore): which piece of memory, and where in it
	std::size_t at = 0;
#endif
};

#ifdef AMREX_USE_GPU
//! The patterns' stencils and weights in GPU memory. A moving interface brings new patterns with every geometry and leaves
//! old ones behind: several 100,000 during a run, a few KB each. The new ones of a geometry are copied over together, into one piece
//! of memory. A piece whose patterns have mostly been dropped is given back, and what is left of it moves to the newest
//! piece. So at least half of the memory held is in use, and a geometry costs a transfer of its new patterns only
class PatternStore
{
public:
	//! pattern p leaves the dictionary
	void drop(const OuterFitPattern &p)
	{
		if (p.chunk >= 0) chunks_[p.chunk].live -= p.cells.size();
	}
	//! give back the pieces that are less than half in use; true if patterns of `dict` lost their place by it
	template <class DICT> bool tidy(DICT &dict)
	{
		bool any = false, moved = false;
		for (Chunk &c : chunks_)
		{
			c.gone = c.room > 0 && 2 * c.live < c.room;
			if (!c.gone) continue;
			any = true;
			moved = moved || c.live > 0;
		}
		if (!any) return false;
		if (moved)
			for (auto &kv : dict)
				if (kv.second.chunk >= 0 && chunks_[kv.second.chunk].gone) kv.second.chunk = -1;
		for (Chunk &c : chunks_)
			if (c.gone) c = Chunk();
		return moved;
	}
	//! copy the patterns of `list`, which have no place yet, to the GPU
	void add(const std::vector<OuterFitPattern *> &list);
	const std::uint16_t *cells(const OuterFitPattern &p) const { return chunks_[p.chunk].cells.data() + p.at; }
	const double *w9(const OuterFitPattern &p) const { return chunks_[p.chunk].w9.data() + 9 * p.at; }

private:
	struct Chunk
	{
		amrex::Gpu::DeviceVector<std::uint16_t> cells;
		amrex::Gpu::DeviceVector<double> w9;
		std::size_t room = 0, live = 0;   //!< stencil cells it holds, and those of patterns still in the dictionary
		bool gone = false;
	};
	std::vector<Chunk> chunks_;   //!< an empty one (room = 0) is used again
};

inline void PatternStore::add(const std::vector<OuterFitPattern *> &list)
{
	if (list.empty()) return;
	int at = 0;
	while (at < static_cast<int>(chunks_.size()) && chunks_[at].room > 0) at++;
	if (at == static_cast<int>(chunks_.size())) chunks_.emplace_back();
	Chunk &c = chunks_[at];
	std::size_t n = 0;
	for (OuterFitPattern *p : list)
	{
		p->chunk = at;
		p->at = n;
		n += p->cells.size();
	}
	c.room = c.live = n;
	c.cells.resize(n);
	c.w9.resize(9 * n);
	//! through pinned memory, 64 MB at a time
	constexpr std::size_t most = (std::size_t(64) << 20) / (9 * sizeof(double) + sizeof(std::uint16_t));
	Pinned<std::uint16_t> hc;
	Pinned<double> hw;
	for (std::size_t b = 0, e; b < list.size(); b = e)
	{
		const std::size_t n0 = list[b]->at;
		std::size_t n1 = n0;
		for (e = b; e < list.size() && (e == b || list[e]->at + list[e]->cells.size() - n0 <= most); e++) n1 = list[e]->at + list[e]->cells.size();
		if (n1 == n0) continue;
		if (hc.size() < n1 - n0)
		{
			hc.resize(n1 - n0);
			hw.resize(9 * (n1 - n0));
		}
		cpuFor(static_cast<int>(e - b), [&](int q)
		{
			const OuterFitPattern &p = *list[b + q];
			std::copy(p.cells.begin(), p.cells.end(), hc.data() + (p.at - n0));
			std::copy(p.w9.begin(), p.w9.end(), hw.data() + 9 * (p.at - n0));
		});
		amrex::Gpu::htod_memcpy_async(c.cells.data() + n0, hc.data(), (n1 - n0) * sizeof(std::uint16_t));
		amrex::Gpu::htod_memcpy_async(c.w9.data() + 9 * n0, hw.data(), 9 * (n1 - n0) * sizeof(double));
		amrex::Gpu::streamSynchronize();
	}
}
#endif

struct LayerFitCell
{
	amrex::IntVect iv;
	int box, layer;
	int N;                          //!< stencil cells of its pattern
	const std::uint16_t *stencil;   //!< block numbers, ascending; in a GPU build an address in GPU memory
	const double *w9;               //!< 9 weights per stencil cell: w9[9 i + 3 a + c] of component c for output a; likewise
};

struct LayerFits
{
	std::vector<int> begin;         //!< the cells of layer l are begin[l] ... begin[l + 1] - 1, box after box
	Mirrored<LayerFitCell> cell;
	Pinned<std::uint32_t> bits;     //!< while the patterns are assigned: which block cells are in the stencil
	BlockOffsets offsets;
};

//! the velocity at an outer-layer cell: three weighted sums over its stencil. u, ns, tab as above. The cell is not in its
//! own stencil, so writing the outputs at the end changes nothing
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void applyLayerFit(amrex::Real *u, amrex::Long ns, const amrex::Long *tab, const std::uint16_t *stencil, const double *w9, int N) noexcept
{
	//! the products and the order of the sums of ghostVelocity::applyCachedFit, output by output:
	//! s_a = s_a + ((w_au u + w_av v) + w_aw w) for i = 0, 1, ..., N-1
	double s0 = 0.0, s1 = 0.0, s2 = 0.0;
	for (int i = 0; i < N; i++, w9 += 9)
	{
		const amrex::Real *q = u + tab[stencil[i]];
		const double a = q[0], b = q[ns], c = q[2 * ns];
		s0 += w9[0] * a + w9[1] * b + w9[2] * c;
		s1 += w9[3] * a + w9[4] * b + w9[5] * c;
		s2 += w9[6] * a + w9[7] * b + w9[8] * c;
	}
	u[0] = s0;
	u[ns] = s1;
	u[2 * ns] = s2;
}

} /*End namespace mycode */

#endif
