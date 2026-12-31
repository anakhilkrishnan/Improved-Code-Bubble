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

	Shared<T>: an array that the CPU writes and kernels read (or the other
	way round). In a GPU build it lies in managed memory, which both can
	reach; the CPU must wait for the kernels (streamSynchronize) before it
	reads. In a CPU build it is an ordinary array.

************************************************************************/

#include <AMReX_Array4.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FabArray.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_IntVect.H>

#include "cutFitPoly.H"

#include <cstdint>
#include <vector>

namespace mycode
{

template <class T> using Shared = amrex::Gpu::ManagedVector<T>;

//! new length, contents not kept and not set: every element must be written (the arrays are filled by threads)
template <class T> void renewArray(Shared<T> &v, std::size_t n) { v.clear(); v.resize(n); }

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
		tab_.resize(static_cast<std::size_t>(fa.local_size()) * W3_);
		for (int b = 0; b < fa.local_size(); b++)
		{
			//! strides from element addresses: Array4's stride members have different names in different AMReX versions
			const auto a = fa.atLocalIdx(b).const_array();
			const amrex::IntVect c = fa.atLocalIdx(b).box().smallEnd();
			const auto *p0 = a.ptr(c[0], c[1], c[2]);
			const amrex::Long js = a.ptr(c[0], c[1] + 1, c[2]) - p0, ks = a.ptr(c[0], c[1], c[2] + 1) - p0;
			amrex::Long *t = tab_.data() + static_cast<std::size_t>(b) * W3_;
			for (int k = -r; k <= r; k++)
				for (int j = -r; j <= r; j++)
					for (int i = -r; i <= r; i++) *t++ = i + j * js + k * ks;
		}
	}
	const amrex::Long *data() const { return tab_.data(); }
	int blockSize() const { return W3_; }

private:
	int r_ = -1, W3_ = 0;
	amrex::BoxArray ba_;   //!< kept, so that its id stays its own
	amrex::DistributionMapping dm_;
	amrex::IntVect ng_;
	Shared<amrex::Long> tab_;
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
	Shared<CutFitCell> cell;
	Shared<std::uint32_t> bits;           //!< while the fits are made: which block cells are in the stencil, NW words each
	Shared<std::uint16_t> stencil;        //!< block numbers of the stencil cells, ascending
	Shared<double> X;                     //!< velocity: 30 x (3 + m) numbers per cell (cutfit::velocityFit)
	Shared<double> w;                     //!< pressure: m weights of the interface pressures, then N of the stencil cells
	Shared<double> stress;                //!< velocity pass: normal stress per crossing (6 places per cell)
	Shared<double> P;                     //!< pressure pass: interface pressure per crossing (6 places per cell)
	Shared<double> moments;               //!< of u, v, w (30) and P (10) in the latest passes, and P per crossing (6)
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

struct LayerFitCell
{
	amrex::IntVect iv;
	int box, layer;
	int N;                          //!< stencil cells of its pattern
	const std::uint16_t *stencil;   //!< block numbers, ascending
	const double *w9;               //!< 9 weights per stencil cell: w9[9 i + 3 a + c] of component c for output a
};

struct LayerFits
{
	std::vector<int> begin;         //!< the cells of layer l are begin[l] ... begin[l + 1] - 1, box after box
	Shared<LayerFitCell> cell;
	Shared<std::uint32_t> bits;     //!< while the patterns are assigned: which block cells are in the stencil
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
