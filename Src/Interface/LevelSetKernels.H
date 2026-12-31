#ifndef _LevelSetKernels_H_
#define _LevelSetKernels_H_

//! Per-cell arithmetic of the level-set transport and reinitialisation (R1-9, docs/r1-9-level-set.md).
//!
//! One forced-inline definition of each operator, callable from host loops and, in Round 3, from device kernels
//! (conventions C1-C3 of docs/round-0.5-portability-conventions.md). Every expression keeps the text, and so the
//! order of operations, of the code it replaces:
//!   - weno5 / houc5 / houc3: WENO5_LS, HOUC5_LS, HOUC3_LS (AdvectLS_helper.cpp, now thin wrappers of these)
//!   - firstOrder: the one-sided differences of TubeComputeLevelSetRHS and TubeAdvectLevelSet
//!   - max2 / min2: Maximum2 / Minimum2 (WeightedENO.cpp)
//!   - reinitStart: LSGammaIdentification, LSSIdentification and the sign field of LSReinit
//!   - reinitRHS: TubeComputeLevelSetRHS with LSCIdentification and LSSum folded in
//!   - advectSource: the per-cell part of TubeAdvectLevelSet
//!   - phiFromPsi: Interface::ComputePhiFromPsi
//! Divisions stay divisions (C2): with the build's flags (-O3, no -march, so no FMA), the results are the same bits.

#include <AMReX_Array.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include "ThreadFor.H"
#include <AMReX_Loop.H>
#include <AMReX_REAL.H>
#include <AMReX_Reduce.H>
#include <AMReX_Scan.H>
#include <cmath>

namespace mycode
{
namespace lsk
{

using amrex::Real;

//! Maximum2 / Minimum2: the second argument on ties and NaN
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real max2(Real x, Real y) noexcept { return (x > y) ? x : y; }
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real min2(Real x, Real y) noexcept { return (x > y) ? y : x; }

//! psi at offset s from (i,j,k) along direction D
template <int D>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real at(amrex::Array4<Real const> const &p, int i, int j, int k, int s) noexcept
{
    if constexpr (D == 0) { return p(i + s, j, k); }
    else if constexpr (D == 1) { return p(i, j + s, k); }
    else { return p(i, j, k + s); }
}

//! the WENO5 correction of one side, from the four second differences a, b, c, d (as in WENO5_LS)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real weno5Side(Real a, Real b, Real c, Real d) noexcept
{
    const double TOL = 1e-10;
    const Real IS0 = 13.0 * (a - b) * (a - b) + 3.0 * (a - 3.0 * b) * (a - 3.0 * b);
    const Real IS1 = 13.0 * (b - c) * (b - c) + 3.0 * (b + c) * (b + c);
    const Real IS2 = 13.0 * (c - d) * (c - d) + 3.0 * (3.0 * c - d) * (3.0 * c - d);

    const Real a0 = 1.0 / ((TOL + IS0) * (TOL + IS0));
    const Real a1 = 6.0 / ((TOL + IS1) * (TOL + IS1));
    const Real a2 = 3.0 / ((TOL + IS2) * (TOL + IS2));
    const Real w0 = a0 / (a0 + a1 + a2);
    const Real w2 = a2 / (a0 + a1 + a2);

    return (w0 / 3.0) * (a - 2.0 * b + c) + ((w2 - 0.5) / 6.0) * (b - 2.0 * c + d);
}

//! WENO5 left and right derivatives along direction D (h = dx[D]), as one direction block of WENO5_LS
template <int D>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void weno5Dir(amrex::Array4<Real const> const &p, int i, int j, int k, Real h,
                                                       Real &L, Real &R) noexcept
{
    const Real Dp_m2 = (at<D>(p, i, j, k, -1) - at<D>(p, i, j, k, -2)) / h;
    const Real Dp_m = (at<D>(p, i, j, k, 0) - at<D>(p, i, j, k, -1)) / h;
    const Real Dp_0 = (at<D>(p, i, j, k, 1) - at<D>(p, i, j, k, 0)) / h;
    const Real Dp_p = (at<D>(p, i, j, k, 2) - at<D>(p, i, j, k, 1)) / h;

    const Real Dc_m2 = (at<D>(p, i, j, k, -3) - 2.0 * at<D>(p, i, j, k, -2) + at<D>(p, i, j, k, -1)) / h;
    const Real Dc_m = (at<D>(p, i, j, k, -2) - 2.0 * at<D>(p, i, j, k, -1) + at<D>(p, i, j, k, 0)) / h;
    const Real Dc_0 = (at<D>(p, i, j, k, -1) - 2.0 * at<D>(p, i, j, k, 0) + at<D>(p, i, j, k, 1)) / h;
    const Real Dc_p = (at<D>(p, i, j, k, 0) - 2.0 * at<D>(p, i, j, k, 1) + at<D>(p, i, j, k, 2)) / h;
    const Real Dc_p2 = (at<D>(p, i, j, k, 1) - 2.0 * at<D>(p, i, j, k, 2) + at<D>(p, i, j, k, 3)) / h;

    const Real base = (1.0 / 12.0) * (-Dp_m2 + 7.0 * Dp_m + 7.0 * Dp_0 - Dp_p);
    L = base - weno5Side(Dc_m2, Dc_m, Dc_0, Dc_p);
    R = base + weno5Side(Dc_p2, Dc_p, Dc_0, Dc_m);
}

//! WENO5_LS: (L, R) derivatives in x, y and z
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void weno5(amrex::Array4<Real const> const &p, int i, int j, int k,
                                                    amrex::GpuArray<Real, 3> const &dx, Real d[6]) noexcept
{
    weno5Dir<0>(p, i, j, k, dx[0], d[0], d[1]);
    weno5Dir<1>(p, i, j, k, dx[1], d[2], d[3]);
    weno5Dir<2>(p, i, j, k, dx[2], d[4], d[5]);
}

//! one-sided first differences: (L, R) in x, y and z
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void firstOrder(amrex::Array4<Real const> const &f, int i, int j, int k,
                                                         amrex::GpuArray<Real, 3> const &dx, Real d[6]) noexcept
{
    d[1] = (f(i + 1, j, k) - f(i, j, k)) / dx[0];
    d[0] = (f(i, j, k) - f(i - 1, j, k)) / dx[0];
    d[3] = (f(i, j + 1, k) - f(i, j, k)) / dx[1];
    d[2] = (f(i, j, k) - f(i, j - 1, k)) / dx[1];
    d[5] = (f(i, j, k + 1) - f(i, j, k)) / dx[2];
    d[4] = (f(i, j, k) - f(i, j, k - 1)) / dx[2];
}

//! HOUC3_LS: (L, R) in x, y and z
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void houc3(amrex::Array4<Real const> const &Psi, int i, int j, int k,
                                                    amrex::GpuArray<Real, 3> const &dx, Real d[6]) noexcept
{
    d[0] = (2.0 * Psi(i + 1, j, k) + 3.0 * Psi(i, j, k) - 6.0 * Psi(i - 1, j, k) + Psi(i - 2, j, k)) / (6.0 * dx[0]);
    d[1] = (-2.0 * Psi(i - 1, j, k) - 3.0 * Psi(i, j, k) + 6.0 * Psi(i + 1, j, k) - Psi(i + 2, j, k)) / (6.0 * dx[0]);

    d[2] = (2.0 * Psi(i, j + 1, k) + 3.0 * Psi(i, j, k) - 6.0 * Psi(i, j - 1, k) + Psi(i, j - 2, k)) / (6.0 * dx[1]);
    d[3] = (-2.0 * Psi(i, j - 1, k) - 3.0 * Psi(i, j, k) + 6.0 * Psi(i, j + 1, k) - Psi(i, j + 2, k)) / (6.0 * dx[1]);

    d[4] = (2.0 * Psi(i, j, k + 1) + 3.0 * Psi(i, j, k) - 6.0 * Psi(i, j, k - 1) + Psi(i, j, k - 2)) / (6.0 * dx[2]);
    d[5] = (-2.0 * Psi(i, j, k - 1) - 3.0 * Psi(i, j, k) + 6.0 * Psi(i, j, k + 1) - Psi(i, j, k + 2)) / (6.0 * dx[2]);
}

//! HOUC5_LS: (L, R) in x, y and z (y divides by dx[0], as in HOUC5_LS; the same for cubic cells)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void houc5(amrex::Array4<Real const> const &Psi, int i, int j, int k,
                                                    amrex::GpuArray<Real, 3> const &dx, Real d[6]) noexcept
{
    d[0] = (-3.0 * Psi(i + 2, j, k) + 30.0 * Psi(i + 1, j, k) + 20.0 * Psi(i, j, k) - 60.0 * Psi(i - 1, j, k) + 15.0 * Psi(i - 2, j, k) - 2.0 * Psi(i - 3, j, k)) / (60.0 * dx[0]);
    d[1] = (3.0 * Psi(i - 2, j, k) - 30.0 * Psi(i - 1, j, k) - 20.0 * Psi(i, j, k) + 60.0 * Psi(i + 1, j, k) - 15.0 * Psi(i + 2, j, k) + 2.0 * Psi(i + 3, j, k)) / (60.0 * dx[0]);

    d[2] = (-3.0 * Psi(i, j + 2, k) + 30.0 * Psi(i, j + 1, k) + 20.0 * Psi(i, j, k) - 60.0 * Psi(i, j - 1, k) + 15.0 * Psi(i, j - 2, k) - 2.0 * Psi(i, j - 3, k)) / (60.0 * dx[0]);
    d[3] = (3.0 * Psi(i, j - 2, k) - 30.0 * Psi(i, j - 1, k) - 20.0 * Psi(i, j, k) + 60.0 * Psi(i, j + 1, k) - 15.0 * Psi(i, j + 2, k) + 2.0 * Psi(i, j + 3, k)) / (60.0 * dx[0]);

    d[4] = (-3.0 * Psi(i, j, k + 2) + 30.0 * Psi(i, j, k + 1) + 20.0 * Psi(i, j, k) - 60.0 * Psi(i, j, k - 1) + 15.0 * Psi(i, j, k - 2) - 2.0 * Psi(i, j, k - 3)) / (60.0 * dx[2]);
    d[5] = (3.0 * Psi(i, j, k - 2) - 30.0 * Psi(i, j, k - 1) - 20.0 * Psi(i, j, k) + 60.0 * Psi(i, j, k + 1) - 15.0 * Psi(i, j, k + 2) + 2.0 * Psi(i, j, k + 3)) / (60.0 * dx[2]);
}

//! What the reinitialisation fixes for a tube cell at its start (the psi of that moment):
//!   sgn   source component 1 of LSReinit, f / sqrt(f^2 + dx^2)
//!   smask the directions with a sign change, bit c for LS_S component c (Xp, Xm, Yp, Ym, Zp, Zm), set only on interface
//!         cells (LSGammaIdentification); 0 elsewhere, where LSCIdentification and LSSum leave LS_Dealta = LS_Sum = 0
//!   r     LS_R: f / (sum of the neighbours across the interface) where smask != 0, else 0
struct ReinitStart
{
    Real sgn;
    Real r;
    int smask;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE ReinitStart reinitStart(amrex::Array4<Real const> const &f, int i, int j, int k,
                                                                 Real dx0) noexcept
{
    ReinitStart s{f(i, j, k) / std::sqrt(f(i, j, k) * f(i, j, k) + dx0 * dx0), 0.0, 0};

    //! LSGammaIdentification
    const Real Xp = f(i, j, k) * f(i + 1, j, k);
    const Real Xm = f(i, j, k) * f(i - 1, j, k);
    const Real Yp = f(i, j, k) * f(i, j + 1, k);
    const Real Ym = f(i, j, k) * f(i, j - 1, k);
    const Real Zp = f(i, j, k) * f(i, j, k + 1);
    const Real Zm = f(i, j, k) * f(i, j, k - 1);
    const bool gamma = (std::fabs(Xp) < 1.0E-12 || std::fabs(Xm) < 1.0E-12 || std::fabs(Yp) < 1.0E-12 || std::fabs(Ym) < 1.0E-12 ||
                        std::fabs(Zp) < 1.0E-12 || std::fabs(Zm) < 1.0E-12) ||
                       (Xp < 0.0 || Xm < 0.0 || Yp < 0.0 || Ym < 0.0 || Zp < 0.0 || Zm < 0.0);
    if (!gamma) { return s; }

    //! LSSIdentification
    Real sum = 0.0;
    if (Xp < 0.0) { s.smask |= 1; sum += f(i + 1, j, k); }
    if (Xm < 0.0) { s.smask |= 2; sum += f(i - 1, j, k); }
    if (Yp < 0.0) { s.smask |= 4; sum += f(i, j + 1, k); }
    if (Ym < 0.0) { s.smask |= 8; sum += f(i, j - 1, k); }
    if (Zp < 0.0) { s.smask |= 16; sum += f(i, j, k + 1); }
    if (Zm < 0.0) { s.smask |= 32; sum += f(i, j, k - 1); }
    if (s.smask != 0) { s.r = f(i, j, k) / sum; }
    return s;
}

//! TubeComputeLevelSetRHS at one tube cell (source component 0), with LSCIdentification (delta) and LSSum (sum)
//! computed in place from the current psi. mask: Mask_ (3: WENO5; 2, 1: first order); psi0: psi at the start of the
//! reinitialisation (source component 2)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real reinitRHS(amrex::Array4<Real const> const &f, int i, int j, int k, int mask,
                                                        Real sgn, Real psi0, int smask, Real r,
                                                        amrex::GpuArray<Real, 3> const &dx) noexcept
{
    Real d[6];
    if (mask == 3) { weno5(f, i, j, k, dx, d); }
    else { firstOrder(f, i, j, k, dx, d); }

    const Real Psix_L_Plus = max2(d[0], 0.0), Psix_L_Minus = min2(d[0], 0.0);
    const Real Psix_R_Plus = max2(d[1], 0.0), Psix_R_Minus = min2(d[1], 0.0);
    const Real Psiy_L_Plus = max2(d[2], 0.0), Psiy_L_Minus = min2(d[2], 0.0);
    const Real Psiy_R_Plus = max2(d[3], 0.0), Psiy_R_Minus = min2(d[3], 0.0);
    const Real Psiz_L_Plus = max2(d[4], 0.0), Psiz_L_Minus = min2(d[4], 0.0);
    const Real Psiz_R_Plus = max2(d[5], 0.0), Psiz_R_Minus = min2(d[5], 0.0);

    Real A, B, C;
    if (psi0 > 0.0 || std::fabs(psi0) < 1.0E-12)
    {
        A = max2(Psix_L_Plus * Psix_L_Plus, Psix_R_Minus * Psix_R_Minus);
        B = max2(Psiy_L_Plus * Psiy_L_Plus, Psiy_R_Minus * Psiy_R_Minus);
        C = max2(Psiz_L_Plus * Psiz_L_Plus, Psiz_R_Minus * Psiz_R_Minus);
    }
    else
    {
        A = max2(Psix_L_Minus * Psix_L_Minus, Psix_R_Plus * Psix_R_Plus);
        B = max2(Psiy_L_Minus * Psiy_L_Minus, Psiy_R_Plus * Psiy_R_Plus);
        C = max2(Psiz_L_Minus * Psiz_L_Minus, Psiz_R_Plus * Psiz_R_Plus);
    }

    //! LSCIdentification and LSSum (zero away from the interface cells, as LS_Dealta and LS_Sum were)
    Real delta = 0.0, sum = 0.0;
    if (smask != 0)
    {
        const Real Xp = f(i, j, k) * f(i + 1, j, k);
        const Real Yp = f(i, j, k) * f(i, j + 1, k);
        const Real Zp = f(i, j, k) * f(i, j, k + 1);
        const Real Xm = f(i, j, k) * f(i - 1, j, k);
        const Real Ym = f(i, j, k) * f(i, j - 1, k);
        const Real Zm = f(i, j, k) * f(i, j, k - 1);
        if ((Xp < 0.0 && (smask & 1)) || (Xm < 0.0 && (smask & 2)) || (Yp < 0.0 && (smask & 4)) ||
            (Ym < 0.0 && (smask & 8)) || (Zp < 0.0 && (smask & 16)) || (Zm < 0.0 && (smask & 32)))
        {
            delta = 1.0;
        }
        if (smask & 1) { sum += f(i + 1, j, k); }
        if (smask & 2) { sum += f(i - 1, j, k); }
        if (smask & 4) { sum += f(i, j + 1, k); }
        if (smask & 8) { sum += f(i, j - 1, k); }
        if (smask & 16) { sum += f(i, j, k + 1); }
        if (smask & 32) { sum += f(i, j, k - 1); }
    }

    Real rhs = sgn * (1.0 - std::sqrt(A + B + C));
    rhs += 0.5 * delta * (r * sum - f(i, j, k)) / dx[0];
    return rhs;
}

//! TubeAdvectLevelSet at one tube cell: -dt (u.grad psi), upwinded with the face-velocity averages
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real advectSource(amrex::Array4<Real const> const &Psi,
                                                           amrex::Array4<Real const> const &u, amrex::Array4<Real const> const &v,
                                                           amrex::Array4<Real const> const &w, int i, int j, int k, int mask,
                                                           bool houc, amrex::GpuArray<Real, 3> const &dx, Real dt) noexcept
{
    const Real u_Mid = 0.5 * (u(i, j, k) + u(i + 1, j, k));
    const Real v_Mid = 0.5 * (v(i, j, k) + v(i, j + 1, k));
    const Real w_Mid = 0.5 * (w(i, j, k) + w(i, j, k + 1));

    Real d[6];
    if (houc)
    {
        if (mask == 3) { houc5(Psi, i, j, k, dx, d); }
        else if (mask == 2) { houc3(Psi, i, j, k, dx, d); }
        else { firstOrder(Psi, i, j, k, dx, d); }
    }
    else
    {
        if (mask == 3) { weno5(Psi, i, j, k, dx, d); }
        else { firstOrder(Psi, i, j, k, dx, d); }
    }

    const Real Psix = (u_Mid > 0.0) ? d[0] : d[1];
    const Real Psiy = (v_Mid > 0.0) ? d[2] : d[3];
    const Real Psiz = (w_Mid > 0.0) ? d[4] : d[5];
    return -dt * (u_Mid * Psix + v_Mid * Psiy + w_Mid * Psiz);
}

//! Interface::ComputePhiFromPsi, with 2 eps (eps = 0.75 min(dx)) computed once by the caller
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real phiFromPsi(Real Ps, Real two_eps) noexcept
{
    return 0.5 + 0.5 * std::tanh(Ps / two_eps);
}

//! Appends the cells of bx for which pred(i, j, k) is true to list, in the box's cell order (x fastest), the order of the
//! loops it replaces. CPU: one ordered pass, or one per slab of planes shared among threads. GPU builds (Round 3, convention C8): a count, then an exclusive scan over
//! the box's cells, which keeps that order; INCFSI_LIST_SCAN selects the scan on a CPU build (used to test it)
template <class P>
void appendCells(const amrex::Box &bx, P const &pred, amrex::Gpu::DeviceVector<amrex::IntVect> &list)
{
#if defined(AMREX_USE_GPU) || defined(INCFSI_LIST_SCAN)
    amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
    amrex::ReduceData<amrex::Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> ReduceTuple
    {
        return {pred(i, j, k) ? amrex::Long(1) : amrex::Long(0)};
    });
    const amrex::Long count = amrex::get<0>(reduce_data.value(reduce_op));
    if (count == 0) { return; }
    const std::size_t n0 = list.size();
    list.resize(n0 + static_cast<std::size_t>(count));
    amrex::IntVect *out = list.data() + n0;
    const amrex::Box b = bx;
    amrex::Scan::PrefixSum<amrex::Long>(b.numPts(),
        [=] AMREX_GPU_DEVICE(amrex::Long m) noexcept -> amrex::Long
        {
            const amrex::IntVect iv = b.atOffset(m);
            return pred(iv[0], iv[1], iv[2]) ? 1 : 0;
        },
        [=] AMREX_GPU_DEVICE(amrex::Long m, amrex::Long s) noexcept
        {
            const amrex::IntVect iv = b.atOffset(m);
            if (pred(iv[0], iv[1], iv[2])) { out[s] = iv; }
        },
        amrex::Scan::Type::exclusive, amrex::Scan::noRetSum);
#else
    if (threadBoxActive(bx))
    {
        //! threads: each takes a slab of planes and lists its cells; the slabs' lists follow one another in the list
        const std::vector<Slab> slabs = makeSlabs({bx});
        const int ns = static_cast<int>(slabs.size());
        std::vector<std::vector<amrex::IntVect>> found(ns);
        threadEach(ns, [&](int s)
        {
            amrex::LoopOnCpu(slabs[s].bx, [&](int i, int j, int k)
            {
                if (pred(i, j, k)) { found[s].push_back(amrex::IntVect(AMREX_D_DECL(i, j, k))); }
            });
        });
        std::size_t n = list.size(), to = n;
        for (const auto &f : found) { n += f.size(); }
        list.resize(n);
        for (const auto &f : found)
        {
            std::copy(f.begin(), f.end(), list.begin() + static_cast<std::ptrdiff_t>(to));
            to += f.size();
        }
        return;
    }
    amrex::LoopOnCpu(bx, [&](int i, int j, int k)
    {
        if (pred(i, j, k)) { list.push_back(amrex::IntVect(AMREX_D_DECL(i, j, k))); }
    });
#endif
}

} // namespace lsk
} // namespace mycode

#endif
