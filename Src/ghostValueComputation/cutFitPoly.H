#ifndef _cutFitPoly_H_
#define _cutFitPoly_H_

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <AMReX_GpuQualifiers.H>
#include <AMReX_Extension.H>
#include <AMReX_REAL.H>

//! The cut-cell fits in reduced form (ghost.cut_fit_cache = 3; docs/r3-cut-cell-poly.md).
//!
//! Both fits of a cut cell, the shear-free velocity fit and the pressure fit (3rd order), are least-squares fits of
//! quadratic polynomials over the same N fluid cells, all with row weight 1, whose offsets from the cut cell are
//! integers. With the basis f(x) = (1, x, y, z, x^2, xy, y^2, xz, yz, z^2) and V the N x 10 matrix of its values:
//!
//!   velocity:  u, v and w are one polynomial each (30 coefficients a), fitted separately, tied by linear conditions
//!              D a = 0: zero divergence (4) and no tangential stress at each crossing (2 per crossing)
//!   pressure:  one polynomial (10 coefficients) that takes the interface pressure at each crossing: C a = d
//!
//! This is the problem that ghostVelocity::shearFree_Vel_Third_Order and ghostPressure::CLS solve: there the divergence
//! conditions are used to eliminate the 4 z-coefficients of w, here they are kept as conditions. Same minimiser.
//!
//! With V^T V = R^T R (V^T V has integer entries, so it is exact in doubles), a linear output e^T a of the solution is
//!     e^T a = X^T (V^T b),   X = R^-1 (I - P) R^-T e,   P the projector on the range of Y = R^-T D^T
//! (block by block for u, v, w). So
//!   - all matrices have a small fixed size (30 x at most 16), whatever N is;
//!   - what is kept per output is X: 10 numbers per velocity component. The weight of a stencil cell with offset o is
//!     f(o).X, so the N x 3 weights themselves need not be stored;
//!   - a pass is the 10 moments V^T b of each field over the stencil cells, and a small product.
//! How well the fits meet their conditions (Max_P_Comp, Max_Vel_Comp) is measured from the coefficients a themselves:
//! velocityCoefficients and pressureCoefficients give them for the moments of a pass.
//!
//! Plain arrays, no allocation, no library: the functions can run inside a GPU kernel as they are.

namespace mycode
{
namespace cutfit
{

constexpr int NB = 10;                 //! basis functions
constexpr int MAXC = 6;                //! crossings of a cut cell, at most one per face
constexpr int MAXP = 4 + 2 * MAXC;     //! conditions of the velocity fit
constexpr int MAXK = 3 + MAXC;         //! outputs of the velocity fit: u, v, w at the cell; normal stress per crossing
constexpr int NMOM = 36;               //! moments x^p y^q z^s with p + q + s <= 4 (35, padded to 36)

//! values of the basis and of the moment products at every cell of the (2r+1)^3 block around the cut cell; cell index
//! t = (i + r) + (j + r)(2r + 1) + (k + r)(2r + 1)^2, the order in which the stencil is collected
struct Tables
{
    int r = 0, w = 0, W3 = 0;
    std::vector<int> mom;              //! mom[NMOM * t + q]
    std::vector<double> f;             //! f[NB * t + a]
    std::array<int, NB * NB> gram{};   //! V^T V entry (a, b) = moment gram[NB * a + b]

    explicit Tables(int r_) : r(r_), w(2 * r_ + 1), W3(w * w * w)
    {
        int e[NMOM][3] = {}, id[5][5][5] = {}, n = 0;
        for (int s = 0; s <= 4; s++)
            for (int p = s; p >= 0; p--)
                for (int q = s - p; q >= 0; q--)
                {
                    e[n][0] = p; e[n][1] = q; e[n][2] = s - p - q;
                    id[p][q][s - p - q] = n++;
                }
        const int b[NB][3] = {{0,0,0}, {1,0,0}, {0,1,0}, {0,0,1}, {2,0,0}, {1,1,0}, {0,2,0}, {1,0,1}, {0,1,1}, {0,0,2}};
        for (int a = 0; a < NB; a++)
            for (int c = 0; c < NB; c++)
                gram[NB * a + c] = id[b[a][0] + b[c][0]][b[a][1] + b[c][1]][b[a][2] + b[c][2]];
        auto ipow = [](int x, int p) { int v = 1; while (p-- > 0) v *= x; return v; };
        mom.assign(static_cast<std::size_t>(W3) * NMOM, 0);
        f.assign(static_cast<std::size_t>(W3) * NB, 0.0);
        for (int t = 0; t < W3; t++)
        {
            const int o[3] = {t % w - r, (t / w) % w - r, t / (w * w) - r};
            for (int q = 0; q < n; q++) mom[NMOM * t + q] = ipow(o[0], e[q][0]) * ipow(o[1], e[q][1]) * ipow(o[2], e[q][2]);
            for (int a = 0; a < NB; a++) f[NB * t + a] = ipow(o[0], b[a][0]) * ipow(o[1], b[a][1]) * ipow(o[2], b[a][2]);
        }
    }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void basis(double x, double y, double z, double *f) noexcept
{
    f[0] = 1.0; f[1] = x; f[2] = y; f[3] = z; f[4] = x * x; f[5] = x * y; f[6] = y * y; f[7] = x * z; f[8] = y * z; f[9] = z * z;
}

//! V^T V = R^T R, R upper triangular (row-major). False if the stencil cells do not determine a quadratic polynomial,
//! or so poorly that a relative pivot falls below 1e-10 (all cells in two planes, say): the caller then uses the old fit
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool factorGram(const double *M, double *R) noexcept
{
    for (int j = 0; j < NB; j++)
    {
        for (int i = 0; i < j; i++)
        {
            double s = M[NB * i + j];
            for (int k = 0; k < i; k++) s -= R[NB * k + i] * R[NB * k + j];
            R[NB * i + j] = s / R[NB * i + i];
            R[NB * j + i] = 0.0;
        }
        double s = M[NB * j + j];
        for (int k = 0; k < j; k++) s -= R[NB * k + j] * R[NB * k + j];
        if (!(s > 1.0e-10 * M[NB * j + j])) return false;
        R[NB * j + j] = std::sqrt(s);
    }
    return true;
}

//! B := R^-T B for a 10 x K block (row-major, K columns)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solveRT(const double *R, double *B, int K) noexcept
{
    for (int i = 0; i < NB; i++)
    {
        for (int l = 0; l < i; l++)
        {
            const double c = R[NB * l + i];
            for (int k = 0; k < K; k++) B[K * i + k] -= c * B[K * l + k];
        }
        for (int k = 0; k < K; k++) B[K * i + k] /= R[NB * i + i];
    }
}

//! B := R^-1 B
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solveR(const double *R, double *B, int K) noexcept
{
    for (int i = NB - 1; i >= 0; i--)
    {
        for (int l = i + 1; l < NB; l++)
        {
            const double c = R[NB * i + l];
            for (int k = 0; k < K; k++) B[K * i + k] -= c * B[K * l + k];
        }
        for (int k = 0; k < K; k++) B[K * i + k] /= R[NB * i + i];
    }
}

//! Householder QR of Y (L x p, row-major, destroyed), then E := (I - Q Q^T) E for the L x K matrix E.
//! With wd: also wd := Ry^-1 Q^T E (p x K), the weights of the condition values.
//! With d (p x K): the conditions take the values d instead of zero, E := (I - Q Q^T) E + Q Ry^-T d.
//! False if a condition depends on the ones before it (what is left of its column is below sqrt(dep_tol) of it, rounding
//! noise that would be taken for a direction; default 1e-10): the caller then uses the old fit
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool projectOut(double *Y, int L, int p, double *E, int K, double *wd, const double *d = nullptr, double dep_tol = 1.0e-20) noexcept
{
    double v0[MAXP], tau[MAXP], y[MAXP], e[MAXK];
    //! E := H_j E for the reflector j
    auto reflect = [&](int j)
    {
        for (int k = 0; k < K; k++) e[k] = v0[j] * E[K * j + k];
        for (int i = j + 1; i < L; i++)
        {
            const double v = Y[p * i + j];
            for (int k = 0; k < K; k++) e[k] += v * E[K * i + k];
        }
        for (int k = 0; k < K; k++) e[k] *= tau[j];
        for (int k = 0; k < K; k++) E[K * j + k] -= v0[j] * e[k];
        for (int i = j + 1; i < L; i++)
        {
            const double v = Y[p * i + j];
            for (int k = 0; k < K; k++) E[K * i + k] -= v * e[k];
        }
    };
    for (int j = 0; j < p; j++)
    {
        for (int c = j; c < p; c++) y[c] = 0.0;
        for (int i = j + 1; i < L; i++)
        {
            const double v = Y[p * i + j];
            for (int c = j; c < p; c++) y[c] += v * Y[p * i + c];
        }
        const double al = Y[p * j + j];
        const double rest = al * al + y[j];
        double full = rest;
        for (int i = 0; i < j; i++) full += Y[p * i + j] * Y[p * i + j];
        if (!(rest > dep_tol * full)) return false;
        const double nrm = std::sqrt(rest);
        const double be = (al > 0.0) ? -nrm : nrm;
        v0[j] = al - be;
        tau[j] = 2.0 / (v0[j] * v0[j] + y[j]);
        for (int c = j + 1; c < p; c++) y[c] = (v0[j] * Y[p * j + c] + y[c]) * tau[j];
        for (int c = j + 1; c < p; c++) Y[p * j + c] -= y[c] * v0[j];
        for (int i = j + 1; i < L; i++)
        {
            const double v = Y[p * i + j];
            for (int c = j + 1; c < p; c++) Y[p * i + c] -= y[c] * v;
        }
        Y[p * j + j] = be;
        reflect(j);
    }
    if (wd)
    {
        for (int i = p - 1; i >= 0; i--)
        {
            for (int k = 0; k < K; k++)
            {
                double s = E[K * i + k];
                for (int c = i + 1; c < p; c++) s -= Y[p * i + c] * wd[K * c + k];
                wd[K * i + k] = s / Y[p * i + i];
            }
        }
    }
    for (int i = 0; i < K * p; i++) E[i] = 0.0;
    if (d)
    {
        for (int i = 0; i < p; i++)
        {
            for (int k = 0; k < K; k++)
            {
                double s = d[K * i + k];
                for (int c = 0; c < i; c++) s -= Y[p * c + i] * E[K * c + k];
                E[K * i + k] = s / Y[p * i + i];
            }
        }
    }
    for (int j = p - 1; j >= 0; j--) reflect(j);
    return true;
}

//! the two tangents to the level-set gradient n, as in ghostVelocity::shearFree_Vel_Third_Order (not normalised)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void tangents(const double *n, double *t1, double *t2) noexcept
{
    const double nx = n[0], ny = n[1], nz = n[2];
    if (std::fabs(ny + nz) > std::fabs(ny - nz))
    {
        t1[0] = ny + nz;    t2[0] = nx * (nz - ny) - ny * ny - nz * nz;
        t1[1] = nz - nx;    t2[1] = ny * (nz + nx) + nx * nx + nz * nz;
        t1[2] = -(nx + ny); t2[2] = nz * (nx - ny) - nx * nx - ny * ny;
    }
    else
    {
        t1[0] = ny - nz;    t2[0] = nx * (ny + nz) - ny * ny - nz * nz;
        t1[1] = nz - nx;    t2[1] = ny * (nz + nx) - nx * nx - nz * nz;
        t1[2] = nx - ny;    t2[2] = nz * (nx + ny) - nx * nx - ny * ny;
    }
}

//! n . (grad u + grad u^T) . t at the point x, as a linear function of the 30 coefficients: written to q[s * (0..29)]
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void stressFunctional(const double *n, const double *t, const double *x, double *q, int s) noexcept
{
    for (int c = 0; c < 3; c++)
    {
        //! coefficients of d u_c / d x_b
        const double g0 = n[c] * t[0] + n[0] * t[c], g1 = n[c] * t[1] + n[1] * t[c], g2 = n[c] * t[2] + n[2] * t[c];
        double *a = q + s * NB * c;
        a[0]     = 0.0;
        a[1 * s] = g0;
        a[2 * s] = g1;
        a[3 * s] = g2;
        a[4 * s] = 2.0 * x[0] * g0;
        a[5 * s] = x[1] * g0 + x[0] * g1;
        a[6 * s] = 2.0 * x[1] * g1;
        a[7 * s] = x[2] * g0 + x[0] * g2;
        a[8 * s] = x[2] * g1 + x[1] * g2;
        a[9 * s] = 2.0 * x[2] * g2;
    }
}

//! The conditions of the velocity fit, one per column of Y (30 x p, row-major, p = 4 + 2 m), for m crossings at the
//! offsets x[3 i] with the level-set gradient n[3 i]
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void velocityConditions(int m, const double *x, const double *n, double *Y) noexcept
{
    const int p = 4 + 2 * m;
    for (int i = 0; i < 3 * NB * p; i++) Y[i] = 0.0;
    //! zero divergence (its constant, x, y and z parts) ...
    auto D = [&](int c, int a) -> double & { return Y[p * a + c]; };
    D(0, 1) = 1.0; D(0, 12) = 1.0; D(0, 23) = 1.0;
    D(1, 4) = 2.0; D(1, 15) = 1.0; D(1, 27) = 1.0;
    D(2, 5) = 1.0; D(2, 16) = 2.0; D(2, 28) = 1.0;
    D(3, 7) = 1.0; D(3, 18) = 1.0; D(3, 29) = 2.0;
    //! ... and no stress along the two tangents at every crossing
    for (int i = 0; i < m; i++)
    {
        double t1[3], t2[3];
        tangents(n + 3 * i, t1, t2);
        stressFunctional(n + 3 * i, t1, x + 3 * i, Y + 4 + i, p);
        stressFunctional(n + 3 * i, t2, x + 3 * i, Y + 4 + m + i, p);
    }
}

//! Velocity fit of a cut cell with m crossings at the offsets x[3 i], level-set gradient n[3 i], cell size dx.
//! X (30 x K, row-major, K = 3 + m): column k gives output k as sum over the components c and basis functions a of
//! X[K (10 c + a) + k] * (moment a of component c). Outputs: u, v, w at the cut cell, then the normal stress at each
//! crossing divided by the viscosity (InterceptData::norm_shear_ / Mu). False: see projectOut
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool velocityFit(const double *R, int m, const double *x, const double *n, double dx, double *X, double dep_tol = 1.0e-20) noexcept
{
    const int p = 4 + 2 * m, K = 3 + m;
    double Y[3 * NB * MAXP];
    velocityConditions(m, x, n, Y);
    for (int i = 0; i < 3 * NB * K; i++) X[i] = 0.0;

    //! outputs
    X[0] = 1.0;
    X[K * NB + 1] = 1.0;
    X[K * 2 * NB + 2] = 1.0;
    for (int i = 0; i < m; i++)
    {
        const double *g = n + 3 * i;
        stressFunctional(g, g, x + 3 * i, X + 3 + i, K);
        const double s = 1.0 / (dx * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + 1.0E-12));
        for (int a = 0; a < 3 * NB; a++) X[K * a + 3 + i] *= s;
    }

    for (int c = 0; c < 3; c++)
    {
        solveRT(R, Y + p * NB * c, p);
        solveRT(R, X + K * NB * c, K);
    }
    if (!projectOut(Y, 3 * NB, p, X, K, nullptr, nullptr, dep_tol)) return false;
    for (int c = 0; c < 3; c++) solveR(R, X + K * NB * c, K);
    return true;
}

//! Pressure fit: the value at the cut cell is sum_a X[a] * (moment a of P) + sum_i wd[i] * (interface pressure i).
//! False: see projectOut
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool pressureFit(const double *R, int m, const double *x, double *X, double *wd, double dep_tol = 1.0e-20) noexcept
{
    double Y[NB * MAXC];
    for (int i = 0; i < m; i++)
    {
        double f[NB];
        basis(x[3 * i], x[3 * i + 1], x[3 * i + 2], f);
        for (int a = 0; a < NB; a++) Y[m * a + i] = f[a];
    }
    X[0] = 1.0;
    for (int a = 1; a < NB; a++) X[a] = 0.0;
    solveRT(R, Y, m);
    solveRT(R, X, 1);
    if (!projectOut(Y, NB, m, X, 1, wd, nullptr, dep_tol)) return false;
    solveR(R, X, 1);
    return true;
}

//! The 30 coefficients C (u, v, w; 10 each) of the velocity fit whose fields have the moments S. False: see projectOut
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool velocityCoefficients(const double *R, int m, const double *x, const double *n, const double *S, double *C) noexcept
{
    const int p = 4 + 2 * m;
    double Y[3 * NB * MAXP];
    velocityConditions(m, x, n, Y);
    for (int a = 0; a < 3 * NB; a++) C[a] = S[a];
    for (int c = 0; c < 3; c++)
    {
        solveRT(R, Y + p * NB * c, p);
        solveRT(R, C + NB * c, 1);
    }
    if (!projectOut(Y, 3 * NB, p, C, 1, nullptr)) return false;
    for (int c = 0; c < 3; c++) solveR(R, C + NB * c, 1);
    return true;
}

//! The 10 coefficients C of the pressure fit with the moments S and the interface pressures d. False: see projectOut
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool pressureCoefficients(const double *R, int m, const double *x, const double *S, const double *d, double *C) noexcept
{
    double Y[NB * MAXC];
    for (int i = 0; i < m; i++)
    {
        double f[NB];
        basis(x[3 * i], x[3 * i + 1], x[3 * i + 2], f);
        for (int a = 0; a < NB; a++) Y[m * a + i] = f[a];
    }
    for (int a = 0; a < NB; a++) C[a] = S[a];
    solveRT(R, Y, m);
    solveRT(R, C, 1);
    if (!projectOut(Y, NB, m, C, 1, nullptr, d)) return false;
    solveR(R, C, 1);
    return true;
}

} // namespace cutfit
} /*End namespace mycode */

#endif
