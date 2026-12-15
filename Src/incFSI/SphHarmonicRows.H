#ifndef INCFSI_SPH_HARMONIC_ROWS_H
#define INCFSI_SPH_HARMONIC_ROWS_H

//! Rows of the matrix of the spherical-harmonic modal analysis (incFSI::SpHModalAnalysis).
//!
//! For a point (theta, phi) a row holds, in this order:
//!   1, then for l = 1 .. L-1 and m = 0 .. l:  Re Y_l^m          (m = 0)
//!                                             Re Y_l^m, -Im Y_l^m (m > 0)
//! so that Y_l^m starts in column l*l (m = 0) or l*l + 2m - 1 (m > 0).
//!
//! Every value is bitwise identical to boost::math::spherical_harmonic(l, m, theta, phi),
//! which the analysis called once per (l, m). This class calls the same Boost functions on
//! the same arguments, in the same order and in the same working precision (Boost's
//! evaluation type for double: long double by default). It only avoids repeating work:
//!   - per (l, m), independent of the point: the normalisation factor
//!     sqrt(tgamma_delta_ratio(l-m+1, 2m) * (2l+1)/(4 pi));
//!   - per m, independent of the point: double_factorial(2m-1);
//!   - per point: sin(theta), cos(theta) and the phase check of odd m;
//!   - per point and m: |sin theta|^m, cos(m phi), sin(m phi), and the Legendre recurrence
//!     over l. Boost restarts the recurrence from P_m^m for every l; the value for l is the
//!     state of that same recurrence after l - m steps, so running it once and keeping each
//!     state gives the same numbers.
//! The check program Exec/Bubble-Drop/tests/sph_check.cpp compares every entry with Boost (R1-10).

#include <boost/math/special_functions/spherical_harmonic.hpp>
#include <boost/math/special_functions/legendre.hpp>
#include <boost/math/special_functions/factorials.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/math/policies/policy.hpp>
#include <boost/math/tools/config.hpp>
#include <cmath>
#include <vector>

namespace mycode
{

class SphHarmonicRows
{
public:
    using Pol = boost::math::policies::policy<>;
    //! Boost's working type for double arguments under the default policy (long double unless
    //! BOOST_MATH_PROMOTE_DOUBLE_POLICY is false, in which case double, as in Boost itself)
    using T = typename boost::math::policies::evaluation<double, Pol>::type;

    //! L = sph_l (the input N_modes); a row has L*L columns
    explicit SphHarmonicRows(int L)
    :
    L_(L),
    pref_(L * L, T(0)),
    dfact_(L, T(0))
    {
        BOOST_MATH_STD_USING
        const Pol pol;
        for (int l = 1; l < L_; l++)
        {
            for (int m = 0; m <= l; m++)
            {
                // as spherical_harmonic_prefix(n = l, m, theta, pol), with n and m unsigned there
                const unsigned n = l, mu = m;
                T prefix = boost::math::tgamma_delta_ratio(static_cast<T>(n - mu + 1), static_cast<T>(2 * mu), pol);
                prefix *= (2 * n + 1) / (4 * boost::math::constants::pi<T>());
                prefix = sqrt(prefix);
                pref_[l * L_ + m] = prefix;
            }
        }
        for (int m = 1; m < L_; m++)
        {
            // as legendre_p_imp(l, m, x, sin_theta_power, pol)
            dfact_[m] = boost::math::double_factorial<T>(2 * m - 1, pol);
        }
    }

    int cols() const { return L_ * L_; }

    //! the row for one point; row[c] for c = 0 .. L*L-1, with stride between entries
    //! (stride = number of rows for a column-major matrix)
    void fill(double th, double ph, double *row, long stride) const
    {
        BOOST_MATH_STD_USING
        const Pol pol;
        static const char *function = "boost::math::spherical_harmonic<%1%>(int, int, %1%, %1%)";

        // as boost::math::spherical_harmonic(n, m, th, ph): arguments converted to the working type
        const T theta = static_cast<T>(th);
        const T phi = static_cast<T>(ph);

        // phase check of odd m (Boost does it for every odd m; it depends only on theta)
        bool odd_flip = false;
        {
            T mod = boost::math::tools::fmod_workaround(theta, T(2 * boost::math::constants::pi<T>()));
            if (mod < 0)
                mod += 2 * boost::math::constants::pi<T>();
            if (mod > boost::math::constants::pi<T>())
                odd_flip = true;
        }

        // as spherical_harmonic_prefix
        const T sin_theta = sin(theta);
        const T x = cos(theta);
        if ((x < -1) || (x > 1))
        {
            // Boost raises its domain error here (legendre_p_imp); keep that behaviour
            boost::math::policies::raise_domain_error<T>(
                "boost::math::legendre_p<%1%>(int, int, %1%)",
                "The associated Legendre Polynomial is defined for"
                " -1 <= x <= 1, but got x = %1%.", x, pol);
        }

        row[0] = 1.0;

        for (int m = 0; m < L_; m++)
        {
            const T cm = cos(m * phi);
            const T sm = sin(m * phi);
            const bool flip = (m & 1) && odd_flip;

            // the associated Legendre function P_l^m(x) for l = max(m, 1) .. L-1
            T p0 = 0;   // both are set before they are read; the start values only
            T p1 = 0;   // keep the compiler from warning
            int l;
            if (m == 0)
            {
                // legendre_p_imp: (l == 1, m == 0) returns x; l >= 2 goes to legendre_p(l, x),
                // whose recurrence starts from p0 = 1, p1 = x (the same x for l = 1)
                p0 = 1;
                p1 = x;
                l = 1;
            }
            else
            {
                const T sin_theta_power = static_cast<T>(pow(fabs(sin_theta), T(m)));
                p0 = dfact_[m] * sin_theta_power;
                if (m & 1)
                    p0 *= -1;
                l = m;
            }

            for (; l < L_; l++)
            {
                T leg;
                if (m == 0)
                {
                    // P_l(x): l = 1 is p1 = x; then one recurrence step per l
                    if (l >= 2)
                    {
                        std::swap(p0, p1);
                        p1 = static_cast<T>(boost::math::legendre_next(static_cast<unsigned>(l - 1), x, p0, p1));
                    }
                    leg = p1;
                }
                else
                {
                    if (l == m)
                    {
                        leg = p0;
                    }
                    else if (l == m + 1)
                    {
                        p1 = x * (2 * m + 1) * p0;
                        leg = p1;
                    }
                    else
                    {
                        std::swap(p0, p1);
                        p1 = boost::math::legendre_next(l - 1, m, x, p0, p1);
                        leg = p1;
                    }
                }

                const T prefix = pref_[l * L_ + m] * leg;
                T r = prefix * cm;
                T i = prefix * sm;
                if (flip)
                {
                    r = -r;
                    i = -i;
                }
                const double rd = boost::math::policies::checked_narrowing_cast<double, Pol>(r, function);
                const double id = boost::math::policies::checked_narrowing_cast<double, Pol>(i, function);

                const int c = l * l + (m == 0 ? 0 : 2 * m - 1);
                row[c * stride] = rd;
                if (m > 0)
                    row[(c + 1) * stride] = -id;
            }
        }
    }

private:
    int L_;
    std::vector<T> pref_;   //!< normalisation factor of Y_l^m at l*L + m
    std::vector<T> dfact_;  //!< double_factorial(2m - 1) at m
};

} // namespace mycode

#endif
