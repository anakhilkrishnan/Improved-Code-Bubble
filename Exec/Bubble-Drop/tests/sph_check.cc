// Check of the spherical-harmonic modal analysis (R1-10, docs/r1-10-modal-analysis.md).
//
//   tests/sph_check <run>/Output/modes/<name> [--serial]
//
// Needs a run with sph_dump_points = 1, which writes the points of every call to
// Output/modes/<name>_points_<step>.bin. For each such file this program
//   1. builds the matrix rows twice, with SphHarmonicRows and with
//      boost::math::spherical_harmonic, and checks that they agree bit for bit;
//   2. fits the points with the serial method (pivoted QR in double, as leastSquares does)
//      and, as a reference, with the same pivoted QR in long double, on r minus its mean
//      (the mean added back to c0 afterwards: the same fit, since c0 multiplies a constant).
//      Without that subtraction the long-double rounding of r ~ 7 alone moves the small
//      coefficients by up to ~7e-18, more than a nearly spherical drop allows (0018);
//   3. reads the line of <name>.dat with the same time and compares it:
//      --serial   the line must equal the serial method's line character for character
//                 (a run with sph_method = serial);
//      otherwise  (a run with sph_method = distributed) no value may be further from the
//                 reference than 1e-10 times the size of the shape's deviation from a sphere
//                 (the rms of r minus c0), beyond the rounding of the printed digits.
//      It also reports how far today's serial method is from the reference, and how many
//      of the real modes (|value| above 1e-6 times that deviation) print differently.
// Exit code: 0 every check passed, 1 a check failed, 2 files missing or unreadable.
//
// Build: tests/build_sph_check.sh (uses EIGEN_DIR and BOOST_DIR of the GNUmakefile).
// The file ends in .cc, not .cpp: the solver's GNUmakefile compiles every .cpp under
// Exec/Bubble-Drop into the solver, and this program has a main() of its own.
// It lists the folder with POSIX opendir/readdir, not std::filesystem, which GCC 8 keeps
// in a separate library (libstdc++fs).

#include <SphHarmonicRows.H>
#include <Eigen/Dense>

#include <dirent.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using MatL = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
using VecL = Eigen::Matrix<long double, Eigen::Dynamic, 1>;

static std::string fmt (double v)
{
    char s[64];
    std::snprintf(s, sizeof(s), "%.6e", v);
    return s;
}

// half a unit in the 7th significant digit of v: the rounding of the printed value
static double printRounding (double v)
{
    if (v == 0.0)
        return 0.0;
    return 0.5 * std::pow(10.0, std::floor(std::log10(std::abs(v))) - 6);
}

int main (int argc, char **argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: sph_check <run>/Output/modes/<name> [--serial]\n");
        return 2;
    }
    const std::string base = argv[1];
    const bool serialRun = (argc > 2 && std::string(argv[2]) == "--serial");
    const std::string::size_type slash = base.rfind('/');
    const std::string dir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : base.substr(0, slash));
    const std::string name = (slash == std::string::npos) ? base : base.substr(slash + 1);

    // the modes file, by the time string at the start of each line
    std::map<std::string, std::vector<std::string>> lines;
    {
        std::ifstream in(base + ".dat");
        if (!in)
        {
            std::fprintf(stderr, "cannot read %s.dat\n", base.c_str());
            return 2;
        }
        std::string line;
        while (std::getline(in, line))
        {
            std::vector<std::string> f;
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, '\t'))
                if (!tok.empty())
                    f.push_back(tok);
            if (!f.empty())
                lines[f[0]] = std::vector<std::string>(f.begin() + 1, f.end());
        }
    }

    // the points files next to it: <name>_points_<step>.bin
    std::vector<std::string> dumps;
    if (DIR *d = opendir(dir.c_str()))
    {
        const std::string prefix = name + "_points_", ext = ".bin";
        while (const dirent *e = readdir(d))
        {
            const std::string fn = e->d_name;
            if (fn.size() > prefix.size() + ext.size() && fn.compare(0, prefix.size(), prefix) == 0 &&
                fn.compare(fn.size() - ext.size(), ext.size(), ext) == 0)
                dumps.push_back(fn);
        }
        closedir(d);
    }
    std::sort(dumps.begin(), dumps.end());
    if (dumps.empty())
    {
        std::fprintf(stderr, "no %s_points_*.bin next to %s.dat (run with sph_dump_points = 1)\n", name.c_str(), base.c_str());
        return 2;
    }

    int failed = 0;
    for (const std::string &fn : dumps)
    {
        const std::string p = dir + "/" + fn;
        std::ifstream in(p, std::ios::binary);
        char magic[8];
        int N = 0, L = 0;
        double t = 0.0, c[3];
        in.read(magic, 8);
        in.read(reinterpret_cast<char *>(&N), sizeof(int));
        in.read(reinterpret_cast<char *>(&L), sizeof(int));
        in.read(reinterpret_cast<char *>(&t), sizeof(double));
        in.read(reinterpret_cast<char *>(c), sizeof(c));
        std::vector<double> xyz(3 * static_cast<size_t>(N));
        in.read(reinterpret_cast<char *>(xyz.data()), sizeof(double) * xyz.size());
        if (!in || std::strncmp(magic, "SPHPTS1", 8) != 0)
        {
            std::fprintf(stderr, "%s: not a points file of sph_dump_points\n", p.c_str());
            return 2;
        }
        const int n = L * L;

        // 1. rows, as the solver builds them, and as Boost gives them
        mycode::SphHarmonicRows rows(L);
        Eigen::MatrixXd A(N, n), B(N, n);
        Eigen::VectorXd r(N);
        for (int i = 0; i < N; i++)
        {
            double x = xyz[3 * i] - c[0], y = xyz[3 * i + 1] - c[1], z = xyz[3 * i + 2] - c[2];
            r[i] = std::sqrt(x * x + y * y + z * z);
            const double th = std::acos(z / r[i]);
            const double ph = std::atan2(y, x);
            rows.fill(th, ph, A.data() + i, N);
            B(i, 0) = 1.0;
            int l = 1;
            for (int j = 1; j < L; j++)
                for (int k = 0; k <= j; k++)
                {
                    std::complex<double> Y = boost::math::spherical_harmonic(j, k, th, ph);
                    B(i, l++) = Y.real();
                    if (k > 0)
                        B(i, l++) = -Y.imag();
                }
        }
        const bool rowsSame = (N == 0) || std::memcmp(A.data(), B.data(), sizeof(double) * A.size()) == 0;

        // 2. the serial method (as leastSquares) and the long-double reference
        Eigen::VectorXd ser = Eigen::ColPivHouseholderQR<Eigen::MatrixXd>(B).solve(r);
        // reference: the same fit in long double, on r minus its mean (the mean added back to c0)
        const VecL rL = r.cast<long double>();
        const long double meanL = (N > 0) ? rL.mean() : 0.0L;
        VecL ref = MatL(B.cast<long double>()).colPivHouseholderQr().solve(VecL(rL.array() - meanL));
        if (n > 0)
            ref[0] += meanL;
        double s2 = 0.0;
        for (int i = 0; i < N; i++)
        {
            const double d = r[i] - static_cast<double>(ref[0]);
            s2 += d * d;
        }
        const double dev = std::sqrt(s2 / std::max(N, 1));
        const double tol = 1.0e-10 * dev;

        // 3. the line of the modes file with this time
        const std::string ts = fmt(t);
        auto it = lines.find(ts);
        std::printf("%s (t = %s, %d points):", fn.c_str(), ts.c_str(), N);
        if (!rowsSame)
        {
            std::printf(" ROWS DIFFER from Boost;");
            failed++;
        }
        if (it == lines.end() || static_cast<int>(it->second.size()) < n)
        {
            std::printf(" no complete line with this time in %s.dat\n", name.c_str());
            failed++;
            continue;
        }
        const std::vector<std::string> &f = it->second;

        if (serialRun)
        {
            int differ = 0;
            for (int k = 0; k < n; k++)
                if (f[k] != fmt(ser[k]))
                    differ++;
            std::printf(" rows %s; line %s the serial method's", rowsSame ? "identical to Boost" : "DIFFER",
                        differ == 0 ? "identical to" : "DIFFERENT from");
            if (differ)
            {
                std::printf(" (%d of %d values)", differ, n);
                failed++;
            }
            std::printf("\n");
            continue;
        }

        double excess = 0.0, excessSerial = 0.0;
        int real = 0, realPrinted = 0;
        for (int k = 0; k < n; k++)
        {
            const double rk = static_cast<double>(ref[k]);
            const double fk = std::strtod(f[k].c_str(), nullptr);
            excess = std::max(excess, std::abs(fk - rk) - printRounding(rk));
            excessSerial = std::max(excessSerial, std::abs(ser[k] - rk));
            if (std::abs(rk) > 1.0e-6 * dev)
            {
                real++;
                if (f[k] != fmt(rk))
                    realPrinted++;
            }
        }
        const bool ok = excess <= tol;
        if (!ok)
            failed++;
        std::printf(" rows %s; largest error beyond print rounding %.1e (limit %.1e) %s;"
                    " serial method %.1e; real modes printed differently from the reference: %d of %d\n",
                    rowsSame ? "identical to Boost" : "DIFFER", std::max(excess, 0.0), tol, ok ? "PASS" : "FAIL",
                    excessSerial, realPrinted, real);
    }
    std::printf(failed ? "SOME CHECKS FAILED\n" : "ALL CHECKS PASSED\n");
    return failed ? 1 : 0;
}
