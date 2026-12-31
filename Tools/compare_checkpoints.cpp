// Compare two runs of the solver value by value: their checkpoints (InputR, Input), Data.dat and the modes files.
//
//   compare_checkpoints <run A> <run B>
//
// Needs nothing but a C++17 compiler (no Python, no AMReX). The test scripts of Tools/ compile and use it.
//
// - The order in which AMReX wrote the boxes into its files does not matter.
// - The same boxes in both runs: every box is compared with its twin, bit for bit, ghost cells too.
// - Other boxes (another rank count or amr.max_grid_size): each valid cell is compared with the cell at the same
//   place. On a face that two boxes share, all copies are compared.
//
// Exit code: 0 identical; 3 only ghost cells or text files differ; 1 valid cells differ; 2 could not compare.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using I3 = std::array<int, 3>;

struct Box {
    I3 lo, hi, type;
    long size() const { return long(hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1); }
    bool ok() const { return lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2]; }
    bool operator==(const Box& b) const { return lo == b.lo && hi == b.hi && type == b.type; }
    long index(int i, int j, int k) const {
        const long nx = hi[0] - lo[0] + 1, ny = hi[1] - lo[1] + 1;
        return (i - lo[0]) + nx * ((j - lo[1]) + ny * (k - lo[2]));
    }
    Box cells() const { Box c = *this; for (int d = 0; d < 3; ++d) { c.hi[d] -= type[d]; c.type[d] = 0; } return c; }
};
Box common(const Box& a, const Box& b) {
    Box c = a;
    for (int d = 0; d < 3; ++d) { c.lo[d] = std::max(a.lo[d], b.lo[d]); c.hi[d] = std::min(a.hi[d], b.hi[d]); }
    return c;
}
// reads "((0,0,0) (31,31,31) (0,0,0))" at s
bool read_box(const char* s, Box& b) {
    return std::sscanf(s, "((%d,%d,%d) (%d,%d,%d) (%d,%d,%d))", &b.lo[0], &b.lo[1], &b.lo[2], &b.hi[0], &b.hi[1], &b.hi[2],
                       &b.type[0], &b.type[1], &b.type[2]) == 9;
}

struct Fab { Box box; int ncomp = 0; std::vector<double> data; };

struct MultiFab {       // one field on one level: <name>_H and its data files
    std::string folder;
    int version = 0, ncomp = 0;
    I3 ngrow{};
    std::vector<Box> boxes;
    std::vector<std::pair<std::string, long>> where;

    explicit MultiFab(const std::string& name) : folder(name.substr(0, name.rfind('/') + 1)) {
        std::ifstream f(name + "_H");
        if (!f) throw std::runtime_error("cannot read " + name + "_H");
        std::string line;
        std::getline(f, line); version = std::stoi(line);
        std::getline(f, line);
        std::getline(f, line); ncomp = std::stoi(line);
        std::getline(f, line);
        if (std::sscanf(line.c_str(), " (%d,%d,%d)", &ngrow[0], &ngrow[1], &ngrow[2]) != 3) ngrow.fill(std::stoi(line));
        while (std::getline(f, line)) {
            Box b;
            if (line.compare(0, 10, "FabOnDisk:") == 0) {
                std::istringstream s(line.substr(10));
                std::string file; long offset;
                s >> file >> offset;
                where.emplace_back(file, offset);
            } else if (where.empty() && read_box(line.c_str(), b)) boxes.push_back(b);
        }
        if (boxes.empty() || boxes.size() != where.size()) throw std::runtime_error("unexpected contents in " + name + "_H");
    }

    Fab read(std::size_t i) const {
        const std::string file = folder + where[i].first;
        std::FILE* f = std::fopen(file.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot read " + file);
        Fab r;
        std::fseek(f, where[i].second, SEEK_SET);
        if (version == 1) {         // a line of text before each box: "FAB ((8, (...)),(8, (8 7 6 5 4 3 2 1)))((lo) (hi) (type)) ncomp"
            char head[512] = "";
            const bool got = std::fgets(head, sizeof head, f) != nullptr;
            const char* order = std::strstr(head, "(8 7 6 5 4 3 2 1)))");
            const char* at = order ? std::strstr(order, "((") : nullptr;
            const char* last = std::strrchr(head, ')');
            if (!got || !at || !read_box(at, r.box) || std::sscanf(last + 1, "%d", &r.ncomp) != 1) {
                std::fclose(f); throw std::runtime_error("unexpected box header in " + file);
            }
        } else {
            r.box = boxes[i]; r.ncomp = ncomp;
            for (int d = 0; d < 3; ++d) { r.box.lo[d] -= ngrow[d]; r.box.hi[d] += ngrow[d]; }
        }
        r.data.resize(r.box.size() * r.ncomp);
        const std::size_t n = std::fread(r.data.data(), sizeof(double), r.data.size(), f);
        std::fclose(f);
        if (n != r.data.size()) throw std::runtime_error(file + " ends early");
        return r;
    }
};

struct Result {
    long values = 0, differ = 0, ghosts = 0, ghosts_differ = 0;
    double largest = 0, diff = 0;
    double relative() const { return diff == 0 ? 0 : largest > 0 ? diff / largest : INFINITY; }
};

void compare_region(const Fab& a, const Fab& b, const Box& region, const Box* valid, Result& r) {
    for (int n = 0; n < a.ncomp; ++n)
        for (int k = region.lo[2]; k <= region.hi[2]; ++k)
            for (int j = region.lo[1]; j <= region.hi[1]; ++j) {
                const double* x = &a.data[n * a.box.size() + a.box.index(region.lo[0], j, k)];
                const double* y = &b.data[n * b.box.size() + b.box.index(region.lo[0], j, k)];
                const bool row = !valid || (j >= valid->lo[1] && j <= valid->hi[1] && k >= valid->lo[2] && k <= valid->hi[2]);
                for (int i = region.lo[0]; i <= region.hi[0]; ++i, ++x, ++y) {
                    std::uint64_t p, q;
                    std::memcpy(&p, x, 8); std::memcpy(&q, y, 8);
                    if (row && (!valid || (i >= valid->lo[0] && i <= valid->hi[0]))) {
                        ++r.values;
                        if (std::isfinite(*x)) r.largest = std::max(r.largest, std::fabs(*x));
                        if (p != q) {
                            ++r.differ;
                            const double d = std::fabs(*x - *y);
                            r.diff = std::isnan(d) ? INFINITY : std::max(r.diff, d);
                        }
                    } else { ++r.ghosts; r.ghosts_differ += p != q; }
                }
            }
}

Result compare_field(const std::string& a, const std::string& b) {
    const MultiFab A(a), B(b);
    if (A.ncomp != B.ncomp) throw std::runtime_error("different number of components: " + a);
    Result r;
    if (A.boxes == B.boxes) {
        for (std::size_t i = 0; i < A.boxes.size(); ++i) {
            const Fab x = A.read(i), y = B.read(i);
            if (!(x.box == y.box)) throw std::runtime_error("different ghost cells: " + a);
            compare_region(x, y, x.box, &A.boxes[i], r);
        }
        return r;
    }
    std::vector<Fab> y;
    for (std::size_t j = 0; j < B.boxes.size(); ++j) y.push_back(B.read(j));
    long cells_a = 0, cells_b = 0, cells_common = 0;
    for (const Box& q : B.boxes) cells_b += q.cells().size();
    for (std::size_t i = 0; i < A.boxes.size(); ++i) {
        const Fab x = A.read(i);
        cells_a += A.boxes[i].cells().size();
        for (std::size_t j = 0; j < B.boxes.size(); ++j) {
            const Box c = common(A.boxes[i], B.boxes[j]);
            if (!c.ok()) continue;
            const Box cc = common(A.boxes[i].cells(), B.boxes[j].cells());
            if (cc.ok()) cells_common += cc.size();
            compare_region(x, y[j], c, nullptr, r);
        }
    }
    if (cells_common != cells_a || cells_a != cells_b) throw std::runtime_error("the runs do not refine the same cells: " + a);
    return r;
}

std::vector<std::string> files(const std::string& pattern) {
    glob_t g;
    std::vector<std::string> v;
    if (glob(pattern.c_str(), 0, nullptr, &g) == 0) v.assign(g.gl_pathv, g.gl_pathv + g.gl_pathc);
    globfree(&g);
    return v;
}
bool read_all(const std::string& name, std::string& s) {
    std::ifstream f(name, std::ios::binary);
    s.assign(std::istreambuf_iterator<char>(f), {});
    return bool(f) || f.eof();
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s <run A> <run B>\n", argv[0]); return 2; }
    const std::string A = argv[1], B = argv[2];
    bool valid_differ = false, other_differ = false, failed = false;
    int compared = 0;
    for (const std::string chk : {"InputR", "Input"}) {
        const std::vector<std::string> list = files(A + "/" + chk + "/*/Level_*/*_H");
        if (list.empty() || files(B + "/" + chk + "/*/Level_*/*_H").size() != list.size()) {
            if (!list.empty() || !files(B + "/" + chk + "/*/Level_*/*_H").empty()) {
                std::printf("%-7s cannot be compared: it is not complete in both runs\n", chk.c_str()); failed = true;
            }
            continue;
        }
        Result all; double worst = 0; std::string where; bool bad = false;
        std::string table;
        for (const std::string& h : list) {
            const std::string rel = h.substr(A.size(), h.size() - A.size() - 2);
            const std::string field = rel.substr(rel.rfind('/') + 1), up = rel.substr(0, rel.rfind('/'));
            const std::string level = up.substr(up.rfind('_') + 1);
            try {
                const Result r = compare_field(A + rel, B + rel);
                all.values += r.values; all.differ += r.differ; all.ghosts += r.ghosts; all.ghosts_differ += r.ghosts_differ;
                if (r.relative() > worst) { worst = r.relative(); where = field + " on level " + level; }
                if (r.differ || r.ghosts_differ) {
                    char l[256];
                    std::snprintf(l, sizeof l, "    level %-2s %-14s %12ld of %12ld differ, at most %.2e in values up to %.2e (%.1e)%s\n",
                                  level.c_str(), field.c_str(), r.differ, r.values, r.diff, r.largest, r.relative(),
                                  r.ghosts_differ ? ("; ghost cells: " + std::to_string(r.ghosts_differ)).c_str() : "");
                    table += l;
                }
            } catch (const std::exception& e) { std::printf("%-7s %s\n", chk.c_str(), e.what()); bad = true; }
        }
        if (bad) { failed = true; continue; }
        ++compared;
        if (all.differ == 0 && all.ghosts_differ == 0)
            std::printf("%-7s IDENTICAL, all %ld values%s\n", chk.c_str(), all.values + all.ghosts, all.ghosts ? ", ghost cells included" : "");
        else if (all.differ == 0)
            std::printf("%-7s IDENTICAL in all %ld valid values; %ld of %ld ghost values differ\n", chk.c_str(), all.values, all.ghosts_differ, all.ghosts);
        else
            std::printf("%-7s DIFFERENT, relative to the field's largest value at most %.1e (%s)\n", chk.c_str(), worst, where.c_str());
        std::fputs(table.c_str(), stdout);
        valid_differ |= all.differ > 0; other_differ |= all.ghosts_differ > 0;
    }
    std::vector<std::string> text{"/Data.dat"};
    for (const std::string& f : files(A + "/Output/modes/*.dat")) text.push_back(f.substr(A.size()));
    for (const std::string& t : text) {
        std::string x, y;
        if (!read_all(A + t, x) || !read_all(B + t, y) || x.empty() || y.empty()) { std::printf("%s is missing\n", t.c_str() + 1); failed = true; continue; }
        std::printf("%s %s\n", t.c_str() + 1, x == y ? "IDENTICAL" : "DIFFERENT");
        other_differ |= x != y;
    }
    if (compared == 0) { std::printf("no checkpoint could be compared\n"); failed = true; }
    return failed ? 2 : valid_differ ? 1 : other_differ ? 3 : 0;
}
