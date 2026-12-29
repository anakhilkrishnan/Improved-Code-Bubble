//! ghost.singular_check = 1: the list of the cut cells whose fit has a lower order than asked for
//! (docs/singular-fits.md, section 4). The choice of the fit is made in ghostValueComputation/fitLadder.H.

#include "incFSI.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace mycode
{

namespace
{
const char *const kDropFile = "recursive_order_drop.dat";

//! appends to the file, on the I/O rank; a run's first text is preceded by the explanation of the columns
void appendToDropFile(const std::string &text, int iter)
{
    static bool started = false;
    std::ofstream f(kDropFile, std::ios::app);
    if (!started)
    {
        started = true;
        f << "# ghost.singular_check = 1, run started at step " << iter << "\n"
             "# One line per cut cell and field (velocity, pressure) whose fit has a lower order than PORDER, each time the\n"
             "# cut cells are found anew: in every Runge-Kutta stage (two per step) and after a regrid. After them, a line\n"
             "# with the totals (starting with '# step'). ghost.singular_check_list = 0 writes these lines only.\n"
             "#   geometry     running number of the set of cut cells: tells the stages of a step apart\n"
             "#   asked, used  order of the fit: 4 cubic, 3 quadratic, 2 linear, 1 plain average\n"
             "#   why          few_cells: too few fluid cells in the stencil to start at the order asked for\n"
             "#                not_solvable: a fit was tried, and its cells do not determine it\n"
             "#   pivot        smallest relative pivot of the first fit tried: at or below 1e-8 it cannot be solved\n"
             "#                (0: fewer equations than unknowns, or an exact zero; -1: no fit was tried)\n"
             "# columns: step time geometry level interface field i j k x y z fluid_cells crossings asked used why pivot\n";
    }
    f << text;
}
} // namespace

void incFSI::reportOrderDrops(int lev, int which)
{
    if (!ghost_U.singularCheck()) return;
    const long epoch = (static_cast<int>(geom_epoch_.size()) > lev) ? geom_epoch_[lev] : 0;
    if (drop_epoch_[which] == epoch && drop_lev_[which] == lev) return;   //! a later pass: the same fits
    drop_epoch_[which] = epoch;
    drop_lev_[which] = lev;
    BL_PROFILE("incFSI::reportOrderDrops()");

    //! interface, k, j, i, fluid cells, crossings, order used, order tried first, pivot
    constexpr int NR = 9;
    using Rec = std::array<double, NR>;
    std::vector<Rec> mine;
    const int asked = ghost_U.porder();
    long ncut = 0;
    int nsolid = 0;
    for (auto &&solid : interfaces[lev])
    {
        for (amrex::MFIter mfi(PMask[lev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box &bx = mfi.validbox();
            for (const auto &idt : solid->getInterceptData()[mfi])
            {
                if (!bx.contains(idt.cellid_)) continue;   //! a neighbouring box's cell (the lists hold one more row)
                ncut++;
                const CutFitChoice &c = (which == 0) ? idt.vel_choice : idt.p_choice;
                if (c.order == 0 || c.order >= asked) continue;
                mine.push_back({static_cast<double>(nsolid), static_cast<double>(idt.cellid_[2]),
                                static_cast<double>(idt.cellid_[1]), static_cast<double>(idt.cellid_[0]),
                                static_cast<double>(c.nfluid), static_cast<double>(idt.n_intercepts),
                                static_cast<double>(c.order), static_cast<double>(c.first), c.pivot});
            }
        }
        nsolid++;
    }
    long sums[2] = {static_cast<long>(mine.size()), ncut};
    amrex::ParallelDescriptor::ReduceLongSum(sums, 2);
    const bool io = amrex::ParallelDescriptor::IOProcessor();
    if (sums[0] == 0)
    {
        //! an empty file (but for its first lines) says that the check is on and has found nothing
        static bool opened = false;
        if (!opened && io) appendToDropFile("", Iter);
        opened = true;
        return;
    }

    //! all ranks' cells to the I/O rank, sorted there: the file does not depend on the boxes or the number of ranks
    const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
    const int root = amrex::ParallelDescriptor::IOProcessorNumber();
    const int nprocs = amrex::ParallelDescriptor::NProcs();
    const int nsend = NR * static_cast<int>(mine.size());
    std::vector<int> cnt(nprocs, 0), dsp(nprocs, 0);
    MPI_Gather(&nsend, 1, MPI_INT, cnt.data(), 1, MPI_INT, root, comm);
    int tot = 0;
    for (int q = 0; q < nprocs; q++) { dsp[q] = tot; tot += cnt[q]; }
    std::vector<Rec> all(std::max(tot / NR, 1));
    MPI_Gatherv(mine.empty() ? nullptr : mine[0].data(), nsend, MPI_DOUBLE, all[0].data(), cnt.data(), dsp.data(), MPI_DOUBLE, root, comm);
    drop_total_[which] += sums[0];
    if (!io) return;

    all.resize(tot / NR);
    std::sort(all.begin(), all.end());
    const char *field = (which == 0) ? "velocity" : "pressure";
    const amrex::Real *prob_lo = geom[lev].ProbLo();
    const amrex::Real *dx = geom[lev].CellSize();
    static int list = -1;
    if (list < 0)
    {
        list = 1;
        amrex::ParmParse ppg("ghost");
        ppg.query("singular_check_list", list);
    }
    std::string text;
    char line[512];
    long to_order[5] = {};
    for (const Rec &r : all)
    {
        const int i = static_cast<int>(r[3]), j = static_cast<int>(r[2]), k = static_cast<int>(r[1]);
        const int used = static_cast<int>(r[6]), first = static_cast<int>(r[7]);
        to_order[std::min(used, 4)]++;
        if (list == 0) continue;
        std::snprintf(line, sizeof(line), "%d %.10e %ld %d %d %s %d %d %d %.8e %.8e %.8e %d %d %d %d %s %.3e\n", Iter,
                      static_cast<double>(Time), epoch, lev, static_cast<int>(r[0]), field, i, j, k,
                      prob_lo[0] + dx[0] * (i + 0.5), prob_lo[1] + dx[1] * (j + 0.5), prob_lo[2] + dx[2] * (k + 0.5),
                      static_cast<int>(r[4]), static_cast<int>(r[5]), asked, used,
                      first < asked ? "few_cells" : "not_solvable", r[8]);
        text += line;
    }
    std::snprintf(line, sizeof(line), "# step %d geometry %ld %s: %ld of %ld cut cells dropped (to cubic %ld, quadratic %ld, linear %ld, average %ld); %ld in this run so far\n",
                  Iter, epoch, field, sums[0], sums[1], to_order[4], to_order[3], to_order[2], to_order[1], drop_total_[which]);
    text += line;
    appendToDropFile(text, Iter);
}

void incFSI::reportOuterDeficient(int lev, long n)
{
    if (!ghost_U.singularCheck()) return;
    const long epoch = (static_cast<int>(geom_epoch_.size()) > lev) ? geom_epoch_[lev] : 0;
    if (drop_epoch_[2] == epoch && drop_lev_[2] == lev) return;
    drop_epoch_[2] = epoch;
    drop_lev_[2] = lev;
    amrex::ParallelDescriptor::ReduceLongSum(n);
    if (n == 0 || !amrex::ParallelDescriptor::IOProcessor()) return;
    char line[256];
    std::snprintf(line, sizeof(line), "# step %d geometry %ld outer layers: %ld cells whose stencil does not determine a quadratic (counted only, fitted as before)\n", Iter, epoch, n);
    appendToDropFile(line, Iter);
}

} // namespace mycode
