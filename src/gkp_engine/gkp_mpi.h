#pragma once
// Optional MPI layer for lidmas_gkp (build with -DLIDMAS_WITH_MPI=ON).
//
// Every campaign point is split into blocks of shots whose RNG is seeded by the
// block's identity (gkp_common.h: blockSeed). Rank r of P processes the blocks
// b = r, r + P, r + 2P, ...; inside a rank, OpenMP threads share those blocks as
// before. Failure counts are integers combined with MPI_Allreduce (sum), so the
// totals are identical for every number of ranks and threads.
//
// Without MPI the functions below reduce to a single rank and cost nothing.

#include <string>

#ifdef LIDMAS_MPI_ENABLED
#include <mpi.h>
#endif

namespace lidmas_gkp {

namespace detail {
inline int& mpiRankRef() {
    static int r = 0;
    return r;
}
inline int& mpiSizeRef() {
    static int s = 1;
    return s;
}
}  // namespace detail

inline int mpiRank() { return detail::mpiRankRef(); }
inline int mpiSize() { return detail::mpiSizeRef(); }
inline bool isRoot() { return mpiRank() == 0; }

// Number of blocks of 0..nblocks-1 owned by this rank (cyclic distribution).
inline long long ownedBlocks(long long nblocks) {
    const long long r = mpiRank(), p = mpiSize();
    return r < nblocks ? (nblocks - 1 - r) / p + 1 : 0;
}
// Global index of this rank's k-th block.
inline long long ownedBlock(long long k) { return mpiRank() + k * static_cast<long long>(mpiSize()); }

// In-place integer sum over all ranks.
inline void sumAcrossRanks(long long* v, int n) {
#ifdef LIDMAS_MPI_ENABLED
    if (mpiSize() > 1) MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#else
    (void)v;
    (void)n;
#endif
}

// Only rank 0 writes result files; the other ranks write to the null device.
inline std::string rootPath(const std::string& path) { return isRoot() ? path : std::string("/dev/null"); }

// Abort all ranks after an error on one of them (a plain return would leave
// the others waiting in a collective).
inline void abortAll(int code) {
#ifdef LIDMAS_MPI_ENABLED
    if (mpiSize() > 1) MPI_Abort(MPI_COMM_WORLD, code);
#else
    (void)code;
#endif
}

// RAII: MPI_Init_thread / MPI_Finalize. Only the main thread calls MPI.
class MpiSession {
public:
    MpiSession(int* argc, char*** argv) {
#ifdef LIDMAS_MPI_ENABLED
        int provided = 0;
        MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided);
        MPI_Comm_rank(MPI_COMM_WORLD, &detail::mpiRankRef());
        MPI_Comm_size(MPI_COMM_WORLD, &detail::mpiSizeRef());
#else
        (void)argc;
        (void)argv;
#endif
    }
    ~MpiSession() {
#ifdef LIDMAS_MPI_ENABLED
        MPI_Finalize();
#endif
    }
    MpiSession(const MpiSession&) = delete;
    MpiSession& operator=(const MpiSession&) = delete;
};

}  // namespace lidmas_gkp
