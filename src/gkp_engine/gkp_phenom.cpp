// Phenomenological surface-GKP model (mirrors gkp_reference.run_point_phenomenological).
//
// Planar surface code; `rounds` noisy syndrome measurements (default d) followed
// by one perfect round. Before each of the rounds + 1 measurements every data
// qubit flips with probability p_data = p(sigma); each noisy outcome flips with
// probability p_meas = p(sigma_meas), p being the exact single-mode GKP error
// probability. Detection events (differences of consecutive outcomes) are
// decoded on the (rounds + 1)-layer space-time graph by exact MWPM with
// weights log((1-p)/p). Failure: the residual error anticommutes with the
// sector's test logical.
//
// Determinism: blocks of shots with RNGs seeded from (seed, d, point, block,
// sector); results do not depend on the number of threads.

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

#ifdef LIDMAS_OPENMP_ENABLED
#include <omp.h>
#endif

#include "gkp_common.h"
#include "gkp_decoders.h"
#include "gkp_mpi.h"
#include "gkp_planar.h"

namespace lidmas_gkp {
namespace {

constexpr int kPhenomBlock = 4096;

// Bernoulli(p) threshold on a 64-bit uniform integer.
uint64_t threshold(double p) {
    if (p <= 0.0) return 0;
    if (p >= 1.0) return std::numeric_limits<uint64_t>::max();
    return static_cast<uint64_t>(std::ldexp(p, 64));
}

struct PhenomCounts {
    long long fail = 0, nonconv = 0;
};

PhenomCounts runPhenomSector(const SectorGraph& g, int rounds, double p_data, double p_meas, Algo algo,
                             int bp_iters, uint64_t seed, int d, int point, int sector, long long shots,
                             int threads) {
    const int n = static_cast<int>(g.u.size());
    const int m = g.num_checks;
    const int layers = rounds + 1;
    const EdgeList el = phenomGraph(g, rounds);
    const double pd = std::clamp(p_data, 1e-15, 0.5), pm_ = std::clamp(p_meas, 1e-15, 0.5);
    std::vector<double> w(el.size());
    for (size_t e = 0; e < el.size(); ++e)
        w[e] = (e < static_cast<size_t>(layers) * n) ? std::log((1 - pd) / pd) : std::log((1 - pm_) / pm_);
    const uint64_t td = threshold(p_data), tm = threshold(p_meas);
    const long long nblocks = (shots + kPhenomBlock - 1) / kPhenomBlock;
    const long long nmine = ownedBlocks(nblocks);
    long long fail = 0, nonconv = 0;
#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp parallel num_threads(threads) reduction(+ : fail, nonconv)
#endif
    {
        GraphDecoder dec(el, algo, w, false, bp_iters);
        std::vector<uint8_t> det(static_cast<size_t>(layers) * m);
        std::vector<uint64_t> events;
#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long k = 0; k < nmine; ++k) {
            const long long b = ownedBlock(k);
            std::mt19937_64 rng(blockSeed(seed, d, point, b, sector));
            const long long s_end = std::min<long long>(kPhenomBlock, shots - b * kPhenomBlock);
            for (long long s = 0; s < s_end; ++s) {
                std::fill(det.begin(), det.end(), 0);
                int actual = 0;
                for (int l = 0; l < layers; ++l) {
                    uint8_t* row = det.data() + static_cast<size_t>(l) * m;
                    for (int q = 0; q < n; ++q) {
                        if (rng() < td) {
                            row[g.u[q]] ^= 1;
                            if (g.v[q] >= 0) row[g.v[q]] ^= 1;
                            actual ^= g.logical[q];
                        }
                    }
                }
                for (int l = 0; l < rounds; ++l) {
                    uint8_t* row = det.data() + static_cast<size_t>(l) * m;
                    for (int c = 0; c < m; ++c) {
                        if (rng() < tm) {
                            row[c] ^= 1;
                            row[m + c] ^= 1;
                        }
                    }
                }
                events.clear();
                for (size_t i = 0; i < det.size(); ++i)
                    if (det[i]) events.push_back(i);
                const int predicted = dec.decode(events);
                if (predicted != actual) ++fail;
            }
        }
        nonconv += dec.nonConverged();
    }
    long long tot[2] = {fail, nonconv};
    sumAcrossRanks(tot, 2);
    return {tot[0], tot[1]};
}

}  // namespace

int runPhenomenological(int argc, char** argv) {
    std::vector<int> ds;
    for (double x : parseRange(argValue(argc, argv, "d", "5,7,9"))) ds.push_back(static_cast<int>(x));
    std::vector<double> sigmas;
    const std::string db = argValue(argc, argv, "db", "");
    if (!db.empty()) {
        for (double s : parseRange(db)) sigmas.push_back(std::sqrt(std::pow(10.0, -s / 10.0) / 2.0));
    } else {
        sigmas = parseRange(argValue(argc, argv, "sigma", "0.38:0.44:0.02"));
    }
    std::vector<double> sm = sigmas;
    const std::string sm_arg = argValue(argc, argv, "sigma-meas", "");
    if (!sm_arg.empty()) sm = parseRange(sm_arg);
    if (sm.size() != sigmas.size()) throw std::invalid_argument("--sigma-meas must pair with --sigma");
    const std::string rounds_arg = argValue(argc, argv, "rounds", "");
    const long long shots = std::stoll(argValue(argc, argv, "shots", "10000"));
    if (argValue(argc, argv, "decoder", "hard") != "hard")
        throw std::invalid_argument("phenomenological noise supports --decoder=hard only");
    const Algo algo = parseAlgo(argValue(argc, argv, "algo", "mwpm"));
    const int bp_iters = std::stoi(argValue(argc, argv, "bp-iters", "30"));
    const uint64_t seed = std::stoull(argValue(argc, argv, "seed", "20261206"));
    int threads = std::stoi(argValue(argc, argv, "threads", "1"));
#ifndef LIDMAS_OPENMP_ENABLED
    threads = 1;
#endif
    const std::string out = argValue(argc, argv, "out", "");
    if (out.empty()) throw std::invalid_argument("--out is required");

    std::ofstream csv(rootPath(out));
    csv << "d,sigma,db,decoder,shots,seed,fail_x,fail_z,ler_x,ler_x_lo,ler_x_hi,ler_z,ler_mean,p_mode,"
           "noise,sigma_meas,p_meas,rounds,seconds,algo,nonconv\n";
    csv << std::setprecision(10);
    const auto t_all = std::chrono::steady_clock::now();
    for (int d : ds) {
        const PlanarCode code = buildPlanarCode(d);
        const int rounds = rounds_arg.empty() ? d : std::stoi(rounds_arg);
        for (size_t si = 0; si < sigmas.size(); ++si) {
            const double pd = singleModeLogicalError(sigmas[si]);
            const double pmv = singleModeLogicalError(sm[si]);
            const auto t0 = std::chrono::steady_clock::now();
            const int pt = static_cast<int>(si);
            const PhenomCounts cx =
                runPhenomSector(code.x_errors, rounds, pd, pmv, algo, bp_iters, seed, d, pt, 0, shots, threads);
            const PhenomCounts cz =
                runPhenomSector(code.z_errors, rounds, pd, pmv, algo, bp_iters, seed, d, pt, 1, shots, threads);
            const long long fx = cx.fail, fz = cz.fail;
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double lo, hi;
            wilson(fx, shots, lo, hi);
            const double dbv = -10.0 * std::log10(2.0 * sigmas[si] * sigmas[si]);
            csv << d << ',' << sigmas[si] << ',' << dbv << ",hard," << shots << ',' << seed << ',' << fx << ','
                << fz << ',' << double(fx) / shots << ',' << lo << ',' << hi << ',' << double(fz) / shots << ','
                << double(fx + fz) / (2.0 * shots) << ',' << pd << ",phenomenological," << sm[si] << ','
                << pmv << ',' << rounds << ',' << secs << ',' << algoName(algo) << ',' << cx.nonconv + cz.nonconv
                << '\n';
            if (isRoot()) std::cerr << "d=" << d << " sigma=" << sigmas[si] << " sigma_meas=" << sm[si]
                      << " LER_X=" << double(fx) / shots << " LER_Z=" << double(fz) / shots << " (" << secs
                      << " s)\n";
        }
    }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::ofstream js(rootPath(out.substr(0, out.find_last_of('.')) + ".json"));
    js << "{\n  \"tool\": \"lidmas_gkp\",\n  \"noise\": \"phenomenological\",\n  \"decoder\": \"hard\",\n  \"algo\": \"" << algoName(algo)
       << "\",\n  \"bp_iters\": " << bp_iters << ",\n"
       << "  \"shots\": " << shots << ",\n  \"seed\": " << seed << ",\n  \"threads\": " << threads
       << ",\n  \"mpi_ranks\": " << mpiSize() << ",\n  \"block_size\": " << kPhenomBlock
       << ",\n  \"matching\": \"PyMatching sparse blossom (C++)\",\n  \"wall_seconds\": " << total
       << ",\n  \"model\": \"phenomenological surface-GKP: rounds noisy syndrome rounds + 1 perfect round, "
          "per-round data/measurement flips from single-mode GKP rates\","
       << "\n  \"conventions\": \"vacuum variance 1/2; s_dB=-10log10(Delta^2); sigma^2=Delta^2/2\"\n}\n";
    return 0;
}

}  // namespace lidmas_gkp
