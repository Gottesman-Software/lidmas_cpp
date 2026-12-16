// lidmas_gkp: surface-GKP threshold engine with exact sparse-blossom MWPM.
//
// Noise models: code capacity (this file), phenomenological (gkp_phenom.cpp),
// circuit level (gkp_circuit.cpp), selected with --noise.
//
// Code-capacity model: i.i.d. Gaussian shifts N(0, sigma^2) on each data mode
// of a planar surface code [[d^2+(d-1)^2, 1, d]], ideal GKP syndrome, decoded
// in both X and Z sectors with PyMatching's sparse blossom (exact MWPM).
// Decoders: "hard" (uniform weights) or "analog" (per-mode log-likelihood
// weights from the GKP residual).
//
// Determinism: shots are processed in fixed-size blocks, each with its own
// RNG seeded from (seed, d, point, block). Results are therefore identical for
// any number of OpenMP threads and MPI ranks (gkp_mpi.h).
//
// Mirrors python/lidmas/gkp_reference.py, which serves as the reference path
// for agreement tests.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LIDMAS_OPENMP_ENABLED
#include <omp.h>
#endif

#include "gkp_common.h"
#include "gkp_decoders.h"
#include "gkp_mpi.h"
#include "gkp_planar.h"

namespace {

using namespace lidmas_gkp;

constexpr int kBlock = 1024;


// ---------------------------------------------------------------------------
// GKP layer
// ---------------------------------------------------------------------------
double flipProbability(double r, double sigma) {
    // P(odd lattice shift | residual r), truncated at |m| <= 6.
    double num = 0.0, den = 0.0;
    const double inv = 1.0 / (2.0 * sigma * sigma);
    const double ref = r * r * inv;
    for (int m = -6; m <= 6; ++m) {
        const double x = r + m * kSqrtPi;
        const double w = std::exp(ref - x * x * inv);
        den += w;
        if (m & 1) num += w;
    }
    return num / den;
}


struct Counts {
    long long shots = 0;
    long long fail = 0;
};

// Decode `shots` shots of one sector; returns failure count.
struct SectorCounts {
    long long fail = 0, nonconv = 0;
};

SectorCounts runSector(const SectorGraph& g, int n, double sigma, bool analog, Algo algo, int bp_iters,
                       uint64_t seed, int d, int point, int sector, long long shots, int threads) {
    const long long nblocks = (shots + kBlock - 1) / kBlock;
    const long long nmine = ownedBlocks(nblocks);
    long long fail = 0, nonconv = 0;
    const EdgeList el = phenomGraph(g, 0);
    // Hard decoding: uniform weights. BP needs log-likelihood ratios, so its
    // uniform prior is the single-mode flip probability at this sigma.
    const double p0 = std::clamp(singleModeLogicalError(sigma), 1e-15, 0.5);
    const bool llr_prior = algo == Algo::BP || algo == Algo::BPM;
    const std::vector<double> uniform(n, llr_prior ? std::log((1 - p0) / p0) : 1.0);

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp parallel num_threads(threads) reduction(+ : fail, nonconv)
#endif
    {
        // One decoder per thread. For analog decoding its weights are
        // overwritten per shot (in place for matching); for hard decoding they stay uniform.
        GraphDecoder dec(el, algo, uniform, analog, bp_iters);
        std::vector<uint8_t> flip(n);
        std::vector<double> w(n);
        std::vector<uint8_t> syn(g.num_checks);
        std::vector<uint64_t> events;
        events.reserve(g.num_checks);

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long k = 0; k < nmine; ++k) {
            const long long b = ownedBlock(k);
            std::mt19937_64 rng(blockSeed(seed, d, point, b, sector));
            std::normal_distribution<double> gauss(0.0, sigma);
            const long long s_end = std::min<long long>(kBlock, shots - b * kBlock);
            for (long long s = 0; s < s_end; ++s) {
                std::fill(syn.begin(), syn.end(), 0);
                int actual = 0;
                for (int q = 0; q < n; ++q) {
                    const double xi = gauss(rng);
                    const double k = std::nearbyint(xi / kSqrtPi);
                    const uint8_t f = static_cast<uint8_t>(std::llabs(static_cast<long long>(k)) & 1LL);
                    flip[q] = f;
                    if (analog) {
                        const double p = std::clamp(flipProbability(xi - k * kSqrtPi, sigma), 1e-12, 0.5);
                        w[q] = std::log((1.0 - p) / p);
                    }
                    if (f) {
                        syn[g.u[q]] ^= 1;
                        if (g.v[q] >= 0) syn[g.v[q]] ^= 1;
                        actual ^= g.logical[q];
                    }
                }
                events.clear();
                for (int c = 0; c < g.num_checks; ++c)
                    if (syn[c]) events.push_back(static_cast<uint64_t>(c));
                int predicted = 0;
                if (!events.empty()) {
                    if (analog) dec.setWeights(w);
                    predicted = dec.decode(events);
                }
                if (predicted != actual) ++fail;
            }
        }
        nonconv += dec.nonConverged();
    }
    long long tot[2] = {fail, nonconv};
    sumAcrossRanks(tot, 2);
    return {tot[0], tot[1]};
}


// --self-test: every decoder must correct every error of weight <= (d-1)/2 on
// the code-capacity sector graphs (exhaustive, d = 3, 5, 7, uniform weights),
// and union-find must return a valid correction on random dense syndromes of
// the phenomenological space-time graphs.
int selfTest() {
    int bad = 0;
    for (int d : {3, 5, 7}) {
        const PlanarCode code = buildPlanarCode(d);
        const int t = (d - 1) / 2;
        for (const SectorGraph* g : {&code.x_errors, &code.z_errors}) {
            const EdgeList el = phenomGraph(*g, 0);
            const std::vector<double> w(el.size(), std::log(0.9 / 0.1));
            for (Algo a : {Algo::MWPM, Algo::UF, Algo::BP, Algo::BPM}) {
                GraphDecoder dec(el, a, w, false);
                long long tested = 0, fails = 0;
                std::vector<int> idx;
                std::vector<uint8_t> syn(g->num_checks);
                std::vector<uint64_t> events;
                // all subsets of size 1..t, recursively
                std::function<void(int)> rec = [&](int start) {
                    if (!idx.empty()) {
                        std::fill(syn.begin(), syn.end(), 0);
                        int actual = 0;
                        for (int q : idx) {
                            syn[g->u[q]] ^= 1;
                            if (g->v[q] >= 0) syn[g->v[q]] ^= 1;
                            actual ^= g->logical[q];
                        }
                        events.clear();
                        for (int c = 0; c < g->num_checks; ++c)
                            if (syn[c]) events.push_back(c);
                        ++tested;
                        if (dec.decode(events) != actual) ++fails;
                    }
                    if (static_cast<int>(idx.size()) == t) return;
                    for (int q = start; q < code.n; ++q) {
                        idx.push_back(q);
                        rec(q + 1);
                        idx.pop_back();
                    }
                };
                rec(0);
                const bool required = a != Algo::BP;  // plain BP is not guaranteed to correct them
                std::cout << "d=" << d << " sector=" << (g == &code.x_errors ? "x" : "z") << " algo="
                          << algoName(a) << " errors<=" << t << ": " << tested << " tested, " << fails
                          << " uncorrected" << (required ? "" : " (not required)") << "\n";
                if (required && fails) ++bad;
            }
        }
    }
    // union-find validity on dense random syndromes (throws on an invalid correction)
    std::mt19937_64 rng(7);
    for (int d : {5, 9}) {
        const PlanarCode code = buildPlanarCode(d);
        const EdgeList el = phenomGraph(code.x_errors, d);
        std::uniform_real_distribution<double> U(0.05, 5.0);
        std::vector<double> w(el.size());
        UnionFindDecoder uf(el);
        for (int s = 0; s < 2000; ++s) {
            for (double& x : w) x = (s % 2) ? U(rng) : 1.0;
            uf.setWeights(w);
            std::vector<uint64_t> ev;
            for (int v = 0; v < el.num_nodes; ++v)
                if (rng() % 3 == 0) ev.push_back(v);
            uf.decode(ev);
        }
        std::cout << "d=" << d << " union-find on 2000 dense random space-time syndromes: valid\n";
    }
    std::cout << (bad ? "SELF-TEST FAILED\n" : "self-test passed\n");
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    MpiSession mpi(&argc, &argv);
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help") {
            if (!isRoot()) return 0;
            std::cout
                << "lidmas_gkp [--noise=code_capacity] --d=5,7,9 (--sigma=a:b:step | --db=a:b:step) --shots=N\n"
                   "           [--decoder=hard|analog] [--algo=mwpm|uf|bp|bpm] [--bp-iters=N] [--seed=S]\n"
                   "           [--threads=T] --out=file.csv\n"
                   "lidmas_gkp --inner=d4|hex|tess --d=... --sigma=... --shots=N [--decoder=hard|analog|correlated]\n"
                   "           [--corr-passes=2..8] [--corr-first=x|z|both]   (correlated decoder)\n"
                   "lidmas_gkp --noise=phenomenological --inner=d4|hex|tess|sq2d ... [--rounds=R] [--sigma-meas=...]\n"
                   "           [--anc-ratio=L]   (noisy inner correction, ancilla shift L*sigma per quadrature)\n"
                   "           [--seed=S] [--threads=T] --out=file.csv     (two-mode D4 GKP data qubits)\n"
                   "lidmas_gkp --self-test-d4\n"
                   "lidmas_gkp --noise=phenomenological --d=... --sigma=... [--sigma-meas=...] [--rounds=R]\n"
                   "           --shots=N [--seed=S] [--threads=T] --out=file.csv\n"
                   "lidmas_gkp --noise=circuit_level --d=... --sigma-gkp=... [--sigma=c|same|list] --shots=N\n"
                   "           [--decoder=analog|hard] [--weights=llr|neglog] [--seed=S] [--threads=T]\n"
                   "           [--block=B] [--widths-out=file.csv] --out=file.csv\n"
                   "lidmas_gkp --noise=circuit_level --check-decode=in.txt --out=pred.txt\n"
                   "lidmas_gkp --self-test\n"
                   "Noisy-round models accept --algo=mwpm|uf|bp|bpm and --bp-iters=N as well.\n"
                   "Built with MPI: run under mpirun; blocks are split over ranks, rank 0 writes the output.\n";
            return 0;
        }
    }
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--self-test") {
            if (!isRoot()) return 0;
            try {
                return selfTest();
            } catch (const std::exception& e) {
                std::cerr << "lidmas_gkp: self-test: " << e.what() << "\n";
                return 1;
            }
        }
    const std::string noise = argValue(argc, argv, "noise", "code_capacity");
    try {
        {
            const std::string in = argValue(argc, argv, "inner", "square");
            if (noise == "phenomenological" && (in == "d4" || in == "hex" || in == "tess" || in == "sq2d"))
                return runD4(argc, argv);
        }
        if (noise == "phenomenological") return runPhenomenological(argc, argv);
        if (noise == "circuit_level") return runCircuitLevel(argc, argv);
        if (noise != "code_capacity") throw std::invalid_argument("unknown --noise=" + noise);
        const std::string inner = argValue(argc, argv, "inner", "square");
        bool d4_test = false;
        for (int i = 1; i < argc; ++i) d4_test = d4_test || std::string(argv[i]) == "--self-test-d4";
        if (inner == "d4" || inner == "hex" || inner == "tess" || inner == "sq2d" || d4_test) return runD4(argc, argv);
        if (inner != "square") throw std::invalid_argument("--inner must be square|d4|hex|tess|sq2d");
        std::vector<int> ds;
        for (double x : parseRange(argValue(argc, argv, "d", "5,7,9"))) ds.push_back(static_cast<int>(x));
        std::vector<double> sigmas;
        const std::string db = argValue(argc, argv, "db", "");
        if (!db.empty()) {
            for (double s : parseRange(db)) sigmas.push_back(std::sqrt(std::pow(10.0, -s / 10.0) / 2.0));
        } else {
            sigmas = parseRange(argValue(argc, argv, "sigma", "0.50:0.58:0.02"));
        }
        const long long shots = std::stoll(argValue(argc, argv, "shots", "10000"));
        const std::string decoder = argValue(argc, argv, "decoder", "hard");
        if (decoder != "hard" && decoder != "analog") throw std::invalid_argument("decoder must be hard|analog");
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
        csv << "d,sigma,db,decoder,shots,seed,fail_x,fail_z,ler_x,ler_x_lo,ler_x_hi,ler_z,ler_mean,seconds,algo,nonconv\n";
        csv << std::setprecision(10);
        const auto t_all = std::chrono::steady_clock::now();
        for (int d : ds) {
            const PlanarCode code = buildPlanarCode(d);
            for (size_t si = 0; si < sigmas.size(); ++si) {
                const double sigma = sigmas[si];
                const auto t0 = std::chrono::steady_clock::now();
                const SectorCounts cx = runSector(code.x_errors, code.n, sigma, decoder == "analog", algo, bp_iters,
                                                  seed, d, static_cast<int>(si), 0, shots, threads);
                const SectorCounts cz = runSector(code.z_errors, code.n, sigma, decoder == "analog", algo, bp_iters,
                                                  seed, d, static_cast<int>(si), 1, shots, threads);
                const long long fx = cx.fail, fz = cz.fail;
                const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double lo, hi;
                wilson(fx, shots, lo, hi);
                const double dbv = -10.0 * std::log10(2.0 * sigma * sigma);
                csv << d << ',' << sigma << ',' << dbv << ',' << decoder << ',' << shots << ',' << seed << ','
                    << fx << ',' << fz << ',' << double(fx) / shots << ',' << lo << ',' << hi << ','
                    << double(fz) / shots << ',' << double(fx + fz) / (2.0 * shots) << ',' << secs << ',' << algoName(algo)
                    << ',' << cx.nonconv + cz.nonconv << '\n';
                if (isRoot()) std::cerr << "d=" << d << " sigma=" << sigma << " LER_X=" << double(fx) / shots
                          << " LER_Z=" << double(fz) / shots << " (" << secs << " s)\n";
            }
        }
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        std::string manifest = out.substr(0, out.find_last_of('.')) + ".json";
        std::ofstream js(rootPath(manifest));
        js << "{\n  \"tool\": \"lidmas_gkp\",\n  \"decoder\": \"" << decoder << "\",\n  \"algo\": \""
           << algoName(algo) << "\",\n  \"bp_iters\": " << bp_iters << ",\n  \"shots\": " << shots
           << ",\n  \"seed\": " << seed << ",\n  \"threads\": " << threads << ",\n  \"mpi_ranks\": " << mpiSize()
           << ",\n  \"block_size\": " << kBlock
           << ",\n  \"matching\": \"PyMatching sparse blossom (C++)\",\n  \"wall_seconds\": " << total
           << ",\n  \"model\": \"code-capacity surface-GKP, iid Gaussian shifts, ideal GKP syndrome\","
           << "\n  \"conventions\": \"vacuum variance 1/2; s_dB=-10log10(Delta^2); sigma^2=Delta^2/2\"\n}\n";
    } catch (const std::exception& e) {
        std::cerr << "lidmas_gkp: " << e.what() << "\n";
        abortAll(1);
        return 1;
    }
    return 0;
}
