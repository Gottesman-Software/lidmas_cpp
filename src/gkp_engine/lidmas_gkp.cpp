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
// any number of OpenMP threads.
//
// Mirrors python/lidmas/gkp_reference.py, which serves as the reference path
// for agreement tests.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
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
#include "gkp_planar.h"

namespace {

using namespace lidmas_gkp;

constexpr int kBlock = 1024;
constexpr pm::weight_int kDistinctWeights = 1 << 14;


pm::UserGraph makeGraph(const SectorGraph& g, const std::vector<double>& w) {
    pm::UserGraph ug(static_cast<size_t>(g.num_checks), 1);
    const size_t n = g.u.size();
    for (size_t q = 0; q < n; ++q) {
        std::vector<size_t> obs;
        if (g.logical[q]) obs.push_back(0);
        if (g.v[q] < 0)
            ug.add_or_merge_boundary_edge(g.u[q], obs, w[q], -1.0, pm::INDEPENDENT);
        else
            ug.add_or_merge_edge(g.u[q], g.v[q], obs, w[q], -1.0, pm::INDEPENDENT);
    }
    return ug;
}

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

// Analog decoding reuses one matching graph per thread and rewrites its edge
// weights in place for every shot, instead of building a new graph per shot.
// The integer weights are computed exactly as pm::UserGraph does when it
// builds a graph (scale by (NUM_DISTINCT_WEIGHTS - 1) / max weight unless all
// weights are integral, round, double), so decoding results are identical to
// rebuilding the graph. Each qubit is one edge (the planar code has no
// parallel edges); its two half-edge weight slots are located once.
class InPlaceWeights {
   public:
    InPlaceWeights(const SectorGraph& g, pm::Mwpm& mwpm) {
        auto& nodes = mwpm.flooder.graph.nodes;
        const size_t n = g.u.size();
        slot_u_.resize(n);
        slot_v_.assign(n, nullptr);
        auto find = [&](size_t node, const pm::DetectorNode* target) -> pm::weight_int* {
            auto& dn = nodes[node];
            pm::weight_int* found = nullptr;
            for (size_t i = 0; i < dn.neighbors.size(); ++i) {
                if (dn.neighbors[i] == target) {
                    if (found) throw std::logic_error("parallel edges are not supported");
                    found = &dn.neighbor_weights[i];
                }
            }
            if (!found) throw std::logic_error("edge not found in matching graph");
            return found;
        };
        for (size_t q = 0; q < n; ++q) {
            if (g.v[q] < 0) {
                slot_u_[q] = find(g.u[q], nullptr);
            } else {
                slot_u_[q] = find(g.u[q], &nodes[g.v[q]]);
                slot_v_[q] = find(g.v[q], &nodes[g.u[q]]);
            }
        }
    }

    void set(const std::vector<double>& w) {
        double max_abs = 0.0;
        bool integral = true;
        for (double x : w) {
            max_abs = std::max(max_abs, std::abs(x));
            if (std::round(x) != x) integral = false;
        }
        const double c = integral ? 1.0 : static_cast<double>(pm::NUM_DISTINCT_WEIGHTS - 1) / max_abs;
        for (size_t q = 0; q < w.size(); ++q) {
            const auto wi = static_cast<pm::signed_weight_int>(std::round(w[q] * c)) * 2;
            const auto wa = static_cast<pm::weight_int>(std::abs(wi));
            *slot_u_[q] = wa;
            if (slot_v_[q]) *slot_v_[q] = wa;
        }
    }

   private:
    std::vector<pm::weight_int*> slot_u_, slot_v_;
};

// Decode `shots` shots of one sector; returns failure count.
long long runSector(const SectorGraph& g, int n, double sigma, bool analog, uint64_t seed,
                    int d, int point, int sector, long long shots, int threads) {
    const long long nblocks = (shots + kBlock - 1) / kBlock;
    long long fail = 0;
    const std::vector<double> uniform(n, 1.0);

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp parallel num_threads(threads) reduction(+ : fail)
#endif
    {
        // One matching graph per thread. For analog decoding its weights are
        // overwritten per shot (InPlaceWeights); for hard decoding they stay uniform.
        pm::UserGraph graph = makeGraph(g, uniform);
        pm::Mwpm& mwpm = graph.get_mwpm();
        std::unique_ptr<InPlaceWeights> inplace;
        if (analog) inplace = std::make_unique<InPlaceWeights>(g, mwpm);
        std::vector<uint8_t> flip(n);
        std::vector<double> w(n);
        std::vector<uint8_t> syn(g.num_checks);
        std::vector<uint64_t> events;
        events.reserve(g.num_checks);

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long b = 0; b < nblocks; ++b) {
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
                    if (analog) inplace->set(w);
                    auto res = pm::decode_detection_events_for_up_to_64_observables(mwpm, events);
                    predicted = static_cast<int>(res.obs_mask & 1ULL);
                }
                if (predicted != actual) ++fail;
            }
        }
    }
    return fail;
}


}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help") {
            std::cout
                << "lidmas_gkp [--noise=code_capacity] --d=5,7,9 (--sigma=a:b:step | --db=a:b:step) --shots=N\n"
                   "           [--decoder=hard|analog] [--seed=S] [--threads=T] --out=file.csv\n"
                   "lidmas_gkp --noise=phenomenological --d=... --sigma=... [--sigma-meas=...] [--rounds=R]\n"
                   "           --shots=N [--seed=S] [--threads=T] --out=file.csv\n"
                   "lidmas_gkp --noise=circuit_level --d=... --sigma-gkp=... [--sigma=c|same|list] --shots=N\n"
                   "           [--decoder=analog|hard] [--weights=llr|neglog] [--seed=S] [--threads=T]\n"
                   "           [--block=B] [--widths-out=file.csv] --out=file.csv\n"
                   "lidmas_gkp --noise=circuit_level --check-decode=in.txt --out=pred.txt\n";
            return 0;
        }
    }
    const std::string noise = argValue(argc, argv, "noise", "code_capacity");
    try {
        if (noise == "phenomenological") return runPhenomenological(argc, argv);
        if (noise == "circuit_level") return runCircuitLevel(argc, argv);
        if (noise != "code_capacity") throw std::invalid_argument("unknown --noise=" + noise);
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
        const uint64_t seed = std::stoull(argValue(argc, argv, "seed", "20261206"));
        int threads = std::stoi(argValue(argc, argv, "threads", "1"));
#ifndef LIDMAS_OPENMP_ENABLED
        threads = 1;
#endif
        const std::string out = argValue(argc, argv, "out", "");
        if (out.empty()) throw std::invalid_argument("--out is required");

        std::ofstream csv(out);
        csv << "d,sigma,db,decoder,shots,seed,fail_x,fail_z,ler_x,ler_x_lo,ler_x_hi,ler_z,ler_mean,seconds\n";
        csv << std::setprecision(10);
        const auto t_all = std::chrono::steady_clock::now();
        for (int d : ds) {
            const PlanarCode code = buildPlanarCode(d);
            for (size_t si = 0; si < sigmas.size(); ++si) {
                const double sigma = sigmas[si];
                const auto t0 = std::chrono::steady_clock::now();
                const long long fx = runSector(code.x_errors, code.n, sigma, decoder == "analog", seed, d,
                                               static_cast<int>(si), 0, shots, threads);
                const long long fz = runSector(code.z_errors, code.n, sigma, decoder == "analog", seed, d,
                                               static_cast<int>(si), 1, shots, threads);
                const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double lo, hi;
                wilson(fx, shots, lo, hi);
                const double dbv = -10.0 * std::log10(2.0 * sigma * sigma);
                csv << d << ',' << sigma << ',' << dbv << ',' << decoder << ',' << shots << ',' << seed << ','
                    << fx << ',' << fz << ',' << double(fx) / shots << ',' << lo << ',' << hi << ','
                    << double(fz) / shots << ',' << double(fx + fz) / (2.0 * shots) << ',' << secs << '\n';
                std::cerr << "d=" << d << " sigma=" << sigma << " LER_X=" << double(fx) / shots
                          << " LER_Z=" << double(fz) / shots << " (" << secs << " s)\n";
            }
        }
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        std::string manifest = out.substr(0, out.find_last_of('.')) + ".json";
        std::ofstream js(manifest);
        js << "{\n  \"tool\": \"lidmas_gkp\",\n  \"decoder\": \"" << decoder << "\",\n  \"shots\": " << shots
           << ",\n  \"seed\": " << seed << ",\n  \"threads\": " << threads << ",\n  \"block_size\": " << kBlock
           << ",\n  \"matching\": \"PyMatching sparse blossom (C++)\",\n  \"wall_seconds\": " << total
           << ",\n  \"model\": \"code-capacity surface-GKP, iid Gaussian shifts, ideal GKP syndrome\","
           << "\n  \"conventions\": \"vacuum variance 1/2; s_dB=-10log10(Delta^2); sigma^2=Delta^2/2\"\n}\n";
    } catch (const std::exception& e) {
        std::cerr << "lidmas_gkp: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
