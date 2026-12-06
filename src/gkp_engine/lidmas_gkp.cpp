// lidmas_gkp: surface-GKP threshold engine with exact sparse-blossom MWPM.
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

#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/driver/user_graph.h"

namespace {

constexpr double kPi = 3.14159265358979323846;
const double kSqrtPi = std::sqrt(kPi);
constexpr int kBlock = 1024;
constexpr pm::weight_int kDistinctWeights = 1 << 14;

// ---------------------------------------------------------------------------
// Planar surface code: rough left/right, smooth top/bottom.
// Each data qubit is an edge between at most two checks of a given type;
// a qubit touching one check is a boundary edge of that sector's graph.
// ---------------------------------------------------------------------------
struct SectorGraph {
    int num_checks = 0;
    std::vector<int> u, v;          // checks touched by qubit q (v = -1: boundary)
    std::vector<uint8_t> logical;   // 1 if q is in the test logical's support
};

struct PlanarCode {
    int d = 0;
    int n = 0;
    SectorGraph x_errors;  // decoded with Z plaquettes; test vs logical Z (row)
    SectorGraph z_errors;  // decoded with X stars;      test vs logical X (column)
};

PlanarCode buildPlanarCode(int d) {
    if (d < 2) throw std::invalid_argument("d must be >= 2");
    PlanarCode c;
    c.d = d;
    c.n = d * d + (d - 1) * (d - 1);
    auto h = [d](int j, int y) { return y * d + j; };
    auto v = [d](int x, int y) { return d * d + y * (d - 1) + x; };

    auto fill = [&](SectorGraph& g, const std::vector<std::vector<int>>& checks) {
        g.num_checks = static_cast<int>(checks.size());
        g.u.assign(c.n, -1);
        g.v.assign(c.n, -1);
        for (int ci = 0; ci < g.num_checks; ++ci) {
            for (int q : checks[ci]) {
                if (g.u[q] < 0) g.u[q] = ci;
                else if (g.v[q] < 0) g.v[q] = ci;
                else throw std::logic_error("qubit in more than two checks");
            }
        }
        for (int q = 0; q < c.n; ++q)
            if (g.u[q] < 0) throw std::logic_error("qubit in no check");
    };

    std::vector<std::vector<int>> stars, plaqs;
    for (int y = 0; y < d; ++y)
        for (int x = 0; x < d - 1; ++x) {
            std::vector<int> s = {h(x, y), h(x + 1, y)};
            if (y >= 1) s.push_back(v(x, y - 1));
            if (y <= d - 2) s.push_back(v(x, y));
            stars.push_back(s);
        }
    for (int y = 0; y < d - 1; ++y)
        for (int j = 0; j < d; ++j) {
            std::vector<int> p = {h(j, y), h(j, y + 1)};
            if (j >= 1) p.push_back(v(j - 1, y));
            if (j <= d - 2) p.push_back(v(j, y));
            plaqs.push_back(p);
        }
    fill(c.x_errors, plaqs);
    fill(c.z_errors, stars);
    c.x_errors.logical.assign(c.n, 0);
    c.z_errors.logical.assign(c.n, 0);
    for (int j = 0; j < d; ++j) c.x_errors.logical[h(j, 0)] = 1;  // logical Z: row
    for (int y = 0; y < d; ++y) c.z_errors.logical[h(0, y)] = 1;  // logical X: column
    return c;
}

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

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t blockSeed(uint64_t seed, int d, int point, long long block, int sector) {
    uint64_t s = splitmix64(seed);
    s = splitmix64(s ^ static_cast<uint64_t>(d));
    s = splitmix64(s ^ static_cast<uint64_t>(point));
    s = splitmix64(s ^ static_cast<uint64_t>(block));
    return splitmix64(s ^ static_cast<uint64_t>(sector));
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

std::vector<double> parseRange(const std::string& t) {
    std::vector<double> out;
    if (t.find(':') != std::string::npos) {
        double a, b, s;
        char c1, c2;
        std::istringstream is(t);
        is >> a >> c1 >> b >> c2 >> s;
        const int k = static_cast<int>(std::llround((b - a) / s));
        for (int i = 0; i <= k; ++i) out.push_back(a + i * s);
    } else {
        std::istringstream is(t);
        std::string tok;
        while (std::getline(is, tok, ',')) out.push_back(std::stod(tok));
    }
    return out;
}

std::string argValue(int argc, char** argv, const std::string& key, const std::string& def) {
    const std::string pre = "--" + key + "=";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind(pre, 0) == 0) return a.substr(pre.size());
    }
    return def;
}

void wilson(long long k, long long n, double& lo, double& hi) {
    const double z = 1.959963984540054;
    const double p = static_cast<double>(k) / n;
    const double den = 1 + z * z / n;
    const double c = (p + z * z / (2.0 * n)) / den;
    const double hw = z * std::sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / den;
    lo = std::max(0.0, c - hw);
    hi = std::min(1.0, c + hw);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help") {
            std::cout << "lidmas_gkp --d=5,7,9 (--sigma=a:b:step | --db=a:b:step) --shots=N\n"
                         "           [--decoder=hard|analog] [--seed=S] [--threads=T] --out=file.csv\n";
            return 0;
        }
    }
    try {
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
