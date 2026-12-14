// Shared helpers of the lidmas_gkp engine (code-capacity, phenomenological,
// and circuit-level surface-GKP models).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/driver/user_graph.h"

namespace lidmas_gkp {

constexpr double kPi = 3.14159265358979323846;
const double kSqrtPi = std::sqrt(kPi);

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint64_t blockSeed(uint64_t seed, int d, int point, long long block, int sector) {
    uint64_t s = splitmix64(seed);
    s = splitmix64(s ^ static_cast<uint64_t>(d));
    s = splitmix64(s ^ static_cast<uint64_t>(point));
    s = splitmix64(s ^ static_cast<uint64_t>(block));
    return splitmix64(s ^ static_cast<uint64_t>(sector));
}

// Exact single-mode GKP logical error probability of one quadrature
// (python: gkp_reference.single_mode_logical_error, kmax = 50).
inline double singleModeLogicalError(double sigma) {
    const double a = kSqrtPi / (2.0 * std::sqrt(2.0) * sigma);
    double ok = 0.0;
    for (int k = -50; k <= 50; ++k) ok += std::erf((4 * k + 1) * a) - std::erf((4 * k - 1) * a);
    return 1.0 - 0.5 * ok;
}

inline std::vector<double> parseRange(const std::string& t) {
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

inline std::string argValue(int argc, char** argv, const std::string& key, const std::string& def) {
    const std::string pre = "--" + key + "=";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind(pre, 0) == 0) return a.substr(pre.size());
    }
    return def;
}

inline void wilson(long long k, long long n, double& lo, double& hi) {
    const double z = 1.959963984540054;
    const double p = static_cast<double>(k) / n;
    const double den = 1 + z * z / n;
    const double c = (p + z * z / (2.0 * n)) / den;
    const double hw = z * std::sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / den;
    lo = std::max(0.0, c - hw);
    hi = std::min(1.0, c + hw);
}

// ---------------------------------------------------------------------------
// Space-time matching graph given as a list of raw edges (v = -1: boundary).
// Raw edges between the same pair of nodes are merged with PyMatching's
// "smallest-weight" strategy, as Matching.from_check_matrix does by default.
// ---------------------------------------------------------------------------
struct EdgeList {
    int num_nodes = 0;
    std::vector<int> u, v;
    std::vector<uint8_t> obs;  // 1 if the edge flips observable 0

    void add(int a, int b, bool o) {
        u.push_back(a);
        v.push_back(b);
        obs.push_back(o ? 1 : 0);
    }
    size_t size() const { return u.size(); }
};

inline pm::UserGraph makeUserGraph(const EdgeList& g, const std::vector<double>& w) {
    pm::UserGraph ug(static_cast<size_t>(g.num_nodes), 1);
    for (size_t e = 0; e < g.size(); ++e) {
        std::vector<size_t> o;
        if (g.obs[e]) o.push_back(0);
        if (g.v[e] < 0)
            ug.add_or_merge_boundary_edge(g.u[e], o, w[e], -1.0, pm::SMALLEST_WEIGHT);
        else
            ug.add_or_merge_edge(g.u[e], g.v[e], o, w[e], -1.0, pm::SMALLEST_WEIGHT);
    }
    return ug;
}

// Rewrites the edge weights of an existing matching graph in place, with the
// same integer discretisation that pm::UserGraph applies when it builds a
// graph (merge parallel edges by smallest weight, scale by
// (NUM_DISTINCT_WEIGHTS - 1) / max weight unless all weights are integral,
// round, double). Decoding results are therefore identical to rebuilding the
// graph from the same weights.
class InPlaceEdgeWeights {
   public:
    InPlaceEdgeWeights(const EdgeList& g, pm::Mwpm& mwpm) {
        auto& nodes = mwpm.flooder.graph.nodes;
        const size_t ne = g.size();
        merged_of_.resize(ne);
        std::vector<std::pair<long long, long long>> keys;
        auto key = [&](size_t e) {
            long long a = g.u[e], b = g.v[e];
            if (b >= 0 && b < a) std::swap(a, b);
            return std::make_pair(a, b);
        };
        // unique node pairs in first-seen order
        std::vector<std::pair<std::pair<long long, long long>, size_t>> sorted;
        sorted.reserve(ne);
        for (size_t e = 0; e < ne; ++e) sorted.push_back({key(e), e});
        std::sort(sorted.begin(), sorted.end());
        size_t nm = 0;
        for (size_t i = 0; i < ne; ++i) {
            if (i > 0 && sorted[i].first == sorted[i - 1].first) {
                merged_of_[sorted[i].second] = merged_of_[sorted[i - 1].second];
            } else {
                merged_of_[sorted[i].second] = nm++;
                keys.push_back(sorted[i].first);
            }
        }
        auto find = [&](size_t node, const pm::DetectorNode* target) -> pm::weight_int* {
            auto& dn = nodes[node];
            pm::weight_int* found = nullptr;
            for (size_t i = 0; i < dn.neighbors.size(); ++i) {
                if (dn.neighbors[i] == target) {
                    if (found) throw std::logic_error("unmerged parallel edges in matching graph");
                    found = &dn.neighbor_weights[i];
                }
            }
            if (!found) throw std::logic_error("edge not found in matching graph");
            return found;
        };
        slot_u_.resize(nm);
        slot_v_.assign(nm, nullptr);
        for (size_t s = 0; s < nm; ++s) {
            const auto [a, b] = keys[s];
            if (b < 0) {
                slot_u_[s] = find(a, nullptr);
            } else {
                slot_u_[s] = find(a, &nodes[b]);
                slot_v_[s] = find(b, &nodes[a]);
            }
        }
        merged_w_.resize(nm);
    }

    void set(const std::vector<double>& w) {
        std::fill(merged_w_.begin(), merged_w_.end(), std::numeric_limits<double>::infinity());
        for (size_t e = 0; e < w.size(); ++e) {
            double& m = merged_w_[merged_of_[e]];
            if (w[e] < m) m = w[e];
        }
        double max_abs = 0.0;
        bool integral = true;
        for (double x : merged_w_) {
            max_abs = std::max(max_abs, std::abs(x));
            if (std::round(x) != x) integral = false;
        }
        const double c = integral ? 1.0 : static_cast<double>(pm::NUM_DISTINCT_WEIGHTS - 1) / max_abs;
        for (size_t s = 0; s < merged_w_.size(); ++s) {
            const auto wi = static_cast<pm::signed_weight_int>(std::round(merged_w_[s] * c)) * 2;
            const auto wa = static_cast<pm::weight_int>(std::abs(wi));
            *slot_u_[s] = wa;
            if (slot_v_[s]) *slot_v_[s] = wa;
        }
    }

   private:
    std::vector<size_t> merged_of_;
    std::vector<double> merged_w_;
    std::vector<pm::weight_int*> slot_u_, slot_v_;
};

// Noise-model entry points (each parses its own arguments and writes CSV + JSON).
int runPhenomenological(int argc, char** argv);
int runCircuitLevel(int argc, char** argv);
int runD4(int argc, char** argv);  // --inner=d4 (code capacity)

}  // namespace lidmas_gkp
