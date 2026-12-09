// Browser build of the lidmas_gkp code-capacity engine (WebAssembly).
//
// Wraps the same headers the native engine uses (gkp_common.h, gkp_planar.h,
// gkp_decoders.h) and PyMatching's sparse blossom, and adds what the live UI
// needs on top of a pass/fail count: the per-mode detail of a single shot.
//
//   lg_shot   one shot, both sectors, decoded hard and analog; returns the
//             shifts, syndromes and the corrections themselves
//   lg_stats  blocks of 1024 code-capacity shots, run by the native runSector()
//   lg_run    one block of any noise model (code capacity, phenomenological,
//             circuit level) and algorithm, run by the native functions
//   lg_decode decode an error pattern supplied by the caller
//
// Build: web/studio/engine/build.sh
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "gkp_common.h"
#include "gkp_decoders.h"
#include "gkp_planar.h"

// The native engine itself, compiled into this file: the same functions the
// lidmas_gkp binary runs (runSector, runPhenomSector, runPoint), not copies.
#define main lidmas_gkp_native_main
#include "lidmas_gkp.cpp"
#undef main
#include "gkp_phenom.cpp"
#include "gkp_circuit.cpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

using namespace lidmas_gkp;

namespace {

// One block of a native run. The native loops hand out blocks of shots to MPI
// ranks (gkp_mpi.h: rank r of p owns blocks r, r + p, ...). Posing as rank
// `block` of `block + 1` makes a native function run exactly that one block,
// with its own seeding and sampling order, so a sum over blocks 0..B-1 equals
// the native run with B full blocks of shots.
struct OneBlock {
    explicit OneBlock(int block) {
        detail::mpiRankRef() = block;
        detail::mpiSizeRef() = block + 1;
    }
    ~OneBlock() {
        detail::mpiRankRef() = 0;
        detail::mpiSizeRef() = 1;
    }
};

struct CircuitPoint {
    Layout L;
    Record widths;
};
std::map<std::string, std::unique_ptr<CircuitPoint>> g_circuit;
double g_run[4];
std::vector<double> g_in;

struct Ctx {
    PlanarCode code;
    EdgeList el[2];
    std::unique_ptr<GraphDecoder> hard[2], analog[2];
};

std::map<int, std::unique_ptr<Ctx>> g_ctx;
std::vector<double> g_out;
double g_fail[2];

Ctx& ctx(int d) {
    auto& p = g_ctx[d];
    if (!p) {
        p = std::make_unique<Ctx>();
        p->code = buildPlanarCode(d);
        const SectorGraph* g[2] = {&p->code.x_errors, &p->code.z_errors};
        const std::vector<double> uniform(p->code.n, 1.0);
        for (int s = 0; s < 2; ++s) {
            p->el[s] = phenomGraph(*g[s], 0);
            p->hard[s] = std::make_unique<GraphDecoder>(p->el[s], Algo::MWPM, uniform, false);
            p->analog[s] = std::make_unique<GraphDecoder>(p->el[s], Algo::MWPM, uniform, true);
        }
    }
    return *p;
}

// The correction itself (one bit per data mode) of the exact matching. The
// engine only tracks one observable; here every edge is made an observable,
// 64 at a time, on a graph built with the same weights. The matching is
// deterministic in the graph and weights, so the logical outcome of this
// correction is the engine's outcome.
void correction(const EdgeList& el, const std::vector<double>& w, const std::vector<uint64_t>& events,
                std::vector<uint8_t>& corr) {
    const size_t n = el.size();
    corr.assign(n, 0);
    if (events.empty()) return;
    for (size_t base = 0; base < n; base += 64) {
        pm::UserGraph ug(static_cast<size_t>(el.num_nodes), 64);
        for (size_t e = 0; e < n; ++e) {
            std::vector<size_t> o;
            if (e >= base && e < base + 64) o.push_back(e - base);
            if (el.v[e] < 0)
                ug.add_or_merge_boundary_edge(el.u[e], o, w[e], -1.0, pm::SMALLEST_WEIGHT);
            else
                ug.add_or_merge_edge(el.u[e], el.v[e], o, w[e], -1.0, pm::SMALLEST_WEIGHT);
        }
        const auto res = pm::decode_detection_events_for_up_to_64_observables(ug.get_mwpm(), events);
        for (size_t b = 0; b < 64 && base + b < n; ++b)
            if ((res.obs_mask >> b) & 1ULL) corr[base + b] = 1;
    }
}

// The same question for a large graph (a stack of rounds), answered in one decode: PyMatching
// returns the matched edges as pairs of nodes, which are mapped back to edge indices. Where
// several edges join the same two nodes, the lightest one stands for them, as in the merge above.
void correctionEdges(const EdgeList& el, const std::vector<double>& w, const std::vector<uint64_t>& events,
                     std::vector<uint8_t>& corr) {
    const size_t n = el.size();
    corr.assign(n, 0);
    if (events.empty()) return;
    pm::UserGraph ug(static_cast<size_t>(el.num_nodes), 1);
    std::unordered_map<uint64_t, size_t> at;
    const auto key = [&](int64_t a, int64_t b) {
        if (b >= 0 && b < a) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b < 0 ? 0xffffffffu : static_cast<uint32_t>(b));
    };
    for (size_t e = 0; e < n; ++e) {
        std::vector<size_t> o;
        if (el.obs[e]) o.push_back(0);
        if (el.v[e] < 0)
            ug.add_or_merge_boundary_edge(el.u[e], o, w[e], -1.0, pm::SMALLEST_WEIGHT);
        else
            ug.add_or_merge_edge(el.u[e], el.v[e], o, w[e], -1.0, pm::SMALLEST_WEIGHT);
        const auto it = at.find(key(el.u[e], el.v[e]));
        if (it == at.end()) at.emplace(key(el.u[e], el.v[e]), e);
        else if (w[e] < w[it->second]) it->second = e;
    }
    std::vector<int64_t> pairs;
    pm::decode_detection_events_to_edges(ug.get_mwpm_with_search_graph(), events, pairs);
    for (size_t i = 0; i + 1 < pairs.size(); i += 2) {
        const auto it = at.find(key(pairs[i] < 0 ? pairs[i + 1] : pairs[i], pairs[i] < 0 ? -1 : pairs[i + 1]));
        if (it != at.end()) corr[it->second] ^= 1;
    }
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE int lg_modes(int d) { return ctx(d).code.n; }
EMSCRIPTEN_KEEPALIVE int lg_checks(int d) { return ctx(d).code.x_errors.num_checks; }

// One shot. Returns a pointer to doubles, sector x (q shifts) then sector z
// (p shifts), each laid out as
//   k[n] res[n] p[n] hard[n] analog[n] syn[m] fail_hard fail_analog
EMSCRIPTEN_KEEPALIVE double* lg_shot(int d, double sigma, double seed) {
    Ctx& c = ctx(d);
    const int n = c.code.n;
    const SectorGraph* gs[2] = {&c.code.x_errors, &c.code.z_errors};
    const int m = gs[0]->num_checks;
    g_out.assign(2 * (5 * n + m + 2), 0.0);
    std::vector<uint8_t> flip(n), syn(m), ch, ca;
    std::vector<double> w(n);
    const std::vector<double> uniform(n, 1.0);
    std::vector<uint64_t> events;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = *gs[s];
        double* o = g_out.data() + s * (5 * n + m + 2);
        std::mt19937_64 rng(blockSeed(static_cast<uint64_t>(seed), d, 0, 0, s));
        std::normal_distribution<double> gauss(0.0, sigma);
        std::fill(syn.begin(), syn.end(), 0);
        for (int q = 0; q < n; ++q) {
            const double xi = gauss(rng);
            const double k = std::nearbyint(xi / kSqrtPi);
            flip[q] = static_cast<uint8_t>(std::llabs(static_cast<long long>(k)) & 1LL);
            const double res = xi - k * kSqrtPi;
            const double p = std::clamp(flipProbability(res, sigma), 1e-12, 0.5);
            w[q] = std::log((1.0 - p) / p);
            o[q] = k;
            o[n + q] = res;
            o[2 * n + q] = p;
            if (flip[q]) {
                syn[g.u[q]] ^= 1;
                if (g.v[q] >= 0) syn[g.v[q]] ^= 1;
            }
        }
        events.clear();
        for (int ci = 0; ci < m; ++ci) {
            o[5 * n + ci] = syn[ci];
            if (syn[ci]) events.push_back(static_cast<uint64_t>(ci));
        }
        correction(c.el[s], uniform, events, ch);
        correction(c.el[s], w, events, ca);
        int fh = 0, fa = 0;
        for (int q = 0; q < n; ++q) {
            o[3 * n + q] = ch[q];
            o[4 * n + q] = ca[q];
            if (g.logical[q]) {
                fh ^= flip[q] ^ ch[q];
                fa ^= flip[q] ^ ca[q];
            }
        }
        o[5 * n + m] = fh;
        o[5 * n + m + 1] = fa;
    }
    return g_out.data();
}

// Blocks [block0, block0 + nblocks) of 1024 shots per sector, seeded and
// sampled as runSector() does for sigma-point 0. Returns {fail_x, fail_z}.
EMSCRIPTEN_KEEPALIVE double* lg_stats(int d, double sigma, double seed, int block0, int nblocks, int analog) {
    Ctx& c = ctx(d);
    g_fail[0] = g_fail[1] = 0.0;
    for (int b = block0; b < block0 + nblocks; ++b) {
        OneBlock one(b);
        const long long shots = static_cast<long long>(b + 1) * kBlock;
        const uint64_t sd = static_cast<uint64_t>(seed);
        g_fail[0] += runSector(c.code.x_errors, c.code.n, sigma, analog != 0, Algo::MWPM, 30, sd, d, 0, 0, shots, 1).fail;
        g_fail[1] += runSector(c.code.z_errors, c.code.n, sigma, analog != 0, Algo::MWPM, 30, sd, d, 0, 1, shots, 1).fail;
    }
    return g_fail;
}

// One block of any noise model and decoding algorithm, run by the native
// functions. Returns {fail_x, fail_z, non-converged BP runs, shots per sector}.
//   model 0  code capacity:     a = sigma;                    1024 shots per block
//   model 1  phenomenological:  a = sigma, b = sigma_meas,
//                               rounds (<= 0 means d); hard;  4096 shots per block
//   model 2  circuit level:     a = sigma_gkp, b = sigma;      256 shots per block
//   algo     0 mwpm, 1 uf, 2 bp, 3 bpm
EMSCRIPTEN_KEEPALIVE double* lg_run(int model, int d, double a, double b, int rounds, double seed, int block,
                                    int analog, int algo) {
    const uint64_t sd = static_cast<uint64_t>(seed);
    const Algo al = algo == 1 ? Algo::UF : algo == 2 ? Algo::BP : algo == 3 ? Algo::BPM : Algo::MWPM;
    g_run[0] = g_run[1] = g_run[2] = g_run[3] = 0.0;
    OneBlock one(block);
    if (model == 0) {
        Ctx& c = ctx(d);
        const long long shots = static_cast<long long>(block + 1) * kBlock;
        const SectorCounts x = runSector(c.code.x_errors, c.code.n, a, analog != 0, al, 30, sd, d, 0, 0, shots, 1);
        const SectorCounts z = runSector(c.code.z_errors, c.code.n, a, analog != 0, al, 30, sd, d, 0, 1, shots, 1);
        g_run[0] = x.fail; g_run[1] = z.fail; g_run[2] = x.nonconv + z.nonconv; g_run[3] = kBlock;
    } else if (model == 1) {
        Ctx& c = ctx(d);
        const int r = rounds > 0 ? rounds : d;
        const long long shots = static_cast<long long>(block + 1) * kPhenomBlock;
        const double pd = singleModeLogicalError(a), pmv = singleModeLogicalError(b);
        const PhenomCounts x = runPhenomSector(c.code.x_errors, r, pd, pmv, al, 30, sd, d, 0, 0, shots, 1);
        const PhenomCounts z = runPhenomSector(c.code.z_errors, r, pd, pmv, al, 30, sd, d, 0, 1, shots, 1);
        g_run[0] = x.fail; g_run[1] = z.fail; g_run[2] = x.nonconv + z.nonconv; g_run[3] = kPhenomBlock;
    } else {
        const int blk = 256;
        const std::string key = std::to_string(d) + "|" + std::to_string(a) + "|" + std::to_string(b);
        auto& p = g_circuit[key];
        if (!p) {
            p = std::make_unique<CircuitPoint>();
            p->L = buildLayout(d, "br_tl");
            p->widths = exactWidths(p->L, a, b);
        }
        const long long shots = static_cast<long long>(block + 1) * blk;
        const PointCounts pc = runPoint(p->L, p->widths, a, b, analog != 0, Weights::LLR, al, 30, sd, 0, shots, blk, 1);
        g_run[0] = pc.fx; g_run[1] = pc.fz; g_run[2] = pc.nonconv; g_run[3] = blk;
    }
    return g_run;
}

// One phenomenological shot with its history, for the rounds view. Sampled as
// runPhenomSector() samples the first shot of a run (same seeding, same order
// of draws), so the outcome is that of `lidmas_gkp --noise=phenomenological
// --shots=1` with the same seed. Returns, per sector (x then z),
//   flip[layers*n]  data flips before each measurement
//   meas[rounds*m]  flipped measurement outcomes
//   det[layers*m]   detection events
//   cdat[layers*n]  matched data edges     cmeas[rounds*m]  matched time edges
//   fail
EMSCRIPTEN_KEEPALIVE double* lg_phenom_shot(int d, double sigma, double sigma_meas, int rounds_in, double seed) {
    Ctx& c = ctx(d);
    const int n = c.code.n;
    const SectorGraph* gs[2] = {&c.code.x_errors, &c.code.z_errors};
    const int m = gs[0]->num_checks;
    const int rounds = rounds_in > 0 ? rounds_in : d, layers = rounds + 1;
    const size_t len = 2 * static_cast<size_t>(layers) * n + 2 * static_cast<size_t>(rounds) * m +
                       static_cast<size_t>(layers) * m + 1;
    g_out.assign(2 * len, 0.0);
    const double p_data = singleModeLogicalError(sigma), p_meas = singleModeLogicalError(sigma_meas);
    const double pd = std::clamp(p_data, 1e-15, 0.5), pm_ = std::clamp(p_meas, 1e-15, 0.5);
    const uint64_t td = threshold(p_data), tm = threshold(p_meas);
    std::vector<uint8_t> corr;
    std::vector<uint64_t> events;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = *gs[s];
        double* flip = g_out.data() + s * len;
        double* meas = flip + static_cast<size_t>(layers) * n;
        double* det = meas + static_cast<size_t>(rounds) * m;
        double* cdat = det + static_cast<size_t>(layers) * m;
        double* cmeas = cdat + static_cast<size_t>(layers) * n;
        const EdgeList el = phenomGraph(g, rounds);
        std::vector<double> w(el.size());
        for (size_t e = 0; e < el.size(); ++e)
            w[e] = (e < static_cast<size_t>(layers) * n) ? std::log((1 - pd) / pd) : std::log((1 - pm_) / pm_);
        std::mt19937_64 rng(blockSeed(static_cast<uint64_t>(seed), d, 0, 0, s));
        std::vector<uint8_t> dt(static_cast<size_t>(layers) * m, 0);
        int actual = 0;
        for (int l = 0; l < layers; ++l) {
            uint8_t* row = dt.data() + static_cast<size_t>(l) * m;
            for (int q = 0; q < n; ++q) {
                if (rng() < td) {
                    flip[static_cast<size_t>(l) * n + q] = 1;
                    row[g.u[q]] ^= 1;
                    if (g.v[q] >= 0) row[g.v[q]] ^= 1;
                    actual ^= g.logical[q];
                }
            }
        }
        for (int l = 0; l < rounds; ++l) {
            uint8_t* row = dt.data() + static_cast<size_t>(l) * m;
            for (int ci = 0; ci < m; ++ci) {
                if (rng() < tm) {
                    meas[static_cast<size_t>(l) * m + ci] = 1;
                    row[ci] ^= 1;
                    row[m + ci] ^= 1;
                }
            }
        }
        events.clear();
        for (size_t i = 0; i < dt.size(); ++i) {
            det[i] = dt[i];
            if (dt[i]) events.push_back(i);
        }
        correctionEdges(el, w, events, corr);
        int predicted = 0;
        for (size_t e = 0; e < el.size(); ++e) {
            if (!corr[e]) continue;
            if (e < static_cast<size_t>(layers) * n) {
                cdat[e] = 1;
                predicted ^= g.logical[e % n];
            } else {
                cmeas[e - static_cast<size_t>(layers) * n] = 1;
            }
        }
        flip[len - 1] = predicted != actual;
    }
    return g_out.data();
}

// Decode an error pattern supplied by the caller instead of a sampled one.
// lg_in(d) returns a buffer of 2n doubles: X flips (q shifts) then Z flips,
// one 0/1 per data mode. lg_decode(d) returns the layout of lg_shot. A drawn
// pattern has no measured residuals, so the weights are uniform and the
// "analog" columns repeat the hard decoder.
EMSCRIPTEN_KEEPALIVE double* lg_in(int d) {
    g_in.assign(2 * static_cast<size_t>(ctx(d).code.n), 0.0);
    return g_in.data();
}
EMSCRIPTEN_KEEPALIVE double* lg_decode(int d) {
    Ctx& c = ctx(d);
    const int n = c.code.n;
    const SectorGraph* gs[2] = {&c.code.x_errors, &c.code.z_errors};
    const int m = gs[0]->num_checks;
    g_out.assign(2 * (5 * n + m + 2), 0.0);
    if (g_in.size() != 2 * static_cast<size_t>(n)) return g_out.data();
    const std::vector<double> uniform(n, 1.0);
    std::vector<uint8_t> syn(m), corr;
    std::vector<uint64_t> events;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = *gs[s];
        double* o = g_out.data() + s * (5 * n + m + 2);
        std::fill(syn.begin(), syn.end(), 0);
        for (int q = 0; q < n; ++q) {
            const int f = g_in[s * n + q] != 0.0;
            o[q] = f;
            o[2 * n + q] = 0.5;
            if (f) {
                syn[g.u[q]] ^= 1;
                if (g.v[q] >= 0) syn[g.v[q]] ^= 1;
            }
        }
        events.clear();
        for (int ci = 0; ci < m; ++ci) {
            o[5 * n + ci] = syn[ci];
            if (syn[ci]) events.push_back(static_cast<uint64_t>(ci));
        }
        correction(c.el[s], uniform, events, corr);
        int fail = 0;
        for (int q = 0; q < n; ++q) {
            o[3 * n + q] = o[4 * n + q] = corr[q];
            if (g.logical[q]) fail ^= (g_in[s * n + q] != 0.0) ^ corr[q];
        }
        o[5 * n + m] = o[5 * n + m + 1] = fail;
    }
    return g_out.data();
}


// The other decoders on one code-capacity shot, for the comparison view. lg_in4(d) returns a
// buffer of 4n doubles: X flips, Z flips (0/1 per data mode), then the flip probability of every
// mode in each sector (used as weights log((1 - p) / p) when `analog` is set, else uniform).
// lg_compare(d, algo, analog, sigma) returns per sector: corr[n], fail, nonconv (1 if belief propagation
// did not converge). The engine's decoders report one observable, so each mode's correction bit
// is read by decoding once with that mode alone as the observable; the verdict is the engine's
// own decode with the logical operator as the observable.
EMSCRIPTEN_KEEPALIVE double* lg_in4(int d) {
    g_in.assign(4 * static_cast<size_t>(ctx(d).code.n), 0.0);
    return g_in.data();
}
EMSCRIPTEN_KEEPALIVE double* lg_compare(int d, int algo_id, int analog, double sigma) {
    Ctx& c = ctx(d);
    const int n = c.code.n;
    const SectorGraph* gs[2] = {&c.code.x_errors, &c.code.z_errors};
    const int m = gs[0]->num_checks;
    const Algo algo = algo_id == 1 ? Algo::UF : algo_id == 2 ? Algo::BP : algo_id == 3 ? Algo::BPM : Algo::MWPM;
    g_out.assign(2 * (static_cast<size_t>(n) + 2), 0.0);
    if (g_in.size() != 4 * static_cast<size_t>(n)) return g_out.data();
    std::vector<uint8_t> syn(m);
    std::vector<uint64_t> events;
    std::vector<double> w(n);
    // hard weights as in runSector(): uniform, and for belief propagation the log-likelihood
    // ratio of the single-mode flip probability at this sigma
    const double p0 = std::clamp(singleModeLogicalError(sigma), 1e-15, 0.5);
    const double hard_w = (algo == Algo::BP || algo == Algo::BPM) ? std::log((1 - p0) / p0) : 1.0;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = *gs[s];
        double* o = g_out.data() + s * (n + 2);
        std::fill(syn.begin(), syn.end(), 0);
        int logical_flips = 0;
        for (int q = 0; q < n; ++q) {
            const double p = std::clamp(g_in[(2 + s) * n + q], 1e-12, 0.5);
            w[q] = analog ? std::log((1.0 - p) / p) : hard_w;
            if (g_in[s * n + q] != 0.0) {
                syn[g.u[q]] ^= 1;
                if (g.v[q] >= 0) syn[g.v[q]] ^= 1;
                if (g.logical[q]) logical_flips ^= 1;
            }
        }
        events.clear();
        for (int ci = 0; ci < m; ++ci)
            if (syn[ci]) events.push_back(static_cast<uint64_t>(ci));
        GraphDecoder verdict(c.el[s], algo, w, false);
        o[n] = verdict.decode(events) ^ logical_flips;
        o[n + 1] = verdict.nonConverged() ? 1.0 : 0.0;
        if (events.empty()) continue;
        EdgeList one = c.el[s];
        for (int q = 0; q < n; ++q) {
            std::fill(one.obs.begin(), one.obs.end(), 0);
            one.obs[q] = 1;
            GraphDecoder dec(one, algo, w, false);
            o[q] = dec.decode(events);
        }
    }
    return g_out.data();
}

}  // extern "C"

#ifdef LIDMAS_NATIVE_CHECK
// Native build of this same file, to compare against the WebAssembly build.
#include <cstdio>
int main(int argc, char** argv) {
    const int d = std::atoi(argv[1]);
    const double sigma = std::atof(argv[2]), seed = std::atof(argv[3]);
    const int n = lg_modes(d), m = lg_checks(d), len = 2 * (5 * n + m + 2);
    const double* o = lg_shot(d, sigma, seed);
    std::printf("[");
    for (int i = 0; i < len; ++i) std::printf("%s%.17g", i ? "," : "", o[i]);
    std::printf("]\n");
    for (int analog = 0; analog < 2; ++analog) {
        const double* f = lg_stats(d, sigma, seed, 0, 10, analog);
        std::printf("%.0f %.0f\n", f[0], f[1]);
    }
    return 0;
}
#endif
