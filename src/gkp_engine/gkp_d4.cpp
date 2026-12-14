// lidmas_gkp --inner=d4: code-capacity surface code whose data qubits are
// two-mode D4 GKP qubits.
//
// Inner code (hbar = 1): stabilizer lattice sqrt(2 pi) D4, logical lattice
// sqrt(2 pi) D4*, D4* = Z^4 u (Z^4 + 1/2); shortest logical shift sqrt(2 pi).
// Each of the four quadratures of a data qubit receives an independent
// Gaussian shift N(0, sigma^2). The shift is decoded to the closest point of
// the logical lattice; the coset of that point in D4*/D4 is the logical Pauli
// error of the qubit:
//   coset 0: integer point, even coordinate sum          -> I
//   coset 1: integer point, odd coordinate sum           -> X
//   coset 2: half-integer point, even sum of floors      -> Z
//   coset 3: half-integer point, odd sum of floors       -> Y
// (any assignment of the three non-trivial cosets to X, Z, Y is equivalent by
// the symmetry of the lattice).
//
// Decoders of the outer code (exact matching, PyMatching sparse blossom):
//   hard        uniform weights, the two sectors decoded separately
//   analog      weights log((1-p)/p) from the posterior flip probability of
//               each qubit given its residual, sectors decoded separately
//   correlated  three passes: X sector with analog weights; Z sector with the
//               flip probabilities conditioned on the X correction; X sector
//               again, conditioned on the Z correction
//
// The posterior of the four cosets given the residual r is exact: the sum of
// the Gaussian over a coset factorises into one-dimensional sums.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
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

namespace lidmas_gkp {

namespace {

constexpr int kBlockD4 = 1024;
const double kSqrt2Pi = std::sqrt(2.0 * kPi);

struct D4Sample {
    int coset = 0;                 // actual logical error of the qubit
    std::array<double, 4> w{};     // unnormalised posterior weights of the four cosets
};

// Closest point of D4* to u; returns its coset and the residual.
inline int closestCoset(const std::array<double, 4>& u, std::array<double, 4>& r) {
    std::array<double, 4> a, b;
    double da = 0.0, db = 0.0;
    long long sa = 0, sb = 0;
    for (int i = 0; i < 4; ++i) {
        a[i] = std::nearbyint(u[i]);
        b[i] = std::nearbyint(u[i] - 0.5) + 0.5;
        da += (u[i] - a[i]) * (u[i] - a[i]);
        db += (u[i] - b[i]) * (u[i] - b[i]);
        sa += std::llround(a[i]);
        sb += std::llround(b[i] - 0.5);
    }
    if (db < da) {
        for (int i = 0; i < 4; ++i) r[i] = u[i] - b[i];
        return 2 + static_cast<int>(sb & 1LL);
    }
    for (int i = 0; i < 4; ++i) r[i] = u[i] - a[i];
    return static_cast<int>(sa & 1LL);
}

// Posterior weights of the cosets given the residual r (lattice units, width s).
inline void cosetWeights(const std::array<double, 4>& r, double s, std::array<double, 4>& w) {
    const double inv = 1.0 / (2.0 * s * s);
    double pa = 1.0, pb = 1.0, pah = 1.0, pbh = 1.0;
    for (int i = 0; i < 4; ++i) {
        double A = 0.0, B = 0.0, Ah = 0.0, Bh = 0.0;
        for (int m = -4; m <= 4; ++m) {
            const double x = r[i] + m, xh = x + 0.5;
            const double e = std::exp(-x * x * inv), eh = std::exp(-xh * xh * inv);
            A += e;
            Ah += eh;
            if (m & 1) { B -= e; Bh -= eh; } else { B += e; Bh += eh; }
        }
        pa *= A; pb *= B; pah *= Ah; pbh *= Bh;
    }
    w[0] = 0.5 * (pa + pb);
    w[1] = 0.5 * (pa - pb);
    w[2] = 0.5 * (pah + pbh);
    w[3] = 0.5 * (pah - pbh);
    for (double& x : w) x = std::max(x, 0.0);
}

inline D4Sample sampleD4(std::mt19937_64& rng, std::normal_distribution<double>& gauss, double s, bool posterior) {
    D4Sample out;
    std::array<double, 4> u, r;
    for (double& x : u) x = gauss(rng);
    out.coset = closestCoset(u, r);
    if (posterior) cosetWeights(r, s, out.w);
    return out;
}

inline double ratio(double num, double den) { return den > 0.0 ? num / den : 0.0; }

// Matching that returns the correction of every qubit. The graph is rebuilt
// for every shot; a qubit with flip probability above 1/2 is flipped
// beforehand and enters with the complementary probability.
class EdgeMatcher {
   public:
    explicit EdgeMatcher(const SectorGraph& g) : g_(g), n_(static_cast<int>(g.u.size())) {
        for (int q = 0; q < n_; ++q) {
            const auto key = keyOf(g.u[q], g.v[q]);
            if (!edge_of_.emplace(key, q).second) throw std::logic_error("parallel edges in sector graph");
        }
        syn_.resize(g.num_checks);
    }

    // p[q]: flip probability of qubit q; flips: actual flips. Returns the residual logical parity.
    int decode(const std::vector<double>& p, const std::vector<uint8_t>& flips, std::vector<uint8_t>& corr) {
        std::fill(syn_.begin(), syn_.end(), 0);
        corr.assign(n_, 0);
        pm::UserGraph ug(static_cast<size_t>(g_.num_checks), 1);
        const std::vector<size_t> none;
        for (int q = 0; q < n_; ++q) {
            double pq = std::clamp(p[q], 1e-12, 1.0 - 1e-12);
            if (pq > 0.5) {
                corr[q] = 1;
                pq = 1.0 - pq;
            }
            const double wq = std::log((1.0 - pq) / pq);
            if (g_.v[q] < 0) ug.add_or_merge_boundary_edge(g_.u[q], none, wq, -1.0, pm::SMALLEST_WEIGHT);
            else ug.add_or_merge_edge(g_.u[q], g_.v[q], none, wq, -1.0, pm::SMALLEST_WEIGHT);
            if (flips[q] ^ corr[q]) {
                syn_[g_.u[q]] ^= 1;
                if (g_.v[q] >= 0) syn_[g_.v[q]] ^= 1;
            }
        }
        events_.clear();
        for (int c = 0; c < g_.num_checks; ++c)
            if (syn_[c]) events_.push_back(static_cast<uint64_t>(c));
        if (!events_.empty()) {
            pm::Mwpm& mwpm = ug.get_mwpm_with_search_graph();
            edges_.clear();
            pm::decode_detection_events_to_edges(mwpm, events_, edges_);
            for (size_t i = 0; i + 1 < edges_.size(); i += 2) {
                const auto it = edge_of_.find(keyOf(static_cast<int>(edges_[i]), static_cast<int>(edges_[i + 1])));
                if (it == edge_of_.end()) throw std::logic_error("matched edge is not a qubit");
                corr[it->second] ^= 1;
            }
        }
        int parity = 0;
        for (int q = 0; q < n_; ++q)
            if ((flips[q] ^ corr[q]) && g_.logical[q]) parity ^= 1;
        // the residual must have no syndrome
        std::fill(syn_.begin(), syn_.end(), 0);
        for (int q = 0; q < n_; ++q)
            if (flips[q] ^ corr[q]) {
                syn_[g_.u[q]] ^= 1;
                if (g_.v[q] >= 0) syn_[g_.v[q]] ^= 1;
            }
        for (uint8_t b : syn_)
            if (b) throw std::logic_error("correction leaves a syndrome");
        return parity;
    }

   private:
    static std::pair<int, int> keyOf(int a, int b) {
        if (a < 0) std::swap(a, b);
        if (b >= 0 && b < a) std::swap(a, b);
        return {a, b};
    }
    const SectorGraph& g_;
    int n_;
    std::map<std::pair<int, int>, int> edge_of_;
    std::vector<uint8_t> syn_;
    std::vector<uint64_t> events_;
    std::vector<int64_t> edges_;
};

constexpr int kMaxPasses = 8;

struct D4Counts {
    long long fail_x = 0, fail_z = 0, fail_any = 0, fail_x_pass1 = 0;
    long long pass_fail[kMaxPasses] = {};  // failures of the sector decoded in each pass
};

enum class D4Decoder { Hard, Analog, Correlated };

D4Counts runD4Point(const PlanarCode& code, double sigma, D4Decoder mode, uint64_t seed, int d, int point,
                    long long shots, int threads, int passes = 3, int order = 0) {
    const int n = code.n;
    const double s = sigma / kSqrt2Pi;
    const long long nblocks = (shots + kBlockD4 - 1) / kBlockD4;
    const long long nmine = ownedBlocks(nblocks);
    long long fx = 0, fz = 0, fa = 0;
    long long pf[kMaxPasses] = {};
    const EdgeList elx = phenomGraph(code.x_errors, 0);
    const EdgeList elz = phenomGraph(code.z_errors, 0);
    const std::vector<double> uniform(n, 1.0);
    const bool analog = mode == D4Decoder::Analog;
    const bool corr = mode == D4Decoder::Correlated;

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp parallel num_threads(threads) reduction(+ : fx, fz, fa, pf[:kMaxPasses])
#endif
    {
        GraphDecoder decx(elx, Algo::MWPM, uniform, analog);
        GraphDecoder decz(elz, Algo::MWPM, uniform, analog);
        EdgeMatcher emx(code.x_errors), emz(code.z_errors);
        std::vector<uint8_t> flipx(n), flipz(n), cx, cz, synx(code.x_errors.num_checks), synz(code.z_errors.num_checks);
        std::vector<double> wx(n), wz(n), p(n);
        std::vector<std::array<double, 4>> post(n);
        std::vector<uint64_t> events;

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long k = 0; k < nmine; ++k) {
            const long long b = ownedBlock(k);
            std::mt19937_64 rng(blockSeed(seed, d, point, b, 2));
            std::normal_distribution<double> gauss(0.0, s);
            const long long s_end = std::min<long long>(kBlockD4, shots - b * kBlockD4);
            for (long long sh = 0; sh < s_end; ++sh) {
                for (int q = 0; q < n; ++q) {
                    const D4Sample smp = sampleD4(rng, gauss, s, analog || corr);
                    flipx[q] = (smp.coset == 1 || smp.coset == 3) ? 1 : 0;
                    flipz[q] = (smp.coset == 2 || smp.coset == 3) ? 1 : 0;
                    if (analog || corr) post[q] = smp.w;
                }
                bool bad_x = false, bad_z = false;
                if (!corr) {
                    auto sector = [&](const SectorGraph& g, GraphDecoder& dec, const std::vector<uint8_t>& flips,
                                      std::vector<uint8_t>& syn, std::vector<double>& w, int c1, int c2) {
                        std::fill(syn.begin(), syn.end(), 0);
                        int actual = 0;
                        for (int q = 0; q < n; ++q) {
                            if (analog) {
                                const auto& t = post[q];
                                const double pq =
                                    std::clamp(ratio(t[c1] + t[c2], t[0] + t[1] + t[2] + t[3]), 1e-12, 0.5);
                                w[q] = std::log((1.0 - pq) / pq);
                            }
                            if (flips[q]) {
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
                        return predicted != actual;
                    };
                    bad_x = sector(code.x_errors, decx, flipx, synx, wx, 1, 3);
                    bad_z = sector(code.z_errors, decz, flipz, synz, wz, 2, 3);
                } else {
                    // Alternate between the sectors. The first pass uses marginal
                    // probabilities; every later pass conditions on the latest
                    // correction of the other sector.
                    // order 0: X first; 1: Z first; 2: run both orders and keep the
                    // joint correction with the larger posterior probability.
                    auto run = [&](bool first_z, bool count) {
                        int sec = first_z ? 1 : 0;  // 0: X sector, 1: Z sector
                        bool have[2] = {false, false};
                        for (int ps = 0; ps < passes; ++ps, sec ^= 1) {
                            const int other = sec ^ 1;
                            const std::vector<uint8_t>& co = other == 0 ? cx : cz;
                            for (int q = 0; q < n; ++q) {
                                const auto& t = post[q];
                                if (!have[other]) {
                                    p[q] = std::min(0.5, ratio(t[sec == 0 ? 1 : 2] + t[3], t[0] + t[1] + t[2] + t[3]));
                                } else if (sec == 0) {
                                    p[q] = co[q] ? ratio(t[3], t[2] + t[3]) : ratio(t[1], t[0] + t[1]);
                                } else {
                                    p[q] = co[q] ? ratio(t[3], t[1] + t[3]) : ratio(t[2], t[0] + t[2]);
                                }
                            }
                            const bool bad = sec == 0 ? emx.decode(p, flipx, cx) != 0 : emz.decode(p, flipz, cz) != 0;
                            (sec == 0 ? bad_x : bad_z) = bad;
                            have[sec] = true;
                            if (bad && count) ++pf[ps];
                        }
                        double score = 0.0;
                        for (int q = 0; q < n; ++q) {
                            const auto& t = post[q];
                            score += std::log(std::max(t[cx[q] | (cz[q] << 1)], 1e-300) / (t[0] + t[1] + t[2] + t[3]));
                        }
                        return score;
                    };
                    if (order != 2) {
                        run(order == 1, true);
                    } else {
                        const double s1 = run(false, true);
                        const bool bx1 = bad_x, bz1 = bad_z;
                        const double s2 = run(true, false);
                        if (s1 >= s2) {
                            bad_x = bx1;
                            bad_z = bz1;
                        }
                    }
                }
                if (bad_x) ++fx;
                if (bad_z) ++fz;
                if (bad_x || bad_z) ++fa;
            }
        }
    }
    long long tot[3 + kMaxPasses] = {fx, fz, fa};
    for (int i = 0; i < kMaxPasses; ++i) tot[3 + i] = pf[i];
    sumAcrossRanks(tot, 3 + kMaxPasses);
    D4Counts c;
    c.fail_x = tot[0];
    c.fail_z = tot[1];
    c.fail_any = tot[2];
    c.fail_x_pass1 = tot[3];
    for (int i = 0; i < kMaxPasses; ++i) c.pass_fail[i] = tot[3 + i];
    return c;
}

// Checks of the inner code that do not involve the outer code.
int selfTestD4() {
    int bad = 0;
    std::mt19937_64 rng(11);
    // 1. posterior weights against direct summation over lattice points
    double worst = 0.0;
    for (double sigma : {0.3, 0.45, 0.6}) {
        const double s = sigma / kSqrt2Pi;
        std::normal_distribution<double> gauss(0.0, s);
        for (int t = 0; t < 2000; ++t) {
            std::array<double, 4> u, r, w, ref{};
            for (double& x : u) x = gauss(rng);
            closestCoset(u, r);
            cosetWeights(r, s, w);
            for (int half = 0; half < 2; ++half)
                for (int a = -3; a <= 3; ++a)
                    for (int b = -3; b <= 3; ++b)
                        for (int c = -3; c <= 3; ++c)
                            for (int e = -3; e <= 3; ++e) {
                                const double h = 0.5 * half;
                                const double x0 = r[0] + a + h, x1 = r[1] + b + h, x2 = r[2] + c + h, x3 = r[3] + e + h;
                                const double g = std::exp(-(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) / (2 * s * s));
                                ref[2 * half + ((a + b + c + e) & 1)] += g;
                            }
            const double tw = w[0] + w[1] + w[2] + w[3], tr = ref[0] + ref[1] + ref[2] + ref[3];
            for (int i = 0; i < 4; ++i) worst = std::max(worst, std::abs(w[i] / tw - ref[i] / tr));
        }
    }
    std::cout << "d4 posterior vs direct lattice sum: max abs difference " << worst << "\n";
    if (worst > 1e-9) ++bad;
    // 2. calibration: the mean posterior of each coset equals its frequency
    for (double sigma : {0.4, 0.55}) {
        const double s = sigma / kSqrt2Pi;
        std::normal_distribution<double> gauss(0.0, s);
        const long long N = 2000000;
        std::array<double, 4> mean{};
        std::array<long long, 4> cnt{};
        for (long long t = 0; t < N; ++t) {
            const D4Sample smp = sampleD4(rng, gauss, s, true);
            const double tw = smp.w[0] + smp.w[1] + smp.w[2] + smp.w[3];
            for (int i = 0; i < 4; ++i) mean[i] += smp.w[i] / tw;
            ++cnt[smp.coset];
        }
        for (int i = 1; i < 4; ++i) {
            const double f = static_cast<double>(cnt[i]) / N, m = mean[i] / N;
            const double z = (f - m) / std::sqrt(m * (1 - m) / N);
            std::cout << "d4 calibration sigma=" << sigma << " coset " << i << ": frequency " << f
                      << ", mean posterior " << m << ", z=" << z << "\n";
            if (std::abs(z) > 4.0) ++bad;
        }
    }
    std::cout << (bad ? "D4 SELF-TEST FAILED\n" : "d4 self-test passed\n");
    return bad ? 1 : 0;
}

}  // namespace

int runD4(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--self-test-d4") return isRoot() ? selfTestD4() : 0;
    std::vector<int> ds;
    for (double x : parseRange(argValue(argc, argv, "d", "5,7,9"))) ds.push_back(static_cast<int>(x));
    std::vector<double> sigmas;
    const std::string db = argValue(argc, argv, "db", "");
    if (!db.empty()) {
        for (double x : parseRange(db)) sigmas.push_back(std::sqrt(std::pow(10.0, -x / 10.0) / 2.0));
    } else {
        sigmas = parseRange(argValue(argc, argv, "sigma", "0.50:0.58:0.02"));
    }
    const long long shots = std::stoll(argValue(argc, argv, "shots", "10000"));
    const std::string decoder = argValue(argc, argv, "decoder", "hard");
    D4Decoder mode;
    if (decoder == "hard") mode = D4Decoder::Hard;
    else if (decoder == "analog") mode = D4Decoder::Analog;
    else if (decoder == "correlated") mode = D4Decoder::Correlated;
    else throw std::invalid_argument("decoder must be hard|analog|correlated for --inner=d4");
    if (argValue(argc, argv, "algo", "mwpm") != "mwpm") throw std::invalid_argument("--inner=d4 supports --algo=mwpm only");
    const uint64_t seed = std::stoull(argValue(argc, argv, "seed", "20261206"));
    int threads = std::stoi(argValue(argc, argv, "threads", "1"));
#ifndef LIDMAS_OPENMP_ENABLED
    threads = 1;
#endif
    const std::string out = argValue(argc, argv, "out", "");
    if (out.empty()) throw std::invalid_argument("--out is required");
    // correlated decoder: number of alternating passes and the sector decoded first
    const int passes = std::stoi(argValue(argc, argv, "corr-passes", "3"));
    if (passes < 2 || passes > kMaxPasses) throw std::invalid_argument("--corr-passes must be 2..8");
    const std::string first = argValue(argc, argv, "corr-first", "x");
    if (first != "x" && first != "z" && first != "both") throw std::invalid_argument("--corr-first must be x|z|both");

    std::ofstream csv(rootPath(out));
    csv << "d,sigma,db,decoder,shots,seed,fail_x,fail_z,ler_x,ler_x_lo,ler_x_hi,ler_z,ler_mean,seconds,algo,nonconv,"
           "inner,fail_any,fail_x_pass1,corr_first,pass_fails\n";
    csv << std::setprecision(10);
    const auto t_all = std::chrono::steady_clock::now();
    for (int d : ds) {
        const PlanarCode code = buildPlanarCode(d);
        for (size_t si = 0; si < sigmas.size(); ++si) {
            const double sigma = sigmas[si];
            const auto t0 = std::chrono::steady_clock::now();
            const D4Counts c = runD4Point(code, sigma, mode, seed, d, static_cast<int>(si), shots, threads, passes, first == "x" ? 0 : first == "z" ? 1 : 2);
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double lo, hi;
            wilson(c.fail_x, shots, lo, hi);
            const double dbv = -10.0 * std::log10(2.0 * sigma * sigma);
            csv << d << ',' << sigma << ',' << dbv << ',' << decoder << ',' << shots << ',' << seed << ',' << c.fail_x
                << ',' << c.fail_z << ',' << double(c.fail_x) / shots << ',' << lo << ',' << hi << ','
                << double(c.fail_z) / shots << ',' << double(c.fail_x + c.fail_z) / (2.0 * shots) << ',' << secs
                << ",mwpm,0,d4," << c.fail_any << ',' << (mode == D4Decoder::Correlated ? c.fail_x_pass1 : -1) << ',';
            if (mode == D4Decoder::Correlated) {
                csv << first << ',';
                for (int i = 0; i < passes; ++i) csv << (i ? ";" : "") << c.pass_fail[i];
            } else {
                csv << "-,-";
            }
            csv << '\n';
            csv.flush();
            if (isRoot())
                std::cerr << "d4 d=" << d << " sigma=" << sigma << " LER_X=" << double(c.fail_x) / shots
                          << " LER_Z=" << double(c.fail_z) / shots << " (" << secs << " s)\n";
        }
    }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    const std::string manifest = out.substr(0, out.find_last_of('.')) + ".json";
    std::ofstream js(rootPath(manifest));
    js << "{\n  \"tool\": \"lidmas_gkp\",\n  \"inner\": \"d4\",\n  \"decoder\": \"" << decoder
       << "\",\n  \"algo\": \"mwpm\",\n  \"shots\": " << shots << ",\n  \"seed\": " << seed << ",\n  \"threads\": "
       << threads << ",\n  \"mpi_ranks\": " << mpiSize() << ",\n  \"block_size\": " << kBlockD4
       << ",\n  \"matching\": \"PyMatching sparse blossom (C++)\",\n  \"wall_seconds\": " << total
       << ",\n  \"model\": \"code-capacity surface code with two-mode D4 GKP data qubits, iid Gaussian shifts on "
          "every quadrature, ideal GKP syndrome\","
       << "\n  \"conventions\": \"hbar=1; stabilizer lattice sqrt(2 pi) D4; s_dB=-10log10(2 sigma^2)\"\n}\n";
    return 0;
}

}  // namespace lidmas_gkp
