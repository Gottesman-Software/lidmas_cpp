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
//
// Other inner codes run through the same outer decoders (--inner=...):
//   hex    one mode, hexagonal logical lattice with basis a(1,0), a(1/2,sqrt3/2),
//          a = sqrt(2 pi / sqrt 3); cosets by the parities of the two
//          coefficients (b1 -> X, b2 -> Z, both -> Y); X, Y, Z equally likely
//   tess   two modes, tesseract code: the logical lattice is hypercubic with
//          side a = 2^(1/4) sqrt(pi) and the stabilizer lattice is its
//          sublattice D2 + D2 (hypercubic, side sqrt2 a). For isotropic noise
//          only this Euclidean structure matters: the X flip is the parity of
//          n0+n1 and the Z flip the parity of n2+n3 of the rounded point, so
//          the two flips are independent
//   sq2d   one mode, square lattice through the generic two-dimensional path;
//          a check against the square-code engine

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

enum class Inner { D4, Hex, Tess, Sq2d };

// Logical lattice of a one-mode code in physical units (cell area pi).
struct Lattice2 {
    double b1x, b1y, b2x, b2y;
    double i11, i12, i21, i22;  // inverse of the basis matrix
    Lattice2(double x1, double y1, double x2, double y2) : b1x(x1), b1y(y1), b2x(x2), b2y(y2) {
        const double det = x1 * y2 - x2 * y1;
        i11 = y2 / det;
        i12 = -x2 / det;
        i21 = -y1 / det;
        i22 = x1 / det;
    }
};

inline const Lattice2& hexLattice() {
    static const double a = std::sqrt(2.0 * kPi / std::sqrt(3.0));
    static const Lattice2 L(a, 0.0, 0.5 * a, 0.5 * std::sqrt(3.0) * a);
    return L;
}

inline const Lattice2& squareLattice() {
    static const Lattice2 L(kSqrtPi, 0.0, 0.0, kSqrtPi);
    return L;
}

// One-mode code: closest point by rounding and a search of the neighbours;
// posterior by a direct sum over a window of the lattice.
inline D4Sample sampleLattice2(const Lattice2& L, double ux, double uy, double sigma, bool posterior) {
    D4Sample out;
    const long long n1 = std::llround(L.i11 * ux + L.i12 * uy), n2 = std::llround(L.i21 * ux + L.i22 * uy);
    long long m1 = n1, m2 = n2;
    double best = 1e300, rx = 0.0, ry = 0.0;
    for (int a = -1; a <= 1; ++a)
        for (int b = -1; b <= 1; ++b) {
            const double x = ux - (n1 + a) * L.b1x - (n2 + b) * L.b2x, y = uy - (n1 + a) * L.b1y - (n2 + b) * L.b2y;
            const double dd = x * x + y * y;
            if (dd < best) {
                best = dd;
                m1 = n1 + a;
                m2 = n2 + b;
                rx = x;
                ry = y;
            }
        }
    out.coset = static_cast<int>(m1 & 1LL) | (static_cast<int>(m2 & 1LL) << 1);
    if (posterior) {
        const double inv = 1.0 / (2.0 * sigma * sigma);
        for (int a = -3; a <= 3; ++a)
            for (int b = -3; b <= 3; ++b) {
                const double x = rx + a * L.b1x + b * L.b2x, y = ry + a * L.b1y + b * L.b2y;
                out.w[(a & 1) | ((b & 1) << 1)] += std::exp(-(x * x + y * y) * inv);
            }
    }
    return out;
}

// Tesseract code; u in units of the side of the logical lattice, width s.
inline D4Sample sampleTess(const std::array<double, 4>& u, double s, bool posterior) {
    D4Sample out;
    std::array<long long, 4> n;
    std::array<double, 4> A{}, B{};
    const double inv = 1.0 / (2.0 * s * s);
    for (int i = 0; i < 4; ++i) {
        n[i] = std::llround(u[i]);
        if (!posterior) continue;
        const double r = u[i] - static_cast<double>(n[i]);
        for (int m = -4; m <= 4; ++m) {
            const double x = r + m, e = std::exp(-x * x * inv);
            A[i] += e;
            B[i] += (m & 1) ? -e : e;
        }
    }
    out.coset = static_cast<int>((n[0] + n[1]) & 1LL) | (static_cast<int>((n[2] + n[3]) & 1LL) << 1);
    if (posterior) {
        const double ea = 0.5 * (A[0] * A[1] + B[0] * B[1]), oa = 0.5 * (A[0] * A[1] - B[0] * B[1]);
        const double eb = 0.5 * (A[2] * A[3] + B[2] * B[3]), ob = 0.5 * (A[2] * A[3] - B[2] * B[3]);
        out.w = {ea * eb, oa * eb, ea * ob, oa * ob};
        for (double& x : out.w) x = std::max(x, 0.0);
    }
    return out;
}

const double kTessSide = std::pow(2.0, 0.25) * kSqrtPi;

// gauss has standard deviation sigma / sqrt(2 pi) (the D4 lattice unit).
inline D4Sample sampleInner(Inner inner, std::mt19937_64& rng, std::normal_distribution<double>& gauss, double sigma,
                            bool posterior) {
    switch (inner) {
        case Inner::D4:
            return sampleD4(rng, gauss, sigma / kSqrt2Pi, posterior);
        case Inner::Tess: {
            std::array<double, 4> u;
            for (double& x : u) x = gauss(rng) * kSqrt2Pi / kTessSide;
            return sampleTess(u, sigma / kTessSide, posterior);
        }
        case Inner::Hex:
        case Inner::Sq2d: {
            const double ux = gauss(rng) * kSqrt2Pi, uy = gauss(rng) * kSqrt2Pi;
            return sampleLattice2(inner == Inner::Hex ? hexLattice() : squareLattice(), ux, uy, sigma, posterior);
        }
    }
    return {};
}

// Decode a given shift y (in units of sqrt(2 pi), four components; one-mode
// codes use the first two) with posterior width sigma_post (physical units).
inline D4Sample decodeInner(Inner inner, const std::array<double, 4>& y, double sigma_post, bool posterior) {
    switch (inner) {
        case Inner::D4: {
            D4Sample out;
            std::array<double, 4> r;
            out.coset = closestCoset(y, r);
            if (posterior) cosetWeights(r, sigma_post / kSqrt2Pi, out.w);
            return out;
        }
        case Inner::Tess: {
            std::array<double, 4> u;
            for (int i = 0; i < 4; ++i) u[i] = y[i] * kSqrt2Pi / kTessSide;
            return sampleTess(u, sigma_post / kTessSide, posterior);
        }
        case Inner::Hex:
        case Inner::Sq2d:
            return sampleLattice2(inner == Inner::Hex ? hexLattice() : squareLattice(), y[0] * kSqrt2Pi,
                                  y[1] * kSqrt2Pi, sigma_post, posterior);
    }
    return {};
}

inline int modesOf(Inner inner) { return (inner == Inner::D4 || inner == Inner::Tess) ? 4 : 2; }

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
                    long long shots, int threads, int passes = 3, int order = 0, Inner inner = Inner::D4) {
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
                    const D4Sample smp = sampleInner(inner, rng, gauss, sigma, analog || corr);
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
    // 3. other inner codes: closest point of the hexagonal lattice against a
    //    wide search, calibration of the posteriors, and the square lattice
    //    through the generic path against the exact flip probability
    {
        const Lattice2& H = hexLattice();
        std::normal_distribution<double> g1(0.0, 1.0);
        long long mism = 0;
        for (int t = 0; t < 200000; ++t) {
            const double sg = 0.3 + 0.3 * (t % 3) * 0.5;
            const double ux = sg * g1(rng) * 2.0, uy = sg * g1(rng) * 2.0;
            const D4Sample smp = sampleLattice2(H, ux, uy, sg, false);
            double best = 1e300;
            int cos = 0;
            for (int a = -6; a <= 6; ++a)
                for (int b = -6; b <= 6; ++b) {
                    const double x = ux - a * H.b1x - b * H.b2x, y = uy - a * H.b1y - b * H.b2y;
                    if (x * x + y * y < best) {
                        best = x * x + y * y;
                        cos = (a & 1) | ((b & 1) << 1);
                    }
                }
            if (cos != smp.coset) ++mism;
        }
        std::cout << "hex closest point vs wide search: " << mism << " mismatches\n";
        if (mism) ++bad;
        const std::pair<Inner, const char*> codes[] = {{Inner::Hex, "hex"}, {Inner::Tess, "tess"}, {Inner::Sq2d, "sq2d"}};
        for (const auto& [inner, name] : codes)
            for (double sigma : {0.4, 0.55}) {
                std::normal_distribution<double> gauss(0.0, sigma / kSqrt2Pi);
                const long long N = 2000000;
                std::array<double, 4> mean{};
                std::array<long long, 4> cnt{};
                for (long long t = 0; t < N; ++t) {
                    const D4Sample smp = sampleInner(inner, rng, gauss, sigma, true);
                    const double tw = smp.w[0] + smp.w[1] + smp.w[2] + smp.w[3];
                    for (int i = 0; i < 4; ++i) mean[i] += smp.w[i] / tw;
                    ++cnt[smp.coset];
                }
                double zmax = 0.0;
                for (int i = 1; i < 4; ++i) {
                    const double f = static_cast<double>(cnt[i]) / N, m = mean[i] / N;
                    zmax = std::max(zmax, std::abs((f - m) / std::sqrt(m * (1 - m) / N)));
                }
                const double fx = static_cast<double>(cnt[1] + cnt[3]) / N, fz = static_cast<double>(cnt[2] + cnt[3]) / N;
                std::cout << name << " sigma=" << sigma << ": X flip " << fx << ", Z flip " << fz << ", P(Y) "
                          << static_cast<double>(cnt[3]) / N << ", calibration max |z| " << zmax << "\n";
                if (zmax > 4.0) ++bad;
                if (inner == Inner::Sq2d) {
                    double pe = 0.0;  // P(round(u / sqrt pi) is odd)
                    for (int k = -9; k <= 9; k += 2)
                        pe += 0.5 * (std::erfc((k - 0.5) * kSqrtPi / (sigma * std::sqrt(2.0))) -
                                     std::erfc((k + 0.5) * kSqrtPi / (sigma * std::sqrt(2.0))));
                    const double z = (fx - pe) / std::sqrt(pe * (1 - pe) / N);
                    std::cout << "  exact square flip probability " << pe << ", z=" << z << "\n";
                    if (std::abs(z) > 4.0) ++bad;
                }
            }
    }
    std::cout << (bad ? "D4 SELF-TEST FAILED\n" : "d4 self-test passed\n");
    return bad ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Phenomenological model (--noise=phenomenological with --inner=d4|hex|tess|sq2d)
//
// `rounds` noisy syndrome measurements followed by one perfect one, as in
// gkp_phenom.cpp. Before each of the rounds + 1 measurements every data qubit
// receives a fresh Gaussian shift on each quadrature and an ideal inner-code
// correction, which leaves a logical coset (the data error of that round) and
// a residual (its analog information). Each noisy outcome of an outer check
// flips with probability p_meas = p_square(sigma_meas), the error rate of a
// single-mode square GKP ancilla, without analog information.
// Decoding on the space-time graph: the data edge (layer, qubit) appears in the
// X and in the Z graph and carries one coset, so the conditional reweighting
// of the correlated decoder applies per data edge; time edges are weighted
// with p_meas in both graphs.

class SpaceTimeMatcher {
   public:
    SpaceTimeMatcher(const SectorGraph& g, int rounds)
        : g_(g), n_(static_cast<int>(g.u.size())), m_(g.num_checks), layers_(rounds + 1) {
        for (int q = 0; q < n_; ++q)
            if (!edge_of_.emplace(keyOf(g.u[q], g.v[q]), q).second) throw std::logic_error("parallel edges in sector graph");
    }

    // p: flip probability of every data edge (layer * n + qubit); det: detection
    // events of the shot; wt: weight of a time edge. Returns the data correction
    // and the number of matched time edges.
    void decode(const std::vector<double>& p, const std::vector<uint8_t>& det, double wt, std::vector<uint8_t>& corr,
                int& ntime) {
        syn_ = det;
        corr.assign(static_cast<size_t>(layers_) * n_, 0);
        ntime = 0;
        pm::UserGraph ug(static_cast<size_t>(layers_) * m_, 1);
        const std::vector<size_t> none;
        for (int l = 0; l < layers_; ++l) {
            const int off = l * m_;
            for (int q = 0; q < n_; ++q) {
                const size_t i = static_cast<size_t>(l) * n_ + q;
                double pq = std::clamp(p[i], 1e-12, 1.0 - 1e-12);
                if (pq > 0.5) {
                    corr[i] = 1;
                    pq = 1.0 - pq;
                    syn_[off + g_.u[q]] ^= 1;
                    if (g_.v[q] >= 0) syn_[off + g_.v[q]] ^= 1;
                }
                const double wq = std::log((1.0 - pq) / pq);
                if (g_.v[q] < 0) ug.add_or_merge_boundary_edge(off + g_.u[q], none, wq, -1.0, pm::SMALLEST_WEIGHT);
                else ug.add_or_merge_edge(off + g_.u[q], off + g_.v[q], none, wq, -1.0, pm::SMALLEST_WEIGHT);
            }
        }
        for (int l = 0; l + 1 < layers_; ++l)
            for (int c = 0; c < m_; ++c)
                ug.add_or_merge_edge(l * m_ + c, (l + 1) * m_ + c, none, wt, -1.0, pm::SMALLEST_WEIGHT);
        events_.clear();
        for (size_t i = 0; i < syn_.size(); ++i)
            if (syn_[i]) events_.push_back(static_cast<uint64_t>(i));
        if (!events_.empty()) {
            pm::Mwpm& mwpm = ug.get_mwpm_with_search_graph();
            edges_.clear();
            pm::decode_detection_events_to_edges(mwpm, events_, edges_);
            for (size_t i = 0; i + 1 < edges_.size(); i += 2) {
                long long a = edges_[i], b = edges_[i + 1];
                if (a < 0) std::swap(a, b);
                const int la = static_cast<int>(a / m_), ca = static_cast<int>(a % m_);
                syn_[a] ^= 1;
                if (b < 0) {
                    const auto it = edge_of_.find(keyOf(ca, -1));
                    if (it == edge_of_.end()) throw std::logic_error("matched boundary edge is not a qubit");
                    corr[static_cast<size_t>(la) * n_ + it->second] ^= 1;
                    continue;
                }
                syn_[b] ^= 1;
                const int lb = static_cast<int>(b / m_), cb = static_cast<int>(b % m_);
                if (la == lb) {
                    const auto it = edge_of_.find(keyOf(ca, cb));
                    if (it == edge_of_.end()) throw std::logic_error("matched edge is not a qubit");
                    corr[static_cast<size_t>(la) * n_ + it->second] ^= 1;
                } else {
                    if (ca != cb || std::abs(la - lb) != 1) throw std::logic_error("matched edge is not a time edge");
                    ++ntime;
                }
            }
        }
        for (uint8_t b : syn_)
            if (b) throw std::logic_error("space-time correction leaves a detection event");
    }

   private:
    static std::pair<int, int> keyOf(int a, int b) {
        if (a < 0) std::swap(a, b);
        if (b >= 0 && b < a) std::swap(a, b);
        return {a, b};
    }
    const SectorGraph& g_;
    int n_, m_, layers_;
    std::map<std::pair<int, int>, int> edge_of_;
    std::vector<uint8_t> syn_;
    std::vector<uint64_t> events_;
    std::vector<int64_t> edges_;
};

constexpr int kBlockPhenom = 256;

// Exact per-sector flip probability, where it is known in closed form.
double innerFlipProbability(Inner inner, double sigma) {
    if (inner == Inner::Sq2d) return singleModeLogicalError(sigma);
    if (inner == Inner::Tess) {
        const double q = singleModeLogicalError(sigma * kSqrtPi / kTessSide);
        return 2.0 * q * (1.0 - q);
    }
    throw std::invalid_argument("--decoder=hard with phenomenological noise needs --inner=sq2d|tess");
}

// anc_ratio > 0: noisy inner correction. The inner syndrome of every noisy
// round is read with a Gaussian error eta of width anc_ratio * sigma per
// quadrature; the correction then leaves the logical coset of the closest
// point to the noisy reading and carries the shift -eta into the next round.
// The final (perfect) round reads the inner syndrome without error. The
// decoder uses the posterior with the total variance sigma^2 plus the two
// ancilla variances that enter the reading, and ignores the correlation
// between consecutive rounds.
D4Counts runD4PhenomPoint(const PlanarCode& code, Inner inner, double sigma, double p_meas, int rounds,
                          D4Decoder mode, int passes, int order, uint64_t seed, int d, int point, long long shots,
                          int threads, double anc_ratio = 0.0) {
    const int n = code.n;
    const int layers = rounds + 1;
    const size_t N = static_cast<size_t>(layers) * n;
    const int mx = code.x_errors.num_checks, mz = code.z_errors.num_checks;
    const double pmc = std::clamp(p_meas, 1e-15, 0.5);
    const double wt = std::log((1.0 - pmc) / pmc);
    if (anc_ratio > 0.0 && mode == D4Decoder::Hard)
        throw std::invalid_argument("--anc-ratio needs --decoder=analog|correlated");
    const double p_hard = mode == D4Decoder::Hard ? innerFlipProbability(inner, sigma) : 0.0;
    const bool corr = mode == D4Decoder::Correlated;
    const double sa = anc_ratio * sigma;
    const int nm = modesOf(inner);
    const long long nblocks = (shots + kBlockPhenom - 1) / kBlockPhenom;
    const long long nmine = ownedBlocks(nblocks);
    long long fx = 0, fz = 0, fa = 0;

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp parallel num_threads(threads) reduction(+ : fx, fz, fa)
#endif
    {
        SpaceTimeMatcher stx(code.x_errors, rounds), stz(code.z_errors, rounds);
        std::vector<uint8_t> flipx(N), flipz(N), cx, cz, detx(static_cast<size_t>(layers) * mx),
            detz(static_cast<size_t>(layers) * mz);
        std::vector<double> p(N);
        std::vector<std::array<double, 4>> post(N);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        std::vector<std::array<double, 4>> carry(n);
        std::normal_distribution<double> anc(0.0, sa > 0.0 ? sa / kSqrt2Pi : 1.0);

#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long k = 0; k < nmine; ++k) {
            const long long b = ownedBlock(k);
            std::mt19937_64 rng(blockSeed(seed, d, point, b, 3));
            std::normal_distribution<double> gauss(0.0, sigma / kSqrt2Pi);
            const long long s_end = std::min<long long>(kBlockPhenom, shots - b * kBlockPhenom);
            for (long long sh = 0; sh < s_end; ++sh) {
                std::fill(detx.begin(), detx.end(), 0);
                std::fill(detz.begin(), detz.end(), 0);
                if (sa > 0.0)
                    for (auto& c : carry) c = {0.0, 0.0, 0.0, 0.0};
                for (int l = 0; l < layers; ++l)
                    for (int q = 0; q < n; ++q) {
                        const size_t i = static_cast<size_t>(l) * n + q;
                        D4Sample smp;
                        if (sa <= 0.0) {
                            smp = sampleInner(inner, rng, gauss, sigma, true);
                        } else {
                            const bool noisy = l < rounds;
                            const bool carried = l > 0;
                            std::array<double, 4> y{};
                            for (int j = 0; j < nm; ++j) {
                                const double eta = noisy ? anc(rng) : 0.0;
                                y[j] = carry[q][j] + gauss(rng) + eta;
                                carry[q][j] = -eta;
                            }
                            const double var = sigma * sigma + (noisy ? sa * sa : 0.0) + (carried ? sa * sa : 0.0);
                            smp = decodeInner(inner, y, std::sqrt(var), true);
                        }
                        flipx[i] = (smp.coset & 1) ? 1 : 0;
                        flipz[i] = (smp.coset & 2) ? 1 : 0;
                        post[i] = smp.w;
                        if (flipx[i]) {
                            detx[l * mx + code.x_errors.u[q]] ^= 1;
                            if (code.x_errors.v[q] >= 0) detx[l * mx + code.x_errors.v[q]] ^= 1;
                        }
                        if (flipz[i]) {
                            detz[l * mz + code.z_errors.u[q]] ^= 1;
                            if (code.z_errors.v[q] >= 0) detz[l * mz + code.z_errors.v[q]] ^= 1;
                        }
                    }
                for (int l = 0; l < rounds; ++l) {
                    for (int c = 0; c < mx; ++c)
                        if (unif(rng) < p_meas) {
                            detx[l * mx + c] ^= 1;
                            detx[(l + 1) * mx + c] ^= 1;
                        }
                    for (int c = 0; c < mz; ++c)
                        if (unif(rng) < p_meas) {
                            detz[l * mz + c] ^= 1;
                            detz[(l + 1) * mz + c] ^= 1;
                        }
                }
                bool bad_x = false, bad_z = false;
                int ntx = 0, ntz = 0;
                auto parity = [&](const SectorGraph& g, const std::vector<uint8_t>& flips, const std::vector<uint8_t>& c) {
                    int par = 0;
                    for (int l = 0; l < layers; ++l)
                        for (int q = 0; q < n; ++q) {
                            const size_t i = static_cast<size_t>(l) * n + q;
                            if ((flips[i] ^ c[i]) && g.logical[q]) par ^= 1;
                        }
                    return par != 0;
                };
                // one pass over a sector; cond: condition on the other sector's correction
                auto pass = [&](int sec, bool cond) {
                    const std::vector<uint8_t>& co = sec == 0 ? cz : cx;
                    for (size_t i = 0; i < N; ++i) {
                        const auto& t = post[i];
                        if (mode == D4Decoder::Hard) p[i] = p_hard;
                        else if (!cond) p[i] = std::min(0.5, ratio(t[sec == 0 ? 1 : 2] + t[3], t[0] + t[1] + t[2] + t[3]));
                        else if (sec == 0) p[i] = co[i] ? ratio(t[3], t[2] + t[3]) : ratio(t[1], t[0] + t[1]);
                        else p[i] = co[i] ? ratio(t[3], t[1] + t[3]) : ratio(t[2], t[0] + t[2]);
                    }
                    if (sec == 0) {
                        stx.decode(p, detx, wt, cx, ntx);
                        bad_x = parity(code.x_errors, flipx, cx);
                    } else {
                        stz.decode(p, detz, wt, cz, ntz);
                        bad_z = parity(code.z_errors, flipz, cz);
                    }
                };
                auto run = [&](bool first_z) {
                    int sec = first_z ? 1 : 0;
                    bool have[2] = {false, false};
                    for (int ps = 0; ps < passes; ++ps, sec ^= 1) {
                        pass(sec, have[sec ^ 1]);
                        have[sec] = true;
                    }
                    double score = -wt * (ntx + ntz);
                    for (size_t i = 0; i < N; ++i) {
                        const auto& t = post[i];
                        score += std::log(std::max(t[cx[i] | (cz[i] << 1)], 1e-300) / (t[0] + t[1] + t[2] + t[3]));
                    }
                    return score;
                };
                if (!corr) {
                    pass(0, false);
                    pass(1, false);
                } else if (order != 2) {
                    run(order == 1);
                } else {
                    const double s1 = run(false);
                    const bool bx1 = bad_x, bz1 = bad_z;
                    const double s2 = run(true);
                    if (s1 >= s2) {
                        bad_x = bx1;
                        bad_z = bz1;
                    }
                }
                if (bad_x) ++fx;
                if (bad_z) ++fz;
                if (bad_x || bad_z) ++fa;
            }
        }
    }
    long long tot[3] = {fx, fz, fa};
    sumAcrossRanks(tot, 3);
    D4Counts c;
    c.fail_x = tot[0];
    c.fail_z = tot[1];
    c.fail_any = tot[2];
    return c;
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
    const std::string inner_name = argValue(argc, argv, "inner", "d4");
    Inner inner;
    if (inner_name == "d4") inner = Inner::D4;
    else if (inner_name == "hex") inner = Inner::Hex;
    else if (inner_name == "tess") inner = Inner::Tess;
    else if (inner_name == "sq2d") inner = Inner::Sq2d;
    else throw std::invalid_argument("--inner must be square|d4|hex|tess|sq2d");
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

    if (argValue(argc, argv, "noise", "code_capacity") == "phenomenological") {
        std::vector<double> sm = sigmas;
        const std::string sm_arg = argValue(argc, argv, "sigma-meas", "");
        if (!sm_arg.empty()) sm = parseRange(sm_arg);
        if (sm.size() != sigmas.size()) throw std::invalid_argument("--sigma-meas must pair with --sigma");
        const std::string rounds_arg = argValue(argc, argv, "rounds", "");
        const double anc_ratio = std::stod(argValue(argc, argv, "anc-ratio", "0"));
        if (anc_ratio < 0.0) throw std::invalid_argument("--anc-ratio must be >= 0");
        std::ofstream pcsv(rootPath(out));
        pcsv << "d,sigma,db,decoder,shots,seed,fail_x,fail_z,ler_x,ler_x_lo,ler_x_hi,ler_z,ler_mean,seconds,algo,nonconv,"
                "inner,fail_any,corr_first,noise,sigma_meas,p_meas,rounds,anc_ratio\n";
        pcsv << std::setprecision(10);
        for (int d : ds) {
            const PlanarCode code = buildPlanarCode(d);
            const int rounds = rounds_arg.empty() ? d : std::stoi(rounds_arg);
            for (size_t si = 0; si < sigmas.size(); ++si) {
                const double sigma = sigmas[si], pmv = singleModeLogicalError(sm[si]);
                const auto t0 = std::chrono::steady_clock::now();
                const D4Counts c = runD4PhenomPoint(code, inner, sigma, pmv, rounds, mode, passes,
                                                    first == "x" ? 0 : first == "z" ? 1 : 2, seed, d,
                                                    static_cast<int>(si), shots, threads, anc_ratio);
                const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                double lo, hi;
                wilson(c.fail_x, shots, lo, hi);
                pcsv << d << ',' << sigma << ',' << -10.0 * std::log10(2.0 * sigma * sigma) << ',' << decoder << ','
                     << shots << ',' << seed << ',' << c.fail_x << ',' << c.fail_z << ',' << double(c.fail_x) / shots
                     << ',' << lo << ',' << hi << ',' << double(c.fail_z) / shots << ','
                     << double(c.fail_x + c.fail_z) / (2.0 * shots) << ',' << secs << ",mwpm,0," << inner_name << ','
                     << c.fail_any << ',' << (mode == D4Decoder::Correlated ? first : std::string("-"))
                     << ",phenomenological," << sm[si] << ',' << pmv << ',' << rounds << ',' << anc_ratio << '\n';
                pcsv.flush();
                if (isRoot())
                    std::cerr << inner_name << " phenom d=" << d << " sigma=" << sigma << " LER_X="
                              << double(c.fail_x) / shots << " LER_Z=" << double(c.fail_z) / shots << " (" << secs
                              << " s)\n";
            }
        }
        return 0;
    }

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
            const D4Counts c = runD4Point(code, sigma, mode, seed, d, static_cast<int>(si), shots, threads, passes, first == "x" ? 0 : first == "z" ? 1 : 2, inner);
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double lo, hi;
            wilson(c.fail_x, shots, lo, hi);
            const double dbv = -10.0 * std::log10(2.0 * sigma * sigma);
            csv << d << ',' << sigma << ',' << dbv << ',' << decoder << ',' << shots << ',' << seed << ',' << c.fail_x
                << ',' << c.fail_z << ',' << double(c.fail_x) / shots << ',' << lo << ',' << hi << ','
                << double(c.fail_z) / shots << ',' << double(c.fail_x + c.fail_z) / (2.0 * shots) << ',' << secs
                << ",mwpm,0," << inner_name << ',' << c.fail_any << ',' << (mode == D4Decoder::Correlated ? c.fail_x_pass1 : -1) << ',';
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
    js << "{\n  \"tool\": \"lidmas_gkp\",\n  \"inner\": \"" << inner_name << "\",\n  \"decoder\": \"" << decoder
       << "\",\n  \"algo\": \"mwpm\",\n  \"shots\": " << shots << ",\n  \"seed\": " << seed << ",\n  \"threads\": "
       << threads << ",\n  \"mpi_ranks\": " << mpiSize() << ",\n  \"block_size\": " << kBlockD4
       << ",\n  \"matching\": \"PyMatching sparse blossom (C++)\",\n  \"wall_seconds\": " << total
       << ",\n  \"model\": \"code-capacity surface code with GKP data qubits of the given inner lattice, iid Gaussian shifts on "
          "every quadrature, ideal GKP syndrome\","
       << "\n  \"conventions\": \"hbar=1; stabilizer lattice sqrt(2 pi) D4; s_dB=-10log10(2 sigma^2)\"\n}\n";
    return 0;
}

}  // namespace lidmas_gkp
