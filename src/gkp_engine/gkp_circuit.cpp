// Circuit-level surface-GKP memory (mirrors python/lidmas/gkp_circuit.py).
//
// Model of Noh and Chamberland, Phys. Rev. A 101, 012316 (2020), App. B:
// rotated distance-d surface code with d^2 data GKP modes; every round two
// GKP-stabilizer steps (checkerboard S_q / S_p) and four time steps of SUM and
// inverse-SUM gates for the surface-code syndrome; fresh GKP states carry
// N[sigma_gkp], gates add correlated Gaussian shifts sigma^2 N^{+/-} (Eq. 19),
// idle modes and homodyne measurements add N[sigma]. d noisy rounds and one
// ideal round; exact MWPM on the Z- and X-type space-time graphs; logical
// failure from the parity of the total lattice shift (Eq. B34).
//
// The circuit is written once (runRound) and executed by two backends:
//   * Sampler: draws the Gaussian shifts and applies the GKP rounding;
//   * Covariance: propagates the exact covariance matrix of the linear pass
//     (rounding replaced by the identity), which gives the effective width of
//     every measured quantity exactly. The reference path estimates the same
//     widths from a Monte Carlo calibration pass.
// q and p quadratures never mix, so each backend holds them separately.
//
// Edge weights: log((1-p)/p) (or -log p), p = p[sigma_eff](z) with z the
// measured value modulo sqrt(pi) (analog), or p = p_err(sigma_eff) (hard).
//
// Determinism: blocks of shots with RNGs seeded from (seed, d, point, block);
// results do not depend on the number of threads.

#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>

#ifdef LIDMAS_OPENMP_ENABLED
#include <omp.h>
#endif

#include "gkp_common.h"
#include "gkp_decoders.h"
#include "gkp_mpi.h"

namespace lidmas_gkp {
namespace {

// ---------------------------------------------------------------------------
// Layout (Fig. 3 of Noh and Chamberland; python: RotatedLayout)
// ---------------------------------------------------------------------------
struct Layout {
    int d = 0, n = 0, m = 0;
    std::vector<int> z_steps, x_steps;  // [4][m], data index or -1
    std::vector<uint8_t> step1_q;       // data measuring S_q in GKP step 1
    std::vector<std::vector<int>> z_of_data, x_of_data;  // checks containing each data mode

    int zs(int t, int c) const { return z_steps[t * m + c]; }
    int xs(int t, int c) const { return x_steps[t * m + c]; }
};

Layout buildLayout(int d, const std::string& order) {
    if (d < 3 || d % 2 == 0) throw std::invalid_argument("circuit_level: d must be odd and >= 3");
    if (order != "br_tl" && order != "tl_br") throw std::invalid_argument("--order must be br_tl|tl_br");
    Layout L;
    L.d = d;
    L.n = d * d;
    auto idx = [d](int i, int j) { return (0 <= i && i < d && 0 <= j && j < d) ? i * d + j : -1; };
    struct Corners { int TL, TR, BL, BR; };
    std::vector<Corners> zs, xs;
    for (int a = -1; a < d; ++a)
        for (int b = -1; b < d; ++b) {
            Corners c{idx(a, b), idx(a, b + 1), idx(a + 1, b), idx(a + 1, b + 1)};
            const int present = (c.TL >= 0) + (c.TR >= 0) + (c.BL >= 0) + (c.BR >= 0);
            if (present < 2) continue;
            const bool ztype = ((a + b) % 2 + 2) % 2 != 0;
            const bool bulk = 0 <= a && a <= d - 2 && 0 <= b && b <= d - 2;
            if (!bulk) {
                if (ztype && !((b == -1 || b == d - 1) && 0 <= a && a <= d - 2)) continue;
                if (!ztype && !((a == -1 || a == d - 1) && 0 <= b && b <= d - 2)) continue;
            }
            (ztype ? zs : xs).push_back(c);
        }
    if (zs.size() != xs.size() || static_cast<int>(zs.size()) != (L.n - 1) / 2)
        throw std::logic_error("rotated layout: unexpected number of checks");
    L.m = static_cast<int>(zs.size());
    const bool tl_br = order == "tl_br";
    // Z-type: TR, b, c, BL; X-type: TR, c, b, BL; (b, c) = (TL, BR) for tl_br, (BR, TL) for br_tl.
    auto pick = [](const Corners& c, int which) {
        switch (which) {
            case 0: return c.TL;
            case 1: return c.TR;
            case 2: return c.BL;
            default: return c.BR;
        }
    };
    const int bpos = tl_br ? 0 : 3, cpos = tl_br ? 3 : 0;
    const int zorder[4] = {1, bpos, cpos, 2};
    const int xorder[4] = {1, cpos, bpos, 2};
    L.z_steps.resize(4 * L.m);
    L.x_steps.resize(4 * L.m);
    for (int t = 0; t < 4; ++t)
        for (int c = 0; c < L.m; ++c) {
            L.z_steps[t * L.m + c] = pick(zs[c], zorder[t]);
            L.x_steps[t * L.m + c] = pick(xs[c], xorder[t]);
        }
    L.z_of_data.assign(L.n, {});
    L.x_of_data.assign(L.n, {});
    for (int c = 0; c < L.m; ++c)
        for (int t = 0; t < 4; ++t) {
            if (L.zs(t, c) >= 0) L.z_of_data[L.zs(t, c)].push_back(c);
            if (L.xs(t, c) >= 0) L.x_of_data[L.xs(t, c)].push_back(c);
        }
    for (int k = 0; k < L.n; ++k) {
        std::sort(L.z_of_data[k].begin(), L.z_of_data[k].end());
        std::sort(L.x_of_data[k].begin(), L.x_of_data[k].end());
        if (L.z_of_data[k].empty() || L.z_of_data[k].size() > 2 || L.x_of_data[k].empty() ||
            L.x_of_data[k].size() > 2)
            throw std::logic_error("rotated layout: data mode in 0 or >2 checks of one type");
    }
    for (int t = 0; t < 4; ++t) {
        std::vector<uint8_t> used(L.n, 0);
        for (int c = 0; c < L.m; ++c)
            for (int k : {L.zs(t, c), L.xs(t, c)})
                if (k >= 0) {
                    if (used[k]) throw std::logic_error("data mode used twice in one time step");
                    used[k] = 1;
                }
    }
    L.step1_q.resize(L.n);
    for (int k = 0; k < L.n; ++k) L.step1_q[k] = (k % 2) == 0;
    return L;
}

// ---------------------------------------------------------------------------
// Gate-noise covariances (units of sigma^2), Eq. (19); pairs (data, ancilla).
// ---------------------------------------------------------------------------
struct Cov2 {
    double a, b, c;  // [[a, b], [b, c]]
    double l00, l10, l11;
    constexpr Cov2(double a_, double b_, double c_) : a(a_), b(b_), c(c_), l00(0), l10(0), l11(0) {}
};
Cov2 chol(Cov2 x) {
    x.l00 = std::sqrt(x.a);
    x.l10 = x.b / x.l00;
    x.l11 = std::sqrt(x.c - x.l10 * x.l10);
    return x;
}
const Cov2 kSumQ = chol({1.0, 0.5, 4.0 / 3.0});
const Cov2 kSumP = chol({4.0 / 3.0, -0.5, 1.0});
const Cov2 kISumQ = chol({4.0 / 3.0, -0.5, 1.0});
const Cov2 kISumP = chol({1.0, 0.5, 4.0 / 3.0});
const Cov2 kXSumQ = chol({4.0 / 3.0, 0.5, 1.0});
const Cov2 kXSumP = chol({1.0, -0.5, 4.0 / 3.0});

enum Quad { Q = 0, P = 1 };

// Per-round record of measured quantities (values, or variances in the covariance pass).
struct Record {
    int rounds = 0, n = 0, m = 0;
    std::vector<double> data_q, data_p;  // [rounds][n]
    std::vector<double> syn_z, syn_x;    // [rounds][m]
    std::vector<double> final_q, final_p;
    void init(int r, int n_, int m_) {
        rounds = r;
        n = n_;
        m = m_;
        data_q.assign(static_cast<size_t>(r) * n, 0.0);
        data_p.assign(static_cast<size_t>(r) * n, 0.0);
        syn_z.assign(static_cast<size_t>(r) * m, 0.0);
        syn_x.assign(static_cast<size_t>(r) * m, 0.0);
        final_q.assign(n, 0.0);
        final_p.assign(n, 0.0);
    }
};

inline double roundResidual(double z, double s) { return z - s * std::floor(z / s + 0.5); }

class Sampler {
   public:
    explicit Sampler(int vars) {
        v_[0].assign(vars, 0.0);
        v_[1].assign(vars, 0.0);
    }
    void reseed(uint64_t s) { rng_.seed(s); }
    void reset() {
        std::fill(v_[0].begin(), v_[0].end(), 0.0);
        std::fill(v_[1].begin(), v_[1].end(), 0.0);
    }
    void prep(Quad x, int i, double s) { v_[x][i] = s > 0 ? s * gauss() : 0.0; }
    void noise(Quad x, int i, double s) {
        if (s > 0) v_[x][i] += s * gauss();
    }
    void noise2(Quad x, int i, int j, const Cov2& c, double s) {
        if (s <= 0) return;
        const double z1 = gauss(), z2 = gauss();
        v_[x][i] += s * c.l00 * z1;
        v_[x][j] += s * (c.l10 * z1 + c.l11 * z2);
    }
    void add(Quad x, int i, int j, double coef) { v_[x][i] += coef * v_[x][j]; }
    double value(Quad x, int i) const { return v_[x][i]; }
    void correct(Quad x, int i, int j) { v_[x][i] -= roundResidual(v_[x][j], kSqrtPi); }

   private:
    double gauss() { return n01_(rng_); }
    std::vector<double> v_[2];
    std::mt19937_64 rng_;
    std::normal_distribution<double> n01_{0.0, 1.0};
};

class Covariance {
   public:
    explicit Covariance(int vars) : V_(vars) {
        c_[0].assign(static_cast<size_t>(vars) * vars, 0.0);
        c_[1].assign(static_cast<size_t>(vars) * vars, 0.0);
    }
    void prep(Quad x, int i, double s) {
        double* C = c_[x].data();
        for (int k = 0; k < V_; ++k) {
            C[static_cast<size_t>(i) * V_ + k] = 0.0;
            C[static_cast<size_t>(k) * V_ + i] = 0.0;
        }
        C[static_cast<size_t>(i) * V_ + i] = s * s;
    }
    void noise(Quad x, int i, double s) { c_[x][static_cast<size_t>(i) * V_ + i] += s * s; }
    void noise2(Quad x, int i, int j, const Cov2& c, double s) {
        const double s2 = s * s;
        double* C = c_[x].data();
        C[static_cast<size_t>(i) * V_ + i] += s2 * c.a;
        C[static_cast<size_t>(j) * V_ + j] += s2 * c.c;
        C[static_cast<size_t>(i) * V_ + j] += s2 * c.b;
        C[static_cast<size_t>(j) * V_ + i] += s2 * c.b;
    }
    // x_i += coef * x_j
    void add(Quad x, int i, int j, double coef) {
        double* C = c_[x].data();
        double* ri = C + static_cast<size_t>(i) * V_;
        const double* rj = C + static_cast<size_t>(j) * V_;
        for (int k = 0; k < V_; ++k) ri[k] += coef * rj[k];
        for (int k = 0; k < V_; ++k) C[static_cast<size_t>(k) * V_ + i] += coef * C[static_cast<size_t>(k) * V_ + j];
    }
    double value(Quad x, int i) const { return c_[x][static_cast<size_t>(i) * V_ + i]; }
    void correct(Quad x, int i, int j) { add(x, i, j, -1.0); }

   private:
    int V_;
    std::vector<double> c_[2];
};

// Variable indices: data D[0, n), GKP ancilla A[n, 2n), Z-syndrome [2n, 2n+m), X-syndrome [2n+m, 2n+2m).
template <class B>
void runRound(const Layout& L, B& b, int r, double sg, double sc, Record& rec, std::vector<uint8_t>& touched) {
    const int n = L.n, m = L.m;
    auto D = [](int k) { return k; };
    auto A = [n](int k) { return n + k; };
    auto Z = [n](int c) { return 2 * n + c; };
    auto X = [n, m](int c) { return 2 * n + m + c; };
    // --- GKP-stabilizer steps 1 and 2 (Eqs. B2-B7) ---------------------------
    for (int step = 0; step < 2; ++step) {
        for (int k = 0; k < n; ++k) {
            const bool qm = (step == 0) == (L.step1_q[k] != 0);
            b.noise(Q, D(k), sc);
            b.noise(P, D(k), sc);
            b.prep(Q, A(k), sg);
            b.prep(P, A(k), sg);
            if (qm) {  // S_q: SUM D->A
                b.add(Q, A(k), D(k), 1.0);
                b.add(P, D(k), A(k), -1.0);
                b.noise2(Q, D(k), A(k), kSumQ, sc);
                b.noise2(P, D(k), A(k), kSumP, sc);
            } else {  // S_p: SUM^dag A->D
                b.add(Q, D(k), A(k), -1.0);
                b.add(P, A(k), D(k), 1.0);
                b.noise2(Q, D(k), A(k), kISumQ, sc);
                b.noise2(P, D(k), A(k), kISumP, sc);
            }
            b.noise(Q, D(k), sc);
            b.noise(P, D(k), sc);
            b.noise(Q, A(k), sc);
            b.noise(P, A(k), sc);
            if (qm) {
                rec.data_q[static_cast<size_t>(r) * n + k] = b.value(Q, A(k));
                b.correct(Q, D(k), A(k));
            } else {
                rec.data_p[static_cast<size_t>(r) * n + k] = b.value(P, A(k));
                b.correct(P, D(k), A(k));
            }
        }
    }
    // --- surface-code syndrome extraction, steps 3-6 (Eqs. B11-B19) ----------
    for (int k = 0; k < n; ++k) {
        b.noise(Q, D(k), sc);
        b.noise(P, D(k), sc);
    }
    for (int c = 0; c < m; ++c) {
        b.prep(Q, Z(c), sg);
        b.prep(P, Z(c), sg);
        b.prep(Q, X(c), sg);
        b.prep(P, X(c), sg);
    }
    for (int t = 0; t < 4; ++t) {
        std::fill(touched.begin(), touched.end(), 0);
        for (int c = 0; c < m; ++c) {
            const int k = L.zs(t, c);
            if (k >= 0) {  // SUM D->Z
                touched[k] = 1;
                b.add(Q, Z(c), D(k), 1.0);
                b.add(P, D(k), Z(c), -1.0);
                b.noise2(Q, D(k), Z(c), kSumQ, sc);
                b.noise2(P, D(k), Z(c), kSumP, sc);
            } else {
                b.noise(Q, Z(c), sc);
                b.noise(P, Z(c), sc);
            }
        }
        for (int c = 0; c < m; ++c) {
            const int k = L.xs(t, c);
            if (k >= 0) {
                touched[k] = 1;
                if (t == 0 || t == 3) {  // SUM X->D
                    b.add(Q, D(k), X(c), 1.0);
                    b.add(P, X(c), D(k), -1.0);
                    b.noise2(Q, D(k), X(c), kXSumQ, sc);
                    b.noise2(P, D(k), X(c), kXSumP, sc);
                } else {  // SUM^dag X->D
                    b.add(Q, D(k), X(c), -1.0);
                    b.add(P, X(c), D(k), 1.0);
                    b.noise2(Q, D(k), X(c), kISumQ, sc);
                    b.noise2(P, D(k), X(c), kISumP, sc);
                }
            } else {
                b.noise(Q, X(c), sc);
                b.noise(P, X(c), sc);
            }
        }
        for (int k = 0; k < n; ++k)
            if (!touched[k]) {
                b.noise(Q, D(k), sc);
                b.noise(P, D(k), sc);
            }
    }
    for (int k = 0; k < n; ++k) {
        b.noise(Q, D(k), sc);
        b.noise(P, D(k), sc);
    }
    for (int c = 0; c < m; ++c) {
        b.noise(Q, Z(c), sc);
        b.noise(P, Z(c), sc);
        b.noise(Q, X(c), sc);
        b.noise(P, X(c), sc);
    }
    for (int c = 0; c < m; ++c) {
        rec.syn_z[static_cast<size_t>(r) * m + c] = b.value(Q, Z(c));
        rec.syn_x[static_cast<size_t>(r) * m + c] = b.value(P, X(c));
    }
}

template <class B>
void runMemory(const Layout& L, B& b, double sg, double sc, Record& rec, std::vector<uint8_t>& touched) {
    const int rounds = L.d + 1;
    for (int r = 0; r < rounds; ++r) {
        const bool noisy = r < L.d;
        runRound(L, b, r, noisy ? sg : 0.0, noisy ? sc : 0.0, rec, touched);
    }
    for (int k = 0; k < L.n; ++k) {
        rec.final_q[k] = b.value(Q, k);
        rec.final_p[k] = b.value(P, k);
    }
}

// Exact effective widths (standard deviations) of all measured quantities.
Record exactWidths(const Layout& L, double sg, double sc) {
    Covariance cov(2 * L.n + 2 * L.m);
    Record rec;
    rec.init(L.d + 1, L.n, L.m);
    std::vector<uint8_t> touched(L.n);
    runMemory(L, cov, sg, sc, rec, touched);
    for (auto* v : {&rec.data_q, &rec.data_p, &rec.syn_z, &rec.syn_x, &rec.final_q, &rec.final_p})
        for (double& x : *v) x = std::sqrt(std::max(x, 0.0));
    return rec;
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------
enum class Weights { LLR, NEGLOG };

double flipProb4(double z, double s) {
    // p[s](z) of Eq. (11), |m| <= 4, normalised at the largest term (python: _flip_prob).
    double lw[9];
    double mx = -std::numeric_limits<double>::infinity();
    const double inv = 1.0 / (2.0 * s * s);
    for (int i = 0; i < 9; ++i) {
        const double x = z + (i - 4) * kSqrtPi;
        lw[i] = -x * x * inv;
        mx = std::max(mx, lw[i]);
    }
    double num = 0.0, den = 0.0;
    for (int i = 0; i < 9; ++i) {
        const double w = std::exp(lw[i] - mx);
        den += w;
        if ((i - 4) & 1) num += w;
    }
    return num / den;
}

double edgeWeight(double p, Weights kind) {
    p = std::clamp(p, 1e-15, 0.5);
    return kind == Weights::NEGLOG ? -std::log(p) : std::log((1.0 - p) / p);
}

bool syndromeBit(double x) { return std::abs(roundResidual(x, 2.0 * kSqrtPi)) > kSqrtPi / 2.0; }

// One sector: Z-type checks decode q shifts (data_q, syn_z), X-type checks p shifts (data_p, syn_x).
struct SectorSpec {
    const std::vector<std::vector<int>>* checks_of_data;
    const std::vector<double>* w_data;  // effective widths [rounds][n]
    const std::vector<double>* w_syn;   // [rounds][m]
};

EdgeList spaceTimeGraph(const std::vector<std::vector<int>>& cod, int n, int m, int rounds) {
    EdgeList e;
    e.num_nodes = rounds * m;
    for (int r = 0; r < rounds; ++r)
        for (int k = 0; k < n; ++k) {
            const auto& c = cod[k];
            e.add(r * m + c[0], c.size() == 2 ? r * m + c[1] : -1, true);
        }
    for (int r = 0; r + 1 < rounds; ++r)
        for (int c = 0; c < m; ++c) e.add(r * m + c, (r + 1) * m + c, false);
    return e;
}

class SectorDecoder {
   public:
    SectorDecoder(const EdgeList& el, int n, int m, int rounds, const std::vector<double>& w_data,
                  const std::vector<double>& w_syn, bool analog, Weights kind, Algo algo = Algo::MWPM,
                  int bp_iters = 30)
        : n_(n), m_(m), rounds_(rounds), analog_(analog), kind_(kind), w_(el.size()) {
        if (kind == Weights::NEGLOG && (algo == Algo::BP || algo == Algo::BPM))
            throw std::invalid_argument("belief propagation needs --weights=llr");
        sd_.resize(static_cast<size_t>(rounds) * n);
        ss_.resize(static_cast<size_t>(rounds - 1) * m);
        for (size_t i = 0; i < sd_.size(); ++i) sd_[i] = std::max(w_data[i], 1e-9);
        for (size_t i = 0; i < ss_.size(); ++i) ss_[i] = std::max(w_syn[i], 1e-9);
        if (!analog) {
            for (size_t i = 0; i < sd_.size(); ++i) w_[i] = edgeWeight(singleModeLogicalError(sd_[i]), kind);
            for (size_t i = 0; i < ss_.size(); ++i)
                w_[sd_.size() + i] = edgeWeight(singleModeLogicalError(ss_[i]), kind);
        } else {
            std::fill(w_.begin(), w_.end(), 1.0);
        }
        dec_ = std::make_unique<GraphDecoder>(el, algo, w_, analog, bp_iters);
        bits_.resize(static_cast<size_t>(rounds) * m);
    }

    // Returns 1 on a logical failure.
    int decode(const std::vector<double>& data, const std::vector<double>& syn, const std::vector<double>& fin) {
        long long total = 0;
        for (int k = 0; k < n_; ++k) total += static_cast<long long>(std::nearbyint(fin[k] / kSqrtPi));
        const int actual = static_cast<int>(((total % 2) + 2) % 2);
        for (size_t i = 0; i < bits_.size(); ++i) bits_[i] = syndromeBit(syn[i]);
        events_.clear();
        for (int r = 0; r < rounds_; ++r)
            for (int c = 0; c < m_; ++c) {
                const size_t i = static_cast<size_t>(r) * m_ + c;
                const uint8_t det = r == 0 ? bits_[i] : (bits_[i] ^ bits_[i - m_]);
                if (det) events_.push_back(i);
            }
        if (events_.empty()) return actual;
        if (analog_) {
            for (size_t i = 0; i < sd_.size(); ++i)
                w_[i] = edgeWeight(flipProb4(roundResidual(data[i], kSqrtPi), sd_[i]), kind_);
            for (size_t i = 0; i < ss_.size(); ++i)
                w_[sd_.size() + i] = edgeWeight(flipProb4(roundResidual(syn[i], kSqrtPi), ss_[i]), kind_);
            dec_->setWeights(w_);
        }
        return dec_->decode(events_) ^ actual;
    }

    long long nonConverged() const { return dec_->nonConverged(); }

   private:
    int n_, m_, rounds_;
    bool analog_;
    Weights kind_;
    std::vector<double> sd_, ss_, w_;
    std::unique_ptr<GraphDecoder> dec_;
    std::vector<uint8_t> bits_;
    std::vector<uint64_t> events_;
};

struct PointCounts {
    long long fx = 0, fz = 0, nonconv = 0;
};

PointCounts runPoint(const Layout& L, const Record& widths, double sg, double sc, bool analog, Weights kind,
                     Algo algo, int bp_iters, uint64_t seed, int point, long long shots, int block, int threads) {
    const int rounds = L.d + 1;
    const EdgeList gz = spaceTimeGraph(L.z_of_data, L.n, L.m, rounds);
    const EdgeList gx = spaceTimeGraph(L.x_of_data, L.n, L.m, rounds);
    const long long nblocks = (shots + block - 1) / block;
    const long long nmine = ownedBlocks(nblocks);
    long long fx = 0, fz = 0, nonconv = 0;
#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp parallel num_threads(threads) reduction(+ : fx, fz, nonconv)
#endif
    {
        SectorDecoder dz(gz, L.n, L.m, rounds, widths.data_q, widths.syn_z, analog, kind, algo, bp_iters);
        SectorDecoder dx(gx, L.n, L.m, rounds, widths.data_p, widths.syn_x, analog, kind, algo, bp_iters);
        Sampler smp(2 * L.n + 2 * L.m);
        Record rec;
        rec.init(rounds, L.n, L.m);
        std::vector<uint8_t> touched(L.n);
#ifdef LIDMAS_OPENMP_ENABLED
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long k = 0; k < nmine; ++k) {
            const long long bl = ownedBlock(k);
            smp.reseed(blockSeed(seed, L.d, point, bl, 0));
            const long long s_end = std::min<long long>(block, shots - bl * block);
            for (long long s = 0; s < s_end; ++s) {
                smp.reset();
                runMemory(L, smp, sg, sc, rec, touched);
                fx += dz.decode(rec.data_q, rec.syn_z, rec.final_q);
                fz += dx.decode(rec.data_p, rec.syn_x, rec.final_p);
            }
        }
        nonconv += dz.nonConverged() + dx.nonConverged();
    }
    long long tot[3] = {fx, fz, nonconv};
    sumAcrossRanks(tot, 3);
    return {tot[0], tot[1], tot[2]};
}

// ---------------------------------------------------------------------------
// --check-decode: decode measurement records written by the reference path
// (tests/test_gkp_circuit_cpp.py) and print the failure flag of every shot.
// Format (whitespace separated): d sector(z|x) decoder(analog|hard) weights(llr|neglog) shots,
// widths of the data measurements [rounds][n], widths of the syndrome
// measurements [rounds][m], then per shot data [rounds][n], syndrome
// [rounds][m], final data positions [n].
// ---------------------------------------------------------------------------
int checkDecode(const std::string& in, const std::string& out) {
    std::ifstream is(in);
    if (!is) throw std::runtime_error("cannot read " + in);
    int d;
    long long shots;
    std::string sector, decoder, weights;
    is >> d >> sector >> decoder >> weights >> shots;
    const Layout L = buildLayout(d, "br_tl");
    const int rounds = d + 1;
    auto readv = [&](size_t len) {
        std::vector<double> v(len);
        for (double& x : v)
            if (!(is >> x)) throw std::runtime_error("truncated check-decode input");
        return v;
    };
    const auto wd = readv(static_cast<size_t>(rounds) * L.n);
    const auto ws = readv(static_cast<size_t>(rounds) * L.m);
    const EdgeList el = spaceTimeGraph(sector == "z" ? L.z_of_data : L.x_of_data, L.n, L.m, rounds);
    SectorDecoder dec(el, L.n, L.m, rounds, wd, ws, decoder == "analog",
                      weights == "neglog" ? Weights::NEGLOG : Weights::LLR);
    std::ofstream os(out);
    for (long long s = 0; s < shots; ++s) {
        const auto data = readv(static_cast<size_t>(rounds) * L.n);
        const auto syn = readv(static_cast<size_t>(rounds) * L.m);
        const auto fin = readv(L.n);
        os << dec.decode(data, syn, fin) << '\n';
    }
    return 0;
}

void writeWidths(const std::string& path, const Layout& L, const Record& w, double sg, double sc) {
    std::ofstream os(path);
    os << std::setprecision(17) << "d,sigma_gkp,sigma,kind,round,index,width\n";
    const int rounds = L.d + 1;
    auto dump = [&](const char* kind, const std::vector<double>& v, int per) {
        for (int r = 0; r < rounds; ++r)
            for (int i = 0; i < per; ++i)
                os << L.d << ',' << sg << ',' << sc << ',' << kind << ',' << r << ',' << i << ','
                   << v[static_cast<size_t>(r) * per + i] << '\n';
    };
    dump("data_q", w.data_q, L.n);
    dump("data_p", w.data_p, L.n);
    dump("syn_z", w.syn_z, L.m);
    dump("syn_x", w.syn_x, L.m);
}

}  // namespace

int runCircuitLevel(int argc, char** argv) {
    const std::string check = argValue(argc, argv, "check-decode", "");
    const std::string out = argValue(argc, argv, "out", "");
    if (out.empty()) throw std::invalid_argument("--out is required");
    if (!check.empty()) return isRoot() ? checkDecode(check, out) : 0;

    std::vector<int> ds;
    for (double x : parseRange(argValue(argc, argv, "d", "5,7,9"))) ds.push_back(static_cast<int>(x));
    const std::vector<double> sgs = parseRange(argValue(argc, argv, "sigma-gkp", "0.18"));
    const std::string sc_arg = argValue(argc, argv, "sigma", "0");
    std::vector<double> scs;
    if (sc_arg == "same") {
        scs = sgs;
    } else {
        scs = parseRange(sc_arg);
        if (scs.size() == 1) scs.assign(sgs.size(), scs[0]);
        if (scs.size() != sgs.size())
            throw std::invalid_argument("--sigma must have one value or as many as --sigma-gkp");
    }
    const long long shots = std::stoll(argValue(argc, argv, "shots", "10000"));
    const std::string decoder = argValue(argc, argv, "decoder", "analog");
    if (decoder != "hard" && decoder != "analog") throw std::invalid_argument("decoder must be hard|analog");
    const std::string wname = argValue(argc, argv, "weights", "llr");
    if (wname != "llr" && wname != "neglog") throw std::invalid_argument("weights must be llr|neglog");
    const std::string order = argValue(argc, argv, "order", "br_tl");
    const uint64_t seed = std::stoull(argValue(argc, argv, "seed", "1"));
    const int block = std::stoi(argValue(argc, argv, "block", "256"));
    if (block < 1) throw std::invalid_argument("--block must be positive");
    int threads = std::stoi(argValue(argc, argv, "threads", "1"));
#ifndef LIDMAS_OPENMP_ENABLED
    threads = 1;
#endif
    const std::string widths_out = argValue(argc, argv, "widths-out", "");
    const Weights kind = wname == "neglog" ? Weights::NEGLOG : Weights::LLR;
    const Algo algo = parseAlgo(argValue(argc, argv, "algo", "mwpm"));
    const int bp_iters = std::stoi(argValue(argc, argv, "bp-iters", "30"));

    std::ofstream csv(rootPath(out));
    csv << "d,sigma_gkp,sigma,db_gkp,decoder,shots,seed,fail_x,fail_z,ler_mean,ler_lo,ler_hi,cpu_seconds,"
           "seconds,algo,nonconv\n";
    csv << std::setprecision(10);
    const auto t_all = std::chrono::steady_clock::now();
    for (int d : ds) {
        const Layout L = buildLayout(d, order);
        for (size_t i = 0; i < sgs.size(); ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            const std::clock_t c0 = std::clock();
            const Record widths = exactWidths(L, sgs[i], scs[i]);
            if (!widths_out.empty() && isRoot()) {
                const std::string base = widths_out.substr(0, widths_out.find_last_of('.'));
                writeWidths(base + "-d" + std::to_string(d) + "-p" + std::to_string(i) + ".csv", L, widths, sgs[i],
                            scs[i]);
            }
            const PointCounts pc = shots > 0 ? runPoint(L, widths, sgs[i], scs[i], decoder == "analog", kind, algo, bp_iters, seed,
                                                        static_cast<int>(i), shots, block, threads)
                                             : PointCounts{};
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double cpu = static_cast<double>(std::clock() - c0) / CLOCKS_PER_SEC;
            const long long k = pc.fx + pc.fz;
            double lo = 0, hi = 0;
            if (shots > 0) wilson(k, 2 * shots, lo, hi);
            const double dbv = -10.0 * std::log10(2.0 * sgs[i] * sgs[i]);
            csv << d << ',' << sgs[i] << ',' << scs[i] << ',' << dbv << ',' << decoder << ',' << shots << ',' << seed
                << ',' << pc.fx << ',' << pc.fz << ',' << (shots > 0 ? double(k) / (2.0 * shots) : 0.0) << ','
                << lo << ',' << hi << ',' << cpu << ',' << secs << ',' << algoName(algo) << ',' << pc.nonconv << '\n';
            csv.flush();
            if (isRoot()) std::cerr << "d=" << d << " sigma_gkp=" << sgs[i] << " sigma=" << scs[i] << " fail_x=" << pc.fx
                      << " fail_z=" << pc.fz << " (" << secs << " s)\n";
        }
    }
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::ofstream js(rootPath(out.substr(0, out.find_last_of('.')) + ".json"));
    js << "{\n  \"tool\": \"lidmas_gkp\",\n  \"noise\": \"circuit_level\",\n"
       << "  \"model\": \"circuit-level surface-GKP (Noh & Chamberland 2020, App. B)\",\n"
       << "  \"decoder\": \"" << decoder << "\",\n  \"algo\": \"" << algoName(algo)
       << "\",\n  \"bp_iters\": " << bp_iters << ",\n  \"weights\": \""
       << (kind == Weights::LLR ? "log((1-p)/p)" : "-log p") << ", exact widths from covariance propagation\",\n"
       << "  \"order\": \"" << order << "\",\n  \"shots\": " << shots << ",\n  \"seed\": " << seed
       << ",\n  \"threads\": " << threads << ",\n  \"mpi_ranks\": " << mpiSize()
       << ",\n  \"block_size\": " << block
       << ",\n  \"matching\": \"PyMatching sparse blossom (C++)\",\n  \"wall_seconds\": " << total
       << ",\n  \"conventions\": \"vacuum variance 1/2; s_dB=-10log10(2 sigma_gkp^2)\"\n}\n";
    return 0;
}

}  // namespace lidmas_gkp
