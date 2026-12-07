// Graph decoders of the lidmas_gkp engine, all on the same sector graphs
// (EdgeList: code-capacity sector graphs and space-time graphs alike).
//
//   mwpm  exact minimum-weight perfect matching (PyMatching sparse blossom)
//   uf    weighted union-find (Delfosse & Nickerson 2021; weighted growth as
//         in Huang, Newman & Brown 2020): clusters grow continuously along
//         edges of length w_e, odd clusters only, then a spanning forest of
//         every cluster is peeled
//   bp    sum-product belief propagation, flooding schedule, on the Tanner
//         graph whose checks are the detectors and whose variables are the
//         edges; the correction is the hard decision of the posteriors
//   bpm   belief-matching (Higgott et al., PRX 13, 031007, 2023): matching on
//         the BP posterior log-likelihood ratios
//
// Every decoder takes edge weights w_e = log((1-p_e)/p_e) (one per raw edge)
// and the list of detection events, and returns the predicted flip of
// observable 0.
#pragma once

#include <memory>

#include "gkp_common.h"

namespace lidmas_gkp {

enum class Algo { MWPM, UF, BP, BPM };

inline Algo parseAlgo(const std::string& s) {
    if (s == "mwpm") return Algo::MWPM;
    if (s == "uf") return Algo::UF;
    if (s == "bp") return Algo::BP;
    if (s == "bpm") return Algo::BPM;
    throw std::invalid_argument("--algo must be mwpm|uf|bp|bpm");
}

inline const char* algoName(Algo a) {
    switch (a) {
        case Algo::MWPM: return "mwpm";
        case Algo::UF: return "uf";
        case Algo::BP: return "bp";
        case Algo::BPM: return "bpm";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// Weighted union-find
// ---------------------------------------------------------------------------
class UnionFindDecoder {
   public:
    explicit UnionFindDecoder(const EdgeList& g) : nv_(g.num_nodes + 1), bnd_(g.num_nodes) {
        // merge parallel edges; each merged edge keeps the smallest weight
        // (and the observable of that raw edge), as the matching graph does
        std::vector<std::pair<std::pair<int, int>, size_t>> keyed;
        for (size_t e = 0; e < g.size(); ++e) {
            int a = g.u[e], b = g.v[e] < 0 ? bnd_ : g.v[e];
            if (b < a) std::swap(a, b);
            keyed.push_back({{a, b}, e});
        }
        std::sort(keyed.begin(), keyed.end());
        raw_of_.clear();
        for (size_t i = 0; i < keyed.size(); ++i) {
            if (i == 0 || keyed[i].first != keyed[i - 1].first) {
                ea_.push_back(keyed[i].first.first);
                eb_.push_back(keyed[i].first.second);
                raw_of_.emplace_back();
            }
            raw_of_.back().push_back(keyed[i].second);
        }
        const size_t ne = ea_.size();
        obs_raw_ = g.obs;
        obs_.assign(ne, 0);
        len_.assign(ne, 1.0);
        adj_start_.assign(nv_ + 1, 0);
        for (size_t e = 0; e < ne; ++e) {
            ++adj_start_[ea_[e] + 1];
            ++adj_start_[eb_[e] + 1];
        }
        for (int v = 0; v < nv_; ++v) adj_start_[v + 1] += adj_start_[v];
        adj_.resize(adj_start_[nv_]);
        std::vector<int> fill(adj_start_.begin(), adj_start_.end() - 1);
        for (size_t e = 0; e < ne; ++e) {
            adj_[fill[ea_[e]]++] = static_cast<int>(e);
            adj_[fill[eb_[e]]++] = static_cast<int>(e);
        }
        parent_.assign(nv_, -1);
        odd_.assign(nv_, 0);
        bflag_.assign(nv_, 0);
        defect_.assign(nv_, 0);
        next_.assign(nv_, -1);
        tail_.assign(nv_, -1);
        support_.assign(ne, 0.0);
        grown_.assign(ne, 0);
        rate_.assign(ne, 0);
        visited_.assign(nv_, 0);
        pedge_.assign(nv_, -1);
        csize_.assign(nv_, 1);
    }

    // w: one weight per raw edge
    void setWeights(const std::vector<double>& w) {
        for (size_t e = 0; e < raw_of_.size(); ++e) {
            size_t best = raw_of_[e][0];
            for (size_t r : raw_of_[e])
                if (w[r] < w[best]) best = r;
            len_[e] = std::max(w[best], 0.0);
            obs_[e] = obs_raw_[best];
        }
    }

    int decode(const std::vector<uint64_t>& events) {
        for (uint64_t ev : events) {
            const int v = static_cast<int>(ev);
            touch(v);
            defect_[v] ^= 1;
            odd_[v] ^= 1;
        }
        active_.clear();
        for (uint64_t ev : events) {
            const int r = find(static_cast<int>(ev));
            if (odd_[r] && !bflag_[r]) active_.push_back(r);
        }
        dedupe(active_);
        while (!active_.empty()) {
            cand_.clear();
            for (int r : active_) {
                for (int v = r; v >= 0; v = next_[v]) {
                    for (int k = adj_start_[v]; k < adj_start_[v + 1]; ++k) {
                        const int e = adj_[k];
                        if (grown_[e]) continue;
                        const int o = ea_[e] == v ? eb_[e] : ea_[e];
                        if (parent_[o] != -1 && find(o) == r) continue;  // internal edge
                        if (rate_[e] == 0) cand_.push_back(e);
                        ++rate_[e];
                    }
                }
            }
            if (cand_.empty()) throw std::logic_error("union-find: odd cluster cannot grow");
            double delta = std::numeric_limits<double>::infinity();
            for (int e : cand_) delta = std::min(delta, (len_[e] - support_[e]) / rate_[e]);
            fuse_.clear();
            for (int e : cand_) {
                const double rem = len_[e] - support_[e];
                if (rem / rate_[e] <= delta * (1 + 1e-12)) {
                    support_[e] = len_[e];
                    grown_[e] = 1;
                    fuse_.push_back(e);
                } else {
                    support_[e] += rate_[e] * delta;
                }
                rate_[e] = 0;
                grown_touched_.push_back(e);
            }
            for (int e : fuse_) {
                touch(ea_[e]);
                touch(eb_[e]);
                unite(ea_[e], eb_[e]);
            }
            for (int& r : active_) r = find(r);
            dedupe(active_);
            size_t keep = 0;
            for (int r : active_)
                if (odd_[r] && !bflag_[r]) active_[keep++] = r;
            active_.resize(keep);
        }
        const int pred = peel();
        reset();
        return pred;
    }

   private:
    void touch(int v) {
        if (parent_[v] != -1) return;
        parent_[v] = v;
        tail_[v] = v;
        next_[v] = -1;
        bflag_[v] = v == bnd_;
        csize_[v] = 1;
        touched_.push_back(v);
    }
    int find(int v) {
        int r = v;
        while (parent_[r] != r) r = parent_[r];
        while (parent_[v] != r) {
            const int n = parent_[v];
            parent_[v] = r;
            v = n;
        }
        return r;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        // the boundary cluster absorbs others without walking their members
        if (b == bnd_ || (a != bnd_ && size(a) < size(b))) std::swap(a, b);
        parent_[b] = a;
        odd_[a] ^= odd_[b];
        bflag_[a] |= bflag_[b];
        next_[tail_[a]] = b;
        tail_[a] = tail_[b];
        csize_[a] += csize_[b];
    }
    int size(int r) const { return csize_[r]; }
    static void dedupe(std::vector<int>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }

    // Peel a spanning forest of the grown edges. Each cluster containing the
    // boundary node is rooted there; every other cluster is even.
    int peel() {
        int pred = 0;
        order_.clear();
        auto bfs = [&](int root) {
            const size_t start = order_.size();
            visited_[root] = 1;
            pedge_[root] = -1;
            order_.push_back(root);
            for (size_t i = start; i < order_.size(); ++i) {
                const int v = order_[i];
                for (int k = adj_start_[v]; k < adj_start_[v + 1]; ++k) {
                    const int e = adj_[k];
                    if (!grown_[e]) continue;
                    const int o = ea_[e] == v ? eb_[e] : ea_[e];
                    if (visited_[o]) continue;
                    visited_[o] = 1;
                    pedge_[o] = e;
                    order_.push_back(o);
                }
            }
            for (size_t i = order_.size(); i-- > start + 1;) {
                const int v = order_[i];
                if (!defect_[v]) continue;
                const int e = pedge_[v];
                const int p = ea_[e] == v ? eb_[e] : ea_[e];
                defect_[v] = 0;
                defect_[p] ^= 1;
                pred ^= obs_[e];
            }
            if (defect_[root] && root != bnd_) throw std::logic_error("union-find: odd cluster after growth");
            defect_[root] = 0;
        };
        if (parent_[bnd_] != -1) bfs(bnd_);
        for (int v : touched_)
            if (!visited_[v]) bfs(v);
        return pred;
    }

    void reset() {
        for (int v : touched_) {
            parent_[v] = -1;
            odd_[v] = 0;
            bflag_[v] = 0;
            defect_[v] = 0;
            visited_[v] = 0;
            next_[v] = -1;
        }
        touched_.clear();
        for (int e : grown_touched_) {
            support_[e] = 0.0;
            grown_[e] = 0;
        }
        grown_touched_.clear();
    }

    int nv_, bnd_;
    std::vector<int> ea_, eb_;
    std::vector<std::vector<size_t>> raw_of_;
    std::vector<uint8_t> obs_raw_, obs_;
    std::vector<double> len_;
    std::vector<int> adj_start_, adj_;
    std::vector<int> parent_, next_, tail_;
    std::vector<uint8_t> odd_, bflag_, defect_, visited_;
    std::vector<int> pedge_;
    std::vector<double> support_;
    std::vector<uint8_t> grown_;
    std::vector<int> rate_;
    std::vector<int> touched_, grown_touched_, active_, cand_, fuse_, order_;
    std::vector<int> csize_;
};

// ---------------------------------------------------------------------------
// Sum-product belief propagation on the detector/edge Tanner graph
// ---------------------------------------------------------------------------
class BeliefPropagation {
   public:
    BeliefPropagation(const EdgeList& g, int max_iter) : m_(g.num_nodes), max_iter_(max_iter) {
        const size_t ne = g.size();
        obs_ = g.obs;
        // slots: one per (edge, detector) incidence; edges to the boundary have one
        slot_start_.assign(ne + 1, 0);
        for (size_t e = 0; e < ne; ++e) slot_start_[e + 1] = slot_start_[e] + (g.v[e] < 0 ? 1 : 2);
        const int ns = slot_start_[ne];
        slot_chk_.resize(ns);
        slot_edge_.resize(ns);
        for (size_t e = 0; e < ne; ++e) {
            for (int s = slot_start_[e]; s < slot_start_[e + 1]; ++s) slot_edge_[s] = static_cast<int>(e);
            slot_chk_[slot_start_[e]] = g.u[e];
            if (g.v[e] >= 0) slot_chk_[slot_start_[e] + 1] = g.v[e];
        }
        chk_start_.assign(m_ + 1, 0);
        for (int s = 0; s < ns; ++s) ++chk_start_[slot_chk_[s] + 1];
        for (int c = 0; c < m_; ++c) chk_start_[c + 1] += chk_start_[c];
        chk_slots_.resize(ns);
        std::vector<int> fill(chk_start_.begin(), chk_start_.end() - 1);
        for (int s = 0; s < ns; ++s) chk_slots_[fill[slot_chk_[s]]++] = s;
        v2c_.assign(ns, 0.0);
        c2v_.assign(ns, 0.0);
        prior_.assign(ne, 0.0);
        post_.assign(ne, 0.0);
        hard_.assign(ne, 0);
        syn_.assign(m_, 0);
        tanh_.assign(ns, 0.0);
    }

    void setWeights(const std::vector<double>& w) { prior_ = w; }

    // Runs BP for the given events; returns true if the hard decision
    // reproduces the syndrome. Posterior LLRs are in posterior().
    bool run(const std::vector<uint64_t>& events) {
        std::fill(syn_.begin(), syn_.end(), 0);
        for (uint64_t ev : events) syn_[ev] = 1;
        const size_t ne = prior_.size();
        for (size_t e = 0; e < ne; ++e)
            for (int s = slot_start_[e]; s < slot_start_[e + 1]; ++s) v2c_[s] = prior_[e];
        bool ok = false;
        iters_ = 0;
        for (int it = 0; it < max_iter_ && !ok; ++it) {
            ++iters_;
            // check update
            for (int s = 0; s < static_cast<int>(v2c_.size()); ++s) tanh_[s] = std::tanh(0.5 * v2c_[s]);
            for (int c = 0; c < m_; ++c) {
                const int a = chk_start_[c], b = chk_start_[c + 1];
                for (int i = a; i < b; ++i) {
                    double prod = syn_[c] ? -1.0 : 1.0;
                    for (int j = a; j < b; ++j)
                        if (j != i) prod *= tanh_[chk_slots_[j]];
                    prod = std::clamp(prod, -1.0 + 1e-15, 1.0 - 1e-15);
                    c2v_[chk_slots_[i]] = 2.0 * std::atanh(prod);
                }
            }
            // variable update and hard decision
            for (size_t e = 0; e < ne; ++e) {
                const int a = slot_start_[e], b = slot_start_[e + 1];
                double tot = prior_[e];
                for (int s = a; s < b; ++s) tot += c2v_[s];
                post_[e] = tot;
                hard_[e] = tot < 0;
                for (int s = a; s < b; ++s) v2c_[s] = std::clamp(tot - c2v_[s], -50.0, 50.0);
            }
            ok = satisfied();
        }
        return ok;
    }

    int observable() const {
        int pred = 0;
        for (size_t e = 0; e < hard_.size(); ++e)
            if (hard_[e]) pred ^= obs_[e];
        return pred;
    }
    const std::vector<double>& posterior() const { return post_; }
    int iterations() const { return iters_; }

   private:
    bool satisfied() const {
        for (int c = 0; c < m_; ++c) {
            uint8_t par = syn_[c];
            for (int i = chk_start_[c]; i < chk_start_[c + 1]; ++i) par ^= hard_[slot_edge_[chk_slots_[i]]];
            if (par) return false;
        }
        return true;
    }

    int m_, max_iter_, iters_ = 0;
    std::vector<uint8_t> obs_;
    std::vector<int> slot_start_, slot_chk_, slot_edge_, chk_start_, chk_slots_;
    std::vector<double> v2c_, c2v_, tanh_, prior_, post_;
    std::vector<uint8_t> hard_, syn_;
};

// ---------------------------------------------------------------------------
// One decoder object per thread and sector graph.
// `dynamic`: weights change per shot (analog decoding, belief-matching).
// ---------------------------------------------------------------------------
class GraphDecoder {
   public:
    GraphDecoder(const EdgeList& g, Algo algo, const std::vector<double>& w, bool dynamic, int bp_iters = 30)
        : algo_(algo), dynamic_(dynamic || algo == Algo::BPM) {
        if (algo_ == Algo::MWPM || algo_ == Algo::BPM) {
            graph_ = std::make_unique<pm::UserGraph>(makeUserGraph(g, w));
            mwpm_ = &graph_->get_mwpm();
            if (dynamic_) inplace_ = std::make_unique<InPlaceEdgeWeights>(g, *mwpm_);
        }
        if (algo_ == Algo::UF) {
            uf_ = std::make_unique<UnionFindDecoder>(g);
            uf_->setWeights(w);
        }
        if (algo_ == Algo::BP || algo_ == Algo::BPM) {
            bp_ = std::make_unique<BeliefPropagation>(g, bp_iters);
            bp_->setWeights(w);
            wpost_.resize(g.size());
        }
    }

    // per-shot weights (only meaningful for dynamic decoders)
    void setWeights(const std::vector<double>& w) {
        switch (algo_) {
            case Algo::MWPM: inplace_->set(w); break;
            case Algo::UF: uf_->setWeights(w); break;
            case Algo::BP:
            case Algo::BPM: bp_->setWeights(w); break;
        }
    }

    int decode(const std::vector<uint64_t>& events) {
        if (events.empty()) return 0;
        switch (algo_) {
            case Algo::MWPM: {
                auto res = pm::decode_detection_events_for_up_to_64_observables(*mwpm_, events);
                return static_cast<int>(res.obs_mask & 1ULL);
            }
            case Algo::UF: return uf_->decode(events);
            case Algo::BP: {
                if (!bp_->run(events)) ++nonconv_;
                return bp_->observable();
            }
            case Algo::BPM: {
                if (!bp_->run(events)) ++nonconv_;
                const auto& L = bp_->posterior();
                // matching weights from posteriors, clipped to a small positive floor
                for (size_t e = 0; e < L.size(); ++e) wpost_[e] = std::clamp(L[e], 1e-3, 50.0);
                inplace_->set(wpost_);
                auto res = pm::decode_detection_events_for_up_to_64_observables(*mwpm_, events);
                return static_cast<int>(res.obs_mask & 1ULL);
            }
        }
        return 0;
    }

    long long nonConverged() const { return nonconv_; }

   private:
    Algo algo_;
    bool dynamic_;
    std::unique_ptr<pm::UserGraph> graph_;
    pm::Mwpm* mwpm_ = nullptr;
    std::unique_ptr<InPlaceEdgeWeights> inplace_;
    std::unique_ptr<UnionFindDecoder> uf_;
    std::unique_ptr<BeliefPropagation> bp_;
    std::vector<double> wpost_;
    long long nonconv_ = 0;
};

}  // namespace lidmas_gkp
