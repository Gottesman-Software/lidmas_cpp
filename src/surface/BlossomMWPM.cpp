#include "surface/BlossomMWPM.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void validate(const std::vector<std::vector<int>>& weights) {
    const size_t n = weights.size();
    if ((n & 1) != 0) throw std::invalid_argument("BlossomMWPM requires even number of nodes");
    for (size_t i = 0; i < n; ++i) {
        if (weights[i].size() != n) throw std::invalid_argument("BlossomMWPM requires square weight matrix");
        if (weights[i][i] != 0) throw std::invalid_argument("BlossomMWPM requires zero diagonal");
        for (size_t j = 0; j < n; ++j) {
            if (weights[i][j] < 0) throw std::invalid_argument("BlossomMWPM requires non-negative weights");
            if (weights[i][j] != weights[j][i]) throw std::invalid_argument("BlossomMWPM requires symmetric weights");
        }
    }
}

// ---------------------------------------------------------------------------
// Maximum-weight matching of maximum cardinality (Edmonds / Galil, O(n^3)).
// Port of the algorithm of J. van Rantwijk, mwmatching.py (public domain),
// restricted to integer weights. Dual variables are stored doubled, so all
// arithmetic stays integral. Notation follows the reference implementation:
// edge k has endpoints 2k and 2k+1; endpoint[p] is the vertex of endpoint p;
// mate[v] is the remote endpoint of v's matched edge or -1.
// ---------------------------------------------------------------------------
class MaxWeightMatching {
public:
    struct Edge {
        int i, j;
        long long w;
    };

    MaxWeightMatching(int nvertex, std::vector<Edge> edges)
        : nv_(nvertex), edges_(std::move(edges)) {}

    std::vector<int> run() {
        const int nedge = static_cast<int>(edges_.size());
        long long maxweight = 0;
        for (const auto& e : edges_) maxweight = std::max(maxweight, e.w);
        endpoint_.resize(2 * nedge);
        for (int p = 0; p < 2 * nedge; ++p) endpoint_[p] = (p % 2 == 0) ? edges_[p / 2].i : edges_[p / 2].j;
        neighbend_.assign(nv_, {});
        for (int k = 0; k < nedge; ++k) {
            neighbend_[edges_[k].i].push_back(2 * k + 1);
            neighbend_[edges_[k].j].push_back(2 * k);
        }
        mate_.assign(nv_, -1);
        label_.assign(2 * nv_, 0);
        labelend_.assign(2 * nv_, -1);
        inblossom_.resize(nv_);
        for (int v = 0; v < nv_; ++v) inblossom_[v] = v;
        blossomparent_.assign(2 * nv_, -1);
        blossomchilds_.assign(2 * nv_, {});
        blossombase_.assign(2 * nv_, -1);
        for (int v = 0; v < nv_; ++v) blossombase_[v] = v;
        blossomendps_.assign(2 * nv_, {});
        bestedge_.assign(2 * nv_, -1);
        blossombestedges_.assign(2 * nv_, {});
        hasbestedges_.assign(2 * nv_, 0);
        unusedblossoms_.clear();
        for (int b = nv_; b < 2 * nv_; ++b) unusedblossoms_.push_back(b);
        dualvar_.assign(2 * nv_, 0);
        for (int v = 0; v < nv_; ++v) dualvar_[v] = maxweight;
        allowedge_.assign(nedge, 0);

        for (int stage = 0; stage < nv_; ++stage) {
            std::fill(label_.begin(), label_.end(), 0);
            std::fill(bestedge_.begin(), bestedge_.end(), -1);
            for (int b = nv_; b < 2 * nv_; ++b) {
                blossombestedges_[b].clear();
                hasbestedges_[b] = 0;
            }
            std::fill(allowedge_.begin(), allowedge_.end(), 0);
            queue_.clear();
            for (int v = 0; v < nv_; ++v)
                if (mate_[v] == -1 && label_[inblossom_[v]] == 0) assignLabel(v, 1, -1);

            bool augmented = false;
            while (true) {
                while (!queue_.empty() && !augmented) {
                    const int v = queue_.back();
                    queue_.pop_back();
                    for (int p : neighbend_[v]) {
                        const int k = p / 2;
                        const int w = endpoint_[p];
                        if (inblossom_[v] == inblossom_[w]) continue;
                        long long kslack = 0;
                        if (!allowedge_[k]) {
                            kslack = slack(k);
                            if (kslack <= 0) allowedge_[k] = 1;
                        }
                        if (allowedge_[k]) {
                            if (label_[inblossom_[w]] == 0) {
                                assignLabel(w, 2, p ^ 1);
                            } else if (label_[inblossom_[w]] == 1) {
                                const int base = scanBlossom(v, w);
                                if (base >= 0) {
                                    addBlossom(base, k);
                                } else {
                                    augmentMatching(k);
                                    augmented = true;
                                    break;
                                }
                            } else if (label_[w] == 0) {
                                label_[w] = 2;
                                labelend_[w] = p ^ 1;
                            }
                        } else if (label_[inblossom_[w]] == 1) {
                            const int b = inblossom_[v];
                            if (bestedge_[b] == -1 || kslack < slack(bestedge_[b])) bestedge_[b] = k;
                        } else if (label_[w] == 0) {
                            if (bestedge_[w] == -1 || kslack < slack(bestedge_[w])) bestedge_[w] = k;
                        }
                    }
                }
                if (augmented) break;

                // Dual update (maximum-cardinality mode: no type-1 delta unless stuck).
                int deltatype = -1;
                long long delta = 0;
                int deltaedge = -1, deltablossom = -1;
                for (int v = 0; v < nv_; ++v) {
                    if (label_[inblossom_[v]] == 0 && bestedge_[v] != -1) {
                        const long long d = slack(bestedge_[v]);
                        if (deltatype == -1 || d < delta) {
                            delta = d;
                            deltatype = 2;
                            deltaedge = bestedge_[v];
                        }
                    }
                }
                for (int b = 0; b < 2 * nv_; ++b) {
                    if (blossomparent_[b] == -1 && label_[b] == 1 && bestedge_[b] != -1) {
                        const long long d = slack(bestedge_[b]) / 2;
                        if (deltatype == -1 || d < delta) {
                            delta = d;
                            deltatype = 3;
                            deltaedge = bestedge_[b];
                        }
                    }
                }
                for (int b = nv_; b < 2 * nv_; ++b) {
                    if (blossombase_[b] >= 0 && blossomparent_[b] == -1 && label_[b] == 2 &&
                        (deltatype == -1 || dualvar_[b] < delta)) {
                        delta = dualvar_[b];
                        deltatype = 4;
                        deltablossom = b;
                    }
                }
                if (deltatype == -1) {
                    deltatype = 1;
                    long long mn = std::numeric_limits<long long>::max();
                    for (int v = 0; v < nv_; ++v) mn = std::min(mn, dualvar_[v]);
                    delta = std::max<long long>(0, mn);
                }
                for (int v = 0; v < nv_; ++v) {
                    const int l = label_[inblossom_[v]];
                    if (l == 1) dualvar_[v] -= delta;
                    else if (l == 2) dualvar_[v] += delta;
                }
                for (int b = nv_; b < 2 * nv_; ++b) {
                    if (blossombase_[b] >= 0 && blossomparent_[b] == -1) {
                        if (label_[b] == 1) dualvar_[b] += delta;
                        else if (label_[b] == 2) dualvar_[b] -= delta;
                    }
                }
                if (deltatype == 1) {
                    break;
                } else if (deltatype == 2) {
                    allowedge_[deltaedge] = 1;
                    int i = edges_[deltaedge].i, j = edges_[deltaedge].j;
                    if (label_[inblossom_[i]] == 0) std::swap(i, j);
                    queue_.push_back(i);
                } else if (deltatype == 3) {
                    allowedge_[deltaedge] = 1;
                    queue_.push_back(edges_[deltaedge].i);
                } else {
                    expandBlossom(deltablossom, false);
                }
            }
            if (!augmented) break;
            for (int b = nv_; b < 2 * nv_; ++b) {
                if (blossomparent_[b] == -1 && blossombase_[b] >= 0 && label_[b] == 1 && dualvar_[b] == 0)
                    expandBlossom(b, true);
            }
        }
        std::vector<int> partner(nv_, -1);
        for (int v = 0; v < nv_; ++v)
            if (mate_[v] >= 0) partner[v] = endpoint_[mate_[v]];
        return partner;
    }

private:
    long long slack(int k) const {
        return dualvar_[edges_[k].i] + dualvar_[edges_[k].j] - 2 * edges_[k].w;
    }

    void blossomLeaves(int b, std::vector<int>& out) const {
        if (b < nv_) {
            out.push_back(b);
            return;
        }
        for (int t : blossomchilds_[b]) blossomLeaves(t, out);
    }

    std::vector<int> leaves(int b) const {
        std::vector<int> out;
        blossomLeaves(b, out);
        return out;
    }

    void assignLabel(int w, int t, int p) {
        const int b = inblossom_[w];
        label_[w] = label_[b] = t;
        labelend_[w] = labelend_[b] = p;
        bestedge_[w] = bestedge_[b] = -1;
        if (t == 1) {
            blossomLeaves(b, queue_);
        } else if (t == 2) {
            const int base = blossombase_[b];
            assignLabel(endpoint_[mate_[base]], 1, mate_[base] ^ 1);
        }
    }

    int scanBlossom(int v, int w) {
        std::vector<int> path;
        int base = -1;
        while (v != -1 || w != -1) {
            int b = inblossom_[v];
            if (label_[b] & 4) {
                base = blossombase_[b];
                break;
            }
            path.push_back(b);
            label_[b] = 5;
            if (labelend_[b] == -1) {
                v = -1;
            } else {
                v = endpoint_[labelend_[b]];
                b = inblossom_[v];
                v = endpoint_[labelend_[b]];
            }
            if (w != -1) std::swap(v, w);
        }
        for (int b : path) label_[b] = 1;
        return base;
    }

    void addBlossom(int base, int k) {
        int v = edges_[k].i, w = edges_[k].j;
        const int bb = inblossom_[base];
        int bv = inblossom_[v];
        int bw = inblossom_[w];
        const int b = unusedblossoms_.back();
        unusedblossoms_.pop_back();
        blossombase_[b] = base;
        blossomparent_[b] = -1;
        blossomparent_[bb] = b;
        std::vector<int> path, endps;
        while (bv != bb) {
            blossomparent_[bv] = b;
            path.push_back(bv);
            endps.push_back(labelend_[bv]);
            v = endpoint_[labelend_[bv]];
            bv = inblossom_[v];
        }
        path.push_back(bb);
        std::reverse(path.begin(), path.end());
        std::reverse(endps.begin(), endps.end());
        endps.push_back(2 * k);
        while (bw != bb) {
            blossomparent_[bw] = b;
            path.push_back(bw);
            endps.push_back(labelend_[bw] ^ 1);
            w = endpoint_[labelend_[bw]];
            bw = inblossom_[w];
        }
        blossomchilds_[b] = path;
        blossomendps_[b] = endps;
        label_[b] = 1;
        labelend_[b] = labelend_[bb];
        dualvar_[b] = 0;
        for (int leaf : leaves(b)) {
            if (label_[inblossom_[leaf]] == 2) queue_.push_back(leaf);
            inblossom_[leaf] = b;
        }
        std::vector<int> bestedgeto(2 * nv_, -1);
        for (int sub : path) {
            std::vector<int> nblist;
            if (!hasbestedges_[sub]) {
                for (int leaf : leaves(sub))
                    for (int p : neighbend_[leaf]) nblist.push_back(p / 2);
            } else {
                nblist = blossombestedges_[sub];
            }
            for (int kk : nblist) {
                int i = edges_[kk].i, j = edges_[kk].j;
                if (inblossom_[j] == b) std::swap(i, j);
                const int bj = inblossom_[j];
                if (bj != b && label_[bj] == 1 &&
                    (bestedgeto[bj] == -1 || slack(kk) < slack(bestedgeto[bj])))
                    bestedgeto[bj] = kk;
            }
            blossombestedges_[sub].clear();
            hasbestedges_[sub] = 0;
            bestedge_[sub] = -1;
        }
        blossombestedges_[b].clear();
        for (int kk : bestedgeto)
            if (kk != -1) blossombestedges_[b].push_back(kk);
        hasbestedges_[b] = 1;
        bestedge_[b] = -1;
        for (int kk : blossombestedges_[b])
            if (bestedge_[b] == -1 || slack(kk) < slack(bestedge_[b])) bestedge_[b] = kk;
    }

    static int wrap(int j, int len) { return j < 0 ? j + len : j; }

    void expandBlossom(int b, bool endstage) {
        const std::vector<int> childs = blossomchilds_[b];
        for (int s : childs) {
            blossomparent_[s] = -1;
            if (s < nv_) {
                inblossom_[s] = s;
            } else if (endstage && dualvar_[s] == 0) {
                expandBlossom(s, endstage);
            } else {
                for (int leaf : leaves(s)) inblossom_[leaf] = s;
            }
        }
        if (!endstage && label_[b] == 2) {
            const int len = static_cast<int>(childs.size());
            const auto& endps = blossomendps_[b];
            const int entrychild = inblossom_[endpoint_[labelend_[b] ^ 1]];
            int j = static_cast<int>(std::find(childs.begin(), childs.end(), entrychild) - childs.begin());
            int jstep, endptrick;
            if (j & 1) {
                j -= len;
                jstep = 1;
                endptrick = 0;
            } else {
                jstep = -1;
                endptrick = 1;
            }
            int p = labelend_[b];
            while (j != 0) {
                label_[endpoint_[p ^ 1]] = 0;
                label_[endpoint_[endps[wrap(j - endptrick, len)] ^ endptrick ^ 1]] = 0;
                assignLabel(endpoint_[p ^ 1], 2, p);
                allowedge_[endps[wrap(j - endptrick, len)] / 2] = 1;
                j += jstep;
                p = endps[wrap(j - endptrick, len)] ^ endptrick;
                allowedge_[p / 2] = 1;
                j += jstep;
            }
            int bv = childs[wrap(j, len)];
            label_[endpoint_[p ^ 1]] = label_[bv] = 2;
            labelend_[endpoint_[p ^ 1]] = labelend_[bv] = p;
            bestedge_[bv] = -1;
            j += jstep;
            while (childs[wrap(j, len)] != entrychild) {
                bv = childs[wrap(j, len)];
                if (label_[bv] == 1) {
                    j += jstep;
                    continue;
                }
                int found = -1;
                for (int leaf : leaves(bv)) {
                    if (label_[leaf] != 0) {
                        found = leaf;
                        break;
                    }
                }
                if (found >= 0) {
                    label_[found] = 0;
                    label_[endpoint_[mate_[blossombase_[bv]]]] = 0;
                    assignLabel(found, 2, labelend_[found]);
                }
                j += jstep;
            }
        }
        label_[b] = labelend_[b] = -1;
        blossomchilds_[b].clear();
        blossomendps_[b].clear();
        blossombase_[b] = -1;
        blossombestedges_[b].clear();
        hasbestedges_[b] = 0;
        bestedge_[b] = -1;
        unusedblossoms_.push_back(b);
    }

    void augmentBlossom(int b, int v) {
        int t = v;
        while (blossomparent_[t] != b) t = blossomparent_[t];
        if (t >= nv_) augmentBlossom(t, v);
        auto& childs = blossomchilds_[b];
        auto& endps = blossomendps_[b];
        const int len = static_cast<int>(childs.size());
        const int i = static_cast<int>(std::find(childs.begin(), childs.end(), t) - childs.begin());
        int j = i;
        int jstep, endptrick;
        if (i & 1) {
            j -= len;
            jstep = 1;
            endptrick = 0;
        } else {
            jstep = -1;
            endptrick = 1;
        }
        while (j != 0) {
            j += jstep;
            t = childs[wrap(j, len)];
            const int p = endps[wrap(j - endptrick, len)] ^ endptrick;
            if (t >= nv_) augmentBlossom(t, endpoint_[p]);
            j += jstep;
            t = childs[wrap(j, len)];
            if (t >= nv_) augmentBlossom(t, endpoint_[p ^ 1]);
            mate_[endpoint_[p]] = p ^ 1;
            mate_[endpoint_[p ^ 1]] = p;
        }
        std::rotate(childs.begin(), childs.begin() + i, childs.end());
        std::rotate(endps.begin(), endps.begin() + i, endps.end());
        blossombase_[b] = blossombase_[childs[0]];
    }

    void augmentMatching(int k) {
        const int ends[2][2] = {{edges_[k].i, 2 * k + 1}, {edges_[k].j, 2 * k}};
        for (const auto& sp : ends) {
            int s = sp[0], p = sp[1];
            while (true) {
                const int bs = inblossom_[s];
                if (bs >= nv_) augmentBlossom(bs, s);
                mate_[s] = p;
                if (labelend_[bs] == -1) break;
                const int t = endpoint_[labelend_[bs]];
                const int bt = inblossom_[t];
                s = endpoint_[labelend_[bt]];
                const int j = endpoint_[labelend_[bt] ^ 1];
                if (bt >= nv_) augmentBlossom(bt, j);
                mate_[j] = labelend_[bt];
                p = labelend_[bt] ^ 1;
            }
        }
    }

    int nv_;
    std::vector<Edge> edges_;
    std::vector<int> endpoint_;
    std::vector<std::vector<int>> neighbend_;
    std::vector<int> mate_, label_, labelend_, inblossom_, blossomparent_, blossombase_;
    std::vector<std::vector<int>> blossomchilds_, blossomendps_, blossombestedges_;
    std::vector<char> hasbestedges_;
    std::vector<int> bestedge_, unusedblossoms_, queue_;
    std::vector<long long> dualvar_;
    std::vector<char> allowedge_;
};

}  // namespace

std::vector<int> BlossomMWPM::solve(const std::vector<std::vector<int>>& weights) {
    validate(weights);
    const int n = static_cast<int>(weights.size());
    if (n == 0) return {};
    // Minimum-weight perfect matching on the complete graph equals the
    // maximum-weight maximum-cardinality matching with weights W - w.
    long long W = 0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) W = std::max<long long>(W, weights[i][j]);
    std::vector<MaxWeightMatching::Edge> edges;
    edges.reserve(static_cast<size_t>(n) * (n - 1) / 2);
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) edges.push_back({i, j, W - weights[i][j]});
    std::vector<int> partner = MaxWeightMatching(n, std::move(edges)).run();
    for (int i = 0; i < n; ++i) {
        const int j = partner[i];
        if (j < 0 || j >= n || partner[j] != i) throw std::logic_error("BlossomMWPM produced no perfect matching");
    }
    return partner;
}

std::vector<int> BlossomMWPM::solveBruteForce(const std::vector<std::vector<int>>& weights) {
    validate(weights);
    const int n = static_cast<int>(weights.size());
    if (n == 0) return {};
    if (n > 22) throw std::invalid_argument("BlossomMWPM::solveBruteForce supports up to 22 nodes");
    const uint32_t full = (1u << n) - 1u;
    const long long unknown = -1;
    std::vector<long long> memo(static_cast<size_t>(full) + 1, unknown);
    std::vector<int> choice(static_cast<size_t>(full) + 1, -1);
    memo[0] = 0;
    // Iterative over masks in increasing order: memo[mask] depends on smaller masks.
    for (uint32_t mask = 1; mask <= full; ++mask) {
        if (__builtin_popcount(mask) & 1) continue;
        const int i = __builtin_ctz(mask);
        const uint32_t rest = mask & ~(1u << i);
        long long best = std::numeric_limits<long long>::max();
        int bj = -1;
        for (int j = i + 1; j < n; ++j) {
            if (!((rest >> j) & 1u)) continue;
            const long long c = memo[rest & ~(1u << j)] + weights[i][j];
            if (c < best) {
                best = c;
                bj = j;
            }
        }
        memo[mask] = best;
        choice[mask] = bj;
    }
    std::vector<int> partner(n, -1);
    for (uint32_t mask = full; mask != 0;) {
        const int i = __builtin_ctz(mask);
        const int j = choice[mask];
        partner[i] = j;
        partner[j] = i;
        mask &= ~((1u << i) | (1u << j));
    }
    return partner;
}

long long BlossomMWPM::matchingWeight(const std::vector<std::vector<int>>& weights,
                                      const std::vector<int>& partner) {
    long long s = 0;
    for (int i = 0; i < static_cast<int>(partner.size()); ++i)
        if (partner[i] > i) s += weights[i][partner[i]];
    return s;
}
