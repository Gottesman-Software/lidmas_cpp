#include "surface/CheckGraphDecoding.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>

#include "surface/BlossomMWPM.h"

namespace check_graph {

Graph build(const BinaryMatrix& H) {
    Graph g;
    g.m = H.rows();
    g.n = H.cols();
    g.eu.assign(g.n, -1);
    g.ev.assign(g.n, -1);
    g.adj.assign(static_cast<size_t>(g.m + 1), {});

    for (int q = 0; q < g.n; ++q) {
        int a = -1;
        int b = -1;
        for (int r = 0; r < g.m; ++r) {
            if ((H.get(r, q) & 1) == 0) continue;
            if (a < 0) {
                a = r;
            } else if (b < 0) {
                b = r;
            } else {
                throw std::invalid_argument(
                    "check_graph::build: qubit " + std::to_string(q) + " touches more than two checks");
            }
        }
        if (a < 0) {
            throw std::invalid_argument(
                "check_graph::build: qubit " + std::to_string(q) + " touches no check");
        }
        if (b < 0) b = g.m;  // boundary edge
        g.eu[q] = a;
        g.ev[q] = b;
        g.adj[static_cast<size_t>(a)].push_back(q);
        g.adj[static_cast<size_t>(b)].push_back(q);
    }
    return g;
}

namespace {

constexpr long long kInf = std::numeric_limits<long long>::max() / 8;

long long edgeCost(const EdgeCost& cost, const Graph& g, int e) {
    if (!cost) return 1;
    return std::max<long long>(1, cost(e, g.eu[e], g.ev[e]));
}

int otherEnd(const Graph& g, int e, int node) {
    return (g.eu[e] == node) ? g.ev[e] : g.eu[e];
}

struct ShortestPaths {
    std::vector<long long> dist;
    std::vector<int> pred_edge;
};

ShortestPaths dijkstra(const Graph& g, int src, const EdgeCost& cost) {
    const int N = g.m + 1;
    ShortestPaths sp;
    sp.dist.assign(static_cast<size_t>(N), kInf);
    sp.pred_edge.assign(static_cast<size_t>(N), -1);
    using Item = std::pair<long long, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    sp.dist[static_cast<size_t>(src)] = 0;
    pq.emplace(0, src);
    while (!pq.empty()) {
        auto [du, u] = pq.top();
        pq.pop();
        if (du != sp.dist[static_cast<size_t>(u)]) continue;
        for (int e : g.adj[static_cast<size_t>(u)]) {
            const int v = otherEnd(g, e, u);
            const long long nd = du + edgeCost(cost, g, e);
            if (nd < sp.dist[static_cast<size_t>(v)]) {
                sp.dist[static_cast<size_t>(v)] = nd;
                sp.pred_edge[static_cast<size_t>(v)] = e;
                pq.emplace(nd, v);
            }
        }
    }
    return sp;
}

void flipPath(const Graph& g, const ShortestPaths& sp, int src, int dst, std::vector<int>& corr) {
    int node = dst;
    int guard = 0;
    while (node != src) {
        const int e = sp.pred_edge[static_cast<size_t>(node)];
        if (e < 0) throw std::runtime_error("check_graph: disconnected matching graph");
        corr[static_cast<size_t>(e)] ^= 1;
        node = otherEnd(g, e, node);
        if (++guard > g.n + 1) throw std::runtime_error("check_graph: path reconstruction loop");
    }
}

}  // namespace

std::vector<int> decodeMWPM(const Graph& g,
                            const std::vector<int>& syndrome,
                            const EdgeCost& cost,
                            bool* used_greedy) {
    if (static_cast<int>(syndrome.size()) != g.m) {
        throw std::invalid_argument("check_graph::decodeMWPM: syndrome size mismatch");
    }
    if (used_greedy) *used_greedy = false;
    std::vector<int> corr(static_cast<size_t>(g.n), 0);

    std::vector<int> defects;
    for (int r = 0; r < g.m; ++r) {
        if (syndrome[static_cast<size_t>(r)] & 1) defects.push_back(r);
    }
    const int k = static_cast<int>(defects.size());
    if (k == 0) return corr;

    std::vector<ShortestPaths> sp;
    sp.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) sp.push_back(dijkstra(g, defects[static_cast<size_t>(i)], cost));

    // Paths may pass through the boundary node, so pairing two defects already
    // covers "both to boundary". An odd defect count needs one boundary partner.
    const bool odd = (k & 1) != 0;
    const int nn = k + (odd ? 1 : 0);
    const int B = g.m;
    std::vector<int> partner(static_cast<size_t>(nn), -1);

    if (k <= kExactDefectCap) {
        const long long cap = std::numeric_limits<int>::max() / 8;
        std::vector<std::vector<int>> w(static_cast<size_t>(nn), std::vector<int>(static_cast<size_t>(nn), 0));
        for (int i = 0; i < k; ++i) {
            for (int j = i + 1; j < k; ++j) {
                const long long dij = std::min(cap, sp[static_cast<size_t>(i)].dist[static_cast<size_t>(defects[static_cast<size_t>(j)])]);
                w[i][j] = w[j][i] = static_cast<int>(dij);
            }
            if (odd) {
                const long long dib = std::min(cap, sp[static_cast<size_t>(i)].dist[static_cast<size_t>(B)]);
                w[i][k] = w[k][i] = static_cast<int>(dib);
            }
        }
        partner = BlossomMWPM::solve(w);
    } else {
        if (used_greedy) *used_greedy = true;
        std::vector<char> used(static_cast<size_t>(nn), 0);
        int remaining = nn;
        while (remaining > 0) {
            long long best = kInf;
            int bi = -1;
            int bj = -1;
            for (int i = 0; i < k; ++i) {
                if (used[static_cast<size_t>(i)]) continue;
                for (int j = i + 1; j < nn; ++j) {
                    if (used[static_cast<size_t>(j)]) continue;
                    const long long c = (j < k)
                        ? sp[static_cast<size_t>(i)].dist[static_cast<size_t>(defects[static_cast<size_t>(j)])]
                        : sp[static_cast<size_t>(i)].dist[static_cast<size_t>(B)];
                    if (c < best) { best = c; bi = i; bj = j; }
                }
            }
            if (bi < 0) throw std::runtime_error("check_graph: greedy matching failed");
            partner[static_cast<size_t>(bi)] = bj;
            partner[static_cast<size_t>(bj)] = bi;
            used[static_cast<size_t>(bi)] = used[static_cast<size_t>(bj)] = 1;
            remaining -= 2;
        }
    }

    for (int i = 0; i < k; ++i) {
        const int j = partner[static_cast<size_t>(i)];
        if (j < 0) throw std::runtime_error("check_graph: unmatched defect");
        if (j < k) {
            if (i < j) flipPath(g, sp[static_cast<size_t>(i)], defects[static_cast<size_t>(i)], defects[static_cast<size_t>(j)], corr);
        } else {
            flipPath(g, sp[static_cast<size_t>(i)], defects[static_cast<size_t>(i)], B, corr);
        }
    }
    return corr;
}

std::vector<int> decodeUnionFind(const Graph& g,
                                 const std::vector<int>& syndrome,
                                 const EdgeCost& length) {
    if (static_cast<int>(syndrome.size()) != g.m) {
        throw std::invalid_argument("check_graph::decodeUnionFind: syndrome size mismatch");
    }
    const int N = g.m + 1;
    const int B = g.m;
    std::vector<int> corr(static_cast<size_t>(g.n), 0);

    std::vector<int> parent(static_cast<size_t>(N));
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<int> parity(static_cast<size_t>(N), 0);
    std::vector<char> has_boundary(static_cast<size_t>(N), 0);
    std::vector<std::vector<int>> members(static_cast<size_t>(N));
    bool any = false;
    for (int v = 0; v < N; ++v) members[static_cast<size_t>(v)] = {v};
    for (int r = 0; r < g.m; ++r) {
        parity[static_cast<size_t>(r)] = syndrome[static_cast<size_t>(r)] & 1;
        any = any || parity[static_cast<size_t>(r)];
    }
    has_boundary[static_cast<size_t>(B)] = 1;
    if (!any) return corr;

    std::function<int(int)> find = [&](int x) {
        while (parent[static_cast<size_t>(x)] != x) {
            parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
            x = parent[static_cast<size_t>(x)];
        }
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (members[static_cast<size_t>(a)].size() < members[static_cast<size_t>(b)].size()) std::swap(a, b);
        parent[static_cast<size_t>(b)] = a;
        parity[static_cast<size_t>(a)] ^= parity[static_cast<size_t>(b)];
        has_boundary[static_cast<size_t>(a)] = has_boundary[static_cast<size_t>(a)] || has_boundary[static_cast<size_t>(b)];
        auto& ma = members[static_cast<size_t>(a)];
        auto& mb = members[static_cast<size_t>(b)];
        ma.insert(ma.end(), mb.begin(), mb.end());
        mb.clear();
    };

    std::vector<long long> len(static_cast<size_t>(g.n));
    for (int e = 0; e < g.n; ++e) len[static_cast<size_t>(e)] = length ? std::max<long long>(1, length(e, g.eu[e], g.ev[e])) : 2;
    std::vector<long long> support(static_cast<size_t>(g.n), 0);
    std::vector<char> grown(static_cast<size_t>(g.n), 0);

    // Growth phase.
    for (int iter = 0; iter < 64 * (g.n + 1); ++iter) {
        std::vector<int> odd_roots;
        for (int v = 0; v < N; ++v) {
            if (find(v) == v && parity[static_cast<size_t>(v)] && !has_boundary[static_cast<size_t>(v)]) odd_roots.push_back(v);
        }
        if (odd_roots.empty()) break;
        std::vector<int> fused;
        for (int root : odd_roots) {
            for (int u : members[static_cast<size_t>(root)]) {
                for (int e : g.adj[static_cast<size_t>(u)]) {
                    if (grown[static_cast<size_t>(e)]) continue;
                    support[static_cast<size_t>(e)] += 1;
                    if (support[static_cast<size_t>(e)] >= len[static_cast<size_t>(e)]) {
                        grown[static_cast<size_t>(e)] = 1;
                        fused.push_back(e);
                    }
                }
            }
        }
        for (int e : fused) unite(g.eu[e], g.ev[e]);
    }

    // Peeling phase: spanning forest over grown edges, rooted at the boundary
    // node where a component contains it.
    std::vector<int> marked(static_cast<size_t>(N), 0);
    for (int r = 0; r < g.m; ++r) marked[static_cast<size_t>(r)] = syndrome[static_cast<size_t>(r)] & 1;
    std::vector<char> visited(static_cast<size_t>(N), 0);
    std::vector<int> tree_edge(static_cast<size_t>(N), -1);

    auto peelFrom = [&](int root) {
        std::vector<int> order;
        std::queue<int> q;
        visited[static_cast<size_t>(root)] = 1;
        q.push(root);
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            order.push_back(u);
            for (int e : g.adj[static_cast<size_t>(u)]) {
                if (!grown[static_cast<size_t>(e)]) continue;
                const int v = otherEnd(g, e, u);
                if (visited[static_cast<size_t>(v)]) continue;
                visited[static_cast<size_t>(v)] = 1;
                tree_edge[static_cast<size_t>(v)] = e;
                q.push(v);
            }
        }
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const int v = *it;
            if (v == root || !marked[static_cast<size_t>(v)]) continue;
            const int e = tree_edge[static_cast<size_t>(v)];
            corr[static_cast<size_t>(e)] ^= 1;
            marked[static_cast<size_t>(v)] = 0;
            const int p = otherEnd(g, e, v);
            marked[static_cast<size_t>(p)] ^= 1;
        }
        if (root != B && marked[static_cast<size_t>(root)]) {
            throw std::runtime_error("check_graph::decodeUnionFind: odd cluster left after peeling");
        }
        marked[static_cast<size_t>(root)] = 0;
    };

    peelFrom(B);
    for (int v = 0; v < g.m; ++v) {
        if (!visited[static_cast<size_t>(v)]) peelFrom(v);
    }
    return corr;
}

}  // namespace check_graph
