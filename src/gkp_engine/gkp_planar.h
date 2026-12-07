// Planar surface code [[d^2+(d-1)^2, 1, d]] for the code-capacity and
// phenomenological models: rough left/right, smooth top/bottom. Each data
// qubit is an edge between at most two checks of a given type; a qubit
// touching one check is a boundary edge of that sector's graph.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gkp_common.h"

namespace lidmas_gkp {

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

inline PlanarCode buildPlanarCode(int d) {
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

// Space-time graph of one sector with `rounds` noisy measurement rounds and
// one perfect round: (rounds + 1) copies of the sector graph joined by
// measurement edges. rounds = 0 gives the code-capacity sector graph, with
// edges in qubit order.
inline EdgeList phenomGraph(const SectorGraph& g, int rounds) {
    EdgeList e;
    const int m = g.num_checks;
    const int layers = rounds + 1;
    e.num_nodes = layers * m;
    const int n = static_cast<int>(g.u.size());
    for (int l = 0; l < layers; ++l)
        for (int q = 0; q < n; ++q)
            e.add(l * m + g.u[q], g.v[q] < 0 ? -1 : l * m + g.v[q], g.logical[q] != 0);
    for (int l = 0; l < rounds; ++l)
        for (int c = 0; c < m; ++c) e.add(l * m + c, (l + 1) * m + c, false);
    return e;
}

}  // namespace lidmas_gkp
