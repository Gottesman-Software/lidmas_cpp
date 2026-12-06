#pragma once

#include <functional>
#include <vector>

#include "core/BinaryMatrix.h"

// Lattice-independent matching graph built directly from a CSS check matrix.
//
// Every data qubit (column of H) must touch one or two checks (rows of H).
// A qubit touching two checks is an edge between them; a qubit touching one
// check is an edge between that check and a virtual boundary node (index m).
// This is the standard decoding graph for planar surface codes and any other
// code whose columns have weight <= 2.
namespace check_graph {

struct Graph {
    int m = 0;                       // number of checks; boundary node has index m
    int n = 0;                       // number of qubits (edges)
    std::vector<int> eu;             // edge endpoint u (check index)
    std::vector<int> ev;             // edge endpoint v (check index or m)
    std::vector<std::vector<int>> adj;  // node -> incident edge ids (size m + 1)
};

// Throws std::invalid_argument if a column has weight 0 or > 2.
Graph build(const BinaryMatrix& H);

// Edge cost callback: cost(edge_id, u, v) >= 1. Defaults to 1 per edge.
using EdgeCost = std::function<long long(int, int, int)>;

// Exact minimum-weight perfect matching with a boundary (up to kExactDefectCap
// defects; beyond that a greedy fallback is used and *used_greedy is set).
// Returns a correction bitmask of length n whose syndrome equals `syndrome`.
std::vector<int> decodeMWPM(const Graph& g,
                            const std::vector<int>& syndrome,
                            const EdgeCost& cost,
                            bool* used_greedy = nullptr);

// Union-find decoder (Delfosse & Nickerson) with integer edge lengths
// (length(edge) = 2 for unweighted half-edge growth) and peeling.
// Returns a correction bitmask of length n whose syndrome equals `syndrome`.
std::vector<int> decodeUnionFind(const Graph& g,
                                 const std::vector<int>& syndrome,
                                 const EdgeCost& length);

constexpr int kExactDefectCap = 22;

}  // namespace check_graph
