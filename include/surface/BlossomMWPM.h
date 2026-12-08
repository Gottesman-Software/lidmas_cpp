#pragma once

#include <vector>

// Exact minimum-weight perfect matching on a complete graph, used by the
// matching decoders of the surface engine (check-graph MWPM and the neural
// MWPM plugin).
//
// solve() runs Edmonds' weighted blossom algorithm in the O(n^3) form of
// Galil (1986), following the structure of J. van Rantwijk's reference
// implementation (mwmatching.py). All arithmetic is in 64-bit integers, so the
// result is exact for any instance size; there is no node cap and no greedy
// fallback.
//
// solveBruteForce() is an exponential dynamic program over node subsets,
// kept only as an independent oracle for tests (n <= 22).
class BlossomMWPM {
public:
    // weights: symmetric n x n matrix, n even, zero diagonal, entries >= 0.
    // Returns partner index for each node of a minimum-weight perfect matching.
    // Throws std::invalid_argument on malformed input.
    static std::vector<int> solve(const std::vector<std::vector<int>>& weights);

    static std::vector<int> solveBruteForce(const std::vector<std::vector<int>>& weights);

    // Sum of weights[i][partner[i]] over matched pairs.
    static long long matchingWeight(const std::vector<std::vector<int>>& weights,
                                    const std::vector<int>& partner);
};
