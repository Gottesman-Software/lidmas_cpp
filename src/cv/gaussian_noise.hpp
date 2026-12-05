#pragma once

#include <cstdint>
#include <random>
#include <utility>

class GaussianNoise {
public:
    GaussianNoise(double sigma, uint64_t seed)
        : rng(seed), sigma_(sigma >= 0.0 ? sigma : -sigma) {}

    // Scale a unit normal instead of constructing normal_distribution(0, sigma):
    // identical samples for sigma > 0, exact zeros for sigma == 0 (which
    // normal_distribution rejects under _GLIBCXX_ASSERTIONS).
    std::pair<double, double> sample() {
        const double a = sigma_ * dist(rng);
        const double b = sigma_ * dist(rng);
        return {a, b};
    }

private:
    std::mt19937_64 rng;
    double sigma_;
    std::normal_distribution<double> dist{0.0, 1.0};
};
