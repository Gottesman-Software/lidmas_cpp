#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

// Per-sector flip probability of the native GKP channel of the surface engine:
// q = (1 - p_loss) [p_sigma + p_gate + p_idle] + p_loss / 2, with "+" the
// binary convolution a(1-b) + b(1-a). This is the matched prior of a decoder
// that sees only the binary syndrome. A loss map enters through its mean.
inline double gkpEffectiveFlipProbability(double sigma,
                                          double gate_error,
                                          double idle_error,
                                          double loss_prob,
                                          const std::vector<double>& loss_map) {
    double p_sigma = 0.0;
    if (sigma > 0.0) {
        const double a = std::sqrt(std::acos(-1.0)) / (2.0 * std::sqrt(2.0) * sigma);
        for (int k = 0; k < 50; ++k) {
            p_sigma += std::erfc((4 * k + 1) * a) - std::erfc((4 * k + 3) * a);
        }
    }
    const auto conv = [](double a, double b) { return a * (1.0 - b) + b * (1.0 - a); };
    const double flip = conv(conv(p_sigma, std::clamp(gate_error, 0.0, 1.0)),
                             std::clamp(idle_error, 0.0, 1.0));
    double loss = loss_prob;
    if (!loss_map.empty()) {
        loss = std::accumulate(loss_map.begin(), loss_map.end(), 0.0)
               / static_cast<double>(loss_map.size());
    }
    loss = std::clamp(loss, 0.0, 1.0);
    return (1.0 - loss) * flip + 0.5 * loss;
}
