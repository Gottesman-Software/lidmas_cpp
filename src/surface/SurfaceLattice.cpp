#include "surface/SurfaceLattice.h"
#include <stdexcept>

// Standard planar (unrotated) surface code of distance d.
//
// Data qubits live on edges:
//   h(x, y): x in [0, d-1], y in [0, d-1]     -> d*d "horizontal" edges
//   v(x, y): x in [0, d-2], y in [0, d-2]     -> (d-1)*(d-1) "vertical" edges
// so n = d^2 + (d-1)^2 (41 for d = 5).
//
// Vertices sit in columns x in [0, d-2] and rows y in [0, d-1]. Edge h(x, y)
// joins vertex column x-1 to column x; h(0, y) and h(d-1, y) dangle off the
// left/right (rough) boundaries.
//
// X checks ("stars")      at vertex (x, y): index y*(d-1) + x   -> d*(d-1) checks
// Z checks ("plaquettes") at face   (x, y), x in [0, d-1], y in [0, d-2]:
//                                      index y*d + x         -> d*(d-1) checks
//
// Both check sets are independent, so k = n - d(d-1) - d(d-1) = 1.
// Logical supports (each of weight d):
//   logicalXSupport(): h(x, mid) for all x  -- Z-type test vector applied to
//                      residual X errors; commutes with every star.
//   logicalZSupport(): h(mid, y) for all y  -- X-type test vector applied to
//                      residual Z errors; commutes with every plaquette.
// The two supports overlap on exactly one qubit, h(mid, mid).

SurfaceLattice::SurfaceLattice(int d)
    : d_(d),
      n_data_(d * d + (d - 1) * (d - 1)),
      n_x_checks_(d * (d - 1)),
      n_z_checks_(d * (d - 1)) {
    if (d < 3 || (d % 2) == 0) {
        throw std::invalid_argument("SurfaceLattice requires odd d >= 3");
    }
    buildCheckSupports_();
    buildLogicalSupports_();
}

int SurfaceLattice::hIndex_(int x, int y) const {
    if (x < 0 || x >= d_ || y < 0 || y >= d_) {
        throw std::out_of_range("hIndex out of range");
    }
    return y * d_ + x;
}

int SurfaceLattice::vIndex_(int x, int y) const {
    if (x < 0 || x >= d_ - 1 || y < 0 || y >= d_ - 1) {
        throw std::out_of_range("vIndex out of range");
    }
    return d_ * d_ + y * (d_ - 1) + x;
}

void SurfaceLattice::buildCheckSupports_() {
    x_supports_.clear();
    x_supports_.reserve(n_x_checks_);

    // X checks (stars) on vertices; index y*(d-1) + x.
    for (int y = 0; y < d_; ++y) {
        for (int x = 0; x < d_ - 1; ++x) {
            std::vector<int> support;
            support.reserve(4);
            support.push_back(hIndex_(x, y));       // left edge
            support.push_back(hIndex_(x + 1, y));   // right edge
            if (y > 0) support.push_back(vIndex_(x, y - 1));
            if (y < d_ - 1) support.push_back(vIndex_(x, y));
            x_supports_.push_back(support);
        }
    }

    z_supports_.clear();
    z_supports_.reserve(n_z_checks_);

    // Z checks (plaquettes) on faces; index y*d + x.
    for (int y = 0; y < d_ - 1; ++y) {
        for (int x = 0; x < d_; ++x) {
            std::vector<int> support;
            support.reserve(4);
            support.push_back(hIndex_(x, y));       // bottom
            support.push_back(hIndex_(x, y + 1));   // top
            if (x > 0) support.push_back(vIndex_(x - 1, y));
            if (x < d_ - 1) support.push_back(vIndex_(x, y));
            z_supports_.push_back(support);
        }
    }
}

void SurfaceLattice::buildLogicalSupports_() {
    logical_x_support_.assign(n_data_, 0);
    logical_z_support_.assign(n_data_, 0);

    const int mid = d_ / 2;

    // Test vector for residual X errors: horizontal row of h edges (weight d).
    for (int x = 0; x < d_; ++x) {
        logical_x_support_[hIndex_(x, mid)] = 1;
    }

    // Test vector for residual Z errors: vertical column of h edges (weight d).
    for (int y = 0; y < d_; ++y) {
        logical_z_support_[hIndex_(mid, y)] = 1;
    }
}
