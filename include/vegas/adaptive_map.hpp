// SPDX-License-Identifier: GPL-3.0-or-later
// The grid smoothing and redistribution follow the Python vegas implementation.
// Copyright (c) 2013-2026 G. Peter Lepage (Cornell University).
#ifndef VEGAS_ADAPTIVE_MAP_HPP
#define VEGAS_ADAPTIVE_MAP_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vegas {

/// Finite integration limits for one axis, in increasing order.
struct interval {
    double lower;
    double upper;
};

/// Separable piecewise-linear map from the unit hypercube to the integration box.
/// Each physical bin along an axis corresponds to a bin of equal width in unit coordinates.
class adaptive_map {
public:
    /// Construct a uniform map with up to `bins` intervals along each axis.
    explicit adaptive_map(std::span<const interval> region, std::size_t bins = 64) {
        if (region.empty() || bins == 0) {
            throw std::invalid_argument("a map requires at least one axis and one bin");
        }
        axes_.reserve(region.size());
        for (const auto [lower, upper] : region) {
            if (!(lower < upper) || !std::isfinite(upper - lower)) {
                throw std::invalid_argument("map bounds must have positive finite width");
            }
            axes_.push_back(rebin({lower, upper}, {1.0L}, bins));
        }
    }

    explicit adaptive_map(std::initializer_list<interval> region, std::size_t bins = 64)
        : adaptive_map(std::span<const interval>{region.begin(), region.size()}, bins) {}

    /// Build a map from strictly increasing physical bin edges on each axis.
    [[nodiscard]] static adaptive_map from_edges(std::vector<std::vector<double>> axes) {
        if (axes.empty()) {
            throw std::invalid_argument("a map requires at least one axis");
        }
        for (const auto& edges : axes) {
            if (edges.size() < 2 || !std::isfinite(edges.back() - edges.front()) ||
                std::ranges::adjacent_find(edges, std::greater_equal<>{}) != edges.end()) {
                throw std::invalid_argument("map edges must be finite and strictly increasing");
            }
            if (!std::ranges::all_of(edges, [](double x) { return std::isfinite(x); })) {
                throw std::invalid_argument("map edges must be finite");
            }
        }
        return adaptive_map(std::move(axes));
    }

    /// Number of axes in the box.
    [[nodiscard]] std::size_t dimensions() const noexcept { return axes_.size(); }

    /// View the bin edges of an axis until the map is assigned to or retrained.
    [[nodiscard]] std::span<const double> edges(std::size_t axis) const { return axes_.at(axis); }

    /// Map one unit point into physical coordinates and return the forward Jacobian.
    /// Supply one coordinate per axis in each view. Both views may refer to the same point.
    double map(std::span<const double> unit, std::span<double> physical) const {
        check_shape(unit, physical);
        if (!std::ranges::all_of(unit, [](double y) { return y >= 0 && y <= 1; })) {
            throw std::invalid_argument("unit coordinates must be in [0, 1]");
        }
        long double jacobian = 1;
        for (std::size_t axis = 0; axis < dimensions(); ++axis) {
            const auto point = map_axis(axis, unit[axis]);
            physical[axis] = point.value;
            jacobian *= point.jacobian;
        }
        return checked_jacobian(jacobian);
    }

    /// Invert the map for one physical point and return the same forward Jacobian.
    /// At a bin boundary the derivative is taken from the bin to its right, when present.
    double inverse(std::span<const double> physical, std::span<double> unit) const {
        check_shape(physical, unit);
        long double jacobian = 1;
        for (std::size_t axis = 0; axis < dimensions(); ++axis) {
            const auto point = inverse_axis(axis, physical[axis]);
            unit[axis] = point.value;
            jacobian *= point.jacobian;
        }
        return checked_jacobian(jacobian);
    }

    /// Train the map using physical points in row-major order and one integrand value per point.
    /// The map is replaced only after all training passes succeed.
    void adapt_to_samples(std::span<const double> points, std::span<const double> values,
                          std::size_t iterations = 5, double alpha = 0.5) {
        const auto dim = dimensions();
        if (dim == 0 || values.empty() || points.size() % dim != 0 || points.size() / dim != values.size() ||
            iterations == 0 || !(alpha >= 0) || !std::isfinite(alpha)) {
            throw std::invalid_argument("invalid map training data or options");
        }
        if (!std::ranges::all_of(values, [](double value) { return std::isfinite(value); })) {
            throw std::domain_error("map training values must be finite");
        }

        auto next = *this;
        std::vector<std::size_t> bins(dim);
        for (std::size_t iteration = 0; iteration < iterations; ++iteration) {
            auto training = next.training_buffer();
            for (std::size_t sample = 0; sample < values.size(); ++sample) {
                long double jacobian = 1;
                for (std::size_t axis = 0; axis < dim; ++axis) {
                    const auto point = next.inverse_axis(axis, points[sample * dim + axis]);
                    bins[axis] = point.bin;
                    jacobian *= point.jacobian;
                }
                record(training, bins, checked_jacobian(jacobian) *
                                          static_cast<long double>(values[sample]));
            }
            next.train(training, alpha);
        }
        *this = std::move(next);
    }

private:
    friend class integrator;

    struct mapped_coordinate {
        std::size_t bin;
        double value;
        long double jacobian;
    };

    struct bin_measure {
        long double sum_of_squares = 0;
        std::size_t count = 0;
    };
    using training_data = std::vector<std::vector<bin_measure>>;

    explicit adaptive_map(std::vector<std::vector<double>> axes) : axes_(std::move(axes)) {}

    void check_shape(std::span<const double> input, std::span<double> output) const {
        if (input.size() != dimensions() || output.size() != dimensions()) {
            throw std::invalid_argument("map points must match the integration dimension");
        }
    }

    [[nodiscard]] static double checked_jacobian(long double jacobian) {
        const double value = static_cast<double>(jacobian);
        if (!(value > 0) || !std::isfinite(value)) {
            throw std::overflow_error("map Jacobian is outside the double range");
        }
        return value;
    }

    [[nodiscard]] mapped_coordinate map_axis(std::size_t axis, double y) const {
        const auto& edges = axes_[axis];
        const auto count = edges.size() - 1;
        const double scaled = y * static_cast<double>(count);
        const auto bin = std::min(static_cast<std::size_t>(scaled), count - 1);
        const double left = edges[bin];
        const double right = edges[bin + 1];
        return {bin, std::lerp(left, right, scaled - static_cast<double>(bin)),
                static_cast<long double>(count) * (right - left)};
    }

    [[nodiscard]] mapped_coordinate inverse_axis(std::size_t axis, double x) const {
        const auto& edges = axes_[axis];
        if (!(x >= edges.front() && x <= edges.back())) {
            throw std::invalid_argument("physical point is outside the map");
        }
        const auto count = edges.size() - 1;
        const auto right = static_cast<std::size_t>(
            std::ranges::upper_bound(edges, x) - edges.begin());
        const auto bin = std::min(right - 1, count - 1);
        const double width = edges[bin + 1] - edges[bin];
        return {bin, (static_cast<double>(bin) + (x - edges[bin]) / width) /
                         static_cast<double>(count),
                static_cast<long double>(count) * width};
    }

    [[nodiscard]] training_data training_buffer() const {
        training_data data;
        data.reserve(dimensions());
        for (const auto& axis : axes_) {
            data.emplace_back(axis.size() - 1);
        }
        return data;
    }

    static void record(training_data& data, std::span<const std::size_t> bins, long double value) {
        const auto square = value * value;
        for (std::size_t axis = 0; axis < bins.size(); ++axis) {
            auto& measure = data[axis][bins[axis]];
            measure.sum_of_squares += square;
            ++measure.count;
        }
    }

    // Match Lepage's edge smoothing and logarithmic damping before equidistributing the scores.
    void train(const training_data& data, double alpha) {
        if (alpha == 0) {
            return;
        }
        for (std::size_t axis = 0; axis < dimensions(); ++axis) {
            const auto count = data[axis].size();
            if (count < 2) {
                continue;
            }
            std::vector<long double> averages(count);
            for (std::size_t bin = 0; bin < count; ++bin) {
                const auto& [sum, samples] = data[axis][bin];
                if (!std::isfinite(sum)) {
                    throw std::overflow_error("map training second moment overflowed");
                }
                if (samples != 0) {
                    averages[bin] = sum / samples;
                }
            }
            const auto largest = std::ranges::max(averages);
            if (largest == 0) {
                continue;
            }
            for (auto& value : averages) {
                value /= largest;
            }
            std::vector<long double> scores(count);
            for (std::size_t bin = 0; bin < count; ++bin) {
                const auto left = bin == 0 ? bin : bin - 1;
                const auto right = std::min(bin + 1, count - 1);
                scores[bin] = (averages[left] + 6 * averages[bin] + averages[right]) / 8;
            }
            const auto sum = std::accumulate(scores.begin(), scores.end(), 0.0L);
            for (auto& score : scores) {
                const auto p = std::clamp(score / sum, 1.0e-30L, 1.0L);
                score = p == 1 ? 1 : std::pow((p - 1) / std::log(p), alpha);
            }
            if (std::ranges::max(scores) > 0 && !std::ranges::all_of(
                    scores, [&](long double weight) { return weight == scores.front(); })) {
                axes_[axis] = rebin(axes_[axis], scores, count);
            }
        }
    }

    void resize(std::span<const std::size_t> bins) {
        for (std::size_t axis = 0; axis < dimensions(); ++axis) {
            const auto old_count = axes_[axis].size() - 1;
            if (old_count != bins[axis]) {
                axes_[axis] = rebin(axes_[axis], std::vector<long double>(old_count, 1), bins[axis]);
            }
        }
    }

    [[nodiscard]] static std::vector<double> rebin(const std::vector<double>& edges,
                                                   const std::vector<long double>& scores,
                                                   std::size_t count) {
        std::vector<double> result;
        if (count >= result.max_size()) {
            throw std::length_error("too many map bins");
        }
        result.reserve(count + 1);
        result.push_back(edges.front());
        const auto total = std::accumulate(scores.begin(), scores.end(), 0.0L);
        std::size_t bin = 0;
        long double lower = 0;
        for (std::size_t edge = 1; edge < count; ++edge) {
            const auto target = total * (static_cast<long double>(edge) / count);
            while (bin + 1 < scores.size() && lower + scores[bin] <= target) {
                lower += scores[bin++];
            }
            if (scores[bin] == 0) {
                break;
            }
            const auto fraction = std::clamp((target - lower) / scores[bin], 0.0L, 1.0L);
            const auto x = std::lerp(edges[bin], edges[bin + 1], static_cast<double>(fraction));
            if (result.back() < x && x < edges.back()) {
                result.push_back(x);
            }
        }
        result.push_back(edges.back());
        return result;
    }

    std::vector<std::vector<double>> axes_;
};

}  // namespace vegas

#endif
