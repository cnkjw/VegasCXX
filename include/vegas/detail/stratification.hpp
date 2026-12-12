// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_DETAIL_STRATIFICATION_HPP
#define VEGAS_DETAIL_STRATIFICATION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace vegas::detail {

inline std::size_t scaled_count(std::size_t count, long double fraction) {
    const auto scaled = count * fraction;
    return scaled < static_cast<long double>(count) ? static_cast<std::size_t>(scaled) : count;
}

inline std::size_t count_strata(std::span<const std::size_t> strata, std::size_t limit) {
    std::size_t product = 1;
    for (const auto count : strata) {
        if (count == 0 || product > limit / count) {
            throw std::invalid_argument("strata require at least two samples per cell");
        }
        product *= count;
    }
    return product;
}

inline std::vector<std::size_t> balanced_strata(std::size_t dimensions, std::size_t limit) {
    // Find the largest a^dimensions that fits, then replace as many a's by a+1 as possible.
    std::size_t lower = 1;
    std::size_t upper = limit;
    while (lower < upper) {
        const auto step = upper - lower;
        const auto side = lower + step / 2 + step % 2;
        std::size_t product = 1;
        for (std::size_t axis = 0; axis < dimensions && product <= limit; ++axis) {
            if (product > limit / side) {
                product = limit + 1;
            } else {
                product *= side;
            }
        }
        if (product <= limit) {
            lower = side;
        } else {
            upper = side - 1;
        }
    }
    std::vector<std::size_t> strata(dimensions, lower);
    auto product = count_strata(strata, limit);
    for (auto& count : strata) {
        const auto other_axes = product / count;
        if (other_axes > limit / (count + 1)) {
            break;
        }
        ++count;
        product = other_axes * count;
    }
    return strata;
}

inline std::vector<std::size_t> allocate_samples(std::size_t evaluations, double fraction,
                                                 double beta,
                                                 std::span<const double> deviations) {
    const auto cells = deviations.size();
    const auto largest = std::ranges::max(deviations);
    const auto adaptive = (beta > 0 && largest > 0 && cells > 1)
        ? std::min(scaled_count(evaluations, fraction), evaluations - 2 * cells)
        : 0;
    const auto base = evaluations - adaptive;
    std::vector<std::size_t> counts(cells, base / cells);
    for (std::size_t i = 0; i < base % cells; ++i) {
        ++counts[i];
    }
    if (adaptive == 0) {
        return counts;
    }

    std::vector<double> weights(cells);
    for (std::size_t i = 0; i < cells; ++i) {
        weights[i] = std::pow(deviations[i] / largest, beta);
    }
    const auto total = std::accumulate(weights.begin(), weights.end(), 0.0L);
    long double cumulative = 0;
    std::size_t allocated = 0;
    for (std::size_t i = 0; i + 1 < cells; ++i) {
        cumulative += weights[i];
        const auto through_cell = scaled_count(adaptive, cumulative / total);
        counts[i] += through_cell - allocated;
        allocated = through_cell;
    }
    counts.back() += adaptive - allocated;
    return counts;
}

}  // namespace vegas::detail

#endif
