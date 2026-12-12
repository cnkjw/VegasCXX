// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_DETAIL_STATISTICS_HPP
#define VEGAS_DETAIL_STATISTICS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <vegas/result.hpp>

namespace vegas::detail {

/// Upper tail of the chi-square distribution via the regularized incomplete gamma.
inline double chi_square_probability(double statistic, std::size_t degrees) {
    if (degrees == 0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (statistic == 0 || std::isinf(statistic)) {
        return statistic == 0 ? 1 : 0;
    }
    const double shape = 0.5 * static_cast<double>(degrees);
    const double x = statistic * 0.5;
    const double prefactor = std::exp(shape * std::log(x) - x - std::lgamma(shape));
    constexpr double tolerance = 8 * std::numeric_limits<double>::epsilon();
    if (x < shape + 1) {
        double term = 1 / shape;
        double sum = term;
        for (double i = 1; term > tolerance * sum; ++i) {
            term *= x / (shape + i);
            sum += term;
        }
        return std::clamp(1 - prefactor * sum, 0.0, 1.0);
    }

    constexpr double tiny = std::numeric_limits<double>::min() / tolerance;
    double b = x + 1 - shape;
    double c = 1 / tiny;
    double d = 1 / b;
    double fraction = d;
    for (double i = 1; ; ++i) {
        const double a = i * (shape - i);
        b += 2;
        d = a * d + b;
        c = b + a / c;
        d = 1 / (std::abs(d) < tiny ? std::copysign(tiny, d) : d);
        if (std::abs(c) < tiny) {
            c = std::copysign(tiny, c);
        }
        const double change = c * d;
        fraction *= change;
        if (std::abs(change - 1) <= tolerance) {
            break;
        }
    }
    return std::clamp(prefactor * fraction, 0.0, 1.0);
}

struct inverse_result {
    std::vector<long double> elements;
    std::size_t rank = 0;
};

// Jacobi rotations retain correlations and let exactly redundant components share a mode.
inline inverse_result symmetric_inverse(std::vector<long double> matrix, std::size_t n) {
    inverse_result inverse{std::vector<long double>(n * n)};
    long double scale = 0;
    for (std::size_t i = 0; i < n; ++i) {
        scale = std::max(scale, matrix[i * n + i]);
    }
    if (scale == 0) {
        return inverse;
    }
    if (!std::isfinite(scale)) {
        throw std::overflow_error("statistical weights overflowed");
    }
    for (auto& value : matrix) {
        value /= scale;
    }
    std::vector<long double> vectors(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        vectors[i * n + i] = 1;
    }

    constexpr auto epsilon = std::numeric_limits<double>::epsilon();
    for (int sweep = 0; sweep < 64; ++sweep) {
        bool rotated = false;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                const auto cross = matrix[i * n + j];
                if (std::abs(cross) <= epsilon) {
                    continue;
                }
                rotated = true;
                const auto delta = (matrix[j * n + j] - matrix[i * n + i]) / (2 * cross);
                const auto tangent = std::copysign(1.0L, delta) /
                                     (std::abs(delta) + std::hypot(1.0L, delta));
                const auto cosine = 1 / std::hypot(1.0L, tangent);
                const auto sine = tangent * cosine;
                matrix[i * n + i] -= tangent * cross;
                matrix[j * n + j] += tangent * cross;
                matrix[i * n + j] = matrix[j * n + i] = 0;
                for (std::size_t row = 0; row < n; ++row) {
                    if (row != i && row != j) {
                        const auto first = matrix[row * n + i];
                        const auto second = matrix[row * n + j];
                        matrix[row * n + i] = matrix[i * n + row] = cosine * first - sine * second;
                        matrix[row * n + j] = matrix[j * n + row] = sine * first + cosine * second;
                    }
                    const auto first = vectors[row * n + i];
                    const auto second = vectors[row * n + j];
                    vectors[row * n + i] = cosine * first - sine * second;
                    vectors[row * n + j] = sine * first + cosine * second;
                }
            }
        }
        if (!rotated) {
            break;
        }
    }

    long double max_eigenvalue = 0;
    for (std::size_t i = 0; i < n; ++i) {
        max_eigenvalue = std::max(max_eigenvalue, matrix[i * n + i]);
    }
    const auto cutoff = 64 * epsilon * static_cast<long double>(n) * max_eigenvalue;
    for (std::size_t mode = 0; mode < n; ++mode) {
        const auto eigenvalue = matrix[mode * n + mode];
        if (eigenvalue <= cutoff) {
            continue;
        }
        ++inverse.rank;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                auto& element = inverse.elements[i * n + j];
                element += ((vectors[i * n + mode] * vectors[j * n + mode]) / eigenvalue) / scale;
                inverse.elements[j * n + i] = element;
            }
        }
    }
    return inverse;
}

inline long double row_product(std::span<const long double> matrix, std::size_t row,
                               std::span<const long double> vector) {
    return std::inner_product(vector.begin(), vector.end(),
                              matrix.begin() + row * vector.size(), 0.0L);
}

inline long double quadratic(std::span<const long double> matrix,
                             std::span<const long double> vector) {
    long double value = 0;
    for (std::size_t row = 0; row < vector.size(); ++row) {
        value += vector[row] * row_product(matrix, row, vector);
    }
    return std::max(0.0L, value);
}

inline double finite_result(long double number) {
    const auto value = static_cast<double>(number);
    if (!std::isfinite(value)) {
        throw std::overflow_error("integral statistics are outside the double range");
    }
    return value;
}

inline void summarize(integration_result& result, bool weighted) {
    const auto& history = result.iterations;
    const auto n = history.front().mean.size();
    const auto iterations = history.size();
    result.mean = history.front().mean;
    result.covariance = history.front().covariance;
    if (iterations == 1) {
        result.weighted = weighted;
        return;
    }

    const auto factor = 1.0L / iterations;
    std::vector<long double> center(n);
    std::vector<long double> scale(n);
    std::vector<bool> saw_zero(n);
    for (const auto& sample : history) {
        for (std::size_t i = 0; i < n; ++i) {
            center[i] += factor * sample.mean[i];
            scale[i] = std::max(scale[i], static_cast<long double>(sample.cov(i, i)));
            saw_zero[i] = saw_zero[i] || sample.cov(i, i) == 0;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        // A zero variance can also mean that samples missed the support of the function.
        if (saw_zero[i] && scale[i] > 0) {
            weighted = false;
        }
        scale[i] = scale[i] > 0 ? std::sqrt(scale[i]) : 1;
    }

    std::vector<long double> pooled(n * n);
    std::vector<long double> precision(n * n);
    std::vector<long double> rhs(n);
    std::vector<long double> offset(n);
    std::vector<inverse_result> weights;
    std::vector<long double> residual(n);
    std::size_t weight_ranks = 0;
    std::size_t largest_rank = 0;
    for (const auto& sample : history) {
        std::vector<long double> normalized(n * n);
        for (std::size_t i = 0; i < n; ++i) {
            residual[i] = (sample.mean[i] - center[i]) / scale[i];
            for (std::size_t j = 0; j <= i; ++j) {
                const auto index = i * n + j;
                const auto value = (static_cast<long double>(sample.covariance[index]) /
                                    scale[i]) / scale[j];
                normalized[index] = normalized[j * n + i] = value;
                pooled[index] += factor * value;
                pooled[j * n + i] = pooled[index];
            }
        }
        if (weighted) {
            auto& weight = weights.emplace_back(symmetric_inverse(std::move(normalized), n));
            weight_ranks += weight.rank;
            largest_rank = std::max(largest_rank, weight.rank);
            for (std::size_t i = 0; i < precision.size(); ++i) {
                precision[i] += weight.elements[i];
            }
            for (std::size_t i = 0; i < n; ++i) {
                rhs[i] += row_product(weight.elements, i, residual);
            }
        }
    }

    inverse_result combined;
    if (weighted) {
        combined = symmetric_inverse(std::move(precision), n);
        weighted = combined.rank >= largest_rank && combined.rank <= weight_ranks;
    }
    if (weighted) {
        result.degrees_of_freedom = weight_ranks - combined.rank;
        for (std::size_t i = 0; i < n; ++i) {
            offset[i] = row_product(combined.elements, i, rhs);
        }
    } else {
        const auto inverse_pooled = symmetric_inverse(pooled, n);
        result.degrees_of_freedom = (iterations - 1) * inverse_pooled.rank;
        combined.elements = std::move(pooled);
        for (auto& covariance : combined.elements) {
            covariance *= factor;
        }
        weights = {inverse_pooled};
    }
    result.weighted = weighted;
    long double chi_square = 0;
    for (std::size_t i = 0; i < iterations; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            residual[j] = (history[i].mean[j] - center[j]) / scale[j] - offset[j];
        }
        chi_square += quadratic(weights[weighted ? i : 0].elements, residual);
    }
    result.chi_square = static_cast<double>(chi_square);
    result.q = chi_square_probability(result.chi_square, result.degrees_of_freedom);
    for (std::size_t i = 0; i < n; ++i) {
        result.mean[i] = finite_result(center[i] + scale[i] * offset[i]);
        for (std::size_t j = 0; j <= i; ++j) {
            const auto value = finite_result((combined.elements[i * n + j] * scale[i]) * scale[j]);
            result.covariance[i * n + j] = result.covariance[j * n + i] = value;
        }
    }
}

}  // namespace vegas::detail

#endif
