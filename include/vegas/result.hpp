// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_RESULT_HPP
#define VEGAS_RESULT_HPP

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vegas {

/// Mean and estimated sampling covariance of one integration iteration.
struct iteration_result {
    std::vector<double> mean;       ///< Mean estimate in component order.
    std::vector<double> covariance; ///< Row-major square matrix in component order.
    std::size_t evaluations = 0;   ///< Actual number of integrand evaluations.

    /// Integral estimate for one component.
    [[nodiscard]] double value(std::size_t component = 0) const { return mean.at(component); }

    /// Estimated sampling covariance between two components.
    [[nodiscard]] double cov(std::size_t row, std::size_t column) const {
        if (row >= mean.size() || column >= mean.size()) {
            throw std::out_of_range("result covariance index is outside the component range");
        }
        return covariance.at(row * mean.size() + column);
    }

    /// One-sigma sampling error, the square root of the diagonal covariance.
    [[nodiscard]] double standard_error(std::size_t component = 0) const {
        return std::sqrt(cov(component, component));
    }
};

/// Statistics aggregated over one integrator call.
struct integration_result : iteration_result {
    std::vector<iteration_result> iterations; ///< The estimates used in this summary.
    double chi_square = 0;                  ///< Consistency statistic across iterations.
    std::size_t degrees_of_freedom = 0;     ///< Degrees of freedom from resolved covariance modes.
    double q = std::numeric_limits<double>::quiet_NaN(); ///< Chi-square survival probability.
    bool weighted = false; ///< True when the result uses inverse covariance weighting.
};

}  // namespace vegas

#endif
