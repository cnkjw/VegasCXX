// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/detail/statistics.hpp>
#include <vegas/detail/stratification.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <numeric>

#include "check.hpp"

int main() {
    using vegas::detail::chi_square_probability;
    check(std::isnan(chi_square_probability(0, 0)), "Q is undefined for zero degrees of freedom");
    check_close(chi_square_probability(0, 3), 1, 0);
    check_close(chi_square_probability(0.8, 1), std::erfc(std::sqrt(0.4)), 1e-14);
    check_close(chi_square_probability(5.99, 2), std::exp(-5.99 / 2), 1e-14);
    check_close(chi_square_probability(18.307038053275146, 10), 0.05, 1e-14);
    check_close(chi_square_probability(std::numeric_limits<double>::infinity(), 4), 0, 0);

    vegas::integration_result scalar;
    scalar.iterations = {{{1.0}, {1.0}, 8}, {{3.0}, {4.0}, 8}};
    vegas::detail::summarize(scalar, true);
    check(scalar.weighted && scalar.degrees_of_freedom == 1, "weighted scalar summary");
    check_close(scalar.value(), 1.4, 1e-14);
    check_close(scalar.cov(0, 0), 0.8, 1e-14);
    check_close(scalar.chi_square, 0.8, 1e-14);

    vegas::integration_result equal;
    equal.iterations = scalar.iterations;
    vegas::detail::summarize(equal, false);
    check(!equal.weighted && equal.degrees_of_freedom == 1, "unweighted scalar summary");
    check_close(equal.value(), 2, 1e-14);
    check_close(equal.cov(0, 0), 1.25, 1e-14);
    check_close(equal.chi_square, 0.8, 1e-14);

    vegas::integration_result vector;
    vector.iterations = {{{1, 4}, {2, 0.6, 0.6, 3}, 20},
                         {{3, -1}, {4, -0.5, -0.5, 2}, 20}};
    vegas::detail::summarize(vector, true);
    check(vector.weighted && vector.degrees_of_freedom == 2, "correlated GLS summary");
    check_close(vector.value(0), 1.09603201, 1e-8);
    check_close(vector.value(1), 1.18906302, 1e-8);
    check_close(vector.cov(0, 1), 0.06102034, 1e-8);
    check(vector.cov(0, 1) == vector.cov(1, 0), "combined covariance is symmetric");
    check_close(vector.chi_square, 5.735245081693899, 1e-13);
    check_close(vector.q, 0.05683388632888809, 1e-14);

    vegas::integration_result redundant;
    redundant.iterations = {{{1, 3}, {1, 2, 2, 4}, 10},
                            {{3, 7}, {4, 8, 8, 16}, 10}};
    vegas::detail::summarize(redundant, true);
    check(redundant.degrees_of_freedom == 1, "a redundant component adds no chi-square mode");
    check_close(redundant.value(0), 1.4, 1e-14);
    check_close(redundant.value(1), 3.8, 1e-14);
    check_close(redundant.cov(0, 1), 1.6, 1e-14);

    vegas::integration_result mixed;
    mixed.iterations = {{{0}, {0}, 8}, {{2}, {4}, 8}};
    vegas::detail::summarize(mixed, true);
    check(!mixed.weighted, "an iteration with a zero error does not dominate a noisy estimate");
    check_close(mixed.value(), 1, 1e-14);
    check_close(mixed.standard_error(), 1, 1e-14);

    const auto strata = vegas::detail::balanced_strata(3, 36);
    check(strata == std::vector<std::size_t>{4, 3, 3}, "balanced strata fill the available budget");
    const std::array deviations{0.0, 10.0, 0.0};
    const auto assigned = vegas::detail::allocate_samples(19, 0.75, 0.75, deviations);
    check(assigned == std::vector<std::size_t>{2, 15, 2}, "base budget plus proportional allocation");
    const auto equal_budget = vegas::detail::allocate_samples(10, 0.75, 0, deviations);
    check(equal_budget == std::vector<std::size_t>{4, 3, 3}, "integer uniform budget");
    check_throws<std::invalid_argument>([] {
        (void)vegas::detail::count_strata(std::array<std::size_t, 2>{50, 100}, 500);
    });
}
