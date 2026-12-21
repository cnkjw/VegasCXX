// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/vegas.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "check.hpp"

// Compilers can contract multiply-adds differently across template instantiations.
// The strict test also runs these checks with contraction disabled.
static void check_statistic(double a, double b) {
#ifdef VEGAS_TEST_EXACT
    check(a == b, "identical production statistics with contraction disabled");
#else
    check_close(a, b, 16 * std::numeric_limits<double>::epsilon() * std::max(std::abs(a), std::abs(b)));
#endif
}

static void compare_iteration(const vegas::iteration_result& a, const vegas::iteration_result& b) {
    check(a.evaluations == b.evaluations && a.mean.size() == b.mean.size() &&
              a.covariance.size() == b.covariance.size(),
          "same budget and shape");
    for (std::size_t i = 0; i < a.mean.size(); ++i) {
        check_statistic(a.mean[i], b.mean[i]);
    }
    for (std::size_t i = 0; i < a.covariance.size(); ++i) {
        check_statistic(a.covariance[i], b.covariance[i]);
    }
}

static void compare(const vegas::integration_result& a, const vegas::integration_result& b) {
    compare_iteration(a, b);
    check(a.iterations.size() == b.iterations.size() && a.degrees_of_freedom == b.degrees_of_freedom &&
              !a.weighted && !b.weighted,
          "same frozen summary");
    check_statistic(a.chi_square, b.chi_square);
    check_statistic(a.q, b.q);
    for (std::size_t i = 0; i < a.iterations.size(); ++i) {
        compare_iteration(a.iterations[i], b.iterations[i]);
    }
}

static void test_signed_histogram(vegas::stratification_policy policy) {
    vegas::integrator integ({{0, 1}, {0, 1}}, 46);
    vegas::integration_options options;
    options.iterations = 4;
    options.evaluations = 2000;
    options.strata = {7, 5};
    auto f = [](auto x) { return (x[0] - 0.5) * (1 + x[1]); };
    (void)integ(f, options);
    auto reference = integ;
    auto sampler = integ;
    auto vector_reference = integ;
    options.adapt = false;
    options.stratification_policy = policy;
    options.strata.clear();
    options.evaluations = 3001;
    options.batch_size = 9;
    const auto expected = reference(f, options);
    const auto edges = std::vector<double>(integ.grid().edges(0).begin(), integ.grid().edges(0).end());

    std::array<double, 8> bins{};
    const auto bin_index = [&](auto x) {
        return std::min(static_cast<std::size_t>(x[0] * bins.size()), bins.size() - 1);
    };
    const auto per_bin = vector_reference.integrate_vector(
        bins.size(),
        [&](auto x, auto out) {
            std::ranges::fill(out, 0.0);
            out[bin_index(x)] = f(x);
        },
        options);
    std::vector<double> weights;
    const auto actual = integ.integrate_weighted(
        [&](auto x, const vegas::sample_info& s) {
            const auto value = f(x);
            bins[bin_index(x)] += value * s.weight;
            weights.push_back(s.weight);
            return value;
        },
        options);
    compare(actual, expected);
    const auto layout = policy == vegas::stratification_policy::preserve ? std::array{7, 5}
                                                                         : std::array{19, 19};
    check(std::ranges::equal(integ.strata(), layout), "production layout follows the policy");
    check(weights.size() == actual.evaluations, "one callback per evaluation");
    check_close(std::accumulate(bins.begin(), bins.end(), 0.0), actual.value(), 1e-14);
    check_close(actual.value(), 0, 6 * actual.standard_error());
    check(bins.front() < 0 && bins.back() > 0, "opposite signs retained");
    check(std::ranges::equal(edges, integ.grid().edges(0)), "production preserves trained map");

    // Reconstruct every bin and the total variance independently from the exposed strata.
    std::array<double, 8> sampled{}, cell_sum{}, cell_squares{}, bin_variance{};
    std::size_t seen = 0;
    std::size_t count = 0;
    double sum = 0, squares = 0, variance = 0;
    sampler.sample(
        [&](auto x, auto s) {
            check(weights.at(seen++) == s.weight, "same weights on copied state");
            const double q = s.weight * f(x);
            const auto bin = bin_index(x);
            sampled[bin] += q;
            cell_sum[bin] += q;
            cell_squares[bin] += q * q;
            sum += q;
            squares += q * q;
            if (++count == s.stratum_size) {
                variance += (count * squares - sum * sum) / (count - 1);
                // Include zero contributions from the other bins in the count.
                for (std::size_t i = 0; i < bins.size(); ++i) {
                    bin_variance[i] += (count * cell_squares[i] - cell_sum[i] * cell_sum[i]) / (count - 1);
                }
                cell_sum.fill(0);
                cell_squares.fill(0);
                count = 0;
                sum = squares = 0;
            }
        },
        vegas::sampling_options::from(options));
    check(count == 0 && seen == weights.size(), "complete strata and sample stream");
    // The separate sums can round differently when a multiply-add is contracted.
    for (std::size_t i = 0; i < bins.size(); ++i) {
        check_close(sampled[i], bins[i], 1e-15);
        check_close(bins[i], per_bin.value(i), 1e-14);
        check_close(bin_variance[i], per_bin.cov(i, i), 1e-12 * per_bin.cov(i, i));
    }
    check_close(variance, actual.cov(0, 0), 1e-12 * actual.cov(0, 0));
    const auto next = reference(f, options);
    compare(integ(f, options), next);
    compare(sampler(f, options), next);
}

static void test_components() {
    vegas::integrator source({{-1, 1}, {0, 2}}, 123);
    vegas::integration_options options;
    options.adapt = false;
    options.iterations = 3;
    options.evaluations = 101;
    options.strata = {2, 4};
    auto f = [](auto x, auto out) {
        out[0] = x[0] * x[1];
        out[1] = std::fma(x[1], x[1], x[0]);  // Same rounding in scalar and vectorized callbacks.
    };
    auto baseline = source;
    const auto result = baseline.integrate_vector(2, f, options);
    for (const auto size : {1U, 13U, 200U}) {
        auto pointwise = source;
        auto batches = source;
        options.batch_size = size;
        std::array<double, 2> totals{};
        const auto one = pointwise.integrate_vector_weighted(
            2,
            [&](auto x, auto s, auto out) {
                f(x, out);
                totals[0] += out[0] * s.weight;
                totals[1] += out[1] * s.weight;
            },
            options);
        compare(one, result);
        std::array<double, 2> sums{};
        const auto many = batches.integrate_batch_weighted(
            2,
            [&](const auto& batch, auto out) {
                check(batch.size() <= size && batch.dimensions() == 2 &&
                          batch.coordinates().size() == 2 * batch.size() && out.size() == 2 * batch.size(),
                      "point-major buffers");
                for (std::size_t i = 0; i < batch.size(); ++i) {
                    f(batch.point(i), out.subspan(2 * i, 2));
                    sums[0] += out[2 * i] * batch.weight(i);
                    sums[1] += out[2 * i + 1] * batch.weight(i);
                }
            },
            options);
        compare(many, result);
        check_close(sums[0], totals[0], 1e-14);
        check_close(sums[1], totals[1], 1e-14);
        check_close(sums[0], result.value(0), 1e-14);
        check_close(sums[1], result.value(1), 1e-14);
    }
}

static void test_errors() {
    vegas::integrator integ({{0, 1}}, 15);
    auto before = integ;
    vegas::integration_options opts;
    opts.evaluations = 151;
    opts.iterations = 3;
    std::size_t calls = 0;
    auto f = [&](auto x, auto) {
        ++calls;
        return x[0];
    };
    check_throws<std::invalid_argument>([&] { integ.integrate_weighted(f, opts); });
    check(calls == 0, "reject adaptation before any fill");
    opts.adapt = false;
    check_throws<std::domain_error>(
        [&] { integ.integrate_vector_weighted(2, [](auto, auto, auto out) { out[0] = 1; }, opts); });
    check_throws<std::domain_error>([&] {
        integ.integrate_weighted([](auto, auto) { return std::numeric_limits<double>::infinity(); }, opts);
    });
    check_throws<std::runtime_error>([&] {
        integ.integrate_weighted(
            [&](auto x, auto s) {
                if (s.iteration == 1) {
                    throw std::runtime_error("stop");
                }
                return f(x, s);
            },
            opts);
    });
    check(integ.strata().empty() && calls == opts.evaluations, "rollback excludes external writes");
    compare(integ.integrate_weighted(f, opts), before.integrate_weighted(f, opts));
}

int main() {
    test_signed_histogram(vegas::stratification_policy::preserve);
    test_signed_histogram(vegas::stratification_policy::recompute);
    test_signed_histogram(vegas::stratification_policy::automatic);
    test_components();
    test_errors();
}
