// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/vegas.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

#include "check.hpp"

static void test_scalar() {
    vegas::integrator constant(vegas::adaptive_map({{0, 2}, {0, 4}}, 4), 123);
    vegas::integration_options options;
    options.iterations = 3;
    options.evaluations = 100;
    options.adapt = false;
    options.strata = {2, 4};
    const auto exact = constant([](auto) { return 5.0; }, options);
    check_close(exact.value(), 40, 1e-14);
    check_close(exact.standard_error(), 0, 0);
    check(exact.evaluations == 300 && exact.iterations.size() == 3, "exact evaluation budget");
    check(std::isnan(exact.q), "zero variance yields no Q");

    const std::vector<vegas::interval> bounds(12, {0, 1});
    vegas::integrator polynomial(bounds, 911);
    options.adapt = true;
    options.strata.clear();
    options.iterations = 5;
    options.evaluations = 6000;
    auto f = [](std::span<const double> x) {
        return std::inner_product(x.begin(), x.end(), x.begin(), 0.0);
    };
    const auto warmup = polynomial(f, options);
    check(warmup.weighted && warmup.degrees_of_freedom == 4, "adaptive scalar result is weighted");
    options.adapt = false;
    const auto production = polynomial(f, options);
    check_close(production.value(), 4.0, 6 * production.standard_error());
    check(production.evaluations == 30000 && !production.weighted, "calls have separate results");
    check(production.q >= 0 && production.q <= 1, "valid scalar Q");
    check_throws<std::out_of_range>([&] { (void)production.cov(0, 1); });
}

static void test_vector() {
    vegas::integrator integrator({{0, 1}}, 78);
    vegas::integration_options options;
    options.iterations = 6;
    options.evaluations = 4000;
    const auto result = integrator.integrate_vector(3, [](auto x, auto out) {
        out[0] = x[0];
        out[1] = 2 * x[0] + 1;
        out[2] = 0;
    }, options);
    check_close(result.value(0), 0.5, 6 * result.standard_error());
    check_close(result.value(1), 2, 6 * result.standard_error(1));
    check_close(result.value(2), 0, 0);
    check_close(result.standard_error(2), 0, 0);
    check(result.cov(0, 1) != 0, "shared samples produce correlated integral estimates");

    vegas::integrator negative({{-1, 1}}, 78);
    options.adapt = false;
    const auto centered = negative.integrate_vector(2, [](auto x, auto out) {
        out[0] = x[0];
        out[1] = -2 * x[0];
    }, options);
    check_close(centered.value(), 0, 6 * centered.standard_error());
    check_close(centered.value(1), -2 * centered.value(0), 1e-14);
    check_close(centered.cov(0, 1), -2 * centered.cov(0, 0), 1e-18);
    check(centered.degrees_of_freedom == 5, "rank-aware frozen vector diagnostics");
}

static void test_batches() {
    vegas::integrator scalar({{0, 1}, {0, 1}}, 81);
    vegas::integration_options options;
    options.iterations = 4;
    options.evaluations = 37;
    options.strata = {2, 2};
    const auto reference = scalar([](auto x) { return x[0] - x[1] * x[1]; }, options);
    for (const auto batch_size : {1U, 5U, 100U}) {
        vegas::integrator batched({{0, 1}, {0, 1}}, 81);
        options.batch_size = batch_size;
        std::size_t seen = 0;
        const auto result = batched.integrate_batch(1, [&](auto count, auto input, auto out) {
            check(count <= batch_size && input.size() == 2 * count && out.size() == count,
                  "row-major batch shape");
            seen += count;
            for (std::size_t i = 0; i < count; ++i) {
                out[i] = input[2 * i] - input[2 * i + 1] * input[2 * i + 1];
            }
        }, options);
        check(result.evaluations == seen && seen == 148, "partial batches retain all evaluations");
        check(result.mean == reference.mean && result.covariance == reference.covariance,
              "batch boundaries preserve sampling and statistics");
    }
}

static void test_reuse_and_errors() {
    vegas::integrator stateful(vegas::adaptive_map({{0, 1}}, 1), 246);
    vegas::integration_options options;
    options.iterations = 1;
    options.evaluations = 80;
    options.strata = {4};
    options.alpha = 0;
    auto active_quarter = [](auto x) { return x[0] >= 0.75 ? x[0] : 0.0; };
    (void)stateful(active_quarter, options);
    options.adapt = false;
    options.strata.clear();
    std::size_t active = 0;
    const auto frozen = stateful([&](auto x) {
        active += x[0] >= 0.75;
        return active_quarter(x);
    }, options);
    check(active == 65, "frozen run reuses learned allocation with a two-point minimum");
    check_close(frozen.value(), 7.0 / 32, 6 * frozen.standard_error());

    auto copy = stateful;
    check_throws<std::domain_error>([&] {
        (void)stateful([](auto) { return std::numeric_limits<double>::infinity(); }, options);
    });
    check_throws<std::runtime_error>([&] {
        std::size_t calls = 0;
        (void)stateful([&](auto) {
            if (++calls == 75) {
                throw std::runtime_error("callback was interrupted");
            }
            return 1.0;
        }, options);
    });
    check_throws<std::domain_error>([&] {
        (void)stateful.integrate_vector(2, [](auto x, auto out) { out[0] = x[0]; }, options);
    });
    check(stateful(active_quarter, options).mean == copy(active_quarter, options).mean,
          "a failed call does not advance the random stream");

    vegas::integrator transactional({{0, 1}}, 12);
    auto before = transactional;
    auto training = options;
    training.iterations = 2;
    training.adapt = true;
    training.alpha = 0.5;
    std::size_t steps = 0;
    check_throws<std::runtime_error>([&] {
        (void)transactional([&](auto x) {
            if (++steps == training.evaluations + 1) {
                throw std::runtime_error("second iteration failed");
            }
            return active_quarter(x);
        }, training);
    });
    check(transactional.strata().empty() &&
              std::ranges::equal(transactional.grid().edges(0), before.grid().edges(0)),
          "an interrupted call rolls back completed adaptation passes");
    check(transactional(active_quarter, options).mean == before(active_quarter, options).mean,
          "an interrupted training call preserves the stream");

    options.strata = {8};
    check_throws<std::invalid_argument>([&] { (void)stateful(active_quarter, options); });
    options.strata.clear();
    options.evaluations = 1;
    check_throws<std::invalid_argument>([&] { (void)stateful(active_quarter, options); });
    options.evaluations = 7;
    check_throws<std::invalid_argument>([&] { (void)stateful(active_quarter, options); });
    options.evaluations = 80;
    options.adapt = true;
    options.adaptation_component = 1;
    check_throws<std::invalid_argument>([&] { (void)stateful(active_quarter, options); });

    const vegas::adaptive_map fitted = vegas::adaptive_map::from_edges({{0, 0.1, 0.2, 1}});
    vegas::integrator resumed(fitted, 7);
    options.adaptation_component = 0;
    options.adapt = false;
    options.evaluations = 5000;
    options.strata = {3};
    const auto remapped = resumed([](auto) { return 1.0; }, options);
    check(std::ranges::equal(resumed.grid().edges(0), fitted.edges(0)), "construction reuses grid");
    check_close(remapped.value(), 1.0, 6 * remapped.standard_error() + 1e-14);
}

int main() {
    test_scalar();
    test_vector();
    test_batches();
    test_reuse_and_errors();
}
