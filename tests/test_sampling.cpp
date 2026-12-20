// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/sampling.hpp>
#include <vegas/vegas.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "check.hpp"

static void test_volume_and_counts() {
    vegas::integrator integ(vegas::adaptive_map({{-1, 1}, {2, 6}}, 4), 31);
    vegas::sampling_options options;
    options.iterations = 3;
    options.evaluations = 19;
    options.strata = {2, 2};
    options.batch_size = 1;
    std::array<std::size_t, 12> seen{};
    double sum = 0;
    const auto result = integ.sample(
        [&](auto x, const vegas::sample_info& s) {
            check(s.iteration < 3 && s.stratum < 4, "global metadata in range");
            check(x.size() == 2 && x[0] >= -1 && x[0] <= 1 && x[1] >= 2 && x[1] <= 6, "box bounds");
            const auto cell = (x[0] >= 0 ? 1U : 0U) + (x[1] >= 4 ? 2U : 0U);
            check(cell == s.stratum, "first axis varies fastest");
            check(s.stratum_size == (cell == 3 ? 4U : 5U), "uneven allocation across batches");
            check_close(s.weight, 8.0 / (3 * 4 * s.stratum_size), 1e-16);
            ++seen.at(4 * s.iteration + cell);
            sum += s.weight;
        },
        options);
    check(result.strata == 4 && result.iterations == 3 && result.evaluations == 57, "sampling totals");
    for (std::size_t i = 0; i < seen.size(); ++i) {
        check(seen[i] == (i % 4 == 3 ? 4U : 5U), "each pass has a full allocation");
    }
    check_close(sum, 8, 1e-14);
}

static void test_map_and_batches() {
    // The two strata coincide with map bins, so their Jacobians are known exactly.
    vegas::integrator source(vegas::adaptive_map::from_edges({{0, 0.25, 1}}), 35);
    vegas::integration_options train;
    train.strata = {2};
    train.alpha = 0;
    train.evaluations = 80;
    train.iterations = 2;
    (void)source([](auto x) { return x[0] < 0.25 ? 0.0 : x[0]; }, train);
    train.strata.clear();
    train.batch_size = 17;
    auto opts = vegas::sampling_options::from(train);
    check(opts.batch_size == train.batch_size, "preserve batch limit");
    auto scalar = source;
    std::vector<double> coordinates;
    std::vector<vegas::sample_info> metadata;
    scalar.sample(
        [&](auto x, auto s) {
            const bool first = x[0] < 0.25;
            check(s.stratum == (first ? 0U : 1U), "stratum computed in mapped coordinates");
            check(s.stratum_size == (first ? 10U : 70U), "reuse learned allocation");
            check_close(s.weight, (first ? 0.5 : 1.5) / (4 * s.stratum_size), 1e-17);
            coordinates.push_back(x[0]);
            metadata.push_back(s);
        },
        opts);
    check(metadata.size() == 160, "options copied from training");
    auto uniform = source;
    auto uniform_opts = opts;
    uniform_opts.beta = 0;
    uniform.sample([](auto, auto s) { check(s.stratum_size == 40, "uniform allocation"); }, uniform_opts);
    uniform_opts.strata = {4};
    check_throws<std::invalid_argument>([&] { uniform.sample([](auto, auto) {}, uniform_opts); });
    auto next = [](auto x) { return x[0]; };
    train.adapt = false;
    const auto reference = scalar(next, train);
    for (const auto size : {1U, 7U, 80U, 200U}) {
        auto batched = source;
        opts.batch_size = size;
        std::size_t seen = 0;
        batched.sample_batch(
            [&](const vegas::sample_batch_view& batch) {
                check(batch.size() > 0 && batch.size() <= size, "bounded batch");
                check(batch.dimensions() == 1 && batch.coordinates().size() == batch.size(), "batch shape");
                check(batch.weights().size() == batch.size(), "weight shape");
                for (std::size_t i = 0; i < batch.size(); ++i) {
                    const auto& s = metadata.at(seen);
                    check(batch.coordinates()[i] == coordinates[seen] &&
                              batch.point(i)[0] == coordinates[seen],
                          "stable coordinate stream");
                    check(batch.weights()[i] == s.weight && batch.weight(i) == s.weight &&
                              batch.iteration() == s.iteration && batch.stratum(i) == s.stratum &&
                              batch.stratum_size(i) == s.stratum_size,
                          "metadata independent of batch size");
                    ++seen;
                }
            },
            opts);
        check(seen == metadata.size(), "full stream");
        check(batched(next, train).mean == reference.mean, "same next random stream after sampling");
    }
}

static void test_failures() {
    vegas::integrator integ({{0, 1}}, 9);
    auto original = integ;
    vegas::sampling_options opts;
    opts.evaluations = 11;
    opts.iterations = 2;
    auto sink = [](auto, auto) {};
    check_throws<std::runtime_error>([&] {
        integ.sample(
            [](auto, auto s) {
                if (s.iteration == 1) {
                    throw std::runtime_error("stop in second pass");
                }
            },
            opts);
    });
    check(integ.strata().empty(), "failed call preserves original layout");
    opts.batch_size = 0;
    check_throws<std::invalid_argument>([&] { integ.sample(sink, opts); });
    opts.batch_size = 4;
    opts.strata = {6};
    check_throws<std::invalid_argument>([&] { integ.sample(sink, opts); });
    opts.strata.clear();
    opts.iterations = std::numeric_limits<std::size_t>::max();
    check_throws<std::length_error>([&] { integ.sample(sink, opts); });
    const auto f = [](auto x) { return x[0] * x[0]; };
    check(integ(f).mean == original(f).mean, "sampling failure preserves random stream");
    vegas::integrator tiny(vegas::adaptive_map({{0, std::numeric_limits<double>::denorm_min()}}, 1));
    check_throws<std::underflow_error>([&] { tiny.sample(sink); });
}

int main() {
    test_volume_and_counts();
    test_map_and_batches();
    test_failures();
}
