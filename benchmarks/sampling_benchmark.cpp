// SPDX-License-Identifier: GPL-3.0-or-later
// Four-dimensional analytic stand-in for the two Owens histogram channels.
#include <vegas/vegas.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>

#include "workload.hpp"

namespace {
using point = std::span<const double>;
constexpr std::size_t bins = 38;
constexpr double bin_volume = 2.5 * 1.6;
using spectrum = std::array<double, bins>;

struct event {
    double signed_value;
    double positive_value;
    std::size_t bin;
};

event evaluate(point x) {
    const double factor = (1 + x[1]) * (1 + x[2]) * (1 + x[3]);
    const double pt = 5 + 95 * x[0];
    const auto index = static_cast<std::size_t>((pt - 5) / 2.5);
    return {(x[0] - 0.49) * factor, (x[0] + 1) * factor, std::min(index, bins - 1)};
}

struct histogram {
    spectrum sum{}, squares{};

    void fill(std::size_t bin, double value) {
        sum[bin] += value;
        squares[bin] += value * value;
    }
};
}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 4) {
        throw std::invalid_argument("usage: sampling_benchmark MODE SEED [REPLAY_FILE]");
    }
    const std::string_view mode = argv[1];
    const auto seed = benchmark::integer<std::uint32_t>(argv[2]);
    const bool matched = mode == "matched" || mode.starts_with("matched-");
    // Keep the original "matched" mode as an alias for "matched-recompute".
    const auto policy = mode == "matched" ? "recompute" : (matched ? mode.substr(8) : mode);
    const std::array<vegas::interval, 4> box{{{0, 1}, {0, 1}, {0, 1}, {0, 1}}};
    // 170 map intervals per axis accommodate both the 10 and 17 stratum layouts.
    auto integ = matched ? vegas::integrator(vegas::adaptive_map(box, 170), seed)
                         : vegas::integrator(box, seed);
    vegas::integration_options opts;
    opts.iterations = 3;
    opts.evaluations = 20'000;
    opts.strata.assign(4, matched ? 10 : 5);
    if (matched) {
        opts.beta = 0;
    }
    const auto f = [](point x) { return evaluate(x).signed_value; };
    histogram a, b;
    std::ofstream replay;
    const auto training_start = benchmark::clock::now();
    const auto training = integ(f, opts);
    const auto start = benchmark::clock::now();
    opts.adapt = false;
    opts.iterations = 6;
    opts.evaluations = matched ? 167'042 : 200'000;
    opts.strata.clear();  // Let the policy select the production layout.
    if (policy == "recompute") {
        opts.stratification_policy = vegas::stratification_policy::recompute;
    } else if (policy == "automatic") {
        opts.stratification_policy = vegas::stratification_policy::automatic;
    }
    if (matched) {
        // Keep the production stream from the original matched-count comparison for all policies.
        integ.seed(seed ^ 0x8000'0000U);
    }
    if (argc == 4) {
        if (mode != "histogram") {
            throw std::invalid_argument("replay output requires histogram mode");
        }
        opts.evaluations = 2000;
        replay.exceptions(std::ios::failbit | std::ios::badbit);
        replay.open(argv[3]);
        replay << std::setprecision(17);
    }
    double checksum = 0;
    auto fill = [&](point x, double weight) {
        const auto e = evaluate(x);
        a.fill(e.bin, e.signed_value * weight / bin_volume);
        b.fill(e.bin, e.positive_value * weight / bin_volume);
        return e.signed_value;
    };
    auto evaluations = opts.iterations * opts.evaluations;
    if (mode == "scalar") {
        checksum = integ(f, opts).value();
    } else if (mode == "weighted") {
        const auto result = integ.integrate_weighted(
            [&](point x, auto s) {
                const double value = f(x);
                checksum += s.weight * value;
                return value;
            },
            opts);
        if (std::abs(checksum - result.value()) > 1e-12) {
            throw std::runtime_error("weighted checksum mismatch");
        }
    } else if (mode == "histogram" || policy == "preserve" || policy == "recompute" ||
               policy == "automatic") {
        const auto result = integ.integrate_weighted(
            [&](point x, auto s) {
                if (replay.is_open()) {
                    replay << x[0] << ' ' << x[1] << ' ' << x[2] << ' ' << x[3] << ' ' << s.weight << '\n';
                }
                return fill(x, s.weight);
            },
            opts);
        checksum = result.value();
        evaluations = result.evaluations;
    } else if (mode == "batch_weighted") {
        const auto result = integ.integrate_batch_weighted(
            1,
            [&](const auto& batch, auto out) {
                for (std::size_t i = 0; i < batch.size(); ++i) {
                    out[i] = fill(batch.point(i), batch.weight(i));
                }
            },
            opts);
        checksum = result.value();
    } else if (mode == "sample") {
        integ.sample([&](point x, auto s) { checksum += s.weight * fill(x, s.weight); },
                     vegas::sampling_options::from(opts));
    } else if (mode == "batch") {
        integ.sample_batch(
            [&](const auto& batch) {
                for (std::size_t i = 0; i < batch.size(); ++i) {
                    checksum += batch.weight(i) * fill(batch.point(i), batch.weight(i));
                }
            },
            vegas::sampling_options::from(opts));
    } else if (mode == "vector") {
        const auto result = integ.integrate_vector(
            1 + 2 * bins,
            [](point x, auto out) {
                const auto e = evaluate(x);
                std::ranges::fill(out, 0.0);
                out[0] = e.signed_value;
                out[1 + e.bin] = e.signed_value / bin_volume;
                out[1 + bins + e.bin] = e.positive_value / bin_volume;
            },
            opts);
        checksum = result.value();
        for (std::size_t i = 0; i < bins; ++i) {
            a.sum[i] = result.value(1 + i);
            b.sum[i] = result.value(1 + bins + i);
        }
    } else {
        throw std::invalid_argument("unknown sampling mode");
    }
    const auto elapsed = std::chrono::duration<double>(benchmark::clock::now() - start).count();
    const bool preserve = opts.stratification_policy == vegas::stratification_policy::preserve;
    const auto expected = matched ? (preserve ? std::array{10, 10, 10, 10} : std::array{17, 17, 17, 17})
                                  : (preserve ? std::array{5, 5, 5, 5} : std::array{13, 13, 12, 12});
    if (!std::ranges::equal(integ.strata(), expected)) {
        throw std::runtime_error("unexpected production layout");
    }
    const auto train_seconds = std::chrono::duration<double>(start - training_start).count();
    std::cout << std::setprecision(17) << training.evaluations << ' ' << train_seconds << ' '
              << evaluations << ' ' << elapsed << ' '
              << checksum << '\n';
    for (std::size_t i = 0; i < bins; ++i) {
        std::cout << a.sum[i] << ' ' << b.sum[i] << ' ' << std::sqrt(a.squares[i]) << ' '
                  << std::sqrt(b.squares[i]) << '\n';
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
