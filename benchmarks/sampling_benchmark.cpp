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
    vegas::integrator integ({{0, 1}, {0, 1}, {0, 1}, {0, 1}}, seed);
    vegas::integration_options opts;
    opts.iterations = 3;
    opts.evaluations = 20'000;
    opts.strata = {5, 5, 5, 5};
    const auto f = [](point x) { return evaluate(x).signed_value; };
    (void)integ(f, opts);
    opts.adapt = false;
    opts.iterations = 6;
    opts.evaluations = 200'000;
    std::ofstream replay;
    if (argc == 4) {
        if (mode != "histogram") {
            throw std::invalid_argument("replay output requires histogram mode");
        }
        opts.evaluations = 2000;
        replay.exceptions(std::ios::failbit | std::ios::badbit);
        replay.open(argv[3]);
        replay << std::setprecision(17);
    }
    histogram a, b;
    double checksum = 0;
    auto fill = [&](point x, double weight) {
        const auto e = evaluate(x);
        a.fill(e.bin, e.signed_value * weight / bin_volume);
        b.fill(e.bin, e.positive_value * weight / bin_volume);
        return e.signed_value;
    };
    const auto start = benchmark::clock::now();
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
    } else if (mode == "histogram") {
        const auto result = integ.integrate_weighted(
            [&](point x, auto s) {
                if (replay.is_open()) {
                    replay << x[0] << ' ' << x[1] << ' ' << x[2] << ' ' << x[3] << ' ' << s.weight << '\n';
                }
                return fill(x, s.weight);
            },
            opts);
        checksum = result.value();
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
    std::cout << std::setprecision(17) << opts.iterations * opts.evaluations << ' ' << elapsed << ' '
              << checksum << '\n';
    for (std::size_t i = 0; i < bins; ++i) {
        std::cout << a.sum[i] << ' ' << b.sum[i] << ' ' << std::sqrt(a.squares[i]) << ' '
                  << std::sqrt(b.squares[i]) << '\n';
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
