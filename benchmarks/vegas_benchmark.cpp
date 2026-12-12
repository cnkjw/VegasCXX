// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/vegas.hpp>

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

template <class Unsigned>
Unsigned integer(std::string_view token) {
    Unsigned value{};
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (error != std::errc{} || end != token.data() + token.size()) {
        throw std::invalid_argument("expected an unsigned integer argument");
    }
    return value;
}

void run(int argc, char** argv) {
    if (argc < 7) {
        throw std::invalid_argument(
            "usage: vegas_benchmark CASE plus|uniform SEED PRODUCTION_ITERATIONS "
            "PRODUCTION_BUDGET TRAINING_BUDGET...");
    }
    const std::string_view name = argv[1];
    const std::string_view method = argv[2];
    std::size_t dimensions;
    std::size_t side;
    if (name == "smooth") {
        dimensions = 3;
        side = 10;
    } else if (name == "signed") {
        dimensions = 2;
        side = 20;
    } else if (name == "diagonal") {
        dimensions = 4;
        side = 5;
    } else {
        throw std::invalid_argument("unknown benchmark case");
    }
    if (method != "plus" && method != "uniform") {
        throw std::invalid_argument("unknown stratification method");
    }

    const std::vector<vegas::interval> bounds(dimensions, {0, 1});
    vegas::integrator integrate(bounds, integer<std::uint64_t>(argv[3]));
    vegas::integration_options options;
    options.iterations = 1;
    options.strata.assign(dimensions, side);
    options.beta = method == "plus" ? 0.75 : 0;
    const auto function = [&](auto x) {
        if (name == "smooth") {
            return std::exp(0.7 * std::accumulate(x.begin(), x.end(), 0.0));
        }
        if (name == "signed") {
            return (x[0] - 0.49) * x[1] * x[1];
        }
        double first = 0;
        double second = 0;
        for (const auto coordinate : x) {
            first += (coordinate - 0.23) * (coordinate - 0.23);
            second += (coordinate - 0.77) * (coordinate - 0.77);
        }
        return std::exp(-200 * first) + std::exp(-200 * second);
    };

    std::size_t training_evaluations = 0;
    for (int i = 6; i < argc; ++i) {
        options.evaluations = integer<std::size_t>(argv[i]);
        training_evaluations += integrate(function, options).evaluations;
    }
    options.adapt = false;
    options.iterations = integer<std::size_t>(argv[4]);
    options.evaluations = integer<std::size_t>(argv[5]);
    const auto result = integrate(function, options);
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << result.value() << ' ' << result.standard_error() << ' ' << result.evaluations
              << ' ' << training_evaluations << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
