// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_BENCHMARK_WORKLOAD_HPP
#define VEGAS_BENCHMARK_WORKLOAD_HPP

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace benchmark {

using clock = std::chrono::steady_clock;

struct integral {
    std::string_view name;
    std::size_t dimensions;
    std::size_t strata_per_axis;

    double operator()(std::span<const double> point) const {
        if (name == "smooth") {
            return std::exp(0.7 * std::accumulate(point.begin(), point.end(), 0.0));
        }
        if (name == "signed") {
            return (point[0] - 0.49) * point[1] * point[1];
        }
        double first = 0;
        double second = 0;
        for (const auto coordinate : point) {
            first += (coordinate - 0.23) * (coordinate - 0.23);
            second += (coordinate - 0.77) * (coordinate - 0.77);
        }
        return std::exp(-200 * first) + std::exp(-200 * second);
    }
};

inline integral named_integral(std::string_view name) {
    if (name == "smooth") {
        return {name, 3, 10};
    }
    if (name == "signed") {
        return {name, 2, 20};
    }
    if (name == "diagonal") {
        return {name, 4, 5};
    }
    throw std::invalid_argument("unknown benchmark case");
}

template <class Unsigned> Unsigned integer(std::string_view token) {
    Unsigned value{};
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (error != std::errc{} || end != token.data() + token.size()) {
        throw std::invalid_argument("expected an unsigned integer argument");
    }
    return value;
}

struct workload {
    integral function;
    std::uint32_t seed;
    std::size_t evaluations;
    unsigned warmup_iterations;
    unsigned production_iterations;
};

inline workload parse(int argc, char** argv) {
    if (argc != 6) {
        throw std::invalid_argument("usage: DRIVER CASE SEED NEVAL WARMUP_ITERATIONS PRODUCTION_ITERATIONS");
    }
    workload parameters{named_integral(argv[1]), integer<std::uint32_t>(argv[2]),
                        integer<std::size_t>(argv[3]), integer<unsigned>(argv[4]),
                        integer<unsigned>(argv[5])};
    if (parameters.evaluations < 2 || parameters.warmup_iterations == 0 ||
        parameters.production_iterations < 2) {
        throw std::invalid_argument(
            "need at least two points per iteration, one warm-up and two production iterations");
    }
    return parameters;
}

inline void write_run(std::size_t warmup_calls, std::size_t production_calls, clock::duration warmup,
                      clock::duration production) {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10) << warmup_calls << ' '
              << production_calls << ' ' << std::chrono::duration<double>(warmup).count() << ' '
              << std::chrono::duration<double>(production).count() << '\n';
}

inline void write_iteration(double value, double variance) {
    std::cout << value << ' ' << variance << '\n';
}

}  // namespace benchmark

#endif
