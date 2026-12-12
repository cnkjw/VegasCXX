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
#include <vector>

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

template <class Unsigned>
Unsigned integer(std::string_view token) {
    Unsigned value{};
    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
    if (error != std::errc{} || end != token.data() + token.size()) {
        throw std::invalid_argument("expected an unsigned integer argument");
    }
    return value;
}

struct workload {
    integral function;
    std::string_view method;
    std::uint64_t seed;
    std::size_t production_iterations;
    std::size_t production_budget;
    std::vector<std::size_t> training_budgets;
};

inline workload parse(int argc, char** argv) {
    if (argc < 7) {
        throw std::invalid_argument(
            "usage: DRIVER CASE METHOD SEED PRODUCTION_ITERATIONS PRODUCTION_BUDGET TRAINING_BUDGET...");
    }
    workload parameters{named_integral(argv[1]), argv[2], integer<std::uint64_t>(argv[3]),
                        integer<std::size_t>(argv[4]), integer<std::size_t>(argv[5]), {}};
    if (parameters.production_iterations == 0 || parameters.production_budget < 2) {
        throw std::invalid_argument("production needs at least one iteration and two points per iteration");
    }
    for (int i = 6; i < argc; ++i) {
        const auto budget = integer<std::size_t>(argv[i]);
        if (budget < 2) {
            throw std::invalid_argument("a training iteration needs at least two points");
        }
        parameters.training_budgets.push_back(budget);
    }
    return parameters;
}

inline void write_result(double mean, double error, std::size_t production_calls,
                         std::size_t training_calls, clock::duration training,
                         clock::duration production, double native_error) {
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
              << mean << ' ' << error << ' ' << production_calls << ' ' << training_calls << ' '
              << std::chrono::duration<double>(training).count() << ' '
              << std::chrono::duration<double>(production).count() << ' ' << native_error << '\n';
}

}  // namespace benchmark

#endif
