// SPDX-License-Identifier: GPL-3.0-or-later
#include <hep/mc/vegas.hpp>

#include <exception>
#include <random>

#include "workload.hpp"

int main(int argc, char** argv) try {
    const auto run = benchmark::parse(argc, argv);
    if (run.method != "hep" || run.seed > std::mt19937::max()) {
        throw std::invalid_argument("expected method hep and a 32-bit seed");
    }

    const auto start = benchmark::clock::now();
    auto integrand = hep::make_integrand<double>([&](const hep::mc_point<double>& point) {
        return run.function(point.point());
    }, run.function.dimensions);
    const auto checkpoint = hep::vegas(
        integrand, run.training_budgets,
        hep::make_vegas_chkpt<double>(128, 1.5, std::mt19937(run.seed)),
        [](const auto&) { return true; });
    const auto frozen_pdf = checkpoint.pdf();
    auto generator = checkpoint.generator();
    const auto trained = benchmark::clock::now();

    std::vector<hep::vegas_result<double>> iterations;
    iterations.reserve(run.production_iterations);
    double sum = 0;
    double variance_sum = 0;
    std::size_t production_calls = 0;
    for (std::size_t i = 0; i < run.production_iterations; ++i) {
        const auto& iteration = iterations.emplace_back(
            hep::vegas_iteration(integrand, run.production_budget, frozen_pdf, generator));
        if (iteration.calls() != run.production_budget) {
            throw std::runtime_error("hep-mc production iteration missed its budget");
        }
        sum += iteration.value();
        variance_sum += iteration.variance();
        production_calls += iteration.calls();
    }
    // Propagate the within-iteration errors by the same convention as the other solvers.
    const auto mean = sum / static_cast<double>(run.production_iterations);
    const auto error = std::sqrt(variance_sum) / static_cast<double>(run.production_iterations);
    const auto finished = benchmark::clock::now();

    if (checkpoint.results().size() != run.training_budgets.size()) {
        throw std::runtime_error("hep-mc training ended early");
    }
    std::size_t training_calls = 0;
    for (std::size_t i = 0; i < run.training_budgets.size(); ++i) {
        const auto calls = checkpoint.results()[i].calls();
        if (calls != run.training_budgets[i]) {
            throw std::runtime_error("hep-mc training iteration missed its budget");
        }
        training_calls += calls;
    }
    const auto native = hep::accumulate<hep::weighted_equally>(iterations.begin(), iterations.end());
    benchmark::write_result(mean, error, production_calls, training_calls,
                            trained - start, finished - trained, native.error());
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
