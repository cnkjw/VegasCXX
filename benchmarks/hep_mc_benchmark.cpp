// SPDX-License-Identifier: GPL-3.0-or-later
#include <hep/mc/vegas.hpp>

#include <exception>
#include <random>
#include <vector>

#include "workload.hpp"

int main(int argc, char** argv) try {
    const auto run = benchmark::parse(argc, argv);

    const auto start = benchmark::clock::now();
    auto integrand = hep::make_integrand<double>(
        [&](const hep::mc_point<double>& point) { return run.function(point.point()); },
        run.function.dimensions);
    const auto checkpoint = hep::vegas(
        integrand, std::vector<std::size_t>(run.warmup_iterations, run.evaluations),
        hep::make_vegas_chkpt<double>(128, 1.5, std::mt19937(run.seed)), [](const auto&) { return true; });
    const auto frozen_pdf = checkpoint.pdf();
    auto generator = checkpoint.generator();
    const auto trained = benchmark::clock::now();

    std::vector<hep::vegas_result<double>> iterations;
    iterations.reserve(run.production_iterations);
    for (std::size_t i = 0; i < run.production_iterations; ++i) {
        iterations.push_back(hep::vegas_iteration(integrand, run.evaluations, frozen_pdf, generator));
    }
    const auto finished = benchmark::clock::now();

    if (checkpoint.results().size() != run.warmup_iterations) {
        throw std::runtime_error("hep-mc warm-up ended early");
    }
    const auto count_calls = [](const auto& results) {
        std::size_t calls = 0;
        for (const auto& iteration : results) {
            calls += iteration.calls();
        }
        return calls;
    };
    benchmark::write_run(count_calls(checkpoint.results()), count_calls(iterations), trained - start,
                         finished - trained);
    for (const auto& iteration : iterations) {
        benchmark::write_iteration(iteration.value(), iteration.variance());
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
