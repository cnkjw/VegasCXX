// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/vegas.hpp>

#include <algorithm>
#include <exception>

#include "workload.hpp"

int main(int argc, char** argv) try {
    const auto run = benchmark::parse(argc, argv);
    if (run.method != "plus" && run.method != "uniform") {
        throw std::invalid_argument("unknown stratification method");
    }

    const auto start = benchmark::clock::now();
    const std::vector<vegas::interval> bounds(run.function.dimensions, {0, 1});
    vegas::integrator integrate(bounds, run.seed);
    vegas::integration_options options;
    options.iterations = 1;
    options.strata.assign(run.function.dimensions, run.function.strata_per_axis);
    options.beta = run.method == "plus" ? 0.75 : 0;
    std::size_t training_calls = 0;
    for (const auto budget : run.training_budgets) {
        options.evaluations = budget;
        const auto used = integrate(run.function, options).evaluations;
        if (used != budget) {
            throw std::runtime_error("VegasCXX training iteration missed its budget");
        }
        training_calls += used;
    }
    const auto trained = benchmark::clock::now();

    options.adapt = false;
    options.iterations = run.production_iterations;
    options.evaluations = run.production_budget;
    const auto result = integrate(run.function, options);
    const auto error = result.standard_error();
    const auto finished = benchmark::clock::now();
    if (result.iterations.size() != run.production_iterations ||
        !std::ranges::all_of(result.iterations, [&](const auto& iteration) {
            return iteration.evaluations == run.production_budget;
        })) {
        throw std::runtime_error("VegasCXX production iterations missed their budget");
    }
    benchmark::write_result(result.value(), error, result.evaluations, training_calls,
                            trained - start, finished - trained, error);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
