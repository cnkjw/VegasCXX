// SPDX-License-Identifier: GPL-3.0-or-later
#include <vegas/vegas.hpp>

#include <exception>
#include <vector>

#include "workload.hpp"

int main(int argc, char** argv) try {
    const auto run = benchmark::parse(argc, argv);

    const auto start = benchmark::clock::now();
    const std::vector<vegas::interval> bounds(run.function.dimensions, {0, 1});
    vegas::integrator integrate(bounds, run.seed);
    vegas::integration_options options;
    options.iterations = run.warmup_iterations;
    options.evaluations = run.evaluations;
    options.strata.assign(run.function.dimensions, run.function.strata_per_axis);
    const auto warmup = integrate(run.function, options);
    const auto trained = benchmark::clock::now();

    options.adapt = false;
    options.iterations = run.production_iterations;
    const auto result = integrate(run.function, options);
    const auto finished = benchmark::clock::now();

    if (warmup.iterations.size() != run.warmup_iterations) {
        throw std::runtime_error("VegasCXX warm-up ended early");
    }
    benchmark::write_run(warmup.evaluations, result.evaluations, trained - start, finished - trained);
    for (const auto& iteration : result.iterations) {
        benchmark::write_iteration(iteration.mean.front(), iteration.covariance.front());
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
