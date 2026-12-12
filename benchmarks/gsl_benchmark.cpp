// SPDX-License-Identifier: GPL-3.0-or-later
#include <gsl/gsl_errno.h>
#include <gsl/gsl_monte_vegas.h>
#include <gsl/gsl_rng.h>

#include <exception>
#include <memory>
#include <utility>
#include <vector>

#include "workload.hpp"

namespace {

struct integrand_context {
    benchmark::integral function;
    std::size_t calls = 0;
};

double evaluate(double* point, std::size_t dimensions, void* parameters) {
    auto& context = *static_cast<integrand_context*>(parameters);
    ++context.calls;
    return context.function({point, dimensions});
}

}  // namespace

int main(int argc, char** argv) try {
    const auto run = benchmark::parse(argc, argv);
    gsl_set_error_handler_off();

    const auto start = benchmark::clock::now();
    const auto dim = run.function.dimensions;
    std::vector<double> lower(dim, 0);
    std::vector<double> upper(dim, 1);
    integrand_context context{run.function};
    gsl_monte_function function{evaluate, dim, &context};
    const std::unique_ptr<gsl_rng, decltype(&gsl_rng_free)> engine(gsl_rng_alloc(gsl_rng_mt19937),
                                                                   gsl_rng_free);
    const std::unique_ptr<gsl_monte_vegas_state, decltype(&gsl_monte_vegas_free)> state(
        gsl_monte_vegas_alloc(dim), gsl_monte_vegas_free);
    if (!state || !engine) {
        throw std::runtime_error("could not allocate GSL VEGAS state or RNG");
    }
    gsl_rng_set(engine.get(), run.seed);
    gsl_monte_vegas_params parameters{};
    gsl_monte_vegas_params_get(state.get(), &parameters);
    const auto integrate = [&] {
        gsl_monte_vegas_params_set(state.get(), &parameters);
        double result{}, error{};
        const int status =
            gsl_monte_vegas_integrate(&function, lower.data(), upper.data(), dim, run.evaluations,
                                      engine.get(), state.get(), &result, &error);
        if (status != GSL_SUCCESS) {
            throw std::runtime_error(gsl_strerror(status));
        }
        gsl_monte_vegas_params_get(state.get(), &parameters);
    };
    parameters.iterations = run.warmup_iterations;
    integrate();
    const auto warmup_calls = context.calls;
    const auto trained = benchmark::clock::now();

    // Reset the running estimate once and freeze the trained grid at the same budget.
    parameters.stage = 1;
    parameters.alpha = 0;
    parameters.iterations = 1;
    std::vector<std::pair<double, double>> iterations;
    iterations.reserve(run.production_iterations);
    for (std::size_t i = 0; i < run.production_iterations; ++i) {
        integrate();
        double value{}, error{};
        gsl_monte_vegas_runval(state.get(), &value, &error);
        iterations.emplace_back(value, error * error);
        parameters.stage = 3;
    }
    const auto finished = benchmark::clock::now();

    benchmark::write_run(warmup_calls, context.calls - warmup_calls, trained - start, finished - trained);
    for (const auto& [value, variance] : iterations) {
        benchmark::write_iteration(value, variance);
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
