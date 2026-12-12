// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_INTEGRATOR_HPP
#define VEGAS_INTEGRATOR_HPP

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <vegas/adaptive_map.hpp>
#include <vegas/detail/statistics.hpp>
#include <vegas/detail/stratification.hpp>
#include <vegas/result.hpp>
#include <vegas/xoshiro256pp.hpp>

namespace vegas {

/// Options for one integration call.
struct integration_options {
    std::size_t iterations = 10;    ///< Number of iterations in this call.
    std::size_t evaluations = 1000; ///< Exact budget for each iteration.
    double alpha = 0.5;             ///< Importance-map damping. Zero disables grid updates.
    double beta = 0.75;             ///< Exponent of stratum standard deviation in allocation.
    double adaptive_fraction = 0.75; ///< Maximum share of each budget assigned by variance.
    bool adapt = true;               ///< Update the map and the stratum variances.
    std::size_t batch_size = 4096;    ///< Maximum number of points in a batch callback.
    std::size_t adaptation_component = 0; ///< Component used to train both adaptive mechanisms.
    std::vector<std::size_t> strata;       ///< Optional explicit cell counts along each axis.
};

/// Stateful VEGAS+ integrator for finite boxes.
/// A successful call advances its random stream and retains its trained sampling state.
class integrator {
public:
    /// Start with a uniform map and choose the map resolution from the evaluation budget.
    explicit integrator(std::span<const interval> region, std::uint64_t seed = 0)
        : grid_(region, 1), engine_(seed), automatic_grid_(true) {}

    explicit integrator(std::initializer_list<interval> region, std::uint64_t seed = 0)
        : integrator(std::span<const interval>{region.begin(), region.size()}, seed) {}

    /// Start with a caller-supplied grid and use its bin counts.
    explicit integrator(adaptive_map grid, std::uint64_t seed = 0)
        : grid_(std::move(grid)), engine_(seed), automatic_grid_(false) {}

    /// Inspect or copy the current importance map.
    [[nodiscard]] const adaptive_map& grid() const noexcept { return grid_; }

    /// Inspect the current stratum counts per axis. Empty before the first successful call.
    [[nodiscard]] std::span<const std::size_t> strata() const noexcept { return strata_; }

    /// Reseed the random stream while retaining the trained sampling state.
    void seed(std::uint64_t value = 0) noexcept { engine_.seed(value); }

    /// Integrate a scalar callable with signature double(std::span<const double>).
    template <class Function>
        requires std::invocable<Function&, std::span<const double>> &&
                 std::convertible_to<std::invoke_result_t<Function&, std::span<const double>>, double>
    integration_result operator()(Function&& function, const integration_options& options = {}) {
        return integrate_vector(
            1,
            [&](std::span<const double> point, std::span<double> output) {
                output[0] = std::invoke(function, point);
            },
            options);
    }

    /// Integrate several functions evaluated at the same points.
    /// The callback writes every component to its output view for each point.
    template <class Function>
        requires std::invocable<Function&, std::span<const double>, std::span<double>>
    integration_result integrate_vector(std::size_t components, Function&& function,
                                        const integration_options& options = {}) {
        const auto dim = grid_.dimensions();
        return integrate_batch(
            components,
            [&](std::size_t points, std::span<const double> input, std::span<double> output) {
                for (std::size_t i = 0; i < points; ++i) {
                    std::invoke(function, input.subspan(i * dim, dim),
                                output.subspan(i * components, components));
                }
            },
            options);
    }

    /// Integrate a callback invoked as `f(point_count, coordinates, values)`.
    /// Both views are row-major, with one coordinate per axis and one output per component.
    /// The callback fills all output entries before returning. Views expire at return.
    template <class Function>
        requires std::invocable<Function&, std::size_t, std::span<const double>, std::span<double>>
    integration_result integrate_batch(std::size_t components, Function&& function,
                                       const integration_options& options = {}) {
        const auto dim = grid_.dimensions();
        validate(components, options);
        auto layout = choose_strata(options);
        const auto cells = detail::count_strata(layout, options.evaluations / 2);
        auto deviations = layout == strata_ ? deviations_ : std::vector<double>(cells);
        auto grid = grid_;
        if (automatic_grid_ && (options.adapt || strata_.empty())) {
            constexpr std::size_t max_bins = 1000;
            const auto limit = std::clamp(options.evaluations / 10, std::size_t{1}, max_bins);
            std::vector<std::size_t> bins(dim, limit);
            for (std::size_t axis = 0; axis < dim; ++axis) {
                const auto count = layout[axis];
                if (count <= max_bins) {
                    bins[axis] = std::max(std::size_t{1}, limit / count) * count;
                }
            }
            grid.resize(bins);
        }
        auto engine = engine_;
        const auto capacity = std::min(options.batch_size, options.evaluations);
        const bool train_map = options.adapt && options.alpha > 0;
        batch_buffers buffer(capacity, dim, components, train_map);
        integration_result result;
        result.iterations.reserve(options.iterations);
        for (std::size_t iteration = 0; iteration < options.iterations; ++iteration) {
            const auto counts = detail::allocate_samples(options.evaluations,
                                                         options.adaptive_fraction,
                                                         options.beta, deviations);
            result.iterations.push_back(run_iteration(
                function, components, options, layout, counts, grid, deviations, engine, buffer));
            result.evaluations += options.evaluations;
        }
        detail::summarize(result, options.adapt);

        grid_ = std::move(grid);
        engine_ = engine;
        strata_ = std::move(layout);
        deviations_ = std::move(deviations);
        return result;
    }

private:
    // Workspace is bounded by the batch size, even when one stratum spans several batches.
    struct batch_buffers {
        batch_buffers(std::size_t capacity, std::size_t dim, std::size_t components, bool train)
            : coordinates(size_product(capacity, dim)),
              values(size_product(capacity, components)), jacobians(capacity),
              bins(train ? coordinates.size() : 0) {}

        std::vector<double> coordinates;
        std::vector<double> values;
        std::vector<double> jacobians;
        std::vector<std::size_t> bins;
    };

    // Multivariate Welford update within one stratum.
    struct moments {
        explicit moments(std::size_t n) : mean(n), squares(n * n), delta(n) {}

        void add(std::span<const double> value, double jacobian) {
            ++count;
            const auto factor = 1.0L / count;
            for (std::size_t i = 0; i < mean.size(); ++i) {
                if (!std::isfinite(value[i])) {
                    throw std::domain_error("integrand must fill each component with a finite value");
                }
                const auto mapped = static_cast<long double>(value[i]) * jacobian;
                delta[i] = mapped - mean[i];
                mean[i] += factor * delta[i];
            }
            for (std::size_t i = 0; i < mean.size(); ++i) {
                const auto scaled = (1 - factor) * delta[i];
                for (std::size_t j = 0; j <= i; ++j) {
                    squares[i * mean.size() + j] += scaled * delta[j];
                }
            }
        }

        void clear() {
            count = 0;
            std::ranges::fill(mean, 0.0L);
            std::ranges::fill(squares, 0.0L);
        }

        std::size_t count = 0;
        std::vector<long double> mean;
        std::vector<long double> squares;
        std::vector<long double> delta;
    };

    [[nodiscard]] static std::size_t size_product(std::size_t a, std::size_t b) {
        if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
            throw std::length_error("integration workspace or total evaluation count is too large");
        }
        return a * b;
    }

    void validate(std::size_t components, const integration_options& options) const {
        if (grid_.dimensions() == 0 || components == 0 || options.iterations == 0 ||
            options.evaluations < 2 || options.batch_size == 0 ||
            options.adaptation_component >= components ||
            !(options.alpha >= 0) || !std::isfinite(options.alpha) ||
            !(options.beta >= 0) || !std::isfinite(options.beta) ||
            !(options.adaptive_fraction >= 0 && options.adaptive_fraction < 1)) {
            throw std::invalid_argument("invalid integration options or dimensions");
        }
        (void)size_product(options.iterations, options.evaluations);
        (void)size_product(components, components);
    }

    [[nodiscard]] std::vector<std::size_t> choose_strata(const integration_options& options) const {
        if (!options.strata.empty()) {
            if (options.strata.size() != grid_.dimensions()) {
                throw std::invalid_argument("strata must specify a count for each axis");
            }
            if (!options.adapt && !strata_.empty() && strata_ != options.strata) {
                throw std::invalid_argument("cannot change the stratum layout of a frozen run");
            }
            return options.strata;
        }
        if (!options.adapt && !strata_.empty()) {
            return strata_;
        }
        const auto reserved = options.beta > 0
            ? detail::scaled_count(options.evaluations, options.adaptive_fraction) : 0;
        const auto cells = std::max(std::size_t{1}, (options.evaluations - reserved) / 2);
        return detail::balanced_strata(grid_.dimensions(), cells);
    }

    static void next_cell(std::span<std::size_t> cell, std::span<const std::size_t> strata) {
        for (std::size_t axis = 0; axis < cell.size(); ++axis) {
            if (++cell[axis] < strata[axis]) {
                break;
            }
            cell[axis] = 0;
        }
    }

    template <class Function>
    static iteration_result run_iteration(Function& function, std::size_t components,
                                          const integration_options& options,
                                          std::span<const std::size_t> layout,
                                          std::span<const std::size_t> counts, adaptive_map& grid,
                                          std::span<double> deviations, xoshiro256pp& engine,
                                          batch_buffers& buffer) {
        const auto dim = layout.size();
        const auto capacity = buffer.jacobians.size();
        const auto adapt_index = options.adaptation_component;
        const bool train_map = !buffer.bins.empty();
        auto training = train_map ? grid.training_buffer() : adaptive_map::training_data{};
        const bool train_strata = options.adapt && options.beta > 0;
        const auto volume = 1.0L / counts.size();

        std::vector<std::size_t> cell(dim);
        std::size_t generating_cell = 0;
        std::size_t left_in_cell = counts.front();
        std::size_t reducing_cell = 0;
        std::vector<long double> mean(components);
        std::vector<long double> covariance(components * components);
        moments current(components);
        for (std::size_t remaining = options.evaluations; remaining > 0;) {
            const auto points = std::min(capacity, remaining);
            remaining -= points;
            for (std::size_t point = 0; point < points; ++point) {
                long double jacobian = 1;
                for (std::size_t axis = 0; axis < dim; ++axis) {
                    const auto y = (static_cast<double>(cell[axis]) + engine.uniform_open()) /
                                   static_cast<double>(layout[axis]);
                    const auto coordinate = grid.map_axis(axis, y);
                    const auto index = point * dim + axis;
                    buffer.coordinates[index] = coordinate.value;
                    jacobian *= coordinate.jacobian;
                    if (train_map) {
                        buffer.bins[index] = coordinate.bin;
                    }
                }
                buffer.jacobians[point] = adaptive_map::checked_jacobian(jacobian);
                if (--left_in_cell == 0 && ++generating_cell < counts.size()) {
                    left_in_cell = counts[generating_cell];
                    next_cell(cell, layout);
                }
            }
            const auto input = std::span<const double>{buffer.coordinates}.first(points * dim);
            const auto output = std::span<double>{buffer.values}.first(points * components);
            std::ranges::fill(output, std::numeric_limits<double>::quiet_NaN());
            std::invoke(function, points, input, output);
            for (std::size_t point = 0; point < points; ++point) {
                const auto values = output.subspan(point * components, components);
                const auto jacobian = buffer.jacobians[point];
                current.add(values, jacobian);
                if (train_map) {
                    const auto bins = std::span<const std::size_t>{buffer.bins}.subspan(point * dim, dim);
                    adaptive_map::record(training, bins,
                                         jacobian * static_cast<long double>(values[adapt_index]));
                }
                if (current.count != counts[reducing_cell]) {
                    continue;
                }
                const auto variance_factor = (volume / current.count) * (volume / (current.count - 1));
                for (std::size_t i = 0; i < components; ++i) {
                    mean[i] += volume * current.mean[i];
                    for (std::size_t j = 0; j <= i; ++j) {
                        const auto index = i * components + j;
                        covariance[index] += variance_factor * current.squares[index];
                    }
                }
                if (train_strata) {
                    const auto variance = current.squares[adapt_index * components + adapt_index] /
                                          (current.count - 1);
                    deviations[reducing_cell] = detail::finite_result(std::sqrt(variance));
                }
                ++reducing_cell;
                current.clear();
            }
        }
        if (train_map) {
            grid.train(training, options.alpha);
        }
        iteration_result result;
        result.evaluations = options.evaluations;
        result.mean.resize(components);
        result.covariance.resize(components * components);
        for (std::size_t i = 0; i < components; ++i) {
            result.mean[i] = detail::finite_result(mean[i]);
            for (std::size_t j = 0; j <= i; ++j) {
                const auto value = detail::finite_result(covariance[i * components + j]);
                result.covariance[i * components + j] = result.covariance[j * components + i] = value;
            }
        }
        return result;
    }

    adaptive_map grid_;
    xoshiro256pp engine_;
    bool automatic_grid_;
    std::vector<std::size_t> strata_;
    std::vector<double> deviations_;
};

}  // namespace vegas

#endif
