// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_SAMPLING_HPP
#define VEGAS_SAMPLING_HPP

#include <cstddef>
#include <span>
#include <vector>

namespace vegas {

/// Select the stratum layout and allocation at the start of a frozen call.
/// Adaptive training is unchanged. An explicit layout takes precedence over balancing.
enum class stratification_policy {
    preserve,   ///< Keep existing strata and deviations. Reject a conflicting explicit layout.
    recompute,  ///< Plan again and discard learned deviations even if the layout is unchanged.
    automatic   ///< Replan on a new per-pass budget. Keep deviations if the layout is unchanged.
};

/// Options for one integration call.
struct integration_options {
    std::size_t iterations = 10;           ///< Number of iterations in this call.
    std::size_t evaluations = 1000;        ///< Exact budget for each iteration.
    double alpha = 0.5;                    ///< Importance-map damping. Zero disables grid updates.
    double beta = 0.75;                    ///< Exponent of stratum standard deviation in allocation.
    double adaptive_fraction = 0.75;       ///< Maximum share of each budget assigned by variance.
    bool adapt = true;                     ///< Update the map and the stratum variances.
    std::size_t batch_size = 4096;         ///< Maximum number of points in a batch callback.
    std::size_t adaptation_component = 0;  ///< Component used to train both adaptive mechanisms.
    std::vector<std::size_t> strata;       ///< Optional explicit cell counts along each axis.
    /// Policy for production with adapt=false.
    vegas::stratification_policy stratification_policy = vegas::stratification_policy::preserve;
};

/// Sampling always freezes the importance map after initialization.
struct sampling_options {
    std::size_t iterations = 1;       ///< Number of independent passes to average.
    std::size_t evaluations = 1000;   ///< Exact number of points per pass.
    std::size_t batch_size = 4096;    ///< Maximum number of points in each view.
    double beta = 0.75;               ///< Exponent for allocating points across strata.
    double adaptive_fraction = 0.75;  ///< Fraction available for variance-based allocation.
    std::vector<std::size_t> strata;  ///< Optional explicit cell counts along each axis.
    /// Same layout and allocation policy as frozen integration.
    vegas::stratification_policy stratification_policy = vegas::stratification_policy::preserve;

    /// Copy the budget and allocation settings. Sampling always disables adaptation.
    [[nodiscard]] static sampling_options from(const integration_options& options) {
        return {options.iterations, options.evaluations, options.batch_size, options.beta,
                options.adaptive_fraction, options.strata, options.stratification_policy};
    }
};

/// Metadata for one point. The weight includes the average over all iterations.
struct sample_info {
    double weight;             ///< Multiply by the unweighted integrand to obtain this point's contribution.
    std::size_t iteration;     ///< Zero-based pass number within this call.
    std::size_t stratum;       ///< Zero-based index in the full layout.
    std::size_t stratum_size;  ///< All points in this stratum in this pass, including other batches.
};

/// Counts returned by a successful sampling call.
struct sampling_result {
    std::size_t evaluations;  ///< Total points across all iterations.
    std::size_t iterations;   ///< Number of passes.
    std::size_t strata;       ///< Number of strata per pass.
};

/// Borrowed point-major data valid only for the duration of the batch callback.
/// Indices start at zero and must be smaller than the batch size.
/// A batch can contain parts of several strata.
class sample_batch_view {
public:
    /// Number of points in this view, including a possible short final batch.
    [[nodiscard]] std::size_t size() const noexcept { return weights_.size(); }
    /// Number of coordinates per point.
    [[nodiscard]] std::size_t dimensions() const noexcept { return dim_; }
    /// Zero-based pass shared by the whole batch.
    [[nodiscard]] std::size_t iteration() const noexcept { return iteration_; }
    /// Coordinates of point i.
    [[nodiscard]] std::span<const double> point(std::size_t i) const noexcept {
        return coordinates_.subspan(i * dim_, dim_);
    }
    /// Full integration weight of point i, including the pass average.
    [[nodiscard]] double weight(std::size_t i) const noexcept { return weights_[i]; }
    /// Global stratum index for point i within this pass.
    [[nodiscard]] std::size_t stratum(std::size_t i) const noexcept { return strata_[i]; }
    /// Total count for that stratum over the whole pass.
    [[nodiscard]] std::size_t stratum_size(std::size_t i) const noexcept { return counts_[stratum(i)]; }
    /// Copy the metadata for point i.
    [[nodiscard]] sample_info info(std::size_t i) const noexcept {
        return {weight(i), iteration_, stratum(i), stratum_size(i)};
    }
    /// All coordinates in point-major order.
    [[nodiscard]] std::span<const double> coordinates() const noexcept { return coordinates_; }
    /// One integration weight per point.
    [[nodiscard]] std::span<const double> weights() const noexcept { return weights_; }

private:
    friend class integrator;
    sample_batch_view(std::size_t dim, std::size_t iteration, std::span<const double> coordinates,
                      std::span<const double> weights, std::span<const std::size_t> strata,
                      std::span<const std::size_t> counts)
        : dim_(dim), iteration_(iteration), coordinates_(coordinates), weights_(weights), strata_(strata),
          counts_(counts) {}

    std::size_t dim_;
    std::size_t iteration_;
    std::span<const double> coordinates_;
    std::span<const double> weights_;
    std::span<const std::size_t> strata_;
    std::span<const std::size_t> counts_;
};

}  // namespace vegas

#endif
