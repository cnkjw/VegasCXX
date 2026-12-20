// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef VEGAS_DETAIL_SAMPLING_HPP
#define VEGAS_DETAIL_SAMPLING_HPP

#include <cstddef>
#include <vector>

namespace vegas::detail {

enum class sampling_mode { standard, sampling_only, weighted_integration };

// Sampling alone writes weights into the Jacobian buffer. Integration still needs
// the original Jacobians for the ordinary stratified moment calculations.
template <sampling_mode Mode> struct sample_storage {
    explicit sample_storage(std::size_t capacity)
        : strata(capacity), weights(Mode == sampling_mode::weighted_integration ? capacity : 0) {}

    std::size_t iteration = 0;
    std::vector<std::size_t> strata;
    std::vector<double> weights;
};

template <> struct sample_storage<sampling_mode::standard> {
    explicit sample_storage(std::size_t) {}
};

}  // namespace vegas::detail

#endif
