# User guide

## Include and link

Add `include/` to the compiler's include path and include `<vegas/vegas.hpp>`.
The headers require C++23 and use the standard library. With CMake, consume the
same `vegas::vegas` interface target from a subdirectory or an installed package.

```cmake
find_package(vegas CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE vegas::vegas)
```

## Train, then estimate

```cpp
#include <vegas/vegas.hpp>

#include <cmath>
#include <iostream>
#include <span>

int main() {
    vegas::integrator integrate({{0, 1}, {-1, 1}}, 42);
    const auto f = [](std::span<const double> x) {
        return std::exp(-x[0] * x[0] - x[1] * x[1]);
    };

    vegas::integration_options options;
    options.iterations = 6;
    options.evaluations = 20'000;
    (void)integrate(f, options);

    options.adapt = false;
    options.iterations = 8;
    const auto result = integrate(f, options);
    std::cout << result.value() << " +/- " << result.standard_error()
              << " (Q = " << result.q << ")\n";
}
```

Each call fixes a stratum layout. Within each iteration it also fixes the map
and allocation. It updates the map and variance-based allocation between
iterations when adaptation is enabled. Training calls and production
calls return separate statistical summaries. A production call advances the
random stream and keeps the map and learned stratum deviations fixed. Its sample
budget may change as long as every stratum can retain two samples.

Automatic stratification balances the number of cells per axis. To concentrate
strata along selected axes, set `options.strata` to one positive count per axis
while training. For instance, `{32, 4}` makes 128 cells and needs at least 256
evaluations per iteration. Automatic remapping and a new stratum layout can be
selected during another adaptive call. When the layout changes, the previous
stratum deviations no longer apply.

Set `alpha = 0` to keep the importance grid fixed during training or `beta = 0`
to give every stratum an equal share of the budget, up to integer rounding.
A frozen call with `beta = 0` uses uniform allocation on the existing layout.
The squared transformed integrand and stratum deviation are computed from
`adaptation_component`. The default is component zero.

| Python `vegas` | VegasCXX |
| --- | --- |
| `nitn` and `neval` | `iterations` and `evaluations` |
| `alpha`, `beta`, and `neval_frac` | `alpha`, `beta`, and `adaptive_fraction` |
| `nstrat` | `strata` |
| `adapt=False` | `adapt = false` |
| `lbatchintegrand` | `integrate_batch` with point-major buffers |
| `RAvg`, `RAvgArray` | `integration_result` |

## Vector and batch integrands

`integrate_vector` calls the function once per point. Write the same number of
outputs at every point, in the order used by the result's mean and covariance.

```cpp
const auto result = integrate.integrate_vector(
    2,
    [](std::span<const double> x, std::span<double> out) {
        out[0] = std::exp(-x[0] * x[0] - x[1] * x[1]);
        out[1] = x[0] * out[0];
    },
    options);
const double covariance = result.cov(0, 1);
```

`integrate_batch` invokes a function on up to `options.batch_size` points at once.
Input entry `point * dimensions + axis` is a coordinate. Output entry
`point * components + component` holds the corresponding integrand value.
For the same two-dimensional box and two output components:

```cpp
const auto result = integrate.integrate_batch(
    2,
    [](std::size_t count, std::span<const double> x, std::span<double> out) {
        for (std::size_t point = 0; point < count; ++point) {
            const double x0 = x[2 * point];
            const double x1 = x[2 * point + 1];
            out[2 * point] = std::exp(-x0 * x0 - x1 * x1);
            out[2 * point + 1] = x0 * out[2 * point];
        }
    },
    options);
```

Input and output views are valid for the duration of the callback. The callback
must fill all output entries with finite values and complete any work on those
views before returning. It can evaluate points in parallel and place their
values in the same row order. Give each concurrent integration its own
integrator instance.

## Stream weighted events

Use [weighted sampling](sampling.md) for external histograms. Python
`random()` and `random_batch()` each stream one iteration. The corresponding
C++ methods `sample()` and `sample_batch()` accept multiple iterations and
include the average in each weight. To return an integral and fill histograms
on the same points, use `integrate_weighted()` with `adapt = false`.

## Reuse a map or a random stream

Copy `integrate.grid()` to reuse a trained map as a value, or construct one from
explicit bin edges using `vegas::adaptive_map::from_edges`. A new integrator
initialized with a map retains its supplied bins and starts with uniform
stratum weights. Copy the full integrator to preserve both adaptation mechanisms
and the RNG position. Call `seed` on either copy to use a different stream.

Use `adaptive_map::adapt_to_samples` to pretrain a map on known physical points
and their integrand values. The points are stored row by row. The public
`map` and `inverse` methods each return the forward Jacobian of the coordinate
transformation, useful when inspecting a map or drawing samples externally.

`vegas::xoshiro256pp` is a standard uniform random bit generator. It supports a
64-bit seed, uniform doubles, and the reference jumps by $2^{128}$ and $2^{192}$
steps. Copy an engine and jump to place streams at widely separated positions.
The default seed for both the engine and integrator is zero. Changing the batch
size preserves the sequence and reduction order for a deterministic callback.

## Other integration regions

Each limit must be finite and its interval must have positive finite width.
For a non-box region, write the integrand as a transformation of a finite box
and multiply by the Jacobian of the user's transformation. VegasCXX supplies
its own importance-map Jacobian internally. An indicator function on a
bounding box is another option when the region occupies a sizable fraction of it.

Invalid options and points outside a map raise `std::invalid_argument`. A
nonfinite integrand value raises `std::domain_error`, and overflow in the
Jacobian or statistical calculations raises `std::overflow_error`. A failed
call leaves the integrator's sampling state unchanged.
