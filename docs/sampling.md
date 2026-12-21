# Weighted sampling and histograms

Use `integrate_weighted` to fill a histogram and estimate an integral from the
same evaluations. Use `sample` to stream events when the application handles
all the statistics. Both use the same sampling state as ordinary production.

## Fill while integrating

This program integrates $x_0 x_1$ over the unit square and bins the result
in $x_0$. The two bins have exact integrals $1/16$ and $3/16$.

```cpp
#include <vegas/vegas.hpp>

#include <array>
#include <iostream>
#include <span>

int main() {
    vegas::integrator integ({{0, 1}, {0, 1}}, 42);
    vegas::integration_options opts;
    opts.iterations = 5;
    opts.evaluations = 20'000;
    auto f = [](std::span<const double> x) { return x[0] * x[1]; };
    (void)integ(f, opts);

    opts.adapt = false;
    std::array<double, 2> bins{};
    const auto result = integ.integrate_weighted(
        [&](auto x, const vegas::sample_info& s) {
            const double value = f(x);
            bins[x[0] >= 0.5] += value * s.weight;
            return value;
        },
        opts);
    std::cout << bins[0] << " + " << bins[1] << " = " << result.value()
              << " +/- " << result.standard_error() << '\n';
}
```

**Return the raw integrand.** Apply the weight exactly once to each external
contribution. For rejected points return zero. For a density, divide the
external contribution by the appropriate bin volume. With full coverage,
summing the bin integrals recovers the scalar estimate up to rounding.
A grid of perturbative coefficients can use the same weight on each
coefficient while the callback returns the physical integrand.

All three weighted integration methods require explicit `integration_options`
with `adapt = false`. An adaptive call can combine iterations using precision
matrices that become available only after sampling. A frozen call averages
iterations equally, so the full weight is available at each point.
The existing result flag `weighted` refers to precision weighting of iterations
and stays false in frozen production.

## Choose an interface

| Integrator method | Callback | Returns |
| --- | --- | --- |
| `sample(fn, sampling_opts)` | `fn(x, info)` | `sampling_result` |
| `sample_batch(fn, sampling_opts)` | `fn(batch)` | `sampling_result` |
| `integrate_weighted(fn, opts)` | `fn(x, info)` returns a scalar | `integration_result` |
| `integrate_vector_weighted(n, fn, opts)` | `fn(x, info, out)` | `integration_result` |
| `integrate_batch_weighted(n, fn, opts)` | `fn(batch, out)` | `integration_result` |

A sampling call ignores callback return values and skips integral statistics.
Its result records the total evaluations, iterations and number of strata per
iteration. The default `sampling_options` draws one pass of 1000 points with
a batch limit of 4096. Copy settings with `sampling_options::from(opts)` to
reuse the budget, batch size, explicit strata, stratification policy, `beta`
and `adaptive_fraction`.
Sampling always freezes adaptation. Each stratum needs at least two points
per iteration, including when the budget changes after training.

For example, starting from the trained integrator and options above, take a
fresh stream of weighted batches.

```cpp
double sum = 0;
const auto counts = integ.sample_batch(
    [&](const vegas::sample_batch_view& batch) {
        for (std::size_t i = 0; i < batch.size(); ++i) {
            sum += batch.weight(i) * f(batch.point(i));
        }
    },
    vegas::sampling_options::from(opts));
```

A batch contains points from one iteration. Use `coordinates()` and
`weights()` for contiguous spans, or access one point with `point(i)` and
its metadata with `info(i)`. Coordinate $d$ of point $i$ is at
`i * batch.dimensions() + d`. Write all finite, unweighted outputs at
`i * n + component` for a batch and `component` for a single point.
For example, estimate two correlated integrals from the same points.

```cpp
const auto both = integ.integrate_batch_weighted(
    2,
    [&](const auto& batch, std::span<double> out) {
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const auto x = batch.point(i);
            out[2 * i] = f(x);
            out[2 * i + 1] = x[0] * f(x);
        }
    },
    opts);
```

All views and callback references expire on return. Copy a `sample_info` by
value if needed. Finish parallel work on the views before returning and
synchronize external writes or merge thread-local histograms. Give concurrent
calls separate integrators.

## Weight and variance

For $T$ iterations, $H$ strata of equal volume in the unit box and $n_{th}$
points assigned to stratum $h$ in iteration $t$, point $i$ carries

$$
w_{thi} = \frac{J_{thi}}{T H n_{th}}.
$$

$J$ includes the physical integration volume and the importance map.
The weight already includes the iteration average. The integrand may have
either sign. A weight that rounds to zero raises `std::underflow_error`.
A nonuniform map generally integrates a constant with sampling noise.

The pair `(iteration, stratum)` identifies one group, both indices starting
at zero. Groups are contiguous and may span several batches. Keep the group
open until all `stratum_size` points have arrived. For bin $b$ let $q_i$ be
$w_{thi} f(x_{thi})$ inside the bin and zero elsewhere. Use the **full**
$n=n_{th}$, including all zero contributions. The estimated variance of the
bin integral is

$$
\widehat{\mathrm{Var}}(I_b)
= \sum_{t,h}\frac{n\sum_i q_i^2-(\sum_i q_i)^2}{n-1}.
$$

Prefer a centered online variance accumulator for numerical stability.
A histogram's sum of squared weights alone cannot reproduce this error.
For covariance among a small number of observables, use vector integration.

## State and storage

A successful call consumes a fresh stream. To compare two methods point for
point, copy the full integrator **before** either call and use identical
budgets and allocation settings. A first frozen call initializes a layout.
Subsequent frozen calls preserve the trained map. By default they also keep
the layout and learned deviations. To change the layout when increasing the
budget, set the [production policy](guide.md#production-stratification)
before calling `integrate_weighted` or copying the options for sampling.

```cpp
opts.evaluations = 200'000;
opts.strata.clear();
opts.stratification_policy = vegas::stratification_policy::automatic;
auto sampling = vegas::sampling_options::from(opts);
```

Changing the layout discards the old deviations. Use `recompute` to discard
them even on the same layout. Copy the integrator first if you will need
the original allocation again. Cell indices are local to a layout.
An exception leaves the integrator unchanged. External fills already performed
by the callback survive. Use temporary accumulators and merge on success
if the application needs rollback.

The ordinary integration specialization contains no sampling metadata buffers.
For a batch capacity $B$ the sampling modes store $B$ stratum indices.
Standalone sampling reuses the Jacobian buffer for weights and skips output
storage. Synchronous integration keeps a separate array of $B$ weights for
the callback and uses the original Jacobians for its moment estimates.
Neither interface stores a history of points.

See [comparison and reproduction instructions](sampling-validation.md).
