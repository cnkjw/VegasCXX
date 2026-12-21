# VegasCXX

[![Documentation](https://img.shields.io/badge/docs-online-blue?logo=sphinx)](https://cnkjw.github.io/VegasCXX/)
[![Documentation build](https://github.com/cnkjw/VegasCXX/actions/workflows/docs.yml/badge.svg?branch=master)](https://github.com/cnkjw/VegasCXX/actions/workflows/docs.yml)

VegasCXX is a C++23, header-only VEGAS+ integrator with zero external library
dependencies. It uses the `vegas` namespace and combines an adaptive importance
map with variance-based allocation of evaluations across strata.

- Integrate scalar or vector functions over finite boxes, one point or one batch at a time.
- Train a grid and stratum allocation, then [choose a production layout](docs/guide.md#production-stratification).
- [Stream weighted samples or fill histograms during integration](docs/sampling.md).
- Inspect per-iteration estimates, standard errors, covariance, and χ²/Q.
- Use the internal `vegas::xoshiro256pp` engine directly as a standard C++ generator.

> **Original VEGAS+ paper**
>
> G. Peter Lepage, “Adaptive Multidimensional Integration: VEGAS Enhanced”,
> *J. Comput. Phys.* **439** (2021) 110386.
> [arXiv:2009.05112](https://arxiv.org/abs/2009.05112) ·
> [Journal article](https://doi.org/10.1016/j.jcp.2021.110386)

## Quick start

```cpp
#include <vegas/vegas.hpp>

#include <iostream>
#include <span>

int main() {
    vegas::integrator integrate({{0, 1}, {0, 1}}, 42);
    const auto f = [](std::span<const double> x) { return x[0] * x[1]; };

    vegas::integration_options options;
    options.iterations = 5;
    options.evaluations = 10'000;
    (void)integrate(f, options);

    options.adapt = false;
    const auto result = integrate(f, options);
    std::cout << result.value() << " +/- " << result.standard_error() << '\n';
}
```

The exact value is 0.25. By default, production keeps the trained layout
and allocation (`preserve`). With a larger production budget, set
`options.stratification_policy = vegas::stratification_policy::automatic`
to reconsider the layout, or use `recompute` to start with uniform allocation.
Clear any explicit `options.strata` to let VegasCXX balance the axes.

Add this repository's `include/` directory to your
include path, or use the CMake target.

```cmake
add_subdirectory(VegasCXX)
target_link_libraries(my_program PRIVATE vegas::vegas)
```

To install the headers and CMake package:

```sh
cmake -S . -B build -DVEGAS_BUILD_TESTS=OFF
cmake --install build --prefix /path/to/prefix
```

```cmake
find_package(vegas CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE vegas::vegas)
```

Point `CMAKE_PREFIX_PATH` at the installation prefix if it is outside the
usual search locations.

## Tests and documentation

```sh
cmake -S . -B build -DVEGAS_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Read the [online manual](https://cnkjw.github.io/VegasCXX/) for the user guide,
algorithm, C++ API reference, and numerical validation.

To build the manual locally, install Doxygen and use a Python 3.10+ environment.

```sh
python -m pip install -r docs/requirements.txt
cmake -S . -B build-docs -DVEGAS_BUILD_DOCS=ON -DVEGAS_BUILD_TESTS=OFF
cmake --build build-docs --target vegas_docs
```

Open `build-docs/docs/html/index.html`. The [user guide](docs/guide.md) covers
batched and vector integrals.

## Benchmarks

The [weighted sampling comparison](docs/sampling-validation.md) reports
timing and accuracy for all three production policies, Python vegas and
the Owens Fortran routines against analytic integrals and bin densities.
The Python and Fortran dependencies are optional.

Five implementations ran single-threaded on an Apple M3. The benchmark uses
three analytic integrals, 20,000 or 100,000 requested evaluations per
iteration, six adaptive iterations and four frozen iterations. Each case and
budget uses 64 seeds and three timing repetitions per seed.

The ranges span the six case and budget combinations. Time and relative
RMSE are divided by the VegasCXX result for the same combination.

| Implementation | Time / VegasCXX | RMSE / VegasCXX | Mean Q |
| --- | ---: | ---: | ---: |
| VegasCXX | 1.00 | 1.00 | 0.45–0.55 |
| Python vegas | 16.52–39.13 | 0.85–1.52 | 0.47–0.54 |
| Python vegas (batch) | 1.90–2.80 | 0.85–1.52 | 0.47–0.54 |
| hep-mc | 0.94–1.34 | 0.86–18.36 | 0.44–0.51 |
| GSL VEGAS | 0.94–1.29 | 0.15–2.08 | 0.45–0.54 |

VegasCXX had the shortest median time in four combinations. On the signed
case, hep-mc had the shortest time at 20,000 and GSL VEGAS at 100,000.

See the phase timings, accuracy, coverage, actual sample counts, and
reproduction commands in the [benchmark report](docs/validation.md#single-threaded-vegas-benchmarks).

## Origins and license

- G. Peter Lepage's Python `vegas` is the reference for VEGAS+ behavior and the
  grid adaptation used here. The C++ library follows the general integration
  workflow of Python `Integrator` and `AdaptiveMap`. The comparison uses
  Python `vegas` 6.4.1. [Python project](https://github.com/gplepage/vegas) ·
  [Reference source](https://github.com/gplepage/vegas/tree/cea29011c4f6f1d3d0378fe294f9f2793e22c356)
- Christopher Schwan's `hep-mc` was a C++ reference for the piecewise-linear
  importance-sampling interface. Its VEGAS routine trains the importance map.
  VegasCXX implements both importance-map training and variance-based
  stratified allocation. [hep-mc project](https://github.com/cschwan/hep-mc) ·
  [Reference source](https://github.com/cschwan/hep-mc/blob/4a58c92987d801c5c247a009f4e4fd83d6e6fd60/include/hep/mc/vegas.hpp)
- David Blackman and Sebastiano Vigna published the reference xoshiro256++ and
  its jump polynomials. [RNG reference](https://prng.di.unimi.it/xoshiro256plusplus.c) ·
  [SplitMix64 reference](https://prng.di.unimi.it/splitmix64.c)

VegasCXX is distributed under the GNU General Public License version 3 or
later (`GPL-3.0-or-later`), matching the terms declared in the relevant Python
`vegas` and `hep-mc` source files. See [LICENSE](LICENSE).
