# Numerical validation

## Unit tests

`ctest` runs the dependency-free test suite. It checks the xoshiro256++
reference sequence and jumps, map round trips and Jacobians, pretraining,
exact sample budgets, covariance-weighted and unweighted iteration summaries,
rank-deficient results, signed and vector integrals, equality across batch
sizes, all three production stratification policies, and state preservation
when a callback fails. The [weighted sampling study](sampling-validation.md)
compares the policies at equal requested and equal actual evaluation counts.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Single-threaded VEGAS benchmarks

### Reproduce the comparison

Use a C++23 compiler, CMake, GNU GSL, and a Python 3.13 environment. The
comparison uses the upstream hep-mc headers at the pinned revision. Set
`GSL_ROOT_DIR` when GSL is installed outside CMake's search paths.

```sh
python -m pip install vegas==6.4.1 gvar==13.1.11 numpy==2.5.5 scipy==1.18.1
mkdir -p build-benchmark
git clone https://github.com/cschwan/hep-mc.git build-benchmark/hep-mc
git -C build-benchmark/hep-mc checkout --detach 4a58c92987d801c5c247a009f4e4fd83d6e6fd60
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release \
  -DVEGAS_BUILD_BENCHMARKS=ON -DVEGAS_BUILD_TESTS=OFF \
  -DVEGAS_HEP_MC_SOURCE_DIR="$PWD/build-benchmark/hep-mc"
cmake --build build-benchmark --target vegas_benchmark hep_mc_benchmark gsl_benchmark
python benchmarks/compare_python.py build-benchmark/vegas_benchmark \
  --hep-mc build-benchmark/hep_mc_benchmark --gsl build-benchmark/gsl_benchmark \
  --neval 20000 100000 --seeds 64 --repeats 3 \
  --csv build-benchmark/measurements.csv > build-benchmark/benchmark.md
```

The script writes the Markdown comparison to standard output. The CSV
contains one row per timed run, including both phase timings, sample counts,
the combined estimate, its error, $\chi^2$, $Q$, and the four production
estimates and variances.

### Workloads and sampling

All integrals use a unit box. The analytic values come from factorizing the
integrands by axis, with error functions for the Gaussian factors.

| Case | Integrand | Dimensions | Analytic integral |
| --- | --- | ---: | ---: |
| smooth | $\exp(0.7\sum_i x_i)$ | 3 | 3.037399809 |
| signed | $(x_0-0.49)x_1^2$ | 2 | 0.003333333333 |
| diagonal | $\sum_{c\in\{0.23,0.77\}}\exp(-200\sum_i(x_i-c)^2)$ | 4 | 0.0004934760502 |

Each run uses six adaptive warm-up iterations and four frozen production
iterations. The requested `neval` is 20,000 or 100,000 in both phases.
All implementations use seed labels 1–64. The algorithms retain their own
random streams and rules for converting the requested budget to actual
sample counts. The counts below refer to Monte Carlo points. Python
`vegas` also probes the integrand's return shape once per phase.

- **VegasCXX and Python vegas** use 1,000 map bins per axis, 10/20/5 strata
  per axis for the smooth/signed/diagonal cases respectively, `alpha=0.5`,
  `beta=0.75`, and an adaptive allocation fraction of 0.75. The Python
  modes share the same `Integrator` settings and use one worker. The scalar
  mode evaluates one point in Python and the batch mode evaluates arrays
  of points with NumPy. [Python vegas API](https://vegas.readthedocs.io/en/latest/vegas.html)
- **hep-mc** uses its default 128 map bins per axis and damping parameter
  1.5. It calls `vegas_iteration` with the trained importance map for each
  production iteration. [Pinned hep-mc implementation](https://github.com/cschwan/hep-mc/blob/4a58c92987d801c5c247a009f4e4fd83d6e6fd60/include/hep/mc/vegas.hpp)
- **GSL VEGAS** uses GSL's default sampling mode and warm-up damping of 1.5.
  Production starts at stage 1 with `alpha=0` and continues at stage 3.
  The driver reads each iteration's raw estimate and error via
  `gsl_monte_vegas_runval`. [GSL reference manual](https://www.gnu.org/software/gsl/doc/latex/gsl-ref.pdf#page=376)

### Timing and statistical metrics

Warm-up includes per-run RNG and integrator setup. Both phases are timed
inside each process. The runner loads dependencies before timing starts and
computes the shared statistics and writes the results afterward. It sets
common numerical-library thread limits to one and rotates the implementation
order across seeds and repetitions. The time columns show medians across
seeds, using the median of three repetitions for each seed. The quartiles
describe the distribution of those per-seed total times.

For each seed, let $I_i$ and $v_i$ denote the estimate and estimated variance
from frozen iteration $i$. All five implementations use the same combined
estimate and its standard error, with $n=4$.

$$
\bar I = \frac{1}{n}\sum_i I_i, \qquad
\hat\sigma = \frac{\sqrt{\sum_i v_i}}{n}, \qquad
\chi^2 = \frac{\sum_i (I_i - \bar I)^2}{\frac{1}{n}\sum_i v_i}.
$$

$Q$ is the chi-square survival probability for $n-1$ degrees of freedom. The
tables give the mean $Q$ over the seeds and count the estimates within
$1\hat\sigma$ and $1.96\hat\sigma$ of the analytic integral. Relative bias,
RMSE, and RMS standard error divide by the absolute analytic integral. RMSE
is calculated from the squared deviations of the combined estimates from
that integral. Both ratios divide by the VegasCXX metric for the same case
and requested budget.

### Measured environment

The run used an Apple M3 with macOS 15.5 on 2026-12-12. The three C++ drivers
were built with Apple Clang 17.0.0 in Release mode
(`-std=c++23 -O3 -DNDEBUG`). GSL 2.9 was the Homebrew build. Python 3.13.2
used the package versions in the reproduction command.

### Single-threaded timings

| Case | neval | Implementation | Warm-up (ms) | Production (ms) | Total (ms) [P25, P75] | Time / VegasCXX |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| smooth | 20,000 | VegasCXX | 2.529 | 1.339 | 3.870 [3.840, 3.922] | 1.000 |
| smooth | 20,000 | Python vegas | 38.933 | 24.967 | 63.922 [63.579, 64.346] | 16.518 |
| smooth | 20,000 | Python vegas (batch) | 5.503 | 2.953 | 8.457 [8.403, 8.565] | 2.185 |
| smooth | 20,000 | hep-mc | 2.777 | 1.830 | 4.599 [4.546, 4.639] | 1.188 |
| smooth | 20,000 | GSL VEGAS | 2.771 | 1.870 | 4.646 [4.594, 4.690] | 1.201 |
| signed | 20,000 | VegasCXX | 1.719 | 0.924 | 2.656 [2.624, 2.683] | 1.000 |
| signed | 20,000 | Python vegas | 29.872 | 19.244 | 49.051 [48.743, 49.429] | 18.472 |
| signed | 20,000 | Python vegas (batch) | 3.418 | 1.735 | 5.166 [5.081, 5.221] | 1.945 |
| signed | 20,000 | hep-mc | 1.509 | 0.987 | 2.503 [2.483, 2.526] | 0.943 |
| signed | 20,000 | GSL VEGAS | 1.699 | 1.129 | 2.831 [2.808, 2.858] | 1.066 |
| diagonal | 20,000 | VegasCXX | 3.346 | 1.734 | 5.100 [5.061, 5.125] | 1.000 |
| diagonal | 20,000 | Python vegas | 107.504 | 70.306 | 177.872 [177.267, 178.350] | 34.879 |
| diagonal | 20,000 | Python vegas (batch) | 8.132 | 4.501 | 12.640 [12.381, 12.808] | 2.478 |
| diagonal | 20,000 | hep-mc | 3.712 | 2.431 | 6.149 [6.125, 6.190] | 1.206 |
| diagonal | 20,000 | GSL VEGAS | 3.962 | 2.609 | 6.583 [6.549, 6.610] | 1.291 |
| smooth | 100,000 | VegasCXX | 10.716 | 6.595 | 17.309 [17.265, 17.399] | 1.000 |
| smooth | 100,000 | Python vegas | 194.702 | 126.738 | 321.652 [319.873, 323.203] | 18.583 |
| smooth | 100,000 | Python vegas (batch) | 23.514 | 14.011 | 37.484 [37.221, 37.939] | 2.166 |
| smooth | 100,000 | hep-mc | 13.792 | 9.169 | 22.946 [22.892, 23.022] | 1.326 |
| smooth | 100,000 | GSL VEGAS | 12.686 | 8.426 | 21.122 [21.030, 21.228] | 1.220 |
| signed | 100,000 | VegasCXX | 7.323 | 4.582 | 11.935 [11.880, 12.099] | 1.000 |
| signed | 100,000 | Python vegas | 149.097 | 97.550 | 246.265 [245.473, 248.218] | 20.633 |
| signed | 100,000 | Python vegas (batch) | 14.317 | 8.383 | 22.694 [22.321, 23.173] | 1.901 |
| signed | 100,000 | hep-mc | 7.404 | 4.925 | 12.321 [12.287, 12.372] | 1.032 |
| signed | 100,000 | GSL VEGAS | 6.747 | 4.492 | 11.243 [11.187, 11.315] | 0.942 |
| diagonal | 100,000 | VegasCXX | 14.078 | 8.527 | 22.615 [22.486, 22.738] | 1.000 |
| diagonal | 100,000 | Python vegas | 532.862 | 351.828 | 884.959 [877.417, 895.773] | 39.132 |
| diagonal | 100,000 | Python vegas (batch) | 39.498 | 23.652 | 63.296 [62.281, 65.180] | 2.799 |
| diagonal | 100,000 | hep-mc | 18.230 | 12.123 | 30.357 [30.231, 30.708] | 1.342 |
| diagonal | 100,000 | GSL VEGAS | 15.094 | 10.000 | 25.125 [24.936, 25.531] | 1.111 |

### Accuracy and consistency

| Case | neval | Implementation | Mean estimate | Rel. bias (%) | Rel. RMSE (%) | RMSE / VegasCXX | RMS standard error (%) | Mean Q | 1σ | 1.96σ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smooth | 20,000 | VegasCXX | 3.0373908 | -0.0002968 | 0.006027 | 1.000 | 0.006155 | 0.476 | 45/64 | 62/64 |
| smooth | 20,000 | Python vegas | 3.03739517 | -0.0001528 | 0.006353 | 1.054 | 0.006286 | 0.520 | 47/64 | 60/64 |
| smooth | 20,000 | Python vegas (batch) | 3.03739517 | -0.0001528 | 0.006353 | 1.054 | 0.006286 | 0.520 | 47/64 | 60/64 |
| smooth | 20,000 | hep-mc | 3.0373973 | -8.266e-05 | 0.01007 | 1.672 | 0.009558 | 0.509 | 44/64 | 58/64 |
| smooth | 20,000 | GSL VEGAS | 3.03740924 | 0.0003105 | 0.004951 | 0.822 | 0.005373 | 0.524 | 48/64 | 62/64 |
| signed | 20,000 | VegasCXX | 0.00332726434 | -0.1821 | 0.63 | 1.000 | 0.5795 | 0.521 | 45/64 | 56/64 |
| signed | 20,000 | Python vegas | 0.00333277965 | -0.01661 | 0.6636 | 1.053 | 0.6257 | 0.518 | 44/64 | 59/64 |
| signed | 20,000 | Python vegas (batch) | 0.00333277965 | -0.01661 | 0.6636 | 1.053 | 0.6257 | 0.518 | 44/64 | 59/64 |
| signed | 20,000 | hep-mc | 0.00333477726 | 0.04332 | 7.939 | 12.602 | 8.874 | 0.450 | 46/64 | 63/64 |
| signed | 20,000 | GSL VEGAS | 0.00333348232 | 0.00447 | 0.1153 | 0.183 | 0.1434 | 0.445 | 51/64 | 63/64 |
| diagonal | 20,000 | VegasCXX | 0.000493319768 | -0.03167 | 0.373 | 1.000 | 0.4525 | 0.475 | 47/64 | 64/64 |
| diagonal | 20,000 | Python vegas | 0.00049342662 | -0.01002 | 0.4405 | 1.181 | 0.4532 | 0.474 | 48/64 | 60/64 |
| diagonal | 20,000 | Python vegas (batch) | 0.00049342662 | -0.01002 | 0.4405 | 1.181 | 0.4532 | 0.474 | 48/64 | 60/64 |
| diagonal | 20,000 | hep-mc | 0.000493451771 | -0.00492 | 0.9171 | 2.458 | 1.023 | 0.477 | 47/64 | 62/64 |
| diagonal | 20,000 | GSL VEGAS | 0.0004941255 | 0.1316 | 0.5909 | 1.584 | 0.6945 | 0.512 | 49/64 | 63/64 |
| smooth | 100,000 | VegasCXX | 3.03741273 | 0.0004256 | 0.002392 | 1.000 | 0.002303 | 0.508 | 38/64 | 63/64 |
| smooth | 100,000 | Python vegas | 3.03739637 | -0.0001132 | 0.002041 | 0.853 | 0.002309 | 0.516 | 47/64 | 62/64 |
| smooth | 100,000 | Python vegas (batch) | 3.03739637 | -0.0001132 | 0.002041 | 0.853 | 0.002309 | 0.516 | 47/64 | 62/64 |
| smooth | 100,000 | hep-mc | 3.0374071 | 0.0002401 | 0.002055 | 0.859 | 0.00199 | 0.436 | 42/64 | 62/64 |
| smooth | 100,000 | GSL VEGAS | 3.03740291 | 0.000102 | 0.001451 | 0.606 | 0.001592 | 0.544 | 44/64 | 64/64 |
| signed | 100,000 | VegasCXX | 0.00333370053 | 0.01102 | 0.2262 | 1.000 | 0.243 | 0.449 | 45/64 | 64/64 |
| signed | 100,000 | Python vegas | 0.0033319293 | -0.04212 | 0.2674 | 1.182 | 0.2621 | 0.465 | 46/64 | 60/64 |
| signed | 100,000 | Python vegas (batch) | 0.0033319293 | -0.04212 | 0.2674 | 1.182 | 0.2621 | 0.465 | 46/64 | 60/64 |
| signed | 100,000 | hep-mc | 0.00335548358 | 0.6645 | 4.151 | 18.356 | 3.967 | 0.506 | 44/64 | 60/64 |
| signed | 100,000 | GSL VEGAS | 0.00333340726 | 0.002218 | 0.03356 | 0.148 | 0.03582 | 0.466 | 43/64 | 62/64 |
| diagonal | 100,000 | VegasCXX | 0.000493346094 | -0.02633 | 0.1484 | 1.000 | 0.1846 | 0.551 | 50/64 | 63/64 |
| diagonal | 100,000 | Python vegas | 0.000493404194 | -0.01456 | 0.2254 | 1.518 | 0.1855 | 0.542 | 38/64 | 56/64 |
| diagonal | 100,000 | Python vegas (batch) | 0.000493404194 | -0.01456 | 0.2254 | 1.518 | 0.1855 | 0.542 | 38/64 | 56/64 |
| diagonal | 100,000 | hep-mc | 0.000493202097 | -0.05551 | 0.388 | 2.614 | 0.4523 | 0.494 | 47/64 | 62/64 |
| diagonal | 100,000 | GSL VEGAS | 0.000493497861 | 0.00442 | 0.3087 | 2.080 | 0.3248 | 0.542 | 43/64 | 61/64 |

### Actual sample counts per run

| Case | neval | Implementation | Warm-up | Production |
| --- | ---: | --- | ---: | ---: |
| smooth | 20,000 | VegasCXX | 120,000 | 80,000 |
| smooth | 20,000 | Python vegas | 117,441–117,541 | 77,892–78,076 |
| smooth | 20,000 | Python vegas (batch) | 117,441–117,541 | 77,892–78,076 |
| smooth | 20,000 | hep-mc | 120,000 | 80,000 |
| smooth | 20,000 | GSL VEGAS | 111,132 | 74,088 |
| signed | 20,000 | VegasCXX | 120,000 | 80,000 |
| signed | 20,000 | Python vegas | 117,576–117,636 | 78,364–78,460 |
| signed | 20,000 | Python vegas (batch) | 117,576–117,636 | 78,364–78,460 |
| signed | 20,000 | hep-mc | 120,000 | 80,000 |
| signed | 20,000 | GSL VEGAS | 120,000 | 80,000 |
| diagonal | 20,000 | VegasCXX | 120,000 | 80,000 |
| diagonal | 20,000 | Python vegas | 119,671–119,705 | 79,656–79,716 |
| diagonal | 20,000 | Python vegas (batch) | 119,671–119,705 | 79,656–79,716 |
| diagonal | 20,000 | hep-mc | 120,000 | 80,000 |
| diagonal | 20,000 | GSL VEGAS | 120,000 | 80,000 |
| smooth | 100,000 | VegasCXX | 600,000 | 400,000 |
| smooth | 100,000 | Python vegas | 597,438–597,554 | 397,904–398,084 |
| smooth | 100,000 | Python vegas (batch) | 597,438–597,554 | 397,904–398,084 |
| smooth | 100,000 | hep-mc | 600,000 | 400,000 |
| smooth | 100,000 | GSL VEGAS | 559,872 | 373,248 |
| signed | 100,000 | VegasCXX | 600,000 | 400,000 |
| signed | 100,000 | Python vegas | 597,562–597,626 | 398,340–398,452 |
| signed | 100,000 | Python vegas (batch) | 597,562–597,626 | 398,340–398,452 |
| signed | 100,000 | hep-mc | 600,000 | 400,000 |
| signed | 100,000 | GSL VEGAS | 480,000 | 320,000 |
| diagonal | 100,000 | VegasCXX | 600,000 | 400,000 |
| diagonal | 100,000 | Python vegas | 599,623–599,657 | 399,640–399,708 |
| diagonal | 100,000 | Python vegas (batch) | 599,623–599,657 | 399,640–399,708 |
| diagonal | 100,000 | hep-mc | 600,000 | 400,000 |
| diagonal | 100,000 | GSL VEGAS | 460,992 | 307,328 |
