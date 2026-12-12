# Numerical validation

## Unit tests

`ctest` runs the dependency-free test suite. It checks the xoshiro256++
reference sequence and jumps, map round trips and Jacobians, pretraining,
exact sample budgets, covariance-weighted and unweighted iteration summaries,
rank-deficient results, signed and vector integrals, equality across batch
sizes, frozen sampling, and state preservation when a callback fails.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Reproduce the Python comparison

The comparison uses Python `vegas` 6.4.1 only as a separate benchmark program.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVEGAS_BUILD_BENCHMARKS=ON
cmake --build build --target vegas_benchmark
python -m pip install vegas==6.4.1
python benchmarks/compare_python.py ./build/vegas_benchmark --seeds 32
```

Each run uses six adaptive iterations followed by four frozen iterations.
The nominal budget is 20,000 evaluations per iteration. The driver gives both
C++ modes the actual number of evaluations made by Python in each matching
iteration, including warm-up. All modes use the same axis counts for the
stratum layout. The C++ uniform-strata control retains the adaptive importance
map and evenly allocates samples across the cells. Each implementation has
its own random streams.

The smooth case is a separable exponential on the three-dimensional unit box.
The signed case integrates $(x_0-0.49)x_1^2$ on the unit square, whose mean is
small compared with its positive and negative contributions. The diagonal
case sums two four-dimensional Gaussians centered at coordinates 0.23 and 0.77
along the diagonal. The analytic values follow by factorization, with an error
function for the Gaussian factors.

## Measured results

The table uses seeds 1–32, Apple Clang 17 in Release mode, Python 3.13.2, and
`vegas` 6.4.1. Empirical variance is the sample variance of the 32 production
estimates. Coverage counts compare each estimate and its reported uncertainty
with the analytic value.

| Case | Method | Exact | Mean | Empirical variance | RMS reported error | 1σ | 1.96σ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| smooth | Python VEGAS+ | 3.0373998 | 3.037412 | 4.076e-08 | 0.0001906 | 23/32 | 30/32 |
| smooth | C++ VEGAS+ | 3.0373998 | 3.0374147 | 3.831e-08 | 0.0001901 | 20/32 | 31/32 |
| smooth | C++ uniform strata | 3.0373998 | 3.0374441 | 3.064e-08 | 0.0001916 | 24/32 | 31/32 |
| signed | Python VEGAS+ | 0.0033333333 | 0.0033386338 | 5.047e-10 | 2.088e-05 | 21/32 | 30/32 |
| signed | C++ VEGAS+ | 0.0033333333 | 0.0033308466 | 3.825e-10 | 1.955e-05 | 24/32 | 30/32 |
| signed | C++ uniform strata | 0.0033333333 | 0.0033326149 | 1.08e-09 | 2.986e-05 | 24/32 | 29/32 |
| diagonal | Python VEGAS+ | 0.00049347605 | 0.00049331313 | 5.411e-12 | 2.235e-06 | 20/32 | 30/32 |
| diagonal | C++ VEGAS+ | 0.00049347605 | 0.0004932356 | 4.858e-12 | 2.241e-06 | 23/32 | 30/32 |
| diagonal | C++ uniform strata | 0.00049347605 | 0.00049535449 | 2.673e-11 | 5.547e-06 | 22/32 | 31/32 |

In the diagonal example, the empirical variance with C++ adaptive allocation
was about 18% of that with C++ uniform allocation. The C++ and Python
VEGAS+ estimates for this case had similar reported errors and both covered
the exact value in 30 of 32 nominal 95% intervals. The results characterize
these integrands and sample budgets.

## Three-way performance comparison

### Reproduce the run

Use Python 3.13.2 and the versions below to replay the reference evaluation
budgets. Both C++ executables use the same scalar C++ integrand code and are
built in Release mode. Python uses the NumPy batch integrands from the original
comparison. The optional `hep-mc` driver builds directly against the upstream
headers at the pinned commit.

```sh
python -m pip install vegas==6.4.1 gvar==13.1.11 numpy==2.5.5 scipy==1.18.1
mkdir -p build-benchmark
git clone https://github.com/cschwan/hep-mc.git build-benchmark/hep-mc
git -C build-benchmark/hep-mc checkout --detach 4a58c92987d801c5c247a009f4e4fd83d6e6fd60
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release \
  -DVEGAS_BUILD_BENCHMARKS=ON -DVEGAS_BUILD_TESTS=OFF \
  -DVEGAS_HEP_MC_SOURCE_DIR="$PWD/build-benchmark/hep-mc"
cmake --build build-benchmark --target vegas_benchmark hep_mc_benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python benchmarks/compare_python.py ./build-benchmark/vegas_benchmark \
  --hep-mc ./build-benchmark/hep_mc_benchmark --seeds 32 --repeats 3 \
  --csv build-benchmark/performance.csv
```

The CSV records every seed and timing repetition, all six actual warm-up
budgets, the budget per frozen iteration, both phase timings, and the
integral estimate and errors. The original two-language comparison remains
available by running the script without `--hep-mc`.

### Protocol

- **Budgets and seeds.** Each case uses seeds 1–32, six warm-up iterations and
  four frozen production iterations, with the same nominal budget of 20,000
  calls per iteration as above. An untimed Python run records its actual
  budgets for that case and seed. The timed Python runs must reproduce those
  budgets. Both C++ drivers check the actual budget of each iteration against
  the same schedule. The three implementations seed their own random streams.
- **Sampling.** VegasCXX and Python use the existing VEGAS+ settings.
  `hep-mc` uses its default 128 map bins per axis, damping parameter 1.5 and
  `std::mt19937`. It runs six adaptive iterations and calls its upstream
  `vegas_iteration` with the same final importance map in all four production
  iterations. Its VEGAS implementation uses importance sampling alone.
  [Pinned hep-mc sampling code](https://github.com/cschwan/hep-mc/blob/4a58c92987d801c5c247a009f4e4fd83d6e6fd60/include/hep/mc/vegas.hpp)
- **Timing.** The measurement uses single-threaded integration on an Apple M3
  running macOS 15.5. Both executables use Apple Clang 17.0.0 with
  `-O3 -DNDEBUG`. Python runs in one process with the thread settings above.
  In-process wall time covers integrator setup and warm-up, followed by frozen
  evaluation and estimate aggregation. Imports, executable launch, and output
  are outside the timed intervals. The driver rotates implementation order
  across seeds and repetitions. Each timing column reports the median over
  32 seeds of the per-seed median of three repetitions. Brackets give the
  interquartile range of the total times across seeds.
- **Uncertainty.** The empirical variance uses one estimate per seed. All
  production estimates equally weight the four frozen iterations. The primary
  coverage columns use $\sqrt{\sum_i \widehat{\mathrm{Var}}(\hat I_i)}/4$ for
  the standard error. The separate `hep-mc` coverage table uses its native
  `weighted_equally` error, which estimates uncertainty from the scatter of
  the four iteration means. Both tables count intervals containing the exact
  value at the same $1\sigma$ and $1.96\sigma$ multipliers.
  [Pinned hep-mc result accumulation](https://github.com/cschwan/hep-mc/blob/4a58c92987d801c5c247a009f4e4fd83d6e6fd60/include/hep/mc/mc_helper.hpp#L170-L228)

### Measured performance and coverage

| Case | Implementation | Warm-up ms | Production ms | Total ms [Q1, Q3] | Empirical variance | RMS reported error | 1σ | 1.96σ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smooth | VegasCXX | 2.377 | 1.301 | 3.685 [3.624, 3.749] | 3.831e-08 | 0.0001901 | 20/32 | 31/32 |
| smooth | Python vegas 6.4.1 | 5.258 | 2.820 | 8.102 [7.977, 8.204] | 4.076e-08 | 0.0001906 | 23/32 | 30/32 |
| smooth | hep-mc | 2.542 | 1.660 | 4.202 [4.194, 4.271] | 9.314e-08 | 0.0002941 | 22/32 | 31/32 |
| signed | VegasCXX | 1.635 | 0.905 | 2.549 [2.508, 2.587] | 3.825e-10 | 1.955e-05 | 24/32 | 30/32 |
| signed | Python vegas 6.4.1 | 3.263 | 1.625 | 4.898 [4.833, 4.998] | 5.047e-10 | 2.088e-05 | 21/32 | 30/32 |
| signed | hep-mc | 1.360 | 0.939 | 2.295 [2.274, 2.329] | 7.458e-08 | 0.0002988 | 21/32 | 32/32 |
| diagonal | VegasCXX | 3.220 | 1.758 | 4.983 [4.945, 5.014] | 4.858e-12 | 2.241e-06 | 23/32 | 30/32 |
| diagonal | Python vegas 6.4.1 | 7.917 | 4.305 | 12.209 [12.102, 12.698] | 5.411e-12 | 2.235e-06 | 20/32 | 30/32 |
| diagonal | hep-mc | 3.538 | 2.399 | 5.904 [5.841, 5.987] | 2.147e-11 | 5.058e-06 | 24/32 | 30/32 |

| Case | hep-mc native 1σ | hep-mc native 1.96σ |
| --- | ---: | ---: |
| smooth | 19/32 | 27/32 |
| signed | 21/32 | 28/32 |
| diagonal | 23/32 | 29/32 |

| Case | Warm-up calls per run | Production calls per run |
| --- | ---: | ---: |
| smooth | 117,441–117,541 | 77,912–78,064 |
| signed | 117,576–117,626 | 78,364–78,448 |
| diagonal | 119,671–119,701 | 79,656–79,704 |

VegasCXX took about 41–52% of the total time of Python `vegas` on these
workloads. It also had a lower median total time than `hep-mc` on the smooth
and diagonal cases. On the signed case, `hep-mc` took 2.295 ms versus
2.549 ms for VegasCXX, with about 195 times the empirical variance at the
matched evaluation budget. On the diagonal case, the empirical variances were
$4.86\times10^{-12}$ for VegasCXX, $5.41\times10^{-12}$ for Python, and
$2.15\times10^{-11}$ for `hep-mc`. All three covered the exact diagonal
integral in 30 of 32 intervals using the propagated error and the
$1.96\sigma$ multiplier.
