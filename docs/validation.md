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
