# Weighted sampling validation

## Test coverage

The sampling tests check nonuniform maps, unequal allocations, partial
batches, pass normalization and rollback. On identical streams, they
compare bin contents and stratified variances with vector integration.
The weighted integration tests compare iteration results, covariance,
diagnostics and the subsequent random stream with ordinary production.

With GCC 16.2 on arm64, compiler contraction of multiply-adds can change
an off-diagonal covariance by one unit in the last place. The default test
allows roundoff in floating-point statistics. On GCC and Clang with GNU-style
flags, `test_weighted_exact` additionally requires exact numerical agreement
with `-ffp-contract=off`. That flag is private to this test. It does not
change the flags for benchmarks or library users.

## Reference problem

The benchmark integrates two functions on the four-dimensional unit box.
Writing $g=(1+x_1)(1+x_2)(1+x_3)$, the signed channel is
$A=(x_0-0.49)g$ and the positive channel is $B=(x_0+1)g$. Their integrals
are **0.03375** and **5.0625**. Training and the scalar production estimate
use $A$. Each evaluation fills both channels at $p_T=5+95x_0$ in 38 equal
bins on $[5,100)$ with $\Delta y=1.6$. Each density is the bin integral
divided by $2.5\times1.6$. With $c_i=(i+1/2)/38$, its exact value is

$$
(A_i,B_i) = \frac{1.5^3}{38\times 2.5\times1.6}
             (c_i-0.49, c_i+1).
$$

The functions exercise positive and negative event weights and the two
histograms in the Owens two-body path. This test does not predict a physical
pion spectrum or evaluate PDFs, matrix elements or fragmentation functions.

## Same points through the original Fortran histogram

The optional driver links **unmodified** `vsup.f`, `tstfrag.f` and `hist.f`
from `PineAPPL/Owens/pi5440-mu1kkp5`. The reference run used the files from
mmFFs++ revision `fbfb446e7ea7d632d919bbfa018d7c8c2b599f4c`.
The driver supplies analytic kinematics and weights, selects `icross=1`
and compensates the unit conversion in `FHIST`. The original routines
perform booking, kinematic cuts, bin-width normalization, weighted fills
and accumulation of the root sum of squared contributions.

First the driver replays 12,000 VegasCXX points and their full weights
(seed 40, six passes) through `FHIST` with `plot` enabled. This isolates
histogram behavior from differences in random numbers and adaptation.
The maximum absolute differences over 38 bins are shown below.

| Compared quantity | A | B |
| --- | ---: | ---: |
| Bin density, `HI` | 1.73e-18 | 2.08e-17 |
| Root sum of squared contributions, `HIE` | 9.76e-19 | 3.47e-18 |

`HIE` is a check of the historical bookkeeping. For a stratified Monte
Carlo error use the [stratum variance formula](sampling.md).
Owens converts the bin coordinate to single precision in `HFILL`. These
random points exercise ordinary fills, without testing exact bin edges.

## Independent samplers

The second comparison runs the original `VSUP` with `FHIST` as its integrand.
Training uses three passes requesting 20,000 points each. Production uses
six passes requesting 200,000 points each. In Owens, `plot` suppresses
training fills and `FXN(X,WGT/ITMX)` supplies the iteration average.
The table uses the integral of the histogram. Owens combines its separately
printed scalar estimate with different iteration weights.

VegasCXX and Python vegas start with five strata per axis. Python
[`random_batch`](https://vegas.readthedocs.io/en/latest/vegas.html#vegas.Integrator.random_batch)
streams one iteration at a time, so the driver divides each weight by six.
It also checks `random()` and `sample(mode="lbatch")` for seed 40.
Python `sample()` and all five C++ interfaces already include the pass
average. Python `uses_jac=True` supplies map derivatives without the
stratum-count normalization. The [reference implementation](https://github.com/gplepage/vegas/blob/cea29011c4f6f1d3d0378fe294f9f2793e22c356/src/vegas/_vegas.pyx#L1743-L1759)
forms the per-pass weights used here.

The runs use seeds 40–71. RMSE pools the differences from the analytic
densities over all 32 seeds and all 38 bins. The generators, allocation
rules and actual numbers of points differ. The comparison checks accuracy
against a common target at different actual costs.

| Method | Production points per seed | Mean total A | Mean total B | Bin RMSE A | Bin RMSE B |
| --- | ---: | ---: | ---: | ---: | ---: |
| VegasCXX | 1,200,000 | 0.03371905 | 5.06241076 | 3.21e-5 | 1.81e-4 |
| Python vegas 6.4.1, `random_batch` | 1,168,128 | 0.03373957 | 5.06261187 | 2.65e-5 | 1.73e-4 |
| Owens `VSUP` | 1,002,252 | 0.03374144 | 5.06262692 | 2.54e-5 | 2.25e-4 |

## Production timings and compatibility

Single-process measurements on macOS arm64 used Apple Clang 17.0.0,
C++23 and CMake Release. The table gives median production times over
the same 32 seeds, excluding training and output. The driver reverses
the mode order on alternating seeds.

| VegasCXX mode | Work | ms |
| --- | --- | ---: |
| Ordinary scalar | Integral and error | 17.41 |
| Weighted scalar | Integral, error and external weighted sum | 17.44 |
| Weighted scalar with fills | Integral, error and both histograms | 18.54 |
| Weighted batch with fills | Integral, error and both histograms | 18.35 |
| Standalone point sampling | External sum and both histograms | 16.25 |
| Standalone batch sampling | External sum and both histograms | 16.21 |

The histogram runs also accumulate squares. A separate 77-component
integration computed the total and all bin means plus their full covariance
in 602 ms for seed 40 alone. The external histograms omit the full covariance.
The comparison checks agreement of the densities. Timings for this inexpensive
integrand need not carry over to a physics application.

For the existing scalar benchmark, the driver alternates builds of
`63935bc` and the new headers with identical flags. It discards one initial
pair, then checks the printed production estimates, variances and budgets
for exact equality in all 32 pairs per problem. Each run uses four training
and six production passes of 250,000 points each. Median paired time ratios
(new / original) are shown below.

| Case | Training | Production |
| --- | ---: | ---: |
| Signed | 1.0036 | 1.0016 |
| Smooth | 1.0023 | 1.0057 |
| Diagonal | 1.0001 | 1.0006 |

These small differences describe one machine and compiler. They do not
guarantee identical timing on other builds. The standard specialization
has no extra per-point mode branch or sampling arrays.

## Reproduce

Use Python 3.13 with `vegas==6.4.1`, `gvar==13.1.10` and `numpy==2.4.6`.
The optional Fortran run used GNU Fortran 16.2.0. The build and unit tests
of the library do not depend on these packages.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVEGAS_BUILD_BENCHMARKS=ON
cmake --build build --target sampling_benchmark vegas_benchmark
python benchmarks/compare_sampling.py build --seeds 32
```

To include Owens and the timing baseline, point `--owens` to the directory
with the three Fortran files and `--before` to the original build directory.
The script compiles the Fortran driver in temporary storage.

```sh
base=$(mktemp -d)
git archive 63935bc | tar -x -C "$base"
cmake -S "$base" -B "$base/build" -DCMAKE_BUILD_TYPE=Release -DVEGAS_BUILD_BENCHMARKS=ON
cmake --build "$base/build" --target vegas_benchmark
python benchmarks/compare_sampling.py build --seeds 32 \
    --before "$base/build" --owens /path/to/pi5440-mu1kkp5
```
