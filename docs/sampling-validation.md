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

## Three-way comparison

### Requests and actual samples

All drivers train on A for **three** iterations and fill both histograms for
**six** frozen iterations. In Python, each complete traversal of
[`random_batch()`](https://vegas.readthedocs.io/en/latest/vegas.html#vegas.Integrator.random_batch)
is one production iteration. The driver loops six times and divides the
weights by six. The C++ callback and Owens `FHIST` receive weights that
already include this factor. The script separately tests Python `random()`
and `sample()` for seed 40 outside the timing comparison.

The **requested** schedule repeats the original settings. All three specify
20,000 points per training iteration and 200,000 per production iteration.
The observed counts differ.

- VegasCXX allocates the entire budget and retains five strata per axis.
- Python vegas 6.4.1 starts with five strata per axis. Changing `neval` alone
  recalculates the production layout as $(13,13,12,12)$. The resulting
  24,336 strata each get eight points. Integer allocation during training
  also varies by seed. Training counts use `sum_neval` and production counts
  sum the actual batch lengths.
- Owens sets $N_G=\lfloor(N_{call}/2)^{1/4}\rfloor$ for these budgets
  and uses the same integer number of evaluations in each of $N_G^4$
  strata. Training uses $2\times10^4$ points and production uses
  $2\times17^4=167{,}042$ points per iteration.

The **matched** schedule requests exactly 20,000 and 167,042 points per
iteration. Each method uses two points per stratum on the same $10^4$ and
$17^4$ layouts. Every run checks 60,000 training and 1,002,252 production
samples. VegasCXX and Python use `beta=0` for uniform stratum allocation
and 170 map intervals per axis, divisible by both 10 and 17. Importance
maps still adapt during training. VegasCXX starts a fresh integrator from
the learned map for the new layout and uses `seed ^ 0x80000000` for
production. Owens retains its original 50 map intervals and adaptation
rules. The generators differ. Compare implementations **within** each
schedule, since changing schedules also changes the sampling design.

### What the timers measure

Both schedules use 64 independent seeds (40–103), three timed repetitions
per seed, and rotating method order. All runs are single-process on macOS
arm64 with Apple Clang 17 Release, GNU Fortran 16.2 at `-O3`, and Python 3.13
with vegas 6.4.1. Timers measure wall time inside each program, excluding
process startup, imports, initial integrator construction, histogram booking
and printed output. Production includes the transition to the frozen layout,
sampling, both integrands, bin sums and sums of squares. C++ and Fortran
also compute scalar integration statistics. Python uses vectorized NumPy
fills with the public batch generator and skips scalar variance estimation.
Timings describe these workflows, including their different overheads.

Fortran timing calls the original `VEGAS` entry points in the same order as
`VSUP`, with diagnostic printing disabled. For each seed, the script also
calls the original `VSUP` with `npt=20000` and `its=3` and checks that both
timed schedules give exactly the same counts, bin contents and `HIE` values.
All methods use histogram integrals for the accuracy comparison because
Owens weights iterations differently in its printed scalar result.

### Timing results

For each seed take the median of three wall times, then the median across
seeds. Compute the combined time before taking medians, so the phase
medians need not add up to the combined median. Counts cover all passes per
seed. Python used 59,352–59,390 training points in the requested schedule.

| Schedule | Implementation | Training points | Production points | Train (ms) | Production (ms) | Combined (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Requested | VegasCXX | 60,000 | 1,200,000 | 1.26 | 18.54 | 19.80 |
| Requested | Python vegas | 59,372 mean | 1,168,128 | 3.82 | 56.82 | 60.73 |
| Requested | Owens | 60,000 | 1,002,252 | 3.15 | 56.15 | 59.33 |
| Matched | VegasCXX | 60,000 | 1,002,252 | 1.12 | 16.25 | 17.39 |
| Matched | Python vegas | 60,000 | 1,002,252 | 6.05 | 54.21 | 60.23 |
| Matched | Owens | 60,000 | 1,002,252 | 3.14 | 56.18 | 59.31 |

At matched counts, Python took 3.46 times and Owens took 3.41 times the
VegasCXX combined time. Those ratios apply to this analytic workload.

### Accuracy results

Each seed contributes one independent estimate. The script checks that
repeating the same seed reproduces the complete histograms. Total RMSE
compares the 64 estimates of each integral to the analytic total. Bin RMSE
pools the squared errors in density over all 64 seeds and 38 bins before
taking the square root. Signed bins can cancel in a total, so the two
measures answer different questions. Smaller RMSE means higher accuracy.

| Schedule | Implementation | Mean A | Mean B | Total RMSE A | Total RMSE B | Bin RMSE A | Bin RMSE B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Requested | VegasCXX | 0.03374510 | 5.06238036 | 1.601e-4 | 8.041e-4 | 3.269e-5 | 1.829e-4 |
| Requested | Python vegas | 0.03373597 | 5.06255154 | 7.715e-5 | 6.023e-4 | 2.682e-5 | 1.714e-4 |
| Requested | Owens | 0.03373808 | 5.06251360 | 9.866e-5 | 1.834e-3 | 2.476e-5 | 2.256e-4 |
| Matched | VegasCXX | 0.03374439 | 5.06260511 | 7.209e-5 | 6.642e-4 | 2.609e-5 | 1.810e-4 |
| Matched | Python vegas | 0.03375596 | 5.06256101 | 6.081e-5 | 6.598e-4 | 2.700e-5 | 1.823e-4 |
| Matched | Owens | 0.03373808 | 5.06251360 | 9.866e-5 | 1.834e-3 | 2.476e-5 | 2.256e-4 |

With matched counts, Python had the lowest observed total RMSE in both
channels. Owens had the lowest bin RMSE for A and VegasCXX for B. The
small differences between VegasCXX and Python in bin RMSE were comparable
to the variation across seeds. For example, the 95% bootstrap intervals
for B bin RMSE were $[1.74,1.88]$ and $[1.75,1.89]$ in units of $10^{-4}$,
respectively. The script draws 10,000 resamples of whole seeds so all
bins within a run stay together. These are marginal uncertainty intervals
for each estimate. They do not test pairwise differences.

## Other VegasCXX modes and compatibility

The additional C++ modes use the requested schedule. Each mode runs once
per seed, except the synchronous histogram row from the timing comparison
and the separate dense vector check.

| VegasCXX mode | Work | Median production (ms) |
| --- | --- | ---: |
| Ordinary scalar | Integral and error | 16.89 |
| Weighted scalar | Integral, error and external weighted sum | 17.39 |
| Weighted scalar with fills | Integral, error and both histograms | 18.54 |
| Weighted batch with fills | Integral, error and both histograms | 18.27 |
| Standalone point sampling | External sum and both histograms | 16.22 |
| Standalone batch sampling | External sum and both histograms | 16.18 |

The histogram runs also accumulate squares. A separate 77-component
integration computed the total and all bin means plus their full covariance
in 687 ms for seed 40 alone. The external histograms omit the full covariance.
The comparison checks agreement of the densities.

The separate compatibility run from the original 32-seed study alternates builds of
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
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmarks/compare_sampling.py build --seeds 64 --repeats 3 --csv build/sampling.csv
```

For the full three-way study, append `--owens /path/to/pi5440-mu1kkp5`
to the Python command. The script compiles the Fortran driver in temporary
storage. The CSV records one row per schedule, method, seed and timing
repeat with point counts, phase times in seconds, totals and **mean squared**
bin errors. Use one repeat per seed when recomputing RMSE.

For the separate 32-seed compatibility check, pass `--before` with the
baseline build directory. This adds the original scalar benchmark to the
comparison run.

```sh
base=$(mktemp -d)
git archive 63935bc | tar -x -C "$base"
cmake -S "$base" -B "$base/build" -DCMAKE_BUILD_TYPE=Release -DVEGAS_BUILD_BENCHMARKS=ON
cmake --build "$base/build" --target vegas_benchmark
python benchmarks/compare_sampling.py build --seeds 32 \
    --before "$base/build" --owens /path/to/pi5440-mu1kkp5
```
