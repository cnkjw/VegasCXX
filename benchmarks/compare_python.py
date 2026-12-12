"""Compare single-threaded VEGAS implementations at equal requested budgets."""

# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
from collections.abc import Callable
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

# Set the thread limits before numerical libraries are loaded.
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import gvar
import numpy as np
import vegas


WARMUP = 6
PRODUCTION = 4
VEGASCXX = "VegasCXX"
PYTHON = "Python vegas"
PYTHON_BATCH = "Python vegas (batch)"


def smooth(x):
    return math.exp(0.7 * (float(x[0]) + float(x[1]) + float(x[2])))


def signed(x):
    x0, x1 = float(x[0]), float(x[1])
    return (x0 - 0.49) * x1 * x1


def diagonal(x):
    first = 0.0
    second = 0.0
    for coordinate in x:
        value = float(coordinate)
        a = value - 0.23
        b = value - 0.77
        first += a * a
        second += b * b
    return math.exp(-200 * first) + math.exp(-200 * second)


@vegas.lbatchintegrand
def smooth_batch(x):
    return np.exp(0.7 * x.sum(axis=1))


@vegas.lbatchintegrand
def signed_batch(x):
    x1 = x[:, 1]
    return (x[:, 0] - 0.49) * x1 * x1


@vegas.lbatchintegrand
def diagonal_batch(x):
    first = -200 * np.square(x - 0.23).sum(axis=1)
    second = -200 * np.square(x - 0.77).sum(axis=1)
    return np.exp(first) + np.exp(second)


def gaussian_integral(center):
    a = math.sqrt(200)
    return (math.erf(a * (1 - center)) + math.erf(a * center)) * math.sqrt(math.pi) / (2 * a)


@dataclass(frozen=True)
class Case:
    name: str
    scalar: Callable
    batch: Callable
    dimensions: int
    strata_per_axis: int
    exact: float


CASES = (
    Case("smooth", smooth, smooth_batch, 3, 10, (math.expm1(0.7) / 0.7) ** 3),
    Case("signed", signed, signed_batch, 2, 20, (0.5 - 0.49) / 3),
    Case("diagonal", diagonal, diagonal_batch, 4, 5, sum(gaussian_integral(c) ** 4 for c in (0.23, 0.77))),
)


@dataclass(frozen=True)
class Measurement:
    warmup_calls: int
    production_calls: int
    warmup_seconds: float
    production_seconds: float
    iterations: tuple[tuple[float, float], ...]

    @property
    def total_seconds(self):
        return self.warmup_seconds + self.production_seconds


def run_python(case, function, seed, neval):
    start = perf_counter()
    gvar.ranseed(seed)
    integrate = vegas.Integrator(
        [[0, 1]] * case.dimensions,
        neval=neval,
        nstrat=[case.strata_per_axis] * case.dimensions,
        nproc=1,
    )
    warmup = integrate(function, nitn=WARMUP)
    trained = perf_counter()
    result = integrate(function, adapt=False, nitn=PRODUCTION)
    finished = perf_counter()
    if warmup.nitn != WARMUP:
        raise RuntimeError("Python vegas completed the wrong number of warm-up iterations")
    iterations = tuple((float(it.mean), float(it.var)) for it in result.itn_results)
    return Measurement(int(warmup.sum_neval), int(result.sum_neval), trained - start, finished - trained, iterations)


def run_driver(executable, case, seed, neval):
    arguments = [executable, case.name, str(seed), str(neval), str(WARMUP), str(PRODUCTION)]
    output = subprocess.check_output(arguments, text=True)
    header, *rows = output.splitlines()
    warmup_calls, production_calls, warmup, production = header.split()
    iterations = tuple(tuple(map(float, row.split())) for row in rows)
    return Measurement(int(warmup_calls), int(production_calls), float(warmup), float(production), iterations)


def combine(iterations):
    if len(iterations) != PRODUCTION:
        raise RuntimeError("solver completed the wrong number of production iterations")
    if any(not math.isfinite(value) or not math.isfinite(var) or var < 0 for value, var in iterations):
        raise RuntimeError("solver reported an invalid iteration estimate or variance")
    mean = statistics.fmean(value for value, _ in iterations)
    pooled_variance = statistics.fmean(var for _, var in iterations)
    if pooled_variance == 0:
        raise RuntimeError("Q is undefined for zero pooled variance")
    error = math.sqrt(pooled_variance / PRODUCTION)
    chi_square = math.fsum((value - mean) ** 2 for value, _ in iterations) / pooled_variance
    q = gvar.gammaQ((PRODUCTION - 1) / 2, chi_square / 2)
    return mean, error, chi_square, q


def validate_measurement(run, prior, implementation):
    if min(run.warmup_calls, run.production_calls) <= 0:
        raise RuntimeError(f"{implementation} reported invalid sample counts")
    if any(not math.isfinite(t) or t <= 0 for t in (run.warmup_seconds, run.production_seconds)):
        raise RuntimeError(f"{implementation} reported invalid timings")
    if prior and (run.iterations, run.warmup_calls, run.production_calls) != (
        prior[0].iterations,
        prior[0].warmup_calls,
        prior[0].production_calls,
    ):
        raise RuntimeError(f"{implementation} gave different samples or estimates for the same seed")


def measure(case, neval, implementations, executables, seeds, repeats, log):
    print(f"Benchmarking {case.name}, neval={neval:,}", file=sys.stderr, flush=True)
    measurements = {implementation: [] for implementation in implementations}
    for seed in range(1, seeds + 1):
        seed_runs = {implementation: [] for implementation in implementations}
        for repeat in range(repeats):
            offset = ((seed - 1) * repeats + repeat) % len(implementations)
            order = implementations[offset:] + implementations[:offset]
            for implementation in order:
                if implementation in executables:
                    run = run_driver(executables[implementation], case, seed, neval)
                else:
                    function = case.batch if implementation == PYTHON_BATCH else case.scalar
                    run = run_python(case, function, seed, neval)
                validate_measurement(run, seed_runs[implementation], implementation)
                seed_runs[implementation].append(run)
                if log:
                    log.writerow([
                        case.name, neval, implementation, seed, repeat + 1, case.exact,
                        run.warmup_calls, run.production_calls,
                        1000 * run.warmup_seconds, 1000 * run.production_seconds,
                        *combine(run.iterations),
                        *(number for iteration in run.iterations for number in iteration),
                    ])
        for implementation, runs in seed_runs.items():
            measurements[implementation].append(runs)
    return measurements


def times_ms(runs, phase):
    return [
        1000 * statistics.median(getattr(run, phase) for run in seed_runs)
        for seed_runs in runs
    ]


def relative_rmse(estimates, exact):
    return math.sqrt(statistics.fmean((mean - exact) ** 2 for mean, _, _, _ in estimates)) / abs(exact)


def format_range(values, spec):
    lower, upper = format(min(values), spec), format(max(values), spec)
    return lower if lower == upper else f"{lower}–{upper}"


def print_table(title, headings, rows, alignments):
    print(f"### {title}\n")
    for row in (headings, alignments, *rows):
        print("| " + " | ".join(row) + " |")
    print()


def report(groups, implementations):
    timing_rows = []
    accuracy_rows = []
    calls_rows = []
    comparisons = {implementation: [] for implementation in implementations}
    for case, neval, measurements in groups:
        baseline = measurements[VEGASCXX]
        baseline_ms = statistics.median(times_ms(baseline, "total_seconds"))
        baseline_rmse = relative_rmse([combine(runs[0].iterations) for runs in baseline], case.exact)
        for implementation, runs in measurements.items():
            totals = times_ms(runs, "total_seconds")
            median_ms = statistics.median(totals)
            p25, _, p75 = statistics.quantiles(totals, method="inclusive")
            warmup_ms = statistics.median(times_ms(runs, "warmup_seconds"))
            production_ms = statistics.median(times_ms(runs, "production_seconds"))
            time_ratio = median_ms / baseline_ms

            estimates = [combine(seed_runs[0].iterations) for seed_runs in runs]
            rmse = relative_rmse(estimates, case.exact)
            rmse_ratio = rmse / baseline_rmse
            mean = statistics.fmean(mean for mean, _, _, _ in estimates)
            bias = (mean - case.exact) / abs(case.exact)
            rms_error = math.sqrt(statistics.fmean(error ** 2 for _, error, _, _ in estimates)) / abs(case.exact)
            mean_q = statistics.fmean(q for _, _, _, q in estimates)
            coverage = [
                f"{sum(abs(mean - case.exact) <= width * error for mean, error, _, _ in estimates)}/{len(estimates)}"
                for width in (1, 1.96)
            ]
            warmup_calls = format_range([r[0].warmup_calls for r in runs], ",")
            production_calls = format_range([r[0].production_calls for r in runs], ",")

            label = (case.name, f"{neval:,}", implementation)
            timing_rows.append((*label, f"{warmup_ms:.3f}", f"{production_ms:.3f}",
                                f"{median_ms:.3f} [{p25:.3f}, {p75:.3f}]", f"{time_ratio:.3f}"))
            accuracy_rows.append((*label, f"{mean:.9g}", f"{100 * bias:.4g}", f"{100 * rmse:.4g}",
                                  f"{rmse_ratio:.3f}", f"{100 * rms_error:.4g}", f"{mean_q:.3f}", *coverage))
            calls_rows.append((*label, warmup_calls, production_calls))
            comparisons[implementation].append((time_ratio, rmse_ratio, mean_q))

    overview_rows = [
        (implementation, *(format_range(column, ".2f") for column in zip(*values)))
        for implementation, values in comparisons.items()
    ]
    print_table("Overview", ("Implementation", "Time / VegasCXX", "RMSE / VegasCXX", "Mean Q"),
                overview_rows, ("---", "---:", "---:", "---:"))
    label_headers = ("Case", "neval", "Implementation")
    label_alignment = ("---", "---:", "---")
    print_table("Single-threaded timings", (*label_headers, "Warm-up (ms)", "Production (ms)",
                "Total (ms) [P25, P75]", "Time / VegasCXX"), timing_rows, label_alignment + ("---:",) * 4)
    print_table("Accuracy and consistency", (*label_headers, "Mean estimate", "Rel. bias (%)", "Rel. RMSE (%)",
                "RMSE / VegasCXX", "RMS standard error (%)", "Mean Q", "1σ", "1.96σ"),
                accuracy_rows, label_alignment + ("---:",) * 8)
    print_table("Actual sample counts per run", (*label_headers, "Warm-up", "Production"),
                calls_rows, label_alignment + ("---:",) * 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="path to vegas_benchmark")
    parser.add_argument("--hep-mc", type=Path, help="path to hep_mc_benchmark")
    parser.add_argument("--gsl", type=Path, help="path to gsl_benchmark")
    parser.add_argument("--neval", type=int, nargs="+", default=(20_000, 100_000),
                        help="requested evaluations per iteration (default: 20000 100000)")
    parser.add_argument("--seeds", type=int, default=64, help="independent seeds per case and budget (default: 64)")
    parser.add_argument("--repeats", type=int, default=3, help="timing repetitions per seed (default: 3)")
    parser.add_argument("--csv", type=Path, help="write all measurements and production iterations to CSV")
    options = parser.parse_args()
    # At least two samples per stratum must fit within the 25% uniform allocation.
    minimum_budget = 8 * max(case.strata_per_axis ** case.dimensions for case in CASES)
    if min(options.neval) < minimum_budget:
        parser.error(f"--neval requires at least {minimum_budget} evaluations")
    if options.seeds < 2 or options.repeats < 1:
        parser.error("use at least two seeds and one timing repetition")
    if vegas.__version__ != "6.4.1":
        parser.error("install vegas==6.4.1 for this comparison")

    executables = {VEGASCXX: options.executable.resolve(strict=True)}
    implementations = [VEGASCXX, PYTHON, PYTHON_BATCH]
    for implementation, executable in (("hep-mc", options.hep_mc), ("GSL VEGAS", options.gsl)):
        if executable:
            executables[implementation] = executable.resolve(strict=True)
            implementations.append(implementation)

    csv_file = options.csv.open("w", newline="", encoding="utf-8") if options.csv else nullcontext()
    groups = []
    with csv_file as stream:
        log = csv.writer(stream) if stream else None
        if log:
            log.writerow([
                "case", "neval", "implementation", "seed", "repeat", "exact",
                "warmup_calls", "production_calls", "warmup_ms", "production_ms",
                "estimate", "standard_error", "chi_square", "q",
                *(f"iteration_{i}_{field}" for i in range(1, PRODUCTION + 1) for field in ("estimate", "variance")),
            ])
        for neval in options.neval:
            for case in CASES:
                runs = measure(case, neval, implementations, executables, options.seeds, options.repeats, log)
                groups.append((case, neval, runs))
    report(groups, implementations)


if __name__ == "__main__":
    main()
