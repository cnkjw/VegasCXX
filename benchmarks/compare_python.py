"""Compare VEGAS implementations using matched actual calls in every iteration."""

# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

import gvar
import numpy as np
import vegas


REFERENCE_VERSION = "6.4.1"
WARMUP = 6
PRODUCTION = 4
NOMINAL_BUDGET = 20_000


@vegas.lbatchintegrand
def smooth(x):
    return np.exp(0.7 * x.sum(axis=1))


@vegas.lbatchintegrand
def signed(x):
    return (x[:, 0] - 0.49) * x[:, 1] ** 2


@vegas.lbatchintegrand
def diagonal(x):
    first = -200 * np.square(x - 0.23).sum(axis=1)
    second = -200 * np.square(x - 0.77).sum(axis=1)
    return np.exp(first) + np.exp(second)


def gaussian_integral(center):
    a = math.sqrt(200)
    return (math.erf(a * (1 - center)) + math.erf(a * center)) * math.sqrt(math.pi) / (2 * a)


CASES = (
    ("smooth", smooth, 3, 10, (math.expm1(0.7) / 0.7) ** 3),
    ("signed", signed, 2, 20, (0.5 - 0.49) / 3),
    ("diagonal", diagonal, 4, 5, sum(gaussian_integral(c) ** 4 for c in (0.23, 0.77))),
)


@dataclass(frozen=True)
class Estimate:
    mean: float
    error: float
    training_seconds: float
    production_seconds: float
    native_error: float

    @property
    def total_seconds(self):
        return self.training_seconds + self.production_seconds


def reference(function, dim, side, seed):
    gvar.ranseed(seed)
    start = perf_counter()
    integrate = vegas.Integrator(
        [[0, 1]] * dim, neval=NOMINAL_BUDGET, nstrat=[side] * dim, nitn=1, nproc=1
    )
    warmup_budgets = [int(integrate(function).sum_neval) for _ in range(WARMUP)]
    trained = perf_counter()
    result = integrate(function, adapt=False, nitn=PRODUCTION)
    mean, error = float(result.mean), float(result.sdev)
    finished = perf_counter()
    production_budget = int(integrate.last_neval)
    if result.sum_neval != PRODUCTION * production_budget:
        raise RuntimeError("reference production did not use a fixed budget")
    estimate = Estimate(mean, error, trained - start, finished - trained, error)
    return estimate, warmup_budgets, production_budget


def cpp(executable, name, method, seed, warmup_budgets, production_budget):
    arguments = [name, method, seed, PRODUCTION, production_budget, *warmup_budgets]
    output = subprocess.check_output([executable, *map(str, arguments)], text=True)
    mean, error, production_calls, warmup_calls, training, production, native_error = output.split()
    if int(warmup_calls) != sum(warmup_budgets) or int(production_calls) != PRODUCTION * production_budget:
        raise RuntimeError("C++ and Python budgets do not match")
    return Estimate(*map(float, (mean, error, training, production, native_error)))


def coverage(estimates, exact, width, native=False):
    covered = sum(
        abs(estimate.mean - exact) <= width * (estimate.native_error if native else estimate.error)
        for estimate in estimates
    )
    return f"{covered}/{len(estimates)}"


def report(name, method, estimates, exact):
    mean = statistics.fmean(estimate.mean for estimate in estimates)
    variance = statistics.variance(estimate.mean for estimate in estimates)
    rms_error = math.sqrt(statistics.fmean(estimate.error**2 for estimate in estimates))

    print(
        f"| {name} | {method} | {exact:.8g} | {mean:.8g} | {variance:.4g} "
        f"| {rms_error:.4g} | {coverage(estimates, exact, 1)} | {coverage(estimates, exact, 1.96)} |"
    )


def original_comparison(executable, seeds):
    print("| Case | Method | Exact | Mean | Empirical variance | RMS reported error | 1σ | 1.96σ |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, function, dim, side, exact in CASES:
        runs = {"Python VEGAS+": [], "C++ VEGAS+": [], "C++ uniform strata": []}
        for seed in range(1, seeds + 1):
            estimate, warmup_budgets, production_budget = reference(function, dim, side, seed)
            runs["Python VEGAS+"].append(estimate)
            for label, method in (("C++ VEGAS+", "plus"), ("C++ uniform strata", "uniform")):
                runs[label].append(cpp(executable, name, method, seed, warmup_budgets, production_budget))
        for method, estimates in runs.items():
            report(name, method, estimates, exact)


def performance_row(name, method, seeded_runs, exact):
    estimates = [runs[0] for runs in seeded_runs]
    warmup = [1000 * statistics.median(r.training_seconds for r in runs) for runs in seeded_runs]
    production = [1000 * statistics.median(r.production_seconds for r in runs) for runs in seeded_runs]
    total = [1000 * statistics.median(r.total_seconds for r in runs) for runs in seeded_runs]
    lower, _, upper = statistics.quantiles(total, method="inclusive")
    variance = statistics.variance(estimate.mean for estimate in estimates)
    rms_error = math.sqrt(statistics.fmean(estimate.error**2 for estimate in estimates))
    print(
        f"| {name} | {method} | {statistics.median(warmup):.3f} "
        f"| {statistics.median(production):.3f} | {statistics.median(total):.3f} "
        f"[{lower:.3f}, {upper:.3f}] | {variance:.4g} | {rms_error:.4g} "
        f"| {coverage(estimates, exact, 1)} | {coverage(estimates, exact, 1.96)} |",
        flush=True,
    )


def check_repeat(estimate, prior):
    measured = (estimate.mean, estimate.error, estimate.native_error)
    if not all(math.isfinite(value) for value in measured) or min(measured[1:]) < 0:
        raise RuntimeError("solver reported an invalid estimate or error")
    if prior and measured != (prior[0].mean, prior[0].error, prior[0].native_error):
        raise RuntimeError("repeating a seed changed the integral estimate")


def performance_comparison(executable, hep, seeds, repeats, log):
    methods = ("VegasCXX", "Python vegas 6.4.1", "hep-mc")
    native_rows = []
    budget_rows = []
    if log:
        log.writerow([
            "case", "method", "seed", "repeat", "exact",
            *(f"warmup_{i}_calls" for i in range(1, WARMUP + 1)), "production_calls_per_iteration",
            "warmup_ms", "production_ms", "mean", "error", "native_error",
        ])
    print("| Case | Implementation | Warm-up ms | Production ms | Total ms [Q1, Q3] | "
          "Empirical variance | RMS reported error | 1σ | 1.96σ |", flush=True)
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", flush=True)
    for name, function, dim, side, exact in CASES:
        results = {method: [] for method in methods}
        warmup_totals = []
        production_totals = []
        for seed in range(1, seeds + 1):
            _, warmup_budgets, production_budget = reference(function, dim, side, seed)
            warmup_totals.append(sum(warmup_budgets))
            production_totals.append(PRODUCTION * production_budget)
            per_seed = {method: [] for method in methods}
            for repeat in range(repeats):
                offset = (seed - 1 + repeat) % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    if method == methods[1]:
                        estimate, used_warmup, used_production = reference(function, dim, side, seed)
                        if used_warmup != warmup_budgets or used_production != production_budget:
                            raise RuntimeError("Python replay changed the matched budgets")
                    else:
                        driver, mode = (executable, "plus") if method == methods[0] else (hep, "hep")
                        estimate = cpp(driver, name, mode, seed, warmup_budgets, production_budget)
                    check_repeat(estimate, per_seed[method])
                    per_seed[method].append(estimate)
                    if log:
                        log.writerow([
                            name, method, seed, repeat + 1, exact, *warmup_budgets, production_budget,
                            1000 * estimate.training_seconds, 1000 * estimate.production_seconds,
                            estimate.mean, estimate.error, estimate.native_error,
                        ])
            for method in methods:
                results[method].append(per_seed[method])
        for method in methods:
            performance_row(name, method, results[method], exact)
        native = [runs[0] for runs in results[methods[2]]]
        native_rows.append(
            f"| {name} | {coverage(native, exact, 1, native=True)} "
            f"| {coverage(native, exact, 1.96, native=True)} |"
        )
        budget_rows.append(
            f"| {name} | {min(warmup_totals):,}–{max(warmup_totals):,} "
            f"| {min(production_totals):,}–{max(production_totals):,} |"
        )
    print("\n| Case | hep-mc native 1σ | hep-mc native 1.96σ |")
    print("| --- | ---: | ---: |")
    print(*native_rows, sep="\n")
    print("\n| Case | Warm-up calls per run | Production calls per run |")
    print("| --- | ---: | ---: |")
    print(*budget_rows, sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="path to the C++ vegas_benchmark executable")
    parser.add_argument("--hep-mc", type=Path, help="path to hep_mc_benchmark for the timed comparison")
    parser.add_argument("--seeds", type=int, default=32, help="number of independent runs per case")
    parser.add_argument("--repeats", type=int, default=3, help="timed repetitions per seed in three-way mode")
    parser.add_argument("--csv", type=Path, help="write per-seed budgets, timings and estimates in three-way mode")
    options = parser.parse_args()
    if options.seeds < 2:
        parser.error("--seeds requires at least two runs")
    if options.repeats < 1:
        parser.error("--repeats requires at least one timing per seed")
    if options.csv and not options.hep_mc:
        parser.error("--csv requires --hep-mc")
    if vegas.__version__ != REFERENCE_VERSION:
        parser.error(f"install vegas=={REFERENCE_VERSION} for the reference")
    executable = options.executable.resolve(strict=True)
    if options.hep_mc:
        hep = options.hep_mc.resolve(strict=True)
        csv_file = options.csv.open("w", newline="", encoding="utf-8") if options.csv else nullcontext()
        with csv_file as stream:
            log = csv.writer(stream) if stream else None
            performance_comparison(executable, hep, options.seeds, options.repeats, log)
    else:
        original_comparison(executable, options.seeds)


if __name__ == "__main__":
    main()
