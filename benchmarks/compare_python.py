"""Compare production estimates using matched actual calls in every iteration."""

# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import statistics
import subprocess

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


def reference(function, dim, side, seed):
    gvar.ranseed(seed)
    integrate = vegas.Integrator(
        [[0, 1]] * dim, neval=NOMINAL_BUDGET, nstrat=[side] * dim, nitn=1
    )
    warmup_budgets = [int(integrate(function).sum_neval) for _ in range(WARMUP)]
    result = integrate(function, adapt=False, nitn=PRODUCTION)
    production_budget = int(integrate.last_neval)
    if result.sum_neval != PRODUCTION * production_budget:
        raise RuntimeError("reference production did not use a fixed budget")
    return Estimate(result.mean, result.sdev), warmup_budgets, production_budget


def cpp(executable, name, method, seed, warmup_budgets, production_budget):
    arguments = [name, method, seed, PRODUCTION, production_budget, *warmup_budgets]
    output = subprocess.check_output([executable, *map(str, arguments)], text=True)
    mean, error, production_calls, warmup_calls = output.split()
    if int(warmup_calls) != sum(warmup_budgets) or int(production_calls) != PRODUCTION * production_budget:
        raise RuntimeError("C++ and Python budgets do not match")
    return Estimate(float(mean), float(error))


def report(name, method, estimates, exact):
    mean = statistics.fmean(estimate.mean for estimate in estimates)
    variance = statistics.variance(estimate.mean for estimate in estimates)
    rms_error = math.sqrt(statistics.fmean(estimate.error**2 for estimate in estimates))

    def inside(width):
        return sum(abs(estimate.mean - exact) <= width * estimate.error for estimate in estimates)

    print(
        f"| {name} | {method} | {exact:.8g} | {mean:.8g} | {variance:.4g} "
        f"| {rms_error:.4g} | {inside(1)}/{len(estimates)} | {inside(1.96)}/{len(estimates)} |"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="path to the C++ vegas_benchmark executable")
    parser.add_argument("--seeds", type=int, default=32, help="number of independent runs per case")
    options = parser.parse_args()
    if options.seeds < 2:
        parser.error("--seeds requires at least two runs")
    if vegas.__version__ != REFERENCE_VERSION:
        parser.error(f"install vegas=={REFERENCE_VERSION} for the reference")
    executable = options.executable.resolve(strict=True)
    print("| Case | Method | Exact | Mean | Empirical variance | RMS reported error | 1σ | 1.96σ |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, function, dim, side, exact in CASES:
        runs = {"Python VEGAS+": [], "C++ VEGAS+": [], "C++ uniform strata": []}
        for seed in range(1, options.seeds + 1):
            estimate, warmup_budgets, production_budget = reference(function, dim, side, seed)
            runs["Python VEGAS+"].append(estimate)
            for label, method in (("C++ VEGAS+", "plus"), ("C++ uniform strata", "uniform")):
                runs[label].append(cpp(executable, name, method, seed, warmup_budgets, production_budget))
        for method, estimates in runs.items():
            report(name, method, estimates, exact)


if __name__ == "__main__":
    main()
