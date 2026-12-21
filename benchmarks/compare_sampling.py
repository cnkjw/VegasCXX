#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare two analytic spectra through VegasCXX, Python vegas and optional Owens sources."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import gvar
import numpy as np
import vegas


BINS = 38
BIN_VOLUME = 2.5 * 1.6
PASSES = 6
POLICIES = ("preserve", "recompute", "automatic")
CENTERS = (np.arange(BINS) + 0.5) / BINS
EXACT = (CENTERS[:, None] + [-0.49, 1.0]) * 1.5**3 / (BINS * BIN_VOLUME)


def run(*args):
    return subprocess.check_output(args, text=True)


@dataclass
class Run:
    trained: int
    train_s: float
    points: int
    production_s: float
    total: float
    bins: np.ndarray

    @property
    def totals(self):
        return self.bins[:, :2].sum(axis=0) * BIN_VOLUME


def parse(data):
    header, rows = data.split("\n", 1)
    trained, train_s, count, elapsed, total = header.split()
    return Run(int(trained), float(train_s), int(count), float(elapsed),
               float(total), np.loadtxt(StringIO(rows)))


def cpp(driver, seed, mode, *args):
    return parse(run(driver, mode, str(seed), *args))


def fortran(driver, seed, *args):
    return parse(run(driver, str(seed), *args).split("HISTOGRAM")[-1])


def replay(directory, driver, owens):
    """Run identical C++ points through the original FHIST and HFILL."""
    events = directory / "points.txt"
    c = cpp(driver, 40, "histogram", events)
    f = fortran(owens, 40, events)
    np.testing.assert_equal((c.points, f.points), (12000, 12000))
    np.testing.assert_allclose(c.total, f.total, rtol=1e-12)
    np.testing.assert_allclose(c.bins, f.bins, rtol=1e-12, atol=1e-16)
    print(f"Owens replay, {c.points} points, max abs differences [A, B, sqrt(sumw2) A, B]")
    print(np.abs(c.bins - f.bins).max(axis=0))


def python_histogram(seed, matched=False, mode="random_batch"):
    gvar.ranseed(seed)
    layout = dict(nstrat=[10] * 4, beta=0, maxinc_axis=170) if matched else dict(nstrat=[5] * 4)
    integ = vegas.Integrator(4 * [[0, 1]], neval=20_000, **layout)

    @vegas.lbatchintegrand
    def f(x):
        return (x[:, 0] - 0.49) * np.prod(1 + x[:, 1:], axis=1)

    hist = np.zeros((BINS, 4))
    seen = 0

    def fill(x, w):
        nonlocal seen
        seen += len(w)
        index = np.minimum((x[:, 0] * BINS).astype(int), BINS - 1)
        scale = w * (1 + x[:, 1]) * (1 + x[:, 2]) * (1 + x[:, 3]) / BIN_VOLUME
        for j, shift in enumerate([-0.49, 1.0]):
            q = (x[:, 0] + shift) * scale
            hist[:, j] += np.bincount(index, q, minlength=BINS)
            hist[:, j + 2] += np.bincount(index, q * q, minlength=BINS)

    start = perf_counter()
    trained = integ(f, nitn=3)
    split = perf_counter()
    if matched:
        integ.set(adapt=False, nitn=PASSES, neval=167_042, nstrat=[17] * 4)
    else:
        integ.set(adapt=False, nitn=PASSES, neval=200_000)

    if mode == "sample":
        # Check only. Refresh last_neval after changing the budget.
        n = sum(len(w) for _, w in integ.random_batch())
        w, x = integ.sample(nbatch=PASSES * n, mode="lbatch")
        fill(x, w)
        np.testing.assert_equal(seen, PASSES * n)
    elif mode == "random":
        for _ in range(PASSES):
            for x, w in integ.random():
                i = min(int(x[0] * BINS), BINS - 1)
                scale = w * (1 + x[1]) * (1 + x[2]) * (1 + x[3]) / (PASSES * BIN_VOLUME)
                for j, shift in enumerate([-0.49, 1.0]):
                    q = (x[0] + shift) * scale
                    hist[i, j] += q
                    hist[i, j + 2] += q * q
                seen += 1
    else:
        for _ in range(PASSES):
            for x, w in integ.random_batch():
                fill(x, w / PASSES)
    elapsed = perf_counter() - split
    np.testing.assert_equal(list(integ.nstrat), [17] * 4 if matched else [13, 13, 12, 12])
    np.testing.assert_equal(seen, PASSES * (167_042 if matched else 194_688))
    hist[:, 2:] = np.sqrt(hist[:, 2:])
    return Run(int(trained.sum_neval), split - start, seen, elapsed, hist[:, 0].sum() * BIN_VOLUME, hist)


def check_run(result, matched):
    if matched:
        np.testing.assert_equal((result.trained, result.points), (60_000, 1_002_252))
    np.testing.assert_equal(result.bins.shape, (BINS, 4))
    np.testing.assert_allclose(result.totals[0], result.total, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.bins[:, :2], EXACT, rtol=0, atol=0.0015)


def summarize(name, runs):
    # Axis 0 is seed, axis 1 is timing repeat. Count each random stream once.
    first = [group[0] for group in runs]
    train = [r.trained for r in first]
    points = [r.points for r in first]
    seconds = np.array([[[r.train_s, r.production_s, r.train_s + r.production_s]
                         for r in group] for group in runs])
    median = np.median(np.median(seconds, axis=1), axis=0)
    totals = np.array([r.totals for r in first])
    spectra = np.array([r.bins[:, :2] for r in first])
    exact_total = EXACT.sum(axis=0) * BIN_VOLUME
    rmse = np.sqrt(np.mean((totals - exact_total)**2, axis=0))
    # Resample seeds, preserving all within-histogram correlations.
    mse = np.mean((spectra - EXACT) ** 2, axis=1)
    bin_rmse = np.sqrt(mse.mean(axis=0))
    print(name, "actual train/production", np.mean(train), np.mean(points),
          "train range", (min(train), max(train)), "production range", (min(points), max(points)))
    print("  medians (ms) train, production, combined", median * 1000)
    print("  mean totals", totals.mean(axis=0), "total RMSE", rmse, "bin RMSE", bin_rmse)
    if len(first) > 1:
        indices = np.random.default_rng(18).integers(0, len(first), (10_000, len(first)))
        samples = np.sqrt(mse[indices].mean(axis=1))
        print("  bin RMSE 95% intervals A/B", np.percentile(samples, [2.5, 97.5], axis=0).T)


def compare(args, directory):
    driver = args.build.resolve() / "sampling_benchmark"
    if args.owens:
        owens = directory / "owens"
        sources = [args.owens / name for name in ("vsup.f", "tstfrag.f", "hist.f")]
        subprocess.run(
            [
                "gfortran", "-std=legacy", "-O3", "-fno-align-commons",
                Path(__file__).with_name("owens_histogram.f90"), *sources, "-o", owens,
            ],
            check=True,
        )
        replay(directory, driver, owens)

    print(f"Python vegas {vegas.__version__}, {args.seeds} seeds from 40, {args.repeats} repeats")
    print("Exact totals", EXACT.sum(axis=0) * BIN_VOLUME)
    results = defaultdict(list)
    times = defaultdict(list)
    rows = []
    modes = ["scalar", "weighted", "sample", "batch", "batch_weighted"]
    for k in range(args.seeds):
        seed = 40 + k
        current = defaultdict(list)
        for repeat in range(args.repeats):
            schedules = ("requested", "matched")
            for schedule in (schedules if (k + repeat) % 2 == 0 else schedules[::-1]):
                matched = schedule == "matched"
                prefix = "matched-" if matched else ""
                jobs = {
                    f"VegasCXX-{policy}": lambda p=policy: cpp(driver, seed, prefix + p)
                    for policy in POLICIES
                }
                jobs["Python"] = lambda: python_histogram(seed, matched)
                if args.owens:
                    jobs["Owens"] = lambda: fortran(owens, seed, schedule)
                names = list(jobs)
                offset = (k + repeat) % len(names)
                for name in names[offset:] + names[:offset]:
                    r = jobs[name]()
                    check_run(r, matched)
                    if name.startswith("VegasCXX-") and not matched:
                        np.testing.assert_equal((r.trained, r.points), (60_000, 1_200_000))
                    group = current[schedule, name]
                    if group:
                        np.testing.assert_array_equal(r.bins, group[0].bins)
                    group.append(r)
                    rows.append([schedule, name, seed, repeat, r.trained, r.points, r.train_s,
                                 r.production_s, *r.totals, *np.mean((r.bins[:, :2] - EXACT)**2, axis=0)])
                # Both budgets change the balanced layout, so the two streams must coincide.
                np.testing.assert_array_equal(current[schedule, "VegasCXX-automatic"][-1].bins,
                                              current[schedule, "VegasCXX-recompute"][-1].bins)
        for key, group in current.items():
            results[key].append(group)
        if args.owens:
            # Both requests must give the same integer counts and histogram as unmodified VSUP.
            original = fortran(owens, seed)
            for schedule in ("requested", "matched"):
                timed = current[schedule, "Owens"][0]
                np.testing.assert_equal((timed.trained, timed.points), (original.trained, original.points))
                np.testing.assert_array_equal(timed.bins, original.bins)

        baseline = current["requested", "VegasCXX-preserve"][0]
        for mode in (modes if k % 2 == 0 else modes[::-1]) + (["vector"] if k == 0 else []):
            other = cpp(driver, seed, mode)
            times[mode].append(other.production_s)
            np.testing.assert_allclose(other.total, baseline.total, atol=1e-12, rtol=0)
            if mode not in ("scalar", "weighted"):
                columns = 2 if mode == "vector" else 4
                np.testing.assert_allclose(
                    other.bins[:, :columns], baseline.bins[:, :columns], atol=1e-13, rtol=0
                )
        if k == 0:
            for mode in ("random", "sample"):
                check_run(python_histogram(seed, mode=mode), False)

    if args.csv:
        with args.csv.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["schedule", "method", "seed", "repeat", "train_points", "points",
                             "train_s", "production_s", "total_A", "total_B", "bin_mse_A", "bin_mse_B"])
            writer.writerows(rows)
    for key, runs in results.items():
        summarize(" ".join(key), runs)
    print("Other C++ modes, median production time in ms (vector runs once)")
    for mode, seconds in times.items():
        print(mode, round(1000 * np.median(seconds), 3))


def regression(args):
    """Alternate the original scalar benchmark between two Release builds."""
    for case in ("signed", "smooth", "diagonal"):
        ratios = []
        for k in range(args.seeds + 1):
            runs = {}
            order = (args.before, args.build) if k % 2 == 0 else (args.build, args.before)
            for build in order:
                out = run(build.resolve() / "vegas_benchmark", case, str(40 + k), "250000", "4", "6")
                runs[build] = out.splitlines()
            a, b = runs[args.before], runs[args.build]
            np.testing.assert_equal(a[1:], b[1:])
            np.testing.assert_equal(a[0].split()[:2], b[0].split()[:2])
            if k:  # discard the first pair
                ratios.append([float(b[0].split()[j]) / float(a[0].split()[j]) for j in (2, 3)])
        print(case, "median after/before, training and production", np.median(ratios, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="VegasCXX build with benchmarks enabled")
    parser.add_argument("--owens", type=Path, help="directory containing vsup.f, tstfrag.f and hist.f")
    parser.add_argument("--before", type=Path, help="optional unmodified scalar benchmark build")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3, help="timings per seed and schedule")
    parser.add_argument("--csv", type=Path, help="save counts, timings, totals and bin errors")
    options = parser.parse_args()
    if min(options.seeds, options.repeats) < 1:
        parser.error("--seeds and --repeats must be positive")
    with tempfile.TemporaryDirectory() as temp:
        compare(options, Path(temp))
    if options.before:
        regression(options)
