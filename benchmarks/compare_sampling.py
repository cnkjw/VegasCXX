#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare two analytic spectra through VegasCXX, Python vegas and optional Owens sources."""

import argparse
from collections import defaultdict
from io import StringIO
from pathlib import Path
import subprocess
import tempfile

import gvar
import numpy as np
import vegas


BINS = 38
BIN_VOLUME = 2.5 * 1.6
PASSES = 6
CENTERS = (np.arange(BINS) + 0.5) / BINS
EXACT = (CENTERS[:, None] + [-0.49, 1.0]) * 1.5**3 / (BINS * BIN_VOLUME)


def run(*args):
    return subprocess.check_output(args, text=True)


def cpp(driver, seed, mode, *args):
    header, rows = run(driver, mode, str(seed), *args).split("\n", 1)
    count, elapsed, total = map(float, header.split())
    return int(count), elapsed, total, np.loadtxt(StringIO(rows))


def fortran(driver, seed, *args):
    data = run(driver, str(seed), *args).split("HISTOGRAM")[-1]
    header, rows = data.split("\n", 1)
    count, total = header.split()
    return int(count), float(total), np.loadtxt(StringIO(rows))


def replay(directory, driver, owens):
    """Run identical C++ points through the original FHIST and HFILL."""
    events = directory / "points.txt"
    n, _, total, bins = cpp(driver, 40, "histogram", events)
    nf, integral, reference = fortran(owens, 40, events)
    np.testing.assert_equal((n, nf), (12000, 12000))
    np.testing.assert_allclose(total, integral, rtol=1e-12)
    np.testing.assert_allclose(bins, reference, rtol=1e-12, atol=1e-16)
    print(f"Owens replay, {n} points, max abs differences [A, B, sqrt(sumw2) A, B]")
    print(np.abs(bins - reference).max(axis=0))


def python_histogram(seed, mode):
    gvar.ranseed(seed)
    integ = vegas.Integrator(4 * [[0, 1]], nstrat=[5] * 4, neval=20_000)

    @vegas.lbatchintegrand
    def f(x):
        return (x[:, 0] - 0.49) * np.prod(1 + x[:, 1:], axis=1)

    integ(f, nitn=3)
    integ.set(adapt=False, neval=200_000)
    hist = np.zeros_like(EXACT)
    seen = 0

    def fill(x, w):
        nonlocal seen
        seen += len(w)
        index = np.minimum((x[:, 0] * BINS).astype(int), BINS - 1)
        scale = w * np.prod(1 + x[:, 1:], axis=1) / BIN_VOLUME
        for j, shift in enumerate([-0.49, 1.0]):
            hist[:, j] += np.bincount(index, (x[:, 0] + shift) * scale, minlength=BINS)

    if mode == "sample":
        # Refresh last_neval after changing the budget. Discard this pilot pass.
        n = sum(len(w) for _, w in integ.random_batch())
        w, x = integ.sample(nbatch=PASSES * n, mode="lbatch")
        fill(x, w)  # sample() already divides by the number of passes.
        np.testing.assert_equal(seen, PASSES * n)
    elif mode == "random":
        for _ in range(PASSES):
            for x, w in integ.random():
                i = min(int(x[0] * BINS), BINS - 1)
                scale = w * (1 + x[1]) * (1 + x[2]) * (1 + x[3]) / (PASSES * BIN_VOLUME)
                hist[i, 0] += (x[0] - 0.49) * scale
                hist[i, 1] += (x[0] + 1) * scale
                seen += 1
    else:
        for _ in range(PASSES):
            for x, w, cell in integ.random_batch(yield_hcube=True):
                np.testing.assert_equal(len(cell), len(w))
                fill(x, w / PASSES)
    return seen, hist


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

    spectra, counts, times = defaultdict(list), defaultdict(list), defaultdict(list)

    def record(name, n, bins):
        np.testing.assert_equal(bins.shape, EXACT.shape)
        # A broad guard against lost or repeated normalization factors.
        # Report the actual per-bin RMSE separately for each generator.
        np.testing.assert_allclose(bins, EXACT, rtol=0, atol=0.0015)
        spectra[name].append(bins)
        counts[name].append(n)

    modes = ["scalar", "weighted", "histogram", "sample", "batch", "batch_weighted"]
    for k in range(args.seeds):
        seed = 40 + k
        results = {}
        order = modes.copy() if k % 2 == 0 else modes[::-1]
        if k == 0:
            order.append("vector")
        for mode in order:
            n, elapsed, total, bins = cpp(driver, seed, mode)
            np.testing.assert_equal(n, 1_200_000)
            times[mode].append(elapsed)
            results[mode] = n, total, bins
        n, total, bins = results["histogram"]
        record("VegasCXX", n, bins[:, :2])
        np.testing.assert_allclose(bins[:, 0].sum() * BIN_VOLUME, total, atol=1e-12, rtol=0)
        for mode, (_, other, rows) in results.items():
            np.testing.assert_allclose(other, total, atol=1e-12, rtol=0)
            if mode not in ("scalar", "weighted"):
                columns = 2 if mode == "vector" else 4
                np.testing.assert_allclose(rows[:, :columns], bins[:, :columns], atol=1e-13, rtol=0)
        if args.owens:
            nf, _, rows = fortran(owens, seed)
            record("Owens VSUP", nf, rows[:, :2])
        for name in (["random_batch", "random", "sample"] if k == 0 else ["random_batch"]):
            record("Python " + name, *python_histogram(seed, name))

    print(f"Python vegas {vegas.__version__}, first seed 40, exact totals {EXACT.sum(axis=0)*BIN_VOLUME}")
    print("method, seeds, mean evaluations, mean totals A/B, per-bin RMSE A/B")
    for name, h in spectra.items():
        mean = np.mean(h, axis=0).sum(axis=0) * BIN_VOLUME
        rmse = np.sqrt(np.mean((h - EXACT)**2, axis=(0, 1)))
        print(name, len(h), np.mean(counts[name]), mean, rmse)
    print("C++ median production times in ms (vector runs once)")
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
    options = parser.parse_args()
    if options.seeds < 1:
        parser.error("--seeds must be positive")
    with tempfile.TemporaryDirectory() as temp:
        compare(options, Path(temp))
    if options.before:
        regression(options)
