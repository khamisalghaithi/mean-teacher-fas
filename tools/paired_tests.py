"""Paired comparison of the CeFA methods over label subsets (seeds 0-4).

For a given seed every method is trained on the same labeled videos, so the methods are compared through
per-seed ACER differences. Prints the mean difference, a 95% t interval and an exact sign-flip p-value.
With five seeds the smallest two-sided sign-flip p-value is 2/32 = 0.0625.
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

RUNS = Path(__file__).resolve().parent.parent / "work" / "results"
SEEDS = range(5)
NAMES = {"sup": "E1", "mt": "E3", "kd": "E4"}


def acer(method, sub, budget):
    runs = [json.loads((RUNS / f"{method}_{sub}_{budget}_hidden_s{s}.json").read_text()) for s in SEEDS]
    return 100 * np.array([r["acer"] for r in runs])


def compare(d):
    half = stats.t.ppf(0.975, len(d) - 1) * stats.sem(d)
    flips = np.array(list(itertools.product([1, -1], repeat=len(d))))
    p = np.mean(np.abs(flips @ d) >= abs(d.sum()) - 1e-9)
    return d.mean(), d.mean() - half, d.mean() + half, stats.ttest_1samp(d, 0).pvalue, p


def main():
    for budget in (100, 400):
        a = {(m, s): acer(m, s, budget) for m in NAMES for s in ("2_1", "2_2")}
        a.update({(m, "mean"): (a[m, "2_1"] + a[m, "2_2"]) / 2 for m in NAMES})
        for sub in ("2_1", "2_2", "mean"):
            for m, ref in (("mt", "sup"), ("kd", "sup"), ("kd", "mt")):
                d = a[m, sub] - a[ref, sub]
                mean, lo, hi, pt, ps = compare(d)
                print(f"{budget} {sub:4s} {NAMES[m]}-{NAMES[ref]}: {mean:+.2f} [{lo:+.2f}, {hi:+.2f}] "
                      f"t p={pt:.3f} sign-flip p={ps:.4f} | " + ", ".join(f"{x:+.2f}" for x in d))


if __name__ == "__main__":
    main()
