#!/usr/bin/env python
"""Reproduce the inferential statistics quoted in the paper.

Computes, from the raw per-episode CSVs (no benchmark re-runs):

1. Fitted-vs-direct equivalence on the real holdout (paper §5.4):
   paired mean Δ, 95% CI, and a paired-t TOST at the ±0.01 margin.
2. Holm–Bonferroni check over the 11 paired Wilcoxon tests of Table 2.
3. EvoScore vs Relative-Rank paired W/T/L + Wilcoxon (Table 2, rank 3).
4. Fair-protocol parity (paper §4.2c): Relative-Rank and Lowest-Top vs RP-MaxRects-BL
   per-category mean Δ and max |Δ|, at both episode lengths.

Usage::

    python scripts/compute_paper_stats.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from scipy.stats import wilcoxon

SYNTH_CSV = "results/benchmark_funsearch_20260614/results.csv"
REAL_CSV = "results/benchmark_real_data/results.csv"
TOST_MARGIN = 0.01  # one percentage point of utilization

TABLE2_BASELINES = [
    "Lowest-Top", "Relative-Rank", "RP-MaxRects-BL", "Best-Fit",
    "RP-Skyline-BLWm", "RP-Skyline-BL", "RP-MaxRects-BSSF", "Bottom-Left",
    "RP-MaxRects-BAF", "RP-MaxRects-BLSF", "Max-Contact",
]


def paired_series(df, name_a, name_b, keys):
    a = df[df.heuristic == name_a].set_index(keys)["utilization"]
    b = df[df.heuristic == name_b].set_index(keys)["utilization"]
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common]


def equivalence_report(real):
    print("== 1. Fitted vs direct on the real holdout (paired) ==")
    for n in sorted(real["num_items"].unique()):
        sub = real[real.num_items == n]
        a, b = paired_series(sub, "FunSearch(direct)", "FunSearch(fitted)",
                             ["episode"])
        d = (a - b).values
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        half = se * tdist.ppf(0.975, len(d) - 1)
        # TOST: reject both H0: d <= -margin and H0: d >= margin
        p_lo = 1 - tdist.cdf((m + TOST_MARGIN) / se, len(d) - 1)
        p_hi = tdist.cdf((m - TOST_MARGIN) / se, len(d) - 1)
        w, t, l = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
        _, p_wilcoxon = wilcoxon(a, b)
        print(f"  n={n}: mean Δ={m:+.4f}, 95% CI [{m - half:+.4f}, {m + half:+.4f}], "
              f"W/T/L={w}/{t}/{l}, Wilcoxon p={p_wilcoxon:.3g}, "
              f"TOST(±{TOST_MARGIN}) p={max(p_lo, p_hi):.2e}")


def table2_report(synth):
    print("\n== 2+3. Table 2 paired Wilcoxon tests + Holm–Bonferroni ==")
    fs = synth[synth.heuristic == "FunSearch"].set_index(
        ["category", "episode"])["utilization"]
    results = []
    for h in TABLE2_BASELINES:
        o = synth[synth.heuristic == h].set_index(
            ["category", "episode"])["utilization"]
        common = fs.index.intersection(o.index)
        d = fs.loc[common] - o.loc[common]
        _, p = wilcoxon(fs.loc[common], o.loc[common])
        results.append((h, d.mean(), int((d > 0).sum()), int((d == 0).sum()),
                        int((d < 0).sum()), p))
        print(f"  vs {h:18s}: Δ={d.mean():+.4f}, "
              f"W/T/L={results[-1][2]}/{results[-1][3]}/{results[-1][4]}, "
              f"p={p:.3g}")
    m = len(results)
    ordered = sorted(results, key=lambda r: r[5])
    holm_ok = all(p <= 0.05 / (m - i) for i, (*_, p) in enumerate(ordered))
    print(f"  Holm–Bonferroni over {m} tests: all significant = {holm_ok} "
          f"(largest raw p = {ordered[-1][5]:.3g}, {ordered[-1][0]})")


def parity_report(synth):
    print("\n== 4. Fair-protocol parity vs RP-MaxRects-BL ==")
    keys = ["category", "episode"]
    for name in ("Relative-Rank", "Lowest-Top"):
        for n in sorted(synth["num_items"].unique()):
            sub = synth[synth.num_items == n]
            own = sub[sub.heuristic == name]
            lib = sub[sub.heuristic == "RP-MaxRects-BL"]
            d = (own.groupby("category")["utilization"].mean()
                 - lib.groupby("category")["utilization"].mean()).dropna()
            e = (own.set_index(keys)["utilization"]
                 - lib.set_index(keys)["utilization"]).dropna()
            same = int((e.abs() < 1e-12).sum())
            print(f"  {name}, n={n}: mean Δ={d.mean():+.5f}, "
                  f"max|Δ|={d.abs().max():.4f} over {len(d)} categories; "
                  f"identical episodes {same}/{len(e)}")


def main():
    synth = pd.read_csv(SYNTH_CSV)
    real = (pd.read_csv(REAL_CSV)
            .query("eval_dataset == 'real'")
            .drop_duplicates(["heuristic", "num_items", "episode"]))
    equivalence_report(real)
    table2_report(synth)
    parity_report(synth)


if __name__ == "__main__":
    main()
