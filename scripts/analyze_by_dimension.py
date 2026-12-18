"""Per-dimension marginal analysis of the EvoScore benchmark.

For each factor of the parametric design grid (aspect ratio, item width,
aspect-ratio variance, width variance, episode length), fix one level and
average across the categories sharing it.  Reports, per level:

  * EvoScore (``FunSearch`` in the raw data) mean utilization,
  * the best non-EvoScore baseline at that level (marginal mean) and its name,
  * the marginal advantage (EvoScore - best baseline),
  * EvoScore's per-category win rate vs the best competitor in each category,
  * the mean per-category advantage vs that best competitor.

BestFit+Contact is excluded (reserved for a separate study), matching the paper.

Usage:
    python scripts/analyze_by_dimension.py \
        --summary results/benchmark_funsearch_20260614/summary.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

ES = "FunSearch"  # EvoScore, as recorded in the raw data
EXCLUDE = {"BestFit+Contact"}

FACTORS = [
    ("Mean aspect ratio (h/w)", "ar_label", ["square", "moderate", "elongated"]),
    ("Mean item width", "area_label", ["small", "medium", "large"]),
    ("Aspect-ratio variance", "ar_var_label", ["low_ar_var", "high_ar_var"]),
    ("Width variance", "area_var_label", ["low_area_var", "high_area_var"]),
    ("Episode length", "num_items", [10, 100]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True, help="Path to summary.csv")
    args = ap.parse_args()

    s = pd.read_csv(args.summary)
    s = s[~s.heuristic.isin(EXCLUDE)].copy()

    piv = s.pivot_table(index="category", columns="heuristic", values="mean_util")
    meta = s.drop_duplicates("category").set_index("category")[
        ["ar_label", "area_label", "ar_var_label", "area_var_label", "num_items"]
    ]
    comp_cols = [c for c in piv.columns if c != ES]

    print(f"categories={len(piv)}  methods={piv.shape[1]} (BestFit+Contact excluded)")
    print("overall EvoScore mean util =", round(piv[ES].mean(), 4))

    for title, col, levels in FACTORS:
        print(f"\n### {title}")
        hdr = (f"{'level':<14}{'#cat':>5}{'EvoScore':>10}{'bestBase':>10}  "
               f"{'baseName':<16}{'Δvsbest':>9}{'wins':>8}{'meanΔ/cat':>11}")
        print(hdr)
        for lv in levels:
            idx = meta.index[meta[col] == lv]
            P = piv.loc[idx]
            es = P[ES]
            marg = P[comp_cols].mean()
            bname, bval = marg.idxmax(), marg.max()
            bestcomp = P[comp_cols].max(axis=1)
            wins = int((es > bestcomp + 1e-9).sum())
            print(f"{str(lv):<14}{len(idx):>5}{es.mean():>10.4f}{bval:>10.4f}  "
                  f"{bname:<16}{es.mean() - bval:>+9.4f}"
                  f"{f'{wins}/{len(idx)}':>8}{np.mean(es - bestcomp):>+11.4f}")


if __name__ == "__main__":
    main()
