#!/usr/bin/env python
"""FunSearch reference (strict recipe, Gemini 2.5 Flash Lite) on the real
logistics data, fitted and direct, vs the EvoScore variants of the paper.

Merges the per-run results.csv files of
    results/real_data_funsearch_gemini_20261108/{fitted,direct}_n{10,100}/
into results/real_data_funsearch_gemini_20261108/results.csv, checks that the
baseline rows are byte-identical to the main real-data study (same holdout),
and prints the paired comparisons on the real holdout.
"""
from __future__ import annotations
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, t as tdist

MAIN = "results/benchmark_real_data/results.csv"
BASE = "results/real_data_funsearch_gemini_20261108"
EXCL = {"BestFit+Contact", "Random"}
MARGIN = 0.01


def paired(a: pd.Series, b: pd.Series, label: str, tost=False) -> dict:
    idx = a.index.intersection(b.index); a, b = a.loc[idx], b.loc[idx]
    d = a - b; n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    half = tdist.ppf(0.975, n - 1) * se
    p = wilcoxon(a, b).pvalue if (d != 0).any() else 1.0
    out = dict(comparison=label, n=n, a=round(a.mean(), 4), b=round(b.mean(), 4),
               delta=round(m, 4), ci=f"[{m-half:+.4f}, {m+half:+.4f}]",
               wtl=f"{int((d>0).sum())}/{int((d==0).sum())}/{int((d<0).sum())}",
               p=f"{p:.2g}")
    if tost:
        p_lo = 1 - tdist.cdf((m + MARGIN) / se, n - 1); p_hi = tdist.cdf((m - MARGIN) / se, n - 1)
        out["tost_p"] = f"{max(p_lo, p_hi):.2g}"
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default=BASE); ap.add_argument("--main", default=MAIN)
    args = ap.parse_args(); base = Path(args.base)
    parts = [pd.read_csv(f) for f in sorted(glob.glob(str(base / "*_n*/results.csv")))]
    assert parts, "no results yet"
    fsr = pd.concat(parts, ignore_index=True); fsr.to_csv(base / "results.csv", index=False)
    main = pd.read_csv(args.main)
    keys = ["category", "eval_dataset", "episode", "heuristic"]
    # holdout identity check: every baseline row must match the main study exactly
    nb = lambda df: df[~df.heuristic.str.startswith("FunSearch") & (df.heuristic != "Random")]
    b1 = nb(main).set_index(keys)["utilization"]
    b2 = nb(fsr).set_index(keys)["utilization"]
    common = b1.index.intersection(b2.index)
    print(f"baseline rows compared: {len(common)}, max |diff| = {np.abs(b1.loc[common]-b2.loc[common]).max():.2e}")
    real_m = main[main.eval_dataset == "real"]; real_f = fsr[fsr.eval_dataset == "real"]
    rows = []
    for n in sorted(real_f.num_items.unique()):
        rm = real_m[real_m.num_items == n]; rf = real_f[real_f.num_items == n]
        ser = lambda df, h: df[df.heuristic == h].drop_duplicates(["episode"]).set_index("episode")["utilization"]
        base_means = rm[~rm.heuristic.isin(EXCL) & ~rm.heuristic.str.startswith("FunSearch")].groupby("heuristic").utilization.mean()
        best = base_means.idxmax()
        for st in ("direct", "fitted"):
            h = f"FunSearch({st})"
            if h not in set(rf.heuristic): continue
            rows.append(paired(ser(rm, h), ser(rf, h), f"n={n}: EvoScore-{st} vs FunSearch-{st}"))
            rows.append(paired(ser(rf, h), ser(rm, best), f"n={n}: FunSearch-{st} vs best baseline ({best})"))
        if {"FunSearch(direct)", "FunSearch(fitted)"} <= set(rf.heuristic):
            rows.append(paired(ser(rf, "FunSearch(direct)"), ser(rf, "FunSearch(fitted)"), f"n={n}: FunSearch-direct vs FunSearch-fitted", tost=True))
            rows.append(paired(ser(rm, "FunSearch(direct)"), ser(rm, "FunSearch(fitted)"), f"n={n}: EvoScore-direct vs EvoScore-fitted", tost=True))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    # synthetic-holdout shift of the fitted FunSearch program
    syn_f = fsr[(fsr.eval_dataset == "synthetic") & (fsr.heuristic == "FunSearch(fitted)")]
    for n, g in syn_f.groupby("num_items"):
        r = real_f[(real_f.num_items == n) & (real_f.heuristic == "FunSearch(fitted)")].utilization.mean()
        print(f"FunSearch-fitted n={n}: synthetic holdout {g.utilization.mean():.4f}, real {r:.4f}, shift {r-g.utilization.mean():+.4f}")
    # draws / cost / deployed program per run
    for d in sorted(base.glob("*_n*/funsearch_runs/*/*/")):
        dr = d / "draws.jsonl"
        if dr.exists():
            recs = [json.loads(l) for l in open(dr)]
            cost = sum((r.get("cost_usd") or 0) for r in recs)
            fb = sum(bool(r.get("fallback")) or r.get("status") not in (200, None) for r in recs)
            steps = sum(1 for _ in open(d / "evolution_log.jsonl"))
            print(f"{d.parent.name}: draws={len(recs)} registered={steps} (12 seeds) "
                  f"non-200/fallback draws={fb} cost={cost:.2f} USD")
    df.to_csv(base / "comparison_summary.csv", index=False)


if __name__ == "__main__":
    main()
