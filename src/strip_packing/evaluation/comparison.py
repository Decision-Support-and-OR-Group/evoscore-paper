"""Compare multiple heuristics on the same instance set."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tabulate import tabulate

from strip_packing.environment.config import MAX_CANDIDATES
from strip_packing.evaluation.evaluator import evaluate_heuristic
from strip_packing.evaluation.metrics import EvaluationMetrics
from strip_packing.heuristics.base import Heuristic
from strip_packing.instances.instance import PackingInstance


def compare_heuristics(
    heuristics: list[Heuristic],
    instances: list[PackingInstance],
    max_candidates: int = MAX_CANDIDATES,
    output_dir: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compare multiple heuristics on the same instance set.

    Returns a DataFrame with one row per heuristic and columns for each metric.
    Optionally saves CSV, bar chart, and per-instance CSV to *output_dir*.
    """
    all_metrics: list[EvaluationMetrics] = []
    for h in heuristics:
        m = evaluate_heuristic(h, instances, max_candidates=max_candidates, verbose=verbose)
        all_metrics.append(m)

    rows = []
    for m in all_metrics:
        rows.append({
            "heuristic": m.heuristic_name,
            "mean_height": m.mean_height,
            "std_height": m.std_height,
            "mean_util": m.mean_utilization,
            "std_util": m.std_utilization,
            "mean_gap": m.mean_gap,
            "std_gap": m.std_gap,
            "mean_runtime": m.mean_runtime,
        })

    df = pd.DataFrame(rows)

    if verbose:
        print("\n" + tabulate(df, headers="keys", tablefmt="github", floatfmt=".4f", showindex=False))

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        df.to_csv(out / "comparison_table.csv", index=False)

        # Per-instance results
        per_rows = []
        for m in all_metrics:
            for r in m.per_instance:
                per_rows.append({
                    "heuristic": r.heuristic_name,
                    "instance": r.instance_name,
                    "height": r.strip_height,
                    "utilization": r.utilization,
                    "gap": r.gap,
                    "runtime": r.runtime_seconds,
                    "num_items": r.num_items,
                    "num_placed": r.num_placed,
                })
        pd.DataFrame(per_rows).to_csv(out / "per_instance_results.csv", index=False)

        # Bar chart
        _save_comparison_chart(df, out / "comparison_chart.png")

    return df


def paired_vs_reference(
    results_df: pd.DataFrame,
    reference: str,
    metric: str = "utilization",
    pair_keys: tuple[str, ...] = ("category", "episode"),
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired comparison of one reference heuristic against every other.

    Episodes are *paired*: every heuristic sees the same instance, identified
    by ``pair_keys`` (default ``(category, episode)``).  For each opponent we
    report mean Δ (reference − opponent), win/tie/loss counts, and the
    Wilcoxon signed-rank p-value over the paired per-episode differences.

    Parameters
    ----------
    results_df:
        Long-format per-episode results (one row per heuristic × instance),
        as written to ``results.csv`` by :func:`strip_packing.benchmark.study.run_study`.
    reference:
        Heuristic name to compare everything against (e.g. ``"BestFit+Contact"``).
    metric:
        Column to compare (``"utilization"`` by default; higher = better).

    Returns a DataFrame, one row per opponent, sorted by mean Δ ascending
    (strongest opponents first).
    """
    from scipy.stats import wilcoxon

    pivot = results_df.pivot_table(
        index=list(pair_keys), columns="heuristic", values=metric,
    )
    if reference not in pivot.columns:
        raise ValueError(
            f"Reference {reference!r} not found among heuristics: "
            f"{sorted(pivot.columns)}"
        )

    ref = pivot[reference]
    rows: list[dict] = []
    for opp in pivot.columns:
        if opp == reference:
            continue
        paired = pivot[[reference, opp]].dropna()
        diff = (paired[reference] - paired[opp]).to_numpy()
        n = len(diff)
        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())
        ties = int((diff == 0).sum())
        # Wilcoxon is undefined when every difference is zero.
        if n > 0 and (diff != 0).any():
            try:
                p = float(wilcoxon(diff, zero_method="wilcox").pvalue)
            except ValueError:
                p = float("nan")
        else:
            p = float("nan")
        rows.append({
            "reference": reference,
            "opponent": opp,
            "n_pairs": n,
            f"mean_delta_{metric}": float(diff.mean()) if n else float("nan"),
            f"median_delta_{metric}": float(np.median(diff)) if n else float("nan"),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "wilcoxon_p": p,
            "significant": bool(p == p and p < alpha),  # p == p filters NaN
        })

    out = pd.DataFrame(rows).sort_values(f"mean_delta_{metric}").reset_index(drop=True)
    return out


def _save_comparison_chart(df: pd.DataFrame, path: Path):
    """Save a bar chart comparing mean gap across heuristics."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(df))
    bars = ax.bar(x, df["mean_gap"], yerr=df["std_gap"], capsize=4, color="steelblue")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["heuristic"], rotation=30, ha="right")
    ax.set_ylabel("Mean Gap (lower is better)")
    ax.set_title("Heuristic Comparison: Gap to Lower Bound")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
