#!/usr/bin/env python
"""Real-logistics-data FunSearch benchmark: fitted vs direct evolution.

Data: 59 real rectangular item types (strip width 1200 raw units). Two
settings, each at episode lengths 10 and 100 (same protocol/budget as
``run_benchmark_funsearch.py``):

* **fitted** — a ParametricSampler is fitted to the real items (mean/std
  width, mean/std aspect ratio, observed clip bounds); evolution and the
  validation floor see only synthetic instances from that sampler. Final
  evaluation runs on BOTH a synthetic holdout (standard protocol) and a
  real holdout sampled from the actual item types.
* **direct** — evolution and validation pools are sampled directly from
  the real item types; final evaluation runs on the SAME real holdout as
  the fitted setting (identical seed key -> byte-identical instances), so
  the two settings are exactly paired.

**Resumable**: FunSearch runs resume per category; evaluation resumes per
(category, eval_dataset, composition) block. A ``pools_manifest.json``
fingerprint guard aborts loudly if pool contents drift between invocations
(e.g. changed --seed or --composition).

Example::

    python scripts/run_benchmark_real_data.py \\
        --models deepseek/deepseek-v4-flash,google/gemini-2.5-flash-lite,qwen/qwen3-coder \\
        --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Real-data FunSearch benchmark: fitted vs direct evolution "
                    "(resumable).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=None,
                        help="OpenRouter model slug (single-model alias for --models)")
    parser.add_argument("--models", default=None,
                        help="Comma-separated OpenRouter model pool to rotate "
                             "through on stagnation/failure (first = primary). "
                             "Overrides --model when given.")
    parser.add_argument("--settings", default="fitted,direct",
                        help="Comma-separated subset of: fitted,direct")
    parser.add_argument("--composition", default="uniform",
                        choices=["uniform", "dirichlet"],
                        help="Real-episode composition: uniform i.i.d. over the "
                             "item types, or legacy-style Dirichlet subsets")
    parser.add_argument("--min-unique", type=int, default=2,
                        help="Dirichlet composition: min unique types per episode")
    parser.add_argument("--max-unique", type=int, default=10,
                        help="Dirichlet composition: max unique types per episode")
    parser.add_argument("--n-episodes", type=int, default=100,
                        help="Held-out episodes per eval pool for final evaluation")
    parser.add_argument("--num-items", type=str, default="10,100")
    parser.add_argument("--max-steps", type=int, default=100,
                        help="FunSearch steps (LLM iterations) per category")
    parser.add_argument("--num-islands", type=int, default=12)
    parser.add_argument("--evolution-instances", type=int, default=100,
                        help="Held-out episodes used for FunSearch fitness "
                             "(disjoint from the evaluation episodes)")
    parser.add_argument("--validation-instances", type=int, default=50,
                        help="Held-out episodes for selecting the saved best "
                             "heuristic (disjoint from both evolution and eval)")
    parser.add_argument("--rotate-after-failures", type=int, default=3)
    parser.add_argument("--rotate-after-stagnation", type=int, default=15)
    parser.add_argument("--strip-width", type=int, default=1200,
                        help="Strip width in raw JSON units (real data bin width)")
    parser.add_argument("--real-json",
                        default="data/real/"
                                "real_logistics_items.json")
    parser.add_argument("--output-dir", default="results/benchmark_real_data")
    parser.add_argument("--no-rectpack", action="store_true")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base seed (42 matches the synthetic study)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--no-resume-funsearch", action="store_true")
    # strict FunSearch recipe (same flags as run_benchmark_funsearch.py)
    parser.add_argument("--single-seed", default=None,
                        help="Seed every island with this one classical heuristic "
                             "(e.g. Best-Fit) instead of the five seeds round-robin")
    parser.add_argument("--no-rotate", action="store_true",
                        help="Disable model switching (and its temperature bump)")
    parser.add_argument("--no-context", action="store_true",
                        help="Omit the instance-distribution description from the prompt")
    parser.add_argument("--no-validation-floor", action="store_true",
                        help="Deploy the fitness arg-max instead of re-ranking on the "
                             "validation pool")
    parser.add_argument("--discovered-name", default="FunSearch",
                        help="Name stem of the discovered heuristic in results.csv; "
                             "the setting is appended as NAME(fitted)/NAME(direct)")
    parser.add_argument("--list-categories", action="store_true",
                        help="Print categories + eval blocks and exit")

    args = parser.parse_args(argv)
    np.random.seed(args.seed)
    random.seed(args.seed)  # RandomHeuristic uses stdlib random

    from strip_packing.benchmark.real_data import (
        direct_context,
        fit_parametric_params,
        fitted_context,
        fitted_params_provenance,
        generate_real_study_categories,
        make_fitted_sampler,
        pool_fingerprint,
        real_holdout_key,
    )
    from strip_packing.benchmark.study import (
        _get_rectpack_online_algos,
        assert_no_truncation,
        category_seed,
        fair_max_height,
        run_rectpack_online,
    )
    from strip_packing.environment.simulation import run_simulation
    from strip_packing.funsearch.runner import run_funsearch
    from strip_packing.heuristics.base import Heuristic
    from strip_packing.heuristics.scoring_adapter import get_warm_start_heuristics
    from strip_packing.heuristics.simple import RandomHeuristic
    from strip_packing.instances.samplers import RealItemEpisodeSampler

    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    for s in settings:
        if s not in ("fitted", "direct"):
            parser.error(f"unknown setting {s!r} (expected fitted and/or direct)")
    num_items_list = [int(x) for x in args.num_items.split(",")]

    categories = generate_real_study_categories(
        settings, args.composition, num_items_list,
    )

    if args.list_categories:
        print(f"{len(categories)} categories:")
        for c in categories:
            blocks = (["synthetic", "real"] if c.setting == "fitted" else ["real"])
            print(f"  {c.name} (setting={c.setting}, n={c.num_items}) "
                  f"-> eval blocks: {', '.join(blocks)}")
        return

    model_pool = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models else ([args.model] if args.model else [])
    )
    if not model_pool:
        parser.error("provide --model <slug> or --models <slug,slug,...>")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_csv = out / "results.csv"
    manifest_path = out / "pools_manifest.json"

    # ── Real item sampler + fitted parameters (provenance first) ──────
    real_sampler = RealItemEpisodeSampler(
        args.real_json, args.strip_width,
        composition=args.composition,
        min_unique=args.min_unique, max_unique=args.max_unique,
    )
    fitted = fit_parametric_params(args.real_json, args.strip_width)
    provenance = fitted_params_provenance(fitted)
    (out / "fitted_params.json").write_text(json.dumps(provenance, indent=2))
    print("Fitted distribution parameters (saved to fitted_params.json):")
    print(json.dumps(provenance["fitted_params"], indent=2))
    fitted_sampler = make_fitted_sampler(fitted)

    # ── Pool identity guard ────────────────────────────────────────────
    manifest: dict[str, str] = (
        json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    )

    def checked_pool(key: str, pool) -> list:
        fp = pool_fingerprint(pool)
        if key in manifest and manifest[key] != fp:
            raise RuntimeError(
                f"Pool {key!r} does not match pools_manifest.json — the seed, "
                f"composition, strip width, or real-data JSON changed between "
                f"invocations. Refusing to break the paired protocol. "
                f"(Use a fresh --output-dir for a different configuration.)"
            )
        manifest[key] = fp
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        return pool

    def make_pool(sampler, key: str, n_episodes: int, num_items: int,
                  name_prefix: str) -> list:
        rng = np.random.RandomState(category_seed(args.seed, key))
        return checked_pool(key, [
            sampler.generate_instance(
                num_items, args.strip_width, f"{name_prefix}_ep{ep}", rng,
            )
            for ep in range(n_episodes)
        ])

    # Shared real holdout per episode length — SETTING-INDEPENDENT key, so
    # fitted and direct settings are evaluated on byte-identical instances.
    real_holdouts = {
        n: make_pool(
            real_sampler, real_holdout_key(args.composition, n),
            args.n_episodes, n, f"real_holdout_{args.composition}_n{n}",
        )
        for n in num_items_list
    }

    baselines = get_warm_start_heuristics() + [RandomHeuristic()]
    rp_algos = _get_rectpack_online_algos() if not args.no_rectpack else []

    # ── Resume bookkeeping: done set = (category, eval_dataset) blocks ─
    done_blocks: set[tuple[str, str]] = set()
    if results_csv.exists() and results_csv.stat().st_size > 0:
        existing_df = pd.read_csv(results_csv)
        done_blocks = set(
            zip(existing_df["category"], existing_df["eval_dataset"])
        )
        print(f"Resuming: {len(done_blocks)} eval blocks already done")

    print(f"Real-data benchmark: {len(categories)} categories "
          f"({', '.join(c.name for c in categories)}), strip width "
          f"{args.strip_width}, {args.n_episodes} eval / "
          f"{args.evolution_instances} evolution / "
          f"{args.validation_instances} validation episodes, "
          f"{args.max_steps} FunSearch steps, {args.num_islands} islands")
    print(f"Model pool: {model_pool}")

    for cat in tqdm(categories, desc="Categories"):
        pending_blocks = (
            [("synthetic", None), ("real", None)] if cat.setting == "fitted"
            else [("real", None)]
        )
        if all((cat.name, ds) in done_blocks for ds, _ in pending_blocks):
            continue

        evo_sampler = fitted_sampler if cat.setting == "fitted" else real_sampler
        evolution_episodes = make_pool(
            evo_sampler, f"{cat.name}::evolution",
            args.evolution_instances, cat.num_items, f"{cat.name}_evo",
        )
        validation_episodes = make_pool(
            evo_sampler, f"{cat.name}::validation",
            args.validation_instances, cat.num_items, f"{cat.name}_val",
        )

        if args.no_context:
            context = None
        elif cat.setting == "fitted":
            context = fitted_context(fitted, cat.num_items, args.strip_width)
        else:
            context = direct_context(
                real_sampler.catalogue_stats(), cat.num_items,
                args.strip_width, cat.composition,
            )

        # ── Discover (or reuse) the heuristic for this category ────────
        cat_dir = out / "funsearch_runs" / cat.name
        completed_best = _find_completed_best(cat_dir, args.max_steps)

        if completed_best is not None:
            print(f"\n  [{cat.name}] Reusing existing heuristic: {completed_best}")
            from strip_packing.funsearch.scoring import compile_scoring_func
            try:
                from strip_packing.funsearch.runner import _select_best_on_validation
                _select_best_on_validation(
                    Path(completed_best).parent, completed_best,
                    validation_episodes, args.num_islands, verbose=False,
                    apply=not args.no_validation_floor,
                )
            except Exception as exc:
                print(f"    validation re-selection skipped: {exc}")
            code = Path(completed_best).read_text()
            scoring_func = compile_scoring_func(code)
        else:
            try:
                best_path = run_funsearch(
                    instances=evolution_episodes,
                    models=model_pool,
                    max_steps=args.max_steps,
                    samples_per_prompt=2,
                    num_islands=args.num_islands,
                    temperature=args.temperature,
                    output_dir=str(cat_dir),
                    verbose=False,
                    resume=not args.no_resume_funsearch,
                    context=context,
                    rotate_after_failures=args.rotate_after_failures,
                    rotate_after_stagnation=args.rotate_after_stagnation,
                    validation_instances=validation_episodes,
                    warm_start=args.single_seed or True,
                    allow_rotation=not args.no_rotate,
                    validation_floor=not args.no_validation_floor,
                )
                from strip_packing.funsearch.scoring import compile_scoring_func
                code = Path(best_path).read_text()
                scoring_func = compile_scoring_func(code)
            except Exception as exc:
                print(f"\n  Warning: FunSearch failed for {cat.name}: {exc}")
                scoring_func = None

        heuristics_for_cat = list(baselines)
        if scoring_func is not None:
            _sf = scoring_func
            _label = f"{args.discovered_name}({cat.setting})"

            class _Discovered(Heuristic):
                @property
                def name(self):
                    return _label

                def select_placement(self, item_width, item_height, strip_width,
                                     placed_items, candidates):
                    best_idx, best_score = 0, -float("inf")
                    for i, c in enumerate(candidates):
                        try:
                            s = float(_sf(strip_width, placed_items,
                                         c, candidates))
                            if s > best_score:
                                best_score = s
                                best_idx = i
                        except Exception:
                            continue
                    return best_idx

            heuristics_for_cat.append(_Discovered())

        # ── Evaluation blocks ──────────────────────────────────────────
        eval_blocks: list[tuple[str, list]] = []
        if cat.setting == "fitted":
            synthetic_pool = make_pool(
                fitted_sampler, cat.name,
                args.n_episodes, cat.num_items, cat.name,
            )
            eval_blocks.append(("synthetic", synthetic_pool))
        eval_blocks.append(("real", real_holdouts[cat.num_items]))

        for eval_dataset, episodes in eval_blocks:
            if (cat.name, eval_dataset) in done_blocks:
                continue

            block_rows: list[dict] = []
            for ep, instance in enumerate(episodes):
                base_row = {
                    "category": cat.name,
                    "setting": cat.setting,
                    "composition": cat.composition,
                    "num_items": cat.num_items,
                    "eval_dataset": eval_dataset,
                    "episode": ep,
                }

                mh = fair_max_height(instance)
                for h in heuristics_for_cat:
                    result = run_simulation(instance, h, max_height=mh)
                    assert_no_truncation(result, instance)
                    block_rows.append({
                        **base_row,
                        "heuristic": h.name,
                        "height": result.strip_height,
                        "utilization": result.utilization,
                        "gap": result.gap,
                        "runtime": result.runtime_seconds,
                        "num_placed": result.num_placed,
                    })

                for rp_name, rp_algo in rp_algos:
                    rp_result = run_rectpack_online(instance, rp_algo)
                    block_rows.append({
                        **base_row,
                        "heuristic": rp_name,
                        "height": rp_result["height"],
                        "utilization": rp_result["utilization"],
                        "gap": rp_result["gap"],
                        "runtime": 0.0,
                        "num_placed": rp_result["num_placed"],
                    })

            block_df = pd.DataFrame(block_rows)
            block_df.to_csv(
                results_csv,
                mode="a",
                header=not results_csv.exists() or results_csv.stat().st_size == 0,
                index=False,
            )
            done_blocks.add((cat.name, eval_dataset))

    # ── Final summary + charts ─────────────────────────────────────────
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        summary = (
            df.groupby(["category", "setting", "composition", "num_items",
                         "eval_dataset", "heuristic"])
            .agg(mean_height=("height", "mean"), std_height=("height", "std"),
                 mean_gap=("gap", "mean"), std_gap=("gap", "std"),
                 mean_util=("utilization", "mean"),
                 mean_runtime=("runtime", "mean"))
            .reset_index()
        )
        summary.to_csv(out / "summary.csv", index=False)
        _generate_real_charts(df, out)

    print(f"\nDone. Results: {out}")


def _find_completed_best(cat_dir: Path, max_steps: int) -> str | None:
    """Return the path of a ``best_heuristic.py`` from a fully completed run.

    Same logic as ``scripts/run_benchmark_funsearch.py`` (scripts is not a
    package, so the helper is duplicated here): a run counts as completed
    when its ``evolution_log.jsonl`` has at least ``max_steps`` entries.
    """
    if not cat_dir.exists():
        return None
    for p in sorted(cat_dir.glob("*/best_heuristic.py")):
        if p.stat().st_size <= 10:
            continue
        log_path = p.parent / "evolution_log.jsonl"
        if not log_path.exists():
            return str(p)
        with open(log_path, encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        if n >= max_steps:
            return str(p)
    return None


def _generate_real_charts(df: pd.DataFrame, out: Path) -> None:
    """Charts specific to the real-data study.

    The synthetic study's ``_generate_charts`` needs the 4 factor-label
    columns of the parametric grid; here we facet by (num_items,
    eval_dataset) instead and add the paired fitted-vs-direct view on the
    shared real holdout.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts_dir = out / "charts"
    charts_dir.mkdir(exist_ok=True)

    # (a) Mean utilization per heuristic, faceted by (num_items, eval_dataset).
    facets = sorted(
        df.groupby(["num_items", "eval_dataset"]).groups.keys()
    )
    fig, axes = plt.subplots(
        1, len(facets), figsize=(6 * len(facets), 6), squeeze=False,
    )
    for ax, (n, ds) in zip(axes[0], facets):
        sub = df[(df.num_items == n) & (df.eval_dataset == ds)]
        # Baselines appear once per setting on the real holdout; instances
        # are identical, so average over the duplicates.
        vals = (sub.groupby("heuristic")["utilization"].mean()
                .sort_values(ascending=False))
        vals.plot(kind="bar", ax=ax)
        ax.set_title(f"n={n}, eval={ds}")
        ax.set_ylabel("Mean utilization")
        ax.tick_params(axis="x", rotation=75)
    plt.tight_layout()
    plt.savefig(charts_dir / "utilization_by_block.png", dpi=150)
    plt.close()

    # (b) Paired per-episode scatter on the shared real holdout:
    # FunSearch(fitted) vs FunSearch(direct).
    real = df[df.eval_dataset == "real"]
    for n in sorted(real.num_items.unique()):
        sub = real[real.num_items == n]
        f = sub[sub.heuristic == "FunSearch(fitted)"].set_index("episode")["utilization"]
        d = sub[sub.heuristic == "FunSearch(direct)"].set_index("episode")["utilization"]
        common = f.index.intersection(d.index)
        if len(common) == 0:
            continue
        plt.figure(figsize=(6, 6))
        plt.scatter(f.loc[common], d.loc[common], alpha=0.5)
        lims = [
            min(f.loc[common].min(), d.loc[common].min()) - 0.02,
            max(f.loc[common].max(), d.loc[common].max()) + 0.02,
        ]
        plt.plot(lims, lims, "k--", linewidth=1)
        plt.xlim(lims); plt.ylim(lims)
        plt.xlabel("FunSearch(fitted) utilization")
        plt.ylabel("FunSearch(direct) utilization")
        plt.title(f"Paired real-holdout episodes, n={n}")
        plt.tight_layout()
        plt.savefig(charts_dir / f"paired_fitted_vs_direct_n{n}.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
