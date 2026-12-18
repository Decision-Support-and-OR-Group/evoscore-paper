#!/usr/bin/env python
"""FunSearch benchmark: discover + evaluate heuristics per category.

For each benchmark category:
1. Generate episodes with ParametricSampler
2. Split: subset for FunSearch evolution, all for final evaluation
3. Run FunSearch → discover score_placement function
4. Benchmark discovered + 5 baselines on all episodes

**Resumable**: skips categories where ``best_heuristic.py`` already exists
and appends to ``results.csv`` incrementally.

Example::

    python scripts/run_benchmark_funsearch.py \\
        --model qwen/qwen3-235b-a22b-2507 \\
        --n-episodes 100 \\
        --max-steps 50 \\
        --output-dir results/benchmark_funsearch \\
        --seed 42
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="FunSearch benchmark across parametric study grid (resumable).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default=None,
                        help="OpenRouter model slug (single-model alias for --models)")
    parser.add_argument("--models", default=None,
                        help="Comma-separated OpenRouter model pool to rotate "
                             "through on stagnation/failure (first = primary). "
                             "Overrides --model when given.")
    parser.add_argument("--n-episodes", type=int, default=100,
                        help="Held-out episodes per category for final evaluation")
    parser.add_argument("--num-items", type=str, default="10,100")
    parser.add_argument("--max-steps", type=int, default=100,
                        help="FunSearch steps (LLM iterations) per category")
    parser.add_argument("--num-islands", type=int, default=12,
                        help="Island-population size (BestFit+Contact seeded x2)")
    parser.add_argument("--evolution-instances", type=int, default=100,
                        help="Held-out episodes used for FunSearch fitness "
                             "(disjoint from the evaluation episodes)")
    parser.add_argument("--validation-instances", type=int, default=50,
                        help="Held-out episodes for selecting the saved best "
                             "heuristic (disjoint from both evolution and eval); "
                             "an evolved program is kept only if it beats the "
                             "best seed here, else we fall back to the seed")
    parser.add_argument("--rotate-after-failures", type=int, default=3,
                        help="Rotate LLM after this many consecutive prompt "
                             "slots that produce no valid program")
    parser.add_argument("--rotate-after-stagnation", type=int, default=15,
                        help="Rotate LLM after this many registered programs "
                             "with no improvement to the best score")
    parser.add_argument("--strip-width", type=int, default=128)
    parser.add_argument("--output-dir", default="results/benchmark_funsearch")
    parser.add_argument("--no-rectpack", action="store_true",
                        help="Exclude rectpack built-in online algorithms")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base seed for the per-category instance pools "
                             "(evaluation / evolution / validation)")
    parser.add_argument("--search-seed", type=int, default=None,
                        help="Seed for the search's own randomness (island "
                             "sampling); defaults to --seed.  Use a different "
                             "value to replicate a search on identical pools.")
    parser.add_argument("--temperature", type=float, default=0.8)
    # ── Ablation switches (each removes one departure from FunSearch) ──
    parser.add_argument("--no-warm-start", action="store_true",
                        help="Ablation: seed every island with the trivial "
                             "'return 0' program instead of the five classical "
                             "heuristics")
    parser.add_argument("--single-seed", default=None,
                        help="Ablation: seed every island with this one classical "
                             "heuristic (e.g. Best-Fit), as FunSearch's bin-packing "
                             "run does, instead of the five seeds round-robin")
    parser.add_argument("--no-rotate", action="store_true",
                        help="Ablation: disable model switching (and its "
                             "temperature bump); the first model of the pool "
                             "serves every proposal")
    parser.add_argument("--no-context", action="store_true",
                        help="Ablation: omit the instance-distribution "
                             "description from the prompt")
    parser.add_argument("--no-validation-floor", action="store_true",
                        help="Ablation: deploy the fitness arg-max instead of "
                             "re-ranking on the validation pool")
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Per-draw completion token budget (main study: 512)")
    parser.add_argument("--discovered-name", default="FunSearch",
                        help="Name of the discovered heuristic in results.csv")
    parser.add_argument(
        "--no-resume-funsearch", action="store_true",
        help="Disable per-category FunSearch resume; always start from scratch "
             "when no best_heuristic.py exists. By default, an interrupted run "
             "(evolution_log.jsonl with fewer than --max-steps entries) is "
             "picked up where it left off.",
    )
    # ── Category filters (combine to narrow scope) ────────────────────
    parser.add_argument("--categories", type=str, default=None,
                        help="Comma-separated category names (exact match)")
    parser.add_argument("--ar-label", type=str, default=None,
                        help="Filter by aspect ratio label: square,moderate,elongated")
    parser.add_argument("--area-label", type=str, default=None,
                        help="Filter by area label: small,medium,large")
    parser.add_argument("--ar-var-label", type=str, default=None,
                        help="Filter by AR variance: low_ar_var,high_ar_var")
    parser.add_argument("--area-var-label", type=str, default=None,
                        help="Filter by area variance: low_area_var,high_area_var")
    parser.add_argument("--list-categories", action="store_true",
                        help="Print all category names and exit")

    args = parser.parse_args(argv)
    np.random.seed(args.seed if args.search_seed is None else args.search_seed)

    model_pool = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models else ([args.model] if args.model else [])
    )

    from strip_packing.benchmark.study import (
        ParametricSampler,
        _get_rectpack_online_algos,
        assert_no_truncation,
        fair_max_height,
        generate_study_grid,
        run_rectpack_online,
        _generate_charts,
    )
    from strip_packing.environment.simulation import run_simulation
    from strip_packing.funsearch.runner import run_funsearch
    from strip_packing.heuristics.base import Heuristic
    from strip_packing.heuristics.scoring_adapter import get_warm_start_heuristics
    from strip_packing.heuristics.simple import RandomHeuristic

    num_items_set = set(int(x) for x in args.num_items.split(","))
    categories = [c for c in generate_study_grid() if c.num_items in num_items_set]

    # Apply factor-level filters
    if args.ar_label:
        wanted = set(args.ar_label.split(","))
        categories = [c for c in categories if c.ar_label in wanted]
    if args.area_label:
        wanted = set(args.area_label.split(","))
        categories = [c for c in categories if c.area_label in wanted]
    if args.ar_var_label:
        wanted = set(args.ar_var_label.split(","))
        categories = [c for c in categories if c.ar_var_label in wanted]
    if args.area_var_label:
        wanted = set(args.area_var_label.split(","))
        categories = [c for c in categories if c.area_var_label in wanted]
    if args.categories:
        wanted = set(args.categories.split(","))
        categories = [c for c in categories if c.name in wanted]

    if args.list_categories:
        print(f"{len(categories)} categories match the filters:")
        for c in categories:
            print(f"  {c.name}")
        return

    if not categories:
        print("No categories match the filters. Use --list-categories to see available.")
        return

    if not model_pool:
        parser.error("provide --model <slug> or --models <slug,slug,...>")

    # Seed-faithful warm-start baselines (includes BestFit+Contact and
    # Relative-Rank, byte-identical to the seeds FunSearch uses) + Random.
    baselines = get_warm_start_heuristics() + [RandomHeuristic()]
    rp_algos = _get_rectpack_online_algos() if not args.no_rectpack else []

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_csv = out / "results.csv"

    # ── Load existing results for resume ──────────────────────────────
    done_categories: set[str] = set()
    if results_csv.exists():
        existing_df = pd.read_csv(results_csv)
        done_categories = set(existing_df["category"].unique())
        print(f"Resuming: {len(done_categories)} categories already done")
    else:
        existing_df = pd.DataFrame()

    remaining = [c for c in categories if c.name not in done_categories]
    print(f"FunSearch benchmark: {len(remaining)}/{len(categories)} categories remaining, "
          f"{args.n_episodes} eval / {args.evolution_instances} evolution episodes each, "
          f"{args.max_steps} FunSearch steps, {args.num_islands} islands")
    print(f"Model pool: {model_pool}")

    for ci, cat in enumerate(tqdm(remaining, desc="Categories")):
        sampler = ParametricSampler(
            mean_width_m=cat.mean_width_m, std_width_m=cat.std_width_m,
            mean_ar=cat.mean_ar, std_ar=cat.std_ar,
        )

        # Deterministic per-category seeding: each category draws from its own
        # RNG keyed by (seed, category name), so results are independent of
        # completion order — no fragile "burn the RNG past done categories"
        # fast-forward (which silently desynced if the sampler's draw count
        # ever changed).  The evolution pool uses a *different* key so it is
        # disjoint from the evaluation pool (no data leakage).
        eval_rng = np.random.RandomState(_category_seed(args.seed, cat.name))
        evo_rng = np.random.RandomState(_category_seed(args.seed, cat.name + "::evolution"))
        val_rng = np.random.RandomState(_category_seed(args.seed, cat.name + "::validation"))

        episodes = [
            sampler.generate_instance(
                cat.num_items, args.strip_width, f"{cat.name}_ep{ep}", eval_rng,
            )
            for ep in range(args.n_episodes)
        ]
        evolution_episodes = [
            sampler.generate_instance(
                cat.num_items, args.strip_width, f"{cat.name}_evo{ep}", evo_rng,
            )
            for ep in range(args.evolution_instances)
        ]
        # Disjoint pool used only to *select* the saved best heuristic.
        validation_episodes = [
            sampler.generate_instance(
                cat.num_items, args.strip_width, f"{cat.name}_val{ep}", val_rng,
            )
            for ep in range(args.validation_instances)
        ]

        # ── Decide between reuse / resume / fresh for this category ───
        cat_dir = out / "funsearch_runs" / cat.name
        completed_best = _find_completed_best(cat_dir, args.max_steps)

        if completed_best is not None:
            print(f"\n  [{cat.name}] Reusing existing heuristic: {completed_best}")
            from strip_packing.funsearch.scoring import compile_scoring_func
            # Re-apply the held-out validation floor to the completed run — the
            # good evolved programs are already in evolution_log.jsonl, so this
            # re-selects the best-on-benchmark candidate for free (no LLM).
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
            # Run FunSearch.  ``resume=True`` (default in run_funsearch) makes
            # it pick up any incomplete evolution_log.jsonl under cat_dir.
            # Fitness is measured on the held-out evolution pool (disjoint from
            # the evaluation episodes), and the prompt carries the category's
            # distribution as context.
            context = None if args.no_context else _category_context(cat, args.strip_width)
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
                    warm_start=(False if args.no_warm_start
                                else (args.single_seed or True)),
                    allow_rotation=not args.no_rotate,
                    validation_floor=not args.no_validation_floor,
                    max_tokens=args.max_tokens,
                )
                from strip_packing.funsearch.scoring import compile_scoring_func
                code = Path(best_path).read_text()
                scoring_func = compile_scoring_func(code)
            except Exception as exc:
                print(f"\n  Warning: FunSearch failed for {cat.name}: {exc}")
                scoring_func = None

        # Build heuristic list: baselines + discovered
        heuristics_for_cat = list(baselines)
        if scoring_func is not None:
            _sf = scoring_func
            _disc_name = args.discovered_name

            class _Discovered(Heuristic):
                @property
                def name(self):
                    return _disc_name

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

        # Evaluate all heuristics + rectpack algorithms on all episodes
        cat_rows: list[dict] = []
        for ep, instance in enumerate(episodes):
            base_row = {
                "category": cat.name,
                "num_items": cat.num_items,
                "ar_label": cat.ar_label,
                "area_label": cat.area_label,
                "ar_var_label": cat.ar_var_label,
                "area_var_label": cat.area_var_label,
                "mean_ar": cat.mean_ar,
                "std_ar": cat.std_ar,
                "mean_width_m": cat.mean_width_m,
                "std_width_m": cat.std_width_m,
                "episode": ep,
            }

            mh = fair_max_height(instance)
            for h in heuristics_for_cat:
                result = run_simulation(instance, h, max_height=mh)
                assert_no_truncation(result, instance)
                cat_rows.append({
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
                cat_rows.append({
                    **base_row,
                    "heuristic": rp_name,
                    "height": rp_result["height"],
                    "utilization": rp_result["utilization"],
                    "gap": rp_result["gap"],
                    "runtime": 0.0,
                    "num_placed": rp_result["num_placed"],
                })

        # ── Append this category's results to CSV incrementally ───────
        cat_df = pd.DataFrame(cat_rows)
        cat_df.to_csv(
            results_csv,
            mode="a",
            header=not results_csv.exists() or results_csv.stat().st_size == 0,
            index=False,
        )

    # ── Final summary + charts (re-read full CSV) ─────────────────────
    if results_csv.exists():
        df = pd.read_csv(results_csv)

        summary = (
            df.groupby(["category", "num_items", "ar_label", "area_label",
                         "ar_var_label", "area_var_label", "heuristic"])
            .agg(mean_height=("height", "mean"), std_height=("height", "std"),
                 mean_gap=("gap", "mean"), std_gap=("gap", "std"),
                 mean_util=("utilization", "mean"), mean_runtime=("runtime", "mean"))
            .reset_index()
        )
        summary.to_csv(out / "summary.csv", index=False)
        _generate_charts(df, out, verbose=True)

    print(f"\nDone. Results: {out}")


def _category_seed(base_seed: int, key: str) -> int:
    """Deterministic 32-bit RNG seed from a base seed and a string key.

    Keying by category name makes each category's episodes reproducible
    independently of how many other categories ran first, and lets the
    evaluation and evolution pools use disjoint draws (different key suffix).
    """
    digest = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _category_context(cat, strip_width: int) -> str:
    """Natural-language description of a category's instance distribution.

    Injected into the FunSearch prompt so the LLM specialises its scoring
    function to the distribution instead of optimising blind.
    """
    return (
        f"Items arrive online (no lookahead, no relocation, 90-degree rotation "
        f"allowed). Width ~ Normal(mean={cat.mean_width_m} m, sd={cat.std_width_m} m) "
        f"[{cat.area_label} items, {cat.area_var_label}]; aspect ratio h/w ~ "
        f"Normal(mean={cat.mean_ar}, sd={cat.std_ar}) [{cat.ar_label}, "
        f"{cat.ar_var_label}]. Episode length: {cat.num_items} items. "
        f"Strip width: {strip_width} units (unbounded height). "
        f"Goal: minimise the final strip height."
    )


def _find_completed_best(cat_dir: Path, max_steps: int) -> str | None:
    """Return the path of a ``best_heuristic.py`` from a fully completed run.

    A run counts as completed when its ``evolution_log.jsonl`` has at least
    ``max_steps`` entries.  An interrupted run also writes a
    ``best_heuristic.py`` (from the ``finally`` block) but with a shorter
    log — we treat those as resumable rather than reusable.
    """
    if not cat_dir.exists():
        return None
    for p in sorted(cat_dir.glob("*/best_heuristic.py")):
        if p.stat().st_size <= 10:
            continue
        log_path = p.parent / "evolution_log.jsonl"
        if not log_path.exists():
            # Legacy run without a log: trust best_heuristic.py.
            return str(p)
        with open(log_path, encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        if n >= max_steps:
            return str(p)
    return None


if __name__ == "__main__":
    main()
