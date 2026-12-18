"""High-level orchestrator that wires FunSearch to our strip-packing problem.

The single entry point is :func:`run_funsearch`.  It:

1. Patches ``_reduce_score`` to use the **mean** over all test instances
   (FunSearch's default uses only the last input's score).
2. Builds the FunSearch ``ProgramsDatabase`` from our ``SPECIFICATION``.
3. Injects our concrete :class:`~.llm.OpenRouterLLM` into the ``Sampler``
   and our :class:`~.sandbox.SubprocessSandbox` into the ``Evaluator``
   (both of which default to abstract base classes that raise
   ``NotImplementedError``).
4. Monkey-patches the database for step budgeting and count-based island
   resets via :class:`~.results_logger.ResultsLogger`.
5. Runs the evolution loop and saves the best heuristic to disk.
"""
from __future__ import annotations

import ast
import datetime
import logging
from pathlib import Path

import numpy as np

from strip_packing.funsearch._vendor import (
    Config,
    Evaluator,
    ProgramsDatabase,
    ProgramsDatabaseConfig,
    Sampler,
    _extract_function_names,
    code_manipulation,
)
from strip_packing.funsearch._vendor import programs_database as pd_module
from strip_packing.funsearch._vendor.evaluator import _calls_ancestor, _sample_to_program
from strip_packing.funsearch.llm import OpenRouterLLM
from strip_packing.funsearch.results_logger import (
    BudgetExhausted,
    ResultsLogger,
    _read_log_entries,
)
from strip_packing.funsearch.sandbox import SubprocessSandbox
from strip_packing.funsearch.spec import SPECIFICATION, build_inputs
from strip_packing.instances.instance import PackingInstance

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────

def run_funsearch(
    instances: list[PackingInstance],
    model: str | None = None,
    *,
    models: list[str] | None = None,
    max_steps: int = 100,
    samples_per_prompt: int = 2,
    num_islands: int = 5,
    temperature: float = 0.8,
    output_dir: str = "results/funsearch",
    verbose: bool = True,
    warm_start: bool | str = True,
    resume: bool = True,
    context: str | None = None,
    rotate_after_failures: int = 3,
    rotate_after_stagnation: int = 15,
    validation_instances: list[PackingInstance] | None = None,
    validation_holdout: float = 0.2,
    allow_rotation: bool = True,
    validation_floor: bool = True,
    max_tokens: int = 512,
) -> str:
    """Run FunSearch evolution and return the path to the best heuristic.

    Parameters
    ----------
    instances:
        Problem instances used as FunSearch test inputs.
    model:
        OpenRouter model identifier (e.g. ``"google/gemma-3-4b-it:free"``).
    max_steps:
        Maximum number of valid programs to register (step budget).
    samples_per_prompt:
        Number of independent completions per LLM call.
    num_islands:
        Number of islands in the evolutionary population.
    temperature:
        LLM sampling temperature.
    output_dir:
        Root directory for run outputs.
    verbose:
        Print progress to stdout.
    warm_start:
        Seed islands round-robin from the seed set (Bottom-Left, Best-Fit,
        Lowest-Top, Max-Contact, Relative-Rank) before starting evolution.
        ``BestFit+Contact`` is intentionally excluded from the seeds (it stays a
        benchmark baseline FunSearch must beat).  This gives the LLM proven
        strategies to recombine and improve, rather than starting from
        ``return 0``.  Default ``True``.  A seed *name* (e.g. ``"Best-Fit"``)
        seeds every island with that one heuristic, which reproduces the
        FunSearch bin-packing recipe (one program in all islands).
    resume:
        If ``True`` (default) and ``output_dir`` already contains a
        timestamped subdir with an incomplete ``evolution_log.jsonl``
        (fewer than ``max_steps`` entries), pick up where that run left
        off: replay logged programs into the database and append new
        steps to the same log.  Set to ``False`` to force a fresh run.
    allow_rotation:
        If ``False``, model switching (and the temperature bump that goes
        with it) is disabled: the first model of the pool is used for every
        proposal.  Ablation arm "single static model".
    validation_floor:
        If ``False``, the held-out validation re-ranking is skipped and the
        saved heuristic is the fitness arg-max (FunSearch's own choice).
        Ablation arm "no validation floor".  The validation pool is still
        scored and recorded for reference.
    max_tokens:
        Per-draw completion budget passed to the LLM (main study: 512).

    Returns
    -------
    str
        Path to the saved ``best_heuristic.py`` file.
    """
    # ── 1. Patch _reduce_score to use mean across all test instances ──
    original_reduce = pd_module._reduce_score
    pd_module._reduce_score = _mean_reduce_score

    try:
        return _run_funsearch_inner(
            instances=instances,
            model=model,
            models=models,
            max_steps=max_steps,
            samples_per_prompt=samples_per_prompt,
            num_islands=num_islands,
            temperature=temperature,
            output_dir=output_dir,
            verbose=verbose,
            warm_start=warm_start,
            resume=resume,
            context=context,
            rotate_after_failures=rotate_after_failures,
            rotate_after_stagnation=rotate_after_stagnation,
            validation_instances=validation_instances,
            validation_holdout=validation_holdout,
            allow_rotation=allow_rotation,
            validation_floor=validation_floor,
            max_tokens=max_tokens,
        )
    finally:
        # Always restore the original to avoid side-effects on other code.
        pd_module._reduce_score = original_reduce


# ──────────────────────────────────────────────────────────────────────
# Internal
# ──────────────────────────────────────────────────────────────────────

def _mean_reduce_score(scores_per_test: dict) -> float:
    """Average score across all test instances."""
    return float(np.mean(list(scores_per_test.values())))


class BatchedEvaluator(Evaluator):
    """Evaluator that scores **all** fitness instances in one subprocess.

    The vendored :class:`Evaluator.analyse` spawns one subprocess per input
    (``_vendor/evaluator.py``).  With ≥100 held-out fitness episodes that is
    ~100 process spawns per program — infeasible across 100 steps × 72
    categories.  This override calls :meth:`SubprocessSandbox.run_batch` once
    and keeps the same ancestor-call guard and per-test type checks, so the
    registered ``scores_per_test`` dict is identical to the per-input path.
    """

    def analyse(self, sample, island_id, version_generated):  # noqa: D401
        new_function, program = _sample_to_program(
            sample, version_generated, self._template, self._function_to_evolve,
        )
        # An ancestor-calling program is rejected for *all* inputs at once.
        if _calls_ancestor(program, self._function_to_evolve):
            return

        inputs = list(self._inputs)
        results = self._sandbox.run_batch(
            program, self._function_to_run, inputs, self._timeout_seconds,
        )

        scores_per_test = {}
        for current_input, (test_output, runs_ok) in zip(inputs, results):
            if runs_ok and test_output is not None:
                if not isinstance(test_output, (int, float)):
                    raise ValueError(
                        "@function.run did not return an int/float score."
                    )
                scores_per_test[current_input] = test_output
        if scores_per_test:
            self._database.register_program(new_function, island_id, scores_per_test)


def _run_funsearch_inner(
    *,
    instances: list[PackingInstance],
    model: str | None,
    models: list[str] | None,
    max_steps: int,
    samples_per_prompt: int,
    num_islands: int,
    temperature: float,
    output_dir: str,
    verbose: bool,
    warm_start: bool | str,
    resume: bool,
    context: str | None,
    rotate_after_failures: int,
    rotate_after_stagnation: int,
    validation_instances: list[PackingInstance] | None,
    validation_holdout: float,
    allow_rotation: bool = True,
    validation_floor: bool = True,
    max_tokens: int = 512,
) -> str:
    # ── 1b. Carve out a held-out validation pool ──────────────────────
    #   The saved best is chosen by re-ranking candidates on this pool, NOT on
    #   the evolution-fitness pool — a structurally fragile heuristic can edge
    #   the seeds in-sample yet collapse out-of-sample (see the high-variance
    #   blow-up categories).  An explicit pool (disjoint from evolution + eval)
    #   is preferred; otherwise hold out a fraction of `instances`.
    if validation_instances is None and validation_holdout > 0 and len(instances) >= 10:
        n_val = max(1, int(round(len(instances) * validation_holdout)))
        validation_instances = instances[-n_val:]
        instances = instances[:-n_val]

    # ── 2. Parse specification ────────────────────────────────────────
    function_to_evolve, function_to_run = _extract_function_names(SPECIFICATION)
    template = code_manipulation.text_to_program(SPECIFICATION)

    # ── 3. Build hashable test inputs ─────────────────────────────────
    inputs = build_inputs(instances)
    model_pool = list(models) if models else ([model] if model else [])
    if verbose:
        print(f"FunSearch: {len(inputs)} fitness instances, "
              f"{len(validation_instances) if validation_instances else 0} validation, "
              f"budget={max_steps} steps")
        print(f"           models={model_pool}, islands={num_islands}, T={temperature}")

    # ── 4. FunSearch configuration ────────────────────────────────────
    #   - reset_period set to a huge value to disable time-based resets;
    #     count-based resets are handled by ResultsLogger.
    #   - temperature_period tied to the step budget so the temperature
    #     schedule completes within a single run.
    config = Config(
        programs_database=ProgramsDatabaseConfig(
            num_islands=num_islands,
            functions_per_prompt=2,
            reset_period=10 ** 9,                       # disable time-based
            cluster_sampling_temperature_init=0.1,
            cluster_sampling_temperature_period=max(1, max_steps),
        ),
        num_samplers=1,
        num_evaluators=1,
        samples_per_prompt=samples_per_prompt,
    )

    # ── 5. Construct database ─────────────────────────────────────────
    database = ProgramsDatabase(
        config.programs_database, template, function_to_evolve,
    )

    # ── 6. Logging / budgeting ────────────────────────────────────────
    reset_every = max(1, max_steps // 2)
    resume_dir = _find_resumable_run_dir(output_dir, max_steps) if resume else None
    run_dir = resume_dir if resume_dir is not None else _setup_run_dir(output_dir)

    # ── 7. Create evaluator (with our Sandbox) ────────────────────────
    #   BatchedEvaluator scores all `inputs` in a single subprocess so that
    #   large held-out fitness pools (≥100 episodes) stay tractable.  The
    #   timeout scales with the number of inputs (one process now does the
    #   work of N).
    sandbox = SubprocessSandbox()
    batch_timeout = max(60, 2 * len(inputs))
    eval_instance = BatchedEvaluator(
        database, template, function_to_evolve, function_to_run, inputs,
        timeout_seconds=batch_timeout,
    )
    eval_instance._sandbox = sandbox  # replace the abstract base

    if resume_dir is not None:
        # ── Resume path: replay log into a fresh DB, then attach logger ─
        results, entries = ResultsLogger.from_existing(
            run_dir, max_steps, function_to_evolve, num_islands, verbose,
        )
        if verbose:
            print(f"Resuming from step {results.step_count}/{max_steps} "
                  f"(best so far: {results.best_score:.1f}) in {run_dir}")
        _replay_log_into_database(
            database=database,
            entries=entries,
            function_to_evolve=function_to_evolve,
            reset_every=reset_every,
            verbose=verbose,
        )
        # ``warm_start_steps`` is used by the summary block below to compute
        # "evolved" steps as step_count - warm_start_steps.  On resume, all
        # logged steps (warm-start + previously-evolved) are equally part of
        # the existing trajectory, so cap warm_start_steps at num_islands —
        # the same value the original fresh run would have used.
        warm_start_steps = min(num_islands, len(entries))
        resume_point = results.step_count
        # Attach AFTER replay so replay registrations don't trigger logging
        # or budget exhaustion via the patched register_program.
        results.attach(database, reset_every=reset_every)
    else:
        # ── Fresh run path ───────────────────────────────────────────────
        results = ResultsLogger(run_dir, max_steps, verbose)
        results.attach(database, reset_every=reset_every)

        # ── 8. Seed the database ────────────────────────────────────────
        #   Without warm-start: seed all islands with the trivial body.
        #   With warm-start: seed each island with a different known heuristic
        #   so the LLM prompt already contains high-quality examples.
        initial_body = template.get_function(function_to_evolve).body
        try:
            if warm_start:
                _seed_warm_starts(
                    eval_instance, num_islands, verbose,
                    only=warm_start if isinstance(warm_start, str) else None,
                )
            else:
                # island_id=None → seeds ALL islands with the same body
                eval_instance.analyse(
                    initial_body, island_id=None, version_generated=None,
                )
        except BudgetExhausted:
            pass  # extremely small budget; still save whatever we have

        # Record warm-start baseline for summary stats
        results._warm_start_best = results.best_score
        warm_start_steps = results.step_count
        if verbose:
            print(f"Warm-start baseline: {results._warm_start_best:.1f} "
                  f"({warm_start_steps} programs registered)")

    # ── 9. Create LLM ───────────────────────────────────────────────────
    llm = OpenRouterLLM(
        samples_per_prompt=samples_per_prompt,
        model=model,
        models=models,
        temperature=temperature,
        context=context,
        allow_rotation=allow_rotation,
        draw_log_path=run_dir / "draws.jsonl",
        max_tokens=max_tokens,
    )
    _write_run_config(run_dir, {
        "models": model_pool, "max_steps": max_steps, "num_islands": num_islands,
        "samples_per_prompt": samples_per_prompt, "temperature": temperature,
        "max_tokens": max_tokens,
        "warm_start": warm_start, "context": context,
        "allow_rotation": allow_rotation, "validation_floor": validation_floor,
        "rotate_after_failures": rotate_after_failures,
        "rotate_after_stagnation": rotate_after_stagnation,
        "n_fitness_instances": len(inputs),
        "n_validation_instances": len(validation_instances) if validation_instances else 0,
        "resumed_from_step": results.step_count if resume_dir is not None else 0,
    })

    # ── 10. Run the validating evolutionary loop ──────────────────────
    #   Instead of the stock Sampler.sample() (which sends every LLM
    #   output straight to full N-instance evaluation), we:
    #     a) Check syntax (ast.parse) — free
    #     b) Smoke-test on ONE input — 1 subprocess instead of N
    #     c) If it fails → retry the LLM (up to max_retries)
    #     d) Only run full evaluation for programs that pass
    #   This avoids wasting budget on garbage and gives each slot a
    #   better chance of producing something useful.
    smoke_input = inputs[0]  # single input for quick validation
    max_retries = 3
    validation_stats = {"total_draws": 0, "valid": 0, "retries": 0}

    # ── 10b. Run loop with crash safety ─────────────────────────────
    #   Always save best_heuristic.py — even on crash, timeout, or
    #   keyboard interrupt.  This preserves all LLM work done so far.
    try:
        if results.step_count < max_steps:
            try:
                _validating_sample_loop(
                    database=database,
                    evaluator=eval_instance,
                    llm=llm,
                    results=results,
                    template=template,
                    function_to_evolve=function_to_evolve,
                    function_to_run=function_to_run,
                    sandbox=sandbox,
                    smoke_input=smoke_input,
                    samples_per_prompt=samples_per_prompt,
                    max_retries=max_retries,
                    max_steps=max_steps,
                    current_step=results.step_count,
                    verbose=verbose,
                    stats=validation_stats,
                    rotate_after_failures=rotate_after_failures,
                    rotate_after_stagnation=rotate_after_stagnation,
                )
            except BudgetExhausted:
                pass
    except (KeyboardInterrupt, Exception) as exc:
        # Save what we have so far before re-raising
        if verbose:
            print(f"\n⚠ Interrupted at step {results.step_count}/{max_steps}: {exc}")
            print(f"  Saving best heuristic found so far...")
    finally:
        # ── 11. ALWAYS save results (even on crash) ──────────────────
        best_path = results.save_best_heuristic()
        # ── 11b. Held-out validation selection (sanity floor) ────────
        #   Re-rank the seeds + top evolved programs on the held-out pool and
        #   keep the evolved program ONLY if it beats the best seed there;
        #   otherwise fall back to the best seed.  Prevents fragile heuristics
        #   that win the fitness pool by luck from being saved.
        if validation_instances:
            try:
                _select_best_on_validation(
                    run_dir, best_path, validation_instances, num_islands, verbose,
                    apply=validation_floor,
                )
            except Exception as exc:  # never let selection break the run
                if verbose:
                    print(f"  Validation selection skipped: {exc}")
        results.close()

    if verbose:
        evolved_steps = results.step_count - warm_start_steps
        improved = results._improvements_over_warmstart
        pct = (improved / evolved_steps * 100) if evolved_steps > 0 else 0
        draws = validation_stats["total_draws"]
        valid = validation_stats["valid"]
        retries = validation_stats["retries"]
        vrate = (valid / draws * 100) if draws else 0

        print(f"\n{'─' * 50}")
        budget_line = f"Budget used:       {results.step_count}/{max_steps}"
        if resume_dir is not None:
            budget_line += f" (resumed from {resume_point})"
        print(budget_line)
        print(f"LLM calls:         {draws} total ({retries} retries)")
        print(f"Valid programs:    {valid}/{draws} ({vrate:.0f}%)")
        print(f"Registered:        {evolved_steps} (passed full eval)")
        print(f"Beat warm-start:   {improved}/{evolved_steps} ({pct:.0f}%)")
        print(f"Warm-start best:   {results._warm_start_best:.1f}")
        print(f"Final best:        {results.best_score:.1f}")
        delta = results.best_score - results._warm_start_best
        if delta > 0:
            print(f"Improvement:       +{delta:.1f} "
                  f"(height {-results._warm_start_best:.0f} → {-results.best_score:.0f} px)")
        else:
            print(f"Improvement:       none (warm-start was already best)")
        print(f"Best heuristic:    {best_path}")
        print(f"Evolution log:     {run_dir / 'evolution_log.jsonl'}")

    return str(best_path)


def _is_unworthy_sample(sample: str) -> str | None:
    """Reject obviously-broken LLM samples without paying for a sandbox call.

    Returns a short reason string if the sample should be rejected, or
    ``None`` if it should be sent on to full validation.  Detects two
    cheap-to-spot failure modes the LLM produces frequently:

    1. Empty / docstring-only / no-return body.  These programs always
       return ``None``; with the strict ``_run_packing`` they would fail
       the sandbox anyway, but rejecting here saves a subprocess and a
       slot in the retry budget.
    2. Multiple top-level ``return`` statements.  This happens when the
       LLM writes "Version 0: ...", "Version 1: ..." as sibling blocks
       inside one function body — only the first ``return`` ever runs and
       the rest is confusing dead code.
    """
    # ``sample`` is the raw body the LLM produced — already indented to
    # belong inside a function.  Wrap it in a stub ``def`` so we can parse
    # it standalone.  A trailing ``pass`` keeps the body non-empty so the
    # parse doesn't fail when the LLM returns just a docstring.
    try:
        tree = ast.parse(f"def _probe():\n{sample}\n  pass\n")
    except SyntaxError:
        # Let the existing ast.parse(program_str) step report the error.
        return None

    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        return None

    body = list(fn.body)
    # Strip leading docstring
    if body and isinstance(body[0], ast.Expr) \
            and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    # Strip the trailing ``pass`` we appended
    if body and isinstance(body[-1], ast.Pass):
        body = body[:-1]

    # Empty body, or body containing no ``return`` anywhere.
    if not body or not any(isinstance(n, ast.Return) for n in ast.walk(fn)):
        return "empty body / no return"

    # Multiple top-level ``return`` statements -- dead code after the first.
    top_returns = sum(1 for n in body if isinstance(n, ast.Return))
    if top_returns >= 2:
        return "multiple top-level return statements"

    return None


def _quick_validate(
    sample: str,
    version_generated: int | None,
    template: code_manipulation.Program,
    function_to_evolve: str,
    function_to_run: str,
    sandbox: SubprocessSandbox,
    smoke_input,
) -> bool:
    """Cheap pre-validation: structural rejection + smoke test.

    Returns True if the sample looks structurally sound, parses, and
    produces a numeric result on one test input.  Costs at most 1
    subprocess call (skipped entirely for structurally-unworthy samples).
    See :func:`_quick_validate_reason` for the failure stage.
    """
    return _quick_validate_reason(
        sample, version_generated, template, function_to_evolve,
        function_to_run, sandbox, smoke_input,
    ) is None


def _quick_validate_reason(
    sample: str,
    version_generated: int | None,
    template: code_manipulation.Program,
    function_to_evolve: str,
    function_to_run: str,
    sandbox: SubprocessSandbox,
    smoke_input,
) -> str | None:
    """Like :func:`_quick_validate` but returns the rejection stage.

    ``None`` means the sample passed.  Otherwise one of
    ``"rejected:parse"`` (could not be spliced into the template),
    ``"rejected:empty"`` (empty body / no return),
    ``"rejected:multi_return"`` (several top-level returns),
    ``"rejected:syntax"`` (does not compile),
    ``"rejected:smoke"`` (crash, time-out or non-numeric result on one input).

    Note on ``rejected:syntax``: FunSearch's ``_sample_to_program`` trims a
    body that does not parse down to its longest parsable prefix, so a
    syntactically broken draw usually reaches the smoke test as a truncated
    program and fails there.  The accept/reject behaviour is unchanged from
    the main study; only the *label* records that the raw draw did not parse.
    """
    try:
        ast.parse(f"def _probe():\n{sample}\n  pass\n")
        raw_parses = True
    except SyntaxError:
        raw_parses = False

    try:
        _, program_str = _sample_to_program(
            sample, version_generated, template, function_to_evolve,
        )
    except Exception:
        return "rejected:parse"

    unworthy = _is_unworthy_sample(sample)
    if unworthy is not None:
        return ("rejected:empty" if unworthy.startswith("empty")
                else "rejected:multi_return")

    try:
        ast.parse(program_str)
    except SyntaxError:
        return "rejected:syntax"

    result, ok = sandbox.run(program_str, function_to_run, smoke_input,
                             timeout_seconds=10)
    if not (ok and isinstance(result, (int, float))):
        return "rejected:smoke" if raw_parses else "rejected:syntax"
    return None


def _validating_sample_loop(
    *,
    database: ProgramsDatabase,
    evaluator: Evaluator,
    llm: OpenRouterLLM,
    results: ResultsLogger,
    template: code_manipulation.Program,
    function_to_evolve: str,
    function_to_run: str,
    sandbox: SubprocessSandbox,
    smoke_input,
    samples_per_prompt: int,
    max_retries: int = 3,
    max_steps: int = 100,
    current_step: int = 0,
    verbose: bool = True,
    stats: dict | None = None,
    rotate_after_failures: int = 3,
    rotate_after_stagnation: int = 15,
    max_failures_without_progress: int = 40,
) -> None:
    """Replacement for ``Sampler.sample()`` with pre-validation, retry, LLM
    rotation, and a hard give-up guard.

    Normal termination is :class:`BudgetExhausted`, raised once ``max_steps``
    programs have been registered.  But if the LLM *never* produces a valid
    program, no registration ever happens and the budget never advances — the
    loop would spin forever.  Two counters guard against this:

    * ``fail_streak`` — consecutive prompt slots that exhausted ``max_retries``
      without producing a valid program (broken/empty bodies).  Every
      ``rotate_after_failures`` failures triggers :meth:`OpenRouterLLM.rotate`
      (model swap + temperature bump); at ``max_failures_without_progress`` we
      give up and return what we have (warm-start best at minimum).
    * ``no_improve_streak`` — registered programs since the last strict
      improvement; rotates at ``rotate_after_stagnation`` (search has stalled /
      keeps producing the same result).

    Both reset on a valid registration; ``no_improve_streak`` also resets on a
    strict improvement.
    """
    from tqdm import tqdm

    total_draws = 0
    retries_used = 0
    valid_count = 0
    fail_streak = 0
    no_improve_streak = 0
    give_up = False
    if stats is None:
        stats = {}

    pbar = tqdm(
        total=max_steps,
        initial=current_step,
        desc="FunSearch",
        disable=not verbose,
        unit="prog",
    )

    while not give_up:
        prompt = database.get_prompt()

        for _ in range(samples_per_prompt):
            sample = llm._draw_sample(prompt.code)
            total_draws += 1

            attempts = 0
            reason = _quick_validate_reason(
                sample, prompt.version_generated, template,
                function_to_evolve, function_to_run, sandbox, smoke_input,
            )
            while reason is not None:
                _log_draw_outcome(results, llm, reason, prompt.island_id)
                attempts += 1
                if attempts >= max_retries:
                    break
                sample = llm._draw_sample(prompt.code)
                total_draws += 1
                retries_used += 1
                reason = _quick_validate_reason(
                    sample, prompt.version_generated, template,
                    function_to_evolve, function_to_run, sandbox, smoke_input,
                )
            else:
                # ── Valid program: evaluate + register ──────────────────
                valid_count += 1
                fail_streak = 0
                best_before = results.best_score
                step_before = results.step_count
                try:
                    evaluator.analyse(
                        sample, prompt.island_id, prompt.version_generated,
                    )
                finally:
                    # The full batched evaluation can still reject (time-out,
                    # crash on some instance): then nothing was registered.
                    registered = results.step_count > step_before
                    _log_draw_outcome(
                        results, llm,
                        "accepted" if registered else "rejected:full_eval",
                        prompt.island_id,
                        step=results.step_count if registered else None,
                        score=results._last_registered_score if registered else None,
                    )
                # Stagnation = registered programs that don't strictly improve.
                if results.best_score > best_before + 1e-9:
                    no_improve_streak = 0
                else:
                    no_improve_streak += 1
                    if no_improve_streak >= rotate_after_stagnation:
                        results.log_event({"event": "rotation_request",
                                           "trigger": "stagnation",
                                           "streak": no_improve_streak,
                                           "after_draw": llm.draw_count,
                                           "step": results.step_count})
                        llm.rotate(reason=f"no improvement in {no_improve_streak}")
                        no_improve_streak = 0
                stats.update(total_draws=total_draws, valid=valid_count,
                             retries=retries_used)
                pbar.n = current_step + valid_count
                pbar.set_postfix(
                    valid=f"{valid_count}/{total_draws}",
                    retries=retries_used,
                    model=llm.model.split("/")[-1][:14],
                    refresh=False,
                )
                pbar.refresh()
                continue

            # ── Slot exhausted retries with no valid program ────────────
            fail_streak += 1
            # Record why so a stall (run ending at exactly num_islands steps)
            # is diagnosable instead of silent.
            reason = _is_unworthy_sample(sample) or "smoke test failed (syntax / non-numeric / crash)"
            results.log_rejection(sample, reason, draw_id=llm.draw_count,
                                  model=llm.last_draw.get("model"))
            stats.update(total_draws=total_draws, valid=valid_count,
                         retries=retries_used)
            if fail_streak >= max_failures_without_progress:
                if verbose:
                    print(f"\n⚠ Giving up after {fail_streak} consecutive slots "
                          f"with no valid program (budget "
                          f"{results.step_count}/{max_steps}).")
                give_up = True
                break
            if fail_streak % rotate_after_failures == 0:
                results.log_event({"event": "rotation_request",
                                   "trigger": "malformed",
                                   "streak": fail_streak,
                                   "after_draw": llm.draw_count,
                                   "step": results.step_count})
                llm.rotate(reason=f"{fail_streak} broken/empty slots")

    pbar.close()


def _log_draw_outcome(
    results: ResultsLogger,
    llm: OpenRouterLLM,
    outcome: str,
    island_id: int | None,
    step: int | None = None,
    score: float | None = None,
) -> None:
    """Record the validation outcome of the most recent LLM draw."""
    d = llm.last_draw or {}
    results.log_event({
        "event": "draw_outcome",
        "draw_id": d.get("draw_id", llm.draw_count),
        "model": d.get("model", llm.model),
        "temperature": d.get("temperature"),
        "prompt_tokens": d.get("prompt_tokens"),
        "completion_tokens": d.get("completion_tokens"),
        "cost_usd": d.get("cost_usd"),
        "outcome": outcome,
        "island": island_id,
        "step": step,
        "score": score,
    })


def _write_run_config(run_dir: Path, config: dict) -> None:
    """Write ``run_config.json`` so an ablation arm is self-describing."""
    import json as _json
    try:
        (Path(run_dir) / "run_config.json").write_text(
            _json.dumps(config, indent=2, default=str), encoding="utf-8")
    except OSError:
        pass


def _seed_warm_starts(
    eval_instance: Evaluator,
    num_islands: int,
    verbose: bool,
    only: str | None = None,
) -> None:
    """Seed islands round-robin from the seed set (excludes BestFit+Contact).

    ``SEED_WARM_STARTS`` is ``ALL_WARM_STARTS`` minus ``BestFit+Contact`` — the
    strongest heuristic is intentionally *not* a seed, so FunSearch must
    discover something that beats it from weaker parents (Bottom-Left, Best-Fit,
    Lowest-Top, Max-Contact, Relative-Rank).  BFC remains a benchmark baseline.

    The seeds are distributed round-robin across all ``num_islands`` (with 12
    islands and 5 seeds, each seed lands on 2–3 islands), so every seed enters
    the population and no island is left on the trivial ``return 0`` body.
    """
    from strip_packing.funsearch.warm_starts import SEED_WARM_STARTS

    seeds = list(SEED_WARM_STARTS)
    if only is not None:
        seeds = [(n, b) for n, b in seeds if n == only]
        if not seeds:
            raise ValueError(f"unknown seed heuristic {only!r}; "
                             f"choose from {[n for n, _ in SEED_WARM_STARTS]}")

    if verbose:
        print(f"Warm-starting {num_islands} islands round-robin from "
              f"{len(seeds)} seeds (BestFit+Contact excluded) …")

    for island_id in range(num_islands):
        name, body = seeds[island_id % len(seeds)]
        if verbose:
            print(f"  island {island_id}: {name}")
        # version_generated=None → no renaming of function calls
        eval_instance.analyse(body, island_id=island_id, version_generated=None)


def _select_best_on_validation(
    run_dir: Path,
    best_path: str,
    validation_instances: list,
    num_islands: int,
    verbose: bool,
    top_k: int = 8,
    apply: bool = True,
) -> None:
    """Pick the saved heuristic by held-out validation, not evolution fitness.

    With ``apply=False`` (ablation arm "no validation floor") the candidates
    are still scored and the decision recorded, but ``best_path`` is left as
    the fitness arg-max written by :meth:`ResultsLogger.save_best_heuristic`.

    Re-evaluates two candidate groups on ``validation_instances`` (disjoint
    from the fitness pool):

    * the seed bodies (``SEED_WARM_STARTS``), and
    * the top-``k`` evolved programs by their logged fitness score.

    Keeps the best evolved program **only if** it beats the best seed on the
    validation pool; otherwise overwrites ``best_path`` with the best seed.

    Critically, candidates are scored with the **benchmark simulator**
    (:func:`run_simulation` + the fair height cap) — the exact metric the study
    reports — NOT the FunSearch fitness simulator (``run_strip_packing``).  The
    two simulators differ in candidate ordering/tie-breaking and disagree by up
    to ~3× for tie-heavy evolved heuristics, so a program that "wins" the
    fitness pool can still pack catastrophically in the benchmark.  Scoring the
    floor with the reported metric is what makes it catch those blow-ups.

    The decision is recorded in ``validation_selection.json``.
    """
    from strip_packing.benchmark.study import fair_max_height
    from strip_packing.environment.simulation import run_simulation
    from strip_packing.funsearch.scoring import compile_scoring_func
    from strip_packing.funsearch.warm_starts import SEED_WARM_STARTS
    from strip_packing.heuristics.scoring_adapter import ScoringFunctionHeuristic

    entries = _read_log_entries(Path(run_dir) / "evolution_log.jsonl")
    if not entries:
        return

    def val_score(code: str) -> float:
        """Mean utilisation over the validation pool (benchmark simulator)."""
        fn = compile_scoring_func(code)
        if fn is None:
            return float("-inf")
        h = ScoringFunctionHeuristic("cand", fn)
        try:
            utils = [run_simulation(inst, h, max_height=fair_max_height(inst)).utilization
                     for inst in validation_instances]
        except Exception:
            return float("-inf")
        return float(np.mean(utils)) if utils else float("-inf")

    # Seed candidates: full ``def`` rebuilt from each seed body.
    header = "def score_placement(strip_width, placed_items, candidate, all_candidates):\n"
    seed_cands = [(name, header + body, val_score(header + body))
                  for name, body in SEED_WARM_STARTS]
    best_seed = max(seed_cands, key=lambda t: t[2])

    # Evolved candidates: log entries past the warm starts, top-k by fitness.
    evolved = sorted(
        (e for e in entries if e.get("step", 0) > num_islands),
        key=lambda e: e.get("score", float("-inf")), reverse=True,
    )[:top_k]
    evolved_cands = [(f"evolved@step{e['step']}", e["code"], val_score(e["code"]))
                     for e in evolved]
    best_evolved = max(evolved_cands, key=lambda t: t[2]) if evolved_cands else None

    if best_evolved is not None and best_evolved[2] > best_seed[2]:
        chosen, reason = best_evolved, "evolved program beats best seed on validation"
    else:
        chosen, reason = best_seed, "fell back to best seed (no evolved program beat it on validation)"

    # Fitness arg-max (what FunSearch would deploy), for the record.
    argmax_entry = max(
        (e for e in entries if e.get("step", 0) > num_islands),
        key=lambda e: e.get("score", float("-inf")), default=None,
    )
    argmax = (f"evolved@step{argmax_entry['step']}", argmax_entry["code"],
              val_score(argmax_entry["code"])) if argmax_entry else best_seed

    if apply:
        Path(best_path).write_text(chosen[1], encoding="utf-8")
    else:
        Path(best_path).write_text(argmax[1], encoding="utf-8")
        reason = "validation floor disabled: deployed fitness arg-max " + argmax[0]
    import json as _json
    (Path(run_dir) / "validation_selection.json").write_text(_json.dumps({
        "chosen": chosen[0] if apply else argmax[0],
        "chosen_val_score": chosen[2] if apply else argmax[2],
        "floor_choice": chosen[0],
        "floor_choice_val_score": chosen[2],
        "fitness_argmax": argmax[0],
        "fitness_argmax_val_score": argmax[2],
        "best_seed": best_seed[0],
        "best_seed_val_score": best_seed[2],
        "best_evolved": best_evolved[0] if best_evolved else None,
        "best_evolved_val_score": best_evolved[2] if best_evolved else None,
        "floor_applied": apply,
        "reason": reason,
    }, indent=2), encoding="utf-8")
    if verbose:
        print(f"  Validation selection: {chosen[0]} "
              f"(val={chosen[2]:.1f}) — {reason}")


def _setup_run_dir(output_dir: str) -> Path:
    """Create a timestamped sub-directory for this run."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(output_dir) / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _find_resumable_run_dir(output_dir: str, max_steps: int) -> Path | None:
    """Find the newest timestamped subdir under ``output_dir`` whose log is
    non-empty and shorter than ``max_steps`` — i.e. a run that was
    interrupted before finishing.

    Returns ``None`` if no such directory exists (no prior runs, or all
    prior runs are complete, or the only logs are empty).
    """
    base = Path(output_dir)
    if not base.exists():
        return None

    candidates = sorted(
        (p for p in base.iterdir() if p.is_dir() and (p / "evolution_log.jsonl").exists()),
        key=lambda p: p.name,
        reverse=True,
    )
    for run_dir in candidates:
        with open(run_dir / "evolution_log.jsonl", encoding="utf-8") as f:
            n = sum(1 for line in f if line.strip())
        if 0 < n < max_steps:
            return run_dir
    return None


def _replay_log_into_database(
    *,
    database: ProgramsDatabase,
    entries: list[dict],
    function_to_evolve: str,
    reset_every: int,
    verbose: bool,
) -> None:
    """Register each logged program back into a fresh database.

    Uses ``code_manipulation.text_to_function`` to rebuild the program
    object from the stored source.  Because the patched reducer is
    :func:`_mean_reduce_score`, passing ``{0: score}`` reproduces the
    aggregate score for cluster placement.

    Island resets are re-fired at the same step counts as the live run
    (``step % reset_every == 0``), so the database ends replay in the same
    logical state.
    """
    if not entries:
        return

    skipped = 0
    for entry in entries:
        try:
            program = code_manipulation.text_to_function(entry["code"])
        except Exception:
            skipped += 1
            continue
        island = entry["island"]
        island_id = island if island is not None and island >= 0 else None
        database.register_program(program, island_id, {0: entry["score"]})

        # Mirror count-based resets that ResultsLogger fired in the original run.
        step = entry["step"]
        if reset_every and step > 0 and step % reset_every == 0:
            database.reset_islands()

    if verbose:
        print(f"Replayed {len(entries) - skipped}/{len(entries)} programs"
              f"{f' ({skipped} unparseable, skipped)' if skipped else ''}.")
