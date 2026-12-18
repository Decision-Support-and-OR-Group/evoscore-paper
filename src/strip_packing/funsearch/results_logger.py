"""Step counter, JSONL event logger, and best-program tracker.

``ResultsLogger`` is designed to be wired into a ``ProgramsDatabase`` by
monkey-patching ``register_program``.  On every registration it:

1. Increments a step counter.
2. Appends a JSON line to ``evolution_log.jsonl``.
3. Tracks the all-time best score and its corresponding function code.
4. Raises :class:`BudgetExhausted` when the step limit is reached.
5. Optionally triggers count-based island resets.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from strip_packing.funsearch._vendor import code_manipulation
from strip_packing.funsearch._vendor import programs_database as pd_module


class BudgetExhausted(Exception):
    """Raised when the FunSearch step budget has been spent."""


def _read_log_entries(log_path: Path) -> list[dict]:
    """Parse an ``evolution_log.jsonl`` into a list of dicts.

    Malformed lines are skipped silently — a partially-written final line
    can happen if the process was killed mid-flush.
    """
    if not log_path.exists():
        return []
    entries: list[dict] = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


class ResultsLogger:
    """Intercepts ``ProgramsDatabase.register_program`` for logging / budgeting.

    Parameters
    ----------
    run_dir:
        Directory for output files.
    max_steps:
        Total step budget.  After this many valid programs have been
        registered the logger raises :class:`BudgetExhausted`.
    verbose:
        Print a status line for every registered program.
    """

    def __init__(
        self,
        run_dir: Path,
        max_steps: int,
        verbose: bool = True,
        append: bool = False,
    ) -> None:
        self._run_dir = run_dir
        self._max_steps = max_steps
        self._verbose = verbose

        self._step_count = 0
        self._best_score: float = -float("inf")
        self._best_function: code_manipulation.Function | None = None

        self._database = None
        self._reset_every: int | None = None

        # Track improvements vs warm-start baseline
        self._warm_start_best: float = -float("inf")
        self._improvements_over_warmstart: int = 0
        self._last_registered_score: float | None = None

        self._log_path = run_dir / "evolution_log.jsonl"
        # ``append=True`` preserves existing evolution_log.jsonl entries when
        # resuming; default ``"w"`` truncates as before for fresh runs.
        self._log_file = open(self._log_path, "a" if append else "w", encoding="utf-8")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def from_existing(
        cls,
        run_dir: Path,
        max_steps: int,
        function_to_evolve: str,
        num_islands: int,
        verbose: bool = True,
    ) -> tuple["ResultsLogger", list[dict]]:
        """Resume by replaying an existing ``evolution_log.jsonl``.

        Returns the logger (with counters restored) and the parsed list of
        log entries so the caller can replay them into a fresh database
        before live evolution continues.

        The log file is opened in append mode so existing entries are kept
        and new ones are added beneath them.
        """
        entries = _read_log_entries(run_dir / "evolution_log.jsonl")

        logger = cls(run_dir, max_steps, verbose=verbose, append=True)
        if not entries:
            return logger, entries

        # Restore counters from the on-disk log
        logger._step_count = len(entries)
        logger._last_registered_score = entries[-1]["score"]

        best_entry = max(entries, key=lambda e: e["score"])
        logger._best_score = best_entry["score"]
        try:
            logger._best_function = code_manipulation.text_to_function(
                best_entry["code"]
            )
        except Exception:
            # Worst case: the entry parsed at write time but not now (e.g.
            # the spec changed).  Leave _best_function None — replay/runner
            # will still save a placeholder via save_best_heuristic().
            logger._best_function = None
        del function_to_evolve  # unused, kept for symmetry with caller

        # Warm-start baseline = best score among the first num_islands entries
        # (matches how the live run computes it after _seed_warm_starts).
        warm_entries = entries[:num_islands]
        if warm_entries:
            logger._warm_start_best = max(e["score"] for e in warm_entries)
            logger._improvements_over_warmstart = sum(
                1 for e in entries[num_islands:]
                if e["score"] > logger._warm_start_best
            )

        return logger, entries

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def best_score(self) -> float:
        return self._best_score

    @property
    def best_function(self) -> code_manipulation.Function | None:
        return self._best_function

    def attach(
        self,
        database: pd_module.ProgramsDatabase,
        reset_every: int | None = None,
    ) -> None:
        """Monkey-patch *database.register_program* to intercept registrations.

        Parameters
        ----------
        database:
            The ``ProgramsDatabase`` instance to patch.
        reset_every:
            If given, call ``database.reset_islands()`` every *reset_every*
            steps (count-based replacement for the time-based default).
        """
        original = database.register_program
        self._database = database
        self._reset_every = reset_every

        def _patched(
            program: code_manipulation.Function,
            island_id: int | None,
            scores_per_test: dict[Any, float],
        ) -> None:
            # Forward to the real implementation first.
            original(program, island_id, scores_per_test)

            # Compute aggregate score.
            score = float(np.mean(list(scores_per_test.values())))
            self._on_register(program, island_id, score)

        database.register_program = _patched  # type: ignore[assignment]

    def save_best_heuristic(self) -> Path:
        """Write the best ``select_placement`` function to *best_heuristic.py*."""
        path = self._run_dir / "best_heuristic.py"
        if self._best_function is not None:
            path.write_text(str(self._best_function), encoding="utf-8")
        else:
            path.write_text(
                "def select_placement(item_width, item_height, strip_width, "
                "placed_items, candidates):\n  return 0\n",
                encoding="utf-8",
            )
        return path

    #: Maximum number of rejected samples written per run (``None`` = no cap).
    #: The 2026-06 main study used 60, which under-counts rejections in
    #: classes that hit the cap; new runs log every rejection (samples are
    #: still truncated to 1500 characters, so disk use stays bounded).
    rejection_cap: int | None = None

    def log_rejection(self, sample: str, reason: str, cap: int | None = None,
                      draw_id: int | None = None, model: str | None = None) -> None:
        """Append a rejected LLM sample to ``rejected_samples.jsonl``.

        Lets you diagnose *why* evolution stalls (e.g. runs ending at exactly
        ``num_islands`` steps = warm starts only).  ``cap`` (or the class
        attribute :attr:`rejection_cap`) bounds the number of records.
        """
        cap = self.rejection_cap if cap is None else cap
        n = getattr(self, "_n_rejected", 0)
        if cap is not None and n >= cap:
            return
        self._n_rejected = n + 1
        rec = {"reason": reason, "sample": sample[:1500]}
        if draw_id is not None:
            rec["draw_id"] = draw_id
        if model is not None:
            rec["model"] = model
        try:
            with open(self._run_dir / "rejected_samples.jsonl", "a",
                      encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    def log_event(self, record: dict) -> None:
        """Append one JSON record to ``events.jsonl`` (draw outcomes, switches).

        Written by the validating sample loop: one record per LLM draw with
        its validation outcome (``accepted`` / ``rejected:<stage>``), plus
        rotation events.  Joined with ``draws.jsonl`` (written by the LLM
        client) on ``draw_id`` to give per-model acceptance statistics.
        """
        try:
            with open(self._run_dir / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass

    def close(self) -> None:
        """Flush and close the JSONL log file."""
        if not self._log_file.closed:
            self._log_file.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _on_register(
        self,
        program: code_manipulation.Function,
        island_id: int | None,
        score: float,
    ) -> None:
        self._step_count += 1
        self._last_registered_score = score

        # Tie-breaking: warm-start seeds are registered first (steps
        # 1..num_islands), so with a strict ``score > best`` an evolved program
        # that merely *matches* a seed could never become the saved best — the
        # audit found 6% of evolved programs tie a seed exactly and were
        # silently discarded.  Let a later (more-evolved) program of equal score
        # displace the incumbent so evolution gets credit for what it re-derives.
        _EPS = 1e-9
        is_new_best = score > self._best_score + _EPS           # strict (for logs)
        ties_incumbent = abs(score - self._best_score) <= _EPS  # equal-score takeover

        if is_new_best or ties_incumbent:
            self._best_score = score
            self._best_function = program

        if score > self._warm_start_best:
            self._improvements_over_warmstart += 1

        # Log to JSONL
        entry = {
            "step": self._step_count,
            "score": score,
            "island": island_id if island_id is not None else -1,
            "is_best": is_new_best,
            "code": str(program),
        }
        self._log_file.write(json.dumps(entry) + "\n")
        self._log_file.flush()

        # Console output
        if self._verbose:
            marker = " \u2190 new best" if is_new_best else ""
            print(
                f"[Step {self._step_count:>4}/{self._max_steps}] "
                f"score={score:.1f}  island={island_id}{marker}"
            )

        # Count-based island reset
        if (
            self._reset_every
            and self._step_count > 0
            and self._step_count % self._reset_every == 0
        ):
            self._database.reset_islands()

        # Budget check (must come last so the step is still logged)
        if self._step_count >= self._max_steps:
            raise BudgetExhausted(
                f"Step budget of {self._max_steps} exhausted."
            )
