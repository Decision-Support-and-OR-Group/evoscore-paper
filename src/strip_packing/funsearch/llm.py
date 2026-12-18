"""OpenRouter LLM adapter for FunSearch.

Subclasses the vendored ``LLM`` abstract base and calls OpenRouter's
OpenAI-compatible ``/chat/completions`` endpoint.  The API key is read
from ``OPENROUTER_API_KEY`` in the process environment (or a ``.env``
file via *python-dotenv*).
"""
from __future__ import annotations

import json
import logging
import os
import re
import textwrap
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from strip_packing.funsearch._vendor.sampler import LLM

logger = logging.getLogger(__name__)

_API_URL = "https://openrouter.ai/api/v1/chat/completions"

_SYSTEM_PROMPT = (
    "You are an expert Python programmer specialising in combinatorial "
    "optimisation.  Complete ONLY the body of the function shown.  "
    "Output valid Python indented with 2 spaces.  "
    "Do NOT repeat the function header.  "
    "Do NOT include markdown fences or any commentary."
)

_MAX_RETRIES = 3


class OpenRouterLLM(LLM):
    """Calls OpenRouter chat API to generate code continuations.

    Parameters
    ----------
    samples_per_prompt:
        How many independent completions to draw for each prompt.
    model:
        OpenRouter model identifier (e.g. ``"google/gemma-3-4b-it:free"``).
        Single-model alias for ``models=[model]``.
    models:
        Ordered pool of OpenRouter model slugs to cycle through via
        :meth:`rotate` (first is the primary).  Overrides ``model`` when
        given.  A single-element pool means :meth:`rotate` only bumps the
        temperature (no model swap).
    temperature:
        Initial sampling temperature for the LLM.
    max_tokens:
        Maximum number of tokens to generate per sample.
    max_temperature:
        Upper bound for the temperature bump applied on each rotation.
    context:
        Optional natural-language description of the instance distribution
        (item sizes, aspect ratio, episode length).  Appended to the system
        prompt so the model can specialise its scoring function to the
        category instead of optimising blind.
    allow_rotation:
        If ``False``, :meth:`rotate` is a no-op (no model swap, no temperature
        bump).  Used by the single-static-model ablation arm so that the only
        difference from the full method is the missing model switching.
    draw_log_path:
        If given, one JSON line per LLM draw (model, temperature, token usage,
        HTTP status, latency) and per rotation event is appended to this file.
        Set by the runner to ``<run_dir>/draws.jsonl``.
    """

    def __init__(
        self,
        samples_per_prompt: int,
        model: str | None = None,
        temperature: float = 0.8,
        max_tokens: int = 512,
        *,
        models: list[str] | None = None,
        max_temperature: float = 1.2,
        context: str | None = None,
        allow_rotation: bool = True,
        draw_log_path: str | Path | None = None,
    ) -> None:
        super().__init__(samples_per_prompt)

        pool = list(models) if models else ([model] if model else [])
        if not pool:
            raise ValueError("OpenRouterLLM requires `model` or non-empty `models`.")
        self._models = pool
        self._active_idx = 0
        self._temperature = temperature
        self._temperature_step = 0.1
        self._max_temperature = max_temperature
        self._max_tokens = max_tokens
        self._context = context
        self._rotations = 0
        self._allow_rotation = allow_rotation
        self._draw_log_path = Path(draw_log_path) if draw_log_path else None
        self._draw_count = 0
        #: Metadata of the most recent draw (draw_id, model, temperature,
        #: usage, status, latency).  The runner attaches the validation
        #: outcome to it in ``events.jsonl``.
        self.last_draw: dict = {}

        load_dotenv()
        self._api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not found.  "
                "Set it in the environment or in a .env file."
            )

    @property
    def model(self) -> str:
        """Currently-active model slug."""
        return self._models[self._active_idx]

    @property
    def temperature(self) -> float:
        """Current sampling temperature."""
        return self._temperature

    @property
    def draw_count(self) -> int:
        """Number of LLM draws made so far (including retries)."""
        return self._draw_count

    def set_draw_log_path(self, path: str | Path | None) -> None:
        """Redirect per-draw logging to ``path`` (``None`` disables it)."""
        self._draw_log_path = Path(path) if path else None

    def _log(self, record: dict) -> None:
        if self._draw_log_path is None:
            return
        try:
            with open(self._draw_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError:
            pass

    def rotate(self, reason: str = "") -> str:
        """Advance to the next model in the pool (and bump temperature).

        Called by the evolution loop when search stalls (no improvement) or
        the model keeps emitting broken/empty bodies.  With a multi-model pool
        this swaps the model round-robin; with a single model it only raises
        the temperature (capped at ``max_temperature``) to diversify samples.
        Returns the now-active model slug.
        """
        if not self._allow_rotation:
            logger.info("LLM rotation requested (%s) but disabled", reason)
            self._log({"event": "rotation_suppressed", "reason": reason,
                       "after_draw": self._draw_count, "model": self.model})
            return self.model
        self._rotations += 1
        from_model = self.model
        if len(self._models) > 1:
            self._active_idx = (self._active_idx + 1) % len(self._models)
        self._temperature = min(
            self._max_temperature, self._temperature + self._temperature_step
        )
        logger.info(
            "LLM rotation #%d (%s) -> model=%s T=%.2f",
            self._rotations, reason or "stagnation", self.model, self._temperature,
        )
        self._log({"event": "rotation", "n": self._rotations, "reason": reason,
                   "after_draw": self._draw_count, "from_model": from_model,
                   "to_model": self.model, "temperature": self._temperature})
        return self.model

    # ------------------------------------------------------------------
    # Core override
    # ------------------------------------------------------------------

    def _draw_sample(self, prompt: str) -> str:
        """Call OpenRouter and return the code continuation (logged)."""
        self._draw_count += 1
        self.last_draw = {
            "event": "draw",
            "draw_id": self._draw_count,
            "model": self.model,
            "temperature": self._temperature,
            "status": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "latency_s": None,
            "empty": None,
        }
        t0 = time.monotonic()
        try:
            text = self._draw_sample_raw(prompt)
        finally:
            self.last_draw["latency_s"] = round(time.monotonic() - t0, 3)
            self._log(self.last_draw)
        return text

    def _draw_sample_raw(self, prompt: str) -> str:
        """Call OpenRouter and return the code continuation."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/strip-packing",
        }
        system_content = _SYSTEM_PROMPT
        if self._context:
            system_content += (
                "\n\nProblem context (the instance distribution you are "
                "optimising for): " + self._context
            )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": prompt},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            # Disable reasoning: we only want the code body.  Without this,
            # reasoning models (DeepSeek-V4, Qwen3-*) return ``content: null``
            # (text goes to a ``reasoning`` field) or burn the token budget
            # thinking — both yield empty/None content.  Disabling also avoids
            # paying for reasoning output tokens.  Non-reasoning models ignore it.
            "reasoning": {"enabled": False},
            # Ask OpenRouter to include token usage and cost in the response
            # so per-draw cost can be logged (ignored by providers that do
            # not support it).
            "usage": {"include": True},
        }

        for attempt in range(_MAX_RETRIES):
            try:
                resp = requests.post(
                    _API_URL,
                    headers=headers,
                    json=payload,
                    timeout=90,
                )
                self.last_draw["status"] = resp.status_code
                if resp.status_code == 200:
                    # Parse defensively: a 200 can still carry an unexpected
                    # shape (error payload, or content=None for a reasoning
                    # model).  A crash here would kill the whole category, so
                    # treat any parse problem as an empty draw — which fails
                    # validation, counts as a failed slot, and triggers
                    # retry/rotation rather than aborting evolution.
                    try:
                        data = resp.json()
                        usage = data.get("usage") or {}
                        if isinstance(usage, dict):
                            self.last_draw["prompt_tokens"] = usage.get("prompt_tokens")
                            self.last_draw["completion_tokens"] = usage.get("completion_tokens")
                            if usage.get("cost") is not None:
                                self.last_draw["cost_usd"] = usage.get("cost")
                        msg = data["choices"][0]["message"]
                        content = msg.get("content") or msg.get("reasoning") or ""
                    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
                        logger.warning("OpenRouter: unexpected 200 response "
                                       "shape from %s (%s)", self.model, exc)
                        self.last_draw["empty"] = True
                        return ""
                    if not content.strip():
                        logger.warning("OpenRouter: empty content from %s",
                                       self.model)
                        self.last_draw["empty"] = True
                        return ""
                    self.last_draw["empty"] = False
                    return _strip_markdown_fences(content)

                if resp.status_code in (429, 500, 502, 503):
                    wait = 2 ** attempt
                    logger.warning(
                        "OpenRouter %s (attempt %d/%d) – retrying in %ds",
                        resp.status_code,
                        attempt + 1,
                        _MAX_RETRIES,
                        wait,
                    )
                    time.sleep(wait)
                    continue

                # Unrecoverable client error
                logger.error(
                    "OpenRouter API error %s: %s",
                    resp.status_code,
                    resp.text[:200],
                )
                break

            except requests.RequestException as exc:
                logger.warning(
                    "Request failed (attempt %d/%d): %s",
                    attempt + 1,
                    _MAX_RETRIES,
                    exc,
                )
                time.sleep(2 ** attempt)

        # Fallback: return the trivial body so the loop doesn't crash.
        self.last_draw["empty"] = True
        self.last_draw["fallback"] = True
        return "  return 0\n"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _strip_markdown_fences(text: str) -> str:
    """Normalise an LLM-returned function *body* to a clean 2-space-indented block.

    Chat models wrap code in ``` fences, sometimes repeat the
    ``def score_placement(...)`` header, and indent the body by 0/2/4 spaces.

    Crucially we must NOT call ``str.strip()`` on the whole block: that removes
    leading whitespace from the *first line only*, so a multi-line body ends up
    with its first line at column 0 while the rest stay indented — an
    ``IndentationError`` that fails validation for every multi-line program
    (single-line warm starts happen to survive).

    Handles the shapes real chat/reasoning models actually emit:

    * ``<think>...</think>`` reasoning preambles (stripped),
    * a fenced ``` block possibly surrounded by prose (we take the fenced
      contents and ignore the prose),
    * a repeated ``def score_placement(...)`` header (we keep the body),
    * any base indentation (0/2/4 spaces) — normalised via ``textwrap.dedent``
      + a uniform 2-space re-indent that preserves ``if``/``for`` nesting.
    """
    # Strip reasoning-model scratchpads.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)

    # Prefer the contents of the first fenced code block; this discards any
    # prose the model wrote before/after the code.
    fence = re.search(r"```[A-Za-z0-9_]*\s*\n(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        # No complete fence: drop any stray fence markers.
        text = re.sub(r"```[A-Za-z0-9_]*", "", text)

    lines = text.split("\n")

    # If the model repeated the function header, keep only the body after it.
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("def score_placement"):
            lines = lines[i + 1:]
            break

    # Drop leading/trailing blank lines — but preserve content-line indentation.
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return "  return 0.0\n"

    # Normalise the base indentation, then re-indent the whole body by 2 spaces.
    body = textwrap.dedent("\n".join(lines))
    out = "\n".join(("  " + ln) if ln.strip() else "" for ln in body.split("\n"))
    return out + "\n"
