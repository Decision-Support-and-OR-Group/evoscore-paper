"""Tests for the FunSearch integration.

Covers:
- OpenRouterLLM with mocked HTTP
- SubprocessSandbox (success, crash, timeout)
- Specification parsing and input building
- _reduce_score mean patch
- Mini integration run with a mock LLM
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from strip_packing.environment.item import RectangularItem
from strip_packing.instances.instance import PackingInstance


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_instances():
    """Two small packing instances for testing."""
    items_a = [RectangularItem(20, 10, uid=i) for i in range(5)]
    items_b = [RectangularItem(15, 15, uid=i) for i in range(4)]
    return [
        PackingInstance(strip_width=128, items=items_a, name="test_a"),
        PackingInstance(strip_width=128, items=items_b, name="test_b"),
    ]


# ──────────────────────────────────────────────────────────────────────
# SubprocessSandbox
# ──────────────────────────────────────────────────────────────────────

class TestSubprocessSandbox:
    def test_success(self):
        from strip_packing.funsearch.sandbox import SubprocessSandbox

        sandbox = SubprocessSandbox()
        program = textwrap.dedent("""\
            def add(x):
                return x[0] + x[1]
        """)
        result, ok = sandbox.run(program, "add", [3, 4], timeout_seconds=10)
        assert ok is True
        assert result == 7

    def test_crash_returns_none_false(self):
        from strip_packing.funsearch.sandbox import SubprocessSandbox

        sandbox = SubprocessSandbox()
        program = textwrap.dedent("""\
            def crash(x):
                raise RuntimeError("boom")
        """)
        result, ok = sandbox.run(program, "crash", [1], timeout_seconds=10)
        assert ok is False
        assert result is None

    def test_timeout_returns_none_false(self):
        from strip_packing.funsearch.sandbox import SubprocessSandbox

        sandbox = SubprocessSandbox()
        program = textwrap.dedent("""\
            import time
            def slow(x):
                time.sleep(60)
                return 0
        """)
        result, ok = sandbox.run(program, "slow", [1], timeout_seconds=2)
        assert ok is False
        assert result is None

    def test_syntax_error_returns_none_false(self):
        from strip_packing.funsearch.sandbox import SubprocessSandbox

        sandbox = SubprocessSandbox()
        result, ok = sandbox.run("def bad(:\n  pass", "bad", [1], timeout_seconds=5)
        assert ok is False
        assert result is None


# ──────────────────────────────────────────────────────────────────────
# OpenRouterLLM
# ──────────────────────────────────────────────────────────────────────

class TestOpenRouterLLM:
    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key-123"})
    def test_draw_sample_success(self):
        from strip_packing.funsearch.llm import OpenRouterLLM

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "  return 0\n"}}]
        }

        with patch("strip_packing.funsearch.llm.requests.post", return_value=mock_response):
            llm = OpenRouterLLM(
                samples_per_prompt=1,
                model="test/model",
            )
            result = llm._draw_sample("some prompt")

        assert "return 0" in result

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key-123"})
    def test_strips_markdown_fences(self):
        from strip_packing.funsearch.llm import OpenRouterLLM

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "```python\n  return 0\n```"}}]
        }

        with patch("strip_packing.funsearch.llm.requests.post", return_value=mock_response):
            llm = OpenRouterLLM(samples_per_prompt=1, model="test/model")
            result = llm._draw_sample("prompt")

        assert "```" not in result
        assert "return 0" in result

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key-123"})
    def test_retry_on_429(self):
        from strip_packing.funsearch.llm import OpenRouterLLM

        error_resp = MagicMock()
        error_resp.status_code = 429

        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.json.return_value = {
            "choices": [{"message": {"content": "  return 1\n"}}]
        }

        with patch("strip_packing.funsearch.llm.requests.post", side_effect=[error_resp, ok_resp]):
            with patch("strip_packing.funsearch.llm.time.sleep"):  # skip waits
                llm = OpenRouterLLM(samples_per_prompt=1, model="test/model")
                result = llm._draw_sample("prompt")

        assert "return 1" in result

    def test_missing_api_key_raises(self):
        from strip_packing.funsearch.llm import OpenRouterLLM

        with patch.dict("os.environ", {}, clear=True):
            # Also prevent load_dotenv from reading a real .env file
            with patch("strip_packing.funsearch.llm.load_dotenv"):
                with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
                    OpenRouterLLM(samples_per_prompt=1, model="test/model")


# ──────────────────────────────────────────────────────────────────────
# Specification & Input Building
# ──────────────────────────────────────────────────────────────────────

class TestSpecification:
    def test_extract_function_names(self):
        from strip_packing.funsearch._vendor import _extract_function_names
        from strip_packing.funsearch.spec import SPECIFICATION

        evolve_fn, run_fn = _extract_function_names(SPECIFICATION)
        assert evolve_fn == "score_placement"
        assert run_fn == "evaluate"

    def test_text_to_program_parses(self):
        from strip_packing.funsearch._vendor import code_manipulation
        from strip_packing.funsearch.spec import SPECIFICATION

        program = code_manipulation.text_to_program(SPECIFICATION)
        func_names = [f.name for f in program.functions]
        assert "_run_packing" in func_names
        assert "score_placement" in func_names
        assert "evaluate" in func_names

    def test_program_str_has_no_decorators(self):
        """str(program) must not contain @funsearch decorators."""
        from strip_packing.funsearch._vendor import code_manipulation
        from strip_packing.funsearch.spec import SPECIFICATION

        program = code_manipulation.text_to_program(SPECIFICATION)
        program_str = str(program)
        assert "@funsearch" not in program_str

    def test_build_inputs_hashable(self, simple_instances):
        from strip_packing.funsearch.spec import build_inputs

        inputs = build_inputs(simple_instances)
        assert len(inputs) == 2
        # Must be hashable (usable as dict keys)
        d = {inp: i for i, inp in enumerate(inputs)}
        assert len(d) == 2

    def test_build_inputs_structure(self, simple_instances):
        from strip_packing.funsearch.spec import build_inputs

        inputs = build_inputs(simple_instances)
        strip_width, items = inputs[0]
        assert strip_width == 128
        assert isinstance(items, tuple)
        assert all(len(pair) == 2 for pair in items)


# ──────────────────────────────────────────────────────────────────────
# _reduce_score patch
# ──────────────────────────────────────────────────────────────────────

class TestReduceScorePatch:
    def test_original_uses_last_key(self):
        from strip_packing.funsearch._vendor import programs_database as pd

        scores = {"a": 10.0, "b": 20.0, "c": 30.0}
        assert pd._reduce_score(scores) == 30.0  # last key

    def test_mean_reduce_score(self):
        from strip_packing.funsearch.runner import _mean_reduce_score

        scores = {"a": 10.0, "b": 20.0, "c": 30.0}
        assert _mean_reduce_score(scores) == pytest.approx(20.0)


# ──────────────────────────────────────────────────────────────────────
# ResultsLogger
# ──────────────────────────────────────────────────────────────────────

class TestResultsLogger:
    def test_budget_exhaustion(self, tmp_path):
        from strip_packing.funsearch.results_logger import BudgetExhausted, ResultsLogger
        from strip_packing.funsearch._vendor import code_manipulation

        logger = ResultsLogger(tmp_path, max_steps=3, verbose=False)
        func = code_manipulation.Function(
            name="f", args="x", body="  return 0"
        )
        logger._on_register(func, island_id=0, score=-100.0)
        logger._on_register(func, island_id=1, score=-90.0)
        with pytest.raises(BudgetExhausted):
            logger._on_register(func, island_id=2, score=-80.0)

        assert logger.step_count == 3
        assert logger.best_score == pytest.approx(-80.0)
        logger.close()

    def test_jsonl_output(self, tmp_path):
        from strip_packing.funsearch.results_logger import BudgetExhausted, ResultsLogger
        from strip_packing.funsearch._vendor import code_manipulation

        logger = ResultsLogger(tmp_path, max_steps=2, verbose=False)
        func = code_manipulation.Function(
            name="f", args="x", body="  return 0"
        )
        logger._on_register(func, island_id=0, score=-100.0)
        try:
            logger._on_register(func, island_id=1, score=-90.0)
        except BudgetExhausted:
            pass
        logger.close()

        lines = (tmp_path / "evolution_log.jsonl").read_text().strip().split("\n")
        assert len(lines) == 2
        entry = json.loads(lines[0])
        assert entry["step"] == 1
        assert entry["score"] == -100.0


# ──────────────────────────────────────────────────────────────────────
# Inline simulation (spec correctness)
# ──────────────────────────────────────────────────────────────────────

class TestInlineSimulation:
    def test_trivial_body_produces_negative_score(self, simple_instances):
        """The seed body (return 0) should produce a finite negative score."""
        from strip_packing.funsearch.sandbox import SubprocessSandbox
        from strip_packing.funsearch.spec import SPECIFICATION, build_inputs
        from strip_packing.funsearch._vendor import code_manipulation

        program = code_manipulation.text_to_program(SPECIFICATION)
        program_str = str(program)

        sandbox = SubprocessSandbox()
        inputs = build_inputs(simple_instances)
        result, ok = sandbox.run(program_str, "evaluate", inputs[0], timeout_seconds=30)

        assert ok is True, "Seed program must execute successfully"
        assert isinstance(result, (int, float))
        assert result < 0, "Score should be negative (= -strip_height)"
        assert result > -1000, "Score should be finite and reasonable"


# ──────────────────────────────────────────────────────────────────────
# Mini integration test (mock LLM)
# ──────────────────────────────────────────────────────────────────────

class TestMiniIntegration:
    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    def test_run_funsearch_with_mock_llm(self, simple_instances, tmp_path):
        """Run 3 steps with a mock LLM that always returns ``return 0``."""
        from strip_packing.funsearch.runner import run_funsearch

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "  return 0\n"}}]
        }

        with patch("strip_packing.funsearch.llm.requests.post", return_value=mock_response):
            best_path = run_funsearch(
                instances=simple_instances,
                model="mock/model",
                max_steps=3,
                samples_per_prompt=1,
                num_islands=2,
                output_dir=str(tmp_path),
                verbose=False,
            )

        assert Path(best_path).exists()
        code = Path(best_path).read_text()
        assert "score_placement" in code

        # Check JSONL was produced
        run_dirs = list(tmp_path.iterdir())
        assert len(run_dirs) == 1
        log_path = run_dirs[0] / "evolution_log.jsonl"
        assert log_path.exists()
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) >= 1


# ──────────────────────────────────────────────────────────────────────
# Ablation switches + per-draw instrumentation (2026-10 revision)
# ──────────────────────────────────────────────────────────────────────

class TestInstrumentationAndAblationFlags:
    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    def test_flags_and_logs(self, simple_instances, tmp_path):
        """Mock LLM cycling valid/empty/syntax/crash bodies: every draw gets an
        outcome record, rotation is suppressed, the floor is bypassed."""
        import itertools
        import json
        from collections import Counter
        from strip_packing.funsearch.runner import run_funsearch

        bodies = itertools.cycle([
            "  return -(candidate['y'] * 10000 + candidate['x'])\n",
            "  pass\n",
            "  return candidate['y'] +\n",
            "  return 1/0\n",
            "  return -(candidate['y'] + candidate['h'])\n",
        ])

        def fake_post(*a, **k):
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {
                "choices": [{"message": {"content": next(bodies)}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                          "cost": 1e-5},
            }
            return r

        with patch("strip_packing.funsearch.llm.requests.post", side_effect=fake_post):
            best = run_funsearch(
                simple_instances, models=["mock/a", "mock/b"], max_steps=6,
                num_islands=2, output_dir=str(tmp_path), verbose=False,
                warm_start=False, context=None, rotate_after_failures=1,
                rotate_after_stagnation=2, validation_instances=simple_instances[:2],
                allow_rotation=False, validation_floor=False,
            )
        rd = Path(best).parent
        cfg = json.loads((rd / "run_config.json").read_text())
        assert cfg["warm_start"] is False and cfg["allow_rotation"] is False
        assert cfg["validation_floor"] is False and cfg["context"] is None

        draws = [json.loads(l) for l in (rd / "draws.jsonl").read_text().splitlines()]
        n_draws = sum(1 for d in draws if d["event"] == "draw")
        assert n_draws > 0
        # Rotation disabled: only the first model ever used, no 'rotation' event.
        assert {d["model"] for d in draws if d["event"] == "draw"} == {"mock/a"}
        assert not any(d["event"] == "rotation" for d in draws)
        assert any(d["event"] == "rotation_suppressed" for d in draws)
        assert all(d["prompt_tokens"] == 100 for d in draws if d["event"] == "draw")

        events = [json.loads(l) for l in (rd / "events.jsonl").read_text().splitlines()]
        outcomes = Counter(e["outcome"] for e in events if e["event"] == "draw_outcome")
        # One outcome per draw, and the rejection stages are distinguished.
        assert sum(outcomes.values()) == n_draws
        assert outcomes["accepted"] >= 1
        assert outcomes["rejected:empty"] >= 1
        assert outcomes["rejected:syntax"] >= 1
        assert outcomes["rejected:smoke"] >= 1
        assert any(e["event"] == "rotation_request" for e in events)

        sel = json.loads((rd / "validation_selection.json").read_text())
        assert sel["floor_applied"] is False
        assert sel["chosen"] == sel["fitness_argmax"]
        # Rejections are no longer capped at 60 and carry the draw id.
        rej = [json.loads(l) for l in (rd / "rejected_samples.jsonl").read_text().splitlines()]
        assert rej and all("draw_id" in r and "model" in r for r in rej)

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"})
    def test_rotation_logged_when_enabled(self, simple_instances, tmp_path):
        import json
        from strip_packing.funsearch.runner import run_funsearch

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "  pass\n"}}]
        }
        with patch("strip_packing.funsearch.llm.requests.post", return_value=mock_response):
            best = run_funsearch(
                simple_instances, models=["mock/a", "mock/b"], max_steps=3,
                num_islands=2, output_dir=str(tmp_path), verbose=False,
                rotate_after_failures=1, validation_holdout=0.0,
            )
        rd = Path(best).parent
        draws = [json.loads(l) for l in (rd / "draws.jsonl").read_text().splitlines()]
        rot = [d for d in draws if d["event"] == "rotation"]
        assert rot and rot[0]["from_model"] == "mock/a" and rot[0]["to_model"] == "mock/b"
        assert {d["model"] for d in draws if d["event"] == "draw"} == {"mock/a", "mock/b"}
