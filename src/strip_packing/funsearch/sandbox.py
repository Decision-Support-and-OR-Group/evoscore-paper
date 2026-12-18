"""Subprocess-based sandbox for safe execution of LLM-generated code.

Each call to :meth:`SubprocessSandbox.run` writes three temp files (program,
JSON input, runner script), spawns a subprocess with a hard timeout, and
parses the JSON result from stdout.  All temp files are cleaned up
automatically even on failure.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import logging

from strip_packing.funsearch._vendor.evaluator import Sandbox

logger = logging.getLogger(__name__)

# Minimal runner executed inside the child process.
# argv[1] = program file, argv[2] = JSON input file, argv[3] = function name
_RUNNER_CODE = textwrap.dedent("""\
    import json, sys

    with open(sys.argv[1]) as _pf:
        _code = _pf.read()
    with open(sys.argv[2]) as _if:
        _input = json.load(_if)

    _ns = {}
    exec(compile(_code, "<funsearch>", "exec"), _ns)

    _result = _ns[sys.argv[3]](_input)
    sys.stdout.write(json.dumps(_result))
""")

# Batched runner: scores a *list* of inputs in one process.  Each input is
# evaluated under its own try/except so one bad instance can't void the rest.
# Emits a JSON list of ``[ok, value]`` pairs aligned with the inputs.
_BATCH_RUNNER_CODE = textwrap.dedent("""\
    import json, sys

    with open(sys.argv[1]) as _pf:
        _code = _pf.read()
    with open(sys.argv[2]) as _if:
        _inputs = json.load(_if)

    _ns = {}
    exec(compile(_code, "<funsearch>", "exec"), _ns)
    _fn = _ns[sys.argv[3]]

    _out = []
    for _inp in _inputs:
        try:
            _out.append([True, _fn(_inp)])
        except Exception:
            _out.append([False, None])
    sys.stdout.write(json.dumps(_out))
""")


class SubprocessSandbox(Sandbox):
    """Execute untrusted code in an isolated subprocess with a hard timeout."""

    def run(
        self,
        program: str,
        function_to_run: str,
        test_input: Any,
        timeout_seconds: int,
    ) -> tuple[Any, bool]:
        """Run *function_to_run(test_input)* defined inside *program*.

        Returns
        -------
        tuple[Any, bool]
            ``(result, True)`` on success, ``(None, False)`` on any failure
            (syntax error, runtime exception, timeout, …).
        """
        with tempfile.TemporaryDirectory(prefix="funsearch_") as tmpdir:
            tmp = Path(tmpdir)

            (tmp / "program.py").write_text(program, encoding="utf-8")
            (tmp / "input.json").write_text(json.dumps(test_input), encoding="utf-8")
            (tmp / "runner.py").write_text(_RUNNER_CODE, encoding="utf-8")

            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(tmp / "runner.py"),
                        str(tmp / "program.py"),
                        str(tmp / "input.json"),
                        function_to_run,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                logger.debug("Sandbox: timeout after %ds", timeout_seconds)
                return None, False
            except OSError as exc:
                logger.debug("Sandbox: OS error: %s", exc)
                return None, False

            if proc.returncode != 0:
                logger.debug("Sandbox: exit code %d\n%s",
                             proc.returncode, proc.stderr[:500] if proc.stderr else "")
                return None, False

            stdout = proc.stdout.strip()
            if not stdout:
                return None, False

            try:
                result = json.loads(stdout)
                return result, True
            except (json.JSONDecodeError, ValueError):
                return None, False

    def run_batch(
        self,
        program: str,
        function_to_run: str,
        test_inputs: list[Any],
        timeout_seconds: int,
    ) -> list[tuple[Any, bool]]:
        """Run *function_to_run* over **all** ``test_inputs`` in one subprocess.

        Scoring ≥100 fitness episodes with the per-input :meth:`run` would
        spawn one subprocess per episode (~100 spawns per program); batching
        them into a single process makes large held-out fitness pools
        tractable.

        Returns a list of ``(result, ok)`` pairs aligned with ``test_inputs``.
        A whole-process failure (timeout, non-zero exit, unparsable output)
        yields ``(None, False)`` for every input.
        """
        n = len(test_inputs)
        fail_all: list[tuple[Any, bool]] = [(None, False)] * n
        if n == 0:
            return []

        with tempfile.TemporaryDirectory(prefix="funsearch_") as tmpdir:
            tmp = Path(tmpdir)

            (tmp / "program.py").write_text(program, encoding="utf-8")
            (tmp / "input.json").write_text(json.dumps(test_inputs), encoding="utf-8")
            (tmp / "runner.py").write_text(_BATCH_RUNNER_CODE, encoding="utf-8")

            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(tmp / "runner.py"),
                        str(tmp / "program.py"),
                        str(tmp / "input.json"),
                        function_to_run,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                logger.debug("Sandbox(batch): timeout after %ds", timeout_seconds)
                return fail_all
            except OSError as exc:
                logger.debug("Sandbox(batch): OS error: %s", exc)
                return fail_all

            if proc.returncode != 0:
                logger.debug("Sandbox(batch): exit code %d\n%s",
                             proc.returncode, proc.stderr[:500] if proc.stderr else "")
                return fail_all

            stdout = proc.stdout.strip()
            if not stdout:
                return fail_all

            try:
                raw = json.loads(stdout)
            except (json.JSONDecodeError, ValueError):
                return fail_all

            if not isinstance(raw, list) or len(raw) != n:
                return fail_all

            results: list[tuple[Any, bool]] = []
            for item in raw:
                if isinstance(item, list) and len(item) == 2 and item[0]:
                    results.append((item[1], True))
                else:
                    results.append((None, False))
            return results
