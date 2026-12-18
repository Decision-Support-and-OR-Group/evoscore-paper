"""Compile an evolved ``score_placement`` function from its source code."""
from __future__ import annotations

from typing import Any, Callable

_GENERAL_IMPORTS = "import numpy as np\nimport math\nimport random\n"


def compile_scoring_func(code: str) -> Callable | None:
    """Compile a ``score_placement`` function from source."""
    ns: dict[str, Any] = {}
    try:
        exec(_GENERAL_IMPORTS, ns)
        exec(code, ns)
    except Exception:
        return None
    return ns.get("score_placement")
