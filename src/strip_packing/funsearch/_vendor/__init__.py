"""Vendored FunSearch core (google-deepmind/funsearch).

Import paths patched from ``from funsearch.implementation import X``
to ``from strip_packing.funsearch._vendor import X``.

Additionally, ``code_manipulation.ProgramVisitor`` is patched to use
``ast.Constant`` instead of the removed ``ast.Str`` (Python 3.12+).
"""
from strip_packing.funsearch._vendor.config import Config, ProgramsDatabaseConfig
from strip_packing.funsearch._vendor.sampler import LLM, Sampler
from strip_packing.funsearch._vendor.evaluator import Sandbox, Evaluator
from strip_packing.funsearch._vendor.programs_database import ProgramsDatabase
from strip_packing.funsearch._vendor.funsearch import _extract_function_names
from strip_packing.funsearch._vendor import code_manipulation

__all__ = [
    "Config",
    "ProgramsDatabaseConfig",
    "LLM",
    "Sampler",
    "Sandbox",
    "Evaluator",
    "ProgramsDatabase",
    "_extract_function_names",
    "code_manipulation",
]
