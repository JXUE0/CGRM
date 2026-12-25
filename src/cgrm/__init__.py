"""CGRM — Clifford Geometric Relational Model (Stateful float64 Verifier Coprocessor)."""
from __future__ import annotations

from pathlib import Path

from cgrm.dsl import DSLSyntaxError, parse_dsl_program
from cgrm.dual import DualNumber
from cgrm.engine import CGRMEngine
from cgrm.mcp_server import create_server, resolve_weights_path
from cgrm.model import CGRMCompleteModel, strip_accents
from cgrm.schema import (
    AssertCmd,
    CGRMCommand,
    CGRMError,
    EvalCmd,
    QueryCmd,
    StateCmd,
    validate_command,
)

__version__ = "1.0.0"
GBNF_PATH = Path(__file__).resolve().parent / "cgrm.gbnf"

__all__ = [
    "__version__",
    "GBNF_PATH",
    "AssertCmd",
    "CGRMCommand",
    "CGRMCompleteModel",
    "CGRMEngine",
    "CGRMError",
    "DSLSyntaxError",
    "DualNumber",
    "EvalCmd",
    "QueryCmd",
    "StateCmd",
    "create_server",
    "parse_dsl_program",
    "resolve_weights_path",
    "strip_accents",
    "validate_command",
]
