"""Canonical 4-primitive contract, AST schema, and self-correcting validator for CGRM."""
from __future__ import annotations

import difflib
import math
import re
import unicodedata
from collections.abc import Callable, Iterable
from typing import Annotated, Any, Literal, Optional, Union, get_args

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
)

# =====================================================================
# 1. NORMALIZATION & IDENTIFIERS (Spanish / Unicode friendly)
# =====================================================================

_IDENT_PATTERN = r"^[^\W\d_][\w\s-]{0,63}$"
_QUERY_TERM_PATTERN = r"^(\?|[^\W\d_][\w\s-]{0,63})$"


def normalize_identifier(value: Any) -> Any:
    if isinstance(value, str):
        return re.sub(r"\s+", " ", unicodedata.normalize("NFC", value).strip())
    return value


Identifier = Annotated[
    str,
    BeforeValidator(normalize_identifier),
    StringConstraints(pattern=_IDENT_PATTERN),
]

QueryTerm = Annotated[
    str,
    BeforeValidator(normalize_identifier),
    StringConstraints(pattern=_QUERY_TERM_PATTERN),
]


# =====================================================================
# 2. STRUCTURED SELF-CORRECTING ERRORS (Rattle / AnTT pattern)
# =====================================================================


class CGRMError(BaseModel):
    code: Literal[
        "ERR_SYNTAX",
        "ERR_UNKNOWN_ENTITY",
        "ERR_INVALID_OP",
        "ERR_DOMAIN",
        "ERR_CONTRADICTION",
        "ERR_DIMENSION_MISMATCH",
        "ERR_PHYSICAL_BOUND",
    ]
    message: str
    hint: str | None = None

    def to_llm_str(self) -> str:
        base = f"{self.code}: {self.message}"
        return f"{base} | HINT: {self.hint}" if self.hint else base


# =====================================================================
# 3. RECURSIVE AST FOR EXACT FLOAT64 / CLIFFORD EVALUATION
# =====================================================================


class ConstNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: Literal["num"] = "num"
    v: StrictFloat = Field(allow_inf_nan=False)

    @field_validator("v", mode="before")
    @classmethod
    def _reject_bool_and_str(cls, val: Any) -> Any:
        if isinstance(val, bool) or isinstance(val, str):
            raise ValueError("Numeric constant must be a finite int or float.")
        if isinstance(val, int):
            return float(val)
        return val


class VarNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: Literal["var"] = "var"
    name: Identifier


class UnaryNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: Literal["un"] = "un"
    op: Literal[
        "neg", "not", "abs", "inv", "rev", "sqrt", "sin", "cos", "tan", "exp", "log", "log10", "bit_not",
        "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "gamma", "erf", "erfc",
    ]
    a: ASTExpr


class BinaryNode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t: Literal["bin"] = "bin"
    op: Literal[
        "add",
        "sub",
        "mul",
        "div",
        "pow",
        "geo",
        "wedge",
        "dot",
        "and",
        "or",
        "eq",
        "lt",
        "gt",
        "bit_xor",
        "bit_and",
        "bit_or",
        "rotr32",
        "add_mod32",
        "atan2",
        "min",
        "max",
    ]
    a: ASTExpr
    b: ASTExpr


ASTExpr = Annotated[
    Union[ConstNode, VarNode, UnaryNode, BinaryNode],
    Field(discriminator="t"),
]

UnaryNode.model_rebuild()
BinaryNode.model_rebuild()


# =====================================================================
# 4. THE 4 CANONICAL CGRM PRIMITIVES
# =====================================================================


MAX_LIST = 512  # values in one list of data

FiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]
Uncertainty = Annotated[StrictFloat, Field(ge=0.0, allow_inf_nan=False)]


def _ints_to_floats(val: Any) -> Any:
    """JSON writes 3.0 as 3. Booleans stay as they are, to be rejected."""
    if isinstance(val, list):
        return [_ints_to_floats(x) for x in val]
    return float(val) if isinstance(val, int) and not isinstance(val, bool) else val


class AssertCmd(BaseModel):
    """Stores a relational triple (Sherman-Morrison), a float64 scalar or a list of data (optional err & SI unit)."""

    model_config = ConfigDict(extra="forbid")
    op: Literal["assert"] = "assert"
    s: Identifier
    r: Identifier
    o: Union[FiniteFloat, Identifier, Annotated[list[FiniteFloat], Field(min_length=1, max_length=MAX_LIST)]]
    w: StrictFloat = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    err: Optional[Union[Uncertainty, Annotated[list[Uncertainty], Field(max_length=MAX_LIST)]]] = None
    unit: Optional[str] = Field(default=None, max_length=64)

    @field_validator("o", mode="before")
    @classmethod
    def _validate_object_type(cls, val: Any) -> Any:
        if isinstance(val, bool):
            raise ValueError("Field 'o' must be an entity identifier, a number or a list of numbers, not boolean.")
        val = _ints_to_floats(val)
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError("Field 'o' must be a finite number.")
        return val

    @field_validator("err", mode="before")
    @classmethod
    def _validate_err_type(cls, val: Any) -> Any:
        if val is None:
            return None
        if isinstance(val, bool) or isinstance(val, str):
            raise ValueError("Field 'err' must be a non-negative finite number, or a list with one per value.")
        return _ints_to_floats(val)


class QueryCmd(BaseModel):
    """Relational/geometric query; requires 1 or 2 '?' wildcards."""

    model_config = ConfigDict(extra="forbid")
    op: Literal["query"] = "query"
    s: QueryTerm
    r: QueryTerm
    o: QueryTerm
    top_k: StrictInt = Field(default=3, ge=1, le=10)


class EvalCmd(BaseModel):
    """Exact float64 scalar/logical/Clifford/dual AST or compact DSL evaluation (with optional trace, bind, and bounded repeat)."""

    model_config = ConfigDict(extra="forbid")
    op: Literal["eval"] = "eval"
    expr: Optional[ASTExpr] = None
    code: Optional[str] = None
    trace: StrictBool = False
    bind: Optional[Identifier] = None
    repeat: StrictInt = Field(default=1, ge=1, le=1024)


class StateCmd(BaseModel):
    """Inspect, verify (byte-exact replay), or reset dynamic session state."""

    model_config = ConfigDict(extra="forbid")
    op: Literal["state"] = "state"
    action: Literal["list_entities", "clear", "stats", "verify"]


CGRMCommand = Annotated[
    Union[AssertCmd, QueryCmd, EvalCmd, StateCmd],
    Field(discriminator="op"),
]

_CMD_ADAPTER = TypeAdapter(CGRMCommand)


def get_command_json_schema() -> dict[str, Any]:
    """Export official JSON Schema for MCP / external tool registries."""
    return _CMD_ADAPTER.json_schema()


# =====================================================================
# 5. SEMANTIC VALIDATOR & SELF-CORRECTION HINTS
# =====================================================================


def _extract_vars(node: ASTExpr) -> list[str]:
    if isinstance(node, VarNode):
        return [node.name]
    if isinstance(node, UnaryNode):
        return _extract_vars(node.a)
    if isinstance(node, BinaryNode):
        return _extract_vars(node.a) + _extract_vars(node.b)
    return []


def _close_matches(token: str, candidates: Iterable[str], n: int = 3) -> list[str]:
    # Lowercase comparison for better recall on Spanish/mixed-case inputs
    cand_list = list(candidates)
    if not cand_list:
        return []
    matches = difflib.get_close_matches(token, cand_list, n=n, cutoff=0.4)
    if not matches:
        lower_map = {c.lower(): c for c in cand_list}
        low_matches = difflib.get_close_matches(token.lower(), list(lower_map.keys()), n=n, cutoff=0.4)
        matches = [lower_map[m] for m in low_matches]
    return matches


def undefined_variable_hint(token: str, scalar_names: Iterable[str], other_names: Iterable[str] = ()) -> str:
    """Suggest declared names for an undefined variable, starting with one that differs only in case."""
    from cgrm.science import CODATA_CONSTANTS

    numeric = [*scalar_names, *CODATA_CONSTANTS]
    same_letters = sorted({n for n in numeric if n.lower() == token.lower()})
    if same_letters:
        options = " or ".join(f"'{n}'" for n in same_letters)
        return f"Variable names are case-sensitive. Did you mean {options}?"
    if token == "i":
        return "'i' is the loop counter only when 'repeat' > 1. Declare it with assert to use it as a variable."
    close = _close_matches(token, [*numeric, *other_names])
    return f"Similar: {close}" if close else "Declare it first with assert."


def _entity_exists(
    token: str,
    known_entities: set[str],
    scalar_vars: set[str],
    resolver: Callable[[str], str | None] | None,
) -> bool:
    from cgrm.science import CODATA_CONSTANTS

    low = token.lower()
    if token in CODATA_CONSTANTS or token in known_entities or low in known_entities:
        return True
    if token in scalar_vars:
        return True
    if resolver is not None and resolver(token) is not None:
        return True
    return False


_UNARY_OPS = frozenset(get_args(UnaryNode.model_fields["op"].annotation))
_BINARY_OPS = frozenset(get_args(BinaryNode.model_fields["op"].annotation))


def validate_command(
    raw_json: str,
    known_entities: set[str],
    known_relations: set[str],
    scalar_vars: set[str] | None = None,
    resolver: Callable[[str], str | None] | None = None,
) -> CGRMCommand | CGRMError:
    scalars = scalar_vars or set()

    try:
        cmd = _CMD_ADAPTER.validate_json(raw_json)
    except ValidationError as exc:
        err = exc.errors()[0]
        loc = ".".join(str(x) for x in err["loc"])
        inp = err.get("input")
        hint = "Use one of the 4 commands: assert, query, eval, or state."
        if loc.endswith(".un.op") and isinstance(inp, str) and inp in _BINARY_OPS:
            hint = f"Operator '{inp}' is binary; change \"t\": \"un\" to \"t\": \"bin\" with fields \"a\" and \"b\"."
        elif loc.endswith(".bin.op") and isinstance(inp, str) and inp in _UNARY_OPS:
            hint = f"Operator '{inp}' is unary; change \"t\": \"bin\" to \"t\": \"un\" with field \"a\"."
        return CGRMError(
            code="ERR_SYNTAX",
            message=f"Invalid field '{loc}': {err['msg']}",
            hint=hint,
        )

    if isinstance(cmd, AssertCmd):
        if (cmd.err is not None or cmd.unit is not None) and isinstance(cmd.o, str):
            return CGRMError(
                code="ERR_DOMAIN",
                message="Fields 'err' and 'unit' are only valid for numeric scalar assertions.",
                hint="Pass a numeric 'o' value when specifying 'err' or 'unit'.",
            )
        if isinstance(cmd.err, list) and (not isinstance(cmd.o, list) or len(cmd.err) != len(cmd.o)):
            return CGRMError(
                code="ERR_DOMAIN",
                message=f"'err' has {len(cmd.err)} values and 'o' has {len(cmd.o) if isinstance(cmd.o, list) else 1}.",
                hint="Give one err for all the values, or a list with one err per value.",
            )

    if isinstance(cmd, QueryCmd):
        wildcards = sum(1 for t in (cmd.s, cmd.r, cmd.o) if t == "?")
        if wildcards == 0:
            return CGRMError(
                code="ERR_DOMAIN",
                message="Query requires at least one '?' wildcard.",
                hint="Replace s, r, or o with '?' to search for the unknown term.",
            )
        if wildcards == 3:
            return CGRMError(
                code="ERR_DOMAIN",
                message="Query cannot have all three terms as '?'.",
                hint="Provide at least one entity or relation, or call state(list_entities).",
            )

        all_entities = known_entities | scalars
        for term in (cmd.s, cmd.o):
            if term != "?" and not _entity_exists(term, known_entities, scalars, resolver):
                close = _close_matches(term, all_entities)
                return CGRMError(
                    code="ERR_UNKNOWN_ENTITY",
                    message=f"Unknown entity '{term}'.",
                    hint=f"Similar in memory: {close}" if close else "Run state(list_entities) or declare it with assert.",
                )

        if cmd.r != "?":
            rel_lower = {r.lower() for r in known_relations}
            if cmd.r not in known_relations and cmd.r.lower() not in rel_lower:
                close = _close_matches(cmd.r, known_relations)
                return CGRMError(
                    code="ERR_UNKNOWN_ENTITY",
                    message=f"Unknown relation '{cmd.r}'.",
                    hint=f"Known relations: {close}" if close else "Use '?' as relation wildcard.",
                )

    elif isinstance(cmd, EvalCmd):
        if (cmd.expr is None) == (cmd.code is None):
            return CGRMError(
                code="ERR_SYNTAX",
                message="Command 'eval' requires exactly one of 'expr' (JSON AST) or 'code' (compact DSL string).",
                hint="Provide either {\"op\":\"eval\",\"expr\":...} or {\"op\":\"eval\",\"code\":\"...\"}.",
            )
        if cmd.expr is not None:
            for var in _extract_vars(cmd.expr):
                if not _entity_exists(var, known_entities, scalars, resolver):
                    return CGRMError(
                        code="ERR_UNKNOWN_ENTITY",
                        message=f"Undefined variable '{var}'.",
                        hint=undefined_variable_hint(var, scalars, known_entities),
                    )

    return cmd
