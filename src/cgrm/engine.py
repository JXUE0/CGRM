"""Transport-agnostic execution engine for CGRM's 4-primitive contract."""
from __future__ import annotations

import math
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Union

import torch
import torch.nn.functional as F

from cgrm import laws
from cgrm.data import START_UNIT_HINT, DataList, Record, fit_curve, fit_polynomial, hypothesis_test, summarize
from cgrm.dsl import (
    DataCallNode,
    DSLStatement,
    DSLSyntaxError,
    FitCurveNode,
    IndexedVarNode,
    IntegrateNode,
    LawNode,
    ListNode,
    MolarMassNode,
    SolveNode,
    parse_dsl_program,
)
from cgrm.dual import DualNumber
from cgrm.model import CGRMCompleteModel, strip_accents
from cgrm.science import (
    CODATA_CONSTANTS,
    GAUSS_LEGENDRE_16,
    ZERO_DIMS,
    Dims,
    DimensionError,
    compute_molar_mass_kg_per_mol,
    dims_add,
    dims_neg,
    dims_scale,
    dims_sqrt,
    dims_sub,
    format_dims,
    molar_mass_note,
    parse_unit,
)
from cgrm.schema import (
    MAX_LIST,
    ASTExpr,
    AssertCmd,
    BinaryNode,
    CGRMCommand,
    CGRMError,
    ConstNode,
    EvalCmd,
    QueryCmd,
    StateCmd,
    UnaryNode,
    VarNode,
    undefined_variable_hint,
    validate_command,
)
from cgrm.spread import DRAFT, Curve
from cgrm.stats import BadStep


class _DomainError(Exception):
    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


class _DimensionError(Exception):
    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass(frozen=True)
class Quantity:
    """Scalar or DualNumber carrying exact 7-base SI dimensions."""

    val: Union[float, DualNumber]
    dims: Dims


@dataclass
class Multivector:
    """Grade-0 + Grade-2 Clifford multivector in float64."""

    scalar: float
    bivector: torch.Tensor
    reversed: bool = False

    def bivector_norm(self) -> float:
        return float(torch.norm(self.bivector).item() / math.sqrt(2.0))

    def to_dict(self) -> dict[str, Any]:
        bnorm = self.bivector_norm()
        angle_deg = math.degrees(math.atan2(bnorm, self.scalar))
        return {
            "scalar": self.scalar,
            "bivector_norm": bnorm,
            "angle_deg": round(angle_deg, 6),
            "reversed": self.reversed,
        }


_NONLINEAR_NOTE = (
    "The formula bends within the err of its inputs, so err_rss comes from recalculating it over their range (normal, "
    "independent errors)"
)
_NONLINEAR_FIELD = "; 'nonlinear' has the mean and the interval that holds 95% of the results"
_HEAVY_NOTE = (
    "WARNING: within the err of its inputs the result can be extreme, as when dividing by nearly zero, so a standard "
    "deviation means little; err_rss is half of the interval that holds 68% of the results"
)
_UNCHECKED_NOTE = "This calculation is too long to check its err_rss, which is first-order and can be wrong if the formula bends"
_NO_ERR_HINT = "Declare the inputs without err to get the value alone, or give smaller errs."
_CLOSE_CALL_NOTE = "WARNING: the numbers compared differ by less than twice their err, so the measurements do not settle this comparison"

# solve(): stop when the Newton step is this small relative to x.
_SOLVE_REL_TOL = 1e-13
_SOLVE_STALL_TOL = 6e-8
_SOLVE_MAX_ITERATIONS = 256

# integrate(): starting panels, how closely a panel must match its halves, and the refinement limit.
_INTEGRATE_PANELS = 8
_INTEGRATE_PANEL_TOL = 1e-11
_INTEGRATE_TOTAL_TOL = 1e-9
_INTEGRATE_MAX_SPLITS = 512
_INTEGRATE_UNSEEN_TOL = 1e-7
_ZERO_INTEGRAND_NOTE = (
    "WARNING: the integrand is 0 at every point where it was evaluated; if it has a narrow peak, split the integral around it"
)


def _unseen_points(
    f: Callable[[float], float], lower: float, upper: float, panels: list[tuple[float, float]], size: float
) -> list[float]:
    """Where to split an integral that missed something next to its ends or to 0, as exp(-x**2) up to 1e6 does.

    The polynomial that a panel integrates is compared with the integrand at points closer and closer to each place.
    ``size`` is the integral of the magnitude.
    """
    width = abs(upper - lower)
    low, high = min(lower, upper), max(lower, upper)
    places = [(low, 1.0), (high, -1.0)] + ([(0.0, 1.0), (0.0, -1.0)] if low < 0.0 < high else [])
    known: dict[tuple[float, float], list[float]] = {}
    out: list[float] = []
    for place, side in places:
        near = [width * 10.0**-k for k in range(1, 14)]
        found = False
        for distance in near[3:]:
            at = place + side * distance
            held = next(((lo, hi) for lo, hi in panels if min(lo, hi) < at < max(lo, hi)), None)
            if held is None or abs(held[1] - held[0]) < 100.0 * distance:
                continue
            mid, half = 0.5 * (held[0] + held[1]), 0.5 * (held[1] - held[0])
            if held not in known:
                known[held] = [f(mid + half * x) for x, _ in GAUSS_LEGENDRE_16]
            t = (at - mid) / half
            weights = [w / (t - x) if t != x else math.inf for w, (x, _) in zip(_barycentric(), GAUSS_LEGENDRE_16)]
            expected = sum(w * y for w, y in zip(weights, known[held])) / sum(weights)
            miss = abs(f(at) - expected) * distance
            if miss > _INTEGRATE_UNSEEN_TOL * size and math.isfinite(miss):
                found = True
        if found:
            out += [p for p in (place, *(place + side * distance for distance in near)) if low <= p <= high]
    return out


def _plain(exc: Exception) -> str:
    """The message of an error, in the words of the engine for those that Python raises by itself."""
    if isinstance(exc, OverflowError) and not str(exc).startswith(("Dual", "Float64", "Rotor")):
        return "The result is too large for float64."
    return str(exc)


# Code that works with bits, where ^ is surely meant as XOR.
_OTHER_BITWISE = re.compile(r"[&|~]|0[xX]|rotr32|add_mod32|bit_")
_POWER_HINT = "^ is bitwise XOR. Write ** for a power, as in x**2."
_XOR_NOTE = "WARNING: ^ is bitwise XOR here, so 3^2 is 1. Write ** for a power"


@lru_cache(maxsize=1)
def _barycentric() -> list[float]:
    """Weights of the polynomial through the points of a panel."""
    nodes = [x for x, _ in GAUSS_LEGENDRE_16]
    return [1.0 / math.prod(x - other for other in nodes if other != x) for x in nodes]

# Functions of one dimensionless number, computed by DualNumber with or without uncertainty.
_DUAL_FUNCS = frozenset({
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "gamma", "erf", "erfc",
})
_ANGLE_FUNCS = frozenset({"asin", "acos", "atan", "atan2"})

EvalValue = Union[float, bool, DualNumber, Quantity, torch.Tensor, Multivector, DataList, Record]

# Operators that work on a list value by value.
_LISTWISE_UNARY = _DUAL_FUNCS | {"neg", "abs", "inv", "sqrt", "sin", "cos", "tan", "exp", "log", "log10"}
_LISTWISE_BINARY = frozenset({"add", "sub", "mul", "div", "pow", "atan2"})


def _unwrap_qty(v: EvalValue) -> tuple[EvalValue, Dims]:
    if isinstance(v, Quantity):
        return v.val, v.dims
    return v, ZERO_DIMS


def _wrap_qty(v: Union[float, DualNumber], dims: Dims) -> Union[float, DualNumber, Quantity]:
    return Quantity(v, dims) if dims != ZERO_DIMS else v


def _unit_label(node: Any, dims: Dims) -> str | None:
    """Unit to report for a result; an inverse trigonometric function returns radians."""
    if dims != ZERO_DIMS:
        return format_dims(dims)
    angle = isinstance(node, (UnaryNode, BinaryNode)) and node.op in _ANGLE_FUNCS or laws.gives_angle(node)
    return "rad" if angle else None


def _err_response(err: CGRMError) -> dict[str, Any]:
    return {"ok": False, "code": err.code, "error": err.to_llm_str()}


class CGRMEngine:
    """Stateless command dispatcher over a stateful CGRMCompleteModel."""

    def __init__(self, model: CGRMCompleteModel):
        self.model = model
        self._notes: list[str] = []  # what the results of the current eval assume
        self._drafts = 0  # above zero while solve() or integrate() try values that no result keeps

    def _note(self, text: str) -> None:
        if text not in self._notes:
            self._notes.append(text)

    def _resolve_entity(self, name: str) -> str | None:
        """Resolve a concept (case-insensitive) or, failing that, a numeric variable (case-sensitive)."""
        rw = self.model.resolve_word(name)
        if rw is not None:
            return rw
        low = re.sub(r"\s+", " ", unicodedata.normalize("NFC", name).strip().lower())
        if low in self.model.axioms_index:
            return low
        low_no = strip_accents(low)
        for k in self.model.axioms_index:
            if strip_accents(k) == low_no:
                return k
        return self.model._resolve_scalar_key(name) or self.model.resolve_list_key(name)

    def _canonical_relation(self, rel: str) -> str:
        if rel in self.model.rotors:
            return rel
        rel_low = rel.lower()
        for known in self.model.known_relations():
            if known.lower() == rel_low:
                return known
        return rel

    def execute_json(self, raw_json: str) -> dict[str, Any]:
        try:
            return self._execute_json(raw_json)
        except RecursionError:  # the caller's own stack was already deep
            return _err_response(
                CGRMError(
                    code="ERR_SYNTAX",
                    message="Expression nesting limit exceeded.",
                    hint="Split it into several commands or into assignments separated by ';'.",
                )
            )

    def _execute_json(self, raw_json: str) -> dict[str, Any]:
        known_entities = set(self.model.vault.keys()) | set(self.model.axioms_index.keys())
        scalar_vars = set(self.model.scalar_store.keys()) | set(self.model.list_store.keys())
        known_rels = self.model.known_relations()

        parsed = validate_command(
            raw_json,
            known_entities=known_entities,
            known_relations=known_rels,
            scalar_vars=scalar_vars,
            resolver=self._resolve_entity,
        )
        if isinstance(parsed, CGRMError):
            return _err_response(parsed)
        return self.execute(parsed)

    def execute(self, cmd: CGRMCommand) -> dict[str, Any]:
        if isinstance(cmd, AssertCmd):
            return self._exec_assert(cmd)
        if isinstance(cmd, QueryCmd):
            return self._exec_query(cmd)
        if isinstance(cmd, EvalCmd):
            return self._exec_eval(cmd)
        if isinstance(cmd, StateCmd):
            return self._exec_state(cmd)
        return _err_response(
            CGRMError(code="ERR_INVALID_OP", message=f"Unsupported command: {type(cmd).__name__}")
        )

    # -----------------------------------------------------------------
    # 1. ASSERT
    # -----------------------------------------------------------------
    def _exec_assert(self, cmd: AssertCmd) -> dict[str, Any]:
        if isinstance(cmd.o, (float, list)):
            store = self.model.assert_list if isinstance(cmd.o, list) else self.model.assert_scalar
            res = store(cmd.s, cmd.r, cmd.o, err=cmd.err, unit=cmd.unit)
            if not res["ok"]:
                return _err_response(
                    CGRMError(code=res["code"], message=res["message"], hint=res.get("hint"))
                )
            return res

        rel = self._canonical_relation(cmd.r)
        res = self.model.assert_relation_64(cmd.s, rel, cmd.o, w=cmd.w)
        if not res["ok"]:
            return _err_response(
                CGRMError(code=res["code"], message=res["message"], hint=res.get("hint"))
            )
        return res

    # -----------------------------------------------------------------
    # 2. QUERY (1-wildcard and 2-wildcard)
    # -----------------------------------------------------------------
    @torch.no_grad()
    def _exec_query(self, cmd: QueryCmd) -> dict[str, Any]:
        t0 = time.perf_counter()
        s = "?" if cmd.s == "?" else (self._resolve_entity(cmd.s) or cmd.s.lower())
        scalar_key = None if cmd.s == "?" else self.model._resolve_scalar_key(cmd.s)
        r = "?" if cmd.r == "?" else self._canonical_relation(cmd.r)
        o = "?" if cmd.o == "?" else (self._resolve_entity(cmd.o) or cmd.o.lower())

        candidates: list[dict[str, Any]] = []
        seen: set[tuple[str, str, Any]] = set()

        def _add(ms: str, mr: str, mo: Any, score: float, source: str) -> None:
            key = (ms, mr, mo)
            if key not in seen:
                seen.add(key)
                candidates.append(
                    {"s": ms, "r": mr, "o": mo, "score": round(float(score), 6), "source": source}
                )

        # A) Scalar store matches
        for sc_ent, (sc_rel, sc_val) in self.model.scalar_store.items():
            if (s == "?" or scalar_key == sc_ent) and (r == "?" or r.lower() == sc_rel.lower()) and o == "?":
                _add(sc_ent, sc_rel, sc_val, 1.0, "scalar")

        list_key = None if cmd.s == "?" else self.model.resolve_list_key(cmd.s)
        for name, (rel, points, _) in self.model.list_store.items():
            if (s == "?" or list_key == name) and (r == "?" or r.lower() == rel.lower()) and o == "?":
                _add(name, rel, f"list of {len(points)} values", 1.0, "list")

        # B) Exact axioms_index matches
        if s != "?":
            for ax_r, ax_o in self.model.axioms_index.get(s, []):
                if (r == "?" or ax_r.lower() == r.lower()) and (o == "?" or ax_o == o):
                    _add(s, ax_r, ax_o, 1.0, "axiom")
        else:
            for ax_s, edges in self.model.axioms_index.items():
                for ax_r, ax_o in edges:
                    if (r == "?" or ax_r.lower() == r.lower()) and (o == "?" or ax_o == o):
                        _add(ax_s, ax_r, ax_o, 1.0, "axiom")

        # C) Sherman-Morrison float64 recall (when s & r known, o == "?")
        if s != "?" and r != "?" and o == "?":
            for word, sim in self.model.recall_64(s, r, top_k=cmd.top_k):
                _add(s, r, word, sim, "sherman_morrison")

        # D) Clifford rotor projections in float64 (single-wildcard geometric fallback)
        wildcards = sum(1 for t in (s, r, o) if t == "?")
        if wildcards == 1:
            if o == "?" and r in self.model.rotors and self.model.vec(s) is not None:
                u = self.model.vec(s).to(dtype=torch.float64)
                R = self.model.rotors[r].to(dtype=torch.float64)
                for word, sim in self.model._decode_vec_64(R @ u, exclude={s}, top_k=cmd.top_k):
                    _add(s, r, word, sim, "rotor")
            elif s == "?" and r in self.model.rotors and self.model.vec(o) is not None:
                v = self.model.vec(o).to(dtype=torch.float64)
                R_inv = self.model.rotors[r].to(dtype=torch.float64).T
                for word, sim in self.model._decode_vec_64(R_inv @ v, exclude={o}, top_k=cmd.top_k):
                    _add(word, r, o, sim, "rotor")
            elif r == "?" and self.model.vec(s) is not None and self.model.vec(o) is not None:
                u = self.model.vec(s).to(dtype=torch.float64)
                v = self.model.vec(o).to(dtype=torch.float64)
                for rot_name, R_mat in self.model.rotors.items():
                    sim = float((F.normalize(R_mat.to(dtype=torch.float64) @ u, dim=0) @ F.normalize(v, dim=0)).item())
                    if sim > 0.35:
                        _add(s, rot_name, o, sim, "rotor")

        candidates.sort(key=lambda item: item["score"], reverse=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "query": [s, r, o],
            "matches": candidates[: cmd.top_k],
            "latency_ms": round(dt_ms, 4),
        }

    # -----------------------------------------------------------------
    # 3. EVAL (Exact float64 Scalar / Logical / Clifford AST)
    # -----------------------------------------------------------------
    def _merged_sigmas(self) -> dict[str, float]:
        sigmas = {k: c.err for k, c in CODATA_CONSTANTS.items() if c.err > 0.0}
        sigmas.update(self.model.scalar_err_store)
        sigmas.update(self.model.retired_err_store)
        sigmas.update(self.model.source_err_store)
        return sigmas

    def _uncertainty(self, value: DualNumber, extra: dict[str, float] | None = None, points: int = 0) -> dict[str, Any]:
        """What ``propagate_uncertainty`` gives, with notes on how far its err can be trusted.

        ``points`` is the length of the list that the value belongs to, if any.
        """
        try:
            prop = value.propagate_uncertainty({**self._merged_sigmas(), **(extra or {})}, max(points, 1))
        except ValueError as exc:
            message = str(exc)
            raise _DomainError(f"{message[0].upper()}{message[1:]}.", hint=_NO_ERR_HINT) from exc
        if prop.pop("unchecked", False):
            self._note(_UNCHECKED_NOTE)
        found = prop.pop("spread", None)
        if found is not None:
            self._note(_HEAVY_NOTE if found.heavy else _NONLINEAR_NOTE + ("" if points else _NONLINEAR_FIELD))
            if found.undefined >= 0.001:
                self._note(
                    f"WARNING: the formula has no result for {100.0 * found.undefined:.2g}% of the range that the err of its "
                    "inputs covers; err_rss leaves that part out"
                )
        return prop

    def _bind(
        self, name: str, raw: Union[float, DualNumber, DataList, Record], dims: Dims, err: float | None = None
    ) -> dict[str, Any]:
        """Store an evaluated result, keeping what it depends on so later expressions stay correlated."""
        if isinstance(raw, DataList):
            return self.model.bind_list(name, raw.items, raw.dims)
        if isinstance(raw, Record):
            return self.model.bind_record(name, raw.fields, raw.sources)
        if isinstance(raw, DualNumber):
            bound = raw if raw.uncertain else None
            return self.model.assert_scalar(name, "bound", raw.val, err=err, dims_override=dims, bound=bound)
        return self.model.assert_scalar(name, "bound", float(raw), dims_override=dims)

    def _quantity_json(self, value: Union[float, DualNumber], dims: Dims, sources: dict[str, float]) -> Any:
        """A bare number, or its value with the unit and the uncertainty it has."""
        out: dict[str, Any] = {"value": value.val if isinstance(value, DualNumber) else value}
        if isinstance(value, DualNumber):
            prop = self._uncertainty(value, sources)
            out["err_rss"] = prop["err_rss"]
            if "nonlinear" in prop:
                out["nonlinear"] = prop["nonlinear"]
        if dims != ZERO_DIMS:
            out["unit"] = format_dims(dims)
        return out if len(out) > 1 else out["value"]

    def _data_json(self, val: Union[DataList, Record]) -> dict[str, Any]:
        if isinstance(val, Record):
            fields = {name: self._quantity_json(v, dims, val.sources) for name, v, dims in val.fields}
            return {"kind": val.kind, **fields}
        out: dict[str, Any] = {"kind": "list", "n": len(val.items), "value": val.values}
        if any(p.uncertain for p in val.items):
            errs: list[float] = []
            for i, p in enumerate(val.items):
                try:
                    errs.append(self._uncertainty(p, points=len(val.items))["err_rss"])
                except _DomainError as exc:
                    raise _DomainError(f"{exc.message} (value {i} of the list)", hint=exc.hint) from exc
            out["err_rss"] = errs
        if val.dims != ZERO_DIMS:
            out["unit"] = format_dims(val.dims)
        return out

    def _exec_eval(self, cmd: EvalCmd) -> dict[str, Any]:
        self._notes = []
        try:
            res = self._run_eval(cmd)
        except _DomainError as exc:  # the value exists, but it has no useful err
            return _err_response(CGRMError(code="ERR_DOMAIN", message=exc.message, hint=exc.hint))
        if res["ok"] and self._notes:
            res["notes"] = self._notes
        return res

    @torch.no_grad()
    def _run_eval(self, cmd: EvalCmd) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace_log: list[dict[str, Any]] | None = [] if cmd.trace else None
        if cmd.code is not None:
            return self._exec_eval_dsl(cmd, t0, trace_log)
        assert cmd.expr is not None
        try:
            val = self._eval_node(cmd.expr, prefer_vector=False, trace_log=trace_log)
        except _DimensionError as exc:
            return _err_response(CGRMError(code="ERR_DIMENSION_MISMATCH", message=exc.message, hint=exc.hint))
        except DimensionError as exc:
            return _err_response(CGRMError(code="ERR_DIMENSION_MISMATCH", message=str(exc)))
        except _DomainError as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=exc.message, hint=exc.hint))
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=_plain(exc)))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        extra: dict[str, Any] = {"trace": trace_log} if trace_log is not None else {}
        val, out_dims = _unwrap_qty(val)
        unit = _unit_label(cmd.expr, out_dims)
        if unit is not None:
            extra["unit"] = unit

        if isinstance(val, DataList):
            unit = _unit_label(cmd.expr, val.dims)
            if unit is not None:
                extra["unit"] = unit
        if isinstance(val, (DataList, Record)):
            if cmd.bind is not None:
                bound_res = self._bind(cmd.bind, val, ZERO_DIMS)
                if not bound_res["ok"]:
                    return _err_response(
                        CGRMError(code=bound_res["code"], message=bound_res["message"], hint=bound_res.get("hint"))
                    )
                extra["bound"] = bound_res["entity"]
            return {"ok": True, **self._data_json(val), **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(val, bool):
            if cmd.bind is not None:
                return _err_response(
                    CGRMError(
                        code="ERR_DOMAIN",
                        message="Field 'bind' only supports scalar or dual evaluation results.",
                        hint="Omit 'bind' when evaluating booleans, vectors, or multivectors.",
                    )
                )
            return {"ok": True, "kind": "bool", "value": val, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(val, DualNumber):
            prop = self._uncertainty(val)
            if cmd.bind is not None:
                bound_res = self._bind(cmd.bind, val, out_dims, prop["err_rss"])
                if not bound_res["ok"]:
                    return _err_response(
                        CGRMError(code=bound_res["code"], message=bound_res["message"], hint=bound_res.get("hint"))
                    )
                extra["bound"] = bound_res["entity"]
            return {"ok": True, "kind": "dual", **prop, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(val, float):
            if not math.isfinite(val):
                return _err_response(
                    CGRMError(code="ERR_DOMAIN", message="Evaluation produced a non-finite float64 result.")
                )
            if cmd.bind is not None:
                bound_res = self._bind(cmd.bind, val, out_dims)
                if not bound_res["ok"]:
                    return _err_response(
                        CGRMError(code=bound_res["code"], message=bound_res["message"], hint=bound_res.get("hint"))
                    )
                extra["bound"] = bound_res["entity"]
            out_scalar: dict[str, Any] = {"ok": True, "kind": "scalar", "value": val, **extra, "latency_ms": round(dt_ms, 4)}
            if (
                (isinstance(cmd.expr, UnaryNode) and cmd.expr.op == "bit_not")
                or (isinstance(cmd.expr, BinaryNode) and cmd.expr.op in ("bit_xor", "bit_and", "bit_or", "rotr32", "add_mod32"))
            ):
                out_scalar["hex"] = f"0x{int(val) & 0xFFFFFFFF:08x}"
            return out_scalar
        if cmd.bind is not None:
            return _err_response(
                CGRMError(
                    code="ERR_DOMAIN",
                    message="Field 'bind' only supports scalar or dual evaluation results.",
                    hint="Omit 'bind' when evaluating booleans, vectors, or multivectors.",
                )
            )
        if isinstance(val, Multivector):
            mv_dict = val.to_dict()
            if not (
                math.isfinite(mv_dict["scalar"])
                and math.isfinite(mv_dict["bivector_norm"])
                and math.isfinite(mv_dict["angle_deg"])
            ):
                return _err_response(
                    CGRMError(code="ERR_DOMAIN", message="Evaluation produced a non-finite multivector result.")
                )
            return {"ok": True, "kind": "multivector", "value": mv_dict, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(val, torch.Tensor):
            if not bool(torch.isfinite(val).all().item()):
                return _err_response(
                    CGRMError(code="ERR_DOMAIN", message="Evaluation produced a non-finite vector result.")
                )
            norm = float(torch.norm(val).item())
            if not math.isfinite(norm):
                return _err_response(
                    CGRMError(code="ERR_DOMAIN", message="Vector norm overflowed float64.")
                )
            top = [
                {"entity": w, "similarity": round(sim, 6)}
                for w, sim in self.model._decode_vec_64(val, top_k=3)
            ]
            return {
                "ok": True,
                "kind": "vector",
                "value": {"norm": round(norm, 6), "top_k": top},
                **extra,
                "latency_ms": round(dt_ms, 4),
            }
        return _err_response(CGRMError(code="ERR_DOMAIN", message="Unexpected evaluation result type."))

    def _exec_eval_dsl(
        self,
        cmd: EvalCmd,
        t0: float,
        trace_log: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        assert cmd.code is not None
        try:
            stmts = parse_dsl_program(cmd.code)
        except DSLSyntaxError as exc:
            return _err_response(
                CGRMError(
                    code="ERR_SYNTAX",
                    message=f"DSL syntax error: {exc}",
                    hint="Use infix math/bitwise syntax (**, *, /, +, -, &, ^, |, ~, rotr32, add_mod32, sqrt, sin, cos, exp, log) with ';' or newlines.",
                )
            )

        if "^" in cmd.code and not _OTHER_BITWISE.search(cmd.code):
            self._note(_XOR_NOTE)
        if cmd.bind is not None:  # the last value gets this name too
            last = stmts[-1]
            if last.target is None:
                stmts[-1] = DSLStatement(target=cmd.bind, expr=last.expr)
            elif last.target != cmd.bind:
                stmts.append(DSLStatement(target=cmd.bind, expr=VarNode.model_construct(t="var", name=last.target)))

        last_val: EvalValue = 0.0
        last_expr: Any = None
        bound_summary: dict[str, Any] = {}
        try:
            for iter_idx in range(cmd.repeat):
                loop_vars: dict[str, EvalValue] = {"i": float(iter_idx)} if cmd.repeat > 1 else {}
                for stmt in stmts:
                    val = self._eval_node(stmt.expr, prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars)
                    last_val = val
                    last_expr = stmt.expr
                    if stmt.target is not None:
                        raw_v, v_dims = _unwrap_qty(val)
                        unit = _unit_label(stmt.expr, raw_v.dims if isinstance(raw_v, DataList) else v_dims)
                        if isinstance(raw_v, (DataList, Record)):
                            bres = self._bind(stmt.target, raw_v, v_dims)
                            if not bres["ok"]:
                                raise _DomainError(bres["message"], hint=bres.get("hint"))
                            if isinstance(raw_v, Record):
                                for name, v, dims in raw_v.fields:
                                    bound_summary[bres["parts"][name]] = self._quantity_json(v, dims, raw_v.sources)
                            else:
                                bound_summary[stmt.target] = {"n": len(raw_v.items)}
                                if unit is not None:
                                    bound_summary[stmt.target]["unit"] = unit
                        elif isinstance(raw_v, DualNumber):
                            # Only the last pass of a loop is reported, so only that one needs the full err.
                            last_pass = iter_idx == cmd.repeat - 1
                            sigmas = self._merged_sigmas()
                            prop = self._uncertainty(raw_v) if last_pass else {
                                "value": raw_v.val, "err_rss": raw_v.first_order(sigmas)
                            }
                            bres = self._bind(stmt.target, raw_v, v_dims, prop["err_rss"])
                            if not bres["ok"]:
                                raise _DomainError(bres["message"], hint=bres.get("hint"))
                            entry: dict[str, Any] = {"value": prop["value"], "err_rss": prop["err_rss"]}
                            if "nonlinear" in prop:
                                entry["nonlinear"] = prop["nonlinear"]
                            if unit is not None:
                                entry["unit"] = unit
                            bound_summary[stmt.target] = entry
                        elif self._is_scalar(raw_v):
                            fval = float(raw_v)
                            bres = self._bind(stmt.target, fval, v_dims)
                            if not bres["ok"]:
                                raise _DomainError(bres["message"], hint=bres.get("hint"))
                            if self._is_bitwise_expr(stmt.expr):
                                bound_summary[stmt.target] = f"0x{int(fval) & 0xFFFFFFFF:08x}"
                            elif unit is not None:
                                bound_summary[stmt.target] = {"value": fval, "unit": unit}
                            else:
                                bound_summary[stmt.target] = fval
                        else:
                            raise _DomainError(f"Cannot bind non-scalar result to '{stmt.target}' in DSL.")
        except _DimensionError as exc:
            return _err_response(CGRMError(code="ERR_DIMENSION_MISMATCH", message=exc.message, hint=exc.hint))
        except DimensionError as exc:
            return _err_response(CGRMError(code="ERR_DIMENSION_MISMATCH", message=str(exc)))
        except _DomainError as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=exc.message, hint=exc.hint))
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=_plain(exc)))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        extra: dict[str, Any] = {}
        if trace_log is not None:
            extra["trace"] = trace_log
        if cmd.repeat > 1:
            extra["iterations"] = cmd.repeat
        if bound_summary:
            extra["bound_vars"] = bound_summary

        last_raw, last_dims = (last_val, last_val.dims) if isinstance(last_val, DataList) else _unwrap_qty(last_val)
        unit = _unit_label(last_expr, last_dims)
        if unit is not None:
            extra["unit"] = unit

        if isinstance(last_raw, Record) and stmts[-1].target is not None:
            # Its fields are in bound_vars, under the names that later expressions use.
            return {"ok": True, "kind": last_raw.kind, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(last_raw, DataList) and stmts[-1].target is not None:
            size = {"n": len(last_raw.items), "min": min(last_raw.values), "max": max(last_raw.values)}
            return {"ok": True, "kind": "list", **size, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(last_raw, (DataList, Record)):
            return {"ok": True, **self._data_json(last_raw), **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(last_raw, DualNumber):
            prop = self._uncertainty(last_raw)
            return {"ok": True, "kind": "dual", **prop, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(last_raw, bool):
            return {"ok": True, "kind": "bool", "value": last_raw, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(last_raw, float):
            out: dict[str, Any] = {"ok": True, "kind": "scalar", "value": last_raw, **extra, "latency_ms": round(dt_ms, 4)}
            if last_expr is not None and self._is_bitwise_expr(last_expr):
                out["hex"] = f"0x{int(last_raw) & 0xFFFFFFFF:08x}"
            return out
        return _err_response(CGRMError(code="ERR_DOMAIN", message="Unexpected DSL evaluation result type."))

    @staticmethod
    def _is_bitwise_expr(node: Any) -> bool:
        return (
            (isinstance(node, UnaryNode) and node.op == "bit_not")
            or (isinstance(node, BinaryNode) and node.op in ("bit_xor", "bit_and", "bit_or", "rotr32", "add_mod32"))
        )

    def _lookup_var(self, name: str, prefer_vector: bool, loop_vars: dict[str, EvalValue] | None = None) -> EvalValue:
        if not prefer_vector and loop_vars is not None and name in loop_vars:
            return loop_vars[name]
        if prefer_vector:
            v = self.model.vec(name)
            if v is not None:
                return v.to(dtype=torch.float64)
            if self.model.resolve_list_key(name) is not None:
                raise _DomainError(f"'{name}' is a list of data, not a concept.", hint="For lists write sum(x*y).")
            raise _DomainError(
                f"Variable '{name}' is a scalar, not a Clifford vector in vault.",
                hint="Use an entity present in vault for dot/wedge/geo.",
            )

        key = self.model._resolve_scalar_key(name)
        if key is not None:
            inner: Union[float, DualNumber] = float(self.model.scalar_store[key][1])
            if key in self.model.scalar_bound_store:
                inner = self.model.scalar_bound_store[key]
            elif key in self.model.scalar_err_store:
                inner = DualNumber.variable(key, inner)
            return _wrap_qty(inner, self.model.scalar_dims_store.get(key, ZERO_DIMS))
        list_key = self.model.resolve_list_key(name)
        if list_key is not None:
            _, points, dims = self.model.list_store[list_key]
            return DataList(points, dims)
        if name in self.model.record_store:
            parts = ", ".join(self.model.record_store[name])
            raise _DomainError(f"'{name}' has several results.", hint=f"Use one of: {parts}.")
        if name in CODATA_CONSTANTS:
            c = CODATA_CONSTANTS[name]
            inner_c: Union[float, DualNumber] = DualNumber.variable(name, c.value) if c.err > 0.0 else c.value
            return _wrap_qty(inner_c, c.dims)
        # A number declared as 'M' must not silently turn into the concept vector 'm'.
        case_clash = any(k.lower() == name.lower() for k in self.model.scalar_store)
        v = None if case_clash else self.model.vec(name)
        if v is not None:
            return v.to(dtype=torch.float64)
        raise _DomainError(
            f"Variable '{name}' is not defined.", hint=undefined_variable_hint(name, self.model.scalar_store)
        )

    @staticmethod
    def _is_scalar(val: EvalValue) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool)

    @staticmethod
    def _is_scalar_or_dual(val: EvalValue) -> bool:
        return isinstance(val, DualNumber) or (isinstance(val, (int, float)) and not isinstance(val, bool))

    @staticmethod
    def _to_u32(val: EvalValue, op: str) -> int:
        if not (isinstance(val, (int, float)) and not isinstance(val, bool)):
            raise _DomainError(
                f"Bitwise operator '{op}' requires an unsigned 32-bit integer operand.",
                hint=_POWER_HINT if op == "bit_xor" else None,
            )
        fv = float(val)
        if not math.isfinite(fv) or fv != math.trunc(fv) or fv < 0 or fv > 0xFFFFFFFF:
            raise _DomainError(
                f"Bitwise operator '{op}' requires an integer in [0, 4294967295], got {val}.",
                hint=_POWER_HINT if op == "bit_xor" else "Pass exact unsigned 32-bit integers (0..4294967295).",
            )
        return int(fv)

    @staticmethod
    def _format_expr(node: ASTExpr) -> str:
        if isinstance(node, ConstNode):
            return f"{node.v:g}"
        if isinstance(node, VarNode):
            return node.name
        if isinstance(node, UnaryNode):
            return f"{node.op}({CGRMEngine._format_expr(node.a)})"
        if isinstance(node, BinaryNode):
            sym = {
                "add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "^",
                "and": "and", "or": "or", "eq": "==", "lt": "<", "gt": ">",
            }.get(node.op)
            if sym:
                return f"({CGRMEngine._format_expr(node.a)} {sym} {CGRMEngine._format_expr(node.b)})"
            return f"{node.op}({CGRMEngine._format_expr(node.a)}, {CGRMEngine._format_expr(node.b)})"
        return "?"

    def _record_trace(
        self,
        trace_log: list[dict[str, Any]] | None,
        op: str,
        node: ASTExpr,
        result: EvalValue,
        path: str,
    ) -> None:
        if trace_log is None:
            return
        raw_res, res_dims = _unwrap_qty(result)
        if isinstance(raw_res, DualNumber):
            val_repr: Any = {"value": raw_res.val, "partials": {k: g for k, g in sorted(raw_res.partials.items()) if "[" not in k}}
            try:
                val_repr["err_rss"] = raw_res.propagate_uncertainty(self._merged_sigmas())["err_rss"]
            except ValueError:
                val_repr["err_rss"] = None  # a step without a useful err can still lead to a result with one
        elif isinstance(raw_res, Multivector):
            val_repr = raw_res.to_dict()
        elif isinstance(raw_res, DataList):
            val_repr = {"n": len(raw_res.items)}
        elif isinstance(raw_res, torch.Tensor):
            val_repr = {"vector_norm": round(float(torch.norm(raw_res).item()), 6)}
        else:
            val_repr = raw_res
        entry: dict[str, Any] = {
            "step": len(trace_log) + 1,
            "op": op,
            "expr": self._format_expr(node),
            "result": val_repr,
            "path": path,
        }
        if res_dims != ZERO_DIMS:
            entry["unit"] = format_dims(res_dims)
        trace_log.append(entry)

    def _eval_node(
        self,
        node: Any,
        prefer_vector: bool = False,
        trace_log: list[dict[str, Any]] | None = None,
        loop_vars: dict[str, EvalValue] | None = None,
    ) -> EvalValue:
        if isinstance(node, ConstNode):
            return float(node.v)
        if isinstance(node, MolarMassNode):
            mass_si = compute_molar_mass_kg_per_mol(node.formula)
            if note := molar_mass_note(node.formula):
                self._note(note)
            return Quantity(mass_si, (0, 1, 0, 0, 0, -1, 0))
        if isinstance(node, SolveNode):
            return self._eval_solve(node, loop_vars=loop_vars)
        if isinstance(node, IntegrateNode):
            return self._eval_integrate(node, loop_vars=loop_vars)
        if isinstance(node, ListNode):
            return self._eval_list(node, trace_log, loop_vars)
        if isinstance(node, DataCallNode):
            return self._eval_data_call(node, trace_log, loop_vars)
        if isinstance(node, FitCurveNode):
            return self._eval_fit_curve(node, loop_vars)
        if isinstance(node, LawNode):
            try:
                return self._eval_law(node, trace_log, loop_vars)
            except laws.LawError as exc:
                raise _DomainError(exc.message, hint=exc.hint) from exc
        if isinstance(node, IndexedVarNode):
            idx_raw, idx_dims = _unwrap_qty(self._eval_node(node.index, prefer_vector=False, trace_log=None, loop_vars=loop_vars))
            if idx_dims != ZERO_DIMS or not self._is_scalar(idx_raw) or float(idx_raw) != math.trunc(float(idx_raw)) or float(idx_raw) < 0:
                raise _DomainError(f"Index for '{node.base}[...]' must be a dimensionless non-negative integer, got {idx_raw}.")
            list_key = self.model.resolve_list_key(node.base)
            if list_key is not None:
                _, points, dims = self.model.list_store[list_key]
                if int(idx_raw) >= len(points):
                    raise _DomainError(f"'{node.base}' has {len(points)} values, numbered from 0; got index {int(idx_raw)}.")
                point = points[int(idx_raw)]
                return _wrap_qty(point if point.uncertain else point.val, dims)
            target_name = f"{node.base}{int(idx_raw)}"
            res = self._lookup_var(target_name, prefer_vector=prefer_vector, loop_vars=None)
            raw_r, _ = _unwrap_qty(res)
            path = "dual_cl001" if isinstance(raw_r, DualNumber) else ("clifford_cl128" if isinstance(raw_r, torch.Tensor) else "scalar_f64")
            self._record_trace(trace_log, "var", VarNode.model_construct(t="var", name=target_name), res, path)
            return res
        if isinstance(node, VarNode):
            res = self._lookup_var(node.name, prefer_vector=prefer_vector, loop_vars=loop_vars)
            raw_r, _ = _unwrap_qty(res)
            path = "dual_cl001" if isinstance(raw_r, DualNumber) else ("clifford_cl128" if isinstance(raw_r, torch.Tensor) else "scalar_f64")
            self._record_trace(trace_log, "var", node, res, path)
            return res
        if isinstance(node, UnaryNode):
            return self._eval_unary(node, prefer_vector=prefer_vector, trace_log=trace_log, loop_vars=loop_vars)
        if isinstance(node, BinaryNode):
            return self._eval_binary(node, prefer_vector=prefer_vector, trace_log=trace_log, loop_vars=loop_vars)
        raise _DomainError(f"Unsupported AST node: {type(node).__name__}")

    @staticmethod
    def _reject_record(*operands: EvalValue) -> None:
        if any(isinstance(x, Record) for x in operands):
            raise _DomainError(
                "A fit or a test has several results.",
                hint="Assign it and use the one you need: f = fit_line(x, y); f_slope.",
            )

    # --- Lists of data -------------------------------------------------------------------

    def _number(self, val: EvalValue, what: str) -> tuple[DualNumber, Dims]:
        raw, dims = _unwrap_qty(val)
        if not self._is_scalar_or_dual(raw):
            raise _DomainError(f"{what} must be a number.")
        return DualNumber.lift(raw), dims

    def _eval_list(
        self, node: ListNode, trace_log: list[dict[str, Any]] | None, loop_vars: dict[str, EvalValue] | None
    ) -> DataList:
        points: list[DualNumber] = []
        unit = ZERO_DIMS
        for i, item in enumerate(node.items):
            point, dims = self._number(
                self._eval_node(item, prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars), f"Value {i} of the list"
            )
            if i > 0 and dims != unit:
                raise _DimensionError(
                    f"The values of a list must have the same unit: value 0 is [{format_dims(unit)}] "
                    f"and value {i} is [{format_dims(dims)}]."
                )
            unit = dims
            points.append(point)
        return DataList(points, unit)

    def _listwise(self, op: str, operands: list[EvalValue]) -> DataList:
        """Apply an operator value by value. A single number goes with every value of a list."""
        lists = [x for x in operands if isinstance(x, DataList)]
        n = len(lists[0].items)
        if any(len(x.items) != n for x in lists):
            raise _DomainError(f"Operator '{op}' needs lists of the same length, got {' and '.join(str(len(x.items)) for x in lists)}.")
        points: list[DualNumber] = []
        unit = ZERO_DIMS
        for i in range(n):
            args = [Quantity(x.items[i], x.dims) if isinstance(x, DataList) else x for x in operands]
            try:
                val, _ = self._apply_unary(op, args[0]) if len(args) == 1 else self._apply_binary(op, args[0], args[1])
                point, dims = self._number(val, f"Operator '{op}'")
            except (ZeroDivisionError, OverflowError, ValueError) as exc:
                if isinstance(exc, DimensionError):
                    raise
                raise _DomainError(f"{_plain(exc)} (value {i} of the list)") from exc
            except _DomainError as exc:
                raise _DomainError(f"{exc.message} (value {i} of the list)", hint=exc.hint) from exc
            if i > 0 and dims != unit:
                raise _DimensionError(f"Operator '{op}' gives values with different units, so they cannot form a list.")
            unit = dims
            points.append(point)
        return DataList(points, unit)

    def _eval_data_call(
        self, node: DataCallNode, trace_log: list[dict[str, Any]] | None, loop_vars: dict[str, EvalValue] | None
    ) -> EvalValue:
        name = node.name
        args = [self._eval_node(a, prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars) for a in node.args]
        if not isinstance(args[0], DataList):
            raise _DomainError(
                f"{name}() needs a list of data.",
                hint="Declare it with assert and \"o\": [1.2, 1.4, 1.3], or write [1.2, 1.4, 1.3] in the code.",
            )
        try:
            if len(args) == 1:
                val, dims = summarize(name, args[0], self._note)
                return _wrap_qty(val if val.uncertain else val.val, dims)
            sigmas = self._merged_sigmas()
            if name in ("fit_line", "fit_poly"):
                if not isinstance(args[1], DataList):
                    raise _DomainError(f"{name}() needs two lists: x and y.")
                degree = 1.0
                if name == "fit_poly":
                    power, power_dims = self._number(args[2], "The degree")
                    degree = power.val
                    if power_dims != ZERO_DIMS or degree not in (1.0, 2.0, 3.0, 4.0, 5.0):
                        raise _DomainError("fit_poly() needs a degree from 1 to 5.")
                return fit_polynomial(name, args[0], args[1], int(degree), sigmas, self._note)
            tested = [a if isinstance(a, DataList) else self._number(a, f"An argument of {name}()") for a in args]
            return hypothesis_test(name, tested, sigmas, self._note)
        except DimensionError:
            raise
        except (ValueError, OverflowError) as exc:
            raise _DomainError(f"{name}(): {_plain(exc)}") from exc

    def _eval_fit_curve(self, node: FitCurveNode, loop_vars: dict[str, EvalValue] | None) -> Record:
        y = self._eval_node(node.y, prefer_vector=False, trace_log=None, loop_vars=loop_vars)
        if not isinstance(y, DataList):
            raise _DomainError("fit_curve() needs the list of y data first.")
        start: list[tuple[str, float, Dims]] = []
        for name, expr in node.start:
            value, dims = self._number(
                self._eval_node(expr, prefer_vector=False, trace_log=None, loop_vars=loop_vars), f"The starting value of '{name}'"
            )
            start.append((name, value.val, dims))

        def model(params: list[DualNumber]) -> DataList:
            local = dict(loop_vars) if loop_vars else {}
            local.update({name: Quantity(p, dims) for (name, _, dims), p in zip(start, params)})
            try:
                out = self._eval_node(node.model, prefer_vector=False, trace_log=None, loop_vars=local)
            except DimensionError:
                raise
            except _DomainError as exc:
                raise BadStep(exc.message) from exc
            except (ValueError, OverflowError, ZeroDivisionError) as exc:
                raise BadStep(str(exc)) from exc
            if isinstance(out, DataList):
                return out
            value, dims = self._number(out, "The model of fit_curve()")
            return DataList([value], dims)

        try:
            return fit_curve(y, model, start, self._merged_sigmas(), self._note)
        except (DimensionError, _DimensionError) as exc:
            message = exc.message if isinstance(exc, _DimensionError) else str(exc)
            raise _DimensionError(f"fit_curve(): {message}", hint=START_UNIT_HINT) from exc
        except (ValueError, OverflowError) as exc:
            raise _DomainError(f"fit_curve(): {_plain(exc)}") from exc

    # --- Known laws ----------------------------------------------------------------------

    def _fit_named(self, name: str) -> str | None:
        """The fit that a name belongs to: ``f`` and ``f_slope`` are both of ``f``."""
        fit = name.removesuffix("_slope")
        return fit if f"{fit}_slope" in self.model.record_store.get(fit, ()) else None

    def _eval_law(
        self, node: LawNode, trace_log: list[dict[str, Any]] | None, loop_vars: dict[str, EvalValue] | None
    ) -> EvalValue:
        """A law of the library, solved for what was asked and evaluated as any other formula."""
        call = laws.read(node, self._fit_named)
        law = call.law
        line, turned = None, False

        def defined(expr: Any) -> bool:
            return self._has_value(expr, loop_vars)

        given: dict[str, EvalValue] = {}
        if call.fit is None:
            wanted = laws.wanted_symbol(call, defined)
            text = law.solve[wanted]
        else:
            slope, line, turned = self._law_line(call, trace_log, loop_vars)
            wanted = self._slope_gives(call, line)
            text = line.slope[wanted]
            given["slope"] = slope
        laws.check_values(call, wanted, text, defined)
        for sym in law.symbols:
            if sym.s in call.values and sym.s != wanted:
                value = self._eval_node(call.values[sym.s], prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars)
                given[sym.s] = self._law_value(law, sym, value)
            elif sym.default is not None:
                given[sym.s] = self._lookup_var(sym.default, prefer_vector=False)
        for name, (number, unit) in law.constants.items():
            spec = parse_unit(unit)
            given[name] = _wrap_qty(float(number) * spec.scale, spec.dims)
        result = self._eval_node(laws.formula(text), prefer_vector=False, trace_log=trace_log, loop_vars=given)
        self._note(laws.note(call, wanted, text, line, turned))
        return result

    def _has_value(self, expr: Any, loop_vars: dict[str, EvalValue] | None) -> bool:
        try:
            self._eval_node(expr, prefer_vector=False, loop_vars=loop_vars)
        except _DomainError:
            return False
        return True

    def _law_value(self, law: laws.Law, sym: laws.Symbol, value: EvalValue) -> EvalValue:
        """The value of a symbol, once its unit is checked. An angle in degrees that lost its unit is a silent error, so it is
        refused. A plain 0 takes the unit of its symbol, except for a temperature, because 0 of any other unit is the same.
        """
        if isinstance(value, DataList):
            numbers, dims = value.values, value.dims
        else:
            number, dims = self._number(value, f"{sym.s} in law({law.name})")
            numbers = [number.val]
        if sym.unit == "any":
            return value
        wanted = parse_unit(sym.unit).dims
        if dims == ZERO_DIMS and sym.unit != "K" and self._is_scalar(value) and value == 0:
            return _wrap_qty(0.0, wanted)
        if dims != wanted:
            got = "a plain number" if dims == ZERO_DIMS else f"[{format_dims(dims)}]"
            unit = "has no unit" if wanted == ZERO_DIMS else f"is in {sym.unit}"
            raise _DimensionError(
                f"In {law.name}, {sym.s} ({sym.meaning}) {unit}, and the value given is {got}.",
                hint=f"Declare the value with assert and its unit, or check which symbol it belongs to.{laws.hints([sym])}",
            )
        if sym.unit == "rad" and any(abs(x) > math.pi / 2 + 1e-9 for x in numbers):
            raise _DomainError(
                f"In {law.name}, {sym.s} is an angle of at most 90 deg, and the value given is larger.",
                hint='Declare an angle in degrees with assert and "unit":"deg".',
            )
        return value

    def _law_line(
        self, call: laws.Call, trace_log: list[dict[str, Any]] | None, loop_vars: dict[str, EvalValue] | None
    ) -> tuple[EvalValue, laws.Line, bool]:
        """The slope of a fit, the line of the law that it belongs to, and whether its axes are swapped."""
        law = call.law
        y_dims: Dims | None = None
        if isinstance(call.fit, str):
            slope = self._lookup_var(f"{call.fit}_slope", prefer_vector=False)
            y_dims = _unwrap_qty(self._lookup_var(f"{call.fit}_intercept", prefer_vector=False))[1]
        else:
            slope = self._eval_node(call.fit, prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars)
            if isinstance(slope, Record):
                raise _DomainError(f"law({law.name}) has a fit without a name.", hint=laws.NAME_FIT)
        slope_dims = self._number(slope, f"The slope in law({law.name})")[1]
        if not law.lines:
            raise _DomainError(f"The library has no straight line for {law.name}.", hint=f"Give it values: {law.describe()}")
        ones: dict[str, EvalValue] = {
            sym.s: _wrap_qty(1.0, ZERO_DIMS if sym.unit == "any" else parse_unit(sym.unit).dims) for sym in law.symbols
        }
        found = []
        for line in law.lines:
            y, x = (
                _unwrap_qty(self._eval_node(laws.formula(part), prefer_vector=False, loop_vars=ones))[1]
                for part in (line.y, line.x)
            )
            for turned, (up, across) in ((False, (y, x)), (True, (x, y))):
                if dims_sub(up, across) == slope_dims and y_dims in (None, up):
                    found.append((line, turned))
        if not found:
            axes = ""
            if y_dims is not None:
                axes = f" This one has [{format_dims(y_dims)}] against [{format_dims(dims_sub(y_dims, slope_dims))}]."
            raise _DimensionError(
                f"That is not a straight line of {law.name}: its slope is in [{format_dims(slope_dims)}].{axes}",
                hint=f"Fit f = {law.lines_text()}, with the lists in their units.",
            )
        if len(found) > 1:
            raise _DomainError(f"The slope fits several lines of {law.name}.", hint=f"Name the fit: f = {law.lines_text()}.")
        line, turned = found[0]
        if turned:
            slope = self._apply_binary("div", 1.0, slope)[0]
        return slope, line, turned

    @staticmethod
    def _slope_gives(call: laws.Call, line: laws.Line) -> str:
        """What to calculate from a slope: the symbol asked for, or the only one without a value."""
        law = call.law
        if call.wanted is not None:
            if call.wanted in line.slope:
                return call.wanted
            can = ", ".join(law.gives(line))
            raise laws.LawError(
                f"The slope of {line.y} against {line.x} doesn't give {call.wanted} in {law.name}. It gives {can}.",
                f"Ask for {can}, or calculate {call.wanted} from values: {law.describe(fits=False)}",
            )
        empty = [s for s in law.gives(line) if s not in call.values]
        if len(empty) == 1:
            return empty[0]
        raise laws.LawError(
            f"law({law.name}) needs to know what to calculate from the slope: {', '.join(law.gives(line))}.",
            f"Write law({law.name}, {law.gives(line)[0]}, ...), with the other values.",
        )

    @staticmethod
    def _as_dual(raw: EvalValue, what: str) -> DualNumber:
        if isinstance(raw, DualNumber):
            return raw
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return DualNumber.const(float(raw))
        raise _DomainError(f"{what} must evaluate to a scalar.")

    def _eval_solve(self, node: SolveNode, loop_vars: dict[str, EvalValue] | None = None) -> Union[float, DualNumber]:
        """Newton-Raphson root. Converges on the step relative to x, so equations in tiny units work.

        The root carries the uncertainty of the variables in the equation: dx/dp = -(df/dp) / (df/dx).
        """
        x0_val, x0_dims = _unwrap_qty(self._eval_node(node.x0, prefer_vector=False, trace_log=None, loop_vars=loop_vars))
        if x0_dims != ZERO_DIMS or not self._is_scalar_or_dual(x0_val):
            raise _DomainError("solve() initial guess x0 must be a dimensionless scalar.")
        x = float(x0_val.val if isinstance(x0_val, DualNumber) else x0_val)
        base_vars = dict(loop_vars) if loop_vars else {}
        solve_key = f"__solve_{node.var}"

        def residual(at: float) -> DualNumber:
            local = dict(base_vars)
            local[node.var] = DualNumber.variable(solve_key, at)
            raw, _ = _unwrap_qty(self._eval_node(node.expr, prefer_vector=False, trace_log=None, loop_vars=local))
            return self._as_dual(raw, "solve() expression")

        def attempt(at: float) -> DualNumber:
            self._drafts += 1
            try:
                return residual(at)
            finally:
                self._drafts -= 1

        def root(at: float) -> Union[float, DualNumber]:
            found = DualNumber.root(solve_key, at, residual(at))
            return found if found.uncertain else at

        best_x, best_f = x, math.inf
        for _ in range(_SOLVE_MAX_ITERATIONS):
            f = attempt(x)
            if f.val == 0.0:
                return root(x)
            dfx = f.partials.get(solve_key, 0.0)
            if dfx == 0.0 or not math.isfinite(dfx):
                raise _DomainError(f"solve() zero or non-finite derivative at {node.var}={x}.")
            step = f.val / dfx
            x_next = x - step
            if not math.isfinite(x_next):
                raise _DomainError("solve() diverged to a non-finite value.")
            # Rounding noise can stop the residual from shrinking before the step is tiny (double roots).
            if abs(f.val) >= best_f and abs(step) <= _SOLVE_STALL_TOL * abs(x):
                return root(best_x)
            if abs(f.val) < best_f:
                best_x, best_f = x, abs(f.val)
            x = x_next
            if abs(step) <= _SOLVE_REL_TOL * abs(x):
                return root(x)
        raise _DomainError(
            f"solve() did not converge within {_SOLVE_MAX_ITERATIONS} Newton-Raphson iterations (last {node.var}={x})."
        )

    def _eval_integrate(self, node: IntegrateNode, loop_vars: dict[str, EvalValue] | None = None) -> EvalValue:
        """Adaptive 16-point Gauss-Legendre quadrature that keeps the unit and uncertainty of the integrand.

        Each panel is compared with its two halves and split until both agree. A divergent integral never
        agrees and returns ERR_DOMAIN. Narrow features at the ends and around 0 are looked for; elsewhere one
        much narrower than (b - a) / 256 can still go unseen.
        """
        a_val, a_dims = _unwrap_qty(self._eval_node(node.a, prefer_vector=False, trace_log=None, loop_vars=loop_vars))
        b_val, b_dims = _unwrap_qty(self._eval_node(node.b, prefer_vector=False, trace_log=None, loop_vars=loop_vars))
        if a_dims != ZERO_DIMS or b_dims != ZERO_DIMS or not (self._is_scalar_or_dual(a_val) and self._is_scalar_or_dual(b_val)):
            raise _DomainError("integrate() bounds a and b must be dimensionless scalars.")
        lower, upper = DualNumber.lift(a_val), DualNumber.lift(b_val)
        base_vars = dict(loop_vars) if loop_vars else {}
        dims: Dims = ZERO_DIMS

        curved = lower.uncertain or upper.uncertain

        def integrand(at: Union[float, DualNumber]) -> DualNumber:
            nonlocal dims, curved
            local = dict(base_vars)
            local[node.var] = at
            raw, dims = _unwrap_qty(self._eval_node(node.expr, prefer_vector=False, trace_log=None, loop_vars=local))
            y = self._as_dual(raw, "integrate() integrand")
            curved = curved or y.curve is not None
            return y

        # Integral and integral of the magnitude, for the value (key "") and for each partial derivative.
        def panel(lo: float, hi: float) -> dict[str, tuple[float, float]]:
            mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
            acc: dict[str, tuple[float, float]] = {}
            self._drafts += 1
            try:
                for xi, wi in GAUSS_LEGENDRE_16:
                    y = integrand(mid + half * xi)
                    for key, g in (("", y.val), *y.partials.items()):
                        total, size = acc.get(key, (0.0, 0.0))
                        acc[key] = (total + wi * g, size + wi * abs(g))
            finally:
                self._drafts -= 1
            return {key: (half * total, abs(half) * size) for key, (total, size) in acc.items()}

        zero = (0.0, 0.0)
        not_converged = _DomainError(
            f"integrate() did not converge on [{lower.val:g}, {upper.val:g}]; the integral may diverge.",
            hint="Check for a singularity inside the interval, or split the integral around it.",
        )

        def refine(edges: list[float]) -> tuple[dict[str, float], dict[str, float], list[tuple[float, float]]]:
            """Integrals, integrals of the magnitude, and the panels used."""
            pending = [(lo, hi, panel(lo, hi)) for lo, hi in zip(edges, edges[1:])]
            scale: dict[str, float] = {}
            for _, _, whole in pending:
                for key, (_, size) in whole.items():
                    scale[key] = scale.get(key, 0.0) + size
            pending.reverse()

            totals: dict[str, float] = {}
            sizes: dict[str, float] = {}
            errors: dict[str, float] = {}
            accepted: list[tuple[float, float]] = []
            splits = 0
            while pending:
                lo, hi, whole = pending.pop()
                mid = 0.5 * (lo + hi)
                if lo != hi and mid in (lo, hi):
                    raise not_converged
                left, right = panel(lo, mid), panel(mid, hi)
                keys = sorted({*whole, *left, *right})
                halves = {
                    k: (left.get(k, zero)[0] + right.get(k, zero)[0], left.get(k, zero)[1] + right.get(k, zero)[1])
                    for k in keys
                }
                gaps = {k: abs(whole.get(k, zero)[0] - halves[k][0]) for k in keys}
                if all(gaps[k] <= _INTEGRATE_PANEL_TOL * scale.get(k, 0.0) for k in keys):
                    for k in keys:
                        totals[k] = totals.get(k, 0.0) + halves[k][0]
                        sizes[k] = sizes.get(k, 0.0) + halves[k][1]
                        errors[k] = errors.get(k, 0.0) + gaps[k]
                    accepted.append((lo, hi))
                    continue
                splits += 1
                if splits > _INTEGRATE_MAX_SPLITS:
                    raise not_converged
                for k in keys:
                    scale[k] = scale.get(k, 0.0) + halves[k][1] - whole.get(k, zero)[1]
                pending.append((mid, hi, right))
                pending.append((lo, mid, left))
            if any(errors[k] > _INTEGRATE_TOTAL_TOL * sizes[k] for k in totals):
                raise not_converged
            return totals, sizes, accepted

        def draft_value(at: float) -> float:
            self._drafts += 1
            try:
                return integrand(at).val
            except (_DomainError, ValueError, ArithmeticError):
                return math.nan  # the ends of an interval may be singular
            finally:
                self._drafts -= 1

        width = upper.val - lower.val
        edges = [lower.val + p * (width / _INTEGRATE_PANELS) for p in range(_INTEGRATE_PANELS)] + [upper.val]
        totals, sizes, accepted = refine(edges)
        unseen = _unseen_points(draft_value, lower.val, upper.val, accepted, sizes[""])
        if unseen:
            try:
                totals, sizes, accepted = refine(sorted({*edges, *unseen}, reverse=width < 0.0))
            except _DomainError:
                self._note(
                    f"WARNING: the integrand changes sharply near {node.var} = {unseen[0]:.6g}, and the integral may leave "
                    "that part out; split it there"
                )
        if sizes[""] == 0.0 and width != 0.0:
            self._note(_ZERO_INTEGRAND_NOTE)

        value = totals.pop("")
        partials = totals
        for bound, sign in ((upper, 1.0), (lower, -1.0)):
            if bound.partials:
                edge = sign * integrand(bound.val).val
                for k, g in bound.partials.items():
                    partials[k] = partials.get(k, 0.0) + edge * g
        partials = {k: g for k, g in partials.items() if g != 0.0}
        if not math.isfinite(value) or not all(math.isfinite(g) for g in partials.values()):
            raise _DomainError("integrate() produced a non-finite result.")
        result = DualNumber(value, partials, None, 4e-16 * sizes[""])
        if curved:
            curve = DRAFT if self._drafts else self._integral_curve(integrand, lower, upper, accepted)
            result = replace(result, curve=curve)
        return _wrap_qty(result if result.uncertain else value, dims)

    @staticmethod
    def _integral_curve(
        integrand: Callable[[Union[float, DualNumber]], DualNumber],
        lower: DualNumber,
        upper: DualNumber,
        panels: list[tuple[float, float]],
    ) -> Curve | None:
        """The integral as a weighted sum of the integrand, at points that move with uncertain bounds."""
        width = upper.val - lower.val
        moving = lower.uncertain or upper.uncertain
        reach = upper.sub(lower)
        if moving:  # panels of 0 to 1
            panels = [((lo - lower.val) / width, (hi - lower.val) / width) for lo, hi in panels] if width else [(0.0, 1.0)]
        weights, values = [], []
        for lo, hi in panels:
            for xi, wi in GAUSS_LEGENDRE_16:
                at = 0.5 * (lo + hi) + 0.5 * (hi - lo) * xi
                weights.append(0.5 * (hi - lo) * wi)
                values.append(integrand(lower.add(reach.scale(at, reach.val * at, "integrate")) if moving else at))
        mean = DualNumber.combine(math.fsum(w * y.val for w, y in zip(weights, values)), weights, values)
        return (reach.mul(mean) if moving else mean).curve

    def _eval_unary(
        self,
        node: UnaryNode,
        prefer_vector: bool = False,
        trace_log: list[dict[str, Any]] | None = None,
        loop_vars: dict[str, EvalValue] | None = None,
    ) -> EvalValue:
        op = node.op
        child_pref = prefer_vector and op in ("neg", "inv", "rev")
        a_full = self._eval_node(node.a, prefer_vector=child_pref, trace_log=trace_log, loop_vars=loop_vars)
        wrapped, path = self._apply_unary(op, a_full)
        self._record_trace(trace_log, op, node, wrapped, path)
        return wrapped

    def _apply_unary(self, op: str, a_full: EvalValue) -> tuple[EvalValue, str]:
        """Result of an operator on one value, and the numerical path that computed it."""
        if isinstance(a_full, DataList):
            if op not in _LISTWISE_UNARY:
                raise _DomainError(f"Operator '{op}' works on one number, not on a list.")
            return self._listwise(op, [a_full]), "dual_cl001"
        self._reject_record(a_full)
        a, da = _unwrap_qty(a_full)
        res: EvalValue
        out_dims: Dims = ZERO_DIMS
        path = "dual_cl001" if isinstance(a, DualNumber) else ("clifford_cl128" if isinstance(a, (torch.Tensor, Multivector)) else "scalar_f64")
        if op == "neg":
            if isinstance(a, DualNumber):
                res, out_dims = a.neg(), da
            elif self._is_scalar(a):
                res, out_dims = -float(a), da
            elif isinstance(a, torch.Tensor):
                res = -a
            else:
                raise _DomainError("Operator 'neg' requires a scalar or vector.")
        elif op == "abs":
            if isinstance(a, DualNumber):
                res, out_dims = a.abs(), da
            elif self._is_scalar(a):
                res, out_dims = abs(float(a)), da
            elif isinstance(a, torch.Tensor):
                res = float(torch.norm(a).item())
            else:
                raise _DomainError("Operator 'abs' requires a scalar or vector.")
        elif op == "not":
            if da != ZERO_DIMS:
                raise _DimensionError(f"Logical 'not' requires a dimensionless operand, got [{format_dims(da)}].")
            if isinstance(a, bool):
                res = not a
            elif isinstance(a, DualNumber):
                res = not bool(a.val)
            elif isinstance(a, float):
                if not math.isfinite(a):
                    raise _DomainError("Operator 'not' received a non-finite scalar.")
                res = not bool(a)
            else:
                raise _DomainError("Operator 'not' requires a boolean or scalar.")
        elif op == "inv":
            if isinstance(a, DualNumber):
                res, out_dims = a.inv(), dims_neg(da)
            elif self._is_scalar(a):
                if float(a) == 0.0:
                    raise _DomainError("Division by zero in 'inv(0)'.", hint="Operand must be non-zero.")
                res, out_dims = 1.0 / float(a), dims_neg(da)
                if not math.isfinite(res):
                    raise _DomainError("Division overflowed float64.")
            elif isinstance(a, torch.Tensor):
                norm_sq = float((a @ a).item())
                if norm_sq == 0.0 or not math.isfinite(norm_sq):
                    raise _DomainError("Zero-norm or non-finite vector cannot be inverted.")
                res = a / norm_sq
            else:
                raise _DomainError("Operator 'inv' requires a scalar or vector.")
        elif op == "rev":
            if isinstance(a, Multivector):
                res = Multivector(scalar=a.scalar, bivector=-a.bivector, reversed=not a.reversed)
            elif self._is_scalar_or_dual(a) or isinstance(a, torch.Tensor):
                res, out_dims = a, da
            else:
                raise _DomainError("Operator 'rev' requires a scalar, vector, or multivector.")
        elif op == "bit_not":
            if da != ZERO_DIMS:
                raise _DimensionError(f"Bitwise 'bit_not' requires a dimensionless u32 operand, got [{format_dims(da)}].")
            res = float((~self._to_u32(a, op)) & 0xFFFFFFFF)
            path = "bitwise_u32"
        elif op in _DUAL_FUNCS or op in ("sqrt", "sin", "cos", "tan", "exp", "log", "log10"):
            if op == "sqrt":
                out_dims = dims_sqrt(da)
            elif da != ZERO_DIMS:
                raise _DimensionError(
                    f"Transcendental '{op}()' requires a dimensionless operand, got [{format_dims(da)}].",
                    hint="Divide by a matching reference unit or convert angles to rad/deg before applying transcendental functions.",
                )
            if isinstance(a, DualNumber):
                res = getattr(a, op)()
            elif self._is_scalar(a) and op in _DUAL_FUNCS:
                res = getattr(DualNumber.const(float(a)), op)().val
            elif self._is_scalar(a):
                fa = float(a)
                if op == "sqrt":
                    if fa < 0.0:
                        raise _DomainError("sqrt() requires a non-negative operand.")
                    res = math.sqrt(fa)
                elif op == "log":
                    if fa <= 0.0:
                        raise _DomainError("log() requires a strictly positive operand.")
                    res = math.log(fa)
                elif op == "log10":
                    if fa <= 0.0:
                        raise _DomainError("log10() requires a strictly positive operand.")
                    res = math.log10(fa)
                elif op == "tan":
                    if abs(math.cos(fa)) < 1e-15:
                        raise _DomainError("tan() singularity near pi/2 + k*pi.")
                    res = math.tan(fa)
                else:
                    res = getattr(math, op)(fa)
                    if not math.isfinite(res):
                        raise _DomainError(f"Operator '{op}' overflowed float64.")
            else:
                raise _DomainError(f"Operator '{op}' requires a scalar operand.")
        else:
            raise _DomainError(f"Unknown unary operator '{op}'.")
        return (_wrap_qty(res, out_dims) if isinstance(res, (float, DualNumber)) else res), path

    def _eval_binary(
        self,
        node: BinaryNode,
        prefer_vector: bool = False,
        trace_log: list[dict[str, Any]] | None = None,
        loop_vars: dict[str, float] | None = None,
    ) -> EvalValue:
        op = node.op
        if op in ("dot", "wedge", "geo"):
            a = self._eval_node(node.a, prefer_vector=True, trace_log=trace_log, loop_vars=loop_vars)
            b = self._eval_node(node.b, prefer_vector=True, trace_log=trace_log, loop_vars=loop_vars)
            if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
                raise _DomainError(f"Operator '{op}' requires two Clifford vectors.")
            if not (bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(b).all().item())):
                raise _DomainError(f"Operator '{op}' received a non-finite vector.")
            if op == "dot":
                res_dot = float((a @ b).item())
                if not math.isfinite(res_dot):
                    raise _DomainError("Dot product overflowed float64.")
                self._record_trace(trace_log, op, node, res_dot, "clifford_cl128")
                return res_dot
            biv = torch.outer(a, b) - torch.outer(b, a)
            if not bool(torch.isfinite(biv).all().item()):
                raise _DomainError(f"Operator '{op}' bivector overflowed float64.")
            if op == "wedge":
                res_w = float(torch.norm(biv).item() / math.sqrt(2.0))
                if not math.isfinite(res_w):
                    raise _DomainError("Wedge product norm overflowed float64.")
                self._record_trace(trace_log, op, node, res_w, "clifford_cl128")
                return res_w
            res_mv = Multivector(scalar=float((a @ b).item()), bivector=0.5 * biv, reversed=False)
            self._record_trace(trace_log, op, node, res_mv, "clifford_cl128")
            return res_mv

        if op in ("add", "sub"):
            a = self._eval_node(node.a, prefer_vector=prefer_vector, trace_log=trace_log, loop_vars=loop_vars)
            b = self._eval_node(node.b, prefer_vector=prefer_vector, trace_log=trace_log, loop_vars=loop_vars)
        elif op == "mul" and prefer_vector:
            # In vector context, allow scalar * vector where scalar may be ConstNode or scalar-only var
            a = self._eval_node(
                node.a,
                prefer_vector=isinstance(node.a, VarNode) and self.model.vec(node.a.name) is not None and not isinstance(node.b, VarNode),
                trace_log=trace_log,
                loop_vars=loop_vars,
            )
            b = self._eval_node(node.b, prefer_vector=not isinstance(a, torch.Tensor), trace_log=trace_log, loop_vars=loop_vars)
        else:
            a = self._eval_node(node.a, prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars)
            b = self._eval_node(node.b, prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars)
        wrapped, path = self._apply_binary(op, a, b)
        self._record_trace(trace_log, op, node, wrapped, path)
        return wrapped

    @staticmethod
    def _same_dimensions_hint(a: Any, da: Dims, b: Any, db: Dims) -> str:
        """Kelvin and 273.15 mean a conversion that the engine has already made."""
        for dims, other, other_dims in ((da, b, db), (db, a, da)):
            number = other.val if isinstance(other, DualNumber) else float(other)
            if format_dims(dims) == "K" and other_dims == ZERO_DIMS and round(abs(number)) == 273:
                return "A temperature declared in degC is already in K, so leave 273.15 out."
        return "Convert both operands to matching SI dimensions before adding or subtracting."

    def _apply_binary(self, op: str, a: EvalValue, b: EvalValue) -> tuple[EvalValue, str]:
        """Result of an operator on two values, and the numerical path that computed it."""
        self._reject_record(a, b)
        if isinstance(a, DataList) or isinstance(b, DataList):
            if op not in _LISTWISE_BINARY:
                raise _DomainError(
                    f"Operator '{op}' works on single numbers, not on lists.",
                    hint="min(x) and max(x) take one list; x[0] is the first value of x.",
                )
            return self._listwise(op, [a, b]), "dual_cl001"
        if isinstance(a, Multivector) or isinstance(b, Multivector):
            raise _DomainError(
                f"Operator '{op}' does not accept a 'geo' multivector operand.",
                hint="Only 'rev' can wrap a 'geo' multivector, or use 'dot'/'wedge' for scalar results.",
            )

        a_raw, da = _unwrap_qty(a)
        b_raw, db = _unwrap_qty(b)
        a, b = a_raw, b_raw
        out_dims: Dims = ZERO_DIMS

        res: EvalValue
        path = "scalar_f64"
        if op in ("add", "sub"):
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if da != db:
                    raise _DimensionError(
                        f"Cannot {op} incompatible SI dimensions [{format_dims(da)}] and [{format_dims(db)}].",
                        hint=self._same_dimensions_hint(a, da, b, db),
                    )
                out_dims = da
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    da_n, db_n = DualNumber.lift(a), DualNumber.lift(b)
                    res = da_n.sub(db_n) if op == "sub" else da_n.add(db_n)
                    path = "dual_cl001"
                else:
                    res = float(a) - float(b) if op == "sub" else float(a) + float(b)
                    if not math.isfinite(res):
                        raise _DomainError("Float64 addition/subtraction overflowed.")
            elif isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                res = a + b if op == "add" else a - b
                path = "clifford_cl128"
            else:
                raise _DomainError(f"Operator '{op}' requires matching scalar or vector operands.")
        elif op == "mul":
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                out_dims = dims_add(da, db)
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    res = DualNumber.lift(a).mul(b)
                    path = "dual_cl001"
                else:
                    res = float(a) * float(b)
                    if not math.isfinite(res):
                        raise _DomainError("Multiplication overflowed float64.")
            elif self._is_scalar(a) and isinstance(b, torch.Tensor):
                res = float(a) * b
                if not bool(torch.isfinite(res).all().item()):
                    raise _DomainError("Scalar-vector multiplication overflowed float64.")
                path = "clifford_cl128"
            elif isinstance(a, torch.Tensor) and self._is_scalar(b):
                res = a * float(b)
                if not bool(torch.isfinite(res).all().item()):
                    raise _DomainError("Vector-scalar multiplication overflowed float64.")
                path = "clifford_cl128"
            else:
                raise _DomainError("Operator 'mul' requires scalars or scalar × vector.")
        elif op == "div":
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                out_dims = dims_sub(da, db)
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    res = DualNumber.lift(a).div(b)
                    path = "dual_cl001"
                else:
                    if float(b) == 0.0:
                        raise _DomainError("Division by zero.", hint="Ensure divisor is non-zero.")
                    res = float(a) / float(b)
                    if not math.isfinite(res):
                        raise _DomainError("Division overflowed float64.")
            else:
                raise _DomainError("Operator 'div' requires two scalars.")
        elif op == "pow":
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if db != ZERO_DIMS:
                    raise _DimensionError(f"Exponent in 'pow' must be dimensionless, got [{format_dims(db)}].")
                exp_val = b.val if isinstance(b, DualNumber) else float(b)
                if da != ZERO_DIMS:
                    if isinstance(b, DualNumber) and b.uncertain:
                        raise _DimensionError("Uncertain exponent cannot be applied to a dimensional quantity.")
                    out_dims = dims_scale(da, exp_val)
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    res = DualNumber.lift(a).pow(b)
                    path = "dual_cl001"
                else:
                    try:
                        res_p = float(a) ** float(b)
                    except (ValueError, OverflowError, ZeroDivisionError):
                        res_p = math.inf
                    if isinstance(res_p, complex) or not math.isfinite(res_p):
                        raise _DomainError("Power operation produced a complex or non-finite value.")
                    res = float(res_p)
            else:
                raise _DomainError("Operator 'pow' requires two scalars.")
        elif op in ("atan2", "min", "max"):
            if not (self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b)):
                raise _DomainError(f"Function '{op}' requires numbers.")
            if da != db:
                raise _DimensionError(
                    f"Function '{op}' requires operands with the same unit, got [{format_dims(da)}] and [{format_dims(db)}]."
                )
            picked = getattr(DualNumber.lift(a), op)(b)
            out_dims = ZERO_DIMS if op == "atan2" else da
            if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                res = picked
                path = "dual_cl001"
            else:
                res = picked.val
        elif op in ("bit_xor", "bit_and", "bit_or", "rotr32", "add_mod32"):
            if da != ZERO_DIMS or db != ZERO_DIMS:
                raise _DimensionError(
                    f"Bitwise operator '{op}' requires dimensionless u32 operands.", hint=_POWER_HINT if op == "bit_xor" else None
                )
            ua = self._to_u32(a, op)
            ub = self._to_u32(b, op)
            path = "bitwise_u32"
            if op == "bit_xor":
                res = float((ua ^ ub) & 0xFFFFFFFF)
            elif op == "bit_and":
                res = float((ua & ub) & 0xFFFFFFFF)
            elif op == "bit_or":
                res = float((ua | ub) & 0xFFFFFFFF)
            elif op == "rotr32":
                shift = ub & 31
                res = float((((ua >> shift) | (ua << (32 - shift))) if shift else ua) & 0xFFFFFFFF)
            else:  # add_mod32
                res = float((ua + ub) & 0xFFFFFFFF)
        elif op in ("and", "or"):
            if da != ZERO_DIMS or db != ZERO_DIMS:
                raise _DimensionError(f"Logical operator '{op}' requires dimensionless operands.")
            if isinstance(a, (bool, float, DualNumber)) and isinstance(b, (bool, float, DualNumber)):
                va = a.val if isinstance(a, DualNumber) else a
                vb = b.val if isinstance(b, DualNumber) else b
                if (isinstance(va, float) and not math.isfinite(va)) or (isinstance(vb, float) and not math.isfinite(vb)):
                    raise _DomainError(f"Operator '{op}' received a non-finite scalar.")
                res = (bool(va) and bool(vb)) if op == "and" else (bool(va) or bool(vb))
            else:
                raise _DomainError(f"Operator '{op}' requires boolean or scalar operands.")
        elif op in ("eq", "lt", "gt"):
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if da != db:
                    raise _DimensionError(
                        f"Cannot compare incompatible SI dimensions [{format_dims(da)}] and [{format_dims(db)}]."
                    )
                fa = a.val if isinstance(a, DualNumber) else float(a)
                fb = b.val if isinstance(b, DualNumber) else float(b)
                if not (math.isfinite(fa) and math.isfinite(fb)):
                    raise _DomainError(f"Operator '{op}' received a non-finite scalar.")
                self._note_close_call(DualNumber.lift(a), DualNumber.lift(b))
                if op == "eq":
                    res = math.isclose(fa, fb, rel_tol=1e-9)
                else:
                    res = fa < fb if op == "lt" else fa > fb
            else:
                raise _DomainError(f"Operator '{op}' requires two scalars.")
        else:
            raise _DomainError(f"Unknown binary operator '{op}'.")

        return (_wrap_qty(res, out_dims) if isinstance(res, (float, DualNumber)) else res), path

    def _note_close_call(self, a: DualNumber, b: DualNumber) -> None:
        """Say when a comparison is decided by less than the uncertainty of the numbers compared."""
        gap = a.sub(b)
        if not gap.uncertain:
            return
        try:
            err = gap.propagate_uncertainty(self._merged_sigmas(), results=MAX_LIST)["err_rss"]
        except ValueError:
            err = math.inf
        if abs(gap.val) < 2.0 * err:
            self._note(_CLOSE_CALL_NOTE)

    # -----------------------------------------------------------------
    # 4. STATE
    # -----------------------------------------------------------------
    def _exec_state(self, cmd: StateCmd) -> dict[str, Any]:
        t0 = time.perf_counter()
        if cmd.action == "stats":
            return {
                "ok": True,
                "action": "stats",
                "dim": self.model.dim,
                "vault_size": len(self.model.vault),
                "rotors_count": len(self.model.rotors),
                "scalar_count": len(self.model.scalar_store),
                "dynamic_triples_count": len(self.model.dynamic_triples),
                "w_fast_64_norm": round(float(torch.norm(self.model.W_fast_64).item()), 6),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        if cmd.action == "list_entities":
            vault_keys = list(self.model.vault.keys())
            return {
                "ok": True,
                "action": "list_entities",
                "scalars": {k: {"r": r, "value": v} for k, (r, v) in self.model.scalar_store.items()},
                "lists": {k: {"r": r, "n": len(points)} for k, (r, points, _) in self.model.list_store.items()},
                "session_entities": sorted(self.model._session_vault_keys),
                "vault_total": len(vault_keys),
                "vault_sample": vault_keys[:50],
                "relations": sorted(self.model.known_relations()),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        if cmd.action == "clear":
            self.model.clear_dynamic_memory()
            return {
                "ok": True,
                "action": "clear",
                "message": "Dynamic session memory cleared; crystallized vault preserved.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        if cmd.action == "verify":
            return self.model.verify_replay()
        return _err_response(CGRMError(code="ERR_INVALID_OP", message=f"Unknown state action '{cmd.action}'."))
