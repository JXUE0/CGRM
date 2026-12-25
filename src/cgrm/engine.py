"""Transport-agnostic execution engine for CGRM's 4-primitive contract."""
from __future__ import annotations

import math
import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any, Union

import torch
import torch.nn.functional as F

from cgrm.dsl import DSLSyntaxError, IndexedVarNode, parse_dsl_program
from cgrm.dual import DualNumber
from cgrm.model import CGRMCompleteModel, strip_accents
from cgrm.schema import (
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
    validate_command,
)


class _DomainError(Exception):
    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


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


EvalValue = Union[float, bool, DualNumber, torch.Tensor, Multivector]


def _err_response(err: CGRMError) -> dict[str, Any]:
    return {"ok": False, "code": err.code, "error": err.to_llm_str()}


class CGRMEngine:
    """Stateless command dispatcher over a stateful CGRMCompleteModel."""

    def __init__(self, model: CGRMCompleteModel):
        self.model = model

    def _resolve_entity(self, name: str) -> str | None:
        rw = self.model.resolve_word(name)
        if rw is not None:
            return rw
        sc = self.model._resolve_scalar_key(name)
        if sc is not None:
            return sc
        low = re.sub(r"\s+", " ", unicodedata.normalize("NFC", name).strip().lower())
        if low in self.model.axioms_index:
            return low
        low_no = strip_accents(low)
        for k in self.model.axioms_index:
            if strip_accents(k) == low_no:
                return k
        return None

    def _canonical_relation(self, rel: str) -> str:
        if rel in self.model.rotors:
            return rel
        rel_low = rel.lower()
        for known in self.model.known_relations():
            if known.lower() == rel_low:
                return known
        return rel

    def execute_json(self, raw_json: str) -> dict[str, Any]:
        known_entities = set(self.model.vault.keys()) | set(self.model.axioms_index.keys())
        scalar_vars = set(self.model.scalar_store.keys())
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
        if isinstance(cmd.o, float):
            res = self.model.assert_scalar(cmd.s, cmd.r, cmd.o, err=cmd.err)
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
            if (s == "?" or s == sc_ent) and (r == "?" or r.lower() == sc_rel.lower()) and o == "?":
                _add(sc_ent, sc_rel, sc_val, 1.0, "scalar")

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
    @torch.no_grad()
    def _exec_eval(self, cmd: EvalCmd) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace_log: list[dict[str, Any]] | None = [] if cmd.trace else None
        if cmd.code is not None:
            return self._exec_eval_dsl(cmd, t0, trace_log)
        assert cmd.expr is not None
        try:
            val = self._eval_node(cmd.expr, prefer_vector=False, trace_log=trace_log)
        except _DomainError as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=exc.message, hint=exc.hint))
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=f"Arithmetic domain error: {exc}"))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        extra: dict[str, Any] = {"trace": trace_log} if trace_log is not None else {}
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
            prop = val.propagate_uncertainty(self.model.scalar_err_store)
            if cmd.bind is not None:
                bound_res = self.model.assert_scalar(cmd.bind, "bound", float(prop["value"]), err=float(prop["err_rss"]))
                if not bound_res["ok"]:
                    return _err_response(CGRMError(code=bound_res["code"], message=bound_res["message"]))
                extra["bound"] = bound_res["entity"]
            return {"ok": True, "kind": "dual", **prop, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(val, float):
            if not math.isfinite(val):
                return _err_response(
                    CGRMError(code="ERR_DOMAIN", message="Evaluation produced a non-finite float64 result.")
                )
            if cmd.bind is not None:
                bound_res = self.model.assert_scalar(cmd.bind, "bound", val)
                if not bound_res["ok"]:
                    return _err_response(CGRMError(code=bound_res["code"], message=bound_res["message"]))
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

        last_val: EvalValue = 0.0
        last_expr: Any = None
        bound_summary: dict[str, Any] = {}
        try:
            for iter_idx in range(cmd.repeat):
                loop_vars = {"i": float(iter_idx)}
                for stmt in stmts:
                    val = self._eval_node(stmt.expr, prefer_vector=False, trace_log=trace_log, loop_vars=loop_vars)
                    last_val = val
                    last_expr = stmt.expr
                    if stmt.target is not None:
                        if isinstance(val, DualNumber):
                            prop = val.propagate_uncertainty(self.model.scalar_err_store)
                            bres = self.model.assert_scalar(stmt.target, "bound", float(prop["value"]), err=float(prop["err_rss"]))
                            if not bres["ok"]:
                                raise _DomainError(bres["message"])
                            bound_summary[stmt.target] = {"value": prop["value"], "err_rss": prop["err_rss"]}
                        elif self._is_scalar(val):
                            fval = float(val)
                            bres = self.model.assert_scalar(stmt.target, "bound", fval)
                            if not bres["ok"]:
                                raise _DomainError(bres["message"])
                            if self._is_bitwise_expr(stmt.expr):
                                bound_summary[stmt.target] = f"0x{int(fval) & 0xFFFFFFFF:08x}"
                            else:
                                bound_summary[stmt.target] = fval
                        else:
                            raise _DomainError(f"Cannot bind non-scalar result to '{stmt.target}' in DSL.")
        except _DomainError as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=exc.message, hint=exc.hint))
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=f"Arithmetic domain error: {exc}"))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        extra: dict[str, Any] = {}
        if trace_log is not None:
            extra["trace"] = trace_log
        if cmd.repeat > 1:
            extra["iterations"] = cmd.repeat
        if bound_summary:
            extra["bound_vars"] = bound_summary

        if isinstance(last_val, DualNumber):
            prop = last_val.propagate_uncertainty(self.model.scalar_err_store)
            return {"ok": True, "kind": "dual", **prop, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(last_val, bool):
            return {"ok": True, "kind": "bool", "value": last_val, **extra, "latency_ms": round(dt_ms, 4)}
        if isinstance(last_val, float):
            out: dict[str, Any] = {"ok": True, "kind": "scalar", "value": last_val, **extra, "latency_ms": round(dt_ms, 4)}
            if last_expr is not None and self._is_bitwise_expr(last_expr):
                out["hex"] = f"0x{int(last_val) & 0xFFFFFFFF:08x}"
            return out
        return _err_response(CGRMError(code="ERR_DOMAIN", message="Unexpected DSL evaluation result type."))

    @staticmethod
    def _is_bitwise_expr(node: Any) -> bool:
        return (
            (isinstance(node, UnaryNode) and node.op == "bit_not")
            or (isinstance(node, BinaryNode) and node.op in ("bit_xor", "bit_and", "bit_or", "rotr32", "add_mod32"))
        )

    def _lookup_var(self, name: str, prefer_vector: bool, loop_vars: dict[str, float] | None = None) -> EvalValue:
        if not prefer_vector and loop_vars is not None and name in loop_vars:
            return loop_vars[name]
        canon = self._resolve_entity(name) or name.strip().lower()
        if prefer_vector:
            v = self.model.vec(canon)
            if v is not None:
                return v.to(dtype=torch.float64)
            raise _DomainError(
                f"Variable '{name}' is a scalar, not a Clifford vector in vault.",
                hint="Use an entity present in vault for dot/wedge/geo.",
            )

        if canon in self.model.scalar_store:
            val = float(self.model.scalar_store[canon][1])
            if canon in self.model.scalar_err_store:
                return DualNumber.variable(canon, val)
            return val
        v = self.model.vec(canon)
        if v is not None:
            return v.to(dtype=torch.float64)
        raise _DomainError(f"Variable '{name}' is not defined.", hint="Declare it first with assert.")

    @staticmethod
    def _is_scalar(val: EvalValue) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool)

    @staticmethod
    def _is_scalar_or_dual(val: EvalValue) -> bool:
        return isinstance(val, DualNumber) or (isinstance(val, (int, float)) and not isinstance(val, bool))

    @staticmethod
    def _to_u32(val: EvalValue, op: str) -> int:
        if not (isinstance(val, (int, float)) and not isinstance(val, bool)):
            raise _DomainError(f"Bitwise operator '{op}' requires an unsigned 32-bit integer operand.")
        fv = float(val)
        if not math.isfinite(fv) or fv != math.trunc(fv) or fv < 0 or fv > 0xFFFFFFFF:
            raise _DomainError(
                f"Bitwise operator '{op}' requires an integer in [0, 4294967295], got {val}.",
                hint="Pass exact unsigned 32-bit integers (0..4294967295).",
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
        if isinstance(result, DualNumber):
            prop = result.propagate_uncertainty(self.model.scalar_err_store)
            val_repr: Any = {"value": prop["value"], "err_rss": prop["err_rss"], "partials": prop["partials"]}
        elif isinstance(result, Multivector):
            val_repr = result.to_dict()
        elif isinstance(result, torch.Tensor):
            val_repr = {"vector_norm": round(float(torch.norm(result).item()), 6)}
        else:
            val_repr = result
        trace_log.append({
            "step": len(trace_log) + 1,
            "op": op,
            "expr": self._format_expr(node),
            "result": val_repr,
            "path": path,
        })

    def _eval_node(
        self,
        node: Any,
        prefer_vector: bool = False,
        trace_log: list[dict[str, Any]] | None = None,
        loop_vars: dict[str, float] | None = None,
    ) -> EvalValue:
        if isinstance(node, ConstNode):
            return float(node.v)
        if isinstance(node, IndexedVarNode):
            idx_val = self._eval_node(node.index, prefer_vector=False, trace_log=None, loop_vars=loop_vars)
            if not self._is_scalar(idx_val) or float(idx_val) != math.trunc(float(idx_val)) or float(idx_val) < 0:
                raise _DomainError(f"Index for '{node.base}[...]' must be a non-negative integer, got {idx_val}.")
            target_name = f"{node.base}{int(idx_val)}"
            res = self._lookup_var(target_name, prefer_vector=prefer_vector, loop_vars=None)
            path = "dual_cl001" if isinstance(res, DualNumber) else ("clifford_cl128" if isinstance(res, torch.Tensor) else "scalar_f64")
            self._record_trace(trace_log, "var", VarNode(name=target_name), res, path)
            return res
        if isinstance(node, VarNode):
            res = self._lookup_var(node.name, prefer_vector=prefer_vector, loop_vars=loop_vars)
            path = "dual_cl001" if isinstance(res, DualNumber) else ("clifford_cl128" if isinstance(res, torch.Tensor) else "scalar_f64")
            self._record_trace(trace_log, "var", node, res, path)
            return res
        if isinstance(node, UnaryNode):
            return self._eval_unary(node, prefer_vector=prefer_vector, trace_log=trace_log, loop_vars=loop_vars)
        if isinstance(node, BinaryNode):
            return self._eval_binary(node, prefer_vector=prefer_vector, trace_log=trace_log, loop_vars=loop_vars)
        raise _DomainError(f"Unsupported AST node: {type(node).__name__}")

    def _eval_unary(
        self,
        node: UnaryNode,
        prefer_vector: bool = False,
        trace_log: list[dict[str, Any]] | None = None,
        loop_vars: dict[str, float] | None = None,
    ) -> EvalValue:
        op = node.op
        child_pref = prefer_vector and op in ("neg", "inv", "rev")
        a = self._eval_node(node.a, prefer_vector=child_pref, trace_log=trace_log, loop_vars=loop_vars)
        res: EvalValue
        path = "dual_cl001" if isinstance(a, DualNumber) else ("clifford_cl128" if isinstance(a, (torch.Tensor, Multivector)) else "scalar_f64")
        if op == "neg":
            if isinstance(a, DualNumber):
                res = a.neg()
            elif self._is_scalar(a):
                res = -float(a)
            elif isinstance(a, torch.Tensor):
                res = -a
            else:
                raise _DomainError("Operator 'neg' requires a scalar or vector.")
        elif op == "abs":
            if isinstance(a, DualNumber):
                res = a.abs()
            elif self._is_scalar(a):
                res = abs(float(a))
            elif isinstance(a, torch.Tensor):
                res = float(torch.norm(a).item())
            else:
                raise _DomainError("Operator 'abs' requires a scalar or vector.")
        elif op == "not":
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
                res = a.inv()
            elif self._is_scalar(a):
                if float(a) == 0.0:
                    raise _DomainError("Division by zero in 'inv(0)'.", hint="Operand must be non-zero.")
                res = 1.0 / float(a)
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
                res = a
            else:
                raise _DomainError("Operator 'rev' requires a scalar, vector, or multivector.")
        elif op == "bit_not":
            res = float((~self._to_u32(a, op)) & 0xFFFFFFFF)
            path = "bitwise_u32"
        elif op in ("sqrt", "sin", "cos", "exp", "log"):
            if isinstance(a, DualNumber):
                res = getattr(a, op)()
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
                else:
                    res = getattr(math, op)(fa)
                    if not math.isfinite(res):
                        raise _DomainError(f"Operator '{op}' overflowed float64.")
            else:
                raise _DomainError(f"Operator '{op}' requires a scalar operand.")
        else:
            raise _DomainError(f"Unknown unary operator '{op}'.")
        self._record_trace(trace_log, op, node, res, path)
        return res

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

        if isinstance(a, Multivector) or isinstance(b, Multivector):
            raise _DomainError(
                f"Operator '{op}' does not accept a 'geo' multivector operand.",
                hint="Only 'rev' can wrap a 'geo' multivector, or use 'dot'/'wedge' for scalar results.",
            )

        res: EvalValue
        path = "scalar_f64"
        if op in ("add", "sub"):
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    da, db = DualNumber.lift(a), DualNumber.lift(b)
                    res = da.sub(db) if op == "sub" else da.add(db)
                    path = "dual_cl001"
                else:
                    fa, fb = float(a), float(b)
                    direct = fa - fb if op == "sub" else fa + fb
                    max_mag = max(abs(fa), abs(fb), 1.0)
                    path = "ieee754_f64_fallback" if (max_mag > 1e6 or abs(direct) < 1e-3 * max_mag) else "rotor_cl20"
                    res = self.model._rotor_add_sub(fa, fb, sub=(op == "sub"))
            elif isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                res = a + b if op == "add" else a - b
                path = "clifford_cl128"
            else:
                raise _DomainError(f"Operator '{op}' requires matching scalar or vector operands.")
        elif op == "mul":
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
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
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    res = DualNumber.lift(a).pow(b)
                    path = "dual_cl001"
                else:
                    try:
                        res_p = float(a) ** float(b)
                    except (ValueError, OverflowError, ZeroDivisionError) as exc:
                        raise _DomainError(f"Invalid power operation: {exc}") from exc
                    if isinstance(res_p, complex) or not math.isfinite(res_p):
                        raise _DomainError("Power operation produced a complex or non-finite value.")
                    res = float(res_p)
            else:
                raise _DomainError("Operator 'pow' requires two scalars.")
        elif op in ("bit_xor", "bit_and", "bit_or", "rotr32", "add_mod32"):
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
                fa = a.val if isinstance(a, DualNumber) else float(a)
                fb = b.val if isinstance(b, DualNumber) else float(b)
                if not (math.isfinite(fa) and math.isfinite(fb)):
                    raise _DomainError(f"Operator '{op}' received a non-finite scalar.")
                if op == "eq":
                    res = math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12)
                else:
                    res = fa < fb if op == "lt" else fa > fb
            else:
                raise _DomainError(f"Operator '{op}' requires two scalars.")
        else:
            raise _DomainError(f"Unknown binary operator '{op}'.")

        self._record_trace(trace_log, op, node, res, path)
        return res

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
