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
        try:
            val = self._eval_node(cmd.expr, prefer_vector=False)
        except _DomainError as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=exc.message, hint=exc.hint))
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            return _err_response(CGRMError(code="ERR_DOMAIN", message=f"Arithmetic domain error: {exc}"))

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(val, bool):
            return {"ok": True, "kind": "bool", "value": val, "latency_ms": round(dt_ms, 4)}
        if isinstance(val, DualNumber):
            prop = val.propagate_uncertainty(self.model.scalar_err_store)
            return {"ok": True, "kind": "dual", **prop, "latency_ms": round(dt_ms, 4)}
        if isinstance(val, float):
            if not math.isfinite(val):
                return _err_response(
                    CGRMError(code="ERR_DOMAIN", message="Evaluation produced a non-finite float64 result.")
                )
            return {"ok": True, "kind": "scalar", "value": val, "latency_ms": round(dt_ms, 4)}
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
            return {"ok": True, "kind": "multivector", "value": mv_dict, "latency_ms": round(dt_ms, 4)}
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
                "latency_ms": round(dt_ms, 4),
            }
        return _err_response(CGRMError(code="ERR_DOMAIN", message="Unexpected evaluation result type."))

    def _lookup_var(self, name: str, prefer_vector: bool) -> EvalValue:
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

    def _eval_node(self, node: ASTExpr, prefer_vector: bool = False) -> EvalValue:
        if isinstance(node, ConstNode):
            return float(node.v)
        if isinstance(node, VarNode):
            return self._lookup_var(node.name, prefer_vector=prefer_vector)
        if isinstance(node, UnaryNode):
            return self._eval_unary(node, prefer_vector=prefer_vector)
        if isinstance(node, BinaryNode):
            return self._eval_binary(node, prefer_vector=prefer_vector)
        raise _DomainError(f"Unsupported AST node: {type(node).__name__}")

    def _eval_unary(self, node: UnaryNode, prefer_vector: bool = False) -> EvalValue:
        op = node.op
        child_pref = prefer_vector and op in ("neg", "inv", "rev")
        a = self._eval_node(node.a, prefer_vector=child_pref)
        if op == "neg":
            if isinstance(a, DualNumber):
                return a.neg()
            if self._is_scalar(a):
                return -float(a)
            if isinstance(a, torch.Tensor):
                return -a
            raise _DomainError("Operator 'neg' requires a scalar or vector.")
        if op == "abs":
            if isinstance(a, DualNumber):
                return a.abs()
            if self._is_scalar(a):
                return abs(float(a))
            if isinstance(a, torch.Tensor):
                return float(torch.norm(a).item())
            raise _DomainError("Operator 'abs' requires a scalar or vector.")
        if op == "not":
            if isinstance(a, bool):
                return not a
            if isinstance(a, DualNumber):
                return not bool(a.val)
            if isinstance(a, float):
                if not math.isfinite(a):
                    raise _DomainError("Operator 'not' received a non-finite scalar.")
                return not bool(a)
            raise _DomainError("Operator 'not' requires a boolean or scalar.")
        if op == "inv":
            if isinstance(a, DualNumber):
                return a.inv()
            if self._is_scalar(a):
                if float(a) == 0.0:
                    raise _DomainError("Division by zero in 'inv(0)'.", hint="Operand must be non-zero.")
                return 1.0 / float(a)
            if isinstance(a, torch.Tensor):
                norm_sq = float((a @ a).item())
                if norm_sq == 0.0 or not math.isfinite(norm_sq):
                    raise _DomainError("Zero-norm or non-finite vector cannot be inverted.")
                return a / norm_sq
            raise _DomainError("Operator 'inv' requires a scalar or vector.")
        if op == "rev":
            if isinstance(a, Multivector):
                return Multivector(scalar=a.scalar, bivector=-a.bivector, reversed=not a.reversed)
            if self._is_scalar_or_dual(a) or isinstance(a, torch.Tensor):
                return a
            raise _DomainError("Operator 'rev' requires a scalar, vector, or multivector.")
        if op in ("sqrt", "sin", "cos", "exp", "log"):
            if isinstance(a, DualNumber):
                return getattr(a, op)()
            if self._is_scalar(a):
                fa = float(a)
                if op == "sqrt":
                    if fa < 0.0:
                        raise _DomainError("sqrt() requires a non-negative operand.")
                    return math.sqrt(fa)
                if op == "log":
                    if fa <= 0.0:
                        raise _DomainError("log() requires a strictly positive operand.")
                    return math.log(fa)
                res = getattr(math, op)(fa)
                if not math.isfinite(res):
                    raise _DomainError(f"Operator '{op}' overflowed float64.")
                return res
            raise _DomainError(f"Operator '{op}' requires a scalar operand.")
        raise _DomainError(f"Unknown unary operator '{op}'.")

    def _eval_binary(self, node: BinaryNode, prefer_vector: bool = False) -> EvalValue:
        op = node.op
        if op in ("dot", "wedge", "geo"):
            a = self._eval_node(node.a, prefer_vector=True)
            b = self._eval_node(node.b, prefer_vector=True)
            if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
                raise _DomainError(f"Operator '{op}' requires two Clifford vectors.")
            if not (bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(b).all().item())):
                raise _DomainError(f"Operator '{op}' received a non-finite vector.")
            if op == "dot":
                res = float((a @ b).item())
                if not math.isfinite(res):
                    raise _DomainError("Dot product overflowed float64.")
                return res
            biv = torch.outer(a, b) - torch.outer(b, a)
            if not bool(torch.isfinite(biv).all().item()):
                raise _DomainError(f"Operator '{op}' bivector overflowed float64.")
            if op == "wedge":
                res = float(torch.norm(biv).item() / math.sqrt(2.0))
                if not math.isfinite(res):
                    raise _DomainError("Wedge product norm overflowed float64.")
                return res
            return Multivector(scalar=float((a @ b).item()), bivector=0.5 * biv, reversed=False)

        if op in ("add", "sub"):
            a = self._eval_node(node.a, prefer_vector=prefer_vector)
            b = self._eval_node(node.b, prefer_vector=prefer_vector)
        elif op == "mul" and prefer_vector:
            # In vector context, allow scalar * vector where scalar may be ConstNode or scalar-only var
            a = self._eval_node(node.a, prefer_vector=isinstance(node.a, VarNode) and self.model.vec(node.a.name) is not None and not isinstance(node.b, VarNode))
            b = self._eval_node(node.b, prefer_vector=not isinstance(a, torch.Tensor))
        else:
            a = self._eval_node(node.a, prefer_vector=False)
            b = self._eval_node(node.b, prefer_vector=False)

        if isinstance(a, Multivector) or isinstance(b, Multivector):
            raise _DomainError(
                f"Operator '{op}' does not accept a 'geo' multivector operand.",
                hint="Only 'rev' can wrap a 'geo' multivector, or use 'dot'/'wedge' for scalar results.",
            )

        if op in ("add", "sub"):
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    da, db = DualNumber.lift(a), DualNumber.lift(b)
                    return da.sub(db) if op == "sub" else da.add(db)
                return self.model._rotor_add_sub(float(a), float(b), sub=(op == "sub"))
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                return a + b if op == "add" else a - b
            raise _DomainError(f"Operator '{op}' requires matching scalar or vector operands.")

        if op == "mul":
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    return DualNumber.lift(a).mul(b)
                res = float(a) * float(b)
                if not math.isfinite(res):
                    raise _DomainError("Multiplication overflowed float64.")
                return res
            if self._is_scalar(a) and isinstance(b, torch.Tensor):
                res = float(a) * b
                if not bool(torch.isfinite(res).all().item()):
                    raise _DomainError("Scalar-vector multiplication overflowed float64.")
                return res
            if isinstance(a, torch.Tensor) and self._is_scalar(b):
                res = a * float(b)
                if not bool(torch.isfinite(res).all().item()):
                    raise _DomainError("Vector-scalar multiplication overflowed float64.")
                return res
            raise _DomainError("Operator 'mul' requires scalars or scalar × vector.")

        if op == "div":
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    return DualNumber.lift(a).div(b)
                if float(b) == 0.0:
                    raise _DomainError("Division by zero.", hint="Ensure divisor is non-zero.")
                res = float(a) / float(b)
                if not math.isfinite(res):
                    raise _DomainError("Division overflowed float64.")
                return res
            raise _DomainError("Operator 'div' requires two scalars.")

        if op == "pow":
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                if isinstance(a, DualNumber) or isinstance(b, DualNumber):
                    return DualNumber.lift(a).pow(b)
                try:
                    res = float(a) ** float(b)
                except (ValueError, OverflowError, ZeroDivisionError) as exc:
                    raise _DomainError(f"Invalid power operation: {exc}") from exc
                if isinstance(res, complex) or not math.isfinite(res):
                    raise _DomainError("Power operation produced a complex or non-finite value.")
                return float(res)
            raise _DomainError("Operator 'pow' requires two scalars.")

        if op in ("and", "or"):
            if isinstance(a, (bool, float, DualNumber)) and isinstance(b, (bool, float, DualNumber)):
                va = a.val if isinstance(a, DualNumber) else a
                vb = b.val if isinstance(b, DualNumber) else b
                if (isinstance(va, float) and not math.isfinite(va)) or (isinstance(vb, float) and not math.isfinite(vb)):
                    raise _DomainError(f"Operator '{op}' received a non-finite scalar.")
                return (bool(va) and bool(vb)) if op == "and" else (bool(va) or bool(vb))
            raise _DomainError(f"Operator '{op}' requires boolean or scalar operands.")

        if op in ("eq", "lt", "gt"):
            if self._is_scalar_or_dual(a) and self._is_scalar_or_dual(b):
                fa = a.val if isinstance(a, DualNumber) else float(a)
                fb = b.val if isinstance(b, DualNumber) else float(b)
                if not (math.isfinite(fa) and math.isfinite(fb)):
                    raise _DomainError(f"Operator '{op}' received a non-finite scalar.")
                if op == "eq":
                    return math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-12)
                return fa < fb if op == "lt" else fa > fb
            raise _DomainError(f"Operator '{op}' requires two scalars.")

        raise _DomainError(f"Unknown binary operator '{op}'.")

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
