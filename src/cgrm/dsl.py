"""Safe, deterministic compact DSL parser compiling directly into CGRM ASTExpr nodes.

Zero Python eval() or exec(). Supports:
  - Decimal numbers, scientific notation, and 32-bit hex literals (0x6a09e667)
  - Identifiers (Unicode/Spanish friendly) and indexed variable lookup (k[i] -> k0, k1, ...)
  - Standard precedence: ** (pow), unary (-, ~, not), (*, /), (+, -), &, ^, |, (==, <, >), and, or
  - Unary/binary/variadic function calls: sqrt, sin, cos, tan, exp, log, log10, asin, acos, atan,
    atan2, sinh, cosh, tanh, asinh, acosh, atanh, gamma, erf, erfc, abs, min, max, inv, rev, bit_not,
    pow, rotr32, dot, wedge, geo, add_mod32, bit_xor, bit_and, bit_or
  - Lists of data [1.2, 1.4], element by element arithmetic, x[i], and functions of lists: len, sum, mean, median,
    stdev, variance, pstdev, pvariance, sem, min, max, fit_line, fit_poly, fit_curve, t_test, t_test_pooled,
    t_test_paired, chi2_test, anova
  - Known laws: law(pendulum, g, L=L, T=T), with the laws of laws.json
  - Multi-statement programs separated by ';' or newlines with assignments (`var = expr`)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from cgrm.schema import MAX_LIST, ASTExpr, BinaryNode, ConstNode, UnaryNode, VarNode

_UNARY_FUNCS = frozenset({
    "neg", "not", "abs", "inv", "rev", "sqrt", "sin", "cos", "tan", "exp", "log", "log10", "bit_not",
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "gamma", "erf", "erfc",
})
_BINARY_FUNCS = frozenset({"pow", "rotr32", "dot", "wedge", "geo", "atan2"})
_VARIADIC_FUNCS = frozenset({"add_mod32", "bit_xor", "bit_and", "bit_or", "min", "max"})
# Functions of lists of data, with the number of arguments. min and max take a list or several numbers.
_DATA_FUNCS = {
    "len": 1, "sum": 1, "mean": 1, "median": 1, "stdev": 1, "variance": 1, "pstdev": 1, "pvariance": 1, "sem": 1,
    "fit_line": 2, "fit_poly": 3, "t_test": 2, "t_test_pooled": 2, "t_test_paired": 2, "chi2_test": 2, "anova": None,
}
_FIT_CURVE_USAGE = "fit_curve(y, model, a=1, b=2) expects the y data, a model that uses the x data, and starting values."
_LAW_USAGE = "law(name, wanted, symbol=value, ...) expects the name of a law first, as in law(pendulum, g, L=L, T=T)."
MAX_FIT_PARAMS = 10

# Names a model may know from other languages, and what to write here.
_OTHER_NAMES = {
    "arcsin": "asin", "arccos": "acos", "arctan": "atan", "arctan2": "atan2",
    "arcsinh": "asinh", "arccosh": "acosh", "arctanh": "atanh",
    "ln": "log (natural logarithm)", "log2": "log(x) / log(2)", "cbrt": "x**(1/3)",
    "factorial": "gamma(n + 1)", "tgamma": "gamma",
    "avg": "mean", "average": "mean", "count": "len", "stderr": "sem",
    **dict.fromkeys(("std", "sd", "stddev"), "stdev (sample, n - 1) or pstdev (population, n)"),
    "var": "variance (sample, n - 1) or pvariance (population, n)",
    **dict.fromkeys(("linregress", "linreg", "corr", "corrcoef", "pearsonr"), "fit_line(x, y), which also gives r"),
    "polyfit": "fit_poly(x, y, degree)", "curve_fit": "fit_curve(y, model, a=1, b=2)",
    **dict.fromkeys(("ttest", "ttest_ind", "ttest_1samp"), "t_test"), "ttest_rel": "t_test_paired",
    "chisquare": "chi2_test(observed, expected)",
}

_TOKEN_RX = re.compile(
    r"""
    (?P<WS>[ \t\r]+)
    | (?P<SEP>[;\n]+)
    | (?P<STR>"[^"\n]{1,64}"|'[^'\n]{1,64}')
    | (?P<HEX>0[xX][0-9a-fA-F]+)
    | (?P<NUM>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
    | (?P<OP>\*\*|==|<=|>=|[+\-*/^&|~<>()\[\],=])
    | (?P<IDENT>[^\W\d]\w*)
    """,
    re.VERBOSE,
)


# Parsing and evaluation are recursive, so both dimensions of an expression are bounded.
MAX_NESTING = 64  # parentheses, calls, indexes, signs and powers inside one another
MAX_CHAIN = 256  # depth of the parsed tree, which a chain such as a + b + c + ... also adds to


class DSLSyntaxError(ValueError):
    """Raised when compact DSL syntax is invalid."""


@dataclass(frozen=True)
class IndexedVarNode:
    """Internal AST extension for dynamic indexed scalar lookup (e.g., k[i] -> k0, k1, ...)."""

    base: str
    index: Any  # ASTExpr | IndexedVarNode


@dataclass(frozen=True)
class MolarMassNode:
    """Scientific DSL node: molar_mass("H2O") or molar_mass(H2O) -> SI kg/mol."""

    formula: str


@dataclass(frozen=True)
class SolveNode:
    """Scientific DSL node: solve(expr, var, x0) -> Newton-Raphson root via Cl(0,0,1) dual derivatives."""

    expr: Any
    var: str
    x0: Any


@dataclass(frozen=True)
class IntegrateNode:
    """Scientific DSL node: integrate(expr, var, a, b) -> composite 16-point Gauss-Legendre quadrature."""

    expr: Any
    var: str
    a: Any
    b: Any


@dataclass(frozen=True)
class ListNode:
    """List of data written in the code: [1.2, 1.4, x]."""

    items: tuple[Any, ...]


@dataclass(frozen=True)
class DataCallNode:
    """Function of lists of data: mean(x), fit_line(x, y), t_test(a, b)."""

    name: str
    args: tuple[Any, ...]


@dataclass(frozen=True)
class FitCurveNode:
    """fit_curve(y, model, a=1, b=2) -> least-squares fit of any expression with named parameters."""

    y: Any
    model: Any
    start: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class LawNode:
    """law(pendulum, g, L=L, T=T) -> a law of the library, solved for g. Arguments without a symbol have None."""

    name: str
    args: tuple[tuple[str | None, Any], ...]


@dataclass(frozen=True)
class DSLStatement:
    target: str | None  # Variable name to bind, or None for expression statement
    expr: Any  # ASTExpr (may contain IndexedVarNode)


def _tokenize(src: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _TOKEN_RX.match(src, pos)
        if not m:
            snippet = src[pos : pos + 20]
            raise DSLSyntaxError(f"Unexpected character near '{snippet}'.")
        kind = m.lastgroup
        val = m.group()
        pos = m.end()
        if kind == "WS":
            continue
        if kind == "IDENT" and not (val[0].isalpha() or val[0] == "_"):
            raise DSLSyntaxError(f"Unexpected character near '{val[:20]}'.")
        if kind == "IDENT" and len(val) > 64:
            raise DSLSyntaxError(f"The name '{val[:20]}...' is longer than 64 characters.")
        if kind == "IDENT" and val in ("and", "or", "not"):
            tokens.append(("KW", val))
        else:
            tokens.append((kind or "", val))
    tokens.append(("EOF", ""))
    return tokens


def _check_chain(root: Any) -> None:
    """Reject a tree too deep to evaluate recursively. Walks it with an explicit stack."""
    pending = [(root, 1)]
    while pending:
        node, depth = pending.pop()
        if depth > MAX_CHAIN:
            raise DSLSyntaxError(
                f"Expression length limit exceeded ({MAX_CHAIN} chained operations). "
                "Split it into assignments separated by ';'."
            )
        if isinstance(node, UnaryNode):
            children = (node.a,)
        elif isinstance(node, BinaryNode):
            children = (node.a, node.b)
        elif isinstance(node, IndexedVarNode):
            children = (node.index,)
        elif isinstance(node, SolveNode):
            children = (node.expr, node.x0)
        elif isinstance(node, IntegrateNode):
            children = (node.expr, node.a, node.b)
        elif isinstance(node, ListNode):
            children = node.items
        elif isinstance(node, DataCallNode):
            children = node.args
        elif isinstance(node, FitCurveNode):
            children = (node.y, node.model, *(x0 for _, x0 in node.start))
        elif isinstance(node, LawNode):
            children = tuple(value for _, value in node.args)
        else:
            children = ()
        pending.extend((child, depth + 1) for child in children)


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.nesting = 0

    def _peek(self, offset: int = 0) -> tuple[str, str]:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else ("EOF", "")

    def _eat(self, kind: str | None = None, val: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if kind is not None and tok[0] != kind:
            raise DSLSyntaxError(f"Expected {kind}, got '{tok[1]}'." if tok[1] else f"Expected {kind}, got the end of the code.")
        if val is not None and tok[1] != val:
            raise DSLSyntaxError(f"Expected '{val}', got '{tok[1]}'.")
        self.pos += 1
        return tok

    def parse_program(self) -> list[DSLStatement]:
        stmts: list[DSLStatement] = []
        while self._peek()[0] == "SEP":
            self._eat("SEP")
        while self._peek()[0] != "EOF":
            stmts.append(self._parse_statement())
            _check_chain(stmts[-1].expr)
            if self._peek()[0] == "SEP":
                while self._peek()[0] == "SEP":
                    self._eat("SEP")
            elif self._peek()[0] != "EOF":
                raise DSLSyntaxError(f"Expected ';' or newline, got '{self._peek()[1]}'.")
        if not stmts:
            raise DSLSyntaxError("Empty DSL code block.")
        return stmts

    def _parse_statement(self) -> DSLStatement:
        if self._peek(0)[0] == "IDENT" and self._peek(1) == ("OP", "="):
            target = self._eat("IDENT")[1]
            self._eat("OP", "=")
            return DSLStatement(target=target, expr=self._parse_or())
        return DSLStatement(target=None, expr=self._parse_or())

    def _parse_or(self) -> Any:
        node = self._parse_and()
        while self._peek() == ("KW", "or"):
            self._eat("KW", "or")
            node = BinaryNode.model_construct(t="bin", op="or", a=node, b=self._parse_and())
        return node

    def _parse_and(self) -> Any:
        node = self._parse_cmp()
        while self._peek() == ("KW", "and"):
            self._eat("KW", "and")
            node = BinaryNode.model_construct(t="bin", op="and", a=node, b=self._parse_cmp())
        return node

    def _parse_cmp(self) -> Any:
        node = self._parse_bitor()
        while self._peek()[0] == "OP" and self._peek()[1] in ("==", "<", ">"):
            op_tok = self._eat("OP")[1]
            op_map = {"==": "eq", "<": "lt", ">": "gt"}
            node = BinaryNode.model_construct(t="bin", op=op_map[op_tok], a=node, b=self._parse_bitor())
        return node

    def _parse_bitor(self) -> Any:
        node = self._parse_bitxor()
        while self._peek() == ("OP", "|"):
            self._eat("OP", "|")
            node = BinaryNode.model_construct(t="bin", op="bit_or", a=node, b=self._parse_bitxor())
        return node

    def _parse_bitxor(self) -> Any:
        node = self._parse_bitand()
        while self._peek() == ("OP", "^"):
            self._eat("OP", "^")
            node = BinaryNode.model_construct(t="bin", op="bit_xor", a=node, b=self._parse_bitand())
        return node

    def _parse_bitand(self) -> Any:
        node = self._parse_add()
        while self._peek() == ("OP", "&"):
            self._eat("OP", "&")
            node = BinaryNode.model_construct(t="bin", op="bit_and", a=node, b=self._parse_add())
        return node

    def _parse_add(self) -> Any:
        node = self._parse_mul()
        while self._peek()[0] == "OP" and self._peek()[1] in ("+", "-"):
            op = "add" if self._eat("OP")[1] == "+" else "sub"
            node = BinaryNode.model_construct(t="bin", op=op, a=node, b=self._parse_mul())
        return node

    def _parse_mul(self) -> Any:
        node = self._parse_unary()
        while self._peek()[0] == "OP" and self._peek()[1] in ("*", "/"):
            op = "mul" if self._eat("OP")[1] == "*" else "div"
            node = BinaryNode.model_construct(t="bin", op=op, a=node, b=self._parse_unary())
        return node

    def _parse_unary(self) -> Any:
        # Every recursive path of the grammar goes through here, so this is where nesting is counted.
        self.nesting += 1
        if self.nesting > MAX_NESTING:
            raise DSLSyntaxError(
                f"Expression nesting limit exceeded ({MAX_NESTING} levels). Split it into assignments separated by ';'."
            )
        tok = self._peek()
        node: Any
        if tok == ("OP", "-"):
            self._eat("OP", "-")
            node = UnaryNode.model_construct(t="un", op="neg", a=self._parse_unary())
        elif tok == ("OP", "+"):
            self._eat("OP", "+")
            node = self._parse_unary()
        elif tok == ("OP", "~"):
            self._eat("OP", "~")
            node = UnaryNode.model_construct(t="un", op="bit_not", a=self._parse_unary())
        elif tok == ("KW", "not"):
            self._eat("KW", "not")
            node = UnaryNode.model_construct(t="un", op="not", a=self._parse_unary())
        else:
            node = self._parse_pow()
        self.nesting -= 1
        return node

    def _parse_pow(self) -> Any:
        base = self._parse_primary()
        if self._peek() == ("OP", "**"):
            self._eat("OP", "**")
            return BinaryNode.model_construct(t="bin", op="pow", a=base, b=self._parse_unary())
        return base

    def _parse_primary(self) -> Any:
        kind, val = self._peek()
        if kind == "HEX":
            self._eat("HEX")
            if int(val, 16) >= 1 << 64:
                raise DSLSyntaxError(f"Hex number '{val}' is longer than 64 bits.")
            return ConstNode(v=float(int(val, 16)))
        if kind == "NUM":
            self._eat("NUM")
            if math.isinf(float(val)):
                raise DSLSyntaxError(f"Number '{val}' is too large for float64.")
            return ConstNode(v=float(val))
        if kind == "OP" and val == "(":
            self._eat("OP", "(")
            node = self._parse_or()
            self._eat("OP", ")")
            return node
        if kind == "OP" and val == "[":
            self._eat("OP", "[")
            items = self._parse_args("]")
            if not 1 <= len(items) <= MAX_LIST:
                raise DSLSyntaxError(f"A list needs 1 to {MAX_LIST} values, got {len(items)}.")
            if any(isinstance(x, ListNode) for x in items):
                raise DSLSyntaxError("Lists inside lists are not supported.")
            return ListNode(items=tuple(items))
        if kind == "IDENT":
            name = self._eat("IDENT")[1]
            # Function call
            if self._peek() == ("OP", "("):
                return self._parse_call(name)
            # Indexed variable lookup: k[i] -> resolves to k{int(i)}
            if self._peek() == ("OP", "["):
                self._eat("OP", "[")
                idx_expr = self._parse_add()
                self._eat("OP", "]")
                return IndexedVarNode(base=name, index=idx_expr)
            return VarNode.model_construct(t="var", name=name)  # checked by the tokenizer
        raise DSLSyntaxError(f"Unexpected token {kind} ('{val}').")

    def _parse_args(self, closing: str) -> list[Any]:
        args: list[Any] = []
        if self._peek() != ("OP", closing):
            args.append(self._parse_or())
            while self._peek() == ("OP", ","):
                self._eat("OP", ",")
                args.append(self._parse_or())
        self._eat("OP", closing)
        return args

    def _parse_fit_curve(self) -> FitCurveNode:
        data: list[Any] = []
        start: list[tuple[str, Any]] = []
        while True:
            if self._peek(0)[0] == "IDENT" and self._peek(1) == ("OP", "="):
                name = self._eat("IDENT")[1]
                self._eat("OP", "=")
                start.append((name, self._parse_or()))
            elif start:
                raise DSLSyntaxError(_FIT_CURVE_USAGE)
            else:
                data.append(self._parse_or())
            if self._peek() != ("OP", ","):
                break
            self._eat("OP", ",")
        self._eat("OP", ")")
        names = {name for name, _ in start}
        if len(data) != 2 or not 1 <= len(start) <= MAX_FIT_PARAMS or len(names) != len(start):
            raise DSLSyntaxError(_FIT_CURVE_USAGE)
        return FitCurveNode(y=data[0], model=data[1], start=tuple(start))

    def _parse_law(self) -> LawNode:
        tok = self._peek()
        if tok[0] not in ("IDENT", "STR"):
            raise DSLSyntaxError(_LAW_USAGE)
        self._eat()
        name = tok[1].strip("\"'")
        args: list[tuple[str | None, Any]] = []
        while self._peek() == ("OP", ","):
            self._eat("OP", ",")
            key = None
            if self._peek(0)[0] == "IDENT" and self._peek(1) == ("OP", "="):
                key = self._eat("IDENT")[1]
                self._eat("OP", "=")
            if key is None and self._peek()[0] == "STR" and self._peek()[1][1:-1].isidentifier():
                args.append((key, VarNode(name=self._eat("STR")[1][1:-1])))  # law("pendulum", "g", ...)
            else:
                args.append((key, self._parse_or()))
        self._eat("OP", ")")
        return LawNode(name=name, args=tuple(args))

    def _parse_call(self, name: str) -> Any:
        self._eat("OP", "(")
        if name == "molar_mass":
            tok = self._peek()
            if tok[0] == "STR":
                formula = self._eat("STR")[1][1:-1]
            elif tok[0] == "IDENT":
                formula = self._eat("IDENT")[1]
            else:
                raise DSLSyntaxError("molar_mass() expects a chemical formula like molar_mass(H2O) or molar_mass(\"Ca(OH)2\").")
            self._eat("OP", ")")
            return MolarMassNode(formula=formula)

        if name == "fit_curve":
            return self._parse_fit_curve()
        if name == "law":
            return self._parse_law()
        args = self._parse_args(")")

        if name == "solve":
            if len(args) != 3 or not isinstance(args[1], VarNode):
                raise DSLSyntaxError("solve(expr, var, x0) expects 3 arguments with a variable name as 2nd argument.")
            return SolveNode(expr=args[0], var=args[1].name, x0=args[2])
        if name == "integrate":
            if len(args) != 4 or not isinstance(args[1], VarNode):
                raise DSLSyntaxError("integrate(expr, var, a, b) expects 4 arguments with a variable name as 2nd argument.")
            return IntegrateNode(expr=args[0], var=args[1].name, a=args[2], b=args[3])

        if name in _UNARY_FUNCS:
            if len(args) != 1:
                raise DSLSyntaxError(f"Function '{name}' expects 1 argument, got {len(args)}.")
            return UnaryNode.model_construct(t="un", op=name, a=args[0])
        if name in _BINARY_FUNCS:
            if len(args) != 2:
                raise DSLSyntaxError(f"Function '{name}' expects 2 arguments, got {len(args)}.")
            return BinaryNode.model_construct(t="bin", op=name, a=args[0], b=args[1])
        if name in _DATA_FUNCS:
            expected = _DATA_FUNCS[name]
            if len(args) != expected if expected is not None else len(args) < 2:
                wanted = "2 or more" if expected is None else expected
                raise DSLSyntaxError(f"Function '{name}' expects {wanted} arguments, got {len(args)}.")
            return DataCallNode(name=name, args=tuple(args))
        if name in ("min", "max") and len(args) == 1:
            return DataCallNode(name=name, args=tuple(args))
        if name in _VARIADIC_FUNCS:
            if len(args) < 2:
                raise DSLSyntaxError(f"Function '{name}' expects at least 2 arguments, got {len(args)}.")
            acc = args[0]
            for nxt in args[1:]:
                acc = BinaryNode.model_construct(t="bin", op=name, a=acc, b=nxt)
            return acc
        if name in _OTHER_NAMES:
            raise DSLSyntaxError(f"Unknown DSL function '{name}'. Use {_OTHER_NAMES[name]}.")
        raise DSLSyntaxError(
            f"Unknown DSL function '{name}'. Supported: {sorted(_UNARY_FUNCS | _BINARY_FUNCS | _VARIADIC_FUNCS | _DATA_FUNCS.keys() | {'molar_mass', 'solve', 'integrate', 'fit_curve', 'law'})}"
        )


def parse_dsl_program(code: str) -> list[DSLStatement]:
    """Compile a compact CGRM DSL string into a sequence of safe AST statements."""
    if not isinstance(code, str) or not code.strip():
        raise DSLSyntaxError("DSL 'code' must be a non-empty string.")
    if len(code) > 4096:
        raise DSLSyntaxError("DSL 'code' exceeds maximum allowed length (4096 chars).")
    return _Parser(_tokenize(code)).parse_program()
