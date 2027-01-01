//! Safe, deterministic compact DSL parser compiling directly into CGRM AST nodes (zero eval/exec).

use crate::schema::{AstExpr, MAX_LIST};

const UNARY_FUNCS: &[&str] = &[
    "neg", "not", "abs", "inv", "rev", "sqrt", "sin", "cos", "tan", "exp", "log", "log10", "bit_not",
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "gamma", "erf", "erfc",
];
const BINARY_FUNCS: &[&str] = &["pow", "rotr32", "dot", "wedge", "geo", "atan2"];
const VARIADIC_FUNCS: &[&str] = &["add_mod32", "bit_xor", "bit_and", "bit_or", "min", "max"];

/// Functions of lists of data, with the number of arguments; anova takes 2 or more. min and max take a list
/// or several numbers.
const DATA_FUNCS: &[(&str, usize)] = &[
    ("len", 1),
    ("sum", 1),
    ("mean", 1),
    ("median", 1),
    ("stdev", 1),
    ("variance", 1),
    ("pstdev", 1),
    ("pvariance", 1),
    ("sem", 1),
    ("fit_line", 2),
    ("fit_poly", 3),
    ("t_test", 2),
    ("t_test_pooled", 2),
    ("t_test_paired", 2),
    ("chi2_test", 2),
    ("anova", 0),
];
const FIT_CURVE_USAGE: &str =
    "fit_curve(y, model, a=1, b=2) expects the y data, a model that uses the x data, and starting values.";
const MAX_FIT_PARAMS: usize = 10;
const LAW_USAGE: &str =
    "law(name, wanted, symbol=value, ...) expects the name of a law first, as in law(pendulum, g, L=L, T=T).";

const STDEV: &str = "stdev (sample, n - 1) or pstdev (population, n)";
const FIT_LINE: &str = "fit_line(x, y), which also gives r";

/// Names a model may know from other languages, and what to write here.
const OTHER_NAMES: &[(&str, &str)] = &[
    ("arcsin", "asin"),
    ("arccos", "acos"),
    ("arctan", "atan"),
    ("arctan2", "atan2"),
    ("arcsinh", "asinh"),
    ("arccosh", "acosh"),
    ("arctanh", "atanh"),
    ("ln", "log (natural logarithm)"),
    ("log2", "log(x) / log(2)"),
    ("cbrt", "x**(1/3)"),
    ("factorial", "gamma(n + 1)"),
    ("tgamma", "gamma"),
    ("avg", "mean"),
    ("average", "mean"),
    ("count", "len"),
    ("stderr", "sem"),
    ("std", STDEV),
    ("sd", STDEV),
    ("stddev", STDEV),
    ("var", "variance (sample, n - 1) or pvariance (population, n)"),
    ("linregress", FIT_LINE),
    ("linreg", FIT_LINE),
    ("corr", FIT_LINE),
    ("corrcoef", FIT_LINE),
    ("pearsonr", FIT_LINE),
    ("polyfit", "fit_poly(x, y, degree)"),
    ("curve_fit", "fit_curve(y, model, a=1, b=2)"),
    ("ttest", "t_test"),
    ("ttest_ind", "t_test"),
    ("ttest_1samp", "t_test"),
    ("ttest_rel", "t_test_paired"),
    ("chisquare", "chi2_test(observed, expected)"),
];

#[derive(Debug, Clone)]
pub enum DslExpr {
    Ast(AstExpr),
    IndexedVar { base: String, index: Box<DslExpr> },
    MolarMass { formula: String },
    Solve { expr: Box<DslExpr>, var: String, x0: Box<DslExpr> },
    Integrate { expr: Box<DslExpr>, var: String, a: Box<DslExpr>, b: Box<DslExpr> },
    /// List of data written in the code: `[1.2, 1.4, x]`
    List(Vec<DslExpr>),
    /// Function of lists of data: `mean(x)`, `fit_line(x, y)`, `t_test(a, b)`
    DataCall { name: String, args: Vec<DslExpr> },
    /// `fit_curve(y, model, a=1, b=2)`: least-squares fit of any expression with named parameters
    FitCurve { y: Box<DslExpr>, model: Box<DslExpr>, start: Vec<(String, DslExpr)> },
    /// `law(pendulum, g, L=L, T=T)`: a law of the library, solved for g. Arguments without a symbol have `None`.
    Law { name: String, args: Vec<(Option<String>, DslExpr)> },
    Un { op: String, a: Box<DslExpr> },
    Bin { op: String, a: Box<DslExpr>, b: Box<DslExpr> },
}

#[derive(Debug, Clone)]
pub struct DslStatement {
    pub target: Option<String>,
    pub expr: DslExpr,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Hex(u64),
    Num(f64),
    Str(String),
    Ident(String),
    Kw(String),
    Op(String),
    Sep,
    Eof,
}

impl std::fmt::Display for Tok {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hex(v) => write!(f, "0x{v:x}"),
            Self::Num(v) => write!(f, "{v}"),
            Self::Str(s) => write!(f, "\"{s}\""),
            Self::Ident(s) | Self::Kw(s) | Self::Op(s) => f.write_str(s),
            Self::Sep => f.write_str(";"),
            Self::Eof => f.write_str("the end of the code"),
        }
    }
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut out = Vec::new();

    while i < n {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            continue;
        }
        if c == ';' || c == '\n' {
            out.push(Tok::Sep);
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            i += 1;
            let start = i;
            while i < n && chars[i] != c && chars[i] != '\n' {
                i += 1;
            }
            if i >= n || chars[i] != c {
                return Err("Unclosed string literal in DSL.".into());
            }
            let s: String = chars[start..i].iter().collect();
            i += 1;
            if s.is_empty() || s.len() > 64 {
                return Err("String literal in DSL must be 1..64 characters.".into());
            }
            out.push(Tok::Str(s));
            continue;
        }
        if c == '0' && i + 1 < n && (chars[i + 1] == 'x' || chars[i + 1] == 'X') {
            i += 2;
            let start = i;
            while i < n && chars[i].is_ascii_hexdigit() {
                i += 1;
            }
            if i == start {
                return Err("Invalid hex literal '0x'.".into());
            }
            let s: String = chars[start..i].iter().collect();
            let v = u64::from_str_radix(&s, 16).map_err(|_| format!("Hex number '0x{s}' is longer than 64 bits."))?;
            out.push(Tok::Hex(v));
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) {
            let start = i;
            while i < n && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            if i < n && (chars[i] == 'e' || chars[i] == 'E') {
                i += 1;
                if i < n && (chars[i] == '+' || chars[i] == '-') {
                    i += 1;
                }
                while i < n && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let s: String = chars[start..i].iter().collect();
            let v: f64 = s.parse().map_err(|_| format!("Invalid number '{s}'."))?;
            if !v.is_finite() {
                return Err(format!("Number '{s}' is too large for float64."));
            }
            out.push(Tok::Num(v));
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < n && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            if i - start > 64 {
                let first: String = s.chars().take(20).collect();
                return Err(format!("The name '{first}...' is longer than 64 characters."));
            }
            if matches!(s.as_str(), "and" | "or" | "not") {
                out.push(Tok::Kw(s));
            } else {
                out.push(Tok::Ident(s));
            }
            continue;
        }
        if i + 1 < n {
            let pair: String = [chars[i], chars[i + 1]].iter().collect();
            if matches!(pair.as_str(), "**" | "==" | "<=" | ">=") {
                out.push(Tok::Op(pair));
                i += 2;
                continue;
            }
        }
        if "+-*/^&|~<>()[],=".contains(c) {
            out.push(Tok::Op(c.to_string()));
            i += 1;
            continue;
        }
        return Err(format!("Unexpected character '{c}' in DSL."));
    }
    out.push(Tok::Eof);
    Ok(out)
}

/// Parsing and evaluation are recursive, so both dimensions of an expression are bounded.
/// Nesting counts parentheses, calls, indexes, signs and powers inside one another.
const MAX_NESTING: usize = 64;
/// Depth of the parsed tree, which a chain such as `a + b + c + ...` also adds to.
const MAX_CHAIN: usize = 256;

/// Reject a tree too deep to evaluate recursively. Walks it with an explicit stack.
fn check_chain(root: &DslExpr) -> Result<(), String> {
    let mut pending = vec![(root, 1usize)];
    while let Some((node, depth)) = pending.pop() {
        if depth > MAX_CHAIN {
            return Err(format!(
                "Expression length limit exceeded ({MAX_CHAIN} chained operations). Split it into assignments separated by ';'."
            ));
        }
        let children: Vec<&DslExpr> = match node {
            DslExpr::Un { a, .. } => vec![&**a],
            DslExpr::Bin { a, b, .. } => vec![&**a, &**b],
            DslExpr::IndexedVar { index, .. } => vec![&**index],
            DslExpr::Solve { expr, x0, .. } => vec![&**expr, &**x0],
            DslExpr::Integrate { expr, a, b, .. } => vec![&**expr, &**a, &**b],
            DslExpr::List(items) | DslExpr::DataCall { args: items, .. } => items.iter().collect(),
            DslExpr::FitCurve { y, model, start } => {
                [&**y, &**model].into_iter().chain(start.iter().map(|(_, x0)| x0)).collect()
            }
            DslExpr::Law { args, .. } => args.iter().map(|(_, value)| value).collect(),
            DslExpr::Ast(_) | DslExpr::MolarMass { .. } => vec![],
        };
        pending.extend(children.into_iter().map(|child| (child, depth + 1)));
    }
    Ok(())
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
    nesting: usize,
}

impl Parser {
    fn peek(&self, off: usize) -> &Tok {
        self.toks.get(self.pos + off).unwrap_or(&Tok::Eof)
    }

    fn eat(&mut self) -> Tok {
        let t = self.peek(0).clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn expect_op(&mut self, expected: &str) -> Result<(), String> {
        match self.peek(0) {
            Tok::Op(s) if s == expected => {
                self.eat();
                Ok(())
            }
            other => Err(format!("Expected '{expected}', got '{other}'.")),
        }
    }

    fn parse_program(&mut self) -> Result<Vec<DslStatement>, String> {
        let mut stmts = Vec::new();
        while *self.peek(0) == Tok::Sep {
            self.eat();
        }
        while *self.peek(0) != Tok::Eof {
            let stmt = self.parse_stmt()?;
            check_chain(&stmt.expr)?;
            stmts.push(stmt);
            if *self.peek(0) == Tok::Sep {
                while *self.peek(0) == Tok::Sep {
                    self.eat();
                }
            } else if *self.peek(0) != Tok::Eof {
                return Err(format!("Expected ';' or newline, got '{}'.", self.peek(0)));
            }
        }
        if stmts.is_empty() {
            return Err("Empty DSL code block.".into());
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<DslStatement, String> {
        if let (Tok::Ident(name), Tok::Op(eq)) = (self.peek(0).clone(), self.peek(1).clone()) {
            if eq == "=" {
                self.eat();
                self.eat();
                return Ok(DslStatement {
                    target: Some(name),
                    expr: self.parse_or()?,
                });
            }
        }
        Ok(DslStatement {
            target: None,
            expr: self.parse_or()?,
        })
    }

    fn parse_or(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_and()?;
        while matches!(self.peek(0), Tok::Kw(k) if k == "or") {
            self.eat();
            node = DslExpr::Bin {
                op: "or".into(),
                a: Box::new(node),
                b: Box::new(self.parse_and()?),
            };
        }
        Ok(node)
    }

    fn parse_and(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_cmp()?;
        while matches!(self.peek(0), Tok::Kw(k) if k == "and") {
            self.eat();
            node = DslExpr::Bin {
                op: "and".into(),
                a: Box::new(node),
                b: Box::new(self.parse_cmp()?),
            };
        }
        Ok(node)
    }

    fn parse_cmp(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_bitor()?;
        while let Tok::Op(op) = self.peek(0).clone() {
            let mapped = match op.as_str() {
                "==" => "eq",
                "<" => "lt",
                ">" => "gt",
                _ => break,
            };
            self.eat();
            node = DslExpr::Bin {
                op: mapped.into(),
                a: Box::new(node),
                b: Box::new(self.parse_bitor()?),
            };
        }
        Ok(node)
    }

    fn parse_bitor(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_bitxor()?;
        while matches!(self.peek(0), Tok::Op(s) if s == "|") {
            self.eat();
            node = DslExpr::Bin {
                op: "bit_or".into(),
                a: Box::new(node),
                b: Box::new(self.parse_bitxor()?),
            };
        }
        Ok(node)
    }

    fn parse_bitxor(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_bitand()?;
        while matches!(self.peek(0), Tok::Op(s) if s == "^") {
            self.eat();
            node = DslExpr::Bin {
                op: "bit_xor".into(),
                a: Box::new(node),
                b: Box::new(self.parse_bitand()?),
            };
        }
        Ok(node)
    }

    fn parse_bitand(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_add()?;
        while matches!(self.peek(0), Tok::Op(s) if s == "&") {
            self.eat();
            node = DslExpr::Bin {
                op: "bit_and".into(),
                a: Box::new(node),
                b: Box::new(self.parse_add()?),
            };
        }
        Ok(node)
    }

    fn parse_add(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_mul()?;
        while let Tok::Op(op) = self.peek(0).clone() {
            let mapped = match op.as_str() {
                "+" => "add",
                "-" => "sub",
                _ => break,
            };
            self.eat();
            node = DslExpr::Bin {
                op: mapped.into(),
                a: Box::new(node),
                b: Box::new(self.parse_mul()?),
            };
        }
        Ok(node)
    }

    fn parse_mul(&mut self) -> Result<DslExpr, String> {
        let mut node = self.parse_unary()?;
        while let Tok::Op(op) = self.peek(0).clone() {
            let mapped = match op.as_str() {
                "*" => "mul",
                "/" => "div",
                _ => break,
            };
            self.eat();
            node = DslExpr::Bin {
                op: mapped.into(),
                a: Box::new(node),
                b: Box::new(self.parse_unary()?),
            };
        }
        Ok(node)
    }

    /// Every recursive path of the grammar goes through here, so this is where nesting is counted.
    fn parse_unary(&mut self) -> Result<DslExpr, String> {
        self.nesting += 1;
        if self.nesting > MAX_NESTING {
            return Err(format!(
                "Expression nesting limit exceeded ({MAX_NESTING} levels). Split it into assignments separated by ';'."
            ));
        }
        let node = self.parse_prefix()?;
        self.nesting -= 1;
        Ok(node)
    }

    fn parse_prefix(&mut self) -> Result<DslExpr, String> {
        match self.peek(0).clone() {
            Tok::Op(s) if s == "-" => {
                self.eat();
                Ok(DslExpr::Un {
                    op: "neg".into(),
                    a: Box::new(self.parse_unary()?),
                })
            }
            Tok::Op(s) if s == "+" => {
                self.eat();
                self.parse_unary()
            }
            Tok::Op(s) if s == "~" => {
                self.eat();
                Ok(DslExpr::Un {
                    op: "bit_not".into(),
                    a: Box::new(self.parse_unary()?),
                })
            }
            Tok::Kw(k) if k == "not" => {
                self.eat();
                Ok(DslExpr::Un {
                    op: "not".into(),
                    a: Box::new(self.parse_unary()?),
                })
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<DslExpr, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(0), Tok::Op(s) if s == "**") {
            self.eat();
            return Ok(DslExpr::Bin {
                op: "pow".into(),
                a: Box::new(base),
                b: Box::new(self.parse_unary()?),
            });
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<DslExpr, String> {
        match self.eat() {
            Tok::Hex(v) => Ok(DslExpr::Ast(AstExpr::Num { v: v as f64 })),
            Tok::Num(v) => Ok(DslExpr::Ast(AstExpr::Num { v })),
            Tok::Op(s) if s == "(" => {
                let inner = self.parse_or()?;
                self.expect_op(")")?;
                Ok(inner)
            }
            Tok::Op(s) if s == "[" => {
                let items = self.parse_args("]")?;
                if items.is_empty() || items.len() > MAX_LIST {
                    return Err(format!("A list needs 1 to {MAX_LIST} values, got {}.", items.len()));
                }
                if items.iter().any(|x| matches!(x, DslExpr::List(_))) {
                    return Err("Lists inside lists are not supported.".into());
                }
                Ok(DslExpr::List(items))
            }
            Tok::Ident(name) => {
                if matches!(self.peek(0), Tok::Op(s) if s == "(") {
                    return self.parse_call(&name);
                }
                if matches!(self.peek(0), Tok::Op(s) if s == "[") {
                    self.eat();
                    let idx = self.parse_add()?;
                    self.expect_op("]")?;
                    return Ok(DslExpr::IndexedVar {
                        base: name,
                        index: Box::new(idx),
                    });
                }
                Ok(DslExpr::Ast(AstExpr::Var { name }))
            }
            other => Err(format!("Unexpected token '{other}' in DSL.")),
        }
    }

    fn parse_args(&mut self, closing: &str) -> Result<Vec<DslExpr>, String> {
        let mut args = Vec::new();
        if !matches!(self.peek(0), Tok::Op(s) if s == closing) {
            args.push(self.parse_or()?);
            while matches!(self.peek(0), Tok::Op(s) if s == ",") {
                self.eat();
                args.push(self.parse_or()?);
            }
        }
        self.expect_op(closing)?;
        Ok(args)
    }

    fn parse_fit_curve(&mut self) -> Result<DslExpr, String> {
        let mut data = Vec::new();
        let mut start: Vec<(String, DslExpr)> = Vec::new();
        loop {
            match (self.peek(0).clone(), self.peek(1).clone()) {
                (Tok::Ident(name), Tok::Op(eq)) if eq == "=" => {
                    self.eat();
                    self.eat();
                    if start.iter().any(|(other, _)| *other == name) {
                        return Err(FIT_CURVE_USAGE.into());
                    }
                    start.push((name, self.parse_or()?));
                }
                _ if !start.is_empty() => return Err(FIT_CURVE_USAGE.into()),
                _ => data.push(self.parse_or()?),
            }
            if !matches!(self.peek(0), Tok::Op(s) if s == ",") {
                break;
            }
            self.eat();
        }
        self.expect_op(")")?;
        if data.len() != 2 || start.is_empty() || start.len() > MAX_FIT_PARAMS {
            return Err(FIT_CURVE_USAGE.into());
        }
        let model = Box::new(data.pop().unwrap());
        let y = Box::new(data.pop().unwrap());
        Ok(DslExpr::FitCurve { y, model, start })
    }

    fn parse_law(&mut self) -> Result<DslExpr, String> {
        let (Tok::Ident(name) | Tok::Str(name)) = self.eat() else { return Err(LAW_USAGE.into()) };
        let mut args = Vec::new();
        while matches!(self.peek(0), Tok::Op(s) if s == ",") {
            self.eat();
            let mut key = None;
            if let (Tok::Ident(symbol), Tok::Op(eq)) = (self.peek(0).clone(), self.peek(1).clone()) {
                if eq == "=" {
                    self.eat();
                    self.eat();
                    key = Some(symbol);
                }
            }
            let value = match (&key, self.peek(0).clone()) {
                // law("pendulum", "g", ...)
                (None, Tok::Str(name)) if name.chars().all(|c| c.is_alphanumeric() || c == '_') => {
                    self.eat();
                    DslExpr::Ast(AstExpr::Var { name })
                }
                _ => self.parse_or()?,
            };
            args.push((key, value));
        }
        self.expect_op(")")?;
        Ok(DslExpr::Law { name, args })
    }

    fn parse_call(&mut self, name: &str) -> Result<DslExpr, String> {
        self.expect_op("(")?;
        if name == "molar_mass" {
            let formula = match self.eat() {
                Tok::Str(s) => s,
                Tok::Ident(s) => s,
                other => {
                    return Err(format!(
                        "molar_mass() expects a chemical formula like molar_mass(H2O) or molar_mass(\"Ca(OH)2\"), got '{other}'."
                    ))
                }
            };
            self.expect_op(")")?;
            return Ok(DslExpr::MolarMass { formula });
        }

        if name == "fit_curve" {
            return self.parse_fit_curve();
        }
        if name == "law" {
            return self.parse_law();
        }
        let mut args = self.parse_args(")")?;

        if name == "solve" {
            if args.len() != 3 {
                return Err(format!("solve(expr, var, x0) expects 3 arguments, got {}.", args.len()));
            }
            let x0 = args.pop().unwrap();
            let var_expr = args.pop().unwrap();
            let expr = args.pop().unwrap();
            let DslExpr::Ast(AstExpr::Var { name: var }) = var_expr else {
                return Err("solve(expr, var, x0) requires a variable name as 2nd argument.".into());
            };
            return Ok(DslExpr::Solve {
                expr: Box::new(expr),
                var,
                x0: Box::new(x0),
            });
        }
        if name == "integrate" {
            if args.len() != 4 {
                return Err(format!(
                    "integrate(expr, var, a, b) expects 4 arguments, got {}.",
                    args.len()
                ));
            }
            let b = args.pop().unwrap();
            let a = args.pop().unwrap();
            let var_expr = args.pop().unwrap();
            let expr = args.pop().unwrap();
            let DslExpr::Ast(AstExpr::Var { name: var }) = var_expr else {
                return Err("integrate(expr, var, a, b) requires a variable name as 2nd argument.".into());
            };
            return Ok(DslExpr::Integrate {
                expr: Box::new(expr),
                var,
                a: Box::new(a),
                b: Box::new(b),
            });
        }

        if UNARY_FUNCS.contains(&name) {
            if args.len() != 1 {
                return Err(format!("Function '{name}' expects 1 argument, got {}.", args.len()));
            }
            return Ok(DslExpr::Un {
                op: name.into(),
                a: Box::new(args.remove(0)),
            });
        }
        if BINARY_FUNCS.contains(&name) {
            if args.len() != 2 {
                return Err(format!("Function '{name}' expects 2 arguments, got {}.", args.len()));
            }
            let b = args.pop().unwrap();
            let a = args.pop().unwrap();
            return Ok(DslExpr::Bin {
                op: name.into(),
                a: Box::new(a),
                b: Box::new(b),
            });
        }
        if let Some((_, expected)) = DATA_FUNCS.iter().find(|(other, _)| *other == name) {
            let wrong = if *expected == 0 { args.len() < 2 } else { args.len() != *expected };
            if wrong {
                let wanted = if *expected == 0 { "2 or more".to_string() } else { expected.to_string() };
                return Err(format!("Function '{name}' expects {wanted} arguments, got {}.", args.len()));
            }
            return Ok(DslExpr::DataCall { name: name.into(), args });
        }
        if matches!(name, "min" | "max") && args.len() == 1 {
            return Ok(DslExpr::DataCall { name: name.into(), args });
        }
        if VARIADIC_FUNCS.contains(&name) {
            if args.len() < 2 {
                return Err(format!("Function '{name}' expects at least 2 arguments, got {}.", args.len()));
            }
            let mut it = args.into_iter();
            let mut acc = it.next().unwrap();
            for nxt in it {
                acc = DslExpr::Bin {
                    op: name.into(),
                    a: Box::new(acc),
                    b: Box::new(nxt),
                };
            }
            return Ok(acc);
        }
        match OTHER_NAMES.iter().find(|(other, _)| *other == name) {
            Some((_, here)) => Err(format!("Unknown DSL function '{name}'. Use {here}.")),
            None => Err(format!("Unknown DSL function '{name}'.")),
        }
    }
}

pub fn parse_dsl_program(code: &str) -> Result<Vec<DslStatement>, String> {
    if code.trim().is_empty() {
        return Err("DSL 'code' must be a non-empty string.".into());
    }
    if code.len() > 4096 {
        return Err("DSL 'code' exceeds 4096 character limit.".into());
    }
    let toks = tokenize(code)?;
    let mut p = Parser { toks, pos: 0, nesting: 0 };
    p.parse_program()
}
