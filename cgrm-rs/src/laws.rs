//! The library of known laws: what each one says, how to ask for it, and which ones a question is about.
//!
//! `laws.json` holds the laws. The Python package has the same file, and a test compares both copies. This module has
//! no numbers: the engine evaluates the formulas, so units and uncertainty go through them as through any other.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use crate::dsl::{parse_dsl_program, DslExpr};
use crate::schema::{AstExpr, CgrmError};

/// Laws given for one question, so that the text for the model doesn't grow with the library.
pub const MAX_FOUND: usize = 3;

const USAGE: &str = "law(name, wanted, symbol=value, ...)";
pub const NAME_FIT: &str = "Give the fit a name first: f = fit_line(x, y); then write f in law().";

#[derive(Debug, Deserialize)]
pub struct Symbol {
    pub s: String,
    #[serde(rename = "is")]
    pub meaning: String,
    pub unit: String,
    #[serde(default)]
    pub also: Vec<String>,
    /// A constant of nature, used unless the question gives another value.
    #[serde(default)]
    pub default: Option<String>,
    #[serde(default)]
    pub hint: Option<String>,
}

impl std::fmt::Display for Symbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.s, self.meaning)?;
        match self.unit.as_str() {
            "1" | "any" => Ok(()),
            "rad" => write!(f, " (angle)"),
            unit => write!(f, " ({unit})"),
        }
    }
}

/// Two quantities of a law that form a straight line, and what its slope says.
#[derive(Debug, Deserialize)]
pub struct Line {
    pub y: String,
    pub x: String,
    pub slope: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
pub struct Law {
    pub name: String,
    pub field: String,
    pub symbols: Vec<Symbol>,
    pub solve: BTreeMap<String, String>,
    pub holds: String,
    pub source: String,
    #[serde(default)]
    pub alias: Vec<String>,
    #[serde(default)]
    pub about: Vec<String>,
    #[serde(default)]
    pub hints: Vec<String>,
    #[serde(default)]
    pub lines: Vec<Line>,
    #[serde(default)]
    pub constants: BTreeMap<String, (f64, String)>,
}

fn fault(message: String, hint: String) -> CgrmError {
    CgrmError::new("ERR_DOMAIN", message, Some(hint))
}

impl Law {
    /// The symbol with this name, or with this meaning: `L`, `length`.
    pub fn symbol(&self, name: &str) -> Option<&Symbol> {
        if let Some(sym) = self.symbols.iter().find(|sym| sym.s == name) {
            return Some(sym);
        }
        let words = plain(name);
        self.symbols.iter().find(|sym| {
            let meaning = sym.meaning.split(',').next().unwrap_or_default();
            sym.also.iter().any(|other| other == name) || plain(meaning) == words
        })
    }

    pub fn names(&self) -> String {
        self.symbols.iter().map(|sym| sym.s.as_str()).collect::<Vec<_>>().join(", ")
    }

    pub fn describe(&self, fits: bool) -> String {
        let first = &self.symbols[0].s;
        let symbols = self.symbols.iter().map(|sym| sym.to_string()).collect::<Vec<_>>().join("; ");
        let condition = self.holds.split(". ").next().unwrap_or_default();
        let mut text = format!("{}: {first} = {}, with {symbols}. {condition}.", self.name, self.solve[first]);
        if let Some(line) = self.lines.first().filter(|_| fits) {
            let first = self.gives(line)[0];
            let needed = needs(&line.slope[first]);
            let rest: String = self
                .symbols
                .iter()
                .filter(|sym| needed.contains(&sym.s))
                .map(|sym| format!(", {}={}", sym.s, sym.s))
                .collect();
            text += &format!(" From a line: f = fit_line({}, {}); law({}, {first}, f{rest}).", line.x, line.y, self.name);
        }
        text
    }

    /// What the slope of a line gives, in the order of the symbols.
    pub fn gives(&self, line: &Line) -> Vec<&str> {
        self.symbols.iter().map(|sym| sym.s.as_str()).filter(|s| line.slope.contains_key(*s)).collect()
    }

    pub fn lines_text(&self) -> String {
        self.lines.iter().map(|line| format!("fit_line({}, {})", line.x, line.y)).collect::<Vec<_>>().join(" or ")
    }

    fn ask_for<'a>(&self, symbols: impl Iterator<Item = &'a Symbol>) -> String {
        format!("Write {USAGE} with symbols of {}: {}.{}", self.name, self.names(), hints(symbols))
    }

    /// How to ask for a symbol: `law(pendulum, g, L=L, T=T)`.
    fn call(&self, wanted: &str) -> String {
        let needed = needs(&self.solve[wanted]);
        let values: String = self
            .symbols
            .iter()
            .filter(|sym| needed.contains(&sym.s) && sym.default.is_none())
            .map(|sym| format!(", {0}={0}", sym.s))
            .collect();
        format!("law({}, {wanted}{values})", self.name)
    }

    fn example(&self) -> String {
        format!("Write {USAGE}. {}", self.describe(true))
    }
}

/// What to write for symbols that often lack a value.
pub fn hints<'a>(symbols: impl Iterator<Item = &'a Symbol>) -> String {
    symbols.filter_map(|sym| sym.hint.as_ref()).map(|hint| format!(" {hint}.")).collect()
}

/// Lower case, without accents, and with one space between words.
pub fn plain(text: &str) -> String {
    let letters: String = text
        .to_lowercase()
        .nfd()
        .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect();
    letters.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn library() -> &'static [Law] {
    static LAWS: OnceLock<Vec<Law>> = OnceLock::new();
    LAWS.get_or_init(|| serde_json::from_str(include_str!("laws.json")).expect("laws.json has the shape of Law"))
}

/// A formula of the library as the engine reads it.
pub fn formula(text: &str) -> Result<DslExpr, CgrmError> {
    parse_dsl_program(text)
        .map(|mut stmts| stmts.remove(0).expr)
        .map_err(|e| CgrmError::new("ERR_SYNTAX", format!("The library has a formula that can't be read: {e}"), None))
}

/// The names in a formula.
pub fn needs(text: &str) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let Ok(root) = formula(text) else { return found };
    let mut pending = vec![&root];
    while let Some(node) = pending.pop() {
        match node {
            DslExpr::Ast(AstExpr::Var { name }) => {
                found.insert(name.clone());
            }
            DslExpr::Un { a, .. } => pending.push(a),
            DslExpr::Bin { a, b, .. } => pending.extend([&**a, &**b]),
            _ => {}
        }
    }
    found
}

// --- Finding a law ---

/// The law with exactly this name. Spaces, hyphens, accents and capitals don't count.
pub fn find(name: &str) -> Option<&'static Law> {
    let key = plain(name);
    library().iter().find(|law| plain(&law.name) == key || law.alias.iter().any(|other| plain(other) == key))
}

/// The laws that a text is about, the closest ones first. Empty if it names none.
pub fn search(text: &str) -> Vec<&'static Law> {
    let padded = format!(" {} ", plain(text));
    let count = |words: &[String]| words.iter().filter(|word| padded.contains(&format!(" {word}"))).count();
    let mut scored: Vec<(usize, &Law)> = library()
        .iter()
        .filter_map(|law| {
            let named = if padded.contains(&format!(" {} ", plain(&law.name))) { 2 } else { 0 };
            let about = count(&law.about) + named;
            (about > 0).then(|| (2 * about + count(&law.hints), law))
        })
        .collect();
    scored.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    scored.into_iter().take(MAX_FOUND).map(|(_, law)| law).collect()
}

/// How many letters have to change to go from one word to the other.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut last = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let here = (row[j + 1] + 1).min(row[j] + 1).min(last + usize::from(x != *y));
            last = std::mem::replace(&mut row[j + 1], here);
        }
    }
    row[b.len()]
}

/// Say that a law isn't in the library, and which ones have a name or a subject near it.
fn unknown(name: &str, args: &[(Option<String>, DslExpr)]) -> CgrmError {
    let key = plain(name);
    let mut near: Vec<&Law> = library().iter().filter(|law| distance(&plain(&law.name), &key) <= 2).collect();
    let words: Vec<&str> = key.split(' ').collect();
    let same_word = library().iter().filter(|law| plain(&law.name).split(' ').any(|word| words.contains(&word)));
    for law in search(name).into_iter().chain(same_word) {
        if !near.iter().any(|other| other.name == law.name) {
            near.push(law);
        }
    }
    let listed: Vec<String> = near.iter().take(MAX_FOUND).map(|law| law.describe(false)).collect();
    let hint = if listed.is_empty() {
        "Write the formula yourself, and say in the answer that it does not come from the library.".to_string()
    } else {
        let wanted = match (&near[..], args.first()) {
            ([law], Some((None, DslExpr::Ast(AstExpr::Var { name })))) => law.symbol(name).map(|sym| law.call(&sym.s)),
            _ => None,
        };
        let call = wanted.map_or(String::new(), |call| format!(" If that is the law you mean, write {call}."));
        format!(
            "The nearest ones are: {}{call} If none is the law you mean: write the formula yourself, and say in the \
             answer that it does not come from the library.",
            listed.join(" ")
        )
    };
    fault(format!("The library has no law '{name}'."), hint)
}

/// The laws that a question may need, one per line, for the instructions of a model. Empty if there are none.
pub fn for_question(text: &str, fits: bool) -> String {
    search(text).iter().map(|law| format!("- {}", law.describe(fits))).collect::<Vec<_>>().join("\n")
}

// --- Reading a call ---

/// Where the slope of a law comes from.
pub enum Fitted<'a> {
    /// A fit that has a name
    Named(String),
    /// A slope given as a value
    Slope(&'a DslExpr),
}

pub struct Call<'a> {
    pub law: &'static Law,
    pub wanted: Option<&'static str>,
    pub values: BTreeMap<&'static str, &'a DslExpr>,
    pub fit: Option<Fitted<'a>>,
}

/// Sort the arguments of `law()`. `fit_named` says which fit a name belongs to: `f` and `f_slope` are of `f`.
pub fn read<'a>(
    name: &str,
    args: &'a [(Option<String>, DslExpr)],
    fit_named: impl Fn(&str) -> Option<String>,
) -> Result<Call<'a>, CgrmError> {
    let law = find(name).ok_or_else(|| unknown(name, args))?;
    if args.is_empty() {
        return Err(fault(format!("law({}) needs the values that you know.", law.name), law.example()));
    }
    let mut call = Call { law, wanted: None, values: BTreeMap::new(), fit: None };
    for (i, (key, expr)) in args.iter().enumerate() {
        let name = if let DslExpr::Ast(AstExpr::Var { name }) = expr { Some(name.as_str()) } else { None };
        let fitted = name.and_then(&fit_named);
        let mut is_fit = false;
        let mut symbol = None;
        match key {
            None => {
                symbol = name.and_then(|name| law.symbol(name));
                if let Some(sym) = symbol.filter(|_| i == 0) {
                    call.wanted = Some(&sym.s);
                    continue;
                }
                is_fit = fitted.is_some();
                if let (false, None, 0, Some(name)) = (is_fit, symbol, i, name) {
                    return Err(fault(
                        format!("{} doesn't calculate {name}. Its symbols are {}.", law.name, law.names()),
                        format!(
                            "{} If none of them is what the question asks for, it needs another law: write its formula \
                             yourself.",
                            law.describe(false)
                        ),
                    ));
                }
                if !is_fit && symbol.is_none() {
                    let what = name.map_or("a value".to_string(), |name| format!("'{name}'"));
                    return Err(fault(format!("law({}) has {what} without its symbol.", law.name), law.example()));
                }
            }
            Some(key) if key == "fit" || key == "slope" => is_fit = true,
            Some(key) => {
                symbol = law.symbol(key);
                is_fit = symbol.is_none() && fitted.is_some();
            }
        }
        if is_fit {
            if call.fit.is_some() {
                return Err(fault(format!("law({}) takes one fit.", law.name), law.example()));
            }
            call.fit = Some(fitted.map_or(Fitted::Slope(expr), Fitted::Named));
            continue;
        }
        let Some(sym) = symbol else {
            let key = key.as_deref().unwrap_or_default();
            if law.constants.contains_key(key) {
                let usage = call.wanted.map_or(USAGE.to_string(), |wanted| law.call(wanted));
                return Err(fault(
                    format!("{} has the value of {key} already.", law.name),
                    format!("Leave {key} out: {usage}."),
                ));
            }
            return Err(fault(
                format!("The law {} has no '{key}'. Its symbols are {}.", law.name, law.names()),
                law.describe(false) + &hints(law.symbols.iter()),
            ));
        };
        if call.values.insert(&sym.s, expr).is_some() {
            let given: Vec<&str> =
                args.iter().filter_map(|(key, _)| law.symbol(key.as_deref()?)).map(|sym| sym.s.as_str()).collect();
            let empty: Vec<String> = law
                .symbols
                .iter()
                .filter(|sym| !given.contains(&sym.s.as_str()) && call.wanted != Some(sym.s.as_str()))
                .map(|sym| sym.to_string())
                .collect();
            let missing =
                if empty.is_empty() { String::new() } else { format!(" Without a value: {}.", empty.join(", ")) };
            let usage = call.wanted.map_or(USAGE.to_string(), |wanted| law.call(wanted));
            return Err(fault(
                format!("law({}) has {} twice.{missing}", law.name, sym.s),
                format!("Write each symbol once: {usage}. {}", law.describe(false)),
            ));
        }
    }
    if let Some(wanted) = call.wanted.filter(|wanted| call.values.contains_key(wanted)) {
        let empty: Vec<&Symbol> =
            law.symbols.iter().filter(|sym| !call.values.contains_key(sym.s.as_str()) && sym.default.is_none()).collect();
        let others = match empty[..] {
            [sym] => format!("If you want {}, write {}.", sym.s, law.call(&sym.s)),
            _ => format!("Its symbols are {}.", law.names()),
        };
        return Err(fault(
            format!("law({}) has a value for {wanted}, which is what you ask for.", law.name),
            format!("{others} If you want {wanted}, take {wanted}=... out."),
        ));
    }
    Ok(call)
}

impl Call<'_> {
    /// The symbols whose value is a variable that nothing declared, with its name.
    fn undefined(&self, defined: &impl Fn(&DslExpr) -> bool) -> Vec<(&'static Symbol, &str)> {
        let law = self.law;
        law.symbols
            .iter()
            .filter_map(|sym| {
                let expr = *self.values.get(sym.s.as_str())?;
                let DslExpr::Ast(AstExpr::Var { name }) = expr else { return None };
                (!defined(expr)).then_some((sym, name.as_str()))
            })
            .collect()
    }

    /// What a call without a fit asks for: the symbol it names, or the only one without a value.
    /// `defined` says whether a variable has a value: `R2=R2` gives none when nothing declared `R2`.
    pub fn wanted_symbol(&self, defined: impl Fn(&DslExpr) -> bool) -> Result<&'static str, CgrmError> {
        if let Some(wanted) = self.wanted {
            return Ok(wanted);
        }
        let law = self.law;
        let empty: Vec<&'static Symbol> =
            law.symbols.iter().filter(|sym| !self.values.contains_key(sym.s.as_str())).collect();
        let without_default: Vec<&'static Symbol> = empty.iter().copied().filter(|sym| sym.default.is_none()).collect();
        for left in [&without_default, &empty] {
            if let [sym] = left[..] {
                return Ok(&sym.s);
            }
        }
        if empty.is_empty() {
            // The result of an angle has to say that it is in rad, which needs its symbol.
            if let [(sym, _)] = self.undefined(&defined)[..] {
                if sym.unit != "rad" {
                    return Ok(&sym.s);
                }
            }
            return Err(fault(
                format!("law({}) has a value for every symbol.", law.name),
                format!("Say which one to calculate: law({}, {}, ...).", law.name, law.symbols[0].s),
            ));
        }
        let missing = empty.iter().map(|sym| sym.to_string()).collect::<Vec<_>>().join(", ");
        Err(fault(
            format!(
                "law({}) needs to know what to calculate, and the other values. Without a value: {missing}.",
                law.name
            ),
            law.ask_for(empty.into_iter()),
        ))
    }

    /// What to calculate from a slope: the symbol asked for, or the only one without a value.
    pub fn slope_gives(&self, line: &'static Line) -> Result<&'static str, CgrmError> {
        let law = self.law;
        let gives = law.gives(line);
        if let Some(wanted) = self.wanted {
            if line.slope.contains_key(wanted) {
                return Ok(wanted);
            }
            let can = gives.join(", ");
            return Err(fault(
                format!("The slope of {} against {} doesn't give {wanted} in {}. It gives {can}.", line.y, line.x, law.name),
                format!("Ask for {can}, or calculate {wanted} from values: {}", law.describe(false)),
            ));
        }
        let empty: Vec<&'static str> = gives.iter().copied().filter(|s| !self.values.contains_key(s)).collect();
        if let [only] = empty[..] {
            return Ok(only);
        }
        Err(fault(
            format!("law({}) needs to know what to calculate from the slope: {}.", law.name, gives.join(", ")),
            format!("Write law({}, {}, ...), with the other values.", law.name, gives[0]),
        ))
    }

    /// An error if the formula needs a symbol that has no value. Nothing is assumed.
    pub fn check_values(
        &self,
        wanted: &str,
        text: &str,
        defined: impl Fn(&DslExpr) -> bool,
    ) -> Result<(), CgrmError> {
        let needed = needs(text);
        let missing: Vec<&Symbol> = self
            .law
            .symbols
            .iter()
            .filter(|sym| needed.contains(&sym.s) && !self.values.contains_key(sym.s.as_str()) && sym.default.is_none())
            .collect();
        if missing.is_empty() {
            let unknowns: Vec<_> = self.undefined(&defined).into_iter().filter(|(sym, _)| sym.s != wanted).collect();
            let (None, [(sym, name)]) = (&self.fit, &unknowns[..]) else { return Ok(()) };
            return Err(fault(
                format!("{} has no value in law({}), because '{name}' is not defined.", sym.s, self.law.name),
                format!("Declare it with assert. If {0} is what you want, write {1}.", sym.s, self.law.call(&sym.s)),
            ));
        }
        let listed = missing.iter().map(|sym| sym.to_string()).collect::<Vec<_>>().join(", ");
        let mut hint = self.law.ask_for(missing.iter().copied());
        if let (None, [sym]) = (&self.fit, &missing[..]) {
            hint += &format!(" If you want {}, write {}.", sym.s, self.law.call(&sym.s));
        }
        Err(fault(format!("To calculate {wanted}, {} also needs {listed}.", self.law.name), hint))
    }

    /// What was calculated and when it holds, to be told with the result.
    pub fn note(&self, wanted: &str, text: &str, line: Option<(&Line, bool)>) -> String {
        let how = line.map_or(String::new(), |(line, turned)| {
            let why = if turned { " (the fit has the axes the other way round, so its slope was inverted)" } else { "" };
            format!(", with the slope of {} against {}{why}", line.y, line.x)
        });
        format!("{}: {wanted} = {text}{how}. {}", self.law.name, self.law.holds)
    }
}

/// Whether a call asks for an angle, which the result shows in radians.
pub fn gives_angle(name: &str, args: &[(Option<String>, DslExpr)]) -> bool {
    read(name, args, |_| None)
        .and_then(|call| call.wanted_symbol(|_| true).map(|wanted| call.law.symbol(wanted).is_some_and(|sym| sym.unit == "rad")))
        .unwrap_or(false)
}
