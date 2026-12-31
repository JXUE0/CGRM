//! Functions of lists of data for the engine: units, uncertainty and what each result assumes.
//!
//! `src/cgrm/data.py` is the Python counterpart.

use std::collections::{BTreeMap, HashMap};

use crate::dual::DualNumber;
use crate::schema::CgrmError;
use crate::science::{dims_scale, dims_sub, format_dims, Dims, ZERO_DIMS};
use crate::special::chi2_upper;
use crate::spread::{Effort, NoSpread};
use crate::stats::{self, Fit, ModelError, TestResult};

pub const START_UNIT_HINT: &str =
    "A starting value can carry a unit: declare k0 with assert, with its unit, and write k=k0.";
const X_ERR: &str =
    "Declare x without err and include its effect in the err of y: sqrt(err_y**2 + (slope*err_x)**2).";

type Sigmas = HashMap<String, f64>;

/// Values that share one SI unit. Each point carries its own uncertainty.
#[derive(Debug, Clone)]
pub struct DataList {
    pub items: Vec<DualNumber>,
    pub dims: Dims,
}

impl DataList {
    pub fn values(&self) -> Vec<f64> {
        self.items.iter().map(|x| x.val).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub value: DualNumber,
    pub dims: Dims,
    /// Report the uncertainty even if it is zero.
    pub measured: bool,
}

/// Named results of a fit or a test.
///
/// `sources` holds the uncertainty that comes from the scatter of a fit, under keys such as `[0]`. Several
/// parameters share them, which is how their correlation is kept.
#[derive(Debug, Clone)]
pub struct Record {
    pub kind: &'static str,
    pub fields: Vec<Field>,
    pub sources: BTreeMap<String, f64>,
}

/// What the results of an evaluation assume, in the order they were computed.
pub type Notes = Vec<String>;

pub fn add_note(notes: &mut Notes, text: String) {
    if !notes.contains(&text) {
        notes.push(text);
    }
}

fn plain(name: &str, value: f64, dims: Dims) -> Field {
    Field { name: name.into(), value: DualNumber::constant(value), dims, measured: false }
}

fn measured(name: &str, value: DualNumber, dims: Dims) -> Field {
    let has_err = value.uncertain();
    Field { name: name.into(), value, dims, measured: has_err }
}

fn domain(message: impl Into<String>) -> CgrmError {
    CgrmError::new("ERR_DOMAIN", message, None)
}

fn mismatch(message: impl Into<String>) -> CgrmError {
    CgrmError::new("ERR_DIMENSION_MISMATCH", message, None)
}

fn has_err(x: &DualNumber, sigmas: &Sigmas) -> bool {
    x.sources().iter().any(|k| sigmas.get(*k).is_some_and(|e| *e > 0.0))
}

fn combine<'a>(val: f64, terms: impl IntoIterator<Item = (f64, &'a DualNumber)>) -> Result<DualNumber, String> {
    DualNumber::combine(val, terms, "sum").map_err(|_| "the result overflows float64.".into())
}

/// An error if the squares of the values do not fit in float64.
fn check_size(values: &[f64]) -> Result<(), String> {
    let largest = values.iter().fold(0.0, |acc: f64, v| acc.max(v.abs()));
    if largest > 1e150 || (largest > 0.0 && largest < 1e-150) {
        return Err("the values are too large or too small to square in float64; multiply them by a constant first.".into());
    }
    Ok(())
}

/// One number from one list.
pub fn summarize(name: &str, x: &DataList, notes: &mut Notes) -> Result<(DualNumber, Dims), CgrmError> {
    let n = x.items.len();
    let values = x.values();
    let uncertain = x.items.iter().any(|p| p.uncertain());
    let failed = |m: String| domain(format!("{name}(): {m}"));
    let same = |c: f64| x.items.iter().map(move |p| (c, p));
    match name {
        "len" => return Ok((DualNumber::constant(n as f64), ZERO_DIMS)),
        "sum" => return Ok((combine(stats::sum(values), same(1.0)).map_err(failed)?, x.dims)),
        "mean" => {
            if uncertain {
                add_note(
                    notes,
                    "mean: err_rss comes from the err of the points, not from their scatter; sem(x) gives that".into(),
                );
            }
            return Ok((combine(stats::mean(&values), same(1.0 / n as f64)).map_err(failed)?, x.dims));
        }
        "median" | "min" | "max" => {
            let op = if name == "median" { "median" } else if name == "min" { "min" } else { "max" };
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| values[*a].total_cmp(&values[*b]));
            let picked = match name {
                "min" => vec![order[0]],
                "max" => vec![order[n - 1]],
                _ if n % 2 == 1 => vec![order[n / 2]],
                _ => vec![order[n / 2 - 1], order[n / 2]],
            };
            let share = 1.0 / picked.len() as f64;
            let val = stats::sum(picked.iter().map(|i| share * values[*i]));
            let slopes: Vec<f64> = (0..n).map(|i| if picked.contains(&i) { share } else { 0.0 }).collect();
            return Ok((DualNumber::of_list(op, val, &slopes, &x.items, 0.0).map_err(failed)?, x.dims));
        }
        _ => {}
    }

    let population = matches!(name, "pstdev" | "pvariance");
    let ddof = if population { 0 } else { 1 };
    check_size(&values).map_err(failed)?;
    let var = stats::variance(&values, ddof).map_err(failed)?;
    let which = if population { "population (n)" } else { "sample (n - 1)" };
    add_note(notes, format!("{name}: {which}"));
    let m = stats::mean(&values);
    let divisor = (n - ddof) as f64;
    let slopes: Vec<f64> = values.iter().map(|v| 2.0 * (v - m) / divisor).collect();
    let spread = DualNumber::of_list("variance", var, &slopes, &x.items, divisor).map_err(failed)?;
    if matches!(name, "variance" | "pvariance") {
        return Ok((spread, dims_scale(x.dims, 2.0).map_err(mismatch)?));
    }
    let sd = spread.function("sqrt").unwrap_or(Ok(spread)).map_err(failed)?;
    if name != "sem" {
        return Ok((sd, x.dims));
    }
    let share = 1.0 / (n as f64).sqrt();
    Ok((sd.scale(share, share * sd.val, name).map_err(failed)?, x.dims))
}

// --- Fits ---

/// 1 / err of each y, or None if the points have no err of their own.
///
/// An err that many points share, such as that of a calibration constant, moves them together. It says
/// nothing about which point to trust more, so it does not count here; it reaches the results through the
/// derivatives.
fn weights(
    name: &str,
    y: &DataList,
    sigmas: &Sigmas,
    allow: &dyn Fn(usize) -> bool,
    notes: &mut Notes,
) -> Result<Option<Vec<f64>>, String> {
    let err_of = |k: &String| sigmas.get(k).copied().unwrap_or(0.0);
    let share = |p: &DualNumber, k: &String| (p.partials.get(k).copied().unwrap_or(0.0) * err_of(k)).powi(2);
    let mut users: HashMap<&String, (usize, f64)> = HashMap::new();
    for p in &y.items {
        for k in p.sources() {
            let (count, total) = users.entry(k).or_insert((0, 0.0));
            *count += 1;
            *total += share(p, k);
        }
    }
    // What only one point uses is its own. If some point has nothing of its own, as in y - mean(y), what mostly
    // moves one point counts as its own too.
    let each_has_own = y.items.iter().all(|p| p.sources().into_iter().any(|k| users[k].0 == 1 && err_of(k) > 0.0));
    let effort = Effort { results: y.items.len(), allow };
    let mut own = Vec::with_capacity(y.items.len());
    for (i, p) in y.items.iter().enumerate() {
        let is_own = |k: &String| users[k].0 == 1 || !each_has_own && share(p, k) > 0.5 * users[k].1;
        let mine: Sigmas = p.sources().into_iter().filter(|k| is_own(k)).map(|k| (k.clone(), err_of(k))).collect();
        let parts = p.partials.keys().filter(|k| mine.contains_key(*k)).map(|k| share(p, k));
        let mut err = stats::sum(parts).sqrt();
        match p.spread(&mine, &effort) {
            Ok(None) => {}
            Ok(Some(found)) => {
                err = found.err;
                add_note(
                    notes,
                    format!("{name}: the formula of y bends within the err, so the err in each weight comes from recalculating y"),
                );
                if found.heavy {
                    add_note(
                        notes,
                        format!("{name}: WARNING, some values of y can be extreme within their err, so their weights are only a guess"),
                    );
                }
            }
            Err(NoSpread::TooLong) => {
                add_note(notes, format!("{name}: a value of y is too long to check its err, which is first-order"));
            }
            Err(NoSpread::Useless(why)) => {
                return Err(format!("value {i} of y has no useful err: {why}; leave it out, or give y its own err."));
            }
        }
        own.push(err);
    }
    if own.iter().all(|e| *e == 0.0) {
        return Ok(None);
    }
    if own.contains(&0.0) {
        return Err(if y.items.iter().all(|p| has_err(p, sigmas)) {
            "the y values share their err unevenly; fit them without it and apply it to the result.".into()
        } else {
            "some y values have err and some do not; give err for all of them or for none.".into()
        });
    }
    Ok(Some(own.iter().map(|e| 1.0 / e).collect()))
}

/// Three significant digits, or every digit of the whole part if there are more. For x >= 1.
fn three_digits(x: f64) -> String {
    let decimals = (2.0 - x.log10().floor()).clamp(0.0, 2.0) as usize;
    let text = format!("{x:.decimals$}");
    if decimals == 0 {
        return text;
    }
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

struct Labelled {
    name: String,
    dims: Dims,
}

fn fit_record(
    name: &str,
    fit: &Fit,
    labels: &[Labelled],
    y: &DataList,
    weighted: bool,
    extra: Vec<Field>,
    notes: &mut Notes,
) -> Result<Record, String> {
    let mut fields = Vec::new();
    let mut sources = BTreeMap::new();
    let params = labels.iter().zip(&fit.params).zip(fit.spread.iter().zip(&fit.gain));
    if weighted {
        for ((label, value), (_, gain)) in params {
            let value = combine(*value, gain.iter().copied().zip(&y.items))?;
            fields.push(measured(&label.name, value, label.dims));
        }
        add_note(notes, format!("{name}: points weigh 1/err**2; err_rss comes only from the err of y"));
        fields.extend(extra);
        let mut seen: Vec<&String> = y.items.iter().flat_map(|p| p.sources()).collect();
        let count = seen.len();
        seen.sort();
        seen.dedup();
        if seen.len() != count {
            add_note(notes, format!("{name}: the points share part of their err, so chi2_red is not given"));
        } else if fit.df > 0 {
            let reduced = fit.residual_ss / fit.df as f64;
            fields.push(plain("chi2_red", reduced, ZERO_DIMS));
            if chi2_upper(fit.residual_ss, fit.df as f64)? < 0.01 {
                add_note(
                    notes,
                    format!(
                        "{name}: WARNING, the points are further from the fit than their err explains \
                         (chi2_red = {}); err is too small or the model is wrong",
                        three_digits(reduced)
                    ),
                );
            }
        }
    } else {
        let scatter = (fit.residual_ss / fit.df as f64).sqrt();
        if scatter > 0.0 {
            sources = (0..labels.len()).map(|k| (format!("[{k}]"), scatter)).collect();
        }
        for ((label, value), (spread, gain)) in params {
            let own = sources.keys().zip(spread).filter(|(_, g)| **g != 0.0).map(|(k, g)| (k.clone(), *g)).collect();
            let own = DualNumber::linear(0.0, own);
            let value = combine(*value, gain.iter().copied().zip(&y.items).chain([(1.0, &own)]))?;
            fields.push(measured(&label.name, value, label.dims));
        }
        let shared = y.items.iter().any(|p| p.uncertain());
        let plus = if shared { ", plus the err that the points share" } else { "" };
        add_note(
            notes,
            format!(
                "{name}: every point weighs the same; err_rss is the standard error from the scatter (df = {}){plus}",
                fit.df
            ),
        );
        fields.extend(extra);
        fields.push(plain("residual_stdev", scatter, y.dims));
    }
    fields.push(plain("df", fit.df as f64, ZERO_DIMS));
    Ok(Record { kind: "fit", fields, sources })
}

pub fn fit_polynomial(
    name: &str,
    x: &DataList,
    y: &DataList,
    degree: usize,
    sigmas: &Sigmas,
    allow: &dyn Fn(usize) -> bool,
    notes: &mut Notes,
) -> Result<Record, CgrmError> {
    let failed = |m: String| domain(format!("{name}(): {m}"));
    if x.items.len() != y.items.len() {
        let (a, b) = (x.items.len(), y.items.len());
        return Err(failed(format!("needs two lists of the same length, got {a} and {b}.")));
    }
    if x.items.iter().any(|p| has_err(p, sigmas)) {
        return Err(failed(format!("the x values have err, and a fit takes x as exact. {X_ERR}")));
    }
    let y_values = y.values();
    check_size(&x.values()).and_then(|_| check_size(&y_values)).map_err(failed)?;
    let weights = weights(name, y, sigmas, allow, notes).map_err(failed)?;
    let mut fit = stats::fit_polynomial(&x.values(), &y_values, weights.as_deref(), degree).map_err(failed)?;
    let mut labels = Vec::new();
    for k in 0..=degree {
        let dims = dims_sub(y.dims, dims_scale(x.dims, k as f64).map_err(mismatch)?).map_err(mismatch)?;
        labels.push(Labelled { name: format!("c{k}"), dims });
    }
    let r2 = stats::r_squared(&y_values, weights.as_deref(), fit.residual_ss);
    let mut extra = Vec::new();
    if name == "fit_line" {
        fit.params.reverse();
        fit.spread.reverse();
        fit.gain.reverse();
        labels.reverse();
        labels[0].name = "slope".into();
        labels[1].name = "intercept".into();
        if let Some(r2) = r2 {
            extra.push(plain("r", r2.sqrt().copysign(fit.params[0]), ZERO_DIMS));
        }
    }
    if let Some(r2) = r2 {
        extra.push(plain("r2", r2, ZERO_DIMS));
    }
    fit_record(name, &fit, &labels, y, weights.is_some(), extra, notes).map_err(failed)
}

/// Fit `model`, which receives one dual number per parameter and returns a list or a single number.
pub fn fit_curve(
    y: &DataList,
    mut model: impl FnMut(Vec<DualNumber>) -> Result<DataList, CgrmError>,
    start: &[(String, f64, Dims)],
    sigmas: &Sigmas,
    allow: &dyn Fn(usize) -> bool,
    notes: &mut Notes,
) -> Result<Record, CgrmError> {
    let failed = |m: String| domain(format!("fit_curve(): {m}"));
    for reserved in ["chi2_red", "df", "residual_stdev"] {
        if start.iter().any(|(name, ..)| name == reserved) {
            return Err(failed(format!(
                "'{reserved}' is the name of a result of the fit; give the parameter another name."
            )));
        }
    }
    let keys: Vec<String> = start.iter().map(|(name, ..)| format!("__fit_{name}")).collect();
    let n = y.items.len();
    let evaluate = |params: &[f64]| {
        let params = keys.iter().zip(params).map(|(k, p)| DualNumber::variable(k, *p)).collect();
        let out = model(params).map_err(|e| {
            if e.code == "ERR_DOMAIN" {
                ModelError::Domain(e.message)
            } else {
                ModelError::Fatal(e)
            }
        })?;
        if out.dims != y.dims {
            let (a, b) = (format_dims(out.dims), format_dims(y.dims));
            return Err(ModelError::Fatal(mismatch(format!("the model gives [{a}] and y is [{b}]."))));
        }
        if out.items.len() != 1 && out.items.len() != n {
            let got = out.items.len();
            return Err(ModelError::Fatal(domain(format!("the model gives {got} values and y has {n}."))));
        }
        let foreign = |k: &String| !keys.contains(k) && sigmas.get(k).is_some_and(|s| *s > 0.0);
        if out.items.iter().flat_map(|p| p.sources()).any(foreign) {
            let message = format!("the model uses values with err, and a fit takes them as exact. {X_ERR}");
            return Err(ModelError::Fatal(domain(message)));
        }
        let at = |i: usize| &out.items[if out.items.len() == 1 { 0 } else { i }];
        let values = (0..n).map(|i| at(i).val).collect();
        let columns = keys
            .iter()
            .map(|k| (0..n).map(|i| at(i).partials.get(k).copied().unwrap_or(0.0)).collect())
            .collect();
        Ok((values, columns))
    };
    check_size(&y.values()).map_err(failed)?;
    let weights = weights("fit_curve", y, sigmas, allow, notes).map_err(failed)?;
    let first: Vec<f64> = start.iter().map(|(_, value, _)| *value).collect();
    let fit = stats::fit_curve(evaluate, &first, &y.values(), weights.as_deref()).map_err(|e| match e {
        ModelError::Domain(m) => failed(m),
        ModelError::Fatal(e) => {
            let hint = if e.code == "ERR_DIMENSION_MISMATCH" { Some(START_UNIT_HINT.into()) } else { e.hint };
            CgrmError::new(&e.code, format!("fit_curve(): {}", e.message), hint)
        }
    })?;
    let labels: Vec<Labelled> =
        start.iter().map(|(name, _, dims)| Labelled { name: name.clone(), dims: *dims }).collect();
    let record = fit_record("fit_curve", &fit, &labels, y, weights.is_some(), Vec::new(), notes).map_err(failed)?;
    add_note(notes, "fit_curve: best fit near the starting values; others may exist".into());
    Ok(record)
}

// --- Tests ---

/// An argument of a test: a list, or a number with its unit for the mean of a one-sample t test.
pub enum TestArg {
    List(DataList),
    Number(DualNumber, Dims),
}

fn t_record(result: TestResult, dims: Dims) -> Record {
    let difference = DualNumber::variable("[0]", result.difference);
    Record {
        kind: "test",
        fields: vec![
            plain("t", result.statistic, ZERO_DIMS),
            plain("df", result.df, ZERO_DIMS),
            plain("p", result.p, ZERO_DIMS),
            measured("mean_diff", difference, dims),
        ],
        sources: BTreeMap::from([("[0]".to_string(), result.std_err)]),
    }
}

pub fn hypothesis_test(
    name: &str,
    args: &[TestArg],
    sigmas: &Sigmas,
    notes: &mut Notes,
) -> Result<Record, CgrmError> {
    let failed = |m: String| domain(format!("{name}(): {m}"));
    let lists: Vec<&DataList> = args
        .iter()
        .filter_map(|a| match a {
            TestArg::List(x) => Some(x),
            TestArg::Number(..) => None,
        })
        .collect();
    let single = match args {
        [TestArg::List(_), TestArg::Number(mu, dims)] if name == "t_test" => Some((mu, *dims)),
        _ if lists.len() == args.len() => None,
        _ => return Err(failed("needs lists of data, such as t_test(a, b).".into())),
    };
    let first = lists[0];
    // Zero is zero in any unit.
    let single_dims = single.filter(|(mu, dims)| mu.val != 0.0 || *dims != ZERO_DIMS).map(|(_, dims)| dims);
    for d in lists.iter().map(|x| x.dims).chain(single_dims) {
        if d != first.dims {
            let (a, b) = (format_dims(first.dims), format_dims(d));
            return Err(mismatch(format!("{name}: values must have the same unit, got [{a}] and [{b}].")));
        }
    }
    let given = lists.iter().flat_map(|x| &x.items).chain(single.map(|(mu, _)| mu));
    if given.into_iter().any(|p| has_err(p, sigmas)) {
        add_note(notes, format!("{name}: uses the scatter of the values, not their err"));
    }
    for x in &lists {
        check_size(&x.values()).map_err(failed)?;
    }

    if name == "chi2_test" {
        if first.dims != ZERO_DIMS {
            return Err(mismatch("chi2_test needs counts, without unit."));
        }
        let expected = lists[1].values();
        let result = stats::chi2_goodness(&first.values(), &expected).map_err(failed)?;
        add_note(notes, "chi2_test: goodness of fit, df = categories - 1".into());
        if stats::smallest(&expected) < 5.0 {
            add_note(
                notes,
                "chi2_test: WARNING, an expected count is below 5, so p is only approximate".into(),
            );
        }
        let fields = vec![
            plain("chi2", result.statistic, ZERO_DIMS),
            plain("df", result.df, ZERO_DIMS),
            plain("p", result.p, ZERO_DIMS),
        ];
        return Ok(Record { kind: "test", fields, sources: BTreeMap::new() });
    }
    if name == "anova" {
        let groups: Vec<Vec<f64>> = lists.iter().map(|x| x.values()).collect();
        let result = stats::anova(&groups).map_err(failed)?;
        add_note(
            notes,
            "anova: one-way, assumes normal data with equal variances; a small p says that some mean differs, not which"
                .into(),
        );
        let fields = vec![
            plain("F", result.statistic, ZERO_DIMS),
            plain("df1", result.df, ZERO_DIMS),
            plain("df2", result.df2, ZERO_DIMS),
            plain("p", result.p, ZERO_DIMS),
        ];
        return Ok(Record { kind: "test", fields, sources: BTreeMap::new() });
    }
    let a = first.values();
    let (result, note) = if let Some((mu, _)) = single {
        let note = "two-sided, one sample against a mean; assumes normal data";
        (stats::t_one_sample(&a, mu.val), note)
    } else {
        let b = lists[1].values();
        match name {
            "t_test_paired" => (
                stats::t_paired(&a, &b),
                "two-sided, on the difference of each pair; assumes normal differences",
            ),
            "t_test_pooled" => (
                stats::t_two_samples(&a, &b, true),
                "two-sided, independent samples with equal variances (Student); assumes normal data",
            ),
            _ => (
                stats::t_two_samples(&a, &b, false),
                "two-sided, independent samples with unequal variances (Welch); assumes normal data",
            ),
        }
    };
    let result = result.map_err(failed)?;
    add_note(notes, format!("{name}: {note}"));
    Ok(t_record(result, first.dims))
}
