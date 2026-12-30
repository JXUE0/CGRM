//! Statistics and least squares on plain f64 lists, without units or commands.
//!
//! `src/cgrm/stats.py` follows the same steps. Bad input is an error instead of a doubtful number. The
//! engine adds units, uncertainty and the text that goes with each result.

use crate::special::{f_upper, t_two_sided};

const RANK_TOL: f64 = 1e-10;
const LOST_DIGITS: f64 = 1e-7;
const CURVE_MAX_STEPS: usize = 500;
const CURVE_POLISH_STEPS: usize = 30;

/// Sum with a single rounding at the end (Shewchuk's algorithm).
pub fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new(); // non-overlapping, smallest first
    let mut plain = 0.0;
    for mut x in values {
        plain += x;
        let mut kept = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        partials.push(x);
    }
    if !plain.is_finite() {
        return plain;
    }
    let Some(mut hi) = partials.pop() else {
        return 0.0;
    };
    while let Some(y) = partials.pop() {
        let x = hi;
        hi = x + y;
        let lo = y - (hi - x);
        if lo != 0.0 {
            // Round half to even needs to know on which side the rest falls.
            if let Some(next) = partials.last() {
                if (lo < 0.0) == (*next < 0.0) {
                    let twice = 2.0 * lo;
                    let candidate = hi + twice;
                    if candidate - hi == twice {
                        hi = candidate;
                    }
                }
            }
            break;
        }
    }
    hi
}

pub fn mean(xs: &[f64]) -> f64 {
    sum(xs.iter().copied()) / xs.len() as f64
}

/// Distances to a value close to the data, which keep digits that sums of large numbers lose.
fn shifted(xs: &[f64], origin: f64) -> Vec<f64> {
    xs.iter().map(|x| x - origin).collect()
}

/// Sum of squared deviations over n - ddof; ddof is 1 for a sample and 0 for a whole population.
pub fn variance(xs: &[f64], ddof: usize) -> Result<f64, String> {
    if xs.len() <= ddof {
        return Err(format!("needs at least {} values, got {}.", ddof + 1, xs.len()));
    }
    let d = shifted(xs, xs[0]);
    let m = mean(&d);
    Ok(sum(d.iter().map(|x| (x - m) * (x - m))) / (xs.len() - ddof) as f64)
}

pub fn largest(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

pub fn smallest(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::INFINITY, f64::min)
}

fn largest_size(xs: &[f64]) -> f64 {
    xs.iter().fold(0.0, |acc, x| x.abs().max(acc))
}

/// All values are equal, allowing for the rounding of a unit conversion.
fn is_constant(xs: &[f64]) -> bool {
    largest(xs) - smallest(xs) <= 8.0 * f64::EPSILON * largest_size(xs)
}

// --- Least squares ---

type Matrix = Vec<Vec<f64>>;

/// Parameters p of a least-squares fit, as p = p0 + sum_k spread[.][k] * z_k.
///
/// The z_k are independent and all have the standard deviation of one weighted residual, so `spread` gives
/// both the error of each parameter and how the parameters are correlated.
#[derive(Debug, Clone)]
pub struct Fit {
    pub params: Vec<f64>,
    /// params x params
    pub spread: Matrix,
    /// params x points: derivative of each parameter with respect to each y
    pub gain: Matrix,
    /// Weighted sum of squared residuals
    pub residual_ss: f64,
    /// Points - parameters
    pub df: usize,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum(a.iter().zip(b).map(|(x, y)| x * y))
}

fn norm(a: &[f64]) -> f64 {
    let big = largest_size(a);
    if big == 0.0 {
        return 0.0;
    }
    big * sum(a.iter().map(|x| (x / big) * (x / big))).sqrt()
}

/// Gram-Schmidt, twice per column. Returns Q and the inverse of R, or None if the columns are dependent.
fn orthonormalize(columns: &Matrix) -> Option<(Matrix, Matrix)> {
    let p = columns.len();
    let mut q: Matrix = Vec::with_capacity(p);
    let mut inverse = vec![vec![0.0; p]; p];
    for (j, column) in columns.iter().enumerate() {
        let size = norm(column);
        if size == 0.0 || !size.is_finite() {
            return None;
        }
        let mut v: Vec<f64> = column.iter().map(|x| x / size).collect();
        let mut coeffs = vec![0.0; j];
        for _ in 0..2 {
            for k in 0..j {
                let c = dot(&q[k], &v);
                coeffs[k] += c;
                for (x, y) in v.iter_mut().zip(&q[k]) {
                    *x -= c * y;
                }
            }
        }
        let rest = norm(&v);
        if rest < RANK_TOL {
            return None;
        }
        q.push(v.iter().map(|x| x / rest).collect());
        for row in inverse.iter_mut().take(j) {
            row[j] = -sum((0..j).map(|k| row[k] * coeffs[k])) / rest;
        }
        inverse[j][j] = 1.0 / rest / size;
    }
    Some((q, inverse))
}

fn times(matrix: &Matrix, v: &[f64]) -> Vec<f64> {
    matrix.iter().map(|row| dot(row, v)).collect()
}

fn check_points(n: usize, p: usize, weighted: bool) -> Result<(), String> {
    let needed = if weighted { p } else { p + 1 };
    if n < needed {
        let why = if weighted { "" } else { " when y has no err" };
        return Err(format!("needs at least {needed} points for {p} parameters{why}, got {n}."));
    }
    Ok(())
}

fn finish(params: Vec<f64>, spread: Matrix, q: &Matrix, w: &[f64], residuals: &[f64], df: usize) -> Result<Fit, String> {
    let gain: Matrix = spread
        .iter()
        .map(|row| {
            w.iter()
                .enumerate()
                .map(|(i, wi)| sum(row.iter().zip(q).map(|(r, qk)| r * qk[i])) * wi)
                .collect()
        })
        .collect();
    let residual_ss = sum(residuals.iter().map(|r| r * r));
    let finite = |rows: &Matrix| rows.iter().flatten().all(|x| x.is_finite());
    if !residual_ss.is_finite() || !params.iter().all(|x| x.is_finite()) || !finite(&spread) || !finite(&gain) {
        return Err("the result overflows float64.".into());
    }
    Ok(Fit { params, spread, gain, residual_ss, df })
}

fn weights_or_ones(weights: Option<&[f64]>, n: usize) -> Vec<f64> {
    weights.map_or_else(|| vec![1.0; n], |w| w.to_vec())
}

/// y = c0 + c1 x + ... with weights 1 / err(y). Without weights every point counts the same.
pub fn fit_polynomial(xs: &[f64], ys: &[f64], weights: Option<&[f64]>, degree: usize) -> Result<Fit, String> {
    let (n, p) = (xs.len(), degree + 1);
    check_points(n, p, weights.is_some())?;
    let mut distinct = xs.to_vec();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    if is_constant(xs) || distinct.len() < p {
        return Err(format!("needs at least {p} different x values."));
    }
    let w = weights_or_ones(weights, n);
    // Centred and scaled to [-1, 1], where the powers of x are far from parallel.
    let x0 = mean(xs);
    let scale = largest_size(&shifted(xs, x0));
    let y0 = mean(ys);
    let columns: Matrix = (0..p)
        .map(|k| xs.iter().zip(&w).map(|(x, wi)| wi * ((x - x0) / scale).powi(k as i32)).collect())
        .collect();
    let (q, inverse) = orthonormalize(&columns).ok_or("the x values do not determine all the coefficients.")?;
    let target: Vec<f64> = ys.iter().zip(&w).map(|(y, wi)| wi * (y - y0)).collect();
    let mut local = vec![0.0; p];
    let mut residuals = target.clone();
    for _ in 0..2 {
        // The second pass removes the rounding error of the first.
        let step = times(&inverse, &times(&q, &residuals));
        for (a, s) in local.iter_mut().zip(step) {
            *a += s;
        }
        for (i, r) in residuals.iter_mut().enumerate() {
            let terms = local.iter().zip(&columns).map(|(a, column)| -a * column[i]);
            *r = sum(std::iter::once(target[i]).chain(terms));
        }
    }
    // Back to powers of x: c_j = sum_k a_k C(k, j) (-x0)^(k-j) / scale^k
    let choose = |k: usize, j: usize| (0..j).fold(1.0, |acc, i| acc * (k - i) as f64 / (i + 1) as f64);
    let back: Matrix = (0..p)
        .map(|j| {
            (0..p)
                .map(|k| if k < j { 0.0 } else { choose(k, j) * (-x0).powi((k - j) as i32) / scale.powi(k as i32) })
                .collect()
        })
        .collect();
    let mut params = times(&back, &local);
    params[0] = sum(std::iter::once(y0).chain(back[0].iter().zip(&local).map(|(b, a)| b * a)));
    let spread: Matrix = back
        .iter()
        .map(|row| (0..p).map(|k| sum((0..p).map(|i| row[i] * inverse[i][k]))).collect())
        .collect();
    // Far from x = 0 the coefficients are large and nearly cancel, which magnifies the rounding of y.
    let (largest_x, largest_w) = (largest_size(xs), largest_size(&w));
    let rounding = |(j, row): (usize, &Vec<f64>)| 4.0 * f64::EPSILON * norm(row) * largest_x.powi(j as i32) * largest_w;
    if spread.iter().enumerate().map(rounding).any(|lost| lost > LOST_DIGITS) {
        return Err("the x values are too close together for their size, so the coefficients would lose their digits; \
                    fit against x minus a reference value, such as x - x[0]."
            .into());
    }
    finish(params, spread, &q, &w, &residuals, n - p)
}

/// Share of the scatter of y that the fit explains; None when y does not change.
pub fn r_squared(ys: &[f64], weights: Option<&[f64]>, residual_ss: f64) -> Option<f64> {
    if is_constant(ys) {
        return None;
    }
    let sq: Vec<f64> = weights_or_ones(weights, ys.len()).iter().map(|w| w * w).collect();
    let m = dot(&sq, ys) / sum(sq.iter().copied());
    let total = sum(sq.iter().zip(ys).map(|(s, y)| s * (y - m) * (y - m)));
    Some((1.0 - residual_ss / total).max(0.0))
}

/// Why a model could not be evaluated: `Domain` where a step went too far, `Fatal` where no step would help.
pub enum ModelError<E> {
    Domain(String),
    Fatal(E),
}

struct Point {
    residuals: Vec<f64>,
    columns: Matrix,
    ss: f64,
}

/// How far the residuals are from orthogonal to the derivatives, and the full step that would fix it.
fn slope(at: &Point) -> (f64, Option<Vec<f64>>) {
    match orthonormalize(&at.columns) {
        None => (f64::INFINITY, None),
        Some((q, inverse)) => {
            let z = times(&q, &at.residuals);
            (norm(&z), Some(times(&inverse, &z)))
        }
    }
}

/// Levenberg-Marquardt least squares. `model` returns its values and one derivative column per parameter.
///
/// Accepted only where the residuals are orthogonal to every derivative, which is what a minimum means.
pub fn fit_curve<E>(
    mut model: impl FnMut(&[f64]) -> Result<(Vec<f64>, Matrix), ModelError<E>>,
    start: &[f64],
    ys: &[f64],
    weights: Option<&[f64]>,
) -> Result<Fit, ModelError<E>> {
    let (n, p) = (ys.len(), start.len());
    let domain = ModelError::Domain;
    check_points(n, p, weights.is_some()).map_err(domain)?;
    let w = weights_or_ones(weights, n);
    let size_y = norm(&ys.iter().zip(&w).map(|(y, wi)| wi * y).collect::<Vec<_>>());

    let mut evaluate = |b: &[f64]| -> Result<Point, ModelError<E>> {
        let (values, columns) = model(b)?;
        let residuals: Vec<f64> = (0..n).map(|i| w[i] * (ys[i] - values[i])).collect();
        let ss = sum(residuals.iter().map(|r| r * r));
        if !ss.is_finite() {
            return Err(ModelError::Domain("the model overflows float64.".into()));
        }
        let columns = columns.iter().map(|c| c.iter().zip(&w).map(|(g, wi)| wi * g).collect()).collect();
        Ok(Point { residuals, columns, ss })
    };

    let mut b = start.to_vec();
    let mut at = evaluate(&b).map_err(|e| match e {
        ModelError::Domain(m) => ModelError::Domain(format!("the model fails at the starting values: {m}")),
        fatal => fatal,
    })?;
    if let Some(j) = at.columns.iter().position(|c| norm(c) == 0.0) {
        let which = j + 1;
        return Err(ModelError::Domain(format!(
            "parameter {which} does not change the model at the starting values."
        )));
    }

    let mut damping = 1e-3f64;
    for _ in 0..CURVE_MAX_STEPS {
        if slope(&at).0 <= 1e-4 * at.ss.sqrt() + 1e-13 * size_y {
            break;
        }
        let sizes: Vec<f64> = at.columns.iter().map(|c| norm(c)).map(|s| if s == 0.0 { 1.0 } else { s }).collect();
        let mut improved = false;
        while damping <= 1e16 {
            let padded: Matrix = at
                .columns
                .iter()
                .enumerate()
                .map(|(j, column)| {
                    let extra = (0..p).map(|k| if k == j { damping.sqrt() } else { 0.0 });
                    column.iter().map(|x| x / sizes[j]).chain(extra).collect()
                })
                .collect();
            if let Some((q, inverse)) = orthonormalize(&padded) {
                let mut r = at.residuals.clone();
                r.resize(n + p, 0.0);
                let step = times(&inverse, &times(&q, &r));
                let trial: Vec<f64> = (0..p).map(|j| b[j] + step[j] / sizes[j]).collect();
                match evaluate(&trial) {
                    Ok(next) if next.ss < at.ss => {
                        b = trial;
                        at = next;
                        damping = (damping / 10.0).max(1e-12);
                        improved = true;
                        break;
                    }
                    Err(ModelError::Fatal(e)) => return Err(ModelError::Fatal(e)),
                    _ => {}
                }
            }
            damping *= 10.0;
        }
        if !improved {
            break;
        }
    }

    // Close to the minimum the sum of squares no longer tells points apart, but the slope still does.
    let (mut offset, mut step) = slope(&at);
    for _ in 0..CURVE_POLISH_STEPS {
        let Some(s) = &step else { break };
        let trial: Vec<f64> = b.iter().zip(s).map(|(x, d)| x + d).collect();
        let Ok(next) = evaluate(&trial) else { break };
        let (next_offset, next_step) = slope(&next);
        let allowed = at.ss * (1.0 + 1e-6) + (1e-12 * size_y).powi(2);
        if next_offset >= offset || next.ss > allowed {
            break;
        }
        b = trial;
        at = next;
        offset = next_offset;
        step = next_step;
    }

    let Some((q, inverse)) = orthonormalize(&at.columns) else {
        return Err(ModelError::Domain(
            "the points do not determine all the parameters; use fewer, or other starting values.".into(),
        ));
    };
    if offset > 1e-6 * at.ss.sqrt() + 1e-11 * size_y {
        return Err(ModelError::Domain("did not converge; use starting values closer to the answer.".into()));
    }
    finish(b, inverse, &q, &w, &at.residuals, n - p).map_err(ModelError::Domain)
}

// --- Tests ---

#[derive(Debug, Clone, Default)]
pub struct TestResult {
    pub statistic: f64,
    pub df: f64,
    pub df2: f64,
    pub p: f64,
    pub difference: f64,
    pub std_err: f64,
}

const NO_SCATTER: &str = "the values have no scatter, so t is not defined.";

fn t_result(difference: f64, std_err: f64, df: f64) -> Result<TestResult, String> {
    let statistic = difference / std_err;
    let p = t_two_sided(statistic, df)?;
    Ok(TestResult { statistic, df, p, difference, std_err, ..Default::default() })
}

/// Length, mean measured from `origin`, and sample variance.
fn group(xs: &[f64], origin: f64) -> Result<(f64, f64, f64), String> {
    if xs.len() < 2 {
        return Err(format!("needs at least 2 values in each list, got {}.", xs.len()));
    }
    let var = if is_constant(xs) { 0.0 } else { variance(xs, 1)? };
    Ok((xs.len() as f64, mean(&shifted(xs, origin)), var))
}

pub fn t_one_sample(xs: &[f64], mu: f64) -> Result<TestResult, String> {
    let (n, m, var) = group(xs, mu)?;
    if var == 0.0 {
        return Err(NO_SCATTER.into());
    }
    t_result(m, (var / n).sqrt(), n - 1.0)
}

/// Welch's test, or Student's with one variance for both lists if `pooled`.
pub fn t_two_samples(xs: &[f64], ys: &[f64], pooled: bool) -> Result<TestResult, String> {
    let ((n1, m1, v1), (n2, m2, v2)) = (group(xs, xs[0])?, group(ys, xs[0])?);
    if v1 == 0.0 && v2 == 0.0 {
        return Err(NO_SCATTER.into());
    }
    if pooled {
        let df = n1 + n2 - 2.0;
        let var = ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) / df;
        return t_result(m1 - m2, (var * (1.0 / n1 + 1.0 / n2)).sqrt(), df);
    }
    let (e1, e2) = (v1 / n1, v2 / n2);
    let big = e1.max(e2);
    let (s1, s2) = (e1 / big, e2 / big);
    let df = (s1 + s2) * (s1 + s2) / (s1 * s1 / (n1 - 1.0) + s2 * s2 / (n2 - 1.0));
    t_result(m1 - m2, (e1 + e2).sqrt(), df)
}

pub fn t_paired(xs: &[f64], ys: &[f64]) -> Result<TestResult, String> {
    if xs.len() != ys.len() {
        return Err(format!("needs two lists of the same length, got {} and {}.", xs.len(), ys.len()));
    }
    let differences: Vec<f64> = xs.iter().zip(ys).map(|(x, y)| x - y).collect();
    let size = largest_size(xs).max(largest_size(ys));
    if largest(&differences) - smallest(&differences) <= 8.0 * f64::EPSILON * size {
        return Err("the differences have no scatter, so t is not defined.".into());
    }
    t_one_sample(&differences, 0.0)
}

pub fn chi2_goodness(observed: &[f64], expected: &[f64]) -> Result<TestResult, String> {
    if observed.len() != expected.len() || observed.len() < 2 {
        let (a, b) = (observed.len(), expected.len());
        return Err(format!("needs two lists of the same length, 2 or more, got {a} and {b}."));
    }
    if observed.iter().any(|o| *o < 0.0 || o.fract() != 0.0) {
        return Err("observed values must be counts: whole numbers, not percentages or measurements.".into());
    }
    if expected.iter().any(|e| *e <= 0.0) {
        return Err("expected counts must be positive.".into());
    }
    let (total, total_expected) = (sum(observed.iter().copied()), sum(expected.iter().copied()));
    if (total - total_expected).abs() > 1e-6 * total_expected {
        return Err(format!(
            "observed adds up to {total} and expected to {total_expected}; give expected as counts with the same total."
        ));
    }
    let statistic = sum(observed.iter().zip(expected).map(|(o, e)| (o - e) * (o - e) / e));
    let df = (observed.len() - 1) as f64;
    let p = crate::special::chi2_upper(statistic, df)?;
    Ok(TestResult { statistic, df, p, ..Default::default() })
}

/// One-way analysis of variance.
pub fn anova(groups: &[Vec<f64>]) -> Result<TestResult, String> {
    let origin = groups[0][0];
    let stats = groups.iter().map(|g| group(g, origin)).collect::<Result<Vec<_>, _>>()?;
    let n = sum(stats.iter().map(|g| g.0));
    let grand = sum(stats.iter().map(|(size, m, _)| size * m)) / n;
    let between = sum(stats.iter().map(|(size, m, _)| size * (m - grand) * (m - grand)));
    let within = sum(stats.iter().map(|(size, _, var)| (size - 1.0) * var));
    if within == 0.0 {
        return Err("the values of each list have no scatter, so F is not defined.".into());
    }
    let (df, df2) = (stats.len() as f64 - 1.0, n - stats.len() as f64);
    let statistic = (between / df) / (within / df2);
    let p = f_upper(statistic, df, df2)?;
    Ok(TestResult { statistic, df, df2, p, ..Default::default() })
}
