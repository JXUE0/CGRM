//! Uncertainty of results that are not a straight line in their inputs.
//!
//! The derivatives of `dual.rs` give the exact standard uncertainty of a linear formula. For any other formula
//! they are an approximation, and it can fail: the derivative of x**2 at 0 is zero, but x = 0 ± 0.5 does not give
//! 0 ± 0. So a result that is not linear also remembers how it was computed, as a small graph of `Curve` nodes.
//! This module recomputes that graph over the range of the inputs and compares the spread with the first-order
//! value.
//!
//! It is the validation of clause 8 of the GUM's Supplement 1 (JCGM 101:2008): each input gets a normal
//! distribution with its value and its err (6.4.7), inputs are independent, and the first-order value stands where
//! both agree. The points come from a lattice instead of random numbers, so the same commands always give the same
//! digits, and only the part that is not linear is estimated from them.
//!
//! `src/cgrm/spread.py` follows the same steps.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use crate::dual::source_name;
use crate::{special, stats};

/// Points of a pass, and the multiplier of its lattice.
type Size = (usize, usize);
/// Points of the first look, and of the full calculation from the most to the fewest.
const FIRST_LOOK: Size = (251, 79);
const SIZES: [Size; 3] = [(16381, 8595), (4093, 1689), (1021, 477)];
/// Inputs after these get a fixed shuffle instead of the lattice.
const LATTICE_INPUTS: usize = 16;
/// Node evaluations allowed for one pass of the full calculation.
const WORK: usize = 4_000_000;
/// And for all the passes of a command, which share it.
const TOTAL_WORK: usize = 100_000_000;
const MAX_NODES: usize = 200_000;

/// The first-order err stands if the full one is within this share of it (two significant digits, JCGM 101 7.9.2).
const AGREE: f64 = 0.01;
const AGREE_FIRST_LOOK: f64 = 0.003;
/// Share of the range of the inputs where the formula may have no value; more if one err away from each input it has one.
const MAX_UNDEFINED: f64 = 0.05;
const MAX_UNDEFINED_ANYWAY: f64 = 0.8;
const MAX_BUDGET: usize = 32;
const SOLVE_STEPS: usize = 60;

#[derive(Debug, Clone)]
pub enum Arg {
    Number(f64),
    Step(Arc<Curve>),
}

/// One step of a calculation that is not linear in its inputs.
#[derive(Debug)]
pub struct Curve {
    op: &'static str,
    args: Vec<Arg>,
    sources: Arc<BTreeSet<String>>,
    offset: f64,
    /// Factors of a linear combination
    factors: Vec<f64>,
    /// Derivatives of a linear leaf, or of the root of `solve`, with respect to each input
    slopes: Vec<(String, f64)>,
    /// The unknown of `solve`
    key: String,
}

/// A loop can chain thousands of steps, and dropping them one inside another would exhaust the stack.
impl Drop for Curve {
    fn drop(&mut self) {
        let mut pending: Vec<Arg> = std::mem::take(&mut self.args);
        while let Some(arg) = pending.pop() {
            if let Arg::Step(step) = arg {
                if let Some(mut last) = Arc::into_inner(step) {
                    pending.append(&mut last.args);
                }
            }
        }
    }
}

impl Curve {
    fn plain(op: &'static str, args: Vec<Arg>, sources: Arc<BTreeSet<String>>) -> Self {
        Self { op, args, sources, offset: 0.0, factors: Vec::new(), slopes: Vec::new(), key: String::new() }
    }

    pub fn leaf(val: f64, partials: &BTreeMap<String, f64>) -> Arc<Self> {
        let mut leaf = Self::plain("leaf", Vec::new(), Arc::new(partials.keys().cloned().collect()));
        leaf.offset = val;
        leaf.slopes = partials.iter().map(|(k, g)| (k.clone(), *g)).collect();
        Arc::new(leaf)
    }

    /// A step with at least one argument that is not a plain number.
    pub fn step(op: &'static str, args: Vec<Arg>, factors: Vec<f64>, offset: f64) -> Arc<Self> {
        let mut sources: Option<Arc<BTreeSet<String>>> = None;
        for arg in &args {
            let Arg::Step(step) = arg else { continue };
            match &mut sources {
                None => sources = Some(step.sources.clone()),
                Some(known) if step.sources.is_subset(known) => {}
                Some(known) => Arc::make_mut(known).extend(step.sources.iter().cloned()),
            }
        }
        let mut step = Self::plain(op, args, sources.unwrap_or_default());
        step.factors = factors;
        step.offset = offset;
        Arc::new(step)
    }

    /// Root of `residual` in the input `key`, near `root`.
    pub fn solve(key: &str, root: f64, partials: &BTreeMap<String, f64>, slope: f64, residual: Arc<Self>) -> Arc<Self> {
        let sources = residual.sources.iter().filter(|k| *k != key).cloned().collect();
        let mut step = Self::plain("solve", vec![Arg::Step(residual), Arg::Number(slope)], Arc::new(sources));
        step.offset = root;
        step.slopes = partials.iter().map(|(k, g)| (k.clone(), *g)).collect();
        step.key = key.to_string();
        Arc::new(step)
    }

    /// Stands for the steps of an intermediate value that nobody will ask about.
    pub fn draft() -> Arc<Self> {
        static DRAFT: OnceLock<Arc<Curve>> = OnceLock::new();
        DRAFT.get_or_init(|| Arc::new(Self::plain("draft", Vec::new(), Arc::default()))).clone()
    }

    pub fn sources(&self) -> &BTreeSet<String> {
        &self.sources
    }

    fn children(&self) -> impl Iterator<Item = &Arc<Curve>> {
        self.args.iter().filter_map(|a| if let Arg::Step(step) = a { Some(step) } else { None })
    }
}

pub type Renamed = HashMap<*const Curve, Arc<Curve>>;

/// The same calculation with other names for its inputs. `done` keeps shared steps shared.
pub fn rename(curve: &Arc<Curve>, names: &BTreeMap<String, String>, done: &mut Renamed) -> Arc<Curve> {
    let touched = |node: &Curve| names.keys().any(|k| node.sources.contains(k));
    if !touched(curve) {
        return curve.clone();
    }
    let new_name = |k: &String| names.get(k).unwrap_or(k).clone();
    for node in in_order(curve) {
        let id = Arc::as_ptr(node);
        if done.contains_key(&id) {
            continue;
        }
        let copy = if touched(node) {
            let args = node
                .args
                .iter()
                .map(|a| match a {
                    Arg::Step(step) => Arg::Step(done[&Arc::as_ptr(step)].clone()),
                    number => number.clone(),
                })
                .collect();
            let mut copy = Curve::plain(node.op, args, Arc::new(node.sources.iter().map(new_name).collect()));
            copy.offset = node.offset;
            copy.factors = node.factors.clone();
            copy.slopes = node.slopes.iter().map(|(k, g)| (new_name(k), *g)).collect();
            copy.slopes.sort_by(|a, b| a.0.cmp(&b.0));
            copy.key = node.key.clone();
            Arc::new(copy)
        } else {
            node.clone()
        };
        done.insert(id, copy);
    }
    done[&Arc::as_ptr(curve)].clone()
}

/// Every step once, after the steps it needs. Without recursion, because a loop can chain thousands.
fn in_order(root: &Arc<Curve>) -> Vec<&Arc<Curve>> {
    let mut order = Vec::new();
    let mut seen: HashSet<*const Curve> = HashSet::new();
    let mut pending = vec![(root, false)];
    while let Some((node, ready)) = pending.pop() {
        if ready {
            order.push(node);
        } else if seen.insert(Arc::as_ptr(node)) {
            pending.push((node, true));
            pending.extend(node.children().filter(|a| !seen.contains(&Arc::as_ptr(a))).map(|a| (a, false)));
        }
    }
    order
}

/// Steps to evaluate one point; `solve` repeats the ones that depend on its unknown.
fn cost(root: &Arc<Curve>) -> usize {
    in_order(root)
        .into_iter()
        .map(|node| {
            let tries = if node.op == "solve" { node.children().next().map_or(0, cost) } else { 0 };
            1 + node.args.len() / 8 + 10 * tries
        })
        .sum()
}

// --- Recomputing the graph on many points at once ---

type Values = Arc<Vec<f64>>;

fn crosses(x: &[f64]) -> bool {
    x.iter().any(|v| *v > 0.0) && x.iter().any(|v| *v < 0.0)
}

/// One pass over n points. `inputs` holds the distance of each input from its value.
struct Run {
    inputs: HashMap<String, Values>,
    n: usize,
    known: HashMap<*const Curve, Values>,
    /// Some points lie on each side of a value where the result is infinite.
    pole: bool,
}

impl Run {
    fn new(inputs: HashMap<String, Values>, n: usize) -> Self {
        Self { inputs, n, known: HashMap::new(), pole: false }
    }

    /// The result at each point; a point without a result is not finite.
    fn result(&mut self, root: &Arc<Curve>) -> Values {
        let order = in_order(root);
        let mut uses: HashMap<*const Curve, usize> = HashMap::new();
        for used in order.iter().flat_map(|node| node.children()) {
            *uses.entry(Arc::as_ptr(used)).or_insert(0) += 1;
        }
        for node in order {
            self.compute(node);
            // A double integral has thousands of steps, so the values that no step needs any more are dropped.
            for used in node.children() {
                let left = uses.entry(Arc::as_ptr(used)).or_insert(1);
                *left -= 1;
                if *left == 0 {
                    self.known.remove(&Arc::as_ptr(used));
                }
            }
        }
        self.known[&Arc::as_ptr(root)].clone()
    }

    fn compute(&mut self, node: &Arc<Curve>) {
        if !self.known.contains_key(&Arc::as_ptr(node)) {
            let y = Arc::new(self.apply(node));
            self.known.insert(Arc::as_ptr(node), y);
        }
    }

    fn line<'a>(&self, offset: f64, terms: impl Iterator<Item = (f64, &'a [f64])>) -> Vec<f64> {
        let mut y = vec![offset; self.n];
        for (c, x) in terms {
            y.iter_mut().zip(x).for_each(|(y, x)| *y += c * x);
        }
        y
    }

    /// Linear function of the inputs.
    fn along(&self, offset: f64, slopes: &[(String, f64)]) -> Vec<f64> {
        self.line(offset, slopes.iter().filter_map(|(k, g)| self.inputs.get(k).map(|x| (*g, x.as_slice()))))
    }

    fn apply(&mut self, node: &Curve) -> Vec<f64> {
        match node.op {
            "leaf" => return self.along(node.offset, &node.slopes),
            "solve" => return self.solve(node),
            _ => {}
        }
        let args: Vec<Values> = node
            .args
            .iter()
            .map(|a| match a {
                Arg::Number(x) => Arc::new(vec![*x; self.n]),
                Arg::Step(step) => self.known[&Arc::as_ptr(step)].clone(),
            })
            .collect();
        let each = |f: &dyn Fn(f64) -> f64| args[0].iter().map(|x| f(*x)).collect::<Vec<f64>>();
        let pair = |f: &dyn Fn(f64, f64) -> f64| args[0].iter().zip(args[1].iter()).map(|(a, b)| f(*a, *b)).collect();
        let column = |i: usize| args.iter().map(move |a| a[i]);
        let of_list = |f: &dyn Fn(&mut Vec<f64>) -> f64| -> Vec<f64> {
            let mut values = Vec::with_capacity(args.len());
            (0..self.n)
                .map(|i| {
                    values.clear();
                    values.extend(column(i));
                    if values.iter().all(|v| v.is_finite()) { f(&mut values) } else { f64::NAN }
                })
                .collect()
        };
        match node.op {
            "linear" => self.line(node.offset, node.factors.iter().copied().zip(args.iter().map(|a| a.as_slice()))),
            "mul" => pair(&|a, b| a * b),
            "div" => {
                self.pole |= crosses(&args[1]);
                pair(&|a, b| if b == 0.0 { f64::NAN } else { a / b })
            }
            "pow" => {
                self.pole |= args[1].iter().any(|b| *b < 0.0) && crosses(&args[0]);
                pair(&|a, b| if a == 0.0 && b < 0.0 { f64::NAN } else { a.powf(b) })
            }
            "atan2" => pair(&f64::atan2),
            "min" => of_list(&|v| stats::smallest(v)),
            "max" => of_list(&|v| stats::largest(v)),
            "median" => of_list(&|v| {
                v.sort_by(f64::total_cmp);
                let n = v.len();
                if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
            }),
            "variance" => of_list(&|v| {
                let first = v[0];
                let m = v.iter().map(|x| x - first).sum::<f64>() / v.len() as f64;
                v.iter().map(|x| (x - first - m) * (x - first - m)).sum::<f64>() / node.offset
            }),
            "tan" => {
                let turn = |x: f64| (x / std::f64::consts::PI + 0.5).floor();
                self.pole |= args[0].iter().any(|x| turn(*x) != turn(args[0][0]));
                each(&f64::tan)
            }
            "gamma" => {
                let below = |x: f64| x.floor().min(0.0);
                self.pole |= args[0].iter().any(|x| below(*x) != below(args[0][0]));
                each(&|x| special::gamma(x).unwrap_or(f64::NAN))
            }
            "abs" => each(&f64::abs),
            "sqrt" => each(&f64::sqrt),
            "sin" => each(&f64::sin),
            "cos" => each(&f64::cos),
            "exp" => each(&f64::exp),
            "log" => each(&f64::ln),
            "log10" => each(&f64::log10),
            "asin" => each(&f64::asin),
            "acos" => each(&f64::acos),
            "atan" => each(&f64::atan),
            "sinh" => each(&f64::sinh),
            "cosh" => each(&f64::cosh),
            "tanh" => each(&f64::tanh),
            "asinh" => each(&special::asinh),
            "acosh" => each(&|x| if x < 1.0 { f64::NAN } else { special::acosh(x) }),
            "atanh" => each(&special::atanh),
            "erf" => each(&special::erf),
            "erfc" => each(&special::erfc),
            _ => vec![f64::NAN; self.n],
        }
    }

    /// The root at each point by the secant method, from the root that the derivatives predict.
    fn solve(&mut self, node: &Curve) -> Vec<f64> {
        let (Some(residual), Some(Arg::Number(slope))) = (node.children().next(), node.args.get(1)) else {
            return vec![f64::NAN; self.n];
        };
        // Steps that do not depend on the unknown keep their values from one try to the next.
        let mut fixed = HashMap::new();
        for part in in_order(residual) {
            if !part.sources.contains(&node.key) {
                self.compute(part);
                fixed.insert(Arc::as_ptr(part), self.known[&Arc::as_ptr(part)].clone());
            }
        }
        let mut last_pole = false;
        let mut f = |at: &[f64]| -> Values {
            let mut inputs = self.inputs.clone();
            inputs.insert(node.key.clone(), Arc::new(at.to_vec()));
            let mut run = Run { inputs, n: self.n, known: fixed.clone(), pole: false };
            let y = run.result(residual);
            last_pole = run.pole;
            y
        };

        let mut x0 = self.along(0.0, &node.slopes);
        let mut f0 = f(&x0).to_vec();
        let size = x0.iter().fold(node.offset.abs(), |acc, x| acc.max(x.abs()));
        let goal: Vec<f64> = f0.iter().map(|y| 1e-6 * (y.abs() + slope.abs() * 1e-3 * size)).collect();
        let mut x1: Vec<f64> = x0
            .iter()
            .zip(&f0)
            .map(|(x, y)| {
                let next = x - y / slope;
                if next == *x { x + 1e-7 * size } else { next }
            })
            .collect();
        let mut done = vec![false; self.n];
        for _ in 0..SOLVE_STEPS {
            let f1 = f(&x1);
            let mut all = true;
            for i in 0..self.n {
                let same = f1[i] == 0.0 || f1[i] == f0[i];
                let x2 = if same { x1[i] } else { x1[i] - f1[i] * (x1[i] - x0[i]) / (f1[i] - f0[i]) };
                done[i] = (x2 - x1[i]).abs() <= 1e-9 * (node.offset + x2).abs().max(1e-6 * size);
                // A finished point stays where it is, where the secant has nothing left to divide by.
                if !done[i] {
                    (x0[i], f0[i], x1[i]) = (x1[i], f1[i], x2);
                }
                all &= done[i] || !x2.is_finite();
            }
            if all {
                break;
            }
        }
        let last = f(&x1);
        self.pole |= last_pole;
        (0..self.n)
            .map(|i| if done[i] && last[i].abs() <= goal[i] { node.offset + x1[i] } else { f64::NAN })
            .collect()
    }
}

// --- Points ---

/// Normal quantile (algorithm AS 241, Wichura 1988), for p up to one half.
fn lower_quantile(p: f64) -> f64 {
    let poly = |c: [f64; 8], r: f64| c.iter().fold(0.0, |acc, c| acc * r + c);
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        let num = poly(
            [
                2.50908_09287_30122_6727e+3, 3.34305_75583_58812_8105e+4, 6.72657_70927_00870_0853e+4,
                4.59219_53931_54987_1457e+4, 1.37316_93765_50946_1125e+4, 1.97159_09503_06551_4427e+3,
                1.33141_66789_17843_7745e+2, 3.38713_28727_96366_6080e+0,
            ],
            r,
        );
        let den = poly(
            [
                5.22649_52788_52854_5610e+3, 2.87290_85735_72194_2674e+4, 3.93078_95800_09271_0610e+4,
                2.12137_94301_58659_5867e+4, 5.39419_60214_24751_1077e+3, 6.87187_00749_20579_0830e+2,
                4.23133_30701_60091_1252e+1, 1.0,
            ],
            r,
        );
        return num * q / den;
    }
    let r = (-p.ln()).sqrt() - 1.6; // p is at least 1 / 32762, so the last branch of AS 241 is not needed
    let num = poly(
        [
            7.74545_01427_83414_07640e-4, 2.27238_44989_26918_45833e-2, 2.41780_72517_74506_11770e-1,
            1.27045_82524_52368_38258e+0, 3.64784_83247_63204_60504e+0, 5.76949_72214_60691_40550e+0,
            4.63033_78461_56545_29590e+0, 1.42343_71107_49683_57734e+0,
        ],
        r,
    );
    let den = poly(
        [
            1.05075_00716_44416_84324e-9, 5.47593_80849_95344_94600e-4, 1.51986_66563_61645_71966e-2,
            1.48103_97642_74800_74590e-1, 6.89767_33498_51000_04550e-1, 1.67638_48301_83803_84940e+0,
            2.05319_16266_37758_82187e+0, 1.0,
        ],
        r,
    );
    -num / den
}

/// Middle of each of n parts of the normal distribution that are equally likely.
fn quantiles(n: usize) -> Vec<f64> {
    let half: Vec<f64> = (0..n / 2).map(|i| lower_quantile((2 * i + 1) as f64 / (2 * n) as f64)).collect();
    let upper = half.iter().rev().map(|z| -z);
    half.iter().copied().chain(std::iter::once(0.0)).chain(upper).collect()
}

/// A fixed order of 0..n-1 for input number `which` (SplitMix64).
fn shuffled(n: usize, which: usize) -> Vec<usize> {
    let key = |i: usize| {
        let mut z = (which as u64).wrapping_mul(n as u64).wrapping_add(i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_cached_key(|i| key(*i));
    order
}

/// Normal values for each input at n points, after a first point with every input at its value.
fn points((n, multiplier): Size, inputs: usize) -> Vec<Values> {
    let table = quantiles(n);
    let mut g = 1;
    (0..inputs)
        .map(|j| {
            let mut z = Vec::with_capacity(n + 1);
            z.push(0.0);
            if j < LATTICE_INPUTS {
                z.extend((0..n).map(|k| table[(k * g + n / 2) % n]));
            } else {
                z.extend(shuffled(n, j).into_iter().map(|k| table[k]));
            }
            g = g * multiplier % n;
            Arc::new(z)
        })
        .collect()
}

/// Points with every input within one err: the corners, or some of them if there are many, and each axis.
fn corners(slopes: &[f64]) -> Vec<Values> {
    let n = slopes.len();
    let steepest: Vec<f64> = slopes.iter().map(|g| if *g >= 0.0 { 1.0 } else { -1.0 }).collect();
    let mut rows = vec![vec![0.0; n], steepest.clone(), steepest.iter().map(|s| -s).collect()];
    if n <= 10 {
        rows.extend((0..1usize << n).map(|i| (0..n).map(|j| if i >> j & 1 == 1 { 1.0 } else { -1.0 }).collect()));
    }
    for j in 0..n.min(256) {
        for s in [-1.0, -0.5, 0.5, 1.0] {
            let mut row = vec![0.0; n];
            row[j] = s;
            rows.push(row);
        }
    }
    (0..n).map(|j| Arc::new(rows.iter().map(|row| row[j]).collect())).collect()
}

/// Points where one input moves by its err, and where all move together to change the result by its err.
/// Just under it, so that one count, 1 ± 1, still has a logarithm.
fn one_err_away(slopes: &[f64], first: f64) -> Vec<Values> {
    let column = |j: usize| {
        let mut out = vec![0.0];
        for s in [-0.999, 0.999] {
            out.extend((0..slopes.len()).map(|k| if k == j { s } else { 0.0 }));
            if first > 0.0 {
                out.push(s * slopes[j] / first);
            }
        }
        Arc::new(out)
    };
    (0..slopes.len()).map(column).collect()
}

/// Result at each point, and whether there are points on both sides of a pole.
fn run(curve: &Arc<Curve>, names: &[&String], sigmas: &[f64], z: &[Values]) -> (Vec<f64>, bool) {
    let n = z[0].len();
    let block = (2_000_000 / in_order(curve).len().max(1)).clamp(64, n.max(64));
    let (mut y, mut pole) = (Vec::with_capacity(n), false);
    for lo in (0..n).step_by(block) {
        let hi = n.min(lo + block);
        let inputs = names
            .iter()
            .zip(sigmas)
            .zip(z)
            .map(|((k, s), z)| ((*k).clone(), Arc::new(z[lo..hi].iter().map(|z| s * z).collect())))
            .collect();
        let mut pass = Run::new(inputs, hi - lo);
        y.extend_from_slice(&pass.result(curve));
        pole |= pass.pole;
    }
    (y, pole)
}

// --- The spread of the results ---

/// What a formula gives over the range of its inputs.
#[derive(Debug, Clone)]
pub struct Spread {
    pub err: f64,
    pub mean: f64,
    /// Holds 95% of the results, with 2.5% on each side
    pub interval: (f64, f64),
    /// Largest change with every input within one err; `None` if it has no limit
    pub err_max: Option<f64>,
    pub budget: BTreeMap<String, f64>,
    /// Share of the range of the inputs without a result
    pub undefined: f64,
    /// A few extreme results decide the standard deviation, so `err` is half of the central 68%
    pub heavy: bool,
}

/// Why a result has no spread.
#[derive(Debug, Clone)]
pub enum NoSpread {
    /// The calculation is too long to repeat.
    TooLong,
    /// The formula has no value, or no limit, for much of the range of its inputs.
    Useless(String),
}

const ONE_SIGMA: f64 = 0.6826894921370859;

fn sorted(mut y: Vec<f64>) -> Vec<f64> {
    y.sort_by(f64::total_cmp);
    y
}

/// Middle part of sorted values.
fn central(ordered: &[f64], share: f64) -> (f64, f64) {
    let quantile = |share: f64| {
        let at = share * (ordered.len() - 1) as f64;
        let lo = at as usize;
        let hi = (lo + 1).min(ordered.len() - 1);
        ordered[lo] + (at - lo as f64) * (ordered[hi] - ordered[lo])
    };
    (quantile(0.5 - 0.5 * share), quantile(0.5 + 0.5 * share))
}

/// What to divide by so that squares fit in float64: 1 unless the numbers are extreme.
fn scale_of(values: impl Iterator<Item = f64>) -> f64 {
    let largest = values.fold(0.0, |acc: f64, v| acc.max(v.abs()));
    if largest == 0.0 || (largest > 1e-140 && largest < 1e140) { 1.0 } else { largest }
}

pub fn root_sum_squares(values: &[f64]) -> f64 {
    let scale = scale_of(values.iter().copied());
    // sum() of nothing is -0.0
    scale * values.iter().fold(0.0, |total, v| total + (v / scale) * (v / scale)).sqrt()
}

fn average(y: &[f64]) -> f64 {
    let scale = scale_of(y.iter().copied());
    scale * (y.iter().map(|y| y / scale).sum::<f64>() / y.len() as f64)
}

/// Standard deviation of y, and whether a few extreme values decide it.
///
/// `line` is the linear part of y, whose deviation `first` is known exactly, so the points only have to give how
/// much of it y follows and what is left.
fn deviation(y: &[f64], line: &[f64], first: f64) -> (f64, bool) {
    let scale = scale_of(y.iter().chain(line).copied().chain([first]));
    let (y, line): (Vec<f64>, Vec<f64>) = y.iter().zip(line).map(|(y, l)| (y / scale, l / scale)).unzip();
    let first = first / scale;
    let m = average(&y);
    let d: Vec<f64> = y.iter().map(|y| y - m).collect();
    let along: f64 = line.iter().map(|l| l * l).sum();
    let follow = if along > 0.0 { line.iter().zip(&d).map(|(l, d)| l * d).sum::<f64>() / along } else { 0.0 };
    let rest: f64 = line.iter().zip(&d).map(|(l, d)| (d - follow * l).powi(2)).sum();
    let var = (follow * first).powi(2) + rest / d.len() as f64;
    let total = sorted(d.iter().map(|d| d * d).collect());
    let size: f64 = total.iter().sum();
    let few: f64 = total[total.len() - (total.len() / 1000).max(1)..].iter().sum();
    if !var.is_finite() || !size.is_finite() {
        return (f64::INFINITY, true);
    }
    (scale * var.sqrt(), few > 0.5 * size)
}

/// Work allowed to measure a result.
pub struct Effort<'a> {
    /// Results that share the work allowed: the values of a list, which have no budget of errors.
    pub results: usize,
    /// Asked before each part of the calculation, with its node evaluations.
    pub allow: &'a dyn Fn(usize) -> bool,
}

/// Spread of a result, or `None` where the first-order uncertainty describes it.
///
/// `noise` is the rounding error of the result: a smaller spread means nothing.
pub fn measure(
    curve: &Arc<Curve>,
    val: f64,
    partials: &BTreeMap<String, f64>,
    sigmas: &HashMap<String, f64>,
    noise: f64,
    effort: &Effort,
) -> Result<Option<Spread>, NoSpread> {
    let err_of = |k: &String| sigmas.get(k).copied().unwrap_or(0.0);
    let names: Vec<&String> = curve.sources.iter().filter(|k| err_of(k) > 0.0).collect();
    if names.is_empty() {
        return Ok(None);
    }
    let errs: Vec<f64> = names.iter().map(|k| err_of(k)).collect();
    let slopes: Vec<f64> = names.iter().zip(&errs).map(|(k, e)| partials.get(*k).copied().unwrap_or(0.0) * e).collect();
    let first = root_sum_squares(&slopes);
    let steps = cost(curve);
    let mut groups: Vec<(&str, Vec<usize>)> = Vec::new();
    for (i, k) in names.iter().enumerate() {
        let name = source_name(k);
        match groups.iter_mut().find(|(known, _)| *known == name) {
            Some((_, own)) => own.push(i),
            None => groups.push((name, vec![i])),
        }
    }
    let mut per_point = (steps + names.len()).saturating_mul(effort.results);
    // One more pass for each input tells how much of the err comes from it.
    let all_passes = per_point.saturating_mul(1 + groups.len());
    let itemized = effort.results == 1
        && groups.len() > 1
        && groups.len() <= MAX_BUDGET
        && SIZES[2].0.saturating_mul(all_passes) <= TOTAL_WORK;
    if itemized {
        per_point = all_passes;
    }
    let allow = |points: usize| {
        points.saturating_mul(per_point) <= TOTAL_WORK && (effort.allow)(points * per_point / effort.results)
    };
    if steps > MAX_NODES || !allow(FIRST_LOOK.0) {
        return Err(NoSpread::TooLong);
    }
    let look = |size: Size| {
        let z = points(size, names.len());
        let (y, pole) = run(curve, &names, &errs, &z);
        let mut line = vec![0.0; y.len()];
        for (g, z) in slopes.iter().zip(&z) {
            line.iter_mut().zip(z.iter()).for_each(|(l, z)| *l += g * z);
        }
        let center = y[0];
        (y.into_iter().map(|y| y - center).collect::<Vec<f64>>(), line, z, pole)
    };

    let (y, line, _, pole) = look(FIRST_LOOK);
    if !pole && y.iter().all(|y| y.is_finite()) {
        let (err, _) = deviation(&y[1..], &line[1..], first);
        let rounding = y.iter().fold(first, |acc, y| acc.max(y.abs())) <= 16.0 * noise;
        if rounding || err.is_finite() && (err - first).abs() <= AGREE_FIRST_LOOK * err.max(first) {
            return Ok(None);
        }
    }

    let most = if names.len() > LATTICE_INPUTS { SIZES[1].0 } else { SIZES[0].0 };
    let fits = |s: &&Size| {
        s.0 <= most && s.0.saturating_mul(steps + names.len()) <= WORK && s.0.saturating_mul(per_point) <= TOTAL_WORK
    };
    let size = *SIZES.iter().find(fits).unwrap_or(&SIZES[2]);
    if !allow(size.0) {
        return Err(NoSpread::TooLong);
    }
    let (y, line, z, pole) = look(size);
    let ok: Vec<bool> = y.iter().enumerate().map(|(i, y)| i > 0 && y.is_finite()).collect(); // point 0 is not a result
    let count = ok.iter().filter(|ok| **ok).count();
    let undefined = 1.0 - count as f64 / size.0 as f64;
    let mut useless = undefined > MAX_UNDEFINED_ANYWAY;
    if undefined > MAX_UNDEFINED && !useless {
        // Many inputs that seldom reach such a place add up, as in the fit of a decay down to a few counts.
        let (near, _) = run(curve, &names, &errs, &one_err_away(&slopes, first));
        useless = !near.iter().all(|y| y.is_finite());
    }
    if useless {
        return Err(NoSpread::Useless(format!(
            "the formula has no result for {:.0}% of the range that the err of its inputs covers",
            100.0 * undefined
        )));
    }
    let keep = |x: &[f64]| -> Vec<f64> { x.iter().zip(&ok).filter(|(_, ok)| **ok).map(|(x, _)| *x).collect() };
    let results = keep(&y);
    let (mut err, tails) = if undefined > 0.0 {
        deviation(&results, &vec![0.0; count], 0.0) // part of the linear part is missing too
    } else {
        deviation(&results, &keep(&line), first)
    };
    let heavy = tails || pole;
    if undefined < 0.001 && !heavy && (err - first).abs() <= AGREE * err.max(first) {
        return Ok(None);
    }
    let mean = val + average(&results);
    let ordered = sorted(results);
    if heavy {
        let (low, high) = central(&ordered, ONE_SIGMA);
        if !(low <= 0.0 && 0.0 <= high) {
            let message = "the err of its inputs reaches values where the result grows without limit, so it has no useful err";
            return Err(NoSpread::Useless(message.into()));
        }
        err = 0.5 * high - 0.5 * low;
    }
    let interval = central(&ordered, 0.95);

    let (near, _) = run(curve, &names, &errs, &corners(&slopes));
    let reach = near.iter().fold(0.0f64, |acc, y| acc.max((y - near[0]).abs()));
    let err_max = near.iter().all(|y| y.is_finite()).then_some(reach);

    let mut budget = BTreeMap::new();
    for (name, own) in &groups {
        let share = if groups.len() == 1 {
            err
        } else if !itemized {
            root_sum_squares(&own.iter().map(|i| slopes[*i]).collect::<Vec<f64>>())
        } else {
            // What changes when this input stays at its value.
            let still: Vec<Values> =
                z.iter().enumerate().map(|(i, z)| if own.contains(&i) { Arc::new(vec![0.0; z.len()]) } else { z.clone() }).collect();
            let (fixed, _) = run(curve, &names, &errs, &still);
            let change: Vec<f64> = (1..y.len())
                .filter(|i| ok[*i] && fixed[*i].is_finite())
                .map(|i| y[i] - (fixed[i] - fixed[0]))
                .collect();
            if heavy {
                let (low, high) = central(&sorted(change), ONE_SIGMA);
                0.5 * high - 0.5 * low
            } else {
                deviation(&change, &vec![0.0; change.len()], 0.0).0
            }
        };
        budget.insert(name.to_string(), share);
    }
    Ok(Some(Spread {
        err,
        mean: if mean.abs() < 1e-12 * err { 0.0 } else { mean },
        interval: (val + interval.0, val + interval.1),
        err_max,
        budget,
        undefined,
        heavy,
    }))
}
