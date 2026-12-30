//! Special functions in f64 that the standard library does not provide.
//!
//! `src/cgrm/special.py` is the Python counterpart; its standard library already has gamma and erf.

use std::f64::consts::PI;

/// B(2n) / (2n (2n - 1)) for n = 1..8, Stirling's series for the logarithm of gamma.
const STIRLING_SERIES: [f64; 8] = [
    1.0 / 12.0, -1.0 / 360.0, 1.0 / 1260.0, -1.0 / 1680.0,
    1.0 / 1188.0, -691.0 / 360360.0, 1.0 / 156.0, -3617.0 / 122400.0,
];
/// B(2n) / 2n for n = 1..8, the asymptotic series of digamma.
const DIGAMMA_SERIES: [f64; 8] = [
    1.0 / 12.0, -1.0 / 120.0, 1.0 / 252.0, -1.0 / 240.0,
    1.0 / 132.0, -691.0 / 32760.0, 1.0 / 12.0, -3617.0 / 8160.0,
];

fn horner(coeffs: &[f64], x: f64) -> f64 {
    coeffs.iter().rev().fold(0.0, |acc, c| c + acc * x)
}

/// Terms of Stirling's formula that vanish as x grows. Needs x >= 12.
fn stirling_tail(x: f64) -> f64 {
    horner(&STIRLING_SERIES, 1.0 / (x * x)) / x
}

/// Gamma function: gamma(n + 1) = n! for a whole number n.
pub fn gamma(x: f64) -> Result<f64, String> {
    if x <= 0.0 && x == x.floor() {
        return Err("gamma() is not defined at 0 or at negative integers.".into());
    }
    let val = if x < 0.0 {
        // Reflection, with the sine taken from the distance to the nearest integer.
        let nearest = x.round();
        let sine = (PI * (x - nearest)).sin() * if nearest % 2.0 == 0.0 { 1.0 } else { -1.0 };
        PI / (sine * gamma_positive(-x)) / -x
    } else {
        gamma_positive(x)
    };
    if val.is_finite() {
        Ok(val)
    } else {
        Err("gamma() overflows float64 above 171.62.".into())
    }
}

fn gamma_positive(x: f64) -> f64 {
    if x == x.floor() && x <= 23.0 {
        return (2..x as u32).fold(1.0, |acc, k| acc * k as f64); // factorials up to 22! are exact
    }
    let (mut big, mut divisor) = (x, 1.0);
    while big < 12.0 {
        divisor *= big;
        big += 1.0;
    }
    // x^(x - 1/2) in two halves, so that it does not overflow before e^-x brings it back.
    let half_power = big.powf(0.5 * big - 0.25);
    half_power * (-big).exp() * half_power * (2.0 * PI).sqrt() * stirling_tail(big).exp() / divisor
}

/// Logarithm of gamma for x > 0.
pub fn ln_gamma(x: f64) -> f64 {
    let (mut big, mut divisor) = (x, 1.0);
    while big < 12.0 {
        divisor *= big;
        big += 1.0;
    }
    (big - 0.5) * big.ln() - big + 0.5 * (2.0 * PI).ln() + stirling_tail(big) - divisor.ln()
}

/// Logarithmic derivative of gamma, which carries the uncertainty of gamma's argument.
pub fn digamma(x: f64) -> f64 {
    if x <= 0.0 {
        return digamma(1.0 - x) - PI / (PI * (x - x.round())).tan();
    }
    let (mut big, mut shift) = (x, 0.0);
    while big < 12.0 {
        shift += 1.0 / big;
        big += 1.0;
    }
    let inv_sq = 1.0 / (big * big);
    big.ln() - 0.5 / big - inv_sq * horner(&DIGAMMA_SERIES, inv_sq) - shift
}

/// e^(-x^2), keeping the part of x^2 that rounding drops.
fn exp_neg_square(x: f64) -> f64 {
    let sq = x * x;
    (-sq).exp() * (1.0 - x.mul_add(x, -sq))
}

pub fn erf(x: f64) -> f64 {
    let ax = x.abs();
    let val = if ax < 1.5 {
        // Series with positive terms only, so nothing cancels.
        let (mut term, mut sum, mut n) = (ax, ax, 0.0);
        while term > 1e-17 * sum {
            n += 1.0;
            term *= 2.0 * ax * ax / (2.0 * n + 1.0);
            sum += term;
        }
        2.0 / PI.sqrt() * exp_neg_square(ax) * sum
    } else {
        1.0 - erfc(ax)
    };
    val.copysign(x)
}

pub fn erfc(x: f64) -> f64 {
    if x < 1.0 {
        return 1.0 - erf(x);
    }
    if x > 28.0 {
        return 0.0; // below the smallest float64
    }
    // Continued fraction x + (1/2)/(x + (2/2)/(x + (3/2)/(x + ...))), from the inside out.
    let terms = (16.0 + 200.0 / (x * x)) as u32;
    let tail = (1..=terms).rev().fold(x, |acc, k| x + 0.5 * k as f64 / acc);
    exp_neg_square(x) / PI.sqrt() / tail
}

// The standard library's inverse hyperbolic functions lose digits near -1 or 1.

pub fn asinh(x: f64) -> f64 {
    let ax = x.abs();
    let val = if ax > 1e8 {
        ax.ln() + std::f64::consts::LN_2
    } else {
        (ax + ax * ax / (1.0 + 1f64.hypot(ax))).ln_1p()
    };
    val.copysign(x)
}

pub fn acosh(x: f64) -> f64 {
    if x > 1e8 {
        return x.ln() + std::f64::consts::LN_2;
    }
    let t = x - 1.0;
    (t + (t * (t + 2.0)).sqrt()).ln_1p()
}

pub fn atanh(x: f64) -> f64 {
    let ax = x.abs();
    (0.5 * (2.0 * ax / (1.0 - ax)).ln_1p()).copysign(x)
}

// --- Tail probabilities of the t, F and chi-square distributions ---

/// b0 + a1/(b1 + a2/(b2 + ...)) by the modified Lentz method; `terms(n)` returns (a_n, b_n).
fn continued_fraction(b0: f64, terms: impl Fn(f64) -> (f64, f64)) -> Result<f64, String> {
    let nonzero = |x: f64| if x == 0.0 { 1e-300 } else { x };
    let mut f = nonzero(b0);
    let (mut c, mut d) = (f, 0.0);
    for n in 1..100_000 {
        let (a, b) = terms(n as f64);
        d = 1.0 / nonzero(b + a * d);
        c = nonzero(b + a / c);
        f *= c * d;
        if (c * d - 1.0).abs() < 4e-16 {
            return Ok(f);
        }
    }
    Err("A probability did not converge.".into())
}

/// Regularized incomplete beta function I_x(a, b), with y = 1 - x given apart to keep its digits.
fn beta_fraction(a: f64, b: f64, x: f64, y: f64) -> Result<f64, String> {
    if x <= 0.0 {
        return Ok(0.0);
    }
    if y <= 0.0 {
        return Ok(1.0);
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return Ok(1.0 - beta_fraction(b, a, y, x)?);
    }
    let terms = |n: f64| {
        let m = (n / 2.0).floor();
        if n % 2.0 == 0.0 {
            (m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m)), 1.0)
        } else {
            (-(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0)), 1.0)
        }
    };
    let ln_x = if x < 0.5 { x.ln() } else { (-y).ln_1p() };
    let ln_y = if y < 0.5 { y.ln() } else { (-x).ln_1p() };
    let front = a * ln_x + b * ln_y + ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b);
    Ok(front.exp() / a / continued_fraction(1.0, terms)?)
}

/// Probability of a Student t at least this far from zero, on either side.
pub fn t_two_sided(t: f64, df: f64) -> Result<f64, String> {
    let r = t / df.sqrt();
    if r.abs() > 1e150 {
        return Ok(0.0);
    }
    beta_fraction(0.5 * df, 0.5, 1.0 / (1.0 + r * r), r * r / (1.0 + r * r))
}

/// Probability of an F ratio at least this large.
pub fn f_upper(f: f64, df1: f64, df2: f64) -> Result<f64, String> {
    let r = f * df1 / df2;
    if r > 1e300 {
        return Ok(0.0);
    }
    beta_fraction(0.5 * df2, 0.5 * df1, 1.0 / (1.0 + r), r / (1.0 + r))
}

/// Probability of a chi-square at least this large.
pub fn chi2_upper(chi2: f64, df: f64) -> Result<f64, String> {
    let (a, x) = (0.5 * df, 0.5 * chi2);
    if x <= 0.0 {
        return Ok(1.0);
    }
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let (mut n, mut term) = (a, 1.0 / a);
        let mut total = term;
        while term > 1e-17 * total {
            n += 1.0;
            term *= x / n;
            total += term;
        }
        return Ok(1.0 - front * total);
    }
    if front == 0.0 {
        return Ok(0.0);
    }
    Ok(front / continued_fraction(x + 1.0 - a, |n| (-n * (n - a), x + 2.0 * n + 1.0 - a))?)
}
