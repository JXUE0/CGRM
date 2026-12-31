//! Scientific kernel for CGRM (Rust): SI Dimensional Analysis, CODATA 2022, IUPAC Periodic Table.

use std::f64::consts::{E, PI};

/// 7 SI base dimensions: [m, kg, s, A, K, mol, cd]
pub type Dims = [i32; 7];
pub const ZERO_DIMS: Dims = [0, 0, 0, 0, 0, 0, 0];

const DIM_NAMES: [&str; 7] = ["m", "kg", "s", "A", "K", "mol", "cd"];

/// Largest exponent of a base unit. Physics needs far smaller ones, and larger ones would overflow after some products.
const MAX_EXPONENT: i32 = 99;

fn checked(dims: [i64; 7]) -> Result<Dims, String> {
    if dims.iter().any(|e| e.abs() > MAX_EXPONENT as i64) {
        return Err(format!("A unit has an exponent beyond {MAX_EXPONENT}."));
    }
    Ok(dims.map(|e| e as i32))
}

pub fn dims_add(a: Dims, b: Dims) -> Result<Dims, String> {
    checked(std::array::from_fn(|i| a[i] as i64 + b[i] as i64))
}

pub fn dims_sub(a: Dims, b: Dims) -> Result<Dims, String> {
    checked(std::array::from_fn(|i| a[i] as i64 - b[i] as i64))
}

pub fn dims_neg(a: Dims) -> Dims {
    [-a[0], -a[1], -a[2], -a[3], -a[4], -a[5], -a[6]]
}

pub fn dims_scale(a: Dims, factor: f64) -> Result<Dims, String> {
    if a == ZERO_DIMS {
        return Ok(ZERO_DIMS);
    }
    let mut out = [0i64; 7];
    for i in 0..7 {
        let scaled = (a[i] as f64) * factor;
        let rounded = scaled.round();
        if (scaled - rounded).abs() > 1e-9 {
            return Err(format!(
                "Fractional SI dimension from exponent {factor} on [{}].",
                format_dims(a)
            ));
        }
        out[i] = rounded as i64;
    }
    checked(out)
}

pub fn dims_sqrt(a: Dims) -> Result<Dims, String> {
    if a == ZERO_DIMS {
        return Ok(ZERO_DIMS);
    }
    let mut out = [0i32; 7];
    for i in 0..7 {
        if a[i] % 2 != 0 {
            return Err(format!(
                "Cannot take sqrt of [{}]: odd SI exponent produces non-integer dimension.",
                format_dims(a)
            ));
        }
        out[i] = a[i] / 2;
    }
    Ok(out)
}

pub fn format_dims(dims: Dims) -> String {
    let canonical = match dims {
        [0, 0, 0, 0, 0, 0, 0] => Some("1"),
        [1, 0, 0, 0, 0, 0, 0] => Some("m"),
        [0, 1, 0, 0, 0, 0, 0] => Some("kg"),
        [0, 0, 1, 0, 0, 0, 0] => Some("s"),
        [0, 0, 0, 1, 0, 0, 0] => Some("A"),
        [0, 0, 0, 0, 1, 0, 0] => Some("K"),
        [0, 0, 0, 0, 0, 1, 0] => Some("mol"),
        [0, 0, 0, 0, 0, 0, 1] => Some("cd"),
        [1, 0, -1, 0, 0, 0, 0] => Some("m/s"),
        [1, 0, -2, 0, 0, 0, 0] => Some("m/s^2"),
        [1, 1, -2, 0, 0, 0, 0] => Some("N"),
        [-1, 1, -2, 0, 0, 0, 0] => Some("Pa"),
        [2, 1, -2, 0, 0, 0, 0] => Some("J"),
        [2, 1, -3, 0, 0, 0, 0] => Some("W"),
        [0, 0, 1, 1, 0, 0, 0] => Some("C"),
        [2, 1, -3, -1, 0, 0, 0] => Some("V"),
        [-2, -1, 4, 2, 0, 0, 0] => Some("F"),
        [2, 1, -3, -2, 0, 0, 0] => Some("ohm"),
        [0, 1, -2, -1, 0, 0, 0] => Some("T"),
        [2, 1, -2, -1, 0, 0, 0] => Some("Wb"),
        [2, 1, -2, -2, 0, 0, 0] => Some("H"),
        [0, 1, 0, 0, 0, -1, 0] => Some("kg/mol"),
        [2, 1, -2, 0, -1, -1, 0] => Some("J/(mol*K)"),
        [2, 1, -2, 0, -1, 0, 0] => Some("J/K"),
        [-3, 1, 0, 0, 0, 0, 0] => Some("kg/m^3"),
        [2, 0, 0, 0, 0, 0, 0] => Some("m^2"),
        [3, 0, 0, 0, 0, 0, 0] => Some("m^3"),
        _ => None,
    };
    if let Some(s) = canonical {
        return s.to_string();
    }
    let mut num = Vec::new();
    let mut den = Vec::new();
    for i in 0..7 {
        let e = dims[i];
        if e > 0 {
            if e == 1 {
                num.push(DIM_NAMES[i].to_string());
            } else {
                num.push(format!("{}^{}", DIM_NAMES[i], e));
            }
        } else if e < 0 {
            let ae = -e;
            if ae == 1 {
                den.push(DIM_NAMES[i].to_string());
            } else {
                den.push(format!("{}^{}", DIM_NAMES[i], ae));
            }
        }
    }
    let num_s = if num.is_empty() {
        "1".to_string()
    } else {
        num.join("*")
    };
    if den.is_empty() {
        return num_s;
    }
    let den_s = den.join("*");
    if den.len() > 1 {
        format!("{num_s}/({den_s})")
    } else {
        format!("{num_s}/{den_s}")
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UnitSpec {
    pub scale: f64,
    pub dims: Dims,
    pub offset: f64,
    pub is_temperature_abs: bool,
}

fn lookup_base_atom(sym: &str) -> Option<(f64, Dims, bool)> {
    match sym {
        "1" | "dimensionless" => Some((1.0, ZERO_DIMS, false)),
        // Counting words. The SI gives a number of entities the unit one.
        "count" | "counts" | "particle" | "particles" | "atom" | "atoms" | "nucleus" | "nuclei" | "molecule"
        | "molecules" | "ion" | "ions" | "electron" | "electrons" | "photon" | "photons" | "event" | "events"
        | "decay" | "decays" => Some((1.0, ZERO_DIMS, false)),
        "rad" => Some((1.0, ZERO_DIMS, true)),
        "deg" => Some((PI / 180.0, ZERO_DIMS, false)),
        "m" => Some((1.0, [1, 0, 0, 0, 0, 0, 0], true)),
        "g" => Some((1e-3, [0, 1, 0, 0, 0, 0, 0], true)),
        "s" => Some((1.0, [0, 0, 1, 0, 0, 0, 0], true)),
        "A" => Some((1.0, [0, 0, 0, 1, 0, 0, 0], true)),
        "K" => Some((1.0, [0, 0, 0, 0, 1, 0, 0], true)),
        // Temperature differences: same size as a kelvin, no 273.15 offset, may be negative
        "delta_degC" | "delta_K" => Some((1.0, [0, 0, 0, 0, 1, 0, 0], false)),
        "mol" => Some((1.0, [0, 0, 0, 0, 0, 1, 0], true)),
        "cd" => Some((1.0, [0, 0, 0, 0, 0, 0, 1], true)),
        "Hz" => Some((1.0, [0, 0, -1, 0, 0, 0, 0], true)),
        "N" => Some((1.0, [1, 1, -2, 0, 0, 0, 0], true)),
        "Pa" => Some((1.0, [-1, 1, -2, 0, 0, 0, 0], true)),
        "J" => Some((1.0, [2, 1, -2, 0, 0, 0, 0], true)),
        "W" => Some((1.0, [2, 1, -3, 0, 0, 0, 0], true)),
        "C" => Some((1.0, [0, 0, 1, 1, 0, 0, 0], true)),
        "V" => Some((1.0, [2, 1, -3, -1, 0, 0, 0], true)),
        "F" => Some((1.0, [-2, -1, 4, 2, 0, 0, 0], true)),
        "ohm" => Some((1.0, [2, 1, -3, -2, 0, 0, 0], true)),
        "T" => Some((1.0, [0, 1, -2, -1, 0, 0, 0], true)),
        "Wb" => Some((1.0, [2, 1, -2, -1, 0, 0, 0], true)),
        "H" => Some((1.0, [2, 1, -2, -2, 0, 0, 0], true)),
        "eV" => Some((1.602176634e-19, [2, 1, -2, 0, 0, 0, 0], true)),
        "L" => Some((1e-3, [3, 0, 0, 0, 0, 0, 0], true)),
        "atm" => Some((101325.0, [-1, 1, -2, 0, 0, 0, 0], false)),
        "bar" => Some((1e5, [-1, 1, -2, 0, 0, 0, 0], true)),
        "cal" => Some((4.184, [2, 1, -2, 0, 0, 0, 0], true)),
        "min" | "minute" | "minutes" => Some((60.0, [0, 0, 1, 0, 0, 0, 0], false)),
        "h" | "hr" | "hour" | "hours" => Some((3600.0, [0, 0, 1, 0, 0, 0, 0], false)),
        "d" | "day" | "days" => Some((86400.0, [0, 0, 1, 0, 0, 0, 0], false)),
        "Angstrom" => Some((1e-10, [1, 0, 0, 0, 0, 0, 0], false)),
        "Da" => Some((1.66053906892e-27, [0, 1, 0, 0, 0, 0, 0], true)),
        "amu" => Some((1.66053906892e-27, [0, 1, 0, 0, 0, 0, 0], false)),
        _ => None,
    }
}

fn lookup_prefix(c: char) -> Option<f64> {
    match c {
        'p' => Some(1e-12),
        'n' => Some(1e-9),
        'u' | 'µ' => Some(1e-6),
        'm' => Some(1e-3),
        'c' => Some(1e-2),
        'd' => Some(1e-1),
        'k' => Some(1e3),
        'M' => Some(1e6),
        'G' => Some(1e9),
        'T' => Some(1e12),
        _ => None,
    }
}

fn lookup_unit_atom(sym: &str) -> Result<(f64, Dims), String> {
    if let Some((scale, dims, _)) = lookup_base_atom(sym) {
        return Ok((scale, dims));
    }
    let mut chars = sym.chars();
    if let Some(first) = chars.next() {
        let rest = chars.as_str();
        if !rest.is_empty() {
            if let (Some(pf), Some((scale, dims, true))) = (lookup_prefix(first), lookup_base_atom(rest)) {
                return Ok((pf * scale, dims));
            }
        }
    }
    Err(format!("Unknown SI unit symbol '{sym}'."))
}

fn tokenize_unit(s: &str) -> Result<Vec<String>, String> {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < n {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '*' && i + 1 < n && chars[i + 1] == '*' {
            toks.push("**".into());
            i += 2;
            continue;
        }
        if matches!(c, '*' | '/' | '^' | '(' | ')') {
            toks.push(c.to_string());
            i += 1;
            continue;
        }
        if c == '-' || c.is_ascii_digit() {
            let start = i;
            if c == '-' {
                i += 1;
            }
            let dstart = i;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i == dstart {
                return Err(format!("Invalid '-' in unit string '{s}'."));
            }
            toks.push(chars[start..i].iter().collect());
            continue;
        }
        if c.is_ascii_alphabetic() || c == 'µ' {
            let start = i;
            while i < n && (chars[i].is_ascii_alphabetic() || chars[i] == 'µ' || chars[i] == '_') {
                i += 1;
            }
            toks.push(chars[start..i].iter().collect());
            continue;
        }
        return Err(format!("Invalid character '{c}' in unit string '{s}'."));
    }
    Ok(toks)
}

/// Signs that people write in units. A dot or a space between units is a product, as in SI.
fn plain_signs(s: &str) -> String {
    let mut out = String::new();
    let mut raised = false;
    for c in s.chars() {
        let power = "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().position(|d| d == c).map(|d| d.to_string());
        let power = if c == '⁻' { Some("-".to_string()) } else { power };
        if let Some(power) = power {
            if !raised {
                out.push('^');
            }
            out.push_str(&power);
            raised = true;
            continue;
        }
        raised = false;
        match c {
            '·' | '⋅' | '×' => out.push(' '),
            'μ' => out.push('µ'),
            'Ω' | '\u{2126}' => out.push_str("ohm"),
            _ => out.push(c),
        }
    }
    out.trim().to_string()
}

/// The parser is recursive, so the text is bounded.
pub const MAX_UNIT_CHARS: usize = 64;

const AMBIGUOUS: &str = "can be read in two ways; put the units after '/' in parentheses, as in 'J/(kg*K)'.";

/// Parse an SI unit expression. `degC` and `K` alone are absolute temperatures; `delta_degC` and
/// `delta_K` are differences.
pub fn parse_unit(unit_str: &str) -> Result<UnitSpec, String> {
    if unit_str.chars().count() > MAX_UNIT_CHARS {
        return Err(format!("A unit has at most {MAX_UNIT_CHARS} characters."));
    }
    let s = unit_str.trim();
    if s.is_empty() || s == "1" || s == "dimensionless" {
        return Ok(UnitSpec {
            scale: 1.0,
            dims: ZERO_DIMS,
            offset: 0.0,
            is_temperature_abs: false,
        });
    }
    if s == "degC" || s == "°C" {
        return Ok(UnitSpec {
            scale: 1.0,
            dims: [0, 0, 0, 0, 1, 0, 0],
            offset: 273.15,
            is_temperature_abs: true,
        });
    }
    if s == "K" {
        return Ok(UnitSpec {
            scale: 1.0,
            dims: [0, 0, 0, 0, 1, 0, 0],
            offset: 0.0,
            is_temperature_abs: true,
        });
    }

    let toks = tokenize_unit(&plain_signs(s))?;
    let mut idx = 0usize;

    fn parse_expr(toks: &[String], idx: &mut usize) -> Result<(f64, Dims), String> {
        let (mut scale, mut dims) = parse_factor(toks, idx)?;
        let mut divided = false;
        while *idx < toks.len() {
            let mut op = toks[*idx].as_str();
            if op == "*" || op == "/" {
                divided |= op == "/";
                *idx += 1;
            } else if op == "(" || op.starts_with(char::is_alphabetic) {
                if divided {
                    return Err(AMBIGUOUS.into());
                }
                op = "*";
            } else {
                break;
            }
            let (rs, rd) = parse_factor(toks, idx)?;
            if op == "*" {
                scale *= rs;
                dims = dims_add(dims, rd)?;
            } else {
                scale /= rs;
                dims = dims_sub(dims, rd)?;
            }
        }
        Ok((scale, dims))
    }

    fn parse_factor(toks: &[String], idx: &mut usize) -> Result<(f64, Dims), String> {
        let (mut scale, mut dims) = parse_atom(toks, idx)?;
        if *idx < toks.len() && (toks[*idx] == "^" || toks[*idx] == "**") {
            *idx += 1;
            if *idx >= toks.len() {
                return Err("Missing exponent in unit string.".into());
            }
            let digits = toks[*idx].trim_start_matches(['+', '-']);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("Unit exponent must be an integer, got '{}'.", toks[*idx]));
            }
            // A longer number than i32 holds is beyond the largest exponent too.
            let exp: i32 = toks[*idx].parse().unwrap_or(i32::MAX);
            *idx += 1;
            dims = checked(dims.map(|e| e as i64 * exp as i64))?;
            scale = scale.powi(exp.clamp(-MAX_EXPONENT, MAX_EXPONENT));
        }
        Ok((scale, dims))
    }

    fn parse_atom(toks: &[String], idx: &mut usize) -> Result<(f64, Dims), String> {
        if *idx >= toks.len() {
            return Err("Unexpected end of unit string.".into());
        }
        let tok = toks[*idx].as_str();
        if tok == "(" {
            *idx += 1;
            let res = parse_expr(toks, idx)?;
            if *idx >= toks.len() || toks[*idx] != ")" {
                return Err("Unclosed '(' in unit string.".into());
            }
            *idx += 1;
            return Ok(res);
        }
        if tok == "1" {
            *idx += 1;
            return Ok((1.0, ZERO_DIMS));
        }
        *idx += 1;
        lookup_unit_atom(tok)
    }

    let (scale, dims) = parse_expr(&toks, &mut idx).map_err(|m| {
        if m == AMBIGUOUS { format!("'{unit_str}' {m}") } else { m }
    })?;
    if idx != toks.len() {
        return Err(format!("Unexpected token '{}' in unit '{unit_str}'.", toks[idx]));
    }
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!("The unit '{unit_str}' is too large or too small for float64."));
    }
    Ok(UnitSpec {
        scale,
        dims,
        offset: 0.0,
        is_temperature_abs: false,
    })
}

// =====================================================================
// CODATA 2022 FUNDAMENTAL CONSTANTS
// Source: https://physics.nist.gov/cuu/Constants/Table/allascii.txt
// =====================================================================

#[derive(Debug, Clone, Copy)]
pub struct PhysicalConstant {
    pub value: f64,
    pub err: f64,
    pub dims: Dims,
}

/// Names accepted by [`lookup_codata`], used to suggest a constant when a name is not defined.
pub const CODATA_NAMES: [&str; 17] = [
    "pi", "euler_e", "c_0", "h_planck", "hbar", "k_B", "N_A", "R_gas", "e_charge", "G_grav", "g_0", "m_e", "m_p",
    "eps_0", "mu_0", "sigma_sb", "F_faraday",
];

pub fn lookup_codata(name: &str) -> Option<PhysicalConstant> {
    match name {
        "pi" => Some(PhysicalConstant { value: PI, err: 0.0, dims: ZERO_DIMS }),
        "euler_e" => Some(PhysicalConstant { value: E, err: 0.0, dims: ZERO_DIMS }),
        "c_0" => Some(PhysicalConstant { value: 299792458.0, err: 0.0, dims: [1, 0, -1, 0, 0, 0, 0] }),
        "h_planck" => Some(PhysicalConstant { value: 6.62607015e-34, err: 0.0, dims: [2, 1, -1, 0, 0, 0, 0] }),
        "hbar" => Some(PhysicalConstant { value: 6.62607015e-34 / (2.0 * PI), err: 0.0, dims: [2, 1, -1, 0, 0, 0, 0] }),
        "k_B" => Some(PhysicalConstant { value: 1.380649e-23, err: 0.0, dims: [2, 1, -2, 0, -1, 0, 0] }),
        "N_A" => Some(PhysicalConstant { value: 6.02214076e23, err: 0.0, dims: [0, 0, 0, 0, 0, -1, 0] }),
        "R_gas" => Some(PhysicalConstant { value: 8.31446261815324, err: 0.0, dims: [2, 1, -2, 0, -1, -1, 0] }),
        "e_charge" => Some(PhysicalConstant { value: 1.602176634e-19, err: 0.0, dims: [0, 0, 1, 1, 0, 0, 0] }),
        "G_grav" => Some(PhysicalConstant { value: 6.67430e-11, err: 1.5e-15, dims: [3, -1, -2, 0, 0, 0, 0] }),
        "g_0" => Some(PhysicalConstant { value: 9.80665, err: 0.0, dims: [1, 0, -2, 0, 0, 0, 0] }),
        "m_e" => Some(PhysicalConstant { value: 9.1093837139e-31, err: 2.8e-40, dims: [0, 1, 0, 0, 0, 0, 0] }),
        "m_p" => Some(PhysicalConstant { value: 1.67262192595e-27, err: 5.2e-37, dims: [0, 1, 0, 0, 0, 0, 0] }),
        "eps_0" => Some(PhysicalConstant { value: 8.8541878188e-12, err: 1.4e-21, dims: [-3, -1, 4, 2, 0, 0, 0] }),
        "mu_0" => Some(PhysicalConstant { value: 1.25663706127e-6, err: 2.0e-16, dims: [1, 1, -2, -2, 0, 0, 0] }),
        "sigma_sb" => Some(PhysicalConstant { value: 5.6703744191844294e-8, err: 0.0, dims: [0, 1, -3, 0, -4, 0, 0] }),
        "F_faraday" => Some(PhysicalConstant { value: 96485.33212331001, err: 0.0, dims: [0, 0, 1, 1, 0, -1, 0] }),
        _ => None,
    }
}

pub fn codata_sigmas() -> [(&'static str, f64); 5] {
    [
        ("G_grav", 1.5e-15),
        ("m_e", 2.8e-40),
        ("m_p", 5.2e-37),
        ("eps_0", 1.4e-21),
        ("mu_0", 2.0e-16),
    ]
}

// =====================================================================
// IUPAC PERIODIC TABLE (118 ELEMENTS, g/mol)
// =====================================================================

fn atomic_weight_g_per_mol(sym: &str) -> Option<f64> {
    match sym {
        "H" => Some(1.008), "He" => Some(4.002602), "Li" => Some(6.94), "Be" => Some(9.0121831),
        "B" => Some(10.81), "C" => Some(12.011), "N" => Some(14.007), "O" => Some(15.999),
        "F" => Some(18.998403162), "Ne" => Some(20.1797), "Na" => Some(22.98976928), "Mg" => Some(24.305),
        "Al" => Some(26.9815384), "Si" => Some(28.085), "P" => Some(30.973761998), "S" => Some(32.06),
        "Cl" => Some(35.45), "Ar" => Some(39.95), "K" => Some(39.0983), "Ca" => Some(40.078),
        "Sc" => Some(44.955907), "Ti" => Some(47.867), "V" => Some(50.9415), "Cr" => Some(51.9961),
        "Mn" => Some(54.938043), "Fe" => Some(55.845), "Co" => Some(58.933194), "Ni" => Some(58.6934),
        "Cu" => Some(63.546), "Zn" => Some(65.38), "Ga" => Some(69.723), "Ge" => Some(72.630),
        "As" => Some(74.921595), "Se" => Some(78.971), "Br" => Some(79.904), "Kr" => Some(83.798),
        "Rb" => Some(85.4678), "Sr" => Some(87.62), "Y" => Some(88.905838), "Zr" => Some(91.222),
        "Nb" => Some(92.90637), "Mo" => Some(95.95), "Tc" => Some(98.0), "Ru" => Some(101.07),
        "Rh" => Some(102.90549), "Pd" => Some(106.42), "Ag" => Some(107.8682), "Cd" => Some(112.414),
        "In" => Some(114.818), "Sn" => Some(118.710), "Sb" => Some(121.760), "Te" => Some(127.60),
        "I" => Some(126.90447), "Xe" => Some(131.293), "Cs" => Some(132.90545196), "Ba" => Some(137.327),
        "La" => Some(138.90547), "Ce" => Some(140.116), "Pr" => Some(140.90766), "Nd" => Some(144.242),
        "Pm" => Some(145.0), "Sm" => Some(150.36), "Eu" => Some(151.964), "Gd" => Some(157.249),
        "Tb" => Some(158.925354), "Dy" => Some(162.500), "Ho" => Some(164.930329), "Er" => Some(167.259),
        "Tm" => Some(168.934219), "Yb" => Some(173.045), "Lu" => Some(174.96669), "Hf" => Some(178.486),
        "Ta" => Some(180.94788), "W" => Some(183.84), "Re" => Some(186.207), "Os" => Some(190.23),
        "Ir" => Some(192.217), "Pt" => Some(195.084), "Au" => Some(196.966570), "Hg" => Some(200.592),
        "Tl" => Some(204.38), "Pb" => Some(207.2), "Bi" => Some(208.98040), "Po" => Some(209.0),
        "At" => Some(210.0), "Rn" => Some(222.0), "Fr" => Some(223.0), "Ra" => Some(226.0),
        "Ac" => Some(227.0), "Th" => Some(232.0377), "Pa" => Some(231.03588), "U" => Some(238.02891),
        "Np" => Some(237.0), "Pu" => Some(244.0), "Am" => Some(243.0), "Cm" => Some(247.0),
        "Bk" => Some(247.0), "Cf" => Some(251.0), "Es" => Some(252.0), "Fm" => Some(257.0),
        "Md" => Some(258.0), "No" => Some(259.0), "Lr" => Some(266.0), "Rf" => Some(267.0),
        "Db" => Some(268.0), "Sg" => Some(269.0), "Bh" => Some(270.0), "Hs" => Some(277.0),
        "Mt" => Some(278.0), "Ds" => Some(281.0), "Rg" => Some(282.0), "Cn" => Some(285.0),
        "Nh" => Some(286.0), "Fl" => Some(289.0), "Mc" => Some(290.0), "Lv" => Some(293.0),
        "Ts" => Some(294.0), "Og" => Some(294.0),
        _ => None,
    }
}

/// Elements without a standard atomic weight: the table has the mass number of one isotope.
const NO_STANDARD_WEIGHT: &[&str] = &[
    "Tc", "Pm", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No",
    "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Say when a molar mass counts an element that has no standard atomic weight.
pub fn molar_mass_note(formula: &str) -> Option<String> {
    let mut missing: Vec<&str> = Vec::new();
    for (start, _) in formula.char_indices().filter(|(_, c)| c.is_ascii_uppercase()) {
        let rest = &formula[start..];
        let end = rest.char_indices().skip(1).find(|(_, c)| !c.is_ascii_lowercase()).map_or(rest.len(), |(i, _)| i);
        let symbol = &rest[..end];
        if NO_STANDARD_WEIGHT.contains(&symbol) && !missing.contains(&symbol) {
            missing.push(symbol);
        }
    }
    if missing.is_empty() {
        return None;
    }
    let used: Vec<String> =
        missing.iter().map(|s| format!("{s} = {}", atomic_weight_g_per_mol(s).unwrap_or_default())).collect();
    Some(format!(
        "No standard atomic weight exists for {}; the mass number of one isotope was used ({})",
        missing.join(", "),
        used.join(", ")
    ))
}

pub fn compute_molar_mass_kg_per_mol(formula: &str) -> Result<f64, String> {
    let chars: Vec<char> = formula.trim().chars().collect();
    if chars.is_empty() {
        return Err("Empty chemical formula.".into());
    }
    let mut pos = 0usize;

    fn parse_count(chars: &[char], pos: &mut usize) -> Result<usize, String> {
        let start = *pos;
        while *pos < chars.len() && chars[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == start {
            return Ok(1);
        }
        let s: String = chars[start..*pos].iter().collect();
        if s.len() > 6 {
            return Err(format!("The count '{s}' is too large."));
        }
        let v: usize = s.parse().map_err(|_| format!("Invalid count '{s}'."))?;
        if v == 0 {
            return Err("Stoichiometric count must be positive.".into());
        }
        Ok(v)
    }

    fn parse_group(chars: &[char], pos: &mut usize, formula: &str) -> Result<f64, String> {
        let mut mass = 0.0;
        while *pos < chars.len() && chars[*pos] != ')' {
            if chars[*pos] == '(' {
                *pos += 1;
                let sub = parse_group(chars, pos, formula)?;
                if *pos >= chars.len() || chars[*pos] != ')' {
                    return Err(format!("Unclosed '(' in chemical formula '{formula}'."));
                }
                if sub == 0.0 {
                    return Err(format!("Empty '()' in chemical formula '{formula}'."));
                }
                *pos += 1;
                let mult = parse_count(chars, pos)?;
                mass += sub * (mult as f64);
            } else if chars[*pos].is_ascii_uppercase() {
                let start = *pos;
                *pos += 1;
                while *pos < chars.len() && chars[*pos].is_ascii_lowercase() {
                    *pos += 1;
                }
                let sym: String = chars[start..*pos].iter().collect();
                let aw = atomic_weight_g_per_mol(&sym)
                    .ok_or_else(|| format!("Unknown chemical element '{sym}' in '{formula}'."))?;
                let mult = parse_count(chars, pos)?;
                mass += aw * (mult as f64);
            } else {
                return Err(format!(
                    "Invalid character '{}' in chemical formula '{formula}'.",
                    chars[*pos]
                ));
            }
        }
        Ok(mass)
    }

    let total_g = parse_group(&chars, &mut pos, formula)?;
    if pos != chars.len() {
        return Err(format!("Unexpected ')' in chemical formula '{formula}'."));
    }
    Ok(total_g * 1e-3)
}

pub const GAUSS_LEGENDRE_16: [(f64, f64); 16] = [
    (-0.9894009349916499, 0.027152459411754095),
    (-0.9445750230732326, 0.06225352393864789),
    (-0.8656312023878318, 0.09515851168249278),
    (-0.7554044083550030, 0.12462897125553387),
    (-0.6178762444026438, 0.14959598881657673),
    (-0.45801677765722737, 0.16915651939500254),
    (-0.2816035507792589, 0.18260341504492358),
    (-0.09501250983763744, 0.1894506104550685),
    (0.09501250983763744, 0.1894506104550685),
    (0.2816035507792589, 0.18260341504492358),
    (0.45801677765722737, 0.16915651939500254),
    (0.6178762444026438, 0.14959598881657673),
    (0.7554044083550030, 0.12462897125553387),
    (0.8656312023878318, 0.09515851168249278),
    (0.9445750230732326, 0.06225352393864789),
    (0.9894009349916499, 0.027152459411754095),
];
