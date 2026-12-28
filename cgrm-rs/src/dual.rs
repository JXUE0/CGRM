//! First-order multi-variable Clifford Dual Numbers Cl(0,0,1) in pure f64.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};

#[derive(Debug, Clone)]
pub struct DualNumber {
    pub val: f64,
    pub partials: BTreeMap<String, f64>,
}

fn check_finite(val: f64, partials: &BTreeMap<String, f64>, op: &str) -> Result<(), String> {
    if !val.is_finite() {
        return Err(format!("Dual '{op}' produced a non-finite nominal value."));
    }
    for (k, g) in partials {
        if !g.is_finite() {
            return Err(format!("Dual '{op}' produced a non-finite derivative for '{k}'."));
        }
    }
    Ok(())
}

fn clean_partials(mut p: BTreeMap<String, f64>) -> BTreeMap<String, f64> {
    p.retain(|_, v| *v != 0.0);
    p
}

impl DualNumber {
    pub fn constant(v: f64) -> Self {
        Self {
            val: v,
            partials: BTreeMap::new(),
        }
    }

    pub fn variable(name: &str, v: f64) -> Self {
        let mut partials = BTreeMap::new();
        partials.insert(name.to_string(), 1.0);
        Self { val: v, partials }
    }

    pub fn neg(&self) -> Self {
        let partials = self.partials.iter().map(|(k, g)| (k.clone(), -g)).collect();
        Self {
            val: -self.val,
            partials,
        }
    }

    pub fn abs(&self) -> Result<Self, String> {
        if self.val == 0.0 && !self.partials.is_empty() {
            return Err("abs() is not differentiable at 0 for uncertain values.".into());
        }
        let sign = if self.val >= 0.0 { 1.0 } else { -1.0 };
        let partials = self
            .partials
            .iter()
            .map(|(k, g)| (k.clone(), sign * g))
            .collect();
        Ok(Self {
            val: self.val.abs(),
            partials,
        })
    }

    pub fn inv(&self) -> Result<Self, String> {
        if self.val == 0.0 {
            return Err("Division by zero in inv(0).".into());
        }
        let val = 1.0 / self.val;
        let scale = -1.0 / (self.val * self.val);
        let partials = clean_partials(
            self.partials
                .iter()
                .map(|(k, g)| (k.clone(), scale * g))
                .collect(),
        );
        check_finite(val, &partials, "inv")?;
        Ok(Self { val, partials })
    }

    pub fn sqrt(&self) -> Result<Self, String> {
        if self.val < 0.0 {
            return Err("sqrt() requires a non-negative operand.".into());
        }
        if self.val == 0.0 && !self.partials.is_empty() {
            return Err("sqrt() derivative is infinite at 0 for uncertain values.".into());
        }
        let val = self.val.sqrt();
        if val == 0.0 {
            return Ok(Self::constant(0.0));
        }
        let scale = 0.5 / val;
        let partials = clean_partials(
            self.partials
                .iter()
                .map(|(k, g)| (k.clone(), scale * g))
                .collect(),
        );
        check_finite(val, &partials, "sqrt")?;
        Ok(Self { val, partials })
    }

    pub fn sin(&self) -> Result<Self, String> {
        let val = self.val.sin();
        let c = self.val.cos();
        let partials = clean_partials(self.partials.iter().map(|(k, g)| (k.clone(), c * g)).collect());
        check_finite(val, &partials, "sin")?;
        Ok(Self { val, partials })
    }

    pub fn cos(&self) -> Result<Self, String> {
        let val = self.val.cos();
        let ms = -self.val.sin();
        let partials = clean_partials(self.partials.iter().map(|(k, g)| (k.clone(), ms * g)).collect());
        check_finite(val, &partials, "cos")?;
        Ok(Self { val, partials })
    }

    pub fn exp(&self) -> Result<Self, String> {
        let val = self.val.exp();
        let partials = clean_partials(self.partials.iter().map(|(k, g)| (k.clone(), val * g)).collect());
        check_finite(val, &partials, "exp")?;
        Ok(Self { val, partials })
    }

    pub fn log(&self) -> Result<Self, String> {
        if self.val <= 0.0 {
            return Err("log() requires a strictly positive operand.".into());
        }
        let val = self.val.ln();
        let inv_v = 1.0 / self.val;
        let partials = clean_partials(self.partials.iter().map(|(k, g)| (k.clone(), inv_v * g)).collect());
        check_finite(val, &partials, "log")?;
        Ok(Self { val, partials })
    }

    pub fn tan(&self) -> Result<Self, String> {
        let c = self.val.cos();
        if c.abs() < 1e-15 {
            return Err("tan() singularity near pi/2 + k*pi.".into());
        }
        let val = self.val.tan();
        let sec2 = 1.0 / (c * c);
        let partials = clean_partials(self.partials.iter().map(|(k, g)| (k.clone(), sec2 * g)).collect());
        check_finite(val, &partials, "tan")?;
        Ok(Self { val, partials })
    }

    pub fn log10(&self) -> Result<Self, String> {
        if self.val <= 0.0 {
            return Err("log10() requires a strictly positive operand.".into());
        }
        let val = self.val.log10();
        let scale = 1.0 / (self.val * std::f64::consts::LN_10);
        let partials = clean_partials(self.partials.iter().map(|(k, g)| (k.clone(), scale * g)).collect());
        check_finite(val, &partials, "log10")?;
        Ok(Self { val, partials })
    }

    pub fn add(&self, b: &Self) -> Result<Self, String> {
        let val = self.val + b.val;
        let mut partials = self.partials.clone();
        for (k, g) in &b.partials {
            *partials.entry(k.clone()).or_insert(0.0) += g;
        }
        let partials = clean_partials(partials);
        check_finite(val, &partials, "add")?;
        Ok(Self { val, partials })
    }

    pub fn sub(&self, b: &Self) -> Result<Self, String> {
        let val = self.val - b.val;
        let mut partials = self.partials.clone();
        for (k, g) in &b.partials {
            *partials.entry(k.clone()).or_insert(0.0) -= g;
        }
        let partials = clean_partials(partials);
        check_finite(val, &partials, "sub")?;
        Ok(Self { val, partials })
    }

    pub fn mul(&self, b: &Self) -> Result<Self, String> {
        let val = self.val * b.val;
        let mut partials = BTreeMap::new();
        for k in self.partials.keys().chain(b.partials.keys()) {
            let ga = self.partials.get(k).copied().unwrap_or(0.0);
            let gb = b.partials.get(k).copied().unwrap_or(0.0);
            partials.insert(k.clone(), b.val * ga + self.val * gb);
        }
        let partials = clean_partials(partials);
        check_finite(val, &partials, "mul")?;
        Ok(Self { val, partials })
    }

    pub fn div(&self, b: &Self) -> Result<Self, String> {
        if b.val == 0.0 {
            return Err("Division by zero.".into());
        }
        let val = self.val / b.val;
        let denom = b.val * b.val;
        let mut partials = BTreeMap::new();
        for k in self.partials.keys().chain(b.partials.keys()) {
            let ga = self.partials.get(k).copied().unwrap_or(0.0);
            let gb = b.partials.get(k).copied().unwrap_or(0.0);
            partials.insert(k.clone(), (ga * b.val - self.val * gb) / denom);
        }
        let partials = clean_partials(partials);
        check_finite(val, &partials, "div")?;
        Ok(Self { val, partials })
    }

    pub fn pow(&self, b: &Self) -> Result<Self, String> {
        let val = self.val.powf(b.val);
        if !val.is_finite() {
            return Err("Power operation produced a complex or non-finite value.".into());
        }
        if b.partials.is_empty() {
            if b.val == 0.0 {
                return Ok(Self::constant(val));
            }
            if self.val == 0.0 && b.val < 1.0 && !self.partials.is_empty() {
                return Err("Derivative of 0^c is undefined for c < 1.".into());
            }
            let coeff = if self.val != 0.0 {
                b.val * self.val.powf(b.val - 1.0)
            } else if b.val == 1.0 {
                1.0
            } else {
                0.0
            };
            if !coeff.is_finite() {
                return Err("Power derivative produced a non-finite value.".into());
            }
            let partials = clean_partials(
                self.partials
                    .iter()
                    .map(|(k, g)| (k.clone(), coeff * g))
                    .collect(),
            );
            check_finite(val, &partials, "pow")?;
            return Ok(Self { val, partials });
        }
        if self.val <= 0.0 {
            return Err("Uncertain exponent requires a strictly positive base.".into());
        }
        let ln_a = self.val.ln();
        let mut partials = BTreeMap::new();
        for k in self.partials.keys().chain(b.partials.keys()) {
            let ga = self.partials.get(k).copied().unwrap_or(0.0);
            let gb = b.partials.get(k).copied().unwrap_or(0.0);
            partials.insert(k.clone(), val * ((b.val / self.val) * ga + ln_a * gb));
        }
        let partials = clean_partials(partials);
        check_finite(val, &partials, "pow")?;
        Ok(Self { val, partials })
    }

    pub fn propagate_json(&self, sigmas: &HashMap<String, f64>) -> Value {
        let mut budget = serde_json::Map::new();
        let mut partials_map = serde_json::Map::new();
        let mut rss_sq = 0.0f64;
        let mut err_max = 0.0f64;
        for (var, deriv) in &self.partials {
            let s = sigmas.get(var).copied().unwrap_or(0.0);
            let contrib = (deriv * s).abs();
            budget.insert(var.clone(), json!(contrib));
            partials_map.insert(var.clone(), json!(deriv));
            rss_sq += contrib * contrib;
            err_max += contrib;
        }
        let err_rss = rss_sq.sqrt();
        let rel_err = if self.val != 0.0 {
            json!(err_rss / self.val.abs())
        } else {
            Value::Null
        };
        json!({
            "value": self.val,
            "err_rss": err_rss,
            "err_max": err_max,
            "rel_err": rel_err,
            "partials": partials_map,
            "error_budget": budget
        })
    }
}
