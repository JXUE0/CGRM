//! Core Cl(128,0) vault, SO(128) rotors, float64 Sherman-Morrison RLS memory,
//! crystallized antonym guardrails, and Boros-style byte-exact replay verification.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::Path;

use crate::clock::Instant;

use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::data::{DataList, Record};
use crate::dual::{source_name, DualNumber};
use crate::schema::{normalize_identifier, strip_accents};
use crate::science::ZERO_DIMS;

pub const OPERATORS: &[&str] = &[
    "IsA",
    "Causes",
    "HasProperty",
    "UsedFor",
    "CapableOf",
    "PartOf",
    "Antonym",
    "SimilarTo",
    "AtLocation",
    "RelatedTo",
];

pub const MULTI_VALUED_RELATIONS: &[&str] = &[
    "HasProperty",
    "RelatedTo",
    "UsedFor",
    "CapableOf",
    "PartOf",
    "SimilarTo",
    "Inverse_HasProperty",
    "Inverse_PartOf",
    "Inverse_UsedFor",
    "Inverse_CapableOf",
    "Inverse_IsA",
];

#[derive(Deserialize)]
struct ExportMeta {
    dim: usize,
    vocab: Vec<String>,
    rotor_names: Vec<String>,
    axioms_index: HashMap<String, Vec<(String, String)>>,
}

pub struct CgrmModel {
    pub dim: usize,
    pub vocab: Vec<String>,
    pub vocab_index: HashMap<String, usize>,
    pub vault_data: Vec<f64>, // flat row-major: vocab.len() * dim
    pub unaccented_map: HashMap<String, String>,
    pub rotors: HashMap<String, Vec<f64>>, // dim * dim row-major
    pub axioms_index: HashMap<String, Vec<(String, String)>>,

    pub w_fast_64: Vec<f64>, // dim * dim
    pub p_inv_64: Vec<f64>,  // dim * dim
    pub scalar_store: HashMap<String, (String, f64)>,
    pub scalar_err_store: HashMap<String, f64>,
    pub scalar_dims_store: HashMap<String, crate::science::Dims>,
    /// Bound results: derivatives with respect to the measured variables they came from.
    pub scalar_partials_store: HashMap<String, BTreeMap<String, f64>>,
    /// Uncertainty of measurements that were replaced while a bound result still depends on them.
    pub retired_err_store: HashMap<String, f64>,
    /// Lists of data: name -> (relation, points). Point i with an err is the source `name[i]`.
    pub list_store: HashMap<String, (String, DataList)>,
    /// err of the sources that belong to a list or to a fit
    pub source_err_store: HashMap<String, f64>,
    /// Variables created by binding a fit or a test: f -> [f_slope, f_intercept, ...]
    pub record_store: HashMap<String, Vec<String>>,
    pub dynamic_triples: Vec<(String, String, String, f64)>,
    pub replay_log: Vec<(String, String, String, f64)>,

    base_vocab_len: usize,
    session_added_edges: HashSet<(String, String, String)>,
    active_functional: HashMap<(String, String), String>,
    known_relations_cache: Option<HashSet<String>>,
}

fn read_only_error(name: &str) -> Value {
    json!({
        "ok": false,
        "code": "ERR_DOMAIN",
        "message": format!("'{name}' is a built-in constant and is read-only."),
        "hint": "Use it directly, or declare your value under another name."
    })
}

fn unit_error(message: &str) -> Value {
    json!({
        "ok": false,
        "code": "ERR_DIMENSION_MISMATCH",
        "message": message,
        "hint": "Use valid SI units such as 'm', 'kg', 's', 'm/s^2', 'J', 'K', 'degC', 'mol', 'eV'. A plain number takes no unit."
    })
}

impl CgrmModel {
    pub fn new(dim: usize) -> Self {
        let mut p_inv = vec![0.0; dim * dim];
        for i in 0..dim {
            p_inv[i * dim + i] = 1.0 / 1e-4;
        }
        Self {
            dim,
            vocab: Vec::new(),
            vocab_index: HashMap::new(),
            vault_data: Vec::new(),
            unaccented_map: HashMap::new(),
            rotors: HashMap::new(),
            axioms_index: HashMap::new(),
            w_fast_64: vec![0.0; dim * dim],
            p_inv_64: p_inv,
            scalar_store: HashMap::new(),
            scalar_err_store: HashMap::new(),
            scalar_dims_store: HashMap::new(),
            scalar_partials_store: HashMap::new(),
            retired_err_store: HashMap::new(),
            list_store: HashMap::new(),
            source_err_store: HashMap::new(),
            record_store: HashMap::new(),
            dynamic_triples: Vec::new(),
            replay_log: Vec::new(),
            base_vocab_len: 0,
            session_added_edges: HashSet::new(),
            active_functional: HashMap::new(),
            known_relations_cache: None,
        }
    }

    pub fn load_exported(bin_path: &Path, meta_path: &Path) -> Result<Self, String> {
        let meta_str = fs::read_to_string(meta_path)
            .map_err(|e| format!("Failed to read meta {}: {e}", meta_path.display()))?;
        let meta: ExportMeta = serde_json::from_str(&meta_str)
            .map_err(|e| format!("Failed to parse meta JSON: {e}"))?;

        let raw = fs::read(bin_path)
            .map_err(|e| format!("Failed to read binary {}: {e}", bin_path.display()))?;
        if raw.len() < 20 || &raw[0..4] != b"CGRM" {
            return Err("Invalid CGRM binary header.".into());
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let dim = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let n_vocab = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let n_rot = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        if version != 1 || dim != meta.dim || n_vocab != meta.vocab.len() || n_rot != meta.rotor_names.len() {
            return Err("Binary header does not match metadata.".into());
        }

        let vault_floats = n_vocab * dim;
        let vault_bytes = vault_floats * 4;
        let rotor_floats = n_rot * dim * dim;
        let rotor_bytes = rotor_floats * 8;
        if raw.len() < 20 + vault_bytes + rotor_bytes {
            return Err("Truncated CGRM binary file.".into());
        }

        let mut vault_data = Vec::with_capacity(vault_floats);
        let v_slice = &raw[20..20 + vault_bytes];
        for chunk in v_slice.chunks_exact(4) {
            vault_data.push(f32::from_le_bytes(chunk.try_into().unwrap()) as f64);
        }

        let mut rotors = HashMap::with_capacity(n_rot);
        let r_start = 20 + vault_bytes;
        for (ri, rname) in meta.rotor_names.iter().enumerate() {
            let offset = r_start + ri * dim * dim * 8;
            let mut mat = Vec::with_capacity(dim * dim);
            for chunk in raw[offset..offset + dim * dim * 8].chunks_exact(8) {
                mat.push(f64::from_le_bytes(chunk.try_into().unwrap()));
            }
            rotors.insert(rname.clone(), mat);
        }

        let mut model = Self::new(dim);
        model.vocab = meta.vocab;
        model.vault_data = vault_data;
        model.rotors = rotors;
        model.axioms_index = meta.axioms_index;
        model.base_vocab_len = model.vocab.len();
        model.rebuild_indices();
        Ok(model)
    }

    pub fn rebuild_indices(&mut self) {
        self.vocab_index.clear();
        self.unaccented_map.clear();
        for (i, w) in self.vocab.iter().enumerate() {
            self.vocab_index.insert(w.clone(), i);
            self.unaccented_map.insert(strip_accents(w), w.clone());
        }
        self.known_relations_cache = None;
    }

    pub fn add_base_concept(&mut self, word: &str, vec: Vec<f64>) {
        assert_eq!(vec.len(), self.dim);
        let w = normalize_identifier(word).to_lowercase();
        let idx = self.vocab.len();
        self.vocab.push(w.clone());
        self.vault_data.extend_from_slice(&vec);
        self.vocab_index.insert(w.clone(), idx);
        self.unaccented_map.insert(strip_accents(&w), w);
        self.base_vocab_len = self.vocab.len();
    }

    pub fn resolve_word(&self, word: &str) -> Option<String> {
        let w = normalize_identifier(word).to_lowercase();
        if self.vocab_index.contains_key(&w) {
            return Some(w);
        }
        self.unaccented_map.get(&strip_accents(&w)).cloned()
    }

    /// Find a declared name. Case matters (`M` is not `m`); accents do not.
    fn find_name<V>(word: &str, store: &HashMap<String, V>) -> Option<String> {
        if store.is_empty() {
            return None;
        }
        let w = normalize_identifier(word);
        if store.contains_key(&w) {
            return Some(w);
        }
        let w_no = strip_accents(&w);
        store.keys().find(|k| strip_accents(k) == w_no).cloned()
    }

    /// Find a declared numeric variable.
    pub fn resolve_scalar_key(&self, word: &str) -> Option<String> {
        Self::find_name(word, &self.scalar_store)
    }

    /// Find a declared list of data.
    pub fn resolve_list_key(&self, word: &str) -> Option<String> {
        Self::find_name(word, &self.list_store)
    }

    /// Key for a value being declared; reuses the accented spelling of a known variable, list or concept.
    fn scalar_key_to_store(&self, word: &str) -> String {
        if let Some(existing) = self.resolve_scalar_key(word).or_else(|| self.resolve_list_key(word)) {
            return existing;
        }
        let w = normalize_identifier(word);
        match self.resolve_word(&w) {
            Some(concept) if strip_accents(&concept) == strip_accents(&w) => concept,
            _ => w,
        }
    }

    /// Detach results that depend on `name` before `name` takes a new value.
    ///
    /// They keep the old measurement under the id `name@N` (`name@N[i]` for a point of a list), so it stays
    /// correlated among them and independent of the new one. `new_partials` gets the same renaming.
    fn retire_sources(&mut self, name: &str, new_partials: &mut [&mut BTreeMap<String, f64>]) {
        let mut errs: BTreeMap<String, f64> =
            self.source_err_store.iter().filter(|(k, _)| source_name(k) == name).map(|(k, e)| (k.clone(), *e)).collect();
        self.source_err_store.retain(|k, _| source_name(k) != name);
        errs.insert(name.to_string(), self.scalar_err_store.get(name).copied().unwrap_or(0.0));

        let points = self.list_store.iter_mut().filter(|(k, _)| *k != name).flat_map(|(_, list)| &mut list.1.items);
        let mut holders: Vec<&mut BTreeMap<String, f64>> =
            self.scalar_partials_store.iter_mut().filter(|(k, _)| *k != name).map(|(_, p)| p).collect();
        holders.extend(points.map(|x| &mut x.partials));
        holders.extend(new_partials.iter_mut().map(|p| &mut **p));
        let used: BTreeSet<String> =
            holders.iter().flat_map(|p| p.keys()).filter(|k| errs.contains_key(*k)).cloned().collect();
        if used.is_empty() {
            return;
        }
        let taken: HashSet<&str> = self.retired_err_store.keys().map(|k| source_name(k)).collect();
        let n = (1..).find(|n| !taken.contains(format!("{name}@{n}").as_str())).unwrap_or(1);
        let renamed: Vec<(String, String)> =
            used.into_iter().map(|old| (old.clone(), format!("{name}@{n}{}", &old[name.len()..]))).collect();
        for (old, new) in &renamed {
            self.retired_err_store.insert(new.clone(), errs[old]);
        }
        for partials in holders {
            if partials.keys().any(|k| errs.contains_key(k)) {
                for (old, new) in &renamed {
                    if let Some(g) = partials.remove(old) {
                        partials.insert(new.clone(), g);
                    }
                }
            }
        }
    }

    fn drop_unused_sources(&mut self) {
        if self.retired_err_store.is_empty() {
            return;
        }
        let points = self.list_store.values().flat_map(|(_, list)| &list.items);
        let in_use: HashSet<&String> = self
            .scalar_partials_store
            .values()
            .chain(points.map(|x| &x.partials))
            .flat_map(|p| p.keys())
            .collect();
        self.retired_err_store.retain(|id, _| in_use.contains(id));
    }

    fn forget_scalar(&mut self, name: &str) {
        self.scalar_store.remove(name);
        self.scalar_err_store.remove(name);
        self.scalar_dims_store.remove(name);
        self.scalar_partials_store.remove(name);
    }

    /// Drop the list, or the results of the fit or test, that `name` stood for.
    fn release_name(&mut self, name: &str) {
        self.list_store.remove(name);
        for part in self.record_store.remove(name).unwrap_or_default() {
            if self.scalar_store.contains_key(&part) {
                self.retire_sources(&part, &mut []);
                self.forget_scalar(&part);
            }
        }
    }

    fn store_list(&mut self, name: &str, r: &str, list: DataList, sources: BTreeMap<String, f64>) {
        self.retire_sources(name, &mut []);
        self.release_name(name);
        self.forget_scalar(name);
        self.source_err_store.extend(sources);
        self.list_store.insert(name.to_string(), (r.to_string(), list));
        self.drop_unused_sources();
        self.known_relations_cache = None;
    }

    /// Store measured data. Every value has the same unit; `errs` is empty or has one err per value.
    pub fn assert_list(&mut self, s: &str, r: &str, values: &[f64], errs: &[f64], unit: Option<&str>) -> Value {
        use crate::science::{format_dims, parse_unit, UnitSpec};

        let t0 = Instant::now();
        let name = self.scalar_key_to_store(s);
        if crate::science::lookup_codata(&name).is_some() {
            return read_only_error(&name);
        }
        let spec = match unit.map(parse_unit) {
            None => UnitSpec { scale: 1.0, dims: ZERO_DIMS, offset: 0.0, is_temperature_abs: false },
            Some(Ok(spec)) => spec,
            Some(Err(msg)) => return unit_error(&msg),
        };
        let points: Vec<f64> = values.iter().map(|v| v * spec.scale + spec.offset).collect();
        let errs: Vec<f64> = errs.iter().map(|e| e * spec.scale.abs()).collect();
        let (low, high) = (crate::stats::smallest(&points), crate::stats::largest(&points));
        if spec.is_temperature_abs && low < 0.0 {
            return json!({
                "ok": false,
                "code": "ERR_PHYSICAL_BOUND",
                "message": format!("Physical bound violation: '{name}' has an absolute temperature of {low:.4} K < 0 K."),
                "hint": "For temperature differences use unit 'delta_degC' or 'delta_K'."
            });
        }
        if !points.iter().chain(&errs).all(|v| v.is_finite()) {
            return json!({
                "ok": false,
                "code": "ERR_DOMAIN",
                "message": format!("Non-finite value in '{name}'."),
                "hint": Value::Null
            });
        }

        let mut sources = BTreeMap::new();
        let mut items = Vec::with_capacity(points.len());
        for (i, val) in points.iter().enumerate() {
            let err = errs.get(i).copied().unwrap_or(0.0);
            if err > 0.0 {
                let id = format!("{name}[{i}]");
                items.push(DualNumber::variable(&id, *val));
                sources.insert(id, err);
            } else {
                items.push(DualNumber::constant(*val));
            }
        }
        let has_err = !sources.is_empty();
        let same_data = self.list_store.get(&name).is_some_and(|(_, old)| {
            let own = self.source_err_store.iter().filter(|(k, _)| source_name(k) == name);
            old.dims == spec.dims
                && old.items.len() == items.len()
                && old.items.iter().zip(&items).all(|(a, b)| a.val == b.val && a.partials == b.partials)
                && own.clone().count() == sources.len()
                && own.clone().all(|(k, e)| sources.get(k) == Some(e))
        });
        if !same_data {
            self.store_list(&name, r, DataList { items, dims: spec.dims }, sources);
        }
        let mut out = json!({
            "ok": true,
            "kind": "list",
            "entity": name,
            "relation": r,
            "n": points.len(),
            "min": low,
            "max": high,
            "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
        });
        if has_err {
            let uniform = errs.iter().all(|e| *e == errs[0]);
            out["err"] = if uniform { json!(errs[0]) } else { json!("one per value") };
        }
        if unit.is_some() {
            out["unit"] = json!(format_dims(spec.dims));
        }
        out
    }

    /// Store a computed list. Its points stay correlated with the data they came from.
    pub fn bind_list(&mut self, s: &str, mut list: DataList) -> Value {
        let name = self.scalar_key_to_store(s);
        if crate::science::lookup_codata(&name).is_some() {
            return read_only_error(&name);
        }
        let mut partials: Vec<&mut BTreeMap<String, f64>> = list.items.iter_mut().map(|x| &mut x.partials).collect();
        self.retire_sources(&name, &mut partials);
        self.store_list(&name, "bound", list, BTreeMap::new());
        json!({ "ok": true, "kind": "list", "entity": name })
    }

    /// Store each field of a fit or test as the variable `name_field`, and return those names in order.
    pub fn bind_record(&mut self, s: &str, record: &Record) -> Value {
        let name = self.scalar_key_to_store(s);
        let parts: Vec<String> = record.fields.iter().map(|f| format!("{name}_{}", f.name)).collect();
        for target in std::iter::once(&name).chain(&parts) {
            if crate::science::lookup_codata(target).is_some() {
                return read_only_error(target);
            }
            if target.chars().count() > 64 {
                return json!({
                    "ok": false,
                    "code": "ERR_DOMAIN",
                    "message": format!("The name '{target}' is too long."),
                    "hint": Value::Null
                });
            }
        }
        let mut values: Vec<BTreeMap<String, f64>> = record.fields.iter().map(|f| f.value.partials.clone()).collect();
        self.retire_sources(&name, &mut values.iter_mut().collect::<Vec<_>>());
        self.release_name(&name);
        self.forget_scalar(&name);
        for (key, err) in &record.sources {
            self.source_err_store.insert(format!("{name}{key}"), *err);
        }
        let retired = self.retired_err_store.clone();
        for ((field, target), partials) in record.fields.iter().zip(&parts).zip(values) {
            // Still needed by the fields that are not stored yet.
            self.retired_err_store.extend(retired.clone());
            let own: BTreeMap<String, f64> = partials
                .into_iter()
                .map(|(k, g)| if k.starts_with('[') { (format!("{name}{k}"), g) } else { (k, g) })
                .collect();
            let err = field.measured.then(|| {
                let mut sigmas = self.scalar_err_store.clone();
                sigmas.extend(self.retired_err_store.clone());
                sigmas.extend(self.source_err_store.clone());
                DualNumber { val: field.value.val, partials: own.clone() }.err_rss(&sigmas)
            });
            let res = self.bind_scalar(target, field.value.val, err, field.dims, own);
            if res["ok"] != true {
                return res;
            }
        }
        self.record_store.insert(name.clone(), parts.clone());
        json!({ "ok": true, "kind": "record", "entity": name, "parts": parts })
    }

    pub fn vec_slice(&self, word: &str) -> Option<&[f64]> {
        let real = self.resolve_word(word)?;
        let idx = *self.vocab_index.get(&real)?;
        let start = idx * self.dim;
        Some(&self.vault_data[start..start + self.dim])
    }

    /// Deterministic unit vector in R^dim seeded via SHA-256(key) + SplitMix64 Box-Muller.
    pub fn deterministic_vec(&self, key: &str) -> Vec<f64> {
        let hash = Sha256::digest(key.as_bytes());
        let mut state = u64::from_le_bytes(hash[0..8].try_into().unwrap());
        let mut next_u64 = || -> u64 {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        let mut next_f64 = || -> f64 {
            let v = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            v.clamp(1e-12, 1.0 - 1e-12)
        };

        let mut out = Vec::with_capacity(self.dim);
        while out.len() < self.dim {
            let u1 = next_f64();
            let u2 = next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            out.push(r * theta.cos());
            if out.len() < self.dim {
                out.push(r * theta.sin());
            }
        }
        normalize_vec(&mut out);
        out
    }

    pub fn force_vec(&mut self, word: &str) -> Vec<f64> {
        if let Some(real) = self.resolve_word(word) {
            let idx = self.vocab_index[&real];
            return self.vault_data[idx * self.dim..(idx + 1) * self.dim].to_vec();
        }
        let w = normalize_identifier(word).to_lowercase();
        let v = self.deterministic_vec(&w);
        let idx = self.vocab.len();
        self.vocab.push(w.clone());
        self.vault_data.extend_from_slice(&v);
        self.vocab_index.insert(w.clone(), idx);
        self.unaccented_map.insert(strip_accents(&w), w);
        v
    }

    pub fn known_relations(&mut self) -> HashSet<String> {
        if let Some(ref c) = self.known_relations_cache {
            return c.clone();
        }
        let mut rels: HashSet<String> = OPERATORS.iter().map(|s| s.to_string()).collect();
        for r in self.rotors.keys() {
            rels.insert(r.clone());
        }
        for edges in self.axioms_index.values() {
            for (r, _) in edges {
                rels.insert(r.clone());
            }
        }
        for (r, _) in self.scalar_store.values() {
            rels.insert(r.clone());
        }
        for (r, _) in self.list_store.values() {
            rels.insert(r.clone());
        }
        for (_, r, _, _) in &self.dynamic_triples {
            rels.insert(r.clone());
        }
        self.known_relations_cache = Some(rels.clone());
        rels
    }

    fn causal_key(&self, u: &[f64]) -> Vec<f64> {
        let mut k = vec![0.0; self.dim];
        let mut i = 0;
        while i + 1 < self.dim {
            k[i] = -u[i + 1];
            k[i + 1] = u[i];
            i += 2;
        }
        if self.dim % 2 == 1 {
            k[self.dim - 1] = u[self.dim - 1];
        }
        normalize_vec(&mut k);
        k
    }

    pub fn relation_key_64(&self, s_vec: &[f64], r: &str) -> Vec<f64> {
        let mut key = if let Some(mat) = self.rotors.get(r) {
            mat_vec_mul(mat, s_vec, self.dim)
        } else {
            let r_vec = self.deterministic_vec(&format!("rel:{}", r.to_lowercase()));
            let mut bound: Vec<f64> = s_vec.iter().zip(&r_vec).map(|(a, b)| a * b).collect();
            normalize_vec(&mut bound);
            self.causal_key(&bound)
        };
        normalize_vec(&mut key);
        key
    }

    pub fn decode_vec_64(&self, v: &[f64], exclude: Option<&str>, top_k: usize) -> Vec<(String, f64)> {
        if self.vocab.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let mut v_norm = v.to_vec();
        normalize_vec(&mut v_norm);

        let ex_idx = exclude.and_then(|e| self.vocab_index.get(e).copied());
        let d = self.dim;
        let mut best: Vec<(usize, f64)> = Vec::with_capacity(top_k + 1);

        for (i, row) in self.vault_data.chunks_exact(d).enumerate() {
            if Some(i) == ex_idx {
                continue;
            }
            let sim = dot_slice(row, &v_norm);
            if best.len() < top_k {
                best.push((i, sim));
                if best.len() == top_k {
                    best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                }
            } else if sim > best[top_k - 1].1 {
                best[top_k - 1] = (i, sim);
                best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            }
        }
        best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        best.into_iter()
            .map(|(i, sim)| (self.vocab[i].clone(), sim))
            .collect()
    }

    fn is_base_antonym(&self, a: &str, b: &str) -> bool {
        if let Some(edges) = self.axioms_index.get(a) {
            for (rel, target) in edges {
                if rel == "Antonym"
                    && target == b
                    && !self
                        .session_added_edges
                        .contains(&(a.to_string(), rel.clone(), target.clone()))
                {
                    return true;
                }
            }
        }
        if let Some(edges) = self.axioms_index.get(b) {
            for (rel, target) in edges {
                if rel == "Antonym"
                    && target == a
                    && !self
                        .session_added_edges
                        .contains(&(b.to_string(), rel.clone(), target.clone()))
                {
                    return true;
                }
            }
        }
        false
    }

    fn base_antonym_conflict(&self, canon_s: &str, r: &str, canon_o: &str) -> Option<String> {
        if r != "Antonym" && self.is_base_antonym(canon_s, canon_o) {
            return Some(format!(
                "Contradiction with crystallized base: '{canon_s}' and '{canon_o}' are Antonyms; cannot assert ({canon_s}, {r}, {canon_o})."
            ));
        }
        if matches!(r, "HasProperty" | "IsA" | "SimilarTo" | "Causes") {
            if let Some(edges) = self.axioms_index.get(canon_s) {
                for (ax_r, existing_o) in edges {
                    if self.session_added_edges.contains(&(
                        canon_s.to_string(),
                        ax_r.clone(),
                        existing_o.clone(),
                    )) {
                        continue;
                    }
                    if (matches!(ax_r.as_str(), "HasProperty" | "IsA" | "SimilarTo") || ax_r == r)
                        && self.is_base_antonym(existing_o, canon_o)
                    {
                        return Some(format!(
                            "Contradiction with crystallized base: '{canon_s}' has baseline {ax_r} '{existing_o}', which is an Antonym of '{canon_o}'."
                        ));
                    }
                }
            }
        }
        None
    }

    pub fn assert_scalar(
        &mut self,
        s: &str,
        r: &str,
        value: f64,
        err: Option<f64>,
        unit: Option<&str>,
        dims_override: Option<crate::science::Dims>,
    ) -> Value {
        self.store_scalar(s, r, value, err, unit, dims_override, BTreeMap::new())
    }

    /// Store an evaluated result, keeping its derivatives so later expressions stay correlated.
    pub fn bind_scalar(
        &mut self,
        s: &str,
        value: f64,
        err: Option<f64>,
        dims: crate::science::Dims,
        partials: BTreeMap<String, f64>,
    ) -> Value {
        self.store_scalar(s, "bound", value, err, None, Some(dims), partials)
    }

    #[allow(clippy::too_many_arguments)]
    fn store_scalar(
        &mut self,
        s: &str,
        r: &str,
        value: f64,
        err: Option<f64>,
        unit: Option<&str>,
        dims_override: Option<crate::science::Dims>,
        mut new_partials: BTreeMap<String, f64>,
    ) -> Value {
        use crate::science::{format_dims, parse_unit};

        let t0 = Instant::now();
        let canon_s = self.scalar_key_to_store(s);
        if crate::science::lookup_codata(&canon_s).is_some() {
            return read_only_error(&canon_s);
        }
        if !value.is_finite() {
            return json!({
                "ok": false,
                "code": "ERR_DOMAIN",
                "message": format!("Non-finite scalar value for '{canon_s}'."),
                "hint": "Provide a finite float64 number."
            });
        }
        let mut val_f = value;
        let mut err_f: Option<f64> = None;
        if let Some(ev) = err {
            if !ev.is_finite() || ev < 0.0 {
                return json!({
                    "ok": false,
                    "code": "ERR_DOMAIN",
                    "message": format!("Uncertainty 'err' for '{canon_s}' must be finite and >= 0."),
                    "hint": "Provide a non-negative finite float64 uncertainty."
                });
            }
            err_f = Some(ev);
        }

        let mut dims = dims_override.unwrap_or(ZERO_DIMS);
        if let Some(u_str) = unit {
            let spec = match parse_unit(u_str) {
                Ok(sp) => sp,
                Err(msg) => return unit_error(&msg),
            };
            val_f = val_f * spec.scale + spec.offset;
            if let Some(ev) = err_f {
                err_f = Some(ev * spec.scale.abs());
            }
            dims = spec.dims;
            if spec.is_temperature_abs && val_f < 0.0 {
                return json!({
                    "ok": false,
                    "code": "ERR_PHYSICAL_BOUND",
                    "message": format!("Physical bound violation: absolute temperature '{canon_s}' = {val_f:.4} K < 0 K."),
                    "hint": "Absolute thermodynamic temperature cannot be negative in Kelvin. For a temperature difference use unit 'delta_degC' or 'delta_K'."
                });
            }
        }

        let same_measurement = new_partials.is_empty()
            && !self.scalar_partials_store.contains_key(&canon_s)
            && self.scalar_store.get(&canon_s).map(|(_, v)| *v) == Some(val_f)
            && self.scalar_err_store.get(&canon_s).copied().unwrap_or(0.0) == err_f.unwrap_or(0.0)
            && self.scalar_dims_store.get(&canon_s).copied().unwrap_or(ZERO_DIMS) == dims;
        if !same_measurement {
            self.retire_sources(&canon_s, &mut [&mut new_partials]);
            self.release_name(&canon_s);
        }
        if new_partials.is_empty() {
            self.scalar_partials_store.remove(&canon_s);
        } else {
            self.scalar_partials_store.insert(canon_s.clone(), new_partials);
        }
        self.drop_unused_sources();

        if let Some(ev) = err_f.filter(|v| *v > 0.0) {
            self.scalar_err_store.insert(canon_s.clone(), ev);
        } else {
            self.scalar_err_store.remove(&canon_s);
        }
        if dims != ZERO_DIMS {
            self.scalar_dims_store.insert(canon_s.clone(), dims);
        } else {
            self.scalar_dims_store.remove(&canon_s);
        }
        self.scalar_store.insert(canon_s.clone(), (r.to_string(), val_f));
        self.known_relations_cache = None;
        let mut out = json!({
            "ok": true,
            "kind": "scalar",
            "entity": canon_s,
            "relation": r,
            "value": val_f,
            "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
        });
        if let Some(ev) = err_f.filter(|v| *v > 0.0) {
            out["err"] = json!(ev);
        }
        if unit.is_some() || dims != ZERO_DIMS {
            out["unit"] = json!(format_dims(dims));
        }
        out
    }

    pub fn assert_relation_64(&mut self, s: &str, r: &str, o: &str, w: f64) -> Value {
        let t0 = Instant::now();
        let norm_s = normalize_identifier(s).to_lowercase();
        let norm_o = normalize_identifier(o).to_lowercase();
        let canon_s = self.resolve_word(&norm_s).unwrap_or(norm_s);
        let canon_o = self.resolve_word(&norm_o).unwrap_or(norm_o);

        // 1. Immutable Layer-0 crystallized antonym check
        if let Some(msg) = self.base_antonym_conflict(&canon_s, r, &canon_o) {
            return json!({
                "ok": false,
                "code": "ERR_CONTRADICTION",
                "message": msg,
                "hint": "Crystallized baseline facts cannot be overwritten with antonyms; specify a conditional context instead.",
                "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
            });
        }

        // Compute candidate vectors BEFORE mutating vault
        let u_s_cand = self
            .vec_slice(&canon_s)
            .map(|sl| sl.to_vec())
            .unwrap_or_else(|| self.deterministic_vec(&canon_s));
        let mut y = self
            .vec_slice(&canon_o)
            .map(|sl| sl.to_vec())
            .unwrap_or_else(|| self.deterministic_vec(&canon_o));
        normalize_vec(&mut y);
        let phi = self.relation_key_64(&u_s_cand, r);

        let is_multi = MULTI_VALUED_RELATIONS.contains(&r);
        if !is_multi {
            if let Some(prev_o) = self.active_functional.get(&(canon_s.clone(), r.to_string())) {
                if prev_o != &canon_o {
                    let mut v_prev = self
                        .vec_slice(prev_o)
                        .map(|sl| sl.to_vec())
                        .unwrap_or_else(|| self.deterministic_vec(prev_o));
                    normalize_vec(&mut v_prev);
                    let tension = wedge_norm(&v_prev, &y);
                    if tension > 0.55 {
                        return json!({
                            "ok": false,
                            "code": "ERR_CONTRADICTION",
                            "message": format!(
                                "Contradiction: ({canon_s}, {r}, {canon_o}) conflicts with active ({canon_s}, {r}, {prev_o}) (tension={tension:.4})."
                            ),
                            "hint": "Call state(clear) to reset session memory or use a distinct subject/relation.",
                            "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
                        });
                    }
                }
            }
        }

        if w <= 0.0 {
            return json!({
                "ok": true,
                "kind": "relation",
                "triple": [canon_s, r, canon_o],
                "weight": w,
                "stored": false,
                "flops": 0,
                "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
            });
        }

        // Commit vectors into vault
        self.force_vec(&canon_s);
        self.force_vec(&canon_o);

        // Sherman-Morrison rank-1 RLS update in float64
        if !is_multi {
            sherman_morrison_step(&mut self.w_fast_64, &mut self.p_inv_64, &phi, &y, w, self.dim);
            self.active_functional
                .insert((canon_s.clone(), r.to_string()), canon_o.clone());
            self.replay_log
                .push((canon_s.clone(), r.to_string(), canon_o.clone(), w));
        }

        let edges = self.axioms_index.entry(canon_s.clone()).or_default();
        let edge = (r.to_string(), canon_o.clone());
        if !edges.contains(&edge) {
            edges.push(edge);
            self.session_added_edges
                .insert((canon_s.clone(), r.to_string(), canon_o.clone()));
        }

        let mut updated = false;
        for item in &mut self.dynamic_triples {
            if item.0 == canon_s && item.1 == r && item.2 == canon_o {
                item.3 = w;
                updated = true;
                break;
            }
        }
        if !updated {
            self.dynamic_triples
                .push((canon_s.clone(), r.to_string(), canon_o.clone(), w));
        }
        self.known_relations_cache = None;

        json!({
            "ok": true,
            "kind": "relation",
            "triple": [canon_s, r, canon_o],
            "weight": w,
            "flops": 6 * self.dim * self.dim,
            "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
        })
    }

    pub fn recall_64(&self, s: &str, r: &str, top_k: usize) -> Vec<(String, f64)> {
        let Some(u_s) = self.vec_slice(s) else {
            return Vec::new();
        };
        let phi = self.relation_key_64(u_s, r);
        let pred = mat_vec_mul(&self.w_fast_64, &phi, self.dim);
        if vec_norm(&pred) < 0.50 {
            return Vec::new();
        }
        let canon_s = self.resolve_word(s);
        self.decode_vec_64(&pred, canon_s.as_deref(), top_k)
            .into_iter()
            .filter(|(_, sim)| *sim > 0.60)
            .collect()
    }

    /// Boros-style byte-exact replay verification of W_fast_64 and P_inv_64.
    pub fn verify_replay(&self) -> Value {
        let t0 = Instant::now();
        let d = self.dim;
        let mut w_rep = vec![0.0; d * d];
        let mut p_rep = vec![0.0; d * d];
        for i in 0..d {
            p_rep[i * d + i] = 1.0 / 1e-4;
        }

        for (canon_s, r, canon_o, w) in &self.replay_log {
            let u_s = self.vec_slice(canon_s).unwrap();
            let mut y = self.vec_slice(canon_o).unwrap().to_vec();
            normalize_vec(&mut y);
            let phi = self.relation_key_64(u_s, r);
            sherman_morrison_step(&mut w_rep, &mut p_rep, &phi, &y, *w, d);
        }

        let w_match = self
            .w_fast_64
            .iter()
            .zip(&w_rep)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let p_match = self
            .p_inv_64
            .iter()
            .zip(&p_rep)
            .all(|(a, b)| a.to_bits() == b.to_bits());

        let mut hasher = Sha256::new();
        for x in &self.w_fast_64 {
            hasher.update(x.to_le_bytes());
        }
        for x in &self.p_inv_64 {
            hasher.update(x.to_le_bytes());
        }
        let digest = format!("{:x}", hasher.finalize());

        json!({
            "ok": true,
            "action": "verify",
            "verified": w_match && p_match,
            "w_fast_match": w_match,
            "p_inv_match": p_match,
            "replay_steps": self.replay_log.len(),
            "state_sha256": digest,
            "latency_ms": round4(t0.elapsed().as_secs_f64() * 1000.0)
        })
    }

    pub fn clear_dynamic_memory(&mut self) {
        self.w_fast_64.fill(0.0);
        self.p_inv_64.fill(0.0);
        for i in 0..self.dim {
            self.p_inv_64[i * self.dim + i] = 1.0 / 1e-4;
        }
        self.scalar_store.clear();
        self.scalar_err_store.clear();
        self.scalar_dims_store.clear();
        self.scalar_partials_store.clear();
        self.retired_err_store.clear();
        self.list_store.clear();
        self.source_err_store.clear();
        self.record_store.clear();
        self.active_functional.clear();
        self.replay_log.clear();
        self.dynamic_triples.clear();

        for (s, r, o) in self.session_added_edges.drain() {
            if let Some(edges) = self.axioms_index.get_mut(&s) {
                edges.retain(|e| !(e.0 == r && e.1 == o));
                if edges.is_empty() {
                    self.axioms_index.remove(&s);
                }
            }
        }

        if self.vocab.len() > self.base_vocab_len {
            for removed in self.vocab.drain(self.base_vocab_len..) {
                self.vocab_index.remove(&removed);
                let unacc = strip_accents(&removed);
                if self.unaccented_map.get(&unacc).map(|s| s.as_str()) == Some(removed.as_str()) {
                    self.unaccented_map.remove(&unacc);
                }
            }
            self.vault_data.truncate(self.base_vocab_len * self.dim);
        }
        self.known_relations_cache = None;
    }

    pub fn session_entities(&self) -> Vec<String> {
        let mut ents: Vec<String> = self.vocab[self.base_vocab_len..].to_vec();
        ents.sort();
        ents
    }
}

// =====================================================================
// PURE f64 LINEAR ALGEBRA KERNELS (auto-vectorizable by LLVM)
// =====================================================================

pub fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn vec_norm(v: &[f64]) -> f64 {
    dot_slice(v, v).sqrt()
}

pub fn normalize_vec(v: &mut [f64]) {
    let n = vec_norm(v);
    if n > 0.0 && n.is_finite() {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn mat_vec_mul(mat: &[f64], v: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim];
    for (i, row) in mat.chunks_exact(dim).enumerate() {
        out[i] = dot_slice(row, v);
    }
    out
}

pub fn mat_t_vec_mul(mat: &[f64], v: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim];
    for (i, row) in mat.chunks_exact(dim).enumerate() {
        let vi = v[i];
        for (o, &m) in out.iter_mut().zip(row) {
            *o += m * vi;
        }
    }
    out
}

/// ||u ∧ v||_F / sqrt(2) = sqrt(max(0, ||u||^2 ||v||^2 - (u·v)^2))
pub fn wedge_norm(u: &[f64], v: &[f64]) -> f64 {
    let uu = dot_slice(u, u);
    let vv = dot_slice(v, v);
    let uv = dot_slice(u, v);
    (uu * vv - uv * uv).max(0.0).sqrt()
}

/// Demonstration only: `eval` uses plain IEEE-754 addition, which is exact where this is not.
pub fn rotor_add_sub(a: f64, b: f64, sub: bool) -> Result<f64, String> {
    if !a.is_finite() || !b.is_finite() {
        return Err("Non-finite operand in addition/subtraction.".into());
    }
    let direct = if sub { a - b } else { a + b };
    if !direct.is_finite() {
        return Err("Float64 addition/subtraction overflowed.".into());
    }
    let max_mag = a.abs().max(b.abs()).max(1.0);
    if max_mag > 1e6 || direct.abs() < 1e-3 * max_mag {
        return Ok(direct);
    }
    let scale = 0.25 / max_mag;
    let ta = a * scale;
    let tb = if sub { -b * scale } else { b * scale };
    let (sa, ca) = ta.sin_cos();
    let (sb, cb) = tb.sin_cos();
    let r0 = ca * cb - sa * sb;
    let r1 = ca * sb + sa * cb;
    let res = r1.atan2(r0) / scale;
    if !res.is_finite() {
        return Err("Rotor addition/subtraction overflowed float64.".into());
    }
    Ok(res)
}

fn sherman_morrison_step(
    w_mat: &mut [f64],
    p_inv: &mut [f64],
    phi: &[f64],
    y: &[f64],
    weight: f64,
    dim: usize,
) {
    let sw = weight.sqrt();
    let phi_w: Vec<f64> = phi.iter().map(|&x| sw * x).collect();
    let p_phi = mat_vec_mul(p_inv, &phi_w, dim);
    let denom = 1.0 + dot_slice(&phi_w, &p_phi);
    let inv_denom = 1.0 / denom;
    let k_gain: Vec<f64> = p_phi.iter().map(|&x| x * inv_denom).collect();

    let w_phi = mat_vec_mul(w_mat, phi, dim);
    for i in 0..dim {
        let scale_err = sw * (y[i] - w_phi[i]);
        let row = &mut w_mat[i * dim..(i + 1) * dim];
        for j in 0..dim {
            row[j] += scale_err * k_gain[j];
        }
    }
    for i in 0..dim {
        let ki = k_gain[i];
        let row = &mut p_inv[i * dim..(i + 1) * dim];
        for j in 0..dim {
            row[j] -= ki * p_phi[j];
        }
    }
}

pub fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

pub fn round6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}
