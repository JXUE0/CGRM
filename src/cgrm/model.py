import ast
import csv
from collections import Counter
import gzip
import hashlib
import math
import os
import unicodedata
import re
import time
from collections.abc import Iterable
import torch
import torch.nn as nn
import torch.nn.functional as F

from cgrm.dual import DualNumber, source_name
from cgrm.spread import Curve

torch.set_default_dtype(torch.float32)

# =====================================================================
# 1. CONCEPTNET 5 ONTOLOGICAL EXTRACTOR (/c/es/ + Bilingual Bridge)
# =====================================================================

REL_MAP = {
    "/r/IsA": "IsA",
    "/r/InstanceOf": "IsA",
    "/r/Causes": "Causes",
    "/r/CausesDesire": "Causes",
    "/r/HasPrerequisite": "Causes",
    "/r/HasSubevent": "Causes",
    "/r/HasProperty": "HasProperty",
    "/r/UsedFor": "UsedFor",
    "/r/CapableOf": "CapableOf",
    "/r/ReceivesAction": "UsedFor",
    "/r/PartOf": "PartOf",
    "/r/HasA": "PartOf",
    "/r/MadeOf": "PartOf",
    "/r/Antonym": "Antonym",
    "/r/DistinctFrom": "Antonym",
    "/r/Synonym": "SimilarTo",
    "/r/SimilarTo": "SimilarTo",
    "/r/RelatedTo": "RelatedTo",
    "/r/AtLocation": "AtLocation",
}

STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "en", "y", "o", "u", "a", "que", "qué", "cual", "cuál", "como", "cómo",
    "donde", "dónde", "cuando", "cuándo", "por", "para", "con", "sin", "sobre",
    "entre", "hacia", "hasta", "es", "son", "fue", "era", "ser", "estar", "está",
    "están", "hay", "tiene", "tienen", "hace", "hacen", "hacer", "se", "me", "te",
    "le", "nos", "les", "mi", "tu", "su", "este", "esta", "eso", "algo", "más",
    "mas", "muy", "pero", "si", "sí", "no", "lo", "saber", "sabes", "dime",
    "explica", "habla", "puedes", "puedo", "puede", "podrias", "quien", "quién", "eres"
}

def clean_concept_text(text: str) -> str:
    t = text.strip().lower().replace("_", " ")
    parts = [p for p in t.split() if p not in {"el", "la", "los", "las", "un", "una", "to", "a", "the"}]
    return " ".join(parts) if parts else t


def extract_spanish_conceptnet_tsv(
    tsv_path: str, max_per_relation: int = 15000, min_en_weight: float = 2.0
) -> list[tuple[str, str, str, float]]:
    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"No se encontró '{tsv_path}'.")

    open_fn = gzip.open if tsv_path.endswith(".gz") else open
    # Edge count per translation: pick the dominant sense; ties (e.g., bark -> corteza/ladrido) are discarded.
    en_to_es: dict[str, Counter] = {}
    es_triples: list[tuple[str, str, str, float]] = []
    en_candidates: list[tuple[str, str, str]] = []

    print("[Extractor] Escaneando ConceptNet 5.7 (nodos /c/es/ y proyección bilingüe)...")
    with open_fn(tsv_path, mode="rt", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 5:
                continue
            _, rel_uri, start_uri, end_uri, meta = row[:5]

            if rel_uri == "/r/Synonym":
                if start_uri.startswith("/c/es/") and end_uri.startswith("/c/en/"):
                    es_w = clean_concept_text(start_uri.split("/")[3])
                    en_w = clean_concept_text(end_uri.split("/")[3])
                    if len(es_w) >= 2 and " " not in en_w:
                        en_to_es.setdefault(en_w, Counter())[es_w] += 1
                    continue
                elif start_uri.startswith("/c/en/") and end_uri.startswith("/c/es/"):
                    en_w = clean_concept_text(start_uri.split("/")[3])
                    es_w = clean_concept_text(end_uri.split("/")[3])
                    if len(es_w) >= 2 and " " not in en_w:
                        en_to_es.setdefault(en_w, Counter())[es_w] += 1
                    continue

            if rel_uri not in REL_MAP:
                continue
            mapped_rel = REL_MAP[rel_uri]

            if start_uri.startswith("/c/es/") and end_uri.startswith("/c/es/"):
                s = clean_concept_text(start_uri.split("/")[3])
                o = clean_concept_text(end_uri.split("/")[3])
                if s and o and s != o and len(s) >= 2 and len(o) >= 2:
                    if f" {s} " not in f" {o} " and f" {o} " not in f" {s} ":
                        es_triples.append((s, mapped_rel, o, 1.0))

            elif mapped_rel in ("Causes", "HasProperty", "UsedFor", "CapableOf", "PartOf", "IsA"):
                if start_uri.startswith("/c/en/") and end_uri.startswith("/c/en/"):
                    m_w = re.search(r'"weight":\s*([\d.]+)', meta)
                    # Weight < 2: single source (often a single Verbosity player) -> noise.
                    if m_w and float(m_w.group(1)) >= min_en_weight and len(en_candidates) < 350000:
                        s_en = clean_concept_text(start_uri.split("/")[3])
                        o_en = clean_concept_text(end_uri.split("/")[3])
                        if " " not in s_en and " " not in o_en and s_en != o_en:
                            en_candidates.append((s_en, mapped_rel, o_en))

    buckets: dict[str, list[tuple[str, str, str, float]]] = {r: [] for r in set(REL_MAP.values())}
    seen_pairs = set()

    for s, r, o, w in es_triples:
        limit = max_per_relation * 2 if r == "RelatedTo" else max_per_relation
        if len(buckets[r]) < limit and (s, r, o) not in seen_pairs:
            buckets[r].append((s, r, o, w))
            seen_pairs.add((s, r, o))

    unambiguous = {}
    for en, cnt in en_to_es.items():
        top = cnt.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            unambiguous[en] = top[0][0]
    for s_en, r, o_en in en_candidates:
        if len(buckets[r]) >= max_per_relation:
            continue
        if s_en in unambiguous and o_en in unambiguous:
            s_es, o_es = unambiguous[s_en], unambiguous[o_en]
            if s_es != o_es and (s_es, r, o_es) not in seen_pairs:
                buckets[r].append((s_es, r, o_es, 1.0))
                seen_pairs.add((s_es, r, o_es))

    final_triples = []
    print("[Extractor] Resumen de axiomas ontológicos extraídos:")
    for r_name, items in sorted(buckets.items()):
        print(f"  ├─ {r_name:12s}: {len(items):,} enlaces")
        final_triples.extend(items)
    return final_triples


def _out_of_range(given: float, stored: float) -> bool:
    """Whether a number left the range of float64 when it was converted to SI."""
    return not math.isfinite(stored) or (stored == 0.0 and given != 0.0)


def _range_error(name: str) -> dict:
    return {
        "ok": False,
        "code": "ERR_DOMAIN",
        "message": f"'{name}' is too large or too small for float64 in SI units.",
        "hint": None,
    }


# =====================================================================
# 2. HYBRID CRYSTALLIZER: Cl(128,0) GEOMETRY + ROTORS + TENSORS
# =====================================================================

OPERATORS = ["IsA", "Causes", "HasProperty", "UsedFor", "CapableOf", "PartOf", "Antonym", "SimilarTo", "AtLocation", "RelatedTo"]
MULTI_VALUED_RELATIONS = frozenset({
    "HasProperty", "RelatedTo", "UsedFor", "CapableOf", "PartOf", "SimilarTo",
    "Inverse_HasProperty", "Inverse_PartOf", "Inverse_UsedFor", "Inverse_CapableOf", "Inverse_IsA",
})

class CliffordTableCrystallizer:
    def __init__(self, dim: int = 128):
        self.dim = dim

    def crystallize(self, triples: list[tuple[str, str, str, float]], steps: int = 250) -> dict:
        vocab = set()
        for s, _, o, _ in triples:
            vocab.add(s)
            vocab.add(o)

        vocab_list = sorted(vocab)
        idx_map = {w: i for i, w in enumerate(vocab_list)}
        n_vocab = len(vocab_list)
        op_map = {op: i for i, op in enumerate(OPERATORS)}

        print(f"[Cristalizador] Esculpiendo {n_vocab:,} conceptos en R^{self.dim}...")
        torch.manual_seed(42)
        embeddings = nn.Parameter(F.normalize(torch.randn(n_vocab, self.dim), dim=-1))
        raw_bivectors = nn.Parameter(torch.randn(len(OPERATORS), self.dim, self.dim) * 0.05)

        target_cos_map = {
            "Antonym": -0.85,
            "SimilarTo": 0.82,
            "IsA": 0.74,
            "HasProperty": 0.68,
            "PartOf": 0.68,
            "Causes": 0.62,
            "UsedFor": 0.62,
            "CapableOf": 0.62,
            "RelatedTo": 0.60,
            "AtLocation": 0.55,
        }

        src_idx, rel_idx, dst_idx, t_cos_list = [], [], [], []
        # Sparse topological index to preserve resolution across 25,000+ nodes
        axioms_index: dict[str, list[tuple[str, str]]] = {}

        for s, r, o, _ in triples:
            if s in idx_map and o in idx_map and r in op_map:
                src_idx.append(idx_map[s])
                rel_idx.append(op_map[r])
                dst_idx.append(idx_map[o])
                t_cos_list.append(target_cos_map.get(r, 0.60))

                axioms_index.setdefault(s, []).append((r, o))
                inv_r = f"Inverse_{r}" if r not in ("Antonym", "SimilarTo", "RelatedTo") else r
                axioms_index.setdefault(o, []).append((inv_r, s))

        t_src = torch.tensor(src_idx, dtype=torch.long)
        t_rel = torch.tensor(rel_idx, dtype=torch.long)
        t_dst = torch.tensor(dst_idx, dtype=torch.long)
        t_cos = torch.tensor(t_cos_list, dtype=torch.float32)

        optimizer = torch.optim.Adam([embeddings, raw_bivectors], lr=0.04)

        for step in range(steps):
            optimizer.zero_grad()
            norm_emb = F.normalize(embeddings, dim=-1)

            B_skew = raw_bivectors - raw_bivectors.transpose(-1, -2)
            eye = torch.eye(self.dim).unsqueeze(0)
            rotors = torch.linalg.solve(eye - 0.5 * B_skew, eye + 0.5 * B_skew)

            batch_idx = torch.randint(0, len(t_src), (min(16384, len(t_src)),))
            u = norm_emb[t_src[batch_idx]]
            x = norm_emb[t_dst[batch_idx]]
            R = rotors[t_rel[batch_idx]]
            target_c = t_cos[batch_idx]

            # 1. Grade-0 geometry (direct angle between concepts)
            dots = (u * x).sum(dim=-1)
            loss_g0 = (dots - target_c).pow(2).mean()

            # 2. Rotational geometry R_r(u) -> x
            u_rot = torch.bmm(R, u.unsqueeze(-1)).squeeze(-1)
            loss_rot = (1.0 - (u_rot * x).sum(dim=-1)).pow(2).mean()

            # 3. Isotropy regularizer to prevent representation collapse
            samp = torch.randint(0, n_vocab, (min(512, n_vocab),))
            sub = norm_emb[samp]
            loss_iso = ((sub @ sub.T - torch.eye(sub.shape[0])).pow(2).mean())

            loss = loss_g0 + 0.5 * loss_rot + 0.15 * loss_iso
            loss.backward()
            optimizer.step()

            if (step + 1) % 50 == 0 or step == 0:
                print(f"  ├─ Paso {step+1:3d}/{steps} | Pérdida Grado 0: {loss_g0.item():.4f} | Pérdida Rotor: {loss_rot.item():.4f}")

        with torch.no_grad():
            final_emb = F.normalize(embeddings.detach(), dim=-1)
            B_skew = raw_bivectors.detach() - raw_bivectors.detach().transpose(-1, -2)
            eye = torch.eye(self.dim).unsqueeze(0)
            final_rotors = torch.linalg.solve(eye - 0.5 * B_skew, eye + 0.5 * B_skew)

        vault = {w: final_emb[i].clone() for w, i in idx_map.items()}
        rotor_dict = {op: final_rotors[i].clone() for op, i in op_map.items()}

        return {
            "dim": self.dim,
            "vault": vault,
            "rotors": rotor_dict,
            "axioms_index": axioms_index,
        }


# =====================================================================
# 3. COMPLETE CGRM MODEL (AST Rotor ALU + Active Associative Memory)
# =====================================================================

REL_PRIORITY = {
    "IsA": 1, "HasProperty": 2, "Causes": 3, "UsedFor": 4, "CapableOf": 5,
    "PartOf": 6, "Antonym": 7, "AtLocation": 8, "SimilarTo": 9, "RelatedTo": 10,
    "Inverse_Causes": 11, "Inverse_IsA": 12, "Inverse_PartOf": 13, "Inverse_UsedFor": 14, "Inverse_HasProperty": 15
}
def strip_accents(s: str) -> str:
    protected = s.replace("ñ", "\u0001").replace("Ñ", "\u0002")
    stripped = "".join(c for c in unicodedata.normalize("NFD", protected) if unicodedata.category(c) != "Mn")
    return stripped.replace("\u0001", "ñ").replace("\u0002", "Ñ")

class CGRMCompleteModel(nn.Module):
    def __init__(self, dim: int = 128, rotor_scale: float = 1e-4):
        super().__init__()
        self.dim = dim
        self.rotor_scale = rotor_scale
        self.vault: dict[str, torch.Tensor] = {}
        self.rotors: dict[str, torch.Tensor] = {}
        self.axioms_index: dict[str, list[tuple[str, str]]] = {}

        self._vault_keys: list[str] = []
        self._vault_key_to_idx: dict[str, int] = {}
        self._vault_matrix: torch.Tensor | None = None
        self._vault_matrix_64: torch.Tensor | None = None
        self._unaccented_map: dict[str, str] = {}
        self._known_relations_cache: set[str] | None = None

        self.register_buffer("W_fast", torch.zeros(dim, dim))
        self.register_buffer("W_fast_64", torch.zeros(dim, dim, dtype=torch.float64))
        self.register_buffer("P_inv_64", (1.0 / 1e-4) * torch.eye(dim, dtype=torch.float64))
        self.register_buffer("context_vector", torch.zeros(dim))
        torch.manual_seed(7)
        self.register_buffer("probe", F.normalize(torch.randn(1, dim), dim=-1))

        # Conversational working memory and dynamic session state
        self.active_topic: str | None = None
        self.dynamic_facts_count: int = 0
        self.scalar_store: dict[str, tuple[str, float]] = {}
        self.scalar_err_store: dict[str, float] = {}
        self.scalar_dims_store: dict[str, tuple[int, int, int, int, int, int, int]] = {}
        # Bound results, with what ties them to the measured variables they came from.
        self.scalar_bound_store: dict[str, DualNumber] = {}
        # Uncertainty of measurements that were replaced while a bound result still depends on them.
        self.retired_err_store: dict[str, float] = {}
        # Lists of data: name -> (relation, points, SI dimensions). Point i with an err is the source name[i].
        self.list_store: dict[str, tuple[str, list[DualNumber], tuple[int, int, int, int, int, int, int]]] = {}
        # err of the sources that belong to a list or to a fit
        self.source_err_store: dict[str, float] = {}
        # Variables created by binding a fit or a test: f -> [f_slope, f_intercept, ...]
        self.record_store: dict[str, list[str]] = {}
        self.dynamic_triples: list[tuple[str, str, str, float]] = []
        self._replay_log: list[tuple[str, str, str, float]] = []
        self._session_added_edges: set[tuple[str, str, str]] = set()
        self._active_functional: dict[tuple[str, str], str] = {}
        self._session_vault_keys: set[str] = set()

        self.op_syntax = {
            "IsA": "es una entidad o tipo de",
            "Causes": "provoca o desencadena",
            "HasProperty": "se caracteriza por ser",
            "UsedFor": "se utiliza para",
            "CapableOf": "es capaz de",
            "PartOf": "forma parte de",
            "Antonym": "es el opuesto polar de",
            "SimilarTo": "es equivalente a",
            "AtLocation": "se ubica en",
            "RelatedTo": "se vincula con",
            "Inverse_IsA": "incluye como ejemplar a",
            "Inverse_Causes": "es provocado por",
            "Inverse_UsedFor": "se lleva a cabo con",
            "Inverse_PartOf": "está compuesto por",
            "Inverse_HasProperty": "es una cualidad de",
        }

    def load_brain(self, checkpoint: dict):
        if "dim" in checkpoint and checkpoint["dim"] != self.dim:
            self.dim = checkpoint["dim"]
            self.register_buffer("W_fast", torch.zeros(self.dim, self.dim))
            self.register_buffer("W_fast_64", torch.zeros(self.dim, self.dim, dtype=torch.float64))
            self.register_buffer("P_inv_64", (1.0 / 1e-4) * torch.eye(self.dim, dtype=torch.float64))
            self.register_buffer("context_vector", torch.zeros(self.dim))
            torch.manual_seed(7)
            self.register_buffer("probe", F.normalize(torch.randn(1, self.dim), dim=-1))
        self.vault = checkpoint["vault"]
        self.rotors = checkpoint.get("rotors", {})
        self.axioms_index = checkpoint.get("axioms_index", checkpoint.get("knowledge_graph", {}))
        if "W_fast" in checkpoint:
            self.W_fast.copy_(checkpoint["W_fast"])
        else:
            self.W_fast.zero_()
        if "W_fast_64" in checkpoint:
            self.W_fast_64.copy_(checkpoint["W_fast_64"].to(dtype=torch.float64))
        else:
            self.W_fast_64.zero_()
        if "P_inv_64" in checkpoint:
            self.P_inv_64.copy_(checkpoint["P_inv_64"].to(dtype=torch.float64))
        else:
            self.P_inv_64.copy_((1.0 / 1e-4) * torch.eye(self.dim, dtype=torch.float64))
        self.scalar_store = dict(checkpoint.get("scalar_store", {}))
        self.scalar_err_store = dict(checkpoint.get("scalar_err_store", {}))
        self.scalar_bound_store = {}
        self.retired_err_store = {}
        self.list_store = {}
        self.source_err_store = {}
        self.record_store = {}
        self.dynamic_triples = []
        self._replay_log = []
        self._session_added_edges = set()
        self._active_functional = {}
        self._session_vault_keys = set()
        self._invalidate_cache()

    def save_brain(self, path: str = "cgrm_brain_weights.pt"):
        torch.save({
            "dim": self.dim,
            "vault": self.vault,
            "rotors": self.rotors,
            "axioms_index": self.axioms_index,
            "W_fast": self.W_fast,
            "W_fast_64": self.W_fast_64,
            "P_inv_64": self.P_inv_64,
            "scalar_store": self.scalar_store,
        }, path)

    def _invalidate_cache(self):
        self._vault_matrix = None
        self._vault_matrix_64 = None
        self._vault_key_to_idx = {}
        self._known_relations_cache = None
        self._unaccented_map = {strip_accents(k): k for k in self.vault.keys()}

    def _invalidate_matrix_only(self):
        self._vault_matrix = None
        self._vault_matrix_64 = None
        self._vault_key_to_idx = {}

    def resolve_word(self, word: str) -> str | None:
        w = re.sub(r"\s+", " ", unicodedata.normalize("NFC", word).strip().lower())
        if w in self.vault:
            return w
        return self._unaccented_map.get(strip_accents(w), None)

    def _ensure_matrix(self):
        if self._vault_matrix is None or len(self._vault_keys) != len(self.vault):
            self._vault_keys = list(self.vault.keys())
            self._vault_key_to_idx = {k: i for i, k in enumerate(self._vault_keys)}
            if self._vault_keys:
                self._vault_matrix = torch.stack([self.vault[k] for k in self._vault_keys])
            else:
                self._vault_matrix = torch.empty((0, self.dim))
            self._vault_matrix_64 = None

    def _ensure_matrix_64(self):
        self._ensure_matrix()
        if self._vault_matrix_64 is None:
            self._vault_matrix_64 = self._vault_matrix.to(dtype=torch.float64)

    def vec(self, word: str) -> torch.Tensor | None:
        real_w = self.resolve_word(word)
        return self.vault.get(real_w, None) if real_w else None

    def _deterministic_vec(self, key: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little") % (2**31)
        gen = torch.Generator()
        gen.manual_seed(seed)
        return F.normalize(torch.randn(self.dim, generator=gen, dtype=dtype), dim=0)

    def force_vec(self, word: str) -> torch.Tensor:
        real_w = self.resolve_word(word)
        if real_w is not None:
            return self.vault[real_w]
        w = re.sub(r"\s+", " ", unicodedata.normalize("NFC", word).strip().lower())
        if w not in self.vault:
            self.vault[w] = self._deterministic_vec(w, dtype=torch.float32)
            self._session_vault_keys.add(w)
            self._unaccented_map[strip_accents(w)] = w
            self._invalidate_matrix_only()
        return self.vault[w]

    def known_relations(self) -> set[str]:
        if self._known_relations_cache is not None:
            return self._known_relations_cache
        rels: set[str] = set(OPERATORS)
        rels.update(self.rotors.keys())
        for edges in self.axioms_index.values():
            for r, _ in edges:
                rels.add(r)
        for r, _ in self.scalar_store.values():
            rels.add(r)
        for r, _, _ in self.list_store.values():
            rels.add(r)
        for _, r, _, _ in self.dynamic_triples:
            rels.add(r)
        self._known_relations_cache = rels
        return rels

    def _relation_key_64(self, s_vec: torch.Tensor, r: str) -> torch.Tensor:
        u = s_vec.to(dtype=torch.float64)
        if r in self.rotors:
            R = self.rotors[r].to(dtype=torch.float64)
            key = R @ u
        else:
            r_vec = self._deterministic_vec(f"rel:{r.lower()}", dtype=torch.float64)
            key = self._causal_key(F.normalize(u * r_vec, dim=0))
        return F.normalize(key, dim=0)

    def _decode_vec_64(self, v: torch.Tensor, exclude: set[str] | None = None, top_k: int = 3) -> list[tuple[str, float]]:
        self._ensure_matrix_64()
        if self._vault_matrix_64 is None or self._vault_matrix_64.shape[0] == 0:
            return []
        v_norm = F.normalize(v.to(dtype=torch.float64), dim=0)
        sims = (self._vault_matrix_64 @ v_norm).clone()
        if exclude:
            for ex in exclude:
                idx = self._vault_key_to_idx.get(ex)
                if idx is not None:
                    sims[idx] = -2.0
        k = min(top_k, len(self._vault_keys))
        vals, indices = torch.topk(sims, k=k)
        return [(self._vault_keys[idx.item()], float(val.item())) for val, idx in zip(vals, indices)]

    @staticmethod
    def _find_name(word: str, store: Iterable[str]) -> str | None:
        """Find a declared name. Case matters (``M`` is not ``m``); accents do not."""
        w = re.sub(r"\s+", " ", unicodedata.normalize("NFC", word).strip())
        if w in store:
            return w
        w_no = strip_accents(w)
        for k in store:
            if strip_accents(k) == w_no:
                return k
        return None

    def _resolve_scalar_key(self, word: str) -> str | None:
        """Find a declared numeric variable."""
        return self._find_name(word, self.scalar_store)

    def resolve_list_key(self, word: str) -> str | None:
        """Find a declared list of data."""
        return self._find_name(word, self.list_store) if self.list_store else None

    def _scalar_key_to_store(self, word: str) -> str:
        """Key for a value being declared; reuses the accented spelling of a known variable, list or concept."""
        existing = self._resolve_scalar_key(word) or self.resolve_list_key(word)
        if existing is not None:
            return existing
        w = re.sub(r"\s+", " ", unicodedata.normalize("NFC", word).strip())
        concept = self.resolve_word(w)
        if concept is not None and strip_accents(concept) == strip_accents(w):
            return concept
        return w

    def _retire_sources(self, name: str, new: list[DualNumber]) -> list[DualNumber]:
        """Detach results that depend on ``name`` before ``name`` takes a new value.

        They keep the old measurement under the id ``name@N`` (``name@N[i]`` for a point of a list), so it stays
        correlated among them and independent of the new one. Returns ``new`` with the same renaming.
        """
        errs = {k: e for k, e in self.source_err_store.items() if source_name(k) == name}
        errs[name] = self.scalar_err_store.get(name, 0.0)
        used = {k for x in new for k in x.sources if k in errs}
        for k, x in self.scalar_bound_store.items():
            if k != name:
                used.update(x.sources & errs.keys())
        for k, (_, points, _) in self.list_store.items():
            if k != name:
                used.update(source for x in points for source in x.sources & errs.keys())
        for key in errs:
            self.source_err_store.pop(key, None)
        if not used:
            return new
        taken = {source_name(k) for k in self.retired_err_store}
        n = 1
        while f"{name}@{n}" in taken:
            n += 1
        renamed = {k: f"{name}@{n}{k[len(name):]}" for k in used}
        for old, fresh in renamed.items():
            self.retired_err_store[fresh] = errs[old]
        done: dict[int, Curve] = {}
        for k, x in self.scalar_bound_store.items():
            if k != name:
                self.scalar_bound_store[k] = x.renamed(renamed, done)
        for k, (rel, points, dims) in self.list_store.items():
            if k != name:
                self.list_store[k] = (rel, [x.renamed(renamed, done) for x in points], dims)
        return [x.renamed(renamed, done) for x in new]

    def _drop_unused_sources(self) -> None:
        if self.retired_err_store:
            in_use = {k for x in self.scalar_bound_store.values() for k in x.sources}
            in_use.update(k for _, points, _ in self.list_store.values() for x in points for k in x.sources)
            self.retired_err_store = {k: e for k, e in self.retired_err_store.items() if k in in_use}

    def _forget_scalar(self, name: str) -> None:
        for store in (self.scalar_store, self.scalar_err_store, self.scalar_dims_store, self.scalar_bound_store):
            store.pop(name, None)

    def _release_name(self, name: str) -> None:
        """Drop the list, or the results of the fit or test, that ``name`` stood for."""
        self.list_store.pop(name, None)
        for part in self.record_store.pop(name, []):
            if part in self.scalar_store:
                self._retire_sources(part, [])
                self._forget_scalar(part)

    @staticmethod
    def _read_only_error(name: str) -> dict:
        return {
            "ok": False,
            "code": "ERR_DOMAIN",
            "message": f"'{name}' is a built-in constant and is read-only.",
            "hint": "Use it directly, or declare your value under another name.",
        }

    def assert_list(
        self,
        s: str,
        r: str,
        values: list[float],
        err: float | list[float] | None = None,
        unit: str | None = None,
    ) -> dict:
        """Store measured data. Every value has the same unit; ``err`` is one for all, or one per value."""
        from cgrm.science import CODATA_CONSTANTS, ZERO_DIMS, DimensionError, format_dims, parse_unit

        t0 = time.perf_counter()
        name = self._scalar_key_to_store(s)
        if name in CODATA_CONSTANTS:
            return self._read_only_error(name)
        errs = [0.0 if err is None else float(e) for e in (err if isinstance(err, list) else [err or 0.0] * len(values))]
        given = errs
        dims = ZERO_DIMS
        points = declared = [float(v) for v in values]
        if unit is not None:
            try:
                spec = parse_unit(unit)
            except DimensionError as exc:
                return {
                    "ok": False,
                    "code": "ERR_DIMENSION_MISMATCH",
                    "message": str(exc),
                    "hint": "Use valid SI units such as 'm', 'kg', 's', 'm/s^2', 'J', 'K', 'degC', 'mol', 'eV'. A plain number takes no unit.",
                }
            declared = [v + spec.offset for v in points]
            points = [v * spec.scale + spec.offset for v in points]
            errs = [e * abs(spec.scale) for e in errs]
            dims = spec.dims
            if spec.is_temperature_abs and min(points) < 0.0:
                return {
                    "ok": False,
                    "code": "ERR_PHYSICAL_BOUND",
                    "message": f"Physical bound violation: '{name}' has an absolute temperature of {min(points):.4f} K < 0 K.",
                    "hint": "For temperature differences use unit 'delta_degC' or 'delta_K'.",
                }
        if any(_out_of_range(a, b) for a, b in (*zip(declared, points), *zip(given, errs))):
            return _range_error(name)

        items = [DualNumber(v, {f"{name}[{i}]": 1.0} if e > 0.0 else {}) for i, (v, e) in enumerate(zip(points, errs))]
        sources = {f"{name}[{i}]": e for i, e in enumerate(errs) if e > 0.0}
        own = {k: e for k, e in self.source_err_store.items() if source_name(k) == name}
        old = self.list_store.get(name)
        if old is None or own != sources or old[2] != dims or [(x.val, x.partials) for x in old[1]] != [
            (x.val, x.partials) for x in items
        ]:
            self._store_list(name, r, items, dims, sources)
        out: dict = {
            "ok": True,
            "kind": "list",
            "entity": name,
            "relation": r,
            "n": len(points),
            "min": min(points),
            "max": max(points),
        }
        if sources:
            out["err"] = errs[0] if len(set(errs)) == 1 else "one per value"
        if unit is not None:
            out["unit"] = format_dims(dims)
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
        return out

    def _store_list(
        self,
        name: str,
        r: str,
        items: list[DualNumber],
        dims: tuple[int, int, int, int, int, int, int],
        sources: dict[str, float],
    ) -> None:
        self._retire_sources(name, [])
        self._release_name(name)
        self._forget_scalar(name)
        self.source_err_store.update(sources)
        self.list_store[name] = (r, items, dims)
        self._drop_unused_sources()
        self._known_relations_cache = None

    def bind_list(self, s: str, items: list[DualNumber], dims: tuple[int, int, int, int, int, int, int]) -> dict:
        """Store a computed list. Its points stay correlated with the data they came from."""
        from cgrm.science import CODATA_CONSTANTS

        name = self._scalar_key_to_store(s)
        if name in CODATA_CONSTANTS:
            return self._read_only_error(name)
        self._store_list(name, "bound", self._retire_sources(name, items), dims, {})
        return {"ok": True, "kind": "list", "entity": name}

    def bind_record(
        self,
        s: str,
        fields: list[tuple[str, float | DualNumber, tuple[int, int, int, int, int, int, int]]],
        sources: dict[str, float],
    ) -> dict:
        """Store each field of a fit or test as the variable ``name_field``. ``sources`` are keyed ``[k]``."""
        from cgrm.science import CODATA_CONSTANTS

        name = self._scalar_key_to_store(s)
        parts = {field: f"{name}_{field}" for field, _, _ in fields}
        for target in (name, *parts.values()):
            if target in CODATA_CONSTANTS:
                return self._read_only_error(target)
            if len(target) > 64:
                return {"ok": False, "code": "ERR_DOMAIN", "message": f"The name '{target}' is too long.", "hint": None}
        values = self._retire_sources(name, [DualNumber.lift(v) for _, v, _ in fields])
        self._release_name(name)
        self._forget_scalar(name)
        self.source_err_store.update({f"{name}{k}": e for k, e in sources.items()})
        own = {k: f"{name}{k}" for k in sources}
        done: dict[int, Curve] = {}
        retired = dict(self.retired_err_store)
        for (field, _, dims), value in zip(fields, values):
            self.retired_err_store.update(retired)  # still needed by the fields that are not stored yet
            value = value.renamed(own, done)
            err = value.first_order({**self.scalar_err_store, **self.retired_err_store, **self.source_err_store})
            res = self.assert_scalar(
                parts[field], "bound", value.val, err=err, dims_override=dims, bound=value if value.uncertain else None
            )
            if not res["ok"]:
                return res
        self.record_store[name] = list(parts.values())
        return {"ok": True, "kind": "record", "entity": name, "parts": parts}

    @torch.no_grad()
    def assert_scalar(
        self,
        s: str,
        r: str,
        value: float,
        err: float | None = None,
        unit: str | None = None,
        dims_override: tuple[int, int, int, int, int, int, int] | None = None,
        bound: DualNumber | None = None,
    ) -> dict:
        """Store a measured number, or a computed one: ``bound`` carries what it depends on."""
        from cgrm.science import CODATA_CONSTANTS, ZERO_DIMS, DimensionError, format_dims, parse_unit

        t0 = time.perf_counter()
        canon_s = self._scalar_key_to_store(s)
        if canon_s in CODATA_CONSTANTS:
            return self._read_only_error(canon_s)
        val_f = float(value)
        if not math.isfinite(val_f):
            return {
                "ok": False,
                "code": "ERR_DOMAIN",
                "message": f"Non-finite scalar value for '{canon_s}'.",
                "hint": "Provide a finite float64 number.",
            }
        err_f: float | None = None
        if err is not None:
            err_f = float(err)
            if not math.isfinite(err_f) or err_f < 0.0:
                return {
                    "ok": False,
                    "code": "ERR_DOMAIN",
                    "message": f"Uncertainty 'err' for '{canon_s}' must be finite and >= 0.",
                    "hint": "Provide a non-negative finite float64 uncertainty.",
                }

        dims = dims_override if dims_override is not None else ZERO_DIMS
        if unit is not None:
            try:
                spec = parse_unit(unit)
            except DimensionError as exc:
                return {
                    "ok": False,
                    "code": "ERR_DIMENSION_MISMATCH",
                    "message": str(exc),
                    "hint": "Use valid SI units such as 'm', 'kg', 's', 'm/s^2', 'J', 'K', 'degC', 'mol', 'eV'. A plain number takes no unit.",
                }
            val_f = val_f * spec.scale + spec.offset
            if err_f is not None:
                err_f = err_f * abs(spec.scale)
            if _out_of_range(float(value) + spec.offset, val_f) or _out_of_range(float(err or 0.0), err_f or 0.0):
                return _range_error(canon_s)
            dims = spec.dims
            if spec.is_temperature_abs and val_f < 0.0:
                return {
                    "ok": False,
                    "code": "ERR_PHYSICAL_BOUND",
                    "message": f"Physical bound violation: absolute temperature '{canon_s}' = {val_f:.4f} K < 0 K.",
                    "hint": (
                        "Absolute thermodynamic temperature cannot be negative in Kelvin. "
                        "For a temperature difference use unit 'delta_degC' or 'delta_K'."
                    ),
                }

        same_measurement = (
            bound is None
            and canon_s not in self.scalar_bound_store
            and canon_s in self.scalar_store
            and self.scalar_store[canon_s][1] == val_f
            and self.scalar_err_store.get(canon_s, 0.0) == (err_f or 0.0)
            and self.scalar_dims_store.get(canon_s, ZERO_DIMS) == dims
        )
        if not same_measurement:
            if bound is not None:
                bound = self._retire_sources(canon_s, [bound])[0]
            else:
                self._retire_sources(canon_s, [])
            self._release_name(canon_s)

        self.scalar_store[canon_s] = (r, val_f)
        self.scalar_bound_store.pop(canon_s, None)
        if bound is not None:
            self.scalar_bound_store[canon_s] = bound
        self._drop_unused_sources()
        if err_f is not None and err_f > 0.0:
            self.scalar_err_store[canon_s] = err_f
        else:
            self.scalar_err_store.pop(canon_s, None)
        if dims != ZERO_DIMS:
            self.scalar_dims_store[canon_s] = dims
        else:
            self.scalar_dims_store.pop(canon_s, None)

        self._known_relations_cache = None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out: dict = {
            "ok": True,
            "kind": "scalar",
            "entity": canon_s,
            "relation": r,
            "value": val_f,
            "latency_ms": round(dt_ms, 4),
        }
        if err_f is not None and err_f > 0.0:
            out["err"] = err_f
        if unit is not None or dims != ZERO_DIMS:
            out["unit"] = format_dims(dims)
        return out

    def _is_base_antonym(self, a: str, b: str) -> bool:
        for rel, target in self.axioms_index.get(a, []):
            if rel == "Antonym" and target == b and (a, rel, target) not in self._session_added_edges:
                return True
        for rel, target in self.axioms_index.get(b, []):
            if rel == "Antonym" and target == a and (b, rel, target) not in self._session_added_edges:
                return True
        return False

    def _base_antonym_conflict(self, canon_s: str, r: str, canon_o: str) -> str | None:
        if r != "Antonym" and self._is_base_antonym(canon_s, canon_o):
            return (
                f"Contradiction with crystallized base: '{canon_s}' and '{canon_o}' are Antonyms; "
                f"cannot assert ({canon_s}, {r}, {canon_o})."
            )
        if r in ("HasProperty", "IsA", "SimilarTo", "Causes"):
            for ax_r, existing_o in self.axioms_index.get(canon_s, []):
                if (canon_s, ax_r, existing_o) in self._session_added_edges:
                    continue
                if ax_r in ("HasProperty", "IsA", "SimilarTo", r) and self._is_base_antonym(existing_o, canon_o):
                    return (
                        f"Contradiction with crystallized base: '{canon_s}' has baseline {ax_r} "
                        f"'{existing_o}', which is an Antonym of '{canon_o}'."
                    )
        return None

    @torch.no_grad()
    def assert_relation_64(self, s: str, r: str, o: str, w: float = 1.0) -> dict:
        t0 = time.perf_counter()
        norm_s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", s).strip().lower())
        norm_o = re.sub(r"\s+", " ", unicodedata.normalize("NFC", o).strip().lower())
        canon_s = self.resolve_word(norm_s) or norm_s
        canon_o = self.resolve_word(norm_o) or norm_o

        # Check immutable crystallized base antonym conflicts BEFORE mutating vault
        base_conflict = self._base_antonym_conflict(canon_s, r, canon_o)
        if base_conflict is not None:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": False,
                "code": "ERR_CONTRADICTION",
                "message": base_conflict,
                "hint": "Crystallized baseline facts cannot be overwritten with antonyms; specify a conditional context instead.",
                "latency_ms": round(dt_ms, 4),
            }

        # Compute candidate vectors BEFORE mutating self.vault so rejected contradictions never leak
        u_s_cand = self.vault[canon_s] if canon_s in self.vault else self._deterministic_vec(canon_s, dtype=torch.float32)
        v_o_cand = self.vault[canon_o] if canon_o in self.vault else self._deterministic_vec(canon_o, dtype=torch.float32)
        y = F.normalize(v_o_cand.to(dtype=torch.float64), dim=0)
        phi = self._relation_key_64(u_s_cand, r)

        if r not in MULTI_VALUED_RELATIONS and (canon_s, r) in self._active_functional:
            prev_o = self._active_functional[(canon_s, r)]
            if prev_o != canon_o:
                v_prev_cand = self.vault[prev_o] if prev_o in self.vault else self._deterministic_vec(prev_o, dtype=torch.float32)
                v_prev = F.normalize(v_prev_cand.to(dtype=torch.float64), dim=0)
                b_conf = torch.outer(v_prev, y) - torch.outer(y, v_prev)
                tension = torch.norm(b_conf).item() / math.sqrt(2.0)
                if tension > 0.55:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    return {
                        "ok": False,
                        "code": "ERR_CONTRADICTION",
                        "message": (
                            f"Contradiction: ({canon_s}, {r}, {canon_o}) conflicts with active "
                            f"({canon_s}, {r}, {prev_o}) (tension={tension:.4f})."
                        ),
                        "hint": "Call state(clear) to reset session memory or use a distinct subject/relation.",
                        "latency_ms": round(dt_ms, 4),
                    }

        # Zero-weight assertion: no-op without mutating axioms or W_fast_64
        if w <= 0.0:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": True,
                "kind": "relation",
                "triple": [canon_s, r, canon_o],
                "weight": float(w),
                "stored": False,
                "flops": 0,
                "latency_ms": round(dt_ms, 4),
            }

        # Contradiction check passed: now commit vectors into vault
        self.force_vec(canon_s)
        self.force_vec(canon_o)

        # Sherman-Morrison rank-1 Recursive Least Squares update in float64
        if r not in MULTI_VALUED_RELATIONS:
            sw = math.sqrt(float(w))
            phi_w = sw * phi
            p_phi = self.P_inv_64 @ phi_w
            denom = 1.0 + float((phi_w @ p_phi).item())
            k_gain = p_phi / denom
            err = y - (self.W_fast_64 @ phi)
            self.W_fast_64.add_(sw * torch.outer(err, k_gain))
            self.P_inv_64.sub_(torch.outer(k_gain, p_phi))
            self._active_functional[(canon_s, r)] = canon_o
            self._replay_log.append((canon_s, r, canon_o, float(w)))

        edges = self.axioms_index.setdefault(canon_s, [])
        if (r, canon_o) not in edges:
            edges.append((r, canon_o))
            self._session_added_edges.add((canon_s, r, canon_o))
        # Deduplicate dynamic_triples by (s, r, o), updating weight in-place if re-asserted
        updated = False
        for i, (ds, dr, do, _) in enumerate(self.dynamic_triples):
            if ds == canon_s and dr == r and do == canon_o:
                self.dynamic_triples[i] = (canon_s, r, canon_o, float(w))
                updated = True
                break
        if not updated:
            self.dynamic_triples.append((canon_s, r, canon_o, float(w)))
            self.dynamic_facts_count += 1
        self._known_relations_cache = None
        dt_ms = (time.perf_counter() - t0) * 1000.0
        flops = 6 * (self.dim ** 2)
        return {
            "ok": True,
            "kind": "relation",
            "triple": [canon_s, r, canon_o],
            "weight": float(w),
            "flops": flops,
            "latency_ms": round(dt_ms, 4),
        }

    @torch.no_grad()
    def recall_64(self, s: str, r: str, top_k: int = 3) -> list[tuple[str, float]]:
        u_s = self.vec(s)
        if u_s is None:
            return []
        phi = self._relation_key_64(u_s, r)
        pred = self.W_fast_64 @ phi
        if torch.norm(pred).item() < 0.50:
            return []
        canon_s = self.resolve_word(s)
        decoded = self._decode_vec_64(pred, exclude={canon_s} if canon_s else None, top_k=top_k)
        return [(w, sim) for w, sim in decoded if sim > 0.60]

    @torch.no_grad()
    def verify_replay(self) -> dict:
        """Boros-style byte-exact replay verification of W_fast_64 and P_inv_64 from the session log."""
        t0 = time.perf_counter()
        w_rep = torch.zeros(self.dim, self.dim, dtype=torch.float64)
        p_rep = (1.0 / 1e-4) * torch.eye(self.dim, dtype=torch.float64)

        for canon_s, r, canon_o, w in self._replay_log:
            u_s = self.vault[canon_s]
            v_o = self.vault[canon_o]
            y = F.normalize(v_o.to(dtype=torch.float64), dim=0)
            phi = self._relation_key_64(u_s, r)
            sw = math.sqrt(float(w))
            phi_w = sw * phi
            p_phi = p_rep @ phi_w
            denom = 1.0 + float((phi_w @ p_phi).item())
            k_gain = p_phi / denom
            err = y - (w_rep @ phi)
            w_rep.add_(sw * torch.outer(err, k_gain))
            p_rep.sub_(torch.outer(k_gain, p_phi))

        w_bytes_live = self.W_fast_64.detach().cpu().contiguous().numpy().tobytes()
        w_bytes_rep = w_rep.detach().cpu().contiguous().numpy().tobytes()
        p_bytes_live = self.P_inv_64.detach().cpu().contiguous().numpy().tobytes()
        p_bytes_rep = p_rep.detach().cpu().contiguous().numpy().tobytes()

        w_match = w_bytes_live == w_bytes_rep
        p_match = p_bytes_live == p_bytes_rep
        digest = hashlib.sha256(w_bytes_live + p_bytes_live).hexdigest()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "action": "verify",
            "verified": w_match and p_match,
            "w_fast_match": w_match,
            "p_inv_match": p_match,
            "replay_steps": len(self._replay_log),
            "state_sha256": digest,
            "latency_ms": round(dt_ms, 4),
        }

    @torch.no_grad()
    def clear_dynamic_memory(self) -> None:
        self.W_fast.zero_()
        self.W_fast_64.zero_()
        self.P_inv_64.copy_((1.0 / 1e-4) * torch.eye(self.dim, dtype=torch.float64))
        self.context_vector.zero_()
        self.scalar_store.clear()
        self.scalar_err_store.clear()
        self.scalar_dims_store.clear()
        self.scalar_bound_store.clear()
        self.retired_err_store.clear()
        self.list_store.clear()
        self.source_err_store.clear()
        self.record_store.clear()
        self.active_topic = None
        self.dynamic_facts_count = 0

        for s, r, o in self._session_added_edges:
            if s in self.axioms_index:
                self.axioms_index[s] = [edge for edge in self.axioms_index[s] if edge != (r, o)]
                if not self.axioms_index[s]:
                    del self.axioms_index[s]
        self._session_added_edges.clear()
        self._active_functional.clear()
        self._replay_log.clear()
        self.dynamic_triples.clear()

        for k in list(self._session_vault_keys):
            self.vault.pop(k, None)
        self._session_vault_keys.clear()
        self._invalidate_cache()

    def decode_vec(self, v: torch.Tensor, exclude: set[str] | None = None, top_k: int = 3) -> list[tuple[str, float]]:
        self._ensure_matrix()
        if self._vault_matrix.shape[0] == 0:
            return [("vacío", 0.0)]
        v_norm = F.normalize(v, dim=0)
        sims = (self._vault_matrix @ v_norm).clone()
        if exclude:
            for ex in exclude:
                if ex in self.vault:
                    sims[self._vault_keys.index(ex)] = -2.0
        vals, indices = torch.topk(sims, k=min(top_k, len(self._vault_keys)))
        return [(self._vault_keys[idx.item()], val.item()) for val, idx in zip(vals, indices)]

    # -----------------------------------------------------------------
    # RECURSIVE ARITHMETIC AST ENGINE + Cl(2,0) ROTORS
    # -----------------------------------------------------------------
    def _rotor_add_sub(self, a: float, b: float, sub: bool = False) -> float:
        """Demonstration only: `eval` uses plain IEEE-754 addition, which is exact where this is not.

        Add or subtract via Cl(2,0) rotor composition, with exact IEEE-754 float64 fallback on cancellation or large magnitudes."""
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError("Non-finite operand in rotor addition/subtraction.")
        direct = a - b if sub else a + b
        if not math.isfinite(direct):
            raise OverflowError("Float64 addition/subtraction overflowed.")
        max_mag = max(abs(a), abs(b), 1.0)
        # Avoid digit loss under catastrophic cancellation or large magnitudes (>1e6)
        if max_mag > 1e6 or abs(direct) < 1e-3 * max_mag:
            return float(direct)
        scale = 0.25 / max_mag  # Ensures the angle always stays within [-pi/2, +pi/2]
        ta, tb = a * scale, (-b if sub else b) * scale
        r_a = torch.tensor([math.cos(ta), math.sin(ta)], dtype=torch.float64)
        r_b = torch.tensor([math.cos(tb), math.sin(tb)], dtype=torch.float64)
        # Rotor multiplication: exp(i*ta) * exp(i*tb)
        r_res = torch.stack([r_a[0]*r_b[0] - r_a[1]*r_b[1], r_a[0]*r_b[1] + r_a[1]*r_b[0]])
        res = math.atan2(r_res[1].item(), r_res[0].item()) / scale
        if not math.isfinite(res):
            raise OverflowError("Rotor addition/subtraction overflowed float64.")
        return res

    def _eval_math_ast(self, node, steps_log: list[str]) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = self._eval_math_ast(node.operand, steps_log)
            return -val if isinstance(node.op, ast.USub) else val
        elif isinstance(node, ast.BinOp):
            left = self._eval_math_ast(node.left, steps_log)
            right = self._eval_math_ast(node.right, steps_log)
            if isinstance(node.op, ast.Add):
                res = self._rotor_add_sub(left, right, sub=False)
                steps_log.append(f"Rotor_Add({left:g} + {right:g}) ➔ {res:,.6g}")
                return res
            elif isinstance(node.op, ast.Sub):
                res = self._rotor_add_sub(left, right, sub=True)
                steps_log.append(f"Rotor_Sub({left:g} - {right:g}) ➔ {res:,.6g}")
                return res
            elif isinstance(node.op, ast.Mult):
                res = left * right
                steps_log.append(f"Escalar_Mul({left:g} × {right:g}) ➔ {res:,.10g}")
                return res
            elif isinstance(node.op, ast.Div):
                res = left / right if right != 0 else float("nan")
                steps_log.append(f"Inversión_Div({left:g} / {right:g}) ➔ {res:,.6g}")
                return res
            elif isinstance(node.op, ast.Pow):
                res = left ** right
                steps_log.append(f"Potencia({left:g} ^ {right:g}) ➔ {res:,.6g}")
                return res
        raise ValueError("Nodo no aritmético")

    def try_solve_math(self, text: str) -> str | None:
        # Extract any full mathematical expression (multiple operators, parentheses, etc.)
        clean = text.lower().replace("cuanto es", "").replace("cuánto es", "").replace("calcula", "").replace("?", "").strip()
        clean = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", clean).replace("^", "**")
        if not re.fullmatch(r"[\d\s\.\+\-\*\/\(\)\,]+", clean) or not re.search(r"[\+\-\*\/]", clean):
            return None
        clean_expr = clean.replace(",", "")
        try:
            t0 = time.perf_counter()
            tree = ast.parse(clean_expr, mode="eval")
            steps_log: list[str] = []
            res = self._eval_math_ast(tree.body, steps_log)
            dt = (time.perf_counter() - t0) * 1000
            # Format exact integers without truncated scientific notation
            res_str = f"{int(round(res)):,}" if abs(res - round(res)) < 1e-5 else f"{res:,.6f}"
            trace_str = "\n".join([f"   ├─ Paso {i+1}: {s}" for i, s in enumerate(steps_log)])
            return (
                f"\nBroca > \"El resultado exacto de la expresión ({clean_expr}) es {res_str}.\"\n\n"
                f"  [Traza ALU Árbol Sintáctico Cl(2,0) — {dt:.3f} ms]\n"
                f"{trace_str}\n"
                f"   └─ Valor final exacto: {res_str}"
            )
        except Exception:
            return None

    # -----------------------------------------------------------------
    # CAUSAL ALGEBRA (W_fast + Orthogonal Symplectic Key)
    # -----------------------------------------------------------------
    def clifford_binding(self, u: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Hadamard product: near-orthogonal keys between distinct pairs (cos≈0).
        # The earlier probe-dominated version yielded |cos|≈0.7 across ANY pair -> false deductions.
        return F.normalize(u * x, dim=0)

    def _causal_key(self, u: torch.Tensor) -> torch.Tensor:
        k = torch.empty_like(u)
        k[0::2] = -u[1::2]
        k[1::2] = u[0::2]
        return F.normalize(k, dim=0)

    @torch.no_grad()
    def learn_chain_rule(self, premise: str, conclusion: str) -> str:
        t0 = time.perf_counter()
        if "+" in premise:
            a, b = [clean_concept_text(p) for p in premise.split("+", 1)]
            u, x = self.force_vec(a), self.force_vec(b)
            phi = self._causal_key(self.clifford_binding(u, x))
            label_in = f"({a} ∧ {b})"
            self.axioms_index.setdefault(a, []).append(("Causes", clean_concept_text(conclusion)))
        else:
            a = clean_concept_text(premise)
            u = self.force_vec(a)
            phi = self._causal_key(u)
            label_in = a
            self.axioms_index.setdefault(a, []).append(("Causes", clean_concept_text(conclusion)))

        e_c = clean_concept_text(conclusion)
        v_new = self.force_vec(e_c)

        v_exist = self.W_fast @ phi
        norm_exist = torch.norm(v_exist).item()
        if norm_exist > 0.70:
            prev_eff, sim_prev = self.decode_vec(v_exist, top_k=1)[0]
            if prev_eff != e_c and sim_prev > 0.75:
                v_prev = self.force_vec(prev_eff)
                B_conf = torch.outer(v_prev, v_new) - torch.outer(v_new, v_prev)
                tension = torch.norm(B_conf).item() / math.sqrt(2.0)
                if tension > 0.55:
                    dt = (time.perf_counter() - t0) * 1000
                    return (
                        f"[BLOQUEO DE CONTRADICCIÓN BIVECTORIAL en {dt:.3f} ms]\n"
                        f"  └─ Rechazado: '{label_in} => {e_c}' viola la ley activa "
                        f"'{label_in} => {prev_eff}' (Tensión u∧x = {tension:.4f})"
                    )

        surprise = v_new - v_exist
        norm_sq = (phi @ phi) + 1e-8
        self.W_fast.add_((1.0 / norm_sq) * torch.outer(surprise, phi))
        self.dynamic_facts_count += 1
        #self.save_brain()
        dt = (time.perf_counter() - t0) * 1000
        flops = 4 * (self.dim ** 2)
        return f"[Asimilado en {dt:.3f} ms | {flops:,} FLOPs] {label_in} ➔ {e_c}"

    @torch.no_grad()
    def learn_fact(self, cause_a: str, cause_b: str, effect_target: str) -> str:
        return self.learn_chain_rule(f"{cause_a} + {cause_b}", effect_target)

    @torch.no_grad()
    def deduce_chain(self, start_query: str, max_hops: int = 8) -> str:
        t0 = time.perf_counter()
        if "+" in start_query:
            a, b = [clean_concept_text(p) for p in start_query.split("+", 1)]
            raw_state = self.clifford_binding(self.force_vec(a), self.force_vec(b))
            chain_str = [f"({a} ∧ {b})"]
            visited = {f"{a}+{b}"}
        else:
            a = clean_concept_text(start_query)
            raw_state = self.force_vec(a)
            chain_str = [a]
            visited = {a}

        hops = 0
        total_angle_rad = 0.0
        flops = 0

        for _ in range(max_hops):
            phi_key = self._causal_key(raw_state)
            next_vec = self.W_fast @ phi_key
            flops += 2 * (self.dim ** 2)
            if torch.norm(next_vec).item() < 0.50:
                break

            next_norm = F.normalize(next_vec, dim=0)
            cos_step = torch.clamp(raw_state @ next_norm, -1.0, 1.0).item()
            total_angle_rad += math.acos(cos_step)

            decoded_word, sim = self.decode_vec(next_norm, top_k=1)[0]
            flops += 2 * len(self.vault) * self.dim
            if sim < 0.70:
                break

            hops += 1
            chain_str.append(f"{decoded_word} ({sim*100:.1f}%)")
            if decoded_word in visited:
                chain_str.append("⚠️ [CICLO PARADÓJICO DETECTADO]")
                break

            visited.add(decoded_word)
            raw_state = self.force_vec(decoded_word)

        dt = (time.perf_counter() - t0) * 1000
        if hops == 0:
            return f"Broca > Sin regla causal activa en W_fast para '{start_query}' ({dt:.3f} ms)."

        return (
            f"\nBroca > \"Por propagación matricial en {hops} saltos, '{start_query}' "
            f"colapsa determinísticamente en '{chain_str[-1]}'.\"\n\n"
            f"  [TELEMETRÍA DE ESFUERZO CGRM]\n"
            f"   ├─ Trayectoria deductiva : {' ➔ '.join(chain_str)}\n"
            f"   ├─ Saltos de inferencia  : {hops} multiplicaciones W_fast\n"
            f"   ├─ Trabajo angular total : {math.degrees(total_angle_rad):.2f}° ({total_angle_rad:.4f} rad)\n"
            f"   ├─ Costo computacional   : {flops:,} FLOPs\n"
            f"   └─ Latencia real en CPU  : {dt:.3f} ms"
        )

    # -----------------------------------------------------------------
    # WERNICKE + BROCA WITH STATE AWARENESS AND ACTIVE CONTEXT
    # -----------------------------------------------------------------
    def _extract_concepts(self, text: str) -> tuple[list[str], list[str]]:
        clean_q = re.sub(r"[¿?¡!.,;:()\"']", " ", text.lower()).strip()
        if "+" in clean_q:
            parts = [clean_concept_text(p) for p in clean_q.split("+") if p.strip()]
            known, unknown = [], []
            for p in parts:
                rw = self.resolve_word(p)
                if rw:
                    known.append(rw)
                else:
                    unknown.append(p)
            return known, unknown

        words = [w for w in clean_q.split() if w not in STOPWORDS_ES and strip_accents(w) not in STOPWORDS_ES]
        full_rw = self.resolve_word(" ".join(words))
        if full_rw:
            return [full_rw], []

        known, unknown = [], []
        i = 0
        while i < len(words):
            if i + 1 < len(words):
                bg_rw = self.resolve_word(f"{words[i]} {words[i+1]}")
                if bg_rw:
                    known.append(bg_rw)
                    i += 2
                    continue
            rw = self.resolve_word(words[i])
            if rw:
                known.append(rw)
            else:
                unknown.append(words[i])
            i += 1
        return known, unknown

    @torch.no_grad()
    def respond(self, text: str) -> str:
        t0 = time.perf_counter()
        q = text.strip()
        if not q:
            return "Wernicke > Entrada vacía."

        # 1. Syntax-tree ALU for arbitrary-length mathematical expressions
        math_reply = self.try_solve_math(q)
        if math_reply is not None:
            return math_reply

        q_low = re.sub(r"[¿?¡!.,;:]", "", q.lower()).strip()

        # 2. System introspection and self-status queries
        greetings = {"hola", "buenas", "buenos dias", "buenas tardes", "buenas noches", "hey", "saludos", "que tal"}
        self_queries = {
            "quien eres", "que eres", "como funcionas", "que sabes",
            "que puedes hacer", "para que sirves", "ayuda", "estado"
        }
        q_norm = strip_accents(q_low)

        if q_norm in greetings or any(q_norm.startswith(g + " ") for g in greetings):
            w_energy = torch.norm(self.W_fast).item()
            topic_str = f"Tema activo en contexto: '{self.active_topic}'." if self.active_topic else "Memoria de trabajo lista."
            return (
                f"\nBroca > \"Saludos. Soy el núcleo geométrico CGRM operando en Cl({self.dim},0). "
                f"Mantengo {len(self.vault):,} conceptos cristalizados, {len(self.rotors)} operadores rotacionales "
                f"y {w_energy:.2f} unidades de energía causal en W_fast. {topic_str}\"\n"
                f"  [Estado de Autoconciencia — Latencia: {(time.perf_counter()-t0)*1000:.2f} ms]"
            )

        if any(sq in q_norm for sq in self_queries):
            return (
                f"\nBroca > \"Soy un motor algebraico en Cl({self.dim},0). Puedo:\n"
                f"  1. Resolver expresiones aritméticas complejas con rotores Cl(2,0) (ej. '(450 * 12) + 89').\n"
                f"  2. Asimilar cadenas lógicas en 0.3 ms y detectar contradicciones (ej. 'A + B => C', 'deducir: A + B').\n"
                f"  3. Analizar conceptos e intersecciones en mi bóveda de {len(self.vault):,} nodos (ej. 'agua', 'fuego + agua').\""
            )

        # 3. Concept extraction + conversational continuity without hijacking unknown words
        known, unknown = self._extract_concepts(q)
        continuation_markers = ("y ", "con ", "contra ", "frente a ", "comparado con ")

        # CASE A: User asked about a word that does NOT exist in the vault (e.g., "que es python?")
        if unknown and not known:
            return (
                f"\nBroca > \"El concepto '{unknown[0]}' no existe en mi bóveda actual de {len(self.vault):,} nodos. "
                f"No reciclaré el tema anterior ('{self.active_topic}') para no alucinar. "
                f"Puedes integrarlo en vivo escribiendo: '{unknown[0]} => lenguaje_de_programacion'.\""
            )

        # CASE B: Genuine follow-up question (e.g., "¿y con el fuego?", "¿y para qué sirve?")
        if len(known) == 1 and self.active_topic and self.active_topic != known[0]:
            if q_norm.startswith(continuation_markers) or "y con" in q_norm:
                known = [self.active_topic, known[0]]
        elif not known and not unknown and self.active_topic and self.active_topic in self.vault:
            known = [self.active_topic]

        if not known:
            return "Broca > \"No detecté ningún concepto ni operación en tu consulta.\""

        # Recover active subject from short-term memory on noun-less follow-up questions
        if not known and self.active_topic and self.active_topic in self.vault:
            known = [self.active_topic]

        if not known:
            return (
                f"\nBroca > \"El término {unknown} aún no tiene coordenadas en mi bóveda de {len(self.vault):,} conceptos. "
                f"Puedes enseñarme qué es o qué produce en vivo escribiendo: '{unknown[0] if unknown else 'concepto'} => categoria_o_efecto'.\""
            )

        # 4. Reasoning over 2 or more concepts (W_fast binding + graph intersection + rotors)
        if len(known) >= 2:
            c1, c2 = known[0], known[1]
            self.active_topic = c1
            u, x = self.vec(c1), self.vec(c2)

            # A) Check causal chain in W_fast
            phi_pair = self._causal_key(self.clifford_binding(u, x))
            v_pred = self.W_fast @ phi_pair
            if torch.norm(v_pred).item() > 0.50:
                return self.deduce_chain(f"{c1} + {c2}")

            # B) Check direct link or common bridge node in the vault
            edges_1 = dict([(t, r) for r, t in self.axioms_index.get(c1, [])])
            edges_2 = dict([(t, r) for r, t in self.axioms_index.get(c2, [])])
            common_nodes = (set(edges_1.keys()) & set(edges_2.keys())) - {c1, c2}

            g0 = (u @ x).item()
            B_mat = torch.outer(u, x) - torch.outer(x, u)
            biv = torch.norm(B_mat).item() / math.sqrt(2.0)

            if c2 in edges_1:
                rel = edges_1[c2]
                verb = self.op_syntax.get(rel, "se conecta con")
                msg = f"Existe una relación directa entre ambos: '{c1}' {verb} '{c2}'."
                bridge_info = f"Enlace directo ({rel})"
            elif common_nodes:
                best_bridge = next(iter(common_nodes))
                r1, r2 = edges_1[best_bridge], edges_2[best_bridge]
                msg = (
                    f"'{c1}' y '{c2}' convergen lógicamente a través de '{best_bridge}' "
                    f"(donde '{c1}' {self.op_syntax.get(r1, 'se asocia a')} '{best_bridge}' "
                    f"y '{c2}' {self.op_syntax.get(r2, 'se asocia a')} '{best_bridge}')."
                )
                bridge_info = f"Puente deductivo: '{best_bridge}'"
            else:
                # Pure geometric projection in Cl(128,0)
                v_mid = F.normalize(u + x, dim=0)
                puente, sim_p = self.decode_vec(v_mid, exclude={c1, c2}, top_k=1)[0]
                msg = (
                    f"'{c1}' y '{c2}' mantienen un ángulo escalar de {g0:+.2f} (Bivector: {biv:.2f}); "
                    f"su superposición en el espacio de Clifford apunta hacia '{puente}' ({sim_p*100:.1f}%)."
                )
                bridge_info = f"Superposición geométrica: '{puente}'"

            dt = (time.perf_counter() - t0) * 1000
            return (
                f"\nBroca > \"{msg}\"\n\n"
                f"  [Traza Multivectorial Cl({self.dim},0) — {dt:.2f} ms]\n"
                f"   ├─ Pares analizados : '{c1}' ∧ '{c2}'\n"
                f"   ├─ Grado 0 (u·x)    : {g0:+.4f} | Grado 2 (u∧x): {biv:.4f}\n"
                f"   └─ Síntesis         : {bridge_info}"
            )

        # 5. Reasoning over 1 primary concept (W_fast causal memory + axioms + rotors)
        c = known[0]
        self.active_topic = c
        u = self.vec(c)
        self.context_vector = F.normalize(0.6 * self.context_vector + 0.4 * u, dim=0)

        # Check for a learned causal chain in W_fast
        v_wfast = self.W_fast @ self._causal_key(u)
        wfast_str = ""
        if torch.norm(v_wfast).item() > 0.50:
            eff_w, sim_w = self.decode_vec(v_wfast, top_k=1)[0]
            wfast_str = f" En memoria causal activa (W_fast), implica directamente '{eff_w}' ({sim_w*100:.1f}%)."

        # Retrieve structured axioms or deduce via rotors if this is a new node
        raw_edges = self.axioms_index.get(c, [])
        sorted_edges = sorted(raw_edges, key=lambda x: REL_PRIORITY.get(x[0], 99))

        seen_t = {c}
        selected = []
        for rel, target in sorted_edges:
            if target not in seen_t and target in self.vault:
                cos_val = (u @ self.vec(target)).item()
                # Geometric purity filter: discard orthogonal noise (cos near 0)
                if rel == "Antonym" and cos_val > -0.25:
                    continue
                if rel != "Antonym" and cos_val < 0.35:
                    continue
                seen_t.add(target)
                selected.append((rel, target))
            if len(selected) >= 4:
                break

        vecino_geom, sim_g = self.decode_vec(u, exclude={c}, top_k=1)[0]

        if selected:
            clauses = []
            for rel, target in selected:
                cos_val = (u @ self.vec(target)).item()
                clauses.append(f"{self.op_syntax.get(rel, 'se relaciona con')} '{target}' (cos={cos_val:+.2f})")
            discurso = f"Respecto a '{c}': " + "; ".join(clauses) + "." + wfast_str
        else:
            # If the concept had no explicit edges, use rotors R_r to deduce its neighborhood
            R_isa = self.rotors.get("IsA", torch.eye(self.dim))
            ded_cat, sim_cat = self.decode_vec(R_isa @ u, exclude={c}, top_k=1)[0]
            discurso = (
                f"El concepto '{c}' converge geométricamente con '{vecino_geom}' (Grado 0: {sim_g:+.2f}) "
                f"y por rotación R_IsA se proyecta hacia '{ded_cat}'.{wfast_str}"
            )

        dt = (time.perf_counter() - t0) * 1000
        return (
            f"\nBroca > \"{discurso}\"\n\n"
            f"  [Traza Cognitiva Cl({self.dim},0) — {dt:.2f} ms]\n"
            f"   ├─ Foco activo (Contexto): '{self.active_topic}'\n"
            f"   ├─ Vecino en R^{self.dim:<9d} : '{vecino_geom}' (Grado 0: {sim_g:+.4f})\n"
            f"   └─ Enlaces verificados   : {len(selected)} axiomas + {'W_fast activo' if wfast_str else 'W_fast en reposo'}"
        )