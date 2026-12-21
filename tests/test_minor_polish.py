import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from cgrm_engine import CGRMEngine
from cgrm_mcp_server import create_server, resolve_weights_path
from cgrm_model import CGRMCompleteModel, strip_accents
from cgrm_schema import CGRMError, validate_command


def test_minor1_strip_accents_preserves_enie():
    assert strip_accents("oxígeno") == "oxigeno"
    assert strip_accents("niño") == "niño"
    assert strip_accents("Ñandú") == "Ñandu"

    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(11)
    model.load_brain(
        {
            "dim": 16,
            "vault": {"niño": F.normalize(torch.randn(16, generator=gen), dim=0)},
            "rotors": {},
            "axioms_index": {},
        }
    )
    assert model.resolve_word("niño") == "niño"
    assert model.resolve_word("nino") is None


def test_minor2_inverse_multi_valued_relations_do_not_contradict():
    model = CGRMCompleteModel(dim=16)
    r1 = model.assert_relation_64("liquido", "Inverse_HasProperty", "agua", w=1.0)
    r2 = model.assert_relation_64("liquido", "Inverse_HasProperty", "fuego", w=1.0)
    assert r1["ok"] is True
    assert r2["ok"] is True


def test_minor3_zero_weight_not_inserted_and_dynamic_triples_deduplicated():
    model = CGRMCompleteModel(dim=16)
    r0 = model.assert_relation_64("sol", "Causes", "sombra", w=0.0)
    assert r0["ok"] is True
    assert ("Causes", "sombra") not in model.axioms_index.get("sol", [])

    r1 = model.assert_relation_64("fuego", "Causes", "vapor", w=0.8)
    r2 = model.assert_relation_64("fuego", "Causes", "vapor", w=1.0)
    assert r1["ok"] is True and r2["ok"] is True
    assert len(model.dynamic_triples) == 1
    assert model.dynamic_triples[0] == ("fuego", "Causes", "vapor", 1.0)


def test_minor4_schema_forbids_extra_fields_and_bool_top_k():
    err_extra = validate_command(
        json.dumps({"op": "query", "s": "agua", "r": "?", "o": "?", "limit": 5}),
        known_entities={"agua"},
        known_relations=set(),
    )
    assert isinstance(err_extra, CGRMError)
    assert err_extra.code == "ERR_SYNTAX"

    err_bool_topk = validate_command(
        json.dumps({"op": "query", "s": "agua", "r": "?", "o": "?", "top_k": True}),
        known_entities={"agua"},
        known_relations=set(),
    )
    assert isinstance(err_bool_topk, CGRMError)
    assert err_bool_topk.code == "ERR_SYNTAX"


def test_minor5_cached_vault_matrix_64_and_relations():
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(22)
    model.load_brain(
        {
            "dim": 16,
            "vault": {f"c_{i}": F.normalize(torch.randn(16, generator=gen), dim=0) for i in range(100)},
            "rotors": {},
            "axioms_index": {"c_0": [("CustomRel", "c_1")]},
        }
    )
    rels1 = model.known_relations()
    assert "CustomRel" in rels1
    assert model._known_relations_cache is not None

    model._decode_vec_64(model.vault["c_0"], exclude={"c_0"}, top_k=2)
    assert model._vault_matrix_64 is not None
    assert model._vault_key_to_idx["c_0"] == 0


def test_minor6_empty_env_weights_path_and_w_fast_zeroed_on_load(monkeypatch):
    monkeypatch.setenv("CGRM_WEIGHTS_PATH", "")
    assert resolve_weights_path() is None

    monkeypatch.delenv("CGRM_WEIGHTS_PATH", raising=False)
    default_p = resolve_weights_path()
    assert default_p is not None and default_p.name == "cgrm_brain_weights.pt"

    model = CGRMCompleteModel(dim=16)
    model.W_fast.fill_(3.0)
    model.load_brain({"dim": 16, "vault": {}, "rotors": {}, "axioms_index": {}})
    assert model.W_fast.norm().item() == 0.0
