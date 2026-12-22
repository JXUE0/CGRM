import torch
import torch.nn.functional as F

from cgrm.model import CGRMCompleteModel


def _make_seeded_model(dim: int = 32) -> CGRMCompleteModel:
    model = CGRMCompleteModel(dim=dim)
    gen = torch.Generator().manual_seed(123)
    vault = {
        word: F.normalize(torch.randn(dim, generator=gen), dim=0)
        for word in ("agua", "fuego", "vapor", "hielo", "oxígeno", "perro", "fiel", "peludo")
    }
    model.load_brain({"dim": dim, "vault": vault, "rotors": {}, "axioms_index": {}})
    return model


def test_force_vec_resolves_accents_without_duplicate():
    model = _make_seeded_model()
    orig = model.vault["oxígeno"].clone()
    v = model.force_vec("oxigeno")
    assert torch.allclose(v, orig)
    assert "oxigeno" not in model.vault
    assert "oxigeno" not in model._session_vault_keys


def test_sherman_morrison_exact_multi_fact_recall():
    model = _make_seeded_model(dim=32)
    pairs = [
        ("causa_1", "efecto_1"),
        ("causa_2", "efecto_2"),
        ("causa_3", "efecto_3"),
        ("causa_4", "efecto_4"),
        ("causa_5", "efecto_5"),
    ]
    for s, o in pairs:
        res = model.assert_relation_64(s, "Causes", o, w=1.0)
        assert res["ok"] is True

    assert model.W_fast_64.dtype == torch.float64
    assert model.P_inv_64.dtype == torch.float64

    for s, expected_o in pairs:
        recalled = model.recall_64(s, "Causes", top_k=1)
        assert len(recalled) == 1
        word, sim = recalled[0]
        assert word == expected_o
        assert sim > 0.95


def test_contradiction_blocked_for_causes_allowed_for_has_property():
    model = _make_seeded_model(dim=32)
    r1 = model.assert_relation_64("fuego", "Causes", "vapor", w=1.0)
    assert r1["ok"] is True
    r2 = model.assert_relation_64("fuego", "Causes", "hielo", w=1.0)
    assert r2["ok"] is False
    assert r2["code"] == "ERR_CONTRADICTION"
    assert "vapor" in r2["message"]

    p1 = model.assert_relation_64("perro", "HasProperty", "fiel", w=1.0)
    p2 = model.assert_relation_64("perro", "HasProperty", "peludo", w=1.0)
    assert p1["ok"] is True
    assert p2["ok"] is True
    props = [obj for rel, obj in model.axioms_index.get("perro", []) if rel == "HasProperty"]
    assert "fiel" in props and "peludo" in props


def test_scalar_store_overwrite():
    model = _make_seeded_model(dim=16)
    r1 = model.assert_scalar("velocidad", "value", 10.0)
    r2 = model.assert_scalar("velocidad", "value", 25.5)
    assert r1["ok"] is True
    assert r2["ok"] is True
    assert model.scalar_store["velocidad"] == ("value", 25.5)


def test_clear_dynamic_memory_restores_baseline():
    model = _make_seeded_model(dim=16)
    assert "agua" in model.vault
    model.assert_relation_64("criptonita", "Causes", "debilidad", w=1.0)
    model.assert_scalar("masa", "value", 42.0)

    assert "criptonita" in model.vault
    assert "masa" in model.scalar_store
    assert model.W_fast_64.norm().item() > 0.0

    model.clear_dynamic_memory()

    assert "agua" in model.vault
    assert "criptonita" not in model.vault
    assert "debilidad" not in model.vault
    assert "criptonita" not in model.axioms_index
    assert model.scalar_store == {}
    assert model.W_fast_64.norm().item() == 0.0


def test_load_brain_backwards_compatible():
    model = CGRMCompleteModel(dim=128)
    gen = torch.Generator().manual_seed(7)
    ckpt = {
        "dim": 16,
        "vault": {"sol": F.normalize(torch.randn(16, generator=gen), dim=0)},
        "rotors": {},
        "axioms_index": {"sol": [("HasProperty", "caliente")]},
    }
    model.load_brain(ckpt)
    assert model.dim == 16
    assert model.W_fast_64.shape == (16, 16)
    assert model.W_fast_64.dtype == torch.float64
    assert model.P_inv_64.shape == (16, 16)
    assert model.P_inv_64.dtype == torch.float64
    assert "HasProperty" in model.known_relations()
