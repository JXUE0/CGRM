import torch
import torch.nn.functional as F

from cgrm.engine import CGRMEngine
from cgrm.model import CGRMCompleteModel


def _make_base_model() -> CGRMCompleteModel:
    model = CGRMCompleteModel(dim=16)
    gen = torch.Generator().manual_seed(77)
    vault = {
        w: F.normalize(torch.randn(16, generator=gen), dim=0)
        for w in ("agua", "líquido", "sólido", "calor", "frío")
    }
    axioms = {
        "agua": [("HasProperty", "líquido")],
        "líquido": [("Antonym", "sólido")],
        "sólido": [("Antonym", "líquido")],
        "calor": [("Antonym", "frío")],
        "frío": [("Antonym", "calor")],
    }
    model.load_brain({"dim": 16, "vault": vault, "rotors": {}, "axioms_index": axioms})
    return model


def test_base_antonym_conflict_blocks_water_is_solid():
    model = _make_base_model()
    res = model.assert_relation_64("agua", "HasProperty", "sólido", w=1.0)
    assert res["ok"] is False
    assert res["code"] == "ERR_CONTRADICTION"
    assert "líquido" in res["message"]
    assert ("HasProperty", "sólido") not in model.axioms_index.get("agua", [])


def test_direct_antonym_conflict_blocks_positive_assertion():
    model = _make_base_model()
    res = model.assert_relation_64("calor", "SimilarTo", "frío", w=1.0)
    assert res["ok"] is False
    assert res["code"] == "ERR_CONTRADICTION"
    assert ("SimilarTo", "frío") not in model.axioms_index.get("calor", [])
