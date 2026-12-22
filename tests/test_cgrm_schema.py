import json
from pathlib import Path

from cgrm.schema import (
    AssertCmd,
    CGRMError,
    EvalCmd,
    QueryCmd,
    StateCmd,
    get_command_json_schema,
    validate_command,
)


def test_valid_assert_entity_and_spanish():
    raw = json.dumps(
        {
            "op": "assert",
            "s": "  oxígeno  ",
            "r": "Causes",
            "o": "lenguaje de programación",
            "w": 0.9,
        }
    )
    res = validate_command(raw, known_entities=set(), known_relations={"Causes"})
    assert isinstance(res, AssertCmd)
    assert res.s == "oxígeno"
    assert res.o == "lenguaje de programación"
    assert res.w == 0.9


def test_valid_assert_scalar():
    raw = json.dumps({"op": "assert", "s": "velocidad", "r": "value", "o": 9.81})
    res = validate_command(raw, known_entities=set(), known_relations=set())
    assert isinstance(res, AssertCmd)
    assert res.s == "velocidad"
    assert res.o == 9.81
    assert isinstance(res.o, float)


def test_assert_rejects_boolean_as_o():
    raw = json.dumps({"op": "assert", "s": "flag", "r": "value", "o": True})
    res = validate_command(raw, known_entities=set(), known_relations=set())
    assert isinstance(res, CGRMError)
    assert res.code == "ERR_SYNTAX"


def test_query_wildcard_rules():
    entities = {"agua", "vapor"}
    rels = {"Causes"}

    ok1 = validate_command(
        json.dumps({"op": "query", "s": "agua", "r": "Causes", "o": "?"}),
        known_entities=entities,
        known_relations=rels,
    )
    assert isinstance(ok1, QueryCmd)

    ok2 = validate_command(
        json.dumps({"op": "query", "s": "agua", "r": "?", "o": "?"}),
        known_entities=entities,
        known_relations=rels,
    )
    assert isinstance(ok2, QueryCmd)

    err0 = validate_command(
        json.dumps({"op": "query", "s": "agua", "r": "Causes", "o": "vapor"}),
        known_entities=entities,
        known_relations=rels,
    )
    assert isinstance(err0, CGRMError)
    assert err0.code == "ERR_DOMAIN"

    err3 = validate_command(
        json.dumps({"op": "query", "s": "?", "r": "?", "o": "?"}),
        known_entities=entities,
        known_relations=rels,
    )
    assert isinstance(err3, CGRMError)
    assert err3.code == "ERR_DOMAIN"
    assert "list_entities" in (err3.hint or "")


def test_query_unknown_entity_and_relation_hints():
    res = validate_command(
        json.dumps({"op": "query", "s": "vel", "r": "Causes", "o": "?"}),
        known_entities={"velocidad", "v_0"},
        known_relations={"Causes", "IsA"},
    )
    assert isinstance(res, CGRMError)
    assert res.code == "ERR_UNKNOWN_ENTITY"
    assert "velocidad" in (res.hint or "")

    res_rel = validate_command(
        json.dumps({"op": "query", "s": "velocidad", "r": "Causess", "o": "?"}),
        known_entities={"velocidad"},
        known_relations={"Causes", "IsA"},
    )
    assert isinstance(res_rel, CGRMError)
    assert res_rel.code == "ERR_UNKNOWN_ENTITY"
    assert "Causes" in (res_rel.hint or "")


def test_query_accent_insensitive_resolver():
    resolver = lambda w: "oxígeno" if w.lower() in {"oxigeno", "oxígeno"} else None
    res = validate_command(
        json.dumps({"op": "query", "s": "oxigeno", "r": "?", "o": "?"}),
        known_entities={"oxígeno"},
        known_relations={"Causes"},
        resolver=resolver,
    )
    assert isinstance(res, QueryCmd)


def test_eval_vars_checked_against_entities_and_scalars():
    expr = {
        "op": "eval",
        "expr": {
            "t": "bin",
            "op": "mul",
            "a": {"t": "var", "name": "velocidad"},
            "b": {"t": "num", "v": 2.0},
        },
    }
    res_ok = validate_command(
        json.dumps(expr),
        known_entities=set(),
        known_relations=set(),
        scalar_vars={"velocidad"},
    )
    assert isinstance(res_ok, EvalCmd)

    res_err = validate_command(
        json.dumps(expr),
        known_entities={"volumen"},
        known_relations=set(),
        scalar_vars=set(),
    )
    assert isinstance(res_err, CGRMError)
    assert res_err.code == "ERR_UNKNOWN_ENTITY"


def test_state_and_invalid_json_and_op():
    res_state = validate_command(
        json.dumps({"op": "state", "action": "stats"}),
        known_entities=set(),
        known_relations=set(),
    )
    assert isinstance(res_state, StateCmd)

    res_bad = validate_command("{not json", known_entities=set(), known_relations=set())
    assert isinstance(res_bad, CGRMError)
    assert res_bad.code == "ERR_SYNTAX"
    assert res_bad.to_llm_str().startswith("ERR_SYNTAX:")

    res_bad_op = validate_command(
        json.dumps({"op": "delete", "s": "a"}),
        known_entities=set(),
        known_relations=set(),
    )
    assert isinstance(res_bad_op, CGRMError)
    assert res_bad_op.code == "ERR_SYNTAX"

    schema = get_command_json_schema()
    assert isinstance(schema, dict)


def test_gbnf_exists_and_mirrors_ops():
    gbnf_path = Path(__file__).resolve().parent.parent / "src" / "cgrm" / "cgrm.gbnf"
    assert gbnf_path.exists()
    text = gbnf_path.read_text(encoding="utf-8")
    for token in (
        "assert-cmd",
        "query-cmd",
        "eval-cmd",
        "state-cmd",
        r'\"neg\"',
        r'\"not\"',
        r'\"abs\"',
        r'\"inv\"',
        r'\"rev\"',
        r'\"add\"',
        r'\"sub\"',
        r'\"mul\"',
        r'\"div\"',
        r'\"pow\"',
        r'\"geo\"',
        r'\"wedge\"',
        r'\"dot\"',
        r'\"and\"',
        r'\"or\"',
        r'\"eq\"',
        r'\"lt\"',
        r'\"gt\"',
    ):
        assert token in text
