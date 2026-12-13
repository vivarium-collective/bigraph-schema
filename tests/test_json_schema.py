"""Tests for ``Core.to_json_schema`` — the bigraph-type → JSON Schema projection.

Purely additive: exercises the new ``to_json_schema`` surface only
(``methods/json_schema.py`` + ``Core.to_json_schema``). ``to_json_schema`` lets a
tool layer PROJECT the type system (MCP tool ``inputSchema``, OpenAPI params, form
generators) instead of re-deriving tool contracts by hand.
"""
from bigraph_schema.core import allocate_core


def test_scalars():
    c = allocate_core()
    assert c.to_json_schema("float") == {"type": "number"}
    assert c.to_json_schema("integer") == {"type": "integer"}
    assert c.to_json_schema("string") == {"type": "string"}
    assert c.to_json_schema("boolean") == {"type": "boolean"}


def test_enum_carries_its_values():
    c = allocate_core()
    assert c.to_json_schema("enum[a,b,c]") == {"type": "string", "enum": ["a", "b", "c"]}


def test_range_carries_bounds():
    c = allocate_core()
    assert c.to_json_schema("range[0,10]") == {"type": "number", "minimum": 0.0, "maximum": 10.0}


def test_containers():
    c = allocate_core()
    assert c.to_json_schema("list[float]") == {"type": "array", "items": {"type": "number"}}
    assert c.to_json_schema("set[string]") == {
        "type": "array", "uniqueItems": True, "items": {"type": "string"}}
    assert c.to_json_schema("map[float]") == {
        "type": "object", "additionalProperties": {"type": "number"}}


def test_maybe_is_nullable():
    c = allocate_core()
    assert c.to_json_schema("maybe[float]") == {"anyOf": [{"type": "number"}, {"type": "null"}]}


def test_default_is_carried_through():
    c = allocate_core()
    assert c.to_json_schema({"_type": "float", "_default": 1.5}) == {"type": "number", "default": 1.5}


def test_record_becomes_object_with_properties():
    c = allocate_core()
    js = c.to_json_schema({"rate": "float", "seed": "integer", "label": "string"})
    assert js == {
        "type": "object",
        "properties": {
            "rate": {"type": "number"},
            "seed": {"type": "integer"},
            "label": {"type": "string"},
        },
    }


def test_update_wrappers_are_transparent():
    # overwrite/const/divide change update semantics, not the JSON data shape.
    c = allocate_core()
    assert c.to_json_schema("overwrite[float]") == {"type": "number"}


def test_units_annotated_in_description():
    c = allocate_core()
    js = c.to_json_schema("float[fg]")
    assert js["type"] == "number" and "fg" in js.get("description", "")


def test_nested_record_of_containers():
    # the shape a process config_schema actually takes
    c = allocate_core()
    js = c.to_json_schema({"rates": "map[float]", "mode": "enum[fast,slow]", "n": "integer"})
    assert js["type"] == "object"
    assert js["properties"]["rates"] == {"type": "object", "additionalProperties": {"type": "number"}}
    assert js["properties"]["mode"] == {"type": "string", "enum": ["fast", "slow"]}
    assert js["properties"]["n"] == {"type": "integer"}
