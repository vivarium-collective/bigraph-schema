"""Render a bigraph-schema type as a standard JSON Schema fragment.

The projection-flavoured sibling of ``render`` (``methods/serialize.py``). Where
``render`` emits bigraph-schema's OWN encoding (``'float'``, ``{'_type': 'map', …}``),
``to_json_schema`` emits a standard JSON Schema that an external, non-bigraph
consumer can use directly: an MCP tool ``inputSchema``, an OpenAPI parameter, a
form generator, a validator.

It is a PROJECTION, deliberately lossy — JSON Schema cannot express bigraph's
update semantics (the ``overwrite`` / ``divide`` / ``const`` wrappers are
transparent here), its units or dtypes, or recursive trees, so those degrade to
the nearest JSON-expressible shape. The leaves a composite's config and a
process's ports actually use — scalars, enums, maps, lists, tuples, unions,
records, and optionals — translate faithfully, so a tool layer can project the
type system instead of re-deriving it by hand.

Call it through :meth:`bigraph_schema.core.Core.to_json_schema` (which
``access``-es the input first); the dispatched functions here expect an
already-compiled ``Node`` (or a record ``dict`` of them).
"""
from plum import dispatch

from bigraph_schema.schema import (
    Array,
    Boolean,
    Empty,
    Enum,
    Float,
    Integer,
    List,
    Map,
    Maybe,
    Node,
    Number,
    Range,
    Set,
    String,
    Tree,
    Tuple,
    Union,
    Wrap,
)


def _attach_default(node, result):
    """Carry the node's ``_default`` onto the JSON Schema as ``default`` when it is
    JSON-safe. Leaves non-serializable defaults (numpy arrays, objects) off."""
    if not isinstance(result, dict) or "default" in result:
        return result
    default = getattr(node, "_default", None)
    if default is None:
        return result
    if isinstance(default, (bool, int, float, str)):
        return {**result, "default": default}
    if isinstance(default, (list, tuple)):
        return {**result, "default": list(default)}
    if isinstance(default, dict):
        return {**result, "default": default}
    return result


def _number(node, out):
    """Annotate a numeric JSON Schema with its declared unit, then attach default."""
    units = getattr(node, "_units", "")
    if units:
        out = {**out, "description": f"unit: {units}"}
    return _attach_default(node, out)


@dispatch
def to_json_schema(schema: Node) -> dict:
    """Fallback — a kind with no JSON Schema analog becomes an unconstrained value."""
    return _attach_default(schema, {})


@dispatch
def to_json_schema(schema: Empty) -> dict:
    return {}


@dispatch
def to_json_schema(schema: dict) -> dict:
    """A record (named fields) → a JSON object with those properties. A compiled
    record is a plain ``dict`` whose values are already ``Node``s; ``_``-prefixed
    schema-metadata keys are skipped."""
    properties = {
        key: to_json_schema(value)
        for key, value in schema.items()
        if not (isinstance(key, str) and key.startswith("_"))
    }
    return {"type": "object", "properties": properties}


@dispatch
def to_json_schema(schema: Boolean) -> dict:
    return _attach_default(schema, {"type": "boolean"})


@dispatch
def to_json_schema(schema: Integer) -> dict:
    return _number(schema, {"type": "integer"})


@dispatch
def to_json_schema(schema: Float) -> dict:
    # Float and its subclasses (Complex / Delta / Nonnegative) → a JSON number.
    return _number(schema, {"type": "number"})


@dispatch
def to_json_schema(schema: Number) -> dict:
    return _number(schema, {"type": "number"})


@dispatch
def to_json_schema(schema: Range) -> dict:
    out = {"type": "number"}
    if schema._min != float("-inf"):
        out["minimum"] = schema._min
    if schema._max != float("inf"):
        out["maximum"] = schema._max
    return _number(schema, out)


@dispatch
def to_json_schema(schema: String) -> dict:
    return _attach_default(schema, {"type": "string"})


@dispatch
def to_json_schema(schema: Enum) -> dict:
    return _attach_default(schema, {"type": "string", "enum": list(schema._values)})


@dispatch
def to_json_schema(schema: List) -> dict:
    # List, and its subclass Path, share ``_element``.
    return _attach_default(schema, {"type": "array", "items": to_json_schema(schema._element)})


@dispatch
def to_json_schema(schema: Set) -> dict:
    return _attach_default(
        schema, {"type": "array", "uniqueItems": True, "items": to_json_schema(schema._element)}
    )


@dispatch
def to_json_schema(schema: Map) -> dict:
    return _attach_default(
        schema, {"type": "object", "additionalProperties": to_json_schema(schema._value)}
    )


@dispatch
def to_json_schema(schema: Tree) -> dict:
    # A recursive leaf-or-subtree mapping; JSON Schema can't express the recursion
    # cleanly, so approximate as an open object.
    return _attach_default(schema, {"type": "object"})


@dispatch
def to_json_schema(schema: Array) -> dict:
    # A numeric n-d array — a JSON consumer sees it as an array of numbers.
    return _attach_default(schema, {"type": "array", "items": {"type": "number"}})


@dispatch
def to_json_schema(schema: Tuple) -> dict:
    return _attach_default(
        schema, {"type": "array", "prefixItems": [to_json_schema(value) for value in schema._values]}
    )


@dispatch
def to_json_schema(schema: Union) -> dict:
    return _attach_default(schema, {"anyOf": [to_json_schema(option) for option in schema._options]})


@dispatch
def to_json_schema(schema: Maybe) -> dict:
    # Optional: the inner type, or null.
    return {"anyOf": [to_json_schema(schema._value), {"type": "null"}]}


@dispatch
def to_json_schema(schema: Wrap) -> dict:
    # overwrite / const / divide / lineage wrappers change update semantics, not the
    # data shape — transparent to JSON Schema.
    return to_json_schema(schema._value)
