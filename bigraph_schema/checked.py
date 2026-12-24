"""Opt-in, fail-closed construction on the native assembly primitives.

MVP: named dict schemas; serializable values; deterministic, selected
reaction assignments. No claim of full Milner equivalence or general
fresh-edge/alpha-conversion. Legacy assembly entry points stay intact.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, is_dataclass, dataclass
from hashlib import sha256
import json
import numpy as np

from bigraph_schema.assembly import (
    compose, tensor, fill_sites, collect_sites, interfaces, find_matches,
    instantiate, _remap_keys, _get_at_path, _set_at_path, Site, LinkVar, Absent,
)
from bigraph_schema.schema import Interface
from bigraph_schema.compile import dissolve_scaffolding, leftover_abstract_types


class ConstructionError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def _encode(value):
    # Preserve mapping order: native positional composition uses root order.
    # The digest is exact source identity, not alpha-equivalence.
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("construction keys must be strings")
        return ["mapping", [[k, _encode(v)] for k, v in value.items()]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [_encode(v) for v in value]]
    if is_dataclass(value) and not isinstance(value, type):
        return ["record", type(value).__module__ + "." + type(value).__qualname__,
                [[f.name, _encode(getattr(value, f.name))] for f in fields(value)]]
    if isinstance(value, np.dtype):
        return ["dtype", value.str]
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, np.ndarray):
        return ["array", value.dtype.str, list(value.shape), _encode(value.tolist())]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported exact construction value: {type(value).__name__}")


def document_digest(value):
    payload = json.dumps(["native-construction/v1", _encode(value)],
                         ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return "sha256:" + sha256(payload.encode()).hexdigest()


def checked_compose(outer, inner, core=None):
    """Defined only if both named faces match (including identity)."""
    if isinstance(outer, Interface):
        if outer != interfaces(inner, strict=True)[1]:
            raise ConstructionError("FACE_MISMATCH", "left identity does not match outer face")
        return deepcopy(inner)
    if isinstance(inner, Interface):
        if inner != interfaces(outer, strict=True)[0]:
            raise ConstructionError("FACE_MISMATCH", "right identity does not match inner face")
        return deepcopy(outer)
    a, _ = interfaces(outer, strict=True)
    _, b = interfaces(inner, strict=True)
    if len(a._places) != len(b._places) or set(a._names) != set(b._names):
        raise ConstructionError("FACE_MISMATCH", "mediating place arity and names must agree")
    try:
        for name in a._names:
            consumer = _get_at_path(outer, a._names[name])._inputs[name]
            producer = _get_at_path(inner, b._names[name])._outputs[name]
            if core is None:
                equal = consumer == producer
            else:
                equal = core.render(core.access(consumer), defaults=False) == core.render(core.access(producer), defaults=False)
            if not equal:
                raise ConstructionError("LINK_TYPE_MISMATCH", name)
        result = compose(outer, inner, core=core)
        interfaces(result, strict=True)
        return result
    except (ValueError, KeyError, NotImplementedError) as exc:
        raise ConstructionError("COMPOSE_REJECTED", str(exc)) from exc


def checked_tensor(left, right):
    """Disjoint roots, metadata keys and visible link names; no implicit renames."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ConstructionError("UNSUPPORTED", "tensor requires named dict operands")
    if set(left) & set(right):
        raise ConstructionError("SUPPORT_COLLISION", str(set(left) & set(right)))
    a, b = interfaces(left, strict=True), interfaces(right, strict=True)
    for f, g in zip(a, b):
        if set(f._names) & set(g._names):
            raise ConstructionError("NAME_COLLISION", str(set(f._names) & set(g._names)))
    return deepcopy(tensor(left, right))


def checked_fill(core, body, bindings, *, require_ground=True):
    """Native sorted fill with explicit closedness and alias checks.

    Sorted process sites use the existing native admission machinery, which
    may materialize a trusted edge to inspect its face. For side-effect-free
    compilation use the strict registry declaration path in viva-compiler.
    """
    sites = collect_sites(body)
    seen = set()
    for name in bindings:
        if name not in sites:
            raise ConstructionError("UNKNOWN_SITE", name)
        path, _ = sites[name]
        if path in seen:
            raise ConstructionError("DUPLICATE_BINDING", "/".join(path))
        seen.add(path)
    try:
        result = fill_sites(core, body, bindings)
    except (ValueError, KeyError) as exc:
        raise ConstructionError("FILL_REJECTED", str(exc)) from exc
    open_paths = [path for path, _ in interfaces(result, strict=True)[0]._places]
    if require_ground and open_paths:
        raise ConstructionError("OPEN_SITES", repr(open_paths))
    return result


@dataclass(frozen=True)
class Selection:
    source: str
    rule: str
    path: tuple
    key_map: tuple
    bindings: str


def selections(state, rule, *, control_status=None):
    """All distinct native assignments, tied to an exact source and rule."""
    source, rule_id = document_digest(state), document_digest(rule)
    found = {}
    try:
        matches = find_matches(state, rule.redex, control_status, all_assignments=True, max_attempts=100_000)
    except ValueError as exc:
        if "MATCH_BUDGET_EXHAUSTED" in str(exc):
            raise ConstructionError("MATCH_BUDGET_EXHAUSTED", rule.label) from exc
        raise
    for match in matches:
        # Exclude enumeration-only duplicates (e.g. identical padding keys).
        selection = Selection(source, rule_id, match.path,
                              tuple(sorted(match.key_map.items())),
                              document_digest(match.bindings))
        found[selection] = match
    return found


def _fresh_vars(value):
    if isinstance(value, LinkVar):
        yield value.name
    elif isinstance(value, dict):
        for item in value.values():
            yield from _fresh_vars(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _fresh_vars(item)


def checked_fire(state, rule, selection=None, *, control_status=None):
    """Apply one selected native redex; reject ambiguity and stale selections."""
    found = selections(state, rule, control_status=control_status)
    if selection is None:
        if not found:
            raise ConstructionError("NO_MATCH", rule.label)
        if len(found) != 1:
            raise ConstructionError("AMBIGUOUS_MATCH", f"{rule.label}: {len(found)} assignments")
        selection = next(iter(found))
    if selection not in found:
        raise ConstructionError("STALE_SELECTION", rule.label)
    match = found[selection]
    unbound = set(_fresh_vars(rule.reactum)) - set(match.bindings.get("__edges__", {}))
    if unbound:
        raise ConstructionError("FRESH_EDGE_UNSUPPORTED", repr(unbound))
    # Native instantiation and naming, but do not consume frame siblings.
    replacement = _remap_keys(instantiate(rule.reactum, deepcopy(match.bindings),
                                          rule.instantiation),
                              {k: v for k, v in match.key_map.items() if v is not None})
    parent = _get_at_path(state, match.path)
    consumed = {match.key_map[k] for k, v in rule.redex.items()
                if not k.startswith("_") and not isinstance(v, Absent)
                and k in match.key_map and match.key_map[k] is not None}
    if set(replacement) & (set(parent) - consumed - {"_type", "_control"}):
        raise ConstructionError("FRAME_COLLISION", repr(set(replacement) & (set(parent) - consumed)))
    # A rest site may capture surplus siblings; native instantiation merges
    # them, so strict MVP conservatively rejects overlap with the frame.
    result = deepcopy(state)
    context = _get_at_path(result, match.path)
    for key in consumed:
        context.pop(key)
    context.update(replacement)
    if not match.path:
        result = context
    else:
        _set_at_path(result, match.path, context)
    return result, selection


def checked_normal_form(state, rules, *, abstract_types=(), max_steps=100):
    """Ordered rule list, unique match per pass; trace every actual firing.

    Multiple independent matches require callers to select explicitly first.
    """
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise ConstructionError("BAD_BUDGET", str(max_steps))
    current = deepcopy(state)
    events = []
    for step in range(max_steps + 1):
        for rule in rules:
            found = selections(current, rule)
            if found:
                if step == max_steps:
                    raise ConstructionError("BUDGET_EXHAUSTED", str(max_steps))
                before = document_digest(current)
                current, selection = checked_fire(current, rule)
                events.append({"rule": rule.label, "path": list(selection.path),
                               "key_map": dict(selection.key_map), "before": before,
                               "after": document_digest(current)})
                break
        else:
            result = dissolve_scaffolding(current, set(abstract_types))
            pending = leftover_abstract_types(result, set(abstract_types))
            if pending:
                raise ConstructionError("ABSTRACT_REMAINS", repr(sorted(pending)))
            if document_digest(result) != document_digest(current):
                events.append({"rule": "dissolve_scaffolding", "path": [], "key_map": {},
                               "before": document_digest(current), "after": document_digest(result)})
            return result, events
    raise AssertionError("unreachable")
