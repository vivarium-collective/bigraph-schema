"""The coupling kernel: a schema's apply-semantics as a plain-data descriptor.

A store has one type, shared by every port wired to it; ``apply`` reinterprets
each producer's update through that one type. ``coupling_of`` reads a schema's
*coupling* — how ``apply`` treats an update (the update mode) and the unit it
carries (the dimension) — into a small, closed, plain-data :class:`Coupling`.
``couples`` (see below) then decides, over two such descriptors, whether a
producer's updates survive a store's apply unchanged.

This is the public, type-system-owned home of the classification that
process-bigraph's ``wire_check.update_rule`` drives today against
bigraph-schema internals; the detector consumes it through this API instead of
``isinstance`` against private classes.

Design of record: ``docs/superpowers/specs/2026-12-27-coupling-contract-design.md``.
"""

from dataclasses import dataclass
from typing import Any, Optional

from bigraph_schema.schema import (
    And, Array, Boolean, Const, List, Map, Number, Or, Overwrite,
    Path, Quote, Set, String, Tree, Wrap, Xor)


#: The update modes ``coupling_of`` can name; ``None`` means "no single answer".
UPDATE_MODES = frozenset(
    {'add', 'replace', 'keep', 'or', 'and', 'xor', 'append', 'union', 'merge'})


@dataclass(frozen=True)
class Coupling:
    """How ``apply`` treats a schema's updates, as plain data.

    ``update_mode`` is one of :data:`UPDATE_MODES`, or ``None`` when the type has
    no single answer (``union`` of variants, ``any``, custom nodes). ``dimension``
    is the declared ``_units`` string, or ``None`` when none is declared.
    """

    update_mode: Optional[str]
    dimension: Optional[str]


def _unwrap(schema: Any) -> Any:
    """Strip wrappers whose ``apply`` defers to the wrapped type (``maybe``, the
    ``divide_*`` family), keeping the ones that change it (``overwrite``,
    ``const``, ``quote``)."""
    while isinstance(schema, Wrap) and not isinstance(schema, (Overwrite, Const, Quote)):
        schema = schema._value
    return schema


def _update_mode(schema: Any) -> Optional[str]:
    """How ``apply`` treats an update for ``schema``, or ``None`` when the type
    has no single answer. Mirrors ``process_bigraph.wire_check.update_rule``."""
    schema = _unwrap(schema)
    if isinstance(schema, (Overwrite, Quote, String, Path)):
        return 'replace'
    if isinstance(schema, Const):
        return 'keep'
    for bool_type, mode in ((Or, 'or'), (And, 'and'), (Xor, 'xor'), (Boolean, 'replace')):
        if isinstance(schema, bool_type):
            return mode
    if isinstance(schema, (Number, Array)):
        return 'add'
    if isinstance(schema, List):
        return 'append'
    if isinstance(schema, Set):
        return 'union'
    if isinstance(schema, (Map, Tree, dict)):
        return 'merge'
    return None


def coupling_of(schema: Any) -> Coupling:
    """The coupling descriptor of a schema: its update mode and its dimension."""
    return Coupling(
        update_mode=_update_mode(schema),
        dimension=(getattr(schema, '_units', '') or None))
