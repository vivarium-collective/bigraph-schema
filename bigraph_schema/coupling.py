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

#: The explicit boolean-combine modes. When a producer and a store BOTH declare
#: one of these and they differ, the store combines the update differently than
#: the producer declared — a shift (Phase 2). A plain producer (mode ``replace``/
#: ``add``) into a combine store is NOT this case: it declared no combination, so
#: a legitimate aggregation (e.g. a boolean OR-ing into a shared flag) is not
#: flagged.
_COMBINE_MODES = ('or', 'and', 'xor')


@dataclass(frozen=True)
class Coupling:
    """How ``apply`` treats a schema's updates, as plain data.

    ``update_mode`` is one of :data:`UPDATE_MODES`, or ``None`` when the type has
    no single answer (``union`` of variants, ``any``, custom nodes). ``dimension``
    is the declared ``_units`` string, or ``None`` when none is declared.
    ``states_own_rule`` is ``True`` for a self-asserting wrapper (``overwrite``,
    ``const``, ``quote``): the engine applies such a port's own rule whatever the
    store does, so it is never a shift. It is an independent *class* fact, not a
    function of ``update_mode`` — ``string``/``path``/``boolean`` also have mode
    ``replace`` but are **not** self-asserting.
    """

    update_mode: Optional[str]
    dimension: Optional[str]
    states_own_rule: bool = False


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
    """The coupling descriptor of a schema: its update mode, its dimension, and
    whether it is a self-asserting wrapper."""
    return Coupling(
        update_mode=_update_mode(schema),
        dimension=(getattr(schema, '_units', '') or None),
        states_own_rule=isinstance(_unwrap(schema), (Overwrite, Const, Quote)))


#: Human phrasing of each update mode, for a shift's reason. Mirrors
#: ``process_bigraph.wire_check._DESCRIBE``.
_DESCRIBE = {
    'add': 'updates that are added',
    'append': 'updates that are appended',
    'union': 'updates that are merged into a set',
    'merge': 'updates that are merged key by key',
    'or': 'updates that are combined with "or"',
    'and': 'updates that are combined with "and"',
    'xor': 'updates that are combined with "xor"',
    'replace': 'replaces its value with each update',
    'keep': 'is constant and ignores updates',
}


@dataclass(frozen=True)
class CoupleResult:
    """Whether a producer's updates survive a store's apply unchanged.

    ``reason`` names the producer's declared mode and the store's applied mode
    when they do not couple, and is ``None`` when ``ok``.
    """

    ok: bool
    reason: Optional[str]


def _units_incompatible(producer_units: str, store_units: str) -> bool:
    """True iff both unit strings are declared and pint cannot convert between
    them (a ``DimensionalityError`` — e.g. mass vs amount).

    An unknown / unparseable unit string is NOT judged incompatible: that is a
    separate concern (``bad_units`` in the face audit), and core treats it as a
    benign 1.0 passthrough, so the coupling axis must not re-flag it here.
    """
    try:
        from bigraph_schema.units import units as _ureg
        from pint import DimensionalityError
    except Exception:
        return False
    try:
        (1.0 * _ureg(producer_units)).to(_ureg(store_units))
        return False  # convertible — core converts on the wire, not a shift
    except DimensionalityError:
        return True
    except Exception:
        return False  # unparseable etc. — not the dimension axis's judgment


def _dimension_shift(producer_units, store_units) -> Optional[str]:
    """The dimension (units) verdict for one level, or ``None`` when compatible.

    Flags the two cases core passes silently as scale 1.0: exactly one side
    declares units (passthrough), and both declare dimensionally-incompatible
    units. Compatible units are converted by core and never flagged.

    ``dimensionless`` on either side is core's intentional unitless passthrough
    (``_compute_unit_scale`` short-circuits it to 1.0 and never raises), so it is
    never a shift — flagging it would disagree with core and with 3b.
    """
    if producer_units == 'dimensionless' or store_units == 'dimensionless':
        return None
    if bool(producer_units) != bool(store_units):
        declared = producer_units or store_units
        return (f'one side declares units ({declared}) and the other declares '
                f'none, so the value passes through unconverted')
    if producer_units and store_units and producer_units != store_units \
            and _units_incompatible(producer_units, store_units):
        return (f'the producer declares units {producer_units} but the store '
                f'declares {store_units}, which are dimensionally incompatible')
    return None


def couples(producer: Coupling, store: Coupling) -> CoupleResult:
    """Decide, at one level, whether ``producer``'s updates survive ``store``'s
    apply unchanged — the per-level decision ``wire_check.iter_shifts`` makes.

    A producer that states its own rule (a self-asserting wrapper — ``overwrite``,
    ``const``, ``quote``) is honoured by the engine and never flagged; this is a
    class fact (``states_own_rule``), not its ``update_mode`` — a plain ``string``
    or ``boolean`` has mode ``replace`` yet is not self-asserting.

    Two axes are judged. **Update mode** (judged only when both modes are known):
    a shift is a store that *replaces*/*keeps* an update the producer declares
    otherwise (Phase 1), or a store that *combines* it differently via a differing
    ``or``/``and``/``xor`` mode (Phase 2). **Dimension (units)** (always judged):
    a shift is one-sided declared units or both-declared-but-incompatible units —
    the cases core passes silently as 1.0; compatible units it converts and are
    never flagged (Phase 3).
    """
    if producer.states_own_rule:
        return CoupleResult(ok=True, reason=None)
    # update-mode axis — judged only when both modes are known
    if producer.update_mode is not None and store.update_mode is not None:
        if store.update_mode in ('replace', 'keep') and store.update_mode != producer.update_mode:
            reason = (
                f'the producer declares {producer.update_mode} '
                f'({_DESCRIBE.get(producer.update_mode, producer.update_mode)}) '
                f'but the store {_DESCRIBE.get(store.update_mode, store.update_mode)}')
            return CoupleResult(ok=False, reason=reason)
        # Phase 2: both sides are explicit boolean-combine modes that differ — the
        # store combines the update differently than the producer declared.
        if producer.update_mode in _COMBINE_MODES and store.update_mode in _COMBINE_MODES \
                and producer.update_mode != store.update_mode:
            reason = (
                f'the producer declares {producer.update_mode} '
                f'({_DESCRIBE.get(producer.update_mode, producer.update_mode)}) '
                f'but the store {_DESCRIBE.get(store.update_mode, store.update_mode)}')
            return CoupleResult(ok=False, reason=reason)
    # Phase 3: dimension (units) axis — judged independent of update mode.
    dimension_reason = _dimension_shift(producer.dimension, store.dimension)
    if dimension_reason is not None:
        return CoupleResult(ok=False, reason=dimension_reason)
    return CoupleResult(ok=True, reason=None)
