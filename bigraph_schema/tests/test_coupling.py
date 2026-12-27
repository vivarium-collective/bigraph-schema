"""Tests for the coupling kernel: coupling_of(schema) and couples(producer, store).

These pin the Phase-1 behaviour of the coupling axis to process-bigraph #319's
per-level update-rule decision (spec:
docs/superpowers/specs/2026-12-27-coupling-contract-design.md).
"""

import pytest

from bigraph_schema import allocate_core


@pytest.fixture
def core():
    return allocate_core()


# ---------------------------------------------------------------------------
# Task 1: coupling_of(schema) -> Coupling
# ---------------------------------------------------------------------------

def test_coupling_of_update_mode(core):
    """update_mode mirrors what wire_check.update_rule encodes today."""
    from bigraph_schema.coupling import coupling_of

    assert coupling_of(core.access('float')).update_mode == 'add'
    assert coupling_of(core.access('overwrite[float]')).update_mode == 'replace'
    assert coupling_of(core.access('const[float]')).update_mode == 'keep'
    assert coupling_of(core.access('string')).update_mode == 'replace'
    assert coupling_of(core.access('boolean')).update_mode == 'replace'
    assert coupling_of(core.access('or')).update_mode == 'or'
    assert coupling_of(core.access('and')).update_mode == 'and'
    assert coupling_of(core.access('xor')).update_mode == 'xor'
    assert coupling_of(core.access('list[float]')).update_mode == 'append'
    assert coupling_of(core.access('set[float]')).update_mode == 'union'
    assert coupling_of(core.access('map[float]')).update_mode == 'merge'
    assert coupling_of(core.access('tree[float]')).update_mode == 'merge'


def test_coupling_of_unjudged_is_none(core):
    """A type wire_check.update_rule has no single answer for stays unjudged."""
    from bigraph_schema.coupling import coupling_of

    assert coupling_of(core.access('tuple[float,float]')).update_mode is None


def test_coupling_of_strips_deferring_wrappers(core):
    """maybe[...] defers its apply to the inner type, so it reads as the inner mode."""
    from bigraph_schema.coupling import coupling_of

    assert coupling_of(core.access('maybe[overwrite[float]]')).update_mode == 'replace'


def test_coupling_of_dimension_from_units(core):
    """dimension is the declared _units; an empty declaration is None, not ''."""
    from bigraph_schema.coupling import coupling_of

    assert coupling_of(core.access({'_type': 'float', '_units': 'mg'})).dimension == 'mg'
    assert coupling_of(core.access('float')).dimension is None


# ---------------------------------------------------------------------------
# Task 2: couples(producer, store) -> CoupleResult
# ---------------------------------------------------------------------------

def test_couples():
    """The per-level decision wire_check.iter_shifts makes, over descriptors."""
    from bigraph_schema.coupling import Coupling as C, couples

    # the shift: an additive producer into a store that replaces or keeps
    assert couples(C('add', None), C('replace', None)).ok is False
    assert couples(C('add', None), C('keep', None)).ok is False

    # same mode -> fine
    assert couples(C('add', None), C('add', None)).ok is True
    assert couples(C('replace', None), C('replace', None)).ok is True

    # an output into an additive store is safe whatever its own mode (the store
    # does not replace/keep, so nothing is reinterpreted)
    assert couples(C('replace', None), C('add', None)).ok is True
    assert couples(C('keep', None), C('add', None)).ok is True

    # unjudged either side -> compatible (not judged), never a crash
    assert couples(C(None, None), C('replace', None)).ok is True
    assert couples(C('add', None), C(None, None)).ok is True

    # the store applying replace/keep is the only Phase-1 gate (parity): an add
    # producer into an or/and/xor store is NOT flagged in Phase 1
    assert couples(C('add', None), C('or', None)).ok is True

    # the reason names the producer's mode on a real shift
    assert 'add' in couples(C('add', None), C('replace', None)).reason


def test_couples_skips_by_class_not_mode(core):
    """The own-rule skip is for self-asserting wrappers (Overwrite/Const/Quote),
    a class fact — NOT for any producer whose mode is replace/keep.

    A String/Boolean/Path producer has mode 'replace' but is NOT a wrapper, so a
    const (keep) store silently ignoring its update IS a shift — wire_check's
    iter_shifts flags it (it only skips the wrapper classes), so couples must too.
    Skipping those by mode would clear a real shift (false compatible).
    """
    from bigraph_schema.coupling import coupling_of, couples

    keep_store = coupling_of(core.access('const[float]'))

    # non-wrapper replace-mode producers into a keep store: real shifts
    for non_wrapper in ('boolean', 'string'):
        producer = coupling_of(core.access(non_wrapper))
        assert producer.update_mode == 'replace'
        assert couples(producer, keep_store).ok is False

    # the genuine wrapper is still honoured (engine applies its own rule)
    assert couples(coupling_of(core.access('overwrite[float]')), keep_store).ok is True
    assert couples(coupling_of(core.access('const[float]')), keep_store).ok is True


# ---------------------------------------------------------------------------
# Task 3: public exports
# ---------------------------------------------------------------------------

def test_public_exports():
    """The coupling kernel is reachable from the package root."""
    import bigraph_schema as bs

    assert all(hasattr(bs, n) for n in ('coupling_of', 'couples', 'Coupling', 'CoupleResult'))
