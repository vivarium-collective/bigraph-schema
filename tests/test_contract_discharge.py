"""Layer 1a: the sound-but-incomplete discharge engine — does a producer's
ensures entail a consumer's requires, over the frozen Expr trees, no SMT."""
import pytest

from bigraph_schema.contract_discharge import (
    as_atom, interval_of, interval_subset, Atom,
)


def test_as_atom_simple_comparison():
    a = as_atom('state.s >= 0')
    assert a.reducer is None and a.path == ('state', 's') and a.op == '>=' and a.bound == 0.0


def test_as_atom_flipped_literal_normalizes():
    a = as_atom('0 <= state.s')
    assert a.path == ('state', 's') and a.op == '>=' and a.bound == 0.0


def test_as_atom_reducer_on_path_side():
    a = as_atom('sum(outputs.x) <= 10')
    assert a.reducer == 'sum' and a.path == ('outputs', 'x') and a.op == '<=' and a.bound == 10.0


def test_as_atom_all_wrapper():
    a = as_atom('all(outputs.x >= 0)')
    assert a.reducer == 'all' and a.path == ('outputs', 'x') and a.op == '>=' and a.bound == 0.0


def test_as_atom_rejects_non_interval_shapes():
    assert as_atom('state.s != 0') is None        # not an interval
    assert as_atom('a.b == c.d') is None           # no literal side
    assert as_atom('garbage +') is None            # unparseable


def test_interval_subset_basic():
    # [5, inf) ⊆ [0, inf)
    assert interval_subset(interval_of(as_atom('state.s >= 5')),
                           interval_of(as_atom('state.s >= 0')))
    # [0, inf) ⊄ [5, inf)
    assert not interval_subset(interval_of(as_atom('state.s >= 0')),
                               interval_of(as_atom('state.s >= 5')))
