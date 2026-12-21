"""Layer 1a: the sound-but-incomplete discharge engine — does a producer's
ensures entail a consumer's requires, over the frozen Expr trees, no SMT."""
import pytest

from bigraph_schema.contract_discharge import (
    as_atom, interval_of, interval_subset, Atom,
    implies, discharge, DischargeResult,
    audit_wiring, WiringReport,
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


def test_implies_identity_and_bounds():
    assert implies('state.s >= 0', 'state.s >= 0')          # identical
    assert implies('state.s >= 5', 'state.s >= 0')          # stronger lower bound
    assert not implies('state.s >= 0', 'state.s >= 5')      # weaker cannot
    assert implies('state.s <= 5', 'state.s <= 10')         # upper subsumption
    assert not implies('state.s <= 10', 'state.s <= 5')


def test_as_atom_negative_literal_bounds():
    a = as_atom('state.s >= -5')
    assert a is not None and a.op == '>=' and a.bound == -5.0
    b = as_atom('-5 <= state.s')   # negative literal, flipped
    assert b is not None and b.op == '>=' and b.bound == -5.0


def test_implies_with_negative_bounds():
    assert implies('state.s >= -5', 'state.s >= -10')       # -5 ≥ -10 → tighter
    assert not implies('state.s >= -10', 'state.s >= -5')
    assert implies('outputs.x >= -1e-9', 'outputs.x >= -1.0')  # tolerance band


def test_implies_strictness_at_endpoint():
    assert implies('state.s > 5', 'state.s >= 5')           # s>5 ⟹ s>=5
    assert not implies('state.s >= 5', 'state.s > 5')       # s>=5 ⊭ s>5 (fails at 5)


def test_implies_equality_and_direction_and_variable():
    assert implies('state.s == 5', 'state.s >= 0')          # point in range
    assert not implies('state.s >= 0', 'state.s <= 10')     # opposite direction
    assert not implies('state.s >= 0', 'state.t >= 0')      # different path


def test_implies_reducer_must_match():
    assert implies('all(outputs.x >= 5)', 'all(outputs.x >= 0)')
    assert not implies('all(outputs.x >= 5)', 'outputs.x >= 0')   # all vs bare: different key


def test_implies_structural_identity_for_non_interval():
    assert implies('state.s != 0', 'state.s != 0')          # identical != discharges
    assert not implies('state.s != 0', 'state.s != 1')      # not shown


def test_discharge_aggregate_reports_undischarged():
    r = discharge(['state.s >= 5'], ['state.s >= 0', 'state.s <= 10'])
    assert isinstance(r, DischargeResult)
    assert r.discharged == ['state.s >= 0']
    assert [u['expr'] for u in r.undischarged] == ['state.s <= 10']
    assert all('why' in u for u in r.undischarged)
    assert r.ok is False


def test_discharge_all_met_is_ok():
    r = discharge(['state.s >= 5', 'state.s <= 8'], ['state.s >= 0', 'state.s <= 10'])
    assert r.ok is True and r.undischarged == []


def test_lemma_hook_discharges_otherwise_undischarged():
    # A lemma connecting a conservation ensures to a non-negativity requires.
    def conserve_implies_nonneg(producer_exprs, consumer_expr):
        return ('sum(' in ' '.join(producer_exprs)) and consumer_expr == 'state.s >= 0'
    assert not implies('sum(outputs.s) == 100', 'state.s >= 0')
    r = discharge(['sum(outputs.s) == 100'], ['state.s >= 0'], lemmas=[conserve_implies_nonneg])
    assert r.ok is True


def test_tol_is_free_per_condition_not_shared_constant():
    # `tol` is a per-condition free symbol (each condition supplies its own numeric
    # tol), so two syntactically-identical `>= -tol` conditions are NOT the same
    # constraint — structural identity must not discharge them.
    assert not implies('state.s >= -tol', 'state.s >= -tol')
    assert discharge(['state.s >= -tol'], ['state.s >= -tol']).ok is False


def test_audit_wiring_three_outcomes_end_to_end():
    stores = {
        # internal store, producer entails consumer → discharged
        'x': {'producers': ['store.x >= 5'], 'consumers': ['store.x >= 0']},
        # internal store, producer does NOT entail consumer → composition_error
        'z': {'producers': ['store.z <= 10'], 'consumers': ['store.z <= 5']},
        # bridge input, no producer → composite_precondition (pulled up)
        'y': {'producers': [], 'consumers': ['store.y > 0']},
        # no producer, not a bridge → unfed_input
        'w': {'producers': [], 'consumers': ['store.w >= 1']},
    }
    r = audit_wiring(stores, bridge_inputs={'y'})
    assert isinstance(r, WiringReport)
    assert r.ok is False  # z and w are errors

    def outcome(store, expr):
        return next(f['outcome'] for f in r.findings if f['store'] == store and f['expr'] == expr)

    assert outcome('x', 'store.x >= 0') == 'discharged'
    assert outcome('z', 'store.z <= 5') == 'composition_error'
    assert outcome('y', 'store.y > 0') == 'composite_precondition'
    assert outcome('w', 'store.w >= 1') == 'unfed_input'

    # the bridge-input obligation is pulled up as the composite's own requires
    assert 'store.y > 0' in r.composite_requires
    # errors are exactly z and w
    errs = {(f['store'], f['outcome']) for f in r.findings if f['severity'] == 'error'}
    assert errs == {('z', 'composition_error'), ('w', 'unfed_input')}
