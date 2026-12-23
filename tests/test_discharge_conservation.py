"""Discharge of multi-store LINEAR (conservation) conditions.

A conservation law such as ``outputs.a + outputs.b == 0`` relates *several* ports.
The single-comparison :class:`~bigraph_schema.contract_discharge.Atom` can't hold
it, so the engine grows a :class:`LinearAtom` — an affine combination of (reduced)
paths — and a sound linear route in :func:`implies`.

**Soundness is the cardinal rule:** a false "discharged" is the only unacceptable
outcome. Every positive here is matched by an adversarial probe that MUST stay
undischarged. The linear route keys on the *normalized* term vector (leading
coefficient 1), so equivalent spellings collapse while genuinely different
relations do not compare.
"""
import pytest

from bigraph_schema.contract_discharge import (
    as_linear_atom, LinearAtom, implies, discharge,
)


# --- normalization: as_linear_atom ------------------------------------------

def test_recognizes_a_two_term_conservation_equality():
    la = as_linear_atom('outputs.a + outputs.b == 0')
    assert isinstance(la, LinearAtom)
    assert la.op == '=='
    assert la.bound == 0.0
    assert len(la.combo) == 2


def test_term_order_does_not_change_the_normal_form():
    assert as_linear_atom('outputs.a + outputs.b == 0').combo \
        == as_linear_atom('outputs.b + outputs.a == 0').combo


def test_sign_is_canonical_for_an_equality():
    # a + b == 0  and  -a - b == 0 are the same relation.
    assert as_linear_atom('outputs.a + outputs.b == 0').combo \
        == as_linear_atom('-outputs.a - outputs.b == 0').combo


def test_literal_on_either_side_moves_to_the_bound():
    # a == -b  ⇔  a + b == 0
    assert as_linear_atom('outputs.a == -outputs.b').combo \
        == as_linear_atom('outputs.a + outputs.b == 0').combo


def test_a_shared_scalar_factor_normalizes_away():
    assert as_linear_atom('2*outputs.a + 2*outputs.b == 0').combo \
        == as_linear_atom('outputs.a + outputs.b == 0').combo


def test_a_nonzero_constant_becomes_the_bound():
    la = as_linear_atom('outputs.a + outputs.b == 10')
    assert len(la.combo) == 2
    assert la.bound == 10.0


def test_a_reducer_term_is_kept_as_an_opaque_variable():
    la = as_linear_atom('sum(outputs.a) + sum(outputs.b) == 0')
    assert isinstance(la, LinearAtom)
    assert len(la.combo) == 2


# --- as_linear_atom: things it must REFUSE (return None) --------------------

@pytest.mark.parametrize('expr', [
    'outputs.a * outputs.b == 0',   # product of two paths — nonlinear
    '1 / outputs.a == 0',           # path in a denominator — nonlinear
    'outputs.a + outputs.b != 0',   # != carries no interval
    '1 == 0',                       # no path terms at all
    'all(outputs.m >= 0)',          # quantifier wraps the comparison, not affine
])
def test_refuses_what_is_not_an_affine_comparison(expr):
    assert as_linear_atom(expr) is None


def test_refuses_a_tol_bearing_combination():
    # tol is a free per-condition symbol; treating it as a variable would let two
    # conditions carrying different numeric tol discharge each other. Refuse here;
    # the wiring layer substitutes a numeric tol BEFORE discharge.
    assert as_linear_atom('outputs.a + outputs.b >= -tol') is None


# --- implies: the linear route DISCHARGES (sound positives) -----------------

def test_discharges_a_reordered_conservation_law():
    # Different Expr trees (arg order), so not structural identity — the linear
    # route must carry it.
    assert implies('outputs.a + outputs.b == 0', 'outputs.b + outputs.a == 0')


def test_discharges_a_scalar_multiple_of_the_same_law():
    assert implies('2*outputs.a + 2*outputs.b == 0', 'outputs.a + outputs.b == 0')


def test_equality_discharges_a_tolerant_band_around_it():
    assert implies('outputs.a + outputs.b == 0', 'outputs.a + outputs.b >= -0.001')
    assert implies('outputs.a + outputs.b == 0', 'outputs.a + outputs.b <= 0.001')


def test_equality_discharges_the_closed_bounds_it_sits_on():
    assert implies('outputs.a + outputs.b == 0', 'outputs.a + outputs.b >= 0')
    assert implies('outputs.a + outputs.b == 0', 'outputs.a + outputs.b <= 0')


def test_discharge_runs_the_linear_route_per_obligation():
    result = discharge(
        ['outputs.a + outputs.b == 0'],
        ['outputs.b + outputs.a >= -0.0001'],
    )
    assert result.ok
    assert result.undischarged == []


# --- implies: adversarial probes that MUST stay undischarged ----------------

def test_a_different_port_set_does_not_discharge():
    assert not implies('outputs.a + outputs.b == 0', 'outputs.a + outputs.c == 0')


def test_a_different_coefficient_ratio_does_not_discharge():
    assert not implies('outputs.a + outputs.b == 0', 'outputs.a + 2*outputs.b == 0')


def test_equality_does_not_discharge_a_strict_boundary():
    # a+b == 0 does NOT entail a+b > 0.
    assert not implies('outputs.a + outputs.b == 0', 'outputs.a + outputs.b > 0')


def test_an_inequality_does_not_discharge_the_equality():
    assert not implies('outputs.a + outputs.b >= 0', 'outputs.a + outputs.b == 0')


def test_a_weaker_bound_does_not_discharge_a_stronger_one():
    assert not implies('outputs.a + outputs.b >= -1', 'outputs.a + outputs.b >= 0')


def test_opposite_directions_do_not_discharge():
    assert not implies('outputs.a + outputs.b <= 0', 'outputs.a + outputs.b >= 0')


def test_a_nonlinear_consumer_is_never_spuriously_discharged():
    assert not implies('outputs.a + outputs.b == 0', 'outputs.a * outputs.b == 0')


def test_single_term_behavior_is_unchanged_by_the_linear_route():
    # The linear route is gated to multi-term atoms; single-term discharge still
    # flows through the interval Atom path exactly as before.
    assert implies('outputs.x >= 5', 'outputs.x >= 3')
    assert not implies('outputs.x >= 3', 'outputs.x >= 5')
