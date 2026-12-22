"""Tier-A discharge extensions: sound reducer-algebra entailments.

These add cross-reducer entailments the bare interval-subset fragment could not
see (``abs`` magnitude bounds, ``min``/``max`` quantifier bridges, sum of
nonnegatives). The cardinal rule is **soundness**: a rule may only ever turn a
*True* obligation into ``discharged`` — never a *False* one. Every positive case
below is paired with an adversarial negative that MUST stay undischarged,
including the emptiness counterexamples that make the unsound converses unsound.
"""
from bigraph_schema.contract_discharge import implies, discharge


# --- abs expansion: abs(x) <= b  ==>  -b <= x <= b -------------------------

def test_abs_upper_bound_entails_signed_upper():
    assert implies('abs(outputs.x) <= 5', 'outputs.x <= 5')


def test_abs_upper_bound_entails_signed_lower():
    assert implies('abs(outputs.x) <= 5', 'outputs.x >= -5')


def test_abs_tight_bound_entails_looser_signed_bound():
    assert implies('abs(outputs.x) <= 3', 'outputs.x <= 10')


def test_strict_abs_bound_entails_strict_signed_bound():
    assert implies('abs(outputs.x) < 2', 'outputs.x < 2')


# --- abs: adversarial negatives (must stay undischarged) --------------------

def test_abs_bound_does_not_entail_tighter_signed_bound():
    # |x| <= 5 allows x = 4, which violates x <= 3.
    assert not implies('abs(outputs.x) <= 5', 'outputs.x <= 3')


def test_abs_lower_bound_entails_no_signed_bound():
    # |x| >= 5 is satisfied by x = -9, so it entails neither x >= 5 nor x <= 5.
    assert not implies('abs(outputs.x) >= 5', 'outputs.x >= 5')
    assert not implies('abs(outputs.x) >= 5', 'outputs.x <= 5')


# --- min/max -> all bridges ------------------------------------------------

def test_min_lower_bound_entails_all_lower_bound():
    assert implies('min(outputs.m) >= 0', 'all(outputs.m >= 0)')


def test_min_bound_entails_looser_all_bound():
    assert implies('min(outputs.m) >= 2', 'all(outputs.m >= 1)')


def test_max_upper_bound_entails_all_upper_bound():
    assert implies('max(outputs.m) <= 1', 'all(outputs.m <= 5)')


# --- min/max bridges: adversarial negatives --------------------------------

def test_min_bound_does_not_entail_tighter_all_bound():
    assert not implies('min(outputs.m) >= 1', 'all(outputs.m >= 2)')


def test_max_bound_does_not_entail_tighter_all_bound():
    assert not implies('max(outputs.m) <= 5', 'all(outputs.m <= 3)')


def test_all_lower_bound_does_not_entail_min_bound():
    # The unsound converse: all(m >= 0) is vacuously true for an empty
    # sequence, where min(m) is undefined. Must NOT discharge.
    assert not implies('all(outputs.m >= 0)', 'min(outputs.m) >= 0')


# --- sum of nonnegatives ---------------------------------------------------

def test_all_nonneg_entails_sum_nonneg():
    assert implies('all(outputs.m >= 0)', 'sum(outputs.m) >= 0')


def test_min_nonneg_entails_sum_nonneg():
    assert implies('min(outputs.m) >= 0', 'sum(outputs.m) >= 0')


def test_all_bound_below_zero_does_not_entail_sum_nonneg():
    # all(m >= -1) permits m = [-1, -1], whose sum is -2 < 0. Must NOT discharge.
    assert not implies('all(outputs.m >= -1)', 'sum(outputs.m) >= 0')


# --- integration through discharge() ---------------------------------------

def test_discharge_abs_bound_covers_both_signed_consumer_requires():
    result = discharge(
        ['abs(outputs.flux) <= 1.0'],
        ['outputs.flux <= 1.0', 'outputs.flux >= -1.0'],
    )
    assert result.ok
    assert not result.undischarged
