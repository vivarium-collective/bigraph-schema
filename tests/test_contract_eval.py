"""Layer 3: evaluate a contract predicate against real port values — the primitive
runtime enforcement uses to check requires/ensures on live data. Safe (no eval/exec);
a referenced path that is absent raises EvalError so the caller can skip (never a
false violation)."""
import pytest

from bigraph_schema.contract_expr import evaluate, EvalError


def test_scalar_comparison():
    assert evaluate('inputs.x >= 0', {('inputs', 'x'): 3.0}) is True
    assert evaluate('inputs.x >= 0', {('inputs', 'x'): -1.0}) is False


def test_tol_symbol_uses_the_supplied_tolerance():
    assert evaluate('inputs.x >= -tol', {('inputs', 'x'): -0.5}, tol=1.0) is True
    assert evaluate('inputs.x >= -tol', {('inputs', 'x'): -2.0}, tol=1.0) is False


def test_sum_reducer_over_arrays():
    env = {('outputs', 'm'): [1.0, 2.0], ('inputs', 'm'): [3.0]}
    assert evaluate('sum(outputs.m) == sum(inputs.m)', env) is True


def test_abs_of_a_difference_within_tolerance():
    env = {('outputs', 'm'): [1.0, 2.0], ('inputs', 'm'): [3.0]}
    assert evaluate('abs(sum(outputs.m) - sum(inputs.m)) <= tol', env, tol=1e-9) is True


def test_all_quantifier_is_elementwise():
    assert evaluate('all(outputs.m >= 0)', {('outputs', 'm'): [0.0, 1.0, 2.0]}) is True
    assert evaluate('all(outputs.m >= 0)', {('outputs', 'm'): [0.0, -1.0]}) is False


def test_old_and_new_paths():
    env = {('outputs', 'y', 'new'): 5.0, ('outputs', 'y', 'old'): 3.0}
    assert evaluate('outputs.y.new >= outputs.y.old', env) is True


def test_absent_path_raises_evalerror():
    with pytest.raises(EvalError):
        evaluate('inputs.x >= 0', {})
