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


def test_malformed_or_empty_expr_raises_evalerror_not_bare_exprerror():
    # a runtime enforcer catches EvalError to skip; a parse failure must surface as
    # EvalError (not its parent ExprError), so it is skipped rather than crashing a run.
    with pytest.raises(EvalError):
        evaluate('', {})
    with pytest.raises(EvalError):
        evaluate('inputs.x ++', {})


def test_numpy_array_port_is_treated_elementwise():
    np = pytest.importorskip('numpy')
    env = {('outputs', 'm'): np.array([0.0, 1.0, 2.0])}
    assert evaluate('all(outputs.m >= 0)', env) is True
    # a bare comparison over an array yields an elementwise list (sized), never a
    # bare ndarray that would make bool() ambiguous downstream
    result = evaluate('outputs.m >= 0', env)
    assert isinstance(result, list) and all(result)
    # reducers actually reduce an array (a numpy scalar is truthy, as the enforcer's
    # bool() coercion expects)
    assert bool(evaluate('sum(outputs.m) == 3', env))
    assert not bool(evaluate('sum(outputs.m) == 5', env))


def test_spatial_array_reducers_check_every_bin():
    np = pytest.importorskip("numpy")
    env = {("outputs","x"):np.array([[1.,-1.],[2.,-2.]])}
    assert bool(evaluate("sum(outputs.x) == 0",env))
    assert evaluate("all(outputs.x >= 0)",env) is False
    assert bool(evaluate("min(outputs.x) == -2",env))
    assert evaluate("all(abs(outputs.x) <= 2)",env) is True

def test_scalar_and_noncontiguous_array_contract_values():
    np = pytest.importorskip("numpy")
    env = {("outputs", "x"): np.arange(12.).reshape(3,4)[:,::2],
           ("inputs", "factor"): np.array(2.)}
    assert bool(evaluate("sum(outputs.x) == 30", env))
    assert bool(evaluate("all(outputs.x * inputs.factor >= 0)", env))

def test_mismatched_nested_array_dimensions():
    np = pytest.importorskip("numpy")
    env = {("inputs", "x"):np.ones((2,3)), ("outputs", "x"):np.ones((2,2))}
    with pytest.raises(EvalError):
        evaluate("all(inputs.x == outputs.x)", env)
