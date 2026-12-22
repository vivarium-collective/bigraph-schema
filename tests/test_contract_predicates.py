import pytest
from bigraph_schema.contract import (
    ProcessContract, Amendment, narrow_condition,
    TRUST_LEVELS, trust_rank,
    requires, ensures, config_requires, invariant,
)


def _base():
    return ProcessContract(face={'inputs': {'mass': 'float'}, 'outputs': {'mass': 'float'}})


def test_trust_lattice_order():
    assert trust_rank('axiom') < trust_rank('validated') < trust_rank('runtime_checked') < trust_rank('proven')
    # absent / unknown trust is treated as the floor (axiom)
    assert trust_rank(None) == trust_rank('axiom')
    assert set(TRUST_LEVELS) == {'axiom', 'validated', 'runtime_checked', 'proven'}


def test_unknown_trust_rejected():
    with pytest.raises(ValueError):
        narrow_condition(_base(), 'post', 'outputs.mass >= 0', trust='pinky-promise')


def test_proven_without_proof_rejected():
    with pytest.raises(ValueError):
        narrow_condition(_base(), 'post', 'outputs.mass >= 0', trust='proven')


def test_proven_with_proof_is_stored():
    c = narrow_condition(_base(), 'post', 'outputs.mass >= 0', name='nn',
                         trust='proven', proof='kani:conserves')
    cond = c.conditions(kind='post')[0]
    assert cond['trust'] == 'proven' and cond['proof'] == 'kani:conserves'


def test_trust_absent_is_backcompat_no_key():
    # A condition authored without trust carries no trust/proof key (axiom implied).
    c = narrow_condition(_base(), 'pre', 'inputs.mass > 0')
    cond = c.conditions(kind='pre')[0]
    assert 'trust' not in cond and 'proof' not in cond


def test_add_invariant_is_monotone_and_readable_by_kind():
    c0 = _base()
    c1 = narrow_condition(c0, 'invariant', 'abs(sum(outputs.mass) - sum(inputs.mass)) <= tol', name='mass', tol=1e-9)
    assert c0.conditions() == []
    inv = c1.conditions(kind='invariant')
    assert len(inv) == 1 and inv[0]['name'] == 'mass' and inv[0]['tol'] == 1e-9
    assert c1.conditions(kind='pre') == []
    assert c1.predicates() == []  # admit-path callables untouched


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        narrow_condition(_base(), 'whatever', 'inputs.mass > 0')


def test_unparseable_expr_rejected_at_declaration():
    with pytest.raises(ValueError):
        narrow_condition(_base(), 'pre', 'inputs.mass >')


def test_condition_survives_to_dict_round_trip():
    c = narrow_condition(ProcessContract(face={'inputs': {}, 'outputs': {}}), 'post', 'all(outputs.mass >= 0)', name='nonneg')
    data = c.to_dict()
    conds = [(a.get('detail') or {}).get('condition') for a in data['amendments']]
    assert {'kind': 'post', 'name': 'nonneg', 'expr': 'all(outputs.mass >= 0)', 'tol': 0.0} in conds
    rebuilt = ProcessContract(face=data['face'], amendments=[Amendment(**a) for a in data['amendments']])
    assert len(rebuilt.conditions(kind='post')) == 1


def test_negative_tol_rejected():
    with pytest.raises(ValueError):
        narrow_condition(_base(), 'invariant', 'inputs.mass > 0', tol=-1)


def test_ensures_maps_to_post_and_carries_trust():
    c = ensures(_base(), 'sum(outputs.mass) == sum(inputs.mass)', name='cons',
                trust='proven', proof='kani:k')
    post = c.conditions(kind='post')
    assert len(post) == 1 and post[0]['name'] == 'cons'
    assert post[0]['trust'] == 'proven' and post[0]['proof'] == 'kani:k'


def test_requires_ensures_readers_do_not_cross_kinds():
    c = requires(_base(), 'inputs.mass > 0', name='pos')
    c = ensures(c, 'outputs.mass >= 0', name='nn')
    reqs = c.conditions(kind='pre')
    ens = c.conditions(kind='post')
    assert [r['name'] for r in reqs] == ['pos']
    assert [e['name'] for e in ens] == ['nn']
    assert all(r['kind'] == 'pre' for r in reqs)
    assert all(e['kind'] == 'post' for e in ens)


def test_config_requires_maps_to_validity_and_invariant_maps_to_invariant():
    c = config_requires(_base(), 'config.dt > 0', name='dt')
    c = invariant(c, 'outputs.mass >= 0', name='nn')
    assert [v['name'] for v in c.conditions(kind='validity')] == ['dt']
    assert [i['name'] for i in c.conditions(kind='invariant')] == ['nn']
