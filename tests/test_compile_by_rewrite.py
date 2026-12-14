import pytest
from bigraph_schema.assembly import ReactionRule, Absent, Site
from bigraph_schema.compile import (
    compile_to_normal_form, dissolve_scaffolding, leftover_abstract_types, CompileError)

ABSTRACT_TYPES = {'cell_type', 'tissue', 'adheres', 'secretes'}
ADHESION = 'local:!demo.AdhesionProcess'
SECRETION = 'local:!demo.SecretionProcess'


def _flat_abstract():
    return {
        'cells': {'ep': 1.0, 'im': 1.0},
        'epithelial': {'_type': 'cell_type',
                       'adheres': {'_type': 'adheres', 'strength': 7.0}},
        'immune': {'_type': 'cell_type',
                   'secretes': {'_type': 'secretes', 'rate': 0.1}},
    }


def _elaborate(cap_type, addr, param, marker):
    # one rule per capability, cell-type-agnostic, fire-once via Absent(marker)
    redex = {'cap': {'_type': cap_type, param: Site()}, marker: Absent()}
    reactum = {'cap': {'_type': cap_type, param: Site()},
               marker: {'_type': 'process', 'address': addr,
                        'config': {param: Site()},
                        'inputs': {'cells': ['..', 'cells']},
                        'outputs': {'cells': ['..', 'cells']}}}
    return ReactionRule(redex=redex, reactum=reactum,
                        instantiation={param: param}, label=f'elaborate {cap_type}')


def test_flat_compile_mints_processes_and_dissolves():
    rules = [_elaborate('adheres', ADHESION, 'strength', 'proc'),
             _elaborate('secretes', SECRETION, 'rate', 'proc')]
    out = compile_to_normal_form(_flat_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    # two process nodes, params threaded
    procs = [n['proc'] for n in (out['epithelial'], out['immune'])]
    assert all(p['_type'] == 'process' for p in procs)
    assert out['epithelial']['proc']['config']['strength'] == 7.0
    assert out['immune']['proc']['config']['rate'] == 0.1
    # scaffolding dissolved: no abstract _type survives
    assert leftover_abstract_types(out, ABSTRACT_TYPES) == set()
    # dissolve scope: process node + plain store kept
    assert out['epithelial']['proc']['_type'] == 'process'
    assert out['cells'] == {'ep': 1.0, 'im': 1.0}


def test_dissolve_only_strips_declared_abstract_types():
    doc = {'keep': {'_type': 'process', 'address': 'x'},
           'drop': {'_type': 'cell_type', 'inner': {'_type': 'process', 'address': 'y'}}}
    out = dissolve_scaffolding(doc, {'cell_type'})
    assert out['keep']['_type'] == 'process'          # untouched
    assert '_type' not in out['drop']                 # stripped (has process descendant -> container kept)
    assert out['drop']['inner']['_type'] == 'process'


def test_nonquiescing_ruleset_raises():
    # a rule with no Absent guard re-fires forever
    flip = ReactionRule(redex={'x': {'_type': 'a'}},
                        reactum={'x': {'_type': 'a'}}, label='loop')
    with pytest.raises(CompileError):
        compile_to_normal_form({'n': {'x': {'_type': 'a'}}}, [flip],
                               abstract_types=set(), max_steps=10)


def test_unelaborated_capability_survives_visibly():
    rules = [_elaborate('adheres', ADHESION, 'strength', 'proc')]  # no secretes rule
    out = compile_to_normal_form(_flat_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    assert 'secretes' in leftover_abstract_types(out, ABSTRACT_TYPES)
