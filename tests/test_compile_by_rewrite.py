import pytest
from bigraph_schema.assembly import ReactionRule, Absent, Site, LinkVar
from bigraph_schema.compile import (
    compile_to_normal_form, dissolve_scaffolding, leftover_abstract_types,
    assert_order_invariant, CompileError)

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
    # one rule per capability, cell-type-agnostic, fire-once via Absent(marker).
    # The reactum CONSUMES the capability (no 'cap') and mints the process, so a
    # surviving capability is unambiguously one no rule elaborated.
    redex = {'cap': {'_type': cap_type, param: Site()}, marker: Absent()}
    reactum = {marker: {'_type': 'process', 'address': addr,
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


def test_unelaborated_capability_survives_beside_an_elaborated_sibling():
    # A cell carrying TWO capabilities where only one has a rule: the elaborated
    # one is consumed into a process, the unelaborated one must survive visibly
    # (C1 — the sibling-process heuristic silently deleted it).
    doc = {'cell': {'_type': 'cell_type',
                    'adheres': {'_type': 'adheres', 'strength': 7.0},   # has a rule
                    'secretes': {'_type': 'secretes', 'rate': 0.1}}}    # no rule
    rules = [_elaborate('adheres', ADHESION, 'strength', 'proc')]
    out = compile_to_normal_form(doc, rules, abstract_types=ABSTRACT_TYPES)
    assert out['cell']['proc']['_type'] == 'process'          # adheres elaborated
    assert 'secretes' in leftover_abstract_types(out, ABSTRACT_TYPES)  # survives visibly


# --- Task 2: two-tier nesting — tissue-minted shared store, cells wire up ----

def _nested_abstract():
    mk = lambda rate: {'_type': 'cell_type', 'secretes': {'_type': 'secretes', 'rate': rate}}
    return {'tissue': {'_type': 'tissue', 'cell_a': mk(0.1), 'cell_b': mk(0.2)}}


def _tissue_mint_rule():
    # tissue-scoped: mint ONE typed field store, fire once (Absent 'field')
    redex = {'rest': Site(), 'field': Absent()}
    reactum = {'rest': Site(),
               'field': {'_type': 'map[float]', '_value': {}}}
    # constrain to tissue nodes via _type on the matched node:
    return ReactionRule(redex={'_type': 'tissue', **redex},
                        reactum={'_type': 'tissue', **reactum},
                        instantiation={'rest': 'rest'}, label='mint tissue field')


def _cell_secretes_rule():
    # cell-scoped: mint a process wired UP two levels to the tissue field
    redex = {'cap': {'_type': 'secretes', 'rate': Site()}, 'proc': Absent()}
    reactum = {'proc': {'_type': 'process', 'address': SECRETION,
                        'config': {'rate': Site()},
                        'inputs': {'field': ['..', '..', 'field']},
                        'outputs': {'field': ['..', '..', 'field']}}}
    return ReactionRule(redex=redex, reactum=reactum,
                        instantiation={'rate': 'rate'}, label='elaborate secretes (nested)')


def test_find_matches_honors_node_own_type():
    # A redex carrying its own _type must match ONLY nodes with that control,
    # not every dict node. (Child _type constraints already work; node-own did not.)
    from bigraph_schema.assembly import find_matches
    redex = {'_type': 'tissue', 'rest': Site()}
    doc = {'tissue': {'_type': 'tissue', 'a': {'_type': 'cell_type'}},
           'other': {'_type': 'organ'}}
    paths = {m.path for m in find_matches(doc, redex)}
    assert paths == {('tissue',)}


def test_tissue_mints_one_shared_store_cells_wire_up():
    rules = [_tissue_mint_rule(), _cell_secretes_rule()]
    out = compile_to_normal_form(_nested_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    tissue = out['tissue']
    # exactly one shared field store, typed
    assert tissue['field']['_type'] == 'map[float]'
    # both cells' processes wire to THE SAME store, by place-path
    for cell in ('cell_a', 'cell_b'):
        w = tissue[cell]['proc']['outputs']['field']
        assert w == ['..', '..', 'field']
    assert tissue['cell_a']['proc']['config']['rate'] == 0.1
    assert tissue['cell_b']['proc']['config']['rate'] == 0.2
    assert leftover_abstract_types(out, ABSTRACT_TYPES) == set()


def test_sibling_tissues_do_not_collide():
    doc = {'t1': dict(_nested_abstract()['tissue']),
           't2': dict(_nested_abstract()['tissue'])}
    out = compile_to_normal_form(doc, [_tissue_mint_rule(), _cell_secretes_rule()],
                                 abstract_types=ABSTRACT_TYPES)
    # each tissue owns its own field; wiring stays relative, no cross-wiring
    assert 'field' in out['t1'] and 'field' in out['t2']
    assert out['t1']['cell_a']['proc']['outputs']['field'] == ['..', '..', 'field']


# --- Task 3: pragmatic confluence — order-invariance + idempotence -----------

def test_compile_is_order_invariant():
    rules = [_tissue_mint_rule(), _cell_secretes_rule()]
    canon = assert_order_invariant(_nested_abstract(), rules, ABSTRACT_TYPES)
    assert canon['tissue']['field']['_type'] == 'map[float]'


def test_recompile_is_idempotent():
    rules = [_elaborate('secretes', SECRETION, 'rate', 'proc')]
    once = compile_to_normal_form(_flat_abstract(), rules, abstract_types=ABSTRACT_TYPES)
    twice = compile_to_normal_form(once, rules, abstract_types=ABSTRACT_TYPES)
    assert once == twice            # Absent guards + dissolved markers -> fixpoint


def _mint_edge_rule():
    # mints a process wired by a FRESH hyperedge (unbound LinkVar -> gensym ~e_N),
    # fire-once via Absent('proc'); node-own _type 'wires'
    redex = {'_type': 'wires', 'x': Site(), 'proc': Absent()}
    reactum = {'_type': 'wires', 'x': Site(),
               'proc': {'_type': 'process', 'address': 'local:!demo.P',
                        'inputs': {'p': LinkVar('e')},
                        'outputs': {'p': LinkVar('e')}}}
    return ReactionRule(redex=redex, reactum=reactum,
                        instantiation={'x': 'x'}, label='mint edge')


def test_order_invariant_tolerates_minted_edges():
    # Fresh-edge minting gives different ~e_N ids on each compile run; the
    # order-invariance check must not mistake that gensym non-determinism for
    # genuine order dependence (I1).
    doc = {'a': {'_type': 'wires', 'x': 1.0}, 'b': {'_type': 'wires', 'x': 2.0}}
    canon = assert_order_invariant(doc, [_mint_edge_rule()], set())
    assert canon['a']['proc']['_type'] == 'process'
