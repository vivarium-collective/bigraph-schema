"""C01b: exact build trace, labeled normal-form stopping, and the reduction laws.

Covers the stopping outcomes (quiescence / no_match / ambiguity / budget / blocked), the
exact replayable build trace, and the native-fixture laws a well-sorted reduction must
satisfy — identity, frame preservation, sorted fill (canonical, walk-order-independent),
rule-order confluence of support-disjoint redexes, tensor-interchange, and fresh links —
plus leftover-abstract detection. Independence is decided by *support overlap*: two
redexes at one parent that touch disjoint children reduce independently, while two that
overlap (here an ancestor/descendant pair) are the incorrect model that is explicitly
rejected as ambiguity with its counterexample persisted."""
from bigraph_schema.assembly import ReactionRule, Absent, LinkVar
from bigraph_schema.compile import leftover_abstract_types
from bigraph_schema.normal_form import (
    reduce_to_normal_form, BuildStep,
    QUIESCENCE, NO_MATCH, AMBIGUITY, BUDGET, BLOCKED,
)

# a -> b: fires once per site, then the site no longer matches (quiesces).
FLIP_AB = ReactionRule(redex={'x': {'_type': 'a'}},
                       reactum={'x': {'_type': 'b'}}, label='a->b')
# a -> a: re-mints the same type, so it never quiesces (non-terminating).
LOOP = ReactionRule(redex={'x': {'_type': 'a'}},
                    reactum={'x': {'_type': 'a'}}, label='a->a')
# two rules at one parent touching DISJOINT children -> support-independent.
FLIP_X = ReactionRule(redex={'x': {'_type': 'a'}},
                      reactum={'x': {'_type': 'b'}}, label='flip-x')
FLIP_Y = ReactionRule(redex={'y': {'_type': 'c'}},
                      reactum={'y': {'_type': 'd'}}, label='flip-y')


# ── stopping outcomes ────────────────────────────────────────────────

def test_no_match_is_the_identity_reduction():
    state = {'n': {'x': {'_type': 'z'}}}          # nothing a->b can match
    nf = reduce_to_normal_form(state, [FLIP_AB])
    assert nf.stopping == NO_MATCH and nf.quiescent
    assert nf.trace == ()
    assert nf.state == state and nf.state is not state   # unchanged, but a copy


def test_no_match_with_empty_rules_and_zero_budget():
    nf = reduce_to_normal_form({'n': {'x': {'_type': 'a'}}}, [], max_steps=0)
    assert nf.stopping == NO_MATCH and nf.trace == ()


def test_quiescence_after_firing():
    nf = reduce_to_normal_form({'n': {'x': {'_type': 'a'}}}, [FLIP_AB])
    assert nf.stopping == QUIESCENCE and nf.quiescent
    assert len(nf.trace) == 1
    assert nf.state['n']['x']['_type'] == 'b'


def test_budget_on_a_nonterminating_rule():
    nf = reduce_to_normal_form({'n': {'x': {'_type': 'a'}}}, [LOOP], max_steps=5)
    assert nf.stopping == BUDGET and not nf.quiescent
    assert len(nf.trace) == 5                      # ran out of room, still reducible


def test_overlapping_redexes_are_rejected_as_ambiguous():
    # The incorrect model: rule A rebuilds the 'core' subtree at ('cell',); rule B
    # rewrites the node that lives INSIDE 'core'. Their supports overlap (different
    # paths, but one is inside the other's write region), so firing one changes whether
    # the other applies — order-dependent. Strict v1 refuses to choose and persists the
    # conflicting pair, rather than silently committing to a walk/rule order.
    A = ReactionRule(redex={'_type': 'cell', 'core': {'_type': 'a'}},
                     reactum={'_type': 'cell', 'core': {'_type': 'X'}}, label='rebuild-core')
    B = ReactionRule(redex={'_type': 'a'}, reactum={'_type': 'Y'}, label='flip-a')
    state = {'cell': {'_type': 'cell', 'core': {'_type': 'a'}}}

    nf = reduce_to_normal_form(state, [A, B])
    assert nf.stopping == AMBIGUITY and not nf.quiescent
    assert nf.state == state                        # nothing applied
    assert nf.counterexample is not None
    assert {c['rule'] for c in nf.counterexample['conflict']} == {'rebuild-core', 'flip-a'}
    # rule order does not rescue it — the conflict is intrinsic.
    assert reduce_to_normal_form(state, [B, A]).stopping == AMBIGUITY


def test_refused_firing_does_not_mask_independent_progress():
    # 'collide' would overwrite a surviving sibling (y) — checked_fire refuses it. An
    # independent valid rewrite must still fire; only once the refused rewrite is the
    # sole remaining work does the reduction stop, labeled blocked (not an opaque abort).
    collide = ReactionRule(redex={'x': {'_type': 'a'}},
                           reactum={'y': {'_type': 'NEW'}}, label='collide')
    indep = ReactionRule(redex={'z': {'_type': 'q'}},
                         reactum={'z': {'_type': 'b'}}, label='indep')
    state = {'A': {'x': {'_type': 'a'}, 'y': {'_type': 'keep'}},
             'B': {'z': {'_type': 'q'}}}

    nf = reduce_to_normal_form(state, [collide, indep])
    assert nf.state['B']['z']['_type'] == 'b'       # independent progress happened
    assert nf.state['A']['y']['_type'] == 'keep'    # the refused clobber never applied
    assert nf.stopping == BLOCKED and not nf.quiescent


# ── exact build trace ────────────────────────────────────────────────

def test_build_trace_is_exact_and_ordered():
    # input lists 'b' before 'a'; the trace must still fire in canonical key order.
    state = {'b': {'x': {'_type': 'a'}}, 'a': {'x': {'_type': 'a'}}}
    nf = reduce_to_normal_form(state, [FLIP_AB])
    assert nf.stopping == QUIESCENCE
    assert [s.path for s in nf.trace] == [['a'], ['b']]
    assert [s.step for s in nf.trace] == [0, 1]
    assert all(isinstance(s, BuildStep) and s.rule_label == 'a->b' for s in nf.trace)


# ── native-fixture laws ──────────────────────────────────────────────

def test_sorted_fill_is_walk_order_independent():
    # Same content, two dict orderings -> identical normal form AND identical trace of
    # canonical keys: selection is content-addressed, not state-tree walk order.
    a_first = {'a': {'x': {'_type': 'a'}}, 'b': {'x': {'_type': 'a'}}}
    b_first = {'b': {'x': {'_type': 'a'}}, 'a': {'x': {'_type': 'a'}}}
    nf1 = reduce_to_normal_form(a_first, [FLIP_AB])
    nf2 = reduce_to_normal_form(b_first, [FLIP_AB])
    assert nf1.state == nf2.state
    assert [s.match_key for s in nf1.trace] == [s.match_key for s in nf2.trace]


def test_frame_preservation_leaves_the_untouched_region_identical():
    frame = {'data': 42, 'deep': {'more': [1, 2, 3]}}
    state = {'site': {'x': {'_type': 'a'}}, 'keep': frame}
    nf = reduce_to_normal_form(state, [FLIP_AB])
    assert nf.state['site']['x']['_type'] == 'b'    # the redex region reduced
    assert nf.state['keep'] == frame                # the frame is byte-identical


def test_rule_order_confluence_of_support_disjoint_redexes():
    # Two DIFFERENT rules touching disjoint children of one parent are independent, so
    # the normal form does not depend on rule order (not vacuous: distinct rules, shared
    # parent — exactly the case the earlier path-based model wrongly rejected).
    state = {'n': {'x': {'_type': 'a'}, 'y': {'_type': 'c'}}}
    nf = reduce_to_normal_form(state, [FLIP_X, FLIP_Y])
    assert nf.stopping == QUIESCENCE and len(nf.trace) == 2
    assert nf.state['n'] == {'x': {'_type': 'b'}, 'y': {'_type': 'd'}}
    assert reduce_to_normal_form(state, [FLIP_Y, FLIP_X]).state == nf.state


def test_tensor_interchange_reduce_commutes_with_disjoint_union():
    # reduce(A | B) == reduce(A) | reduce(B) for disjoint A, B, under a two-rule set.
    A = {'a': {'x': {'_type': 'a'}}}
    B = {'b': {'y': {'_type': 'c'}}}
    rules = [FLIP_X, FLIP_Y]
    whole = reduce_to_normal_form({**A, **B}, rules).state
    tensored = {**reduce_to_normal_form(A, rules).state,
                **reduce_to_normal_form(B, rules).state}
    assert whole == tensored
    assert whole == {'a': {'x': {'_type': 'b'}}, 'b': {'y': {'_type': 'd'}}}


def test_fresh_links_are_distinct_per_firing():
    # A reactum that mints an unbound link produces a FRESH edge anchor at each site.
    mint = ReactionRule(
        redex={'cap': {'_type': 'c'}, 'proc': Absent()},
        reactum={'proc': {'_type': 'process', 'link': LinkVar('e')}}, label='mint')
    state = {'s1': {'cap': {'_type': 'c'}}, 's2': {'cap': {'_type': 'c'}}}
    nf = reduce_to_normal_form(state, [mint])
    assert nf.stopping == QUIESCENCE and len(nf.trace) == 2
    link1 = nf.state['s1']['proc']['link']
    link2 = nf.state['s2']['proc']['link']
    assert link1[0] == '_edges' and link2[0] == '_edges'
    assert link1 != link2                           # fresh, not aliased


def test_leftover_abstract_types_detected_after_reduction():
    # One capability is elaborated; a second abstract type has no rule and must remain
    # visible as a compile-incompleteness signal.
    abstract = {'cap_a', 'cap_b'}
    elaborate = ReactionRule(
        redex={'cap': {'_type': 'cap_a'}, 'proc': Absent()},
        reactum={'proc': {'_type': 'process'}}, label='elaborate-a')
    state = {'s1': {'cap': {'_type': 'cap_a'}},
             's2': {'leftover': {'_type': 'cap_b'}}}
    nf = reduce_to_normal_form(state, [elaborate])
    assert nf.stopping == QUIESCENCE
    assert leftover_abstract_types(nf.state, abstract) == {'cap_b'}
