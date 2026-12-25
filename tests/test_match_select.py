"""C01a: checked, deterministic match selection. Verifies that selection is
content-addressed and reproducible (not positional), that the four problematic cases —
missing, ambiguous, stale, fresh-name collision — are each reported as an explicit
outcome rather than silently fired or taken as "the first match", and that the legacy
``fire_rule`` behavior is unchanged."""
from bigraph_schema.assembly import (
    ReactionRule, Site, Absent, find_matches, fire_rule,
)
from bigraph_schema.match_select import (
    match_key, select_match, frame_check, checked_fire,
)

# a → b flip: consumes x, re-mints x with a new sort.
FLIP = ReactionRule(redex={'x': {'_type': 'a'}},
                    reactum={'x': {'_type': 'b'}}, label='flip')


def test_unique_match_fires_deterministically():
    state = {'n': {'x': {'_type': 'a'}}}
    result = checked_fire(state, FLIP)
    assert result.outcome == 'fired'
    assert result.state['n']['x']['_type'] == 'b'
    assert state['n']['x']['_type'] == 'a'          # input untouched (pure)
    # the selection key is content-derived and stable, not a positional index
    assert result.key == (('n',), (('x', 'x'),))
    assert result.key == match_key(find_matches(state, FLIP.redex)[0])


def test_missing_match_is_reported_not_fired():
    state = {'n': {'x': {'_type': 'c'}}}            # no 'a' sort anywhere
    result = checked_fire(state, FLIP)
    assert result.outcome == 'missing'
    assert result.state is state                     # unchanged


def test_ambiguous_matches_do_not_auto_fire():
    state = {'n': {'x': {'_type': 'a'}}, 'm': {'x': {'_type': 'a'}}}
    sel = select_match(find_matches(state, FLIP.redex))
    assert sel.outcome == 'ambiguous'
    assert len(sel.candidates) == 2

    result = checked_fire(state, FLIP)
    assert result.outcome == 'ambiguous'
    assert result.state is state                     # strict v1: never auto-picks

    # an explicit key resolves exactly one occurrence, leaving the other intact
    chosen = sel.candidates[0]                        # deterministic (sorted)
    fired = checked_fire(state, FLIP, key=chosen)
    assert fired.outcome == 'fired' and fired.key == chosen
    flipped = [p for p in ('n', 'm') if fired.state[p]['x']['_type'] == 'b']
    intact = [p for p in ('n', 'm') if fired.state[p]['x']['_type'] == 'a']
    assert len(flipped) == 1 and len(intact) == 1


def test_stale_match_is_rejected_against_a_mutated_state():
    state1 = {'n': {'x': {'_type': 'a'}}}
    match = find_matches(state1, FLIP.redex)[0]
    # the context the match was found in is gone: 'x' has been removed.
    state2 = {'n': {}}
    ok, reason = frame_check(state2, FLIP, match)
    assert ok is False and 'no longer present' in reason

    result = checked_fire(state2, FLIP, match=match)
    assert result.outcome == 'stale'
    assert result.state is state2                     # not applied


def test_frame_check_allows_nested_redex_and_catches_real_staleness():
    # A redex deeper than one level flattens its key_map across tree levels
    # (here {'x': 'x', 'inner': 'inner'}), but only the TOP-LEVEL key 'x' is consumed
    # at the match path — 'inner' lives inside x's subtree. frame_check must not demand
    # 'inner' as a direct child of the parent, or every nested match reads as stale.
    rule = ReactionRule(
        redex={'x': {'_type': 'box', 'inner': Site()}},
        reactum={'x': {'_type': 'box2', 'inner': Site()}},
        instantiation={'inner': 'inner'}, label='flip-box')
    state = {'n': {'x': {'_type': 'box', 'inner': {'_type': 'thing'}}}}
    match = find_matches(state, rule.redex)[0]
    assert 'inner' in match.key_map                   # the flattened deeper key

    ok, _ = frame_check(state, rule, match)            # fresh match: valid, not stale
    assert ok is True
    assert checked_fire(state, rule, match=match).outcome == 'fired'

    # genuine staleness is still caught: the top-level consumed key is gone
    assert frame_check({'n': {}}, rule, match)[0] is False
    assert checked_fire({'n': {}}, rule, match=match).outcome == 'stale'


def test_rest_capture_reemit_is_not_a_collision():
    # The rest-capture / forest-expansion idiom: a Site binds surplus siblings
    # (cell_a, cell_b) and the reactum spreads them back unchanged while minting a new
    # 'field' store. The re-emitted siblings land in the replacement AND survive the
    # firing, but they re-emit their own content, so this is identity, not a fresh-name
    # clobber — checked_fire must FIRE it, not reject it.
    mk = lambda r: {'_type': 'cell_type', 'secretes': {'_type': 'secretes', 'rate': r}}
    state = {'tissue': {'_type': 'tissue', 'cell_a': mk(0.1), 'cell_b': mk(0.2)}}
    mint = ReactionRule(
        redex={'_type': 'tissue', 'rest': Site(), 'field': Absent()},
        reactum={'_type': 'tissue', 'rest': Site(),
                 'field': {'_type': 'map[float]', '_value': {}}},
        instantiation={'rest': 'rest'}, label='mint tissue field')

    result = checked_fire(state, mint)
    assert result.outcome == 'fired'
    tissue = result.state['tissue']
    assert tissue['field']['_type'] == 'map[float]'   # new store minted
    assert tissue['cell_a']['secretes']['rate'] == 0.1   # siblings re-emitted intact
    assert tissue['cell_b']['secretes']['rate'] == 0.2


def test_fresh_name_collision_is_rejected():
    # The reactum introduces key 'y', which already exists as a surviving sibling of
    # the consumed 'x'. The legacy fire_rule would silently overwrite it; the checked
    # API refuses because the reactum-introduced name is not fresh.
    rule = ReactionRule(redex={'x': {'_type': 'a'}},
                        reactum={'y': {'_type': 'd'}}, label='mint-y')
    state = {'n': {'x': {'_type': 'a'}, 'y': {'_type': 'c'}}}

    result = checked_fire(state, rule)
    assert result.outcome == 'fresh_name_collision'
    assert "'y'" in result.detail
    assert state['n']['y']['_type'] == 'c'            # original sibling intact

    # legacy semantics really do clobber it — documenting the behavior the check guards
    clobbered, _ = fire_rule(state, rule)
    assert clobbered['n']['y']['_type'] == 'd'
    assert 'x' not in clobbered['n']


def test_fire_rule_legacy_behavior_unchanged():
    # The checked unique firing and the legacy fire_rule produce the same new state.
    state = {'n': {'x': {'_type': 'a'}}}
    legacy, match = fire_rule(state, FLIP)
    checked = checked_fire(state, FLIP)
    assert match is not None
    assert legacy == checked.state
    assert legacy['n']['x']['_type'] == 'b'


def test_select_match_dedupes_and_keys_are_canonical():
    state = {'n': {'x': {'_type': 'a'}}}
    matches = find_matches(state, FLIP.redex)
    sel = select_match(matches)
    assert sel.outcome == 'unique'
    # a requested key that is not among the candidates is a miss, never a guess
    assert select_match(matches, key=(('does', 'not', 'exist'),)).outcome == 'missing'
