"""C01a: checked, deterministic match selection. Verifies that selection is
content-addressed and reproducible (not positional), that the four problematic cases —
missing, ambiguous, stale, fresh-name collision — are each reported as an explicit
outcome rather than silently fired or taken as "the first match", and that the legacy
``fire_rule`` behavior is unchanged."""
from bigraph_schema.assembly import ReactionRule, find_matches, fire_rule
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
    ok, reason = frame_check(state2, match)
    assert ok is False and 'no longer present' in reason

    result = checked_fire(state2, FLIP, match=match)
    assert result.outcome == 'stale'
    assert result.state is state2                     # not applied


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
