"""Checked, deterministic match selection for reaction firing (C01a).

:func:`bigraph_schema.assembly.fire_rule` picks the *first* match by state-tree walk
order (``match_index=0``) and applies it with no verification. That is fine for the
legacy engine but it is neither a stable, content-addressed choice nor a checked one:
nothing flags when several matches compete, when a chosen match no longer applies to a
mutated state, or when the reactum would silently overwrite a surviving sibling.

This module adds a *checked* selection layer on top of the same matcher:

- :func:`match_key` — a canonical, content-derived key for a match (its path and
  redex→state key assignment). Selecting by this key is deterministic regardless of
  dict ordering, unlike a positional ``match_index``.
- :func:`select_match` — dedupes the matcher's results by key and classifies the
  selection as ``unique`` / ``ambiguous`` / ``missing`` (strict v1: it does **not**
  auto-pick among competing matches — the caller must pass an explicit ``key``).
- :func:`frame_check` — verifies a match still applies to the current state (its path
  exists and the keys it would consume are present), catching a *stale* match computed
  against an earlier state.
- :func:`checked_fire` — ties them together: select (or accept an explicit match),
  frame-check, apply, and reject a firing whose reactum keys would collide with a
  surviving sibling (a *fresh-name* clash). Returns a typed :class:`CheckedFiring` with
  an explicit outcome; it never silently fires an ambiguous, stale or clashing rule.

``fire_rule`` is unchanged — this is an additive, opt-in API.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from bigraph_schema.assembly import (
    Match,
    _apply_match,
    _get_at_path,
    find_matches,
)


def match_key(match):
    """A canonical, hashable selection key for ``match``: its path together with the
    sorted redex→state key assignment. Two matches with the same key select the same
    occurrence; the key is stable across dict orderings, so selecting by it is
    reproducible where a positional ``match_index`` is not."""
    assignment = tuple(sorted(
        (str(redex_key), None if state_key is None else str(state_key))
        for redex_key, state_key in match.key_map.items()))
    return (tuple(match.path), assignment)


@dataclass(frozen=True)
class MatchSelection:
    """Result of :func:`select_match`.

    - ``outcome``: ``unique`` (exactly one distinct match), ``selected`` (an explicit
      ``key`` resolved to a match), ``ambiguous`` (several distinct matches and no key),
      or ``missing`` (none, or the requested key is absent).
    - ``match`` / ``key``: the chosen match and its :func:`match_key`, or ``None``.
    - ``candidates``: every distinct match key, sorted — the ambiguity witness.
    """
    outcome: str
    match: Optional[Match]
    key: Optional[tuple]
    candidates: tuple


def select_match(matches, *, key=None):
    """Deterministically select one match from a matcher result.

    Defensively dedupes ``matches`` by :func:`match_key` (today the matcher yields one
    match per path, so this collapses nothing; it guards a future matcher that emits an
    occurrence more than once under permutation symmetry). With ``key`` given, resolve
    exactly that occurrence (``selected``) or report ``missing`` if it is gone. Without
    ``key``: ``unique`` when there is exactly one distinct match, ``ambiguous`` when
    there are several (no auto-selection in strict v1), ``missing`` when there are none.
    """
    by_key = {}
    for m in matches:
        by_key.setdefault(match_key(m), m)
    # Sorted by repr for a stable, total order — a match key can hold ``None`` (an
    # unbound redex key), which is not orderable against ``str`` under a bare sort.
    candidates = tuple(sorted(by_key, key=repr))

    if key is not None:
        chosen = by_key.get(key)
        if chosen is None:
            return MatchSelection('missing', None, None, candidates)
        return MatchSelection('selected', chosen, key, candidates)

    if not candidates:
        return MatchSelection('missing', None, None, candidates)
    if len(candidates) > 1:
        return MatchSelection('ambiguous', None, None, candidates)
    only = candidates[0]
    return MatchSelection('unique', by_key[only], only, candidates)


def _top_consumed_keys(rule, match):
    """The state keys that :func:`bigraph_schema.assembly._apply_match` would delete at
    ``match.path`` — the state keys mapped from the redex's *top-level* keys.

    ``match.key_map`` is flattened across every tree level the redex matched (see the
    inner-map merge in ``_match_dict``), so it also contains deeper keys that live
    inside the captured subtrees, not at the match path. Only the direct keys of
    ``rule.redex`` are consumed at the parent; the nested ones must not be required to
    be present there."""
    redex = getattr(rule, 'redex', None)
    top = {k for k in redex if isinstance(k, str) and not k.startswith('_')} \
        if isinstance(redex, dict) else set()
    return {match.key_map[k] for k in top if match.key_map.get(k) is not None}


def frame_check(state, rule, match):
    """Verify ``match`` still applies to ``state`` under ``rule`` — its path resolves to
    a dict and every *top-level* key the redex would consume there is still present (see
    :func:`_top_consumed_keys`: nested redex keys are matched deeper in captured
    subtrees, not at the match path, so they are not required here). Returns
    ``(ok, reason)``. A match found against an earlier state whose top-level consumed
    keys have since been removed fails here (a *stale* match), so it is never applied to
    a context it no longer fits."""
    parent = _get_at_path(state, match.path) if match.path else state
    if not isinstance(parent, dict):
        return False, f'match path {tuple(match.path)} is not a dict in this state'
    missing = sorted(
        str(sk) for sk in _top_consumed_keys(rule, match) if sk not in parent)
    if missing:
        return False, f'consumed keys no longer present: {missing}'
    return True, ''


@dataclass(frozen=True)
class CheckedFiring:
    """Result of :func:`checked_fire`.

    ``outcome`` is one of:

    - ``fired`` — the rule was applied; ``state`` is the new state.
    - ``missing`` — no match (or the requested ``key`` is absent).
    - ``ambiguous`` — several distinct matches and no ``key`` to choose one.
    - ``stale`` — the supplied ``match`` no longer applies to ``state``.
    - ``fresh_name_collision`` — the reactum would overwrite a surviving sibling.

    For every outcome but ``fired``, ``state`` is returned unchanged.
    """
    outcome: str
    state: dict
    match: Optional[Match]
    key: Optional[tuple]
    detail: str


def checked_fire(state, rule, *, control_status=None, key=None, match=None):
    """Fire ``rule`` on ``state`` with checked, deterministic selection.

    Selection: pass ``match`` to apply a specific previously-found match (frame-checked
    against the current state), or ``key`` to re-select that occurrence by content, or
    neither to require a single unambiguous match. Before applying, the firing is
    rejected if the match is stale or if the reactum's keys would collide with a
    surviving sibling. Returns a :class:`CheckedFiring`; ``fire_rule`` is not used and
    not affected.
    """
    if match is not None:
        ok, reason = frame_check(state, rule, match)
        if not ok:
            return CheckedFiring('stale', state, match, match_key(match), reason)
        chosen, chosen_key = match, match_key(match)
    else:
        matches = find_matches(state, rule.redex, control_status)
        sel = select_match(matches, key=key)
        if sel.outcome == 'missing':
            detail = ('no match for the rule'
                      if key is None else f'requested match {key} is not present')
            return CheckedFiring('missing', state, None, None, detail)
        if sel.outcome == 'ambiguous':
            return CheckedFiring(
                'ambiguous', state, None, None,
                f'{len(sel.candidates)} distinct matches compete; '
                'pass key= to choose one')
        chosen, chosen_key = sel.match, sel.key

    new_state, info = _apply_match(state, rule, chosen)
    if info['collisions']:
        return CheckedFiring(
            'fresh_name_collision', state, chosen, chosen_key,
            f'reactum keys would overwrite surviving siblings: '
            f'{sorted(info["collisions"])}')
    return CheckedFiring('fired', new_state, chosen, chosen_key, '')
