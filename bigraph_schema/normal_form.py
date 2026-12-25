"""Exact build trace + labeled normal-form stopping for reduction (C01b).

:func:`bigraph_schema.assembly.run_reactions` reduces a state by firing the *first*
match of the *first* rule by walk order and stops opaquely — it cannot tell quiescence
from a step budget, it silently commits to a walk-order choice, and it leaves no record
of what it did. This module reduces over the *checked* firing of
:mod:`bigraph_schema.match_select` instead and makes the whole reduction legible:

- an **exact build trace** — one :class:`BuildStep` per firing (rule, content-addressed
  match key, path), in order, so a normal form is reproducible from its inputs;
- an **explicit, labeled stopping outcome** on the returned :class:`NormalForm`:
  ``quiescence`` (fired, then nothing matched), ``no_match`` (nothing ever matched),
  ``ambiguity`` (two rewrites contend at one site — rejected, with the counterexample
  persisted on the result), or ``budget`` (still reducible at ``max_steps``);
- a **deterministic, content-canonical selection policy**: independent redexes at
  distinct sites are confluent, so they are fired in a canonical order derived from the
  match key (not the state-tree walk order), which makes the normal form order-invariant.

**No auto-selection among contending rewrites (strict v1).** When two distinct rewrites
apply *at the same site* the reducer does not pick one — it stops with ``ambiguity`` and
persists the counterexample. (Independent redexes at *different* sites are not a
contention; they are reduced in canonical order.)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Optional

from bigraph_schema.assembly import find_matches
from bigraph_schema.match_select import checked_fire, match_key

# Labeled stopping outcomes.
QUIESCENCE = 'quiescence'   # at least one firing, then no rule matched
NO_MATCH = 'no_match'       # no rule ever matched the initial state
AMBIGUITY = 'ambiguity'     # contending rewrites at one site — rejected, not chosen
BUDGET = 'budget'           # still reducible when max_steps was reached

# Any non-``fired`` checked_fire outcome (stale / fresh_name_collision) is surfaced
# verbatim as the stopping label, so the reduction never applies a rejected rewrite.


@dataclass(frozen=True)
class BuildStep:
    """One firing in the build trace: which rule fired, the content-addressed match it
    fired on (:func:`bigraph_schema.match_select.match_key`), and the path it fired at.
    Re-running the rules and replaying these keys reproduces the normal form."""
    step: int
    rule_label: Optional[str]
    match_key: tuple
    path: list


@dataclass(frozen=True)
class NormalForm:
    """Result of :func:`reduce_to_normal_form`.

    - ``state``: the reduced state (a copy; the input is never mutated).
    - ``trace``: the :class:`BuildStep` firings in order.
    - ``stopping``: the labeled outcome (:data:`QUIESCENCE` / :data:`NO_MATCH` /
      :data:`AMBIGUITY` / :data:`BUDGET`, or a surfaced checked_fire rejection).
    - ``detail``: a human-readable reason for the stop.
    - ``counterexample``: on :data:`AMBIGUITY`, the contended site and the rewrites that
      contend there (``None`` otherwise) — the persisted rejected-selection witness.
    """
    state: dict
    trace: tuple
    stopping: str
    detail: str
    counterexample: Optional[dict]

    @property
    def quiescent(self):
        """True iff reduction ran to a normal form (nothing left to fire) — either
        :data:`QUIESCENCE` or :data:`NO_MATCH`. Ambiguity and budget are *not* normal
        forms: the reduction stopped with work it refused or ran out of room to do."""
        return self.stopping in (QUIESCENCE, NO_MATCH)


@dataclass(frozen=True)
class _Applicable:
    rule_index: int
    rule: object
    rule_label: Optional[str]
    key: tuple
    path: tuple


def _applicable(state, rules, control_status):
    """Every distinct rewrite applicable to ``state`` right now, deduped by
    ``(rule_index, match_key)`` so a rule reported twice for the same occurrence counts
    once. Order carries the rule index for canonical tie-breaking."""
    items = []
    seen = set()
    for rule_index, rule in enumerate(rules):
        for match in find_matches(state, rule.redex, control_status):
            key = match_key(match)
            dedup = (rule_index, key)
            if dedup in seen:
                continue
            seen.add(dedup)
            items.append(_Applicable(
                rule_index, rule, getattr(rule, 'label', None), key, tuple(match.path)))
    return items


def reduce_to_normal_form(state, rules, *, max_steps=200, control_status=None):
    """Reduce ``state`` under ``rules`` to a normal form, returning a :class:`NormalForm`
    with an exact build trace and a labeled stopping outcome.

    At each step the applicable rewrites are gathered. If two distinct rewrites contend
    at the *same* site, the reduction stops with :data:`AMBIGUITY` and the counterexample
    (strict v1: no auto-selection). Otherwise the canonically-least rewrite — ordered by
    ``(rule_index, match_key)``, independent of walk order — is fired via
    :func:`bigraph_schema.match_select.checked_fire`, recorded in the trace, and the
    reduction continues until nothing matches (:data:`QUIESCENCE` / :data:`NO_MATCH`) or
    ``max_steps`` is reached while rewrites remain (:data:`BUDGET`)."""
    state = copy.deepcopy(state)
    trace = []

    for step in range(max_steps):
        applicable = _applicable(state, rules, control_status)
        if not applicable:
            stopping = QUIESCENCE if trace else NO_MATCH
            detail = ('reduced to a normal form' if trace
                      else 'no rule matched the initial state')
            return NormalForm(state, tuple(trace), stopping, detail, None)

        # Same-site contention: two distinct rewrites at one path is a choice the
        # reducer refuses to make. Independent redexes at distinct paths are confluent.
        by_path = {}
        for item in applicable:
            by_path.setdefault(item.path, []).append(item)
        contended = {path: items for path, items in by_path.items()
                     if len({(i.rule_index, i.key) for i in items}) > 1}
        if contended:
            path = sorted(contended, key=repr)[0]
            items = contended[path]
            counterexample = {
                'path': list(path),
                'step': step,
                'contenders': sorted(
                    ({'rule': i.rule_label, 'match_key': i.key} for i in items),
                    key=repr),
            }
            return NormalForm(
                state, tuple(trace), AMBIGUITY,
                f'{len(items)} rewrites contend at path {path}; '
                'no auto-selection in strict v1', counterexample)

        chosen = min(applicable, key=lambda i: (i.rule_index, repr(i.key)))
        result = checked_fire(
            state, chosen.rule, control_status=control_status, key=chosen.key)
        if result.outcome != 'fired':
            # A rejected firing (stale / fresh_name_collision) halts honestly rather
            # than being applied; the label is surfaced for the caller.
            return NormalForm(state, tuple(trace), result.outcome, result.detail, None)
        trace.append(BuildStep(step, chosen.rule_label, chosen.key, list(chosen.path)))
        state = result.state

    remaining = _applicable(state, rules, control_status)
    if remaining:
        return NormalForm(
            state, tuple(trace), BUDGET,
            f'still reducible after max_steps={max_steps} '
            '(rule set may be non-terminating)', None)
    return NormalForm(
        state, tuple(trace), QUIESCENCE, 'reduced to a normal form', None)
